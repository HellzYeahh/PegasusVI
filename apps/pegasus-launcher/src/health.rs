//! Tab 2: 1-Click PC Health & Auto-Fix diagnostics.

use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::Command;

use crate::hardware::{GpuVendor, HardwareProfile, VramTier};
use crate::runtime::{LauncherConfig, format_bytes, pegasus_exe_path};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HealthStatus {
    Ok,
    Warn,
    Missing,
    Optional,
}

impl HealthStatus {
    pub fn pill_label(self) -> &'static str {
        match self {
            Self::Ok => "OK",
            Self::Warn => "WARN",
            Self::Missing => "MISSING",
            Self::Optional => "OPTIONAL",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HealthAction {
    LocateGame,
    OpenUpdates,
    InstallDlssSrFg,
    InstallDlssRr,
    ApplyNvShaderHeap,
    OpenRuntimeFolder,
}

impl HealthAction {
    pub fn button_label(self) -> &'static str {
        match self {
            Self::LocateGame => "Locate Game",
            Self::OpenUpdates => "Open Updates",
            Self::InstallDlssSrFg => "Install DLSS",
            Self::InstallDlssRr => "Install DLSS RR",
            Self::ApplyNvShaderHeap => "Set 2048 MiB",
            Self::OpenRuntimeFolder => "Open Folder",
        }
    }
}

#[derive(Debug, Clone)]
pub struct HealthCheckItem {
    pub title: String,
    pub status: HealthStatus,
    pub summary: String,
    pub detail: String,
    pub action: Option<HealthAction>,
}

/// File inventory only. The runner validates ABI, device support and actual use.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XessFiles {
    pub sr: bool,
    pub fg: bool,
    pub xell: bool,
}

impl XessFiles {
    pub fn inspect(runtime_root: &Path) -> Self {
        Self::for_runner(&pegasus_exe_path(runtime_root), Path::is_file)
    }

    fn for_runner(runner: &Path, exists: impl Fn(&Path) -> bool) -> Self {
        let Ok(runner) = std::path::absolute(runner) else {
            return Self::default();
        };
        let Some(parent) = runner.parent() else {
            return Self::default();
        };
        let dir = parent.join("xess");
        Self {
            sr: exists(&dir.join("libxess.dll")),
            fg: exists(&dir.join("libxess_fg.dll")),
            xell: exists(&dir.join("libxell.dll")),
        }
    }

    pub fn fg_files(self) -> bool {
        self.fg && self.xell
    }

    pub fn fg_hint(self) -> &'static str {
        match (self.fg, self.xell) {
            (true, true) => "XeSS FG files found",
            (true, false) => "XeSS FG needs libxell.dll",
            (false, true) => "XeSS FG needs libxess_fg.dll",
            (false, false) => "XeSS FG and XeLL files missing",
        }
    }
}

#[derive(Debug, Clone)]
pub struct HealthReport {
    // Optional file inventory is excluded from both required and healthy totals.
    pub xess: XessFiles,
    pub items: Vec<HealthCheckItem>,
    pub ok_count: usize,
    pub warn_count: usize,
    pub missing_count: usize,
}

/// Inspects NVIDIA's 2 GiB driver shader heap status by querying `pegasus.exe nv-profile` silently.
fn probe_nvidia_heap_status(runtime_root: &Path) -> Option<(bool, String)> {
    let exe = pegasus_exe_path(runtime_root);
    if !exe.is_file() {
        return None;
    }
    let output = Command::new(&exe)
        .arg("nv-profile")
        .current_dir(runtime_root)
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let lower = combined.to_ascii_lowercase();
    if lower.contains("2048 mib") || lower.contains("1024 mib") {
        let size = if lower.contains("2048 mib") {
            "2048 MiB"
        } else {
            "1024 MiB"
        };
        Some((true, format!("NVIDIA shader heap profile active ({size})")))
    } else if lower.contains("512")
        || lower.contains("not found")
        || lower.contains("default")
        || lower.contains("no profile")
    {
        Some((
            false,
            "Driver shader heap is at default 512 MiB (can trigger 0x887A0005 Device Lost)"
                .to_owned(),
        ))
    } else {
        None
    }
}

fn check_system_dll(bin_dir: &Path, dll_name: &str) -> bool {
    if bin_dir.join(dll_name).is_file() {
        return true;
    }
    if let Ok(sys_root) = std::env::var("SystemRoot") {
        if Path::new(&sys_root)
            .join("System32")
            .join(dll_name)
            .is_file()
        {
            return true;
        }
    }
    false
}

/// Runs all 7 structured PegasusVI PC Health checks.
pub fn run_health_checks(
    runtime_root: &Path,
    cfg: &LauncherConfig,
    hw: &HardwareProfile,
) -> HealthReport {
    let bin_dir = runtime_root.join("bin");
    let mut items = Vec::with_capacity(7);

    // 1. Title executable (`game_scarlett_master.exe`)
    match cfg.title_exe() {
        Some(path) => {
            let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            items.push(HealthCheckItem {
                title: "Title Binary (game_scarlett_master.exe)".to_owned(),
                status: HealthStatus::Ok,
                summary: format!("Located ({})", format_bytes(size)),
                detail: path.display().to_string(),
                action: Some(HealthAction::LocateGame),
            });
        }
        None => {
            items.push(HealthCheckItem {
                title: "Title Binary (game_scarlett_master.exe)".to_owned(),
                status: HealthStatus::Missing,
                summary: "Not located yet — select your title folder".to_owned(),
                detail: "Required to launch or pre-warm pipelines.".to_owned(),
                action: Some(HealthAction::LocateGame),
            });
        }
    }

    // 2. Core runtime & D3D12 Agility SDK 1.621.0
    let pegasus_ok = pegasus_exe_path(runtime_root).is_file();
    let d3d12_core = bin_dir.join("D3D12").join("D3D12Core.dll").is_file();
    let replace_dir = bin_dir.join("shader-replace").is_dir();
    let (core_status, core_summary, core_detail, core_action) =
        if pegasus_ok && d3d12_core && replace_dir {
            (
                HealthStatus::Ok,
                format!(
                    "pegasus.exe v{} + Agility SDK 1.621.0 ready",
                    pegasus_core::VERSION
                ),
                "D3D12Core.dll and compiled shader-replace catalog present.".to_owned(),
                None,
            )
        } else {
            let mut missing = Vec::new();
            if !pegasus_ok {
                missing.push("bin\\pegasus.exe");
            }
            if !d3d12_core {
                missing.push("bin\\D3D12\\D3D12Core.dll");
            }
            if !replace_dir {
                missing.push("bin\\shader-replace\\");
            }
            (
                HealthStatus::Missing,
                format!("Missing: {}", missing.join(", ")),
                "Download the latest PegasusVI release from the Updates tab.".to_owned(),
                Some(HealthAction::OpenUpdates),
            )
        };
    items.push(HealthCheckItem {
        title: "PegasusVI Runtime & Agility SDK 1.621.0".to_owned(),
        status: core_status,
        summary: core_summary,
        detail: core_detail,
        action: core_action,
    });

    // 3. SDL3.dll & Visual C++ Runtime
    let has_sdl3 = bin_dir.join("SDL3.dll").is_file() || runtime_root.join("SDL3.dll").is_file();
    let has_vcrt = check_system_dll(&bin_dir, "vcruntime140.dll");
    let has_msvcp = check_system_dll(&bin_dir, "msvcp140.dll");
    if has_sdl3 && has_vcrt && has_msvcp {
        items.push(HealthCheckItem {
            title: "SDL3 & Visual C++ Runtime DLLs".to_owned(),
            status: HealthStatus::Ok,
            summary: "SDL3.dll, vcruntime140.dll, msvcp140.dll verified".to_owned(),
            detail: "Windowing, gamepad/DualSense haptics, and C++ runtime ready.".to_owned(),
            action: None,
        });
    } else {
        let mut miss = Vec::new();
        if !has_sdl3 {
            miss.push("SDL3.dll");
        }
        if !has_vcrt {
            miss.push("vcruntime140.dll");
        }
        if !has_msvcp {
            miss.push("msvcp140.dll");
        }
        items.push(HealthCheckItem {
            title: "SDL3 & Visual C++ Runtime DLLs".to_owned(),
            status: HealthStatus::Missing,
            summary: format!("Missing runtime library: {}", miss.join(", ")),
            detail: "Place missing DLLs in bin\\ or reinstall via Updates.".to_owned(),
            action: Some(HealthAction::OpenRuntimeFolder),
        });
    }

    // 4. NVIDIA DLSS SR+FG & Ray Reconstruction
    let dlss_dir = bin_dir.join("dlss");
    let has_dlss_sr = dlss_dir.join("nvngx_dlss.dll").is_file();
    let has_dlss_fg = dlss_dir.join("nvngx_dlssg.dll").is_file();
    let has_dlss_rr = dlss_dir.join("nvngx_dlssd.dll").is_file();
    if hw.gpu_vendor == GpuVendor::Nvidia {
        if has_dlss_sr && has_dlss_fg && has_dlss_rr {
            items.push(HealthCheckItem {
                title: "NVIDIA DLSS SR+FG & Ray Reconstruction".to_owned(),
                status: HealthStatus::Ok,
                summary: "All 3 NGX libraries installed (SR + Multi-FG + RR)".to_owned(),
                detail: "Transformer Preset M, 2x-6x Frame Gen, and DLSS RR available.".to_owned(),
                action: None,
            });
        } else if !has_dlss_sr || !has_dlss_fg {
            items.push(HealthCheckItem {
                title: "NVIDIA DLSS SR+FG & Ray Reconstruction".to_owned(),
                status: HealthStatus::Warn,
                summary: "DLSS SR/FG DLLs missing in bin\\dlss\\ (Optional NVIDIA RTX)".to_owned(),
                detail: "1-click download from official GTAHub release assets with SHA-256 verification.".to_owned(),
                action: Some(HealthAction::InstallDlssSrFg),
            });
        } else {
            items.push(HealthCheckItem {
                title: "NVIDIA DLSS SR+FG & Ray Reconstruction".to_owned(),
                status: HealthStatus::Optional,
                summary: "DLSS SR+FG ready · Ray Reconstruction (nvngx_dlssd.dll) not installed"
                    .to_owned(),
                detail: "Optional NVIDIA ray-tracing denoiser pack (DLSS Ray Reconstruction)."
                    .to_owned(),
                action: Some(HealthAction::InstallDlssRr),
            });
        }
    } else {
        items.push(HealthCheckItem {
            title: "NVIDIA DLSS SR+FG & Ray Reconstruction".to_owned(),
            status: HealthStatus::Optional,
            summary: format!(
                "Optional (NVIDIA RTX only — {} detected)",
                hw.gpu_vendor.label()
            ),
            detail: "The runner checks support for the selected upscaler and frame generator."
                .to_owned(),
            action: None,
        });
    }

    // 5. NVIDIA 2 GiB Driver Shader Cache Profile
    if hw.gpu_vendor == GpuVendor::Nvidia {
        match probe_nvidia_heap_status(runtime_root) {
            Some((true, msg)) => {
                items.push(HealthCheckItem {
                    title: "NVIDIA 2 GiB Driver Shader Heap Profile".to_owned(),
                    status: HealthStatus::Ok,
                    summary: msg,
                    detail: "Driver setting 0x001ABC0F prevents mid-session Device Lost crashes."
                        .to_owned(),
                    action: None,
                });
            }
            Some((false, msg)) => {
                items.push(HealthCheckItem {
                    title: "NVIDIA 2 GiB Driver Shader Heap Profile".to_owned(),
                    status: HealthStatus::Warn,
                    summary: msg,
                    detail: "1-click runs `pegasus.exe nv-profile --mb 2048` (requires UAC prompt once).".to_owned(),
                    action: Some(HealthAction::ApplyNvShaderHeap),
                });
            }
            None => {
                items.push(HealthCheckItem {
                    title: "NVIDIA 2 GiB Driver Shader Heap Profile".to_owned(),
                    status: HealthStatus::Warn,
                    summary: "Could not verify driver shader heap size".to_owned(),
                    detail:
                        "Click to apply 2048 MiB NVIDIA shader heap via pegasus.exe nv-profile."
                            .to_owned(),
                    action: Some(HealthAction::ApplyNvShaderHeap),
                });
            }
        }
    } else {
        items.push(HealthCheckItem {
            title: "GPU Driver Shader Heap & PSO Guard".to_owned(),
            status: HealthStatus::Ok,
            summary: format!(
                "{} adapter — Pass 9 PSO SEH Guard auto-active",
                hw.gpu_vendor.label()
            ),
            detail: "NVIDIA 0x001ABC0F heap override not required on non-NVIDIA GPUs.".to_owned(),
            action: None,
        });
    }

    // 6. CPU CLZERO Compatibility
    if hw.has_clzero {
        items.push(HealthCheckItem {
            title: "CPU Instruction Set (CLZERO / AVX)".to_owned(),
            status: HealthStatus::Ok,
            summary: format!(
                "Native Hardware CLZERO · {} threads{}",
                hw.cpu_threads,
                if hw.has_avx512 { " · AVX-512" } else { "" }
            ),
            detail: hw.cpu_brand.clone(),
            action: None,
        });
    } else {
        items.push(HealthCheckItem {
            title: "CPU Instruction Set (CLZERO / AVX)".to_owned(),
            status: HealthStatus::Ok,
            summary: format!(
                "Intel/Non-CLZERO CPU — Pass 9 Auto-Patcher Enabled ({} threads)",
                hw.cpu_threads
            ),
            detail: format!(
                "{} · CLZERO sites cleanly patched at load time.",
                hw.cpu_brand
            ),
            action: None,
        });
    }

    // 7. VRAM Tier & System Resources (RAM, Pagefile, Disk Free)
    let rebar_text = match hw.rebar_gpu_upload {
        Some(true) => "ReBAR GPU_UPLOAD ON",
        Some(false) => "ReBAR OFF",
        None => "ReBAR N/A",
    };
    let tier_summary = match hw.vram_tier {
        VramTier::HighVramResident24G => {
            format!(
                "High-VRAM Resident 24 GB+ Ready ({:.0} GiB VRAM · {rebar_text})",
                hw.vram_gib()
            )
        }
        VramTier::Standard => {
            format!(
                "Standard Tier ({:.0} GiB VRAM · {rebar_text})",
                hw.vram_gib()
            )
        }
        VramTier::LowVramSurvival8G => {
            format!(
                "8 GB VRAM Survival Kit Auto-Active ({:.0} GiB VRAM)",
                hw.vram_gib()
            )
        }
    };
    let low_disk = hw.disk_free_gib() < 8.0 && hw.disk_free_bytes > 0;
    let low_ram = hw.ram_gib() < 15.0 && hw.ram_total_bytes > 0;
    let res_status = if low_disk || low_ram {
        HealthStatus::Warn
    } else {
        HealthStatus::Ok
    };
    items.push(HealthCheckItem {
        title: "VRAM Tier, System RAM & Disk Headroom".to_owned(),
        status: res_status,
        summary: tier_summary,
        detail: format!(
            "RAM: {:.0} GiB total ({:.1} GiB free) · Commit limit: {:.0} GiB · Disk free: {:.1} GiB",
            hw.ram_gib(),
            hw.ram_avail_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            hw.pagefile_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            hw.disk_free_gib(),
        ),
        action: None,
    });

    let ok_count = items
        .iter()
        .filter(|i| matches!(i.status, HealthStatus::Ok | HealthStatus::Optional))
        .count();
    let warn_count = items
        .iter()
        .filter(|i| i.status == HealthStatus::Warn)
        .count();
    let missing_count = items
        .iter()
        .filter(|i| i.status == HealthStatus::Missing)
        .count();

    HealthReport {
        xess: XessFiles::inspect(runtime_root),
        items,
        ok_count,
        warn_count,
        missing_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_files_are_independent_and_only_checked_beside_the_runner() {
        let runner = Path::new(r"C:\runtime\bin\pegasus.exe");
        for mask in 0u8..8 {
            let files = XessFiles::for_runner(runner, |file| {
                assert_eq!(file.parent(), Some(Path::new(r"C:\runtime\bin\xess")));
                let bit = match file.file_name().unwrap().to_str().unwrap() {
                    "libxess.dll" => 1,
                    "libxess_fg.dll" => 2,
                    "libxell.dll" => 4,
                    _ => panic!("unexpected XeSS file"),
                };
                mask & bit != 0
            });
            assert_eq!(files.sr, mask & 1 != 0);
            assert_eq!(files.fg_files(), mask & 6 == 6);
            assert_eq!(files.xell, mask & 4 != 0);
            if files.fg && !files.xell {
                assert!(files.fg_hint().contains("libxell.dll"));
            }
        }
    }
}
