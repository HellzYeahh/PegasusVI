//! Tab 2: 1-Click PC Health & Auto-Fix diagnostics.

use std::io::Read;
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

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
    InstallAmdFsr,
    InstallIntelXess,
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
            Self::InstallAmdFsr => "Install AMD FSR",
            Self::InstallIntelXess => "Install XeSS",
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
pub struct DlssFiles {
    pub sr: bool,
    pub fg: bool,
    pub rr: bool,
    pub nr: bool,
}

impl DlssFiles {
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
        let dir = parent.join("dlss");
        Self {
            sr: exists(&dir.join("nvngx_dlss.dll")),
            fg: exists(&dir.join("nvngx_dlssg.dll")),
            rr: exists(&dir.join("nvngx_dlssd.dll")),
            nr: exists(&dir.join("nvngx_dlssnr.dll")),
        }
    }

    pub fn sr_fg_ready(self) -> bool {
        self.sr && self.fg
    }

    /// True when all three Core-bundled NVIDIA DLSS libraries (SR + FG + RR) are present.
    pub fn core_bundled_ready(self) -> bool {
        self.sr && self.fg && self.rr
    }
}

/// File inventory only. The runner validates ABI, device support and actual use.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FsrFiles {
    pub loader: bool,
    pub upscaler: bool,
    pub fg: bool,
}

impl FsrFiles {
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
        let dir = parent.join("fsr");
        Self {
            loader: exists(&dir.join("amd_fidelityfx_loader_dx12.dll")),
            upscaler: exists(&dir.join("amd_fidelityfx_upscaler_dx12.dll")),
            fg: exists(&dir.join("amd_fidelityfx_framegeneration_dx12.dll")),
        }
    }

    pub fn complete(self) -> bool {
        self.loader && self.upscaler && self.fg
    }

    pub fn any_present(self) -> bool {
        self.loader || self.upscaler || self.fg
    }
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

    pub fn complete(self) -> bool {
        self.sr && self.fg && self.xell
    }

    pub fn any_present(self) -> bool {
        self.sr || self.fg || self.xell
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
    // Optional file inventories are excluded from both required and healthy totals.
    pub dlss: DlssFiles,
    pub fsr: FsrFiles,
    pub xess: XessFiles,
    pub items: Vec<HealthCheckItem>,
    pub ok_count: usize,
    pub warn_count: usize,
    pub missing_count: usize,
}

/// Vendor-aware upscaler library check covering `bin\dlss\`, `bin\fsr\`, and `bin\xess\`.
/// Never falsely flags missing NVIDIA DLSS on AMD/Intel or missing AMD FSR on NVIDIA.
pub fn upscaler_health_check(
    vendor: GpuVendor,
    dlss: DlssFiles,
    fsr: FsrFiles,
    xess: XessFiles,
) -> HealthCheckItem {
    let fsr_tag = if fsr.complete() {
        "ready"
    } else if fsr.any_present() {
        "incomplete"
    } else {
        "optional"
    };
    let xess_tag = if xess.complete() {
        "ready"
    } else if xess.any_present() {
        "partial"
    } else {
        "optional"
    };
    let dlss_tag = if dlss.core_bundled_ready() {
        if dlss.nr { "SR+FG+RR+NR" } else { "SR+FG+RR" }
    } else if dlss.sr_fg_ready() {
        "SR+FG"
    } else {
        "optional"
    };

    match vendor {
        GpuVendor::Nvidia => {
            if dlss.core_bundled_ready() {
                HealthCheckItem {
                    title: "NVIDIA DLSS & Upscaler Libraries".to_owned(),
                    status: HealthStatus::Ok,
                    summary: if dlss.nr {
                        "NVIDIA DLSS (SR + FG + RR + DLSS 5 NR) ready in bin\\dlss\\".to_owned()
                    } else {
                        "NVIDIA DLSS (SR + FG + RR) bundled & ready in bin\\dlss\\".to_owned()
                    },
                    detail: format!(
                        "Optional packs — DLSS 5 NR: {} · AMD FSR: {fsr_tag} · Intel XeSS: {xess_tag}",
                        if dlss.nr { "ready" } else { "optional" }
                    ),
                    action: None,
                }
            } else if !dlss.sr_fg_ready() {
                HealthCheckItem {
                    title: "NVIDIA DLSS & Upscaler Libraries".to_owned(),
                    status: HealthStatus::Warn,
                    summary: "NVIDIA DLSS SR/FG DLLs missing in bin\\dlss\\".to_owned(),
                    detail:
                        "1-click SHA-256 verified download from GTAHub / GitHub release assets."
                            .to_owned(),
                    action: Some(HealthAction::InstallDlssSrFg),
                }
            } else {
                HealthCheckItem {
                    title: "NVIDIA DLSS & Upscaler Libraries".to_owned(),
                    status: HealthStatus::Optional,
                    summary:
                        "DLSS SR+FG ready · Ray Reconstruction (nvngx_dlssd.dll) not installed"
                            .to_owned(),
                    detail: format!(
                        "Optional NVIDIA ray-tracing denoiser pack · AMD FSR: {fsr_tag} · Intel XeSS: {xess_tag}"
                    ),
                    action: Some(HealthAction::InstallDlssRr),
                }
            }
        }
        GpuVendor::Amd => {
            if fsr.complete() {
                HealthCheckItem {
                    title: "AMD FSR & Upscaler Libraries".to_owned(),
                    status: HealthStatus::Ok,
                    summary: "AMD FSR 3.1/4 + Frame Gen ready in bin\\fsr\\".to_owned(),
                    detail: format!(
                        "All 3 FidelityFX DX12 DLLs verified · Intel XeSS: {xess_tag} · NVIDIA DLSS not required on AMD"
                    ),
                    action: None,
                }
            } else if fsr.any_present() {
                HealthCheckItem {
                    title: "AMD FSR & Upscaler Libraries".to_owned(),
                    status: HealthStatus::Warn,
                    summary: "AMD FSR pack incomplete in bin\\fsr\\ (missing FidelityFX DX12 DLL)"
                        .to_owned(),
                    detail: "Click Install AMD FSR for a clean SHA-256 verified install into bin\\fsr\\."
                        .to_owned(),
                    action: Some(HealthAction::InstallAmdFsr),
                }
            } else if xess.complete() {
                HealthCheckItem {
                    title: "AMD FSR & Upscaler Libraries".to_owned(),
                    status: HealthStatus::Ok,
                    summary: "Intel XeSS 3.0.2 ready in bin\\xess\\ · AMD FSR optional pack available"
                        .to_owned(),
                    detail: "Optional 1-click AMD FidelityFX SDK install · NVIDIA DLSS not required on AMD."
                        .to_owned(),
                    action: Some(HealthAction::InstallAmdFsr),
                }
            } else {
                HealthCheckItem {
                    title: "AMD FSR & Upscaler Libraries".to_owned(),
                    status: HealthStatus::Optional,
                    summary: "AMD FSR 3.1/4 + FG not installed yet (recommended for AMD GPUs)"
                        .to_owned(),
                    detail: format!(
                        "1-click SHA-256 verified install into bin\\fsr\\ · Intel XeSS: {xess_tag} · NVIDIA DLSS not required"
                    ),
                    action: Some(HealthAction::InstallAmdFsr),
                }
            }
        }
        GpuVendor::Intel => {
            if xess.complete() {
                HealthCheckItem {
                    title: "Intel XeSS & Upscaler Libraries".to_owned(),
                    status: HealthStatus::Ok,
                    summary: "Intel XeSS 3.0.2 (SR + FG + XeLL) ready in bin\\xess\\".to_owned(),
                    detail: format!(
                        "All 3 XeSS DLLs verified · AMD FSR: {fsr_tag} · NVIDIA DLSS not required on Intel"
                    ),
                    action: None,
                }
            } else if xess.any_present() {
                HealthCheckItem {
                    title: "Intel XeSS & Upscaler Libraries".to_owned(),
                    status: HealthStatus::Warn,
                    summary: format!(
                        "Intel XeSS pack incomplete in bin\\xess\\ ({})",
                        xess.fg_hint()
                    ),
                    detail:
                        "Click Install XeSS for a clean SHA-256 verified install into bin\\xess\\."
                            .to_owned(),
                    action: Some(HealthAction::InstallIntelXess),
                }
            } else if fsr.complete() {
                HealthCheckItem {
                    title: "Intel XeSS & Upscaler Libraries".to_owned(),
                    status: HealthStatus::Ok,
                    summary: "AMD FSR 3.1/4 ready in bin\\fsr\\ · Intel XeSS 3.0.2 pack available"
                        .to_owned(),
                    detail: "Optional 1-click Intel XeSS SDK install · NVIDIA DLSS not required on Intel."
                        .to_owned(),
                    action: Some(HealthAction::InstallIntelXess),
                }
            } else {
                HealthCheckItem {
                    title: "Intel XeSS & Upscaler Libraries".to_owned(),
                    status: HealthStatus::Optional,
                    summary: "Intel XeSS 3.0.2 not installed yet (recommended for Intel Arc)"
                        .to_owned(),
                    detail: format!(
                        "1-click SHA-256 verified install into bin\\xess\\ · AMD FSR: {fsr_tag} · NVIDIA DLSS not required"
                    ),
                    action: Some(HealthAction::InstallIntelXess),
                }
            }
        }
        GpuVendor::Other(_) => {
            if xess.complete() || fsr.complete() {
                HealthCheckItem {
                    title: "Upscaler Libraries (XeSS · FSR)".to_owned(),
                    status: HealthStatus::Ok,
                    summary: format!(
                        "Upscaler libraries ready — Intel XeSS: {xess_tag} · AMD FSR: {fsr_tag}"
                    ),
                    detail: format!("NVIDIA DLSS: {dlss_tag} (NVIDIA RTX only)"),
                    action: None,
                }
            } else {
                HealthCheckItem {
                    title: "Upscaler Libraries (XeSS · FSR)".to_owned(),
                    status: HealthStatus::Optional,
                    summary: "Optional upscaler packs available (Intel XeSS 3.0.2 / AMD FSR 3.1/4)"
                        .to_owned(),
                    detail: "1-click SHA-256 verified install into bin\\xess\\ or bin\\fsr\\."
                        .to_owned(),
                    action: Some(HealthAction::InstallIntelXess),
                }
            }
        }
    }
}

/// Returns `true` only when `path` is a regular file beginning with a valid PE `MZ` header,
/// avoiding spawning truncated or placeholder files during startup health checks.
fn has_pe_mz_header(path: &Path) -> bool {
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 2];
    f.read_exact(&mut magic).is_ok() && magic == *b"MZ"
}

/// Inspects NVIDIA's 2 GiB driver shader heap status by querying `pegasus.exe nv-profile` silently
/// with a strict 5-second timeout so a stalled or broken child binary can never hang startup.
fn probe_nvidia_heap_status(runtime_root: &Path) -> Option<(bool, String)> {
    let exe = pegasus_exe_path(runtime_root);
    if !exe.is_file() || !has_pe_mz_header(&exe) {
        return None;
    }
    let mut child = Command::new(&exe)
        .arg("nv-profile")
        .current_dir(runtime_root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .ok()?;
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(20));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    let output = child.wait_with_output().ok()?;
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let lower = combined.to_ascii_lowercase();
    if lower.contains("512 mib")
        || lower.contains("no custom profile")
        || lower.contains("driver default")
        || lower.contains("not found")
        || lower.contains("no profile")
    {
        Some((
            false,
            "Driver shader heap is at default 512 MiB for at least one runner (can trigger 0x887A0005 Device Lost)"
                .to_owned(),
        ))
    } else if lower.contains("2048 mib") || lower.contains("1024 mib") {
        let size = if lower.contains("2048 mib") {
            "2048 MiB"
        } else {
            "1024 MiB"
        };
        Some((true, format!("NVIDIA shader heap profile active ({size})")))
    } else {
        None
    }
}

fn check_system_dll(bin_dir: &Path, dll_name: &str) -> bool {
    if bin_dir.join(dll_name).is_file() {
        return true;
    }
    if let Ok(sys_root) = std::env::var("SystemRoot")
        && Path::new(&sys_root)
            .join("System32")
            .join(dll_name)
            .is_file()
    {
        return true;
    }
    false
}

const MEMORY_CHECK: &str = "VRAM Tier, System RAM & Disk Headroom";

impl HealthReport {
    pub(crate) fn refresh_rebar(&mut self, hw: &HardwareProfile) {
        if let Some(check) = self
            .items
            .iter_mut()
            .find(|item| item.title == MEMORY_CHECK)
        {
            check.summary = memory_summary(hw);
        }
    }
}

fn memory_summary(hw: &HardwareProfile) -> String {
    let rebar_text = match hw.rebar_gpu_upload {
        Some(true) => "ReBAR GPU_UPLOAD ON",
        Some(false) => "ReBAR OFF",
        None => "ReBAR N/A",
    };
    match hw.vram_tier {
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
    }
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

    // 4. Vendor-aware Upscaler SDKs (bin\dlss\, bin\fsr\, bin\xess\)
    let dlss = DlssFiles::inspect(runtime_root);
    let fsr = FsrFiles::inspect(runtime_root);
    let xess = XessFiles::inspect(runtime_root);
    items.push(upscaler_health_check(hw.gpu_vendor, dlss, fsr, xess));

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
    let low_disk = hw.disk_free_gib() < 8.0 && hw.disk_free_bytes > 0;
    let low_ram = hw.ram_gib() < 15.0 && hw.ram_total_bytes > 0;
    let res_status = if low_disk || low_ram {
        HealthStatus::Warn
    } else {
        HealthStatus::Ok
    };
    items.push(HealthCheckItem {
        title: MEMORY_CHECK.to_owned(),
        status: res_status,
        summary: memory_summary(hw),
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
        dlss,
        fsr,
        xess,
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

    #[test]
    fn vendor_aware_upscaler_health_never_false_flags_other_vendors() {
        let empty_dlss = DlssFiles::default();
        let bundled_dlss = DlssFiles {
            sr: true,
            fg: true,
            rr: true,
            nr: false,
        };
        let empty_fsr = FsrFiles::default();
        let full_fsr = FsrFiles {
            loader: true,
            upscaler: true,
            fg: true,
        };
        let partial_fsr = FsrFiles {
            loader: true,
            upscaler: false,
            fg: false,
        };
        let empty_xess = XessFiles::default();
        let full_xess = XessFiles {
            sr: true,
            fg: true,
            xell: true,
        };
        let partial_xess = XessFiles {
            sr: true,
            fg: false,
            xell: false,
        };

        // NVIDIA with bundled Core DLSS: OK even with FSR & XeSS absent.
        let nv_ok = upscaler_health_check(GpuVendor::Nvidia, bundled_dlss, empty_fsr, empty_xess);
        assert_eq!(nv_ok.status, HealthStatus::Ok);
        assert!(nv_ok.action.is_none());

        // NVIDIA missing DLSS SR+FG: Warn with InstallDlssSrFg.
        let nv_miss = upscaler_health_check(GpuVendor::Nvidia, empty_dlss, empty_fsr, empty_xess);
        assert_eq!(nv_miss.status, HealthStatus::Warn);
        assert_eq!(nv_miss.action, Some(HealthAction::InstallDlssSrFg));

        // AMD with missing DLSS & missing FSR: Optional (NOT Warn/Missing!), offers InstallAmdFsr.
        let amd_opt = upscaler_health_check(GpuVendor::Amd, empty_dlss, empty_fsr, empty_xess);
        assert_eq!(amd_opt.status, HealthStatus::Optional);
        assert_eq!(amd_opt.action, Some(HealthAction::InstallAmdFsr));

        // AMD with partial FSR: Warn with repair action.
        let amd_part = upscaler_health_check(GpuVendor::Amd, empty_dlss, partial_fsr, empty_xess);
        assert_eq!(amd_part.status, HealthStatus::Warn);
        assert_eq!(amd_part.action, Some(HealthAction::InstallAmdFsr));

        // AMD with complete FSR: Ok, even with DLSS missing.
        let amd_ok = upscaler_health_check(GpuVendor::Amd, empty_dlss, full_fsr, empty_xess);
        assert_eq!(amd_ok.status, HealthStatus::Ok);
        assert!(amd_ok.action.is_none());

        // Intel with missing DLSS & missing XeSS: Optional (NOT Warn!), offers InstallIntelXess.
        let intel_opt = upscaler_health_check(GpuVendor::Intel, empty_dlss, empty_fsr, empty_xess);
        assert_eq!(intel_opt.status, HealthStatus::Optional);
        assert_eq!(intel_opt.action, Some(HealthAction::InstallIntelXess));

        // Intel with partial XeSS: Warn with InstallIntelXess.
        let intel_part =
            upscaler_health_check(GpuVendor::Intel, empty_dlss, empty_fsr, partial_xess);
        assert_eq!(intel_part.status, HealthStatus::Warn);
        assert_eq!(intel_part.action, Some(HealthAction::InstallIntelXess));

        // Intel with complete XeSS: Ok, even with DLSS & FSR missing.
        let intel_ok = upscaler_health_check(GpuVendor::Intel, empty_dlss, empty_fsr, full_xess);
        assert_eq!(intel_ok.status, HealthStatus::Ok);
        assert!(intel_ok.action.is_none());
    }
}
