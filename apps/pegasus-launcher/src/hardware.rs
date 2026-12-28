//! Live PC hardware probe via DXGI (`IDXGIFactory4` / `IDXGIAdapter3`), D3D12 ReBAR
//! (`GPUUploadHeapSupported`), `CPUID` (`CLZERO` & AVX-512), `GlobalMemoryStatusEx`, and disk free space.

use std::path::Path;

use windows::Win32::Foundation::LUID;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS16, D3D12_FEATURE_DATA_D3D12_OPTIONS16, D3D12CreateDevice,
    ID3D12Device,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
    DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter1, IDXGIAdapter3, IDXGIFactory4,
};
use windows::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_core::{Interface, PCWSTR};

use crate::runtime::to_wide_null;

/// GPU vendor classification from PCI Vendor ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Other(u32),
}

impl GpuVendor {
    pub fn from_pci_id(vendor_id: u32) -> Self {
        match vendor_id {
            0x10DE => Self::Nvidia,
            0x1002 | 0x1022 => Self::Amd,
            0x8086 => Self::Intel,
            other => Self::Other(other),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Nvidia => "NVIDIA",
            Self::Amd => "AMD",
            Self::Intel => "Intel",
            Self::Other(_) => "Unknown GPU",
        }
    }
}

/// PegasusVI VRAM operational tier matching Pass 7C (`>= 20 GiB`) and Pass 9 (`< 10 GiB`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramTier {
    /// `>= 20 GiB` VRAM — unlocks High-VRAM Resident Mode (RTX 5090 / 4090 / 3090 / 7900 XTX).
    HighVramResident24G,
    /// `10..20 GiB` VRAM — standard high-performance profile.
    Standard,
    /// `< 10 GiB` VRAM — Pass 9 8 GB Survival Kit auto-engages.
    LowVramSurvival8G,
}

impl VramTier {
    pub fn classify(dedicated_vram_bytes: u64) -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        if dedicated_vram_bytes >= 20 * GIB {
            Self::HighVramResident24G
        } else if dedicated_vram_bytes >= 10 * GIB {
            Self::Standard
        } else {
            Self::LowVramSurvival8G
        }
    }

    pub fn allows_high_vram_resident(self) -> bool {
        matches!(self, Self::HighVramResident24G)
    }

    pub fn badge_label(self) -> &'static str {
        match self {
            Self::HighVramResident24G => "24 GB+ RESIDENT READY",
            Self::Standard => "STANDARD VRAM",
            Self::LowVramSurvival8G => "8 GB SURVIVAL AUTO",
        }
    }
}

#[derive(Debug, Clone)]
pub struct HardwareProfile {
    pub gpu_name: String,
    pub gpu_vendor: GpuVendor,
    pub vram_total_bytes: u64,
    pub vram_budget_bytes: u64,
    pub vram_usage_bytes: u64,
    pub rebar_gpu_upload: Option<bool>,
    // Only the initial live profile has a pending adapter. Never saved or reported.
    pub(crate) pending_rebar: Option<LUID>,
    pub vram_tier: VramTier,
    pub cpu_vendor: String,
    pub cpu_brand: String,
    pub cpu_threads: usize,
    pub has_avx512: bool,
    pub has_clzero: bool,
    pub ram_total_bytes: u64,
    pub ram_avail_bytes: u64,
    pub pagefile_total_bytes: u64,
    pub disk_free_bytes: u64,
}

impl HardwareProfile {
    pub fn probe(runtime_root: &Path) -> Self {
        Self::inspect(runtime_root, false)
    }

    pub(crate) fn probe_for_window(runtime_root: &Path) -> Self {
        Self::inspect(runtime_root, true)
    }

    fn inspect(runtime_root: &Path, defer_rebar: bool) -> Self {
        let gpu = probe_gpu(defer_rebar);
        let cpu = probe_cpu();
        let (ram_total, ram_avail, pagefile_total) = probe_memory();
        let disk_free = probe_disk_free(runtime_root);
        let vram_tier = VramTier::classify(gpu.vram_total_bytes);

        Self {
            gpu_name: gpu.name,
            gpu_vendor: gpu.vendor,
            vram_total_bytes: gpu.vram_total_bytes,
            vram_budget_bytes: gpu.vram_budget_bytes,
            vram_usage_bytes: gpu.vram_usage_bytes,
            rebar_gpu_upload: gpu.rebar_gpu_upload,
            pending_rebar: gpu.pending_rebar,
            vram_tier,
            cpu_vendor: cpu.vendor,
            cpu_brand: cpu.brand,
            cpu_threads: std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(8),
            has_avx512: cpu.has_avx512,
            has_clzero: cpu.has_clzero,
            ram_total_bytes: ram_total,
            ram_avail_bytes: ram_avail,
            pagefile_total_bytes: pagefile_total,
            disk_free_bytes: disk_free,
        }
    }

    /// Reopen exactly the selected adapter on this thread. Enumeration order can
    /// change between first paint and the advisory check (e.g. a dock disconnect).
    pub(crate) fn probe_rebar(&self) -> Option<bool> {
        let luid = self.pending_rebar?;
        // SAFETY: The factory, adapter and device all stay on this thread.
        let adapter: IDXGIAdapter1 = unsafe {
            CreateDXGIFactory1::<IDXGIFactory4>()
                .ok()?
                .EnumAdapterByLuid(luid)
                .ok()?
        };
        gpu_upload_supported(&adapter)
    }

    pub fn vram_gib(&self) -> f64 {
        self.vram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn ram_gib(&self) -> f64 {
        self.ram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn disk_free_gib(&self) -> f64 {
        self.disk_free_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn short_gpu_badge(&self) -> String {
        let name = self
            .gpu_name
            .replace("NVIDIA GeForce ", "")
            .replace("AMD Radeon ", "")
            .replace("Intel(R) Arc(TM) ", "Arc ");
        // DXGI reports slightly less than marketing VRAM (e.g. 31.4 GiB for a 32 GB RTX 5090);
        // round upward to whole GB for clean hardware badges while exact GiB is shown in details.
        let vram_gb = self.vram_gib().ceil() as u64;
        format!("{name} · {vram_gb} GB")
    }
}

struct GpuProbe {
    name: String,
    vendor: GpuVendor,
    vram_total_bytes: u64,
    vram_budget_bytes: u64,
    vram_usage_bytes: u64,
    rebar_gpu_upload: Option<bool>,
    pending_rebar: Option<LUID>,
}

fn probe_gpu(defer_rebar: bool) -> GpuProbe {
    let fallback = GpuProbe {
        name: "Direct3D12 Adapter".to_owned(),
        vendor: GpuVendor::Other(0),
        vram_total_bytes: 0,
        vram_budget_bytes: 0,
        vram_usage_bytes: 0,
        rebar_gpu_upload: None,
        pending_rebar: None,
    };

    // SAFETY: Standard DXGI read-only adapter enumeration.
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
            return fallback;
        };
        let mut best: Option<(IDXGIAdapter1, GpuProbe)> = None;
        for idx in 0..16u32 {
            let Ok(adapter) = factory.EnumAdapters1(idx) else {
                break;
            };
            let Ok(desc) = adapter.GetDesc1() else {
                continue;
            };
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                continue;
            }
            let end = desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..end])
                .trim()
                .to_owned();
            let vram = desc.DedicatedVideoMemory as u64;
            let vendor = GpuVendor::from_pci_id(desc.VendorId);

            let (budget, usage) = if let Ok(ad3) = adapter.cast::<IDXGIAdapter3>() {
                let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                if ad3
                    .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
                    .is_ok()
                {
                    (info.Budget, info.CurrentUsage)
                } else {
                    (vram, 0)
                }
            } else {
                (vram, 0)
            };

            let candidate = GpuProbe {
                name,
                vendor,
                vram_total_bytes: vram,
                vram_budget_bytes: budget,
                vram_usage_bytes: usage,
                rebar_gpu_upload: None,
                pending_rebar: defer_rebar.then_some(desc.AdapterLuid),
            };

            let replace = match &best {
                None => true,
                Some((_, cur)) => candidate.vram_total_bytes > cur.vram_total_bytes,
            };
            if replace {
                best = Some((adapter, candidate));
            }
        }

        let Some((adapter, mut chosen)) = best else {
            return fallback;
        };

        if !defer_rebar {
            chosen.rebar_gpu_upload = gpu_upload_supported(&adapter);
        }
        chosen
    }
}

fn gpu_upload_supported(adapter: &IDXGIAdapter1) -> Option<bool> {
    // SAFETY: The adapter is live and Options16 is initialized with its exact size.
    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, &mut dev).ok()?;
        let mut opts16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
        dev?.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS16,
            (&raw mut opts16).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>() as u32,
        )
        .ok()?;
        Some(opts16.GPUUploadHeapSupported.as_bool())
    }
}

struct CpuProbe {
    vendor: String,
    brand: String,
    has_avx512: bool,
    has_clzero: bool,
}

fn probe_cpu() -> CpuProbe {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};

        // SAFETY: `CPUID` is universally available on all x86-64 CPUs.
        let (vendor, max_std, has_avx512) = unsafe {
            let l0 = __cpuid(0);
            let mut vbytes = [0u8; 12];
            vbytes[0..4].copy_from_slice(&l0.ebx.to_le_bytes());
            vbytes[4..8].copy_from_slice(&l0.edx.to_le_bytes());
            vbytes[8..12].copy_from_slice(&l0.ecx.to_le_bytes());
            let vendor = String::from_utf8_lossy(&vbytes).trim().to_owned();

            let l1 = __cpuid(1);
            let osxsave = (l1.ecx & (1 << 27)) != 0;
            let mut avx512 = false;
            if l0.eax >= 7 && osxsave {
                let l7 = __cpuid_count(7, 0);
                let hw_avx512f = (l7.ebx & (1 << 16)) != 0;
                if hw_avx512f {
                    let xcr0 = _xgetbv(0);
                    // OS enabled XMM (bit 1), YMM (bit 2), opmask (bit 5), ZMM_Hi256 (bit 6), Hi16_ZMM (bit 7).
                    avx512 = (xcr0 & 0xE6) == 0xE6;
                }
            }
            (vendor, l0.eax, avx512)
        };
        let _ = max_std;

        let (brand, has_clzero) = {
            let ext_max = __cpuid(0x8000_0000).eax;
            let mut brand_bytes = Vec::with_capacity(48);
            if ext_max >= 0x8000_0004 {
                for leaf in 0x8000_0002..=0x8000_0004 {
                    let r = __cpuid(leaf);
                    brand_bytes.extend_from_slice(&r.eax.to_le_bytes());
                    brand_bytes.extend_from_slice(&r.ebx.to_le_bytes());
                    brand_bytes.extend_from_slice(&r.ecx.to_le_bytes());
                    brand_bytes.extend_from_slice(&r.edx.to_le_bytes());
                }
            }
            let raw_brand = String::from_utf8_lossy(&brand_bytes)
                .trim_matches('\0')
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            let brand = if raw_brand.is_empty() {
                "x86-64 Processor".to_owned()
            } else {
                raw_brand
            };
            let has_clzero = if ext_max >= 0x8000_0008 {
                (__cpuid(0x8000_0008).ebx & 1) != 0
            } else {
                false
            };
            (brand, has_clzero)
        };

        CpuProbe {
            vendor,
            brand,
            has_avx512,
            has_clzero,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        CpuProbe {
            vendor: "Unknown".to_owned(),
            brand: "Processor".to_owned(),
            has_avx512: false,
            has_clzero: false,
        }
    }
}

fn probe_memory() -> (u64, u64, u64) {
    let mut mem = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: `mem.dwLength` is properly initialized.
    if unsafe { GlobalMemoryStatusEx(&mut mem) }.is_ok() {
        (mem.ullTotalPhys, mem.ullAvailPhys, mem.ullTotalPageFile)
    } else {
        (0, 0, 0)
    }
}

fn probe_disk_free(path: &Path) -> u64 {
    let dir = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or(Path::new("."))
    };
    let wide = to_wide_null(dir.as_os_str());
    let mut free_avail = 0u64;
    // SAFETY: `wide` is NUL-terminated UTF-16.
    if unsafe { GetDiskFreeSpaceExW(PCWSTR(wide.as_ptr()), Some(&mut free_avail), None, None) }
        .is_ok()
    {
        free_avail
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "timing only; run alone in a fresh process"]
    fn time_startup_gpu() {
        use std::time::Instant;
        for _ in 0..3 {
            let start = Instant::now();
            let adapter = probe_gpu(true);
            let dxgi = start.elapsed();
            let start = Instant::now();
            let full = probe_gpu(false);
            let full_elapsed = start.elapsed();
            assert_eq!(adapter.vendor, full.vendor);
            assert_eq!(adapter.vram_total_bytes, full.vram_total_bytes);
            assert!(adapter.rebar_gpu_upload.is_none() && full.pending_rebar.is_none());
            eprintln!("DXGI={dxgi:.2?} full={full_elapsed:.2?}");
        }
    }

    #[test]
    fn vram_tier_boundaries_match_pass7c_and_pass9() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(VramTier::classify(8 * GIB), VramTier::LowVramSurvival8G);
        assert_eq!(VramTier::classify(9 * GIB), VramTier::LowVramSurvival8G);
        assert_eq!(VramTier::classify(10 * GIB), VramTier::Standard);
        assert_eq!(VramTier::classify(16 * GIB), VramTier::Standard);
        assert_eq!(VramTier::classify(19 * GIB), VramTier::Standard);
        assert_eq!(VramTier::classify(20 * GIB), VramTier::HighVramResident24G);
        assert_eq!(VramTier::classify(32 * GIB), VramTier::HighVramResident24G);
        assert!(!VramTier::Standard.allows_high_vram_resident());
        assert!(VramTier::HighVramResident24G.allows_high_vram_resident());
    }

    #[test]
    fn pci_vendor_mapping() {
        assert_eq!(GpuVendor::from_pci_id(0x10DE), GpuVendor::Nvidia);
        assert_eq!(GpuVendor::from_pci_id(0x1002), GpuVendor::Amd);
        assert_eq!(GpuVendor::from_pci_id(0x8086), GpuVendor::Intel);
    }
}
