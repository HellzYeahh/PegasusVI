//! Cached host PC hardware specifications for the Extended F2 Stats HUD.
//!
//! All registry, CPUID, SMBIOS (`GetSystemFirmwareTable(RSMB)`), `GlobalMemoryStatusEx`,
//! and DXGI adapter queries run once and cache in a `OnceLock`, imposing zero per-frame
//! or per-refresh syscall overhead.

use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub(crate) struct HardwareSpecs {
    pub(crate) cpu_brand: String,
    pub(crate) base_mhz: u32,
    pub(crate) threads: usize,
    pub(crate) ram_gb: f64,
    pub(crate) ram_smbios: Option<(u32, u32)>,
    pub(crate) gpu: Option<(String, u64)>,
}

/// Returns a cloned snapshot of the cached host PC hardware specifications.
pub(crate) fn snapshot() -> HardwareSpecs {
    cached().clone()
}

fn cached() -> &'static HardwareSpecs {
    static SPECS: OnceLock<HardwareSpecs> = OnceLock::new();
    SPECS.get_or_init(|| {
        let key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0";
        let cpu_raw = registry_string(key, "ProcessorNameString")
            .or_else(cpuid_brand)
            .unwrap_or_else(|| "UNKNOWN CPU".to_owned());
        let base_mhz = registry_dword(key, "~MHz").unwrap_or(0);
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let total_phys = pc_total_phys_ram();
        let ram_gb = if total_phys > 0 {
            total_phys as f64 / f64::from(1u32 << 30)
        } else {
            0.0
        };
        let ram_smbios = smbios_memory();
        let gpu = resolve_gpu();
        HardwareSpecs {
            cpu_brand: short_cpu(&cpu_raw),
            base_mhz,
            threads,
            ram_gb,
            ram_smbios,
            gpu,
        }
    })
}

/// Returns the four hardware spec footer lines, each truncated to at most `columns` characters.
pub(crate) fn lines(columns: usize) -> [String; 4] {
    let s = cached();
    let cpu_clock = if s.base_mhz > 0 {
        format!(
            "CPU {:.2} GHZ  {} THREADS",
            f64::from(s.base_mhz) / 1000.0,
            s.threads
        )
    } else {
        format!("CPU {} THREADS", s.threads)
    };
    let ram = match s.ram_smbios {
        Some((speed, sticks)) if speed > 0 => {
            format!("RAM {:.0} GB  {speed} MT/S  {sticks} STICKS", s.ram_gb)
        }
        Some((_, sticks)) => format!("RAM {:.0} GB  {sticks} STICKS", s.ram_gb),
        None => format!("RAM {:.0} GB", s.ram_gb),
    };
    let gpu = match &s.gpu {
        Some((name, vram)) => format_gpu_line(name, *vram, columns),
        None => "GPU UNKNOWN".to_owned(),
    };
    let mut out = [format!("CPU {}", s.cpu_brand), cpu_clock, ram, gpu];
    for line in &mut out {
        if line.chars().count() > columns {
            *line = line.chars().take(columns).collect();
        }
    }
    out
}

/// Filters `s` to clean printable ASCII characters for the overlay spec line.
fn drawable(s: &str) -> String {
    let kept: String = s
        .to_ascii_uppercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || ".-/()+,_:%".contains(c) {
                c
            } else {
                ' '
            }
        })
        .collect();
    kept.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Simplifies a processor brand string into a compact uppercase overlay line.
fn short_cpu(name: &str) -> String {
    let mut s = name.to_ascii_uppercase();
    for cut in [
        "(R)",
        "(TM)",
        " CPU",
        " PROCESSOR",
        " WITH RADEON GRAPHICS",
        " W/ RADEON GRAPHICS",
    ] {
        s = s.replace(cut, "");
    }
    if let Some(at) = s.find(" @ ") {
        s.truncate(at);
    }
    drawable(&s)
}

fn format_gpu_line(name: &str, vram_bytes: u64, columns: usize) -> String {
    let suffix = format!("  {:.0} GB", vram_bytes as f64 / f64::from(1u32 << 30));
    let prefix = "GPU ";
    let budget = columns.saturating_sub(prefix.len() + suffix.len());
    if name.chars().count() > budget && budget > 0 {
        let short_name: String = name.chars().take(budget).collect();
        format!("{prefix}{}{suffix}", short_name.trim_end())
    } else {
        format!("{prefix}{name}{suffix}")
    }
}

fn short_gpu(name: &str) -> String {
    let s = name
        .to_ascii_uppercase()
        .replace("NVIDIA ", "")
        .replace("AMD ", "")
        .replace("(R)", "")
        .replace("(TM)", "");
    drawable(&s)
}

#[cfg(all(target_arch = "x86_64"))]
fn cpuid_brand() -> Option<String> {
    use std::arch::x86_64::__cpuid;
    let max_ext = __cpuid(0x8000_0000).eax;
    if max_ext < 0x8000_0004 {
        return None;
    }
    let mut bytes = [0u8; 48];
    for (i, leaf) in [0x8000_0002u32, 0x8000_0003, 0x8000_0004]
        .into_iter()
        .enumerate()
    {
        let r = __cpuid(leaf);
        let base = i * 16;
        bytes[base..base + 4].copy_from_slice(&r.eax.to_le_bytes());
        bytes[base + 4..base + 8].copy_from_slice(&r.ebx.to_le_bytes());
        bytes[base + 8..base + 12].copy_from_slice(&r.ecx.to_le_bytes());
        bytes[base + 12..base + 16].copy_from_slice(&r.edx.to_le_bytes());
    }
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let text = String::from_utf8_lossy(&bytes[..end]).trim().to_owned();
    (!text.is_empty()).then_some(text)
}

#[cfg(not(all(target_arch = "x86_64")))]
fn cpuid_brand() -> Option<String> {
    None
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

fn registry_string(key: &str, value: &str) -> Option<String> {
    use windows_sys::Win32::System::Registry as reg;
    let (key_w, val_w) = (wide(key), wide(value));
    let mut buffer = [0u16; 256];
    let mut byte_cap = std::mem::size_of_val(&buffer) as u32;
    // SAFETY: NUL-terminated UTF-16 names and a valid byte capacity for `buffer`.
    let status = unsafe {
        reg::RegGetValueW(
            reg::HKEY_LOCAL_MACHINE,
            key_w.as_ptr(),
            val_w.as_ptr(),
            reg::RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut byte_cap,
        )
    };
    if status != 0 {
        return None;
    }
    let n = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
    Some(String::from_utf16_lossy(&buffer[..n]))
}

fn registry_dword(key: &str, value: &str) -> Option<u32> {
    use windows_sys::Win32::System::Registry as reg;
    let (key_w, val_w) = (wide(key), wide(value));
    let mut out = 0u32;
    let mut byte_cap = std::mem::size_of::<u32>() as u32;
    // SAFETY: NUL-terminated UTF-16 names and 4-byte output buffer.
    let status = unsafe {
        reg::RegGetValueW(
            reg::HKEY_LOCAL_MACHINE,
            key_w.as_ptr(),
            val_w.as_ptr(),
            reg::RRF_RT_REG_DWORD,
            std::ptr::null_mut(),
            (&raw mut out).cast(),
            &mut byte_cap,
        )
    };
    (status == 0).then_some(out)
}

fn pc_total_phys_ram() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain POD struct filled by GlobalMemoryStatusEx.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: sized structure.
    if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
        pegasus_core::sim::clamp_physical_ram(m.ullTotalPhys, m.ullAvailPhys).0
    } else {
        0
    }
}

fn smbios_memory() -> Option<(u32, u32)> {
    memory_devices(smbios_tables()?.get(8..)?)
}

fn smbios_tables() -> Option<Vec<u8>> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemFirmwareTable, RSMB};
    // SAFETY: size query followed by read into a buffer of that size.
    let size = unsafe { GetSystemFirmwareTable(RSMB, 0, std::ptr::null_mut(), 0) };
    if size < 8 {
        return None;
    }
    let mut raw_smbios = vec![0u8; size as usize];
    // SAFETY: as above.
    let got = unsafe { GetSystemFirmwareTable(RSMB, 0, raw_smbios.as_mut_ptr(), size) };
    raw_smbios.truncate(got.min(size) as usize);
    Some(raw_smbios)
}

/// Parses SMBIOS Type 17 memory device tables (after the 8-byte RSMB header) into `(mt_s, sticks)`.
fn memory_devices(tables: &[u8]) -> Option<(u32, u32)> {
    let word = |s: &[u8], at: usize| {
        s.get(at..at + 2)
            .map(|b| u32::from(u16::from_le_bytes([b[0], b[1]])))
    };
    let dword = |s: &[u8], at: usize| {
        s.get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let (mut at, mut sticks, mut speed) = (0usize, 0u32, 0u32);
    while at + 4 <= tables.len() {
        let (kind, length) = (tables[at], usize::from(tables[at + 1]));
        if length < 4 || at + length > tables.len() {
            break;
        }
        let s = &tables[at..at + length];
        if kind == 17 {
            let size = word(s, 0x0C).unwrap_or(0);
            if size != 0 && size != 0xFFFF {
                sticks += 1;
                let read_speed = |short: usize, long: usize| match word(s, short).unwrap_or(0) {
                    0xFFFF => dword(s, long).unwrap_or(0),
                    v => v,
                };
                let configured = if length >= 0x22 {
                    read_speed(0x20, 0x58)
                } else {
                    0
                };
                let rated = read_speed(0x15, 0x54);
                let this = if configured != 0 && configured != 0xFFFF {
                    configured
                } else {
                    rated
                };
                if this != 0xFFFF {
                    speed = speed.max(this);
                }
            }
        }
        if kind == 127 {
            break;
        }
        let mut end = at + length;
        while end + 1 < tables.len() && !(tables[end] == 0 && tables[end + 1] == 0) {
            end += 1;
        }
        at = end + 2;
    }
    (sticks > 0).then_some((speed, sticks))
}

fn resolve_gpu() -> Option<(String, u64)> {
    if let Some((desc, vram)) = crate::host::host().and_then(|h| h.adapter_desc()) {
        return Some((short_gpu(&desc), vram));
    }
    // Lightweight DXGI factory adapter-0 lookup when queried outside an active Host (e.g. unit tests).
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
    // SAFETY: plain DXGI factory enumeration of adapter 0.
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.ok()?;
    // SAFETY: plain adapter enumeration.
    let adapter = unsafe { factory.EnumAdapters1(0) }.ok()?;
    // SAFETY: plain adapter descriptor query.
    let adapter_desc = unsafe { adapter.GetDesc1() }.ok()?;
    let n = adapter_desc
        .Description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(adapter_desc.Description.len());
    let name = String::from_utf16_lossy(&adapter_desc.Description[..n]);
    Some((
        short_gpu(&name),
        pegasus_core::sim::clamp_vram_dedicated(adapter_desc.DedicatedVideoMemory as u64),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_cpu_strips_noise_and_formats_cleanly() {
        assert_eq!(
            short_cpu("AMD Ryzen 7 5800X 8-Core Processor           "),
            "AMD RYZEN 7 5800X 8-CORE"
        );
        assert_eq!(
            short_cpu("Intel(R) Core(TM) i9-14900K CPU @ 3.20GHz"),
            "INTEL CORE I9-14900K"
        );
        assert_eq!(
            short_gpu("NVIDIA GeForce RTX 4070 [x]"),
            "GEFORCE RTX 4070 X"
        );
    }

    #[test]
    fn memory_devices_parses_smbios_type_17() {
        let mut t = Vec::new();
        for size in [16384u16, 0, 16384] {
            let mut s = vec![0u8; 0x28];
            s[0] = 17;
            s[1] = 0x28;
            s[0x0C..0x0E].copy_from_slice(&size.to_le_bytes());
            s[0x15..0x17].copy_from_slice(&6000u16.to_le_bytes());
            s[0x20..0x22].copy_from_slice(&5600u16.to_le_bytes());
            t.extend(s);
            t.extend([b'A', 0, 0]);
        }
        t.extend([127, 4, 0, 0, 0, 0]);
        assert_eq!(memory_devices(&t), Some((5600, 2)));
    }

    #[test]
    fn this_pc_specs_populate_cleanly() {
        let out = lines(38);
        assert!(out[0].starts_with("CPU "), "cpu brand: {:?}", out[0]);
        assert!(
            out[0].len() > 6,
            "cpu brand unexpectedly short: {:?}",
            out[0]
        );
        assert!(out[1].contains("THREADS"), "cpu threads: {:?}", out[1]);
        assert!(
            out[2].starts_with("RAM ") && out[2].contains("GB"),
            "ram line: {:?}",
            out[2]
        );
        assert!(
            out[3].starts_with("GPU ") && out[3].contains("GB"),
            "gpu line: {:?}",
            out[3]
        );
    }

    #[test]
    fn long_gpu_name_preserves_vram_gb_within_columns() {
        let line = format_gpu_line("MICROSOFT BASIC RENDER DRIVER", 0, 38);
        assert!(line.starts_with("GPU "), "line={line:?}");
        assert!(line.ends_with("  0 GB"), "line={line:?}");
        assert!(line.chars().count() <= 38, "line={line:?}");
    }
}
