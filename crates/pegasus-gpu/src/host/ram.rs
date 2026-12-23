//! How much physical memory the system has free, and what the host's
//! caches in system memory do about it: idle copies are let go sooner when
//! memory is short, and new optional copies are refused under a floor.

/// System-wide Windows virtual commit usage, limit, and remaining spare bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CommitStatus {
    pub(crate) committed: u64,
    pub(crate) limit: u64,
    pub(crate) spare: u64,
}

/// Reads system-wide virtual commit usage and limit via `K32GetPerformanceInfo`.
pub(crate) fn commit_status() -> Option<CommitStatus> {
    use windows_sys::Win32::System::ProcessStatus as status;
    let bytes = std::mem::size_of::<status::PERFORMANCE_INFORMATION>() as u32;
    let mut perf = status::PERFORMANCE_INFORMATION {
        cb: bytes,
        ..Default::default()
    };
    // SAFETY: `perf` is writable and `bytes` is its size.
    let ok = unsafe { status::K32GetPerformanceInfo(&mut perf, bytes) } != 0;
    if !ok || perf.PageSize == 0 || perf.CommitLimit == 0 {
        return None;
    }
    let page = perf.PageSize as u64;
    let committed = (perf.CommitTotal as u64).saturating_mul(page);
    let limit = (perf.CommitLimit as u64).saturating_mul(page);
    let real_total_phys = raw_memory_status()
        .map_or((perf.PhysicalTotal as u64).saturating_mul(page), |s| {
            s.ullTotalPhys
        });
    let proc_commit = if pegasus_core::sim::envelope().active {
        super::commit_bytes()
    } else {
        0
    };
    let (committed, sim_limit) =
        pegasus_core::sim::clamp_commit_for_process(committed, limit, real_total_phys, proc_commit);
    Some(CommitStatus {
        committed,
        limit: sim_limit,
        spare: sim_limit.saturating_sub(committed),
    })
}

/// Free physical memory in bytes, or `None` if the system does not say.
pub(crate) fn available_physical_ram() -> Option<u64> {
    memory_status().map(|s| s.ullAvailPhys)
}

/// Total installed physical memory in bytes, or `None` if the system does not say.
pub(crate) fn total_physical_ram() -> Option<u64> {
    memory_status().map(|s| s.ullTotalPhys)
}

fn raw_memory_status() -> Option<windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: a plain structure the call fills in; all zero is a valid value.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: `status` is sized for the call and lives through it.
    let filled = unsafe { GlobalMemoryStatusEx(&mut status) };
    (filled != 0).then_some(status)
}

fn memory_status() -> Option<windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX> {
    let mut status = raw_memory_status()?;
    if !pegasus_core::sim::envelope().active {
        return Some(status);
    }
    let real_total = status.ullTotalPhys;
    let proc_resident = super::resident_private_bytes();
    let proc_commit = super::commit_bytes();
    let (sim_total, sim_avail) = pegasus_core::sim::clamp_physical_ram_for_process(
        real_total,
        status.ullAvailPhys,
        proc_resident,
    );
    status.ullTotalPhys = sim_total;
    status.ullAvailPhys = sim_avail;
    status.ullAvailPageFile = pegasus_core::sim::clamp_avail_pagefile_for_process(
        status.ullAvailPageFile,
        status.ullTotalPageFile,
        real_total,
        proc_commit,
    );
    Some(status)
}

/// How long, in milliseconds, a cache in system memory (the loose shadows)
/// may sit unused before it is let go, given the free physical memory:
/// 10 s normally, 5 s under 4 GiB free, 2 s under 2 GiB. Unknown free
/// memory counts as normal.
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    match avail_phys {
        Some(free) if free < 2 * GIB => 2_000,
        Some(free) if free < 4 * GIB => 5_000,
        _ => 10_000,
    }
}

/// The floor in MiB when `PEGASUS_HOST_RAM_FLOOR_MB` is unset or unreadable.
const DEFAULT_FLOOR_MIB: u64 = 768;
/// The highest floor taken from the setting (64 TiB in MiB).
const FLOOR_CAP_MIB: u64 = 1 << 26;

/// Reads a floor setting: a whole number of MiB, spaces allowed around it,
/// capped at [`FLOOR_CAP_MIB`]; anything else gives the default.
fn parse_floor(setting: Option<&str>) -> u64 {
    let parsed = setting.and_then(|text| text.trim().parse::<u64>().ok());
    parsed.unwrap_or(DEFAULT_FLOOR_MIB).min(FLOOR_CAP_MIB)
}

/// The free memory, in MiB, below which no new optional host copy is made
/// (`PEGASUS_HOST_RAM_FLOOR_MB`; 0 turns the check off). Read once.
fn floor_mib() -> u64 {
    static READ_ONCE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *READ_ONCE.get_or_init(|| {
        let setting = pegasus_core::env::var("PEGASUS_HOST_RAM_FLOOR_MB").ok();
        parse_floor(setting.as_deref())
    })
}

/// Whether `free` bytes clear a floor of `floor` MiB. No floor, or not
/// knowing what is free, lets the copy be made.
fn clears_floor(free_bytes: Option<u64>, floor: u64) -> bool {
    match free_bytes {
        _ if floor == 0 => true,
        None => true,
        Some(bytes) => bytes >> 20 >= floor,
    }
}

/// Whether a new optional host copy of card memory may be made now.
pub(crate) fn host_memory_ok() -> bool {
    clears_floor(available_physical_ram(), floor_mib())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_floor_setting_is_whole_mebibytes_with_a_default() {
        assert_eq!(parse_floor(None), 768);
        assert_eq!(parse_floor(Some("512")), 512);
        assert_eq!(parse_floor(Some(" 0 ")), 0);
        assert_eq!(parse_floor(Some("soon")), 768);
        assert_eq!(parse_floor(Some("99999999999")), 1 << 26);
    }

    #[test]
    fn memory_below_the_floor_is_no_room() {
        // 147 MiB free was the state a run died in.
        assert!(!clears_floor(Some(147 << 20), 768));
        assert!(clears_floor(Some(768 << 20), 768));
        assert!(!clears_floor(Some((768 << 20) - (1 << 20)), 768));
    }

    #[test]
    fn unknown_memory_or_no_floor_is_room() {
        assert!(clears_floor(None, 768));
        assert!(clears_floor(Some(0), 0));
        assert!(clears_floor(None, 0));
    }

    #[test]
    fn idle_time_shortens_as_memory_runs_out() {
        const GIB: u64 = 1 << 30;
        assert_eq!(ram_idle_ms(None), 10_000);
        assert_eq!(ram_idle_ms(Some(8 * GIB)), 10_000);
        assert_eq!(ram_idle_ms(Some(4 * GIB)), 10_000);
        assert_eq!(ram_idle_ms(Some(4 * GIB - 1)), 5_000);
        assert_eq!(ram_idle_ms(Some(2 * GIB)), 5_000);
        assert_eq!(ram_idle_ms(Some(2 * GIB - 1)), 2_000);
        assert_eq!(ram_idle_ms(Some(0)), 2_000);
    }
}
