//! `AnvilSim` — Clean-room simulated mid-range hardware envelope hooks.
//!
//! Parses optional `PEGASUS_SIM_*` / `PEGASUS_BAR_UPLOAD` environment variables
//! once via [`OnceLock`] so a high-end development rig can faithfully exercise
//! constrained VRAM (e.g. 8 GiB / 12 GiB), constrained system RAM / commit limit
//! (e.g. 16 GiB), and non-ReBAR (`GPUUploadHeapSupported = false`) code paths
//! with zero runtime cost when unset.
//!
//! Crucial invariant: `AnvilSim` clamps **reported capacities and budgets only**
//! (dedicated VRAM, DXGI local budget, physical RAM total/available, virtual
//! commit limit, ReBAR capability). Actual GPU `CurrentUsage` and committed
//! bytes remain 100% real so real memory pressure triggers authentically.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// Coined telemetry identity for the PegasusVI simulated hardware envelope.
pub const SUBSYSTEM_IDENTITY: &str = "AnvilSim";

/// Environment variable clamping dedicated VRAM and DXGI local budget (MiB).
pub const ENV_SIM_VRAM_MB: &str = "PEGASUS_SIM_VRAM_MB";
/// Environment variable clamping installed & available physical RAM (MiB).
pub const ENV_SIM_RAM_MB: &str = "PEGASUS_SIM_RAM_MB";
/// Environment variable clamping system virtual commit limit (MiB).
pub const ENV_SIM_COMMIT_MB: &str = "PEGASUS_SIM_COMMIT_MB";
/// Environment variable forcing non-ReBAR (`GPUUploadHeapSupported = false`).
pub const ENV_SIM_NO_REBAR: &str = "PEGASUS_SIM_NO_REBAR";
/// Alternate switch (`0|off|false|no`) disabling ReBAR `GPU_UPLOAD` heaps.
pub const ENV_BAR_UPLOAD: &str = "PEGASUS_BAR_UPLOAD";

/// Lower bound for simulated VRAM/RAM/commit ceilings (1 GiB in MiB).
const MIN_SIM_MIB: u64 = 1_024;
/// Upper bound in MiB (64 TiB) preventing `mb << 20` overflow.
const MAX_SIM_MIB: u64 = 1 << 26;

/// Snapshot of active `AnvilSim` simulated hardware envelope overrides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SimEnvelope {
    pub active: bool,
    pub vram_mb: Option<u64>,
    pub ram_mb: Option<u64>,
    pub commit_mb: Option<u64>,
    pub no_rebar: bool,
}

/// Parses a positive MiB setting, clamping non-zero values into `MIN_SIM_MIB..=MAX_SIM_MIB`.
/// Returns `None` for unset, blank, zero, or non-numeric inputs.
fn parse_mib(raw: Option<&str>) -> Option<u64> {
    let val = raw?.trim().parse::<u64>().ok()?;
    (val > 0).then(|| val.clamp(MIN_SIM_MIB, MAX_SIM_MIB))
}

fn is_truthy(raw: Option<&str>) -> bool {
    raw.is_some_and(|s| {
        let t = s.trim();
        t == "1"
            || t.eq_ignore_ascii_case("on")
            || t.eq_ignore_ascii_case("true")
            || t.eq_ignore_ascii_case("yes")
    })
}

fn is_falsy(raw: Option<&str>) -> bool {
    raw.is_some_and(|s| {
        let t = s.trim();
        t == "0"
            || t.eq_ignore_ascii_case("off")
            || t.eq_ignore_ascii_case("false")
            || t.eq_ignore_ascii_case("no")
    })
}

fn parse_envelope(
    vram_raw: Option<&str>,
    ram_raw: Option<&str>,
    commit_raw: Option<&str>,
    no_rebar_raw: Option<&str>,
    bar_upload_raw: Option<&str>,
) -> SimEnvelope {
    let vram_mb = parse_mib(vram_raw);
    let ram_mb = parse_mib(ram_raw);
    let commit_mb = parse_mib(commit_raw);
    let no_rebar = is_truthy(no_rebar_raw) || is_falsy(bar_upload_raw);
    let active = vram_mb.is_some() || ram_mb.is_some() || commit_mb.is_some() || no_rebar;
    SimEnvelope {
        active,
        vram_mb,
        ram_mb,
        commit_mb,
        no_rebar,
    }
}

/// Returns the cached [`SimEnvelope`] resolved once from process environment variables.
#[inline]
pub fn envelope() -> SimEnvelope {
    static ENVELOPE: OnceLock<SimEnvelope> = OnceLock::new();
    *ENVELOPE.get_or_init(|| {
        let vram = crate::env::var(ENV_SIM_VRAM_MB).ok();
        let ram = crate::env::var(ENV_SIM_RAM_MB).ok();
        let commit = crate::env::var(ENV_SIM_COMMIT_MB).ok();
        let no_rebar = crate::env::var(ENV_SIM_NO_REBAR).ok();
        let bar_upload = crate::env::var(ENV_BAR_UPLOAD).ok();
        parse_envelope(
            vram.as_deref(),
            ram.as_deref(),
            commit.as_deref(),
            no_rebar.as_deref(),
            bar_upload.as_deref(),
        )
    })
}

/// Emits a one-time diagnostic warning when any `AnvilSim` override is active.
pub fn log_if_active_once() {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    let env = envelope();
    if env.active && !LOGGED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            target: "anvilsim",
            subsystem = SUBSYSTEM_IDENTITY,
            vram_mb = ?env.vram_mb,
            ram_mb = ?env.ram_mb,
            commit_mb = ?env.commit_mb,
            no_rebar = env.no_rebar,
            "AnvilSim: simulated hardware envelope ACTIVE (capacities/budgets clamped; live usage stays real)"
        );
    }
}

/// Simulated dedicated VRAM ceiling in bytes, or `None` when unset.
#[inline]
pub fn sim_vram_bytes() -> Option<u64> {
    envelope().vram_mb.map(|mb| mb << 20)
}

/// Simulated physical RAM ceiling in bytes, or `None` when unset.
#[inline]
pub fn sim_ram_bytes() -> Option<u64> {
    envelope().ram_mb.map(|mb| mb << 20)
}

/// Simulated system virtual commit ceiling in bytes, or `None` when unset.
#[inline]
pub fn sim_commit_bytes() -> Option<u64> {
    envelope().commit_mb.map(|mb| mb << 20)
}

/// Returns `true` when ReBAR `GPU_UPLOAD` heaps are simulated as unavailable.
#[inline]
pub fn no_rebar() -> bool {
    envelope().no_rebar
}

#[inline]
const fn clamp_vram_dedicated_with(real_dedicated: u64, sim: Option<u64>) -> u64 {
    match sim {
        Some(limit) if limit < real_dedicated => limit,
        _ => real_dedicated,
    }
}

#[inline]
const fn clamp_vram_budget_with(real_budget: u64, real_dedicated: u64, sim: Option<u64>) -> u64 {
    let Some(limit) = sim else {
        return real_budget;
    };
    let clamped_dedicated = clamp_vram_dedicated_with(real_dedicated, Some(limit));
    let wddm_budget = ((clamped_dedicated as u128 * 9) / 10) as u64;
    if wddm_budget < real_budget {
        wddm_budget
    } else {
        real_budget
    }
}

#[inline]
const fn clamp_physical_ram_with(
    real_total: u64,
    real_avail: u64,
    sim_ram: Option<u64>,
) -> (u64, u64) {
    let Some(limit) = sim_ram else {
        return (real_total, real_avail);
    };
    let sim_total = if limit < real_total {
        limit
    } else {
        real_total
    };
    let delta = real_total.saturating_sub(sim_total);
    let sim_avail = real_avail.saturating_sub(delta);
    let bounded_avail = if sim_avail < sim_total {
        sim_avail
    } else {
        sim_total
    };
    (sim_total, bounded_avail)
}

#[inline]
const fn clamp_physical_ram_for_process_with(
    real_total: u64,
    real_avail: u64,
    proc_resident: u64,
    sim_ram: Option<u64>,
) -> (u64, u64) {
    let Some(limit) = sim_ram else {
        return (real_total, real_avail);
    };
    let sim_total = if limit < real_total {
        limit
    } else {
        real_total
    };
    // Keep this process's live resident memory 100% real and unclamped, while
    // capping unrelated background workstation load to a realistic clean-OS
    // baseline (<= 25% of simulated RAM) so a 32-64 GiB dev host's IDEs do not
    // starve a simulated 16 GiB gaming PC before the game even loads.
    let real_used = real_total.saturating_sub(real_avail);
    let other_used = real_used.saturating_sub(proc_resident);
    let os_cap = sim_total / 4;
    let sim_other = if other_used < os_cap {
        other_used
    } else {
        os_cap
    };
    let sim_used = proc_resident.saturating_add(sim_other);
    let sim_avail = sim_total.saturating_sub(sim_used);
    // Never pretend the machine has more free RAM than the real host has.
    let bounded = if sim_avail < real_avail {
        sim_avail
    } else {
        real_avail
    };
    let capped = if bounded < sim_total {
        bounded
    } else {
        sim_total
    };
    (sim_total, capped)
}

#[inline]
const fn clamp_commit_with(
    real_committed: u64,
    real_limit: u64,
    real_total_phys: u64,
    sim_commit: Option<u64>,
    sim_ram: Option<u64>,
) -> (u64, u64) {
    let sim_limit = if let Some(limit) = sim_commit {
        if limit < real_limit {
            limit
        } else {
            real_limit
        }
    } else if let Some(ram_limit) = sim_ram {
        let clamped_phys = if ram_limit < real_total_phys {
            ram_limit
        } else {
            real_total_phys
        };
        let removed = real_total_phys.saturating_sub(clamped_phys);
        real_limit.saturating_sub(removed)
    } else {
        real_limit
    };
    (real_committed, sim_limit)
}

#[inline]
const fn clamp_commit_for_process_with(
    real_committed: u64,
    real_limit: u64,
    real_total_phys: u64,
    proc_commit: u64,
    sim_commit: Option<u64>,
    sim_ram: Option<u64>,
) -> (u64, u64) {
    if sim_commit.is_none() && sim_ram.is_none() {
        return (real_committed, real_limit);
    }
    let (_, sim_limit) = clamp_commit_with(
        real_committed,
        real_limit,
        real_total_phys,
        sim_commit,
        sim_ram,
    );
    // Keep this process's live private commit 100% real and unclamped, while
    // capping unrelated background workstation commit noise to a clean-OS
    // baseline (<= 1/6 of simulated commit limit, e.g. ~2.67 GiB on a 16 GiB
    // cap). Also preserve real host spare as a hard upper bound so AnvilSim
    // never hides genuine host commit exhaustion.
    let other_commit = real_committed.saturating_sub(proc_commit);
    let os_cap = sim_limit / 6;
    let sim_other = if other_commit < os_cap {
        other_commit
    } else {
        os_cap
    };
    let sim_committed = proc_commit.saturating_add(sim_other);
    let real_spare = real_limit.saturating_sub(real_committed);
    let sim_spare = sim_limit.saturating_sub(sim_committed);
    if sim_spare > real_spare {
        (sim_limit.saturating_sub(real_spare), sim_limit)
    } else {
        (sim_committed, sim_limit)
    }
}

/// Clamps reported dedicated VRAM (`real_dedicated.min(sim)` when `PEGASUS_SIM_VRAM_MB` is set).
#[inline]
pub fn clamp_vram_dedicated(real_dedicated: u64) -> u64 {
    clamp_vram_dedicated_with(real_dedicated, sim_vram_bytes())
}

/// Clamps reported DXGI local VRAM budget to a realistic Windows WDDM ~90% local budget
/// (`real_budget.min((clamp_vram_dedicated(real_dedicated) * 9) / 10)`) when active.
/// Leaves `CurrentUsage` 100% real.
#[inline]
pub fn clamp_vram_budget(real_budget: u64, real_dedicated: u64) -> u64 {
    clamp_vram_budget_with(real_budget, real_dedicated, sim_vram_bytes())
}

/// Clamps `(ullTotalPhys, ullAvailPhys)` proportionally when `PEGASUS_SIM_RAM_MB` is set,
/// reducing available RAM by the exact removed physical capacity delta.
#[inline]
pub fn clamp_physical_ram(real_total: u64, real_avail: u64) -> (u64, u64) {
    clamp_physical_ram_with(real_total, real_avail, sim_ram_bytes())
}

/// Process-aware physical RAM clamping for `AnvilSim`: keeps `proc_resident` 100% real while
/// isolating simulated `ullAvailPhys` from unrelated background workstation apps.
#[inline]
pub fn clamp_physical_ram_for_process(
    real_total: u64,
    real_avail: u64,
    proc_resident: u64,
) -> (u64, u64) {
    clamp_physical_ram_for_process_with(real_total, real_avail, proc_resident, sim_ram_bytes())
}

/// Clamps system virtual commit `(committed, limit)` while keeping `committed` 100% real.
///
/// Uses `PEGASUS_SIM_COMMIT_MB` directly when set; otherwise subtracts the physical RAM
/// reduction implied by `PEGASUS_SIM_RAM_MB` from `real_limit`.
#[inline]
pub fn clamp_commit(real_committed: u64, real_limit: u64, real_total_phys: u64) -> (u64, u64) {
    clamp_commit_with(
        real_committed,
        real_limit,
        real_total_phys,
        sim_commit_bytes(),
        sim_ram_bytes(),
    )
}

/// Process-aware virtual commit clamping for `AnvilSim`: keeps `proc_commit` 100% real while
/// capping unrelated background workstation commit noise to a clean-OS baseline.
#[inline]
pub fn clamp_commit_for_process(
    real_committed: u64,
    real_limit: u64,
    real_total_phys: u64,
    proc_commit: u64,
) -> (u64, u64) {
    clamp_commit_for_process_with(
        real_committed,
        real_limit,
        real_total_phys,
        proc_commit,
        sim_commit_bytes(),
        sim_ram_bytes(),
    )
}

/// Clamps `MEMORYSTATUSEX::ullAvailPageFile` consistently with [`clamp_commit`].
#[inline]
pub fn clamp_avail_pagefile(real_avail_pf: u64, real_total_pf: u64, real_total_phys: u64) -> u64 {
    let real_committed = real_total_pf.saturating_sub(real_avail_pf);
    let (committed, sim_limit) = clamp_commit(real_committed, real_total_pf, real_total_phys);
    sim_limit.saturating_sub(committed)
}

/// Process-aware `MEMORYSTATUSEX::ullAvailPageFile` clamping consistent with
/// [`clamp_commit_for_process`].
#[inline]
pub fn clamp_avail_pagefile_for_process(
    real_avail_pf: u64,
    real_total_pf: u64,
    real_total_phys: u64,
    proc_commit: u64,
) -> u64 {
    let real_committed = real_total_pf.saturating_sub(real_avail_pf);
    let (committed, sim_limit) =
        clamp_commit_for_process(real_committed, real_total_pf, real_total_phys, proc_commit);
    sim_limit.saturating_sub(committed)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    #[test]
    fn unset_envelope_is_transparent_passthrough() {
        let env = parse_envelope(None, None, None, None, None);
        assert!(!env.active);
        assert_eq!(env.vram_mb, None);
        assert_eq!(env.ram_mb, None);
        assert_eq!(env.commit_mb, None);
        assert!(!env.no_rebar);

        assert_eq!(clamp_vram_dedicated_with(32 * GIB, None), 32 * GIB);
        assert_eq!(clamp_vram_budget_with(30 * GIB, 32 * GIB, None), 30 * GIB);
        assert_eq!(
            clamp_physical_ram_with(32 * GIB, 20 * GIB, None),
            (32 * GIB, 20 * GIB)
        );
        assert_eq!(
            clamp_commit_with(14 * GIB, 48 * GIB, 32 * GIB, None, None),
            (14 * GIB, 48 * GIB)
        );
    }

    #[test]
    fn vram_clamping_simulates_8gb_and_12gb_wddm_budgets_accurately() {
        let real_32g = 32 * GIB;
        let real_budget = 30 * GIB;

        // 8192 MiB -> 7372 MiB realistic WDDM 90% local budget.
        let sim_8g = parse_mib(Some("8192")).map(|m| m * MIB);
        assert_eq!(sim_8g, Some(8_192 * MIB));
        assert_eq!(clamp_vram_dedicated_with(real_32g, sim_8g), 8_192 * MIB);
        let budget_8g = clamp_vram_budget_with(real_budget, real_32g, sim_8g);
        assert_eq!(budget_8g >> 20, 7_372);

        // 12288 MiB -> 11059 MiB realistic WDDM 90% local budget.
        let sim_12g = parse_mib(Some(" 12288 ")).map(|m| m * MIB);
        assert_eq!(sim_12g, Some(12_288 * MIB));
        assert_eq!(clamp_vram_dedicated_with(real_32g, sim_12g), 12_288 * MIB);
        let budget_12g = clamp_vram_budget_with(real_budget, real_32g, sim_12g);
        assert_eq!(budget_12g >> 20, 11_059);

        // Never inflates above a real card's actual dedicated VRAM or budget.
        assert_eq!(clamp_vram_dedicated_with(6 * GIB, sim_8g), 6 * GIB);
        assert_eq!(clamp_vram_budget_with(5 * GIB, 6 * GIB, sim_8g), 5 * GIB);
    }

    #[test]
    fn ram_and_commit_clamping_shrink_available_headroom_while_keeping_usage_real() {
        let sim_16g = parse_mib(Some("16384")).map(|m| m * MIB);
        assert_eq!(sim_16g, Some(16 * GIB));

        // 32 GiB host with 22 GiB free -> simulating 16 GiB removes 16 GiB -> 6 GiB free.
        assert_eq!(
            clamp_physical_ram_with(32 * GIB, 22 * GIB, sim_16g),
            (16 * GIB, 6 * GIB)
        );
        // If host only had 10 GiB free, saturates cleanly at 0 without underflow.
        assert_eq!(
            clamp_physical_ram_with(32 * GIB, 10 * GIB, sim_16g),
            (16 * GIB, 0)
        );

        // Commit derived from RAM clamp when PEGASUS_SIM_COMMIT_MB is unset:
        // 48 GiB limit minus 16 GiB removed RAM -> 32 GiB limit; 14 GiB committed untouched.
        assert_eq!(
            clamp_commit_with(14 * GIB, 48 * GIB, 32 * GIB, None, sim_16g),
            (14 * GIB, 32 * GIB)
        );

        // Explicit PEGASUS_SIM_COMMIT_MB overrides RAM-derived commit delta.
        let sim_commit = parse_mib(Some("24576")).map(|m| m * MIB);
        assert_eq!(
            clamp_commit_with(14 * GIB, 48 * GIB, 32 * GIB, sim_commit, sim_16g),
            (14 * GIB, 24 * GIB)
        );
    }

    #[test]
    fn process_aware_clamping_isolates_dev_workstation_noise_without_hiding_real_bloat() {
        let sim_16g = Some(16 * GIB);

        // Dev workstation (32 GiB RAM, 64 GiB commit) has 24 GiB background IDE commit
        // and 16 GiB background RAM, while game uses 7.5 GiB resident WS & 10.5 GiB commit.
        // Simulated 16 GiB gaming PC sees clean OS overhead (<= 4 GiB RAM, <= 2.67 GiB commit),
        // leaving healthy headroom instead of falsely slamming into 0.0 GiB!
        let (ram_total, ram_avail) = clamp_physical_ram_for_process_with(
            32 * GIB,
            8_704 * MIB, // 32 GiB - 23.5 GiB used (7.5 GiB game + 16 GiB IDE)
            7_680 * MIB,
            sim_16g,
        );
        assert_eq!(ram_total, 16 * GIB);
        // 16 GiB - (7.5 GiB game + 4 GiB OS cap) = 4.5 GiB free.
        assert_eq!(ram_avail, 4_608 * MIB);

        let (commit_used, commit_limit) = clamp_commit_for_process_with(
            34 * GIB, // 10.5 GiB game + 23.5 GiB IDE
            64 * GIB,
            32 * GIB,
            10_752 * MIB,
            sim_16g,
            sim_16g,
        );
        assert_eq!(commit_limit, 16 * GIB);
        // 10.5 GiB game + (16 GiB / 6 = 2,730.67 MiB) OS cap -> ~2.83 GiB real spare.
        assert_eq!(commit_used, 10_752 * MIB + (16 * GIB) / 6);
        assert!(commit_limit.saturating_sub(commit_used) > 2 * GIB);

        // If the game itself genuinely bloats to 15.5 GiB commit, simulated commit still hits
        // zero spare (15.5 + 2.67 > 16 GiB) — real regressions are NEVER masked.
        let (bloat_used, bloat_limit) = clamp_commit_for_process_with(
            35 * GIB,
            64 * GIB,
            32 * GIB,
            15_872 * MIB,
            sim_16g,
            sim_16g,
        );
        assert_eq!(bloat_limit, 16 * GIB);
        assert_eq!(bloat_limit.saturating_sub(bloat_used), 0);

        // Real host pressure is NEVER hidden: if the real host only has 512 MiB commit spare
        // or 1 GiB free RAM, simulated spare cannot exceed real host spare.
        let (tight_commit, tight_limit) = clamp_commit_for_process_with(
            65_024 * MIB,
            64 * GIB,
            32 * GIB,
            8 * GIB,
            sim_16g,
            sim_16g,
        );
        assert_eq!(tight_limit.saturating_sub(tight_commit), 512 * MIB);

        let (_, tight_ram_avail) =
            clamp_physical_ram_for_process_with(32 * GIB, GIB, 8 * GIB, sim_16g);
        assert_eq!(tight_ram_avail, GIB);
    }

    #[test]
    fn no_rebar_and_garbage_inputs_are_parsed_safely() {
        for truthy in ["1", "on", "ON", "true", "True", "yes", " YES "] {
            let env = parse_envelope(None, None, None, Some(truthy), None);
            assert!(env.active && env.no_rebar, "truthy={truthy:?}");
        }
        for falsy in ["0", "off", "OFF", "false", "False", "no", " NO "] {
            let env = parse_envelope(None, None, None, None, Some(falsy));
            assert!(env.active && env.no_rebar, "bar_upload={falsy:?}");
        }
        // Enabling BAR_UPLOAD or setting SIM_NO_REBAR=0 keeps ReBAR active.
        assert!(!parse_envelope(None, None, None, Some("0"), Some("1")).no_rebar);
        assert!(!parse_envelope(None, None, None, Some("false"), Some("on")).no_rebar);

        // Garbage / zero / negative strings stay cleanly disabled; tiny positive clamps to 1024 MiB.
        for bad in ["", "   ", "0", "-8192", "8gb", "nan", "abc"] {
            assert_eq!(parse_mib(Some(bad)), None, "bad={bad:?}");
        }
        assert_eq!(parse_mib(Some("256")), Some(MIN_SIM_MIB));
        assert_eq!(parse_mib(Some("999999999999")), Some(MAX_SIM_MIB));
        let garbage = parse_envelope(
            Some("nope"),
            Some("0"),
            Some("-5"),
            Some("maybe"),
            Some("maybe"),
        );
        assert!(!garbage.active);
        assert!(!garbage.no_rebar);
    }
}
