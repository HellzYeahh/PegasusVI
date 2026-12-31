//! Clean-room PegasusVI High-VRAM Resident Mode policy and dynamic pressure controller.
//!
//! Designed for GPUs with `>= 20 GiB` dedicated VRAM and effective DXGI budget
//! (e.g., RTX 5090 32 GB, RTX 4090/3090 24 GB, RX 7900 XTX 24 GB). Defaults to
//! OFF (`false`) for universal out-of-the-box safety on all PC hardware and
//! strictly refuses activation on adapters below `20 GiB` even when requested
//! via `settings.ini` or `PEGASUS_HIGH_VRAM_RESIDENT=1`.
//!
//! When active, this module coordinates:
//! - Dynamic VRAM pressure thresholds (`Budget - 2.5 GiB` soft ceiling,
//!   `Budget - 2.0 GiB` WDDM residency-priority downgrade, `Budget - 1.5 GiB`
//!   emergency eviction/back-off) with hysteresis on recovery.
//! - Expanded kept-mip cache, shadow card copies, BAR-mapped windows, sparse
//!   tile retention, warm backing heaps, and write-only ReBAR `GPU_UPLOAD`
//!   staging arenas (strictly CPU-write-only + boundary `flush_wc()`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, Instant};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// Minimum physical adapter `DedicatedVideoMemory` required (`20 GiB`).
pub const MIN_DEDICATED_BYTES: u64 = 20 * GIB;
/// Minimum effective DXGI local VRAM budget required (`20 GiB`).
pub const MIN_BUDGET_BYTES: u64 = 20 * GIB;

/// Safety headroom kept below the DXGI budget during normal Resident operation (`2.5 GiB`).
pub const SOFT_HEADROOM_BYTES: u64 = 2560 * MIB;
/// Headroom below which Resident-elevated texture heaps downgrade back to WDDM `NORMAL` (`2.0 GiB`).
pub const DOWNGRADE_HEADROOM_BYTES: u64 = 2048 * MIB;
/// Headroom below which emergency eviction and aggressive cache trimming trigger (`1.5 GiB`).
pub const EMERGENCY_HEADROOM_BYTES: u64 = 1536 * MIB;

/// Minimum and maximum dynamic kept-mip texture cache ceiling in Resident Mode.
const RESIDENT_KEPT_MIN_BYTES: u64 = 2 * GIB;
const RESIDENT_KEPT_MAX_BYTES: u64 = 12 * GIB;
/// Host-RAM-aware Resident kept-mip bounds so 32 GB RAM machines do not exhaust Windows commit
/// via WDDM-backed idle texture caches while 64+ GB RAM machines can still scale to 12 GiB.
const RESIDENT_KEPT_32G_RAM_MAX_BYTES: u64 = 6 * GIB;
const RESIDENT_KEPT_24G_RAM_MAX_BYTES: u64 = 4 * GIB;
/// Recovery hysteresis (`256 MiB`) for host commit / physical RAM pressure transitions.
/// Strictly smaller than the minimum inter-tier gap (`512 MiB` commit, `512 MiB` RAM on 16 GiB+)
/// so tier recovery thresholds never overlap or latch across adjacent tiers.
const HOST_RECOVERY_HYSTERESIS_BYTES: u64 = 256 * MIB;

/// Minimum free physical system RAM required before extending host-side idle windows.
const PLENTIFUL_RAM_BYTES: u64 = 6 * GIB;

/// Live unified VRAM + host commit/RAM pressure tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Pressure {
    /// Healthy VRAM (`<= Budget - 2.5 GiB`), commit, and physical RAM headroom.
    Normal = 0,
    /// Soft cap reached on VRAM (`Budget - 2.5 GiB`) OR host commit/RAM floor: stop optional
    /// cache growth, pause new OMM bakes, and halve Resident kept-mip / vault / OMM caches.
    SoftCapped = 1,
    /// Tight VRAM (`Budget - 2.0 GiB`) OR commit/RAM downgrade floor: downgrade WDDM residency
    /// priorities to `NORMAL`, drain BLAS vault & OMM caches, shrink kept mips, drop TTDB to stock.
    PriorityDowngrade = 2,
    /// Critical VRAM (`Budget - 1.5 GiB`) OR commit/RAM emergency floor: emergency eviction.
    EmergencyEvict = 3,
}

impl Pressure {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            0 => Self::Normal,
            1 => Self::SoftCapped,
            2 => Self::PriorityDowngrade,
            _ => Self::EmergencyEvict,
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::SoftCapped => "soft-capped",
            Self::PriorityDowngrade => "priority-downgrade",
            Self::EmergencyEvict => "emergency-evict",
        }
    }
}

/// Pure eligibility predicate: requires both physical dedicated VRAM and effective
/// DXGI local budget to be at least `20 GiB`.
#[inline]
pub const fn hardware_eligible(dedicated_bytes: u64, effective_budget_bytes: u64) -> bool {
    dedicated_bytes >= MIN_DEDICATED_BYTES && effective_budget_bytes >= MIN_BUDGET_BYTES
}

/// Soft Resident VRAM ceiling (`Budget - 2.5 GiB`, used on `>= 20 GiB` GPUs).
#[inline]
pub const fn soft_ceiling(budget_bytes: u64) -> u64 {
    budget_bytes.saturating_sub(SOFT_HEADROOM_BYTES)
}

/// Proportional soft VRAM ceiling across all GPU tiers (`8–32+ GiB`):
/// `Budget - min(Budget / 8, 2.5 GiB)` (exact `Budget - 2.5 GiB` on `>= 20 GiB` GPUs,
/// `Budget * 7 / 8` on `8–16 GiB` GPUs).
#[inline]
pub const fn vram_soft_ceiling(budget_bytes: u64) -> u64 {
    let eighth = budget_bytes / 8;
    let soft_h = if eighth > SOFT_HEADROOM_BYTES {
        SOFT_HEADROOM_BYTES
    } else {
        eighth
    };
    budget_bytes.saturating_sub(soft_h)
}

/// Proportional VRAM pressure recovery hysteresis (`min(soft_h / 6, 256 MiB)`), strictly
/// smaller than the `soft_h / 5` inter-tier gap across all GPU sizes (`8–32+ GiB`) so
/// adjacent pressure tiers never overlap while eliminating boundary ping-pong.
#[inline]
pub const fn vram_recovery_hysteresis(budget_bytes: u64) -> u64 {
    let eighth = budget_bytes / 8;
    let soft_h = if eighth > SOFT_HEADROOM_BYTES {
        SOFT_HEADROOM_BYTES
    } else {
        eighth
    };
    let sixth = soft_h / 6;
    if sixth > HOST_RECOVERY_HYSTERESIS_BYTES {
        HOST_RECOVERY_HYSTERESIS_BYTES
    } else {
        sixth
    }
}

/// Threshold above which Resident-elevated heaps downgrade from `HIGH` to `NORMAL` (`Budget - 2.0 GiB`).
#[inline]
pub const fn priority_downgrade_limit(budget_bytes: u64) -> u64 {
    budget_bytes.saturating_sub(DOWNGRADE_HEADROOM_BYTES)
}

/// Threshold above which emergency eviction triggers (`Budget - 1.5 GiB`).
#[inline]
pub const fn emergency_evict_limit(budget_bytes: u64) -> u64 {
    budget_bytes.saturating_sub(EMERGENCY_HEADROOM_BYTES)
}

/// Independent local-VRAM vs host-RAM/commit pressure classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PressureSplit {
    /// Local GPU VRAM pressure tier (governs pure-VRAM consumers: OMM, BLAS vault, WDDM priority, TTDB).
    pub vram: Pressure,
    /// Host DDR5 / Windows virtual commit pressure tier.
    pub host: Pressure,
    /// Combined `max(vram, host)` pressure tier (governs host-backed caches and legacy telemetry).
    pub combined: Pressure,
}

/// Classifies live local-VRAM consumption across all GPU tiers (`8–32+ GiB`).
///
/// Uses `min(budget / 8, 2.5 GiB)` soft headroom with a `5:4:3` (`soft : downgrade : emergency`)
/// ratio: exact `2.5 / 2.0 / 1.5 GiB` on `>= 20 GiB` cards (`20/24/32 GiB`), and proportional
/// `12.5% / 10% / 7.5%` headroom on `8–16 GiB` cards (`1.0 / 0.8 / 0.6 GiB` on 8 GiB,
/// `1.5 / 1.2 / 0.9 GiB` on 12 GiB, `2.0 / 1.6 / 1.2 GiB` on 16 GiB).
#[inline]
pub const fn classify_vram_pressure(budget_bytes: u64, in_use_bytes: u64) -> Pressure {
    if budget_bytes == 0 {
        return Pressure::Normal;
    }
    let eighth = budget_bytes / 8;
    let soft_h = if eighth > SOFT_HEADROOM_BYTES {
        SOFT_HEADROOM_BYTES
    } else {
        eighth
    };
    let downgrade_h = (soft_h * 4) / 5;
    let emergency_h = (soft_h * 3) / 5;
    if in_use_bytes > budget_bytes.saturating_sub(emergency_h) {
        Pressure::EmergencyEvict
    } else if in_use_bytes > budget_bytes.saturating_sub(downgrade_h) {
        Pressure::PriorityDowngrade
    } else if in_use_bytes > budget_bytes.saturating_sub(soft_h) {
        Pressure::SoftCapped
    } else {
        Pressure::Normal
    }
}

/// Hysteresis-damped local-VRAM pressure classifier across all GPU tiers (`8–32+ GiB`).
///
/// Uses the exact same entry thresholds as [`classify_vram_pressure`] (`5:4:3` headroom ratio)
/// and requires local usage to drop by [`vram_recovery_hysteresis`] (`min(soft_h / 6, 256 MiB)`)
/// below a tier boundary before stepping back down, eliminating `normal <-> soft-capped`
/// oscillation on 8–16 GiB GPUs.
#[inline]
pub const fn classify_vram_pressure_with_hysteresis(
    budget_bytes: u64,
    in_use_bytes: u64,
    prev: Pressure,
) -> Pressure {
    if budget_bytes == 0 {
        return Pressure::Normal;
    }
    let eighth = budget_bytes / 8;
    let soft_h = if eighth > SOFT_HEADROOM_BYTES {
        SOFT_HEADROOM_BYTES
    } else {
        eighth
    };
    let downgrade_h = (soft_h * 4) / 5;
    let emergency_h = (soft_h * 3) / 5;
    let hyst = vram_recovery_hysteresis(budget_bytes);

    let emergency_enter = budget_bytes.saturating_sub(emergency_h);
    let downgrade_enter = budget_bytes.saturating_sub(downgrade_h);
    let soft_enter = budget_bytes.saturating_sub(soft_h);

    let emergency_clear = emergency_enter.saturating_sub(hyst);
    let downgrade_clear = downgrade_enter.saturating_sub(hyst);
    let soft_clear = soft_enter.saturating_sub(hyst);

    if in_use_bytes > emergency_enter
        || (matches!(prev, Pressure::EmergencyEvict) && in_use_bytes > emergency_clear)
    {
        Pressure::EmergencyEvict
    } else if in_use_bytes > downgrade_enter
        || ((prev as u8) >= (Pressure::PriorityDowngrade as u8) && in_use_bytes > downgrade_clear)
    {
        Pressure::PriorityDowngrade
    } else if in_use_bytes > soft_enter
        || ((prev as u8) >= (Pressure::SoftCapped as u8) && in_use_bytes > soft_clear)
    {
        Pressure::SoftCapped
    } else {
        Pressure::Normal
    }
}

/// Classifies live VRAM consumption against the dynamic Resident headroom ceilings.
/// Delegates to [`classify_vram_pressure`] (byte-identical on `>= 20 GiB` budgets).
#[inline]
pub const fn classify_pressure(budget_bytes: u64, in_use_bytes: u64) -> Pressure {
    classify_vram_pressure(budget_bytes, in_use_bytes)
}

/// Evaluates independent local-VRAM and host-RAM/commit pressure domains simultaneously
/// with asymmetric recovery hysteresis on both domains.
#[inline]
pub const fn classify_pressure_split_with_hysteresis(
    vram_budget_bytes: u64,
    vram_in_use_bytes: u64,
    total_phys_bytes: u64,
    avail_phys_bytes: Option<u64>,
    commit_spare_bytes: Option<u64>,
    prev_vram_pressure: Pressure,
    prev_host_pressure: Pressure,
) -> PressureSplit {
    let vram = classify_vram_pressure_with_hysteresis(
        vram_budget_bytes,
        vram_in_use_bytes,
        prev_vram_pressure,
    );
    let host = classify_host_pressure(
        total_phys_bytes,
        avail_phys_bytes,
        commit_spare_bytes,
        prev_host_pressure,
    );
    PressureSplit {
        vram,
        host,
        combined: max_pressure(vram, host),
    }
}

/// Evaluates independent local-VRAM and host-RAM/commit pressure domains simultaneously.
#[inline]
pub const fn classify_pressure_split(
    vram_budget_bytes: u64,
    vram_in_use_bytes: u64,
    total_phys_bytes: u64,
    avail_phys_bytes: Option<u64>,
    commit_spare_bytes: Option<u64>,
    prev_host_pressure: Pressure,
) -> PressureSplit {
    let vram = classify_vram_pressure(vram_budget_bytes, vram_in_use_bytes);
    let host = classify_host_pressure(
        total_phys_bytes,
        avail_phys_bytes,
        commit_spare_bytes,
        prev_host_pressure,
    );
    PressureSplit {
        vram,
        host,
        combined: max_pressure(vram, host),
    }
}

#[inline]
const fn clamp_u64(v: u64, lo: u64, hi: u64) -> u64 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline]
const fn min_u64(a: u64, b: u64) -> u64 {
    if a < b { a } else { b }
}

#[inline]
const fn max_u64(a: u64, b: u64) -> u64 {
    if a > b { a } else { b }
}

/// Proportional Windows virtual commit reserve below which `SoftCapped` begins gentle host
/// cache throttling (`2.0 GiB` on 16–24 GB systems, `2.5 GiB` on 32 GB systems, `3.0 GiB` on
/// 48–64+ GB systems).
///
/// Active even when free physical DDR5 is abundant so long gameplay sessions trim host spares
/// and cap cache growth smoothly well before Windows commit approaches 98–99%.
#[inline]
pub const fn commit_soft_floor(total_phys_bytes: u64) -> u64 {
    if total_phys_bytes == 0 {
        2560 * MIB
    } else if total_phys_bytes >= 48 * GIB {
        3 * GIB
    } else if total_phys_bytes >= 30 * GIB {
        2560 * MIB
    } else {
        2 * GIB
    }
}

/// Windows virtual commit reserve below which `PriorityDowngrade` actively sheds host-backed
/// caches (`1.0 GiB` on 16–24 GB systems, `1.5 GiB` on 32–64+ GB systems).
#[inline]
pub const fn commit_downgrade_floor(total_phys_bytes: u64) -> u64 {
    if total_phys_bytes == 0 || total_phys_bytes >= 30 * GIB {
        1536 * MIB
    } else {
        1024 * MIB
    }
}

/// Windows virtual commit reserve below which `EmergencyEvict` triggers (`512 MiB` on 16–24 GB
/// systems, `768 MiB` on 32–64+ GB systems) to prevent Windows commit exhaustion and paging
/// stalls before commit hits 99%.
#[inline]
pub const fn commit_emergency_floor(total_phys_bytes: u64) -> u64 {
    commit_downgrade_floor(total_phys_bytes) / 2
}

/// Proportional free physical RAM reserve below which `SoftCapped` begins gentle host cache
/// throttling (`15.625%` of physical RAM, clamped to `2.5..5.0 GiB`: `2.5 GiB` on 16 GB,
/// `3.75 GiB` on 24 GB, `5.0 GiB` on 32+ GB systems).
///
/// Normal 32 GB Windows desktop usage (`5.5–7.5 GiB` free RAM) remains strictly `Normal`.
#[inline]
pub const fn ram_soft_floor(total_phys_bytes: u64) -> u64 {
    if total_phys_bytes == 0 {
        4 * GIB
    } else {
        clamp_u64((total_phys_bytes * 5) / 32, 2560 * MIB, 5 * GIB)
    }
}

/// Free physical RAM reserve below which `PriorityDowngrade` triggers (`85%` of `ram_soft_floor`:
/// `2.125 GiB` on 16 GB, `3.1875 GiB` on 24 GB, `4.25 GiB` on 32+ GB systems).
#[inline]
pub const fn ram_downgrade_floor(total_phys_bytes: u64) -> u64 {
    (ram_soft_floor(total_phys_bytes) * 17) / 20
}

/// Free physical RAM reserve below which `EmergencyEvict` triggers (`30%` of `ram_soft_floor`:
/// `768 MiB` on 16 GB, `1.125 GiB` on 24 GB, `1.5 GiB` on 32+ GB systems).
#[inline]
pub const fn ram_emergency_floor(total_phys_bytes: u64) -> u64 {
    (ram_soft_floor(total_phys_bytes) * 3) / 10
}

#[inline]
const fn max_pressure(a: Pressure, b: Pressure) -> Pressure {
    if (a as u8) >= (b as u8) { a } else { b }
}

#[inline]
const fn classify_spare_with_hysteresis(
    spare: u64,
    soft: u64,
    downgrade: u64,
    emergency: u64,
    prev: Pressure,
) -> Pressure {
    if spare < emergency {
        return Pressure::EmergencyEvict;
    }
    if spare < downgrade {
        return if matches!(prev, Pressure::EmergencyEvict)
            && spare < emergency.saturating_add(HOST_RECOVERY_HYSTERESIS_BYTES)
        {
            Pressure::EmergencyEvict
        } else {
            Pressure::PriorityDowngrade
        };
    }
    if spare < soft {
        return if matches!(prev, Pressure::EmergencyEvict)
            && spare < emergency.saturating_add(HOST_RECOVERY_HYSTERESIS_BYTES)
        {
            Pressure::EmergencyEvict
        } else if (prev as u8) >= (Pressure::PriorityDowngrade as u8)
            && spare < downgrade.saturating_add(HOST_RECOVERY_HYSTERESIS_BYTES)
        {
            Pressure::PriorityDowngrade
        } else {
            Pressure::SoftCapped
        };
    }
    if matches!(prev, Pressure::EmergencyEvict)
        && spare < emergency.saturating_add(HOST_RECOVERY_HYSTERESIS_BYTES)
    {
        Pressure::EmergencyEvict
    } else if (prev as u8) >= (Pressure::PriorityDowngrade as u8)
        && spare < downgrade.saturating_add(HOST_RECOVERY_HYSTERESIS_BYTES)
    {
        Pressure::PriorityDowngrade
    } else if (prev as u8) >= (Pressure::SoftCapped as u8)
        && spare < soft.saturating_add(HOST_RECOVERY_HYSTERESIS_BYTES)
    {
        Pressure::SoftCapped
    } else {
        Pressure::Normal
    }
}

/// Classifies live Windows virtual commit and physical RAM headroom with `256 MiB` recovery
/// hysteresis so Resident Mode and RT caches shed smoothly well before paging storms occur.
///
/// Always enforces proportional `commit_*_floor` guards (`2.5 GiB / 1.5 GiB / 768 MiB` on
/// 32 GB hosts, `2.0 / 1.0 / 0.5 GiB` on 16–24 GB hosts, `3.0 / 1.5 / 0.75 GiB` on 48–64+ GB
/// hosts) regardless of free physical DDR5 so heavy sessions cannot climb to 98–99% Windows
/// commit (`~1.0 GiB` spare) while still classifying `host_pressure = Normal`.
#[inline]
pub const fn classify_host_pressure(
    total_phys_bytes: u64,
    avail_phys_bytes: Option<u64>,
    commit_spare_bytes: Option<u64>,
    prev: Pressure,
) -> Pressure {
    let commit_soft = commit_soft_floor(total_phys_bytes);
    let commit_downgrade = commit_downgrade_floor(total_phys_bytes);
    let commit_emergency = commit_emergency_floor(total_phys_bytes);
    let commit_p = match commit_spare_bytes {
        Some(spare) => classify_spare_with_hysteresis(
            spare,
            commit_soft,
            commit_downgrade,
            commit_emergency,
            prev,
        ),
        None => Pressure::Normal,
    };
    let ram_p = match avail_phys_bytes {
        Some(avail) => classify_spare_with_hysteresis(
            avail,
            ram_soft_floor(total_phys_bytes),
            ram_downgrade_floor(total_phys_bytes),
            ram_emergency_floor(total_phys_bytes),
            prev,
        ),
        None => Pressure::Normal,
    };
    max_pressure(commit_p, ram_p)
}

/// Dynamic kept-mip cache ceiling under Resident Mode, honoring any explicit
/// `PEGASUS_KEPT_MIPS_MB` override.
#[inline]
pub const fn kept_mip_ceiling(soft_ceiling_bytes: u64, explicit_cap: Option<u64>) -> u64 {
    match explicit_cap {
        Some(bytes) => bytes,
        None => {
            let half = soft_ceiling_bytes / 2;
            if half < RESIDENT_KEPT_MIN_BYTES {
                RESIDENT_KEPT_MIN_BYTES
            } else if half > RESIDENT_KEPT_MAX_BYTES {
                RESIDENT_KEPT_MAX_BYTES
            } else {
                half
            }
        }
    }
}

/// Smoothly tapers the `SoftCapped` kept-mip ceiling as Windows virtual commit spare glides
/// down from `commit_soft` toward `commit_downgrade`.
///
/// - At or above `commit_soft` (e.g. RAM-only `SoftCapped` or recovery hysteresis): `75%` (`hi`).
/// - Across the upper `5/8` of `[commit_downgrade .. commit_soft]`: gentle linear trim from
///   `75%` down to `66.7%` (`mid`, preserving healthy VRAM-cache capacity during mild dips).
/// - Across the lower `3/8` approaching `commit_downgrade`: progressive linear backoff from
///   `66.7%` down toward `max(35%, floor)` (`lo`), shedding idle textures steadily instead of
///   holding flat at `75%` until a sudden cliff drop at `commit_downgrade`.
#[inline]
const fn soft_capped_commit_taper(
    vram_cap: u64,
    floor: u64,
    spare: u64,
    commit_down: u64,
    commit_soft: u64,
) -> u64 {
    let hi = max_u64(((vram_cap as u128 * 3) / 4) as u64, floor);
    let mid = max_u64(((vram_cap as u128 * 2) / 3) as u64, floor);
    let lo = max_u64(((vram_cap as u128 * 35) / 100) as u64, floor);
    if spare >= commit_soft || commit_soft <= commit_down {
        return hi;
    }
    if spare <= commit_down {
        return lo;
    }
    let span = commit_soft - commit_down;
    let above = spare - commit_down;
    let knee = (span * 3) / 8;
    if knee == 0 || knee >= span {
        return lo + (((hi - lo) as u128 * above as u128) / span as u128) as u64;
    }
    if above >= knee {
        let upper_span = span - knee;
        let num = above - knee;
        mid + (((hi - mid) as u128 * num as u128) / upper_span as u128) as u64
    } else {
        lo + (((mid - lo) as u128 * above as u128) / knee as u128) as u64
    }
}

/// VRAM-first kept-mip cache ceiling for Resident Mode (`D3D12_HEAP_TYPE_DEFAULT` GPU VRAM).
///
/// Kept mip textures reside in local GPU VRAM (`texheap`), with only compact Rust metadata in
/// host RAM. Therefore `vram_pressure` is the primary gate:
/// - `Normal` -> base RAM-tier ceiling (`6 GiB` on 32 GB RAM, `12 GiB` on 64+ GB, `4 GiB` on 24 GB).
/// - `SoftCapped` -> `base / 2`.
/// - `PriorityDowngrade` -> `<= 512 MiB`.
/// - `EmergencyEvict` -> `0`.
///
/// Host DDR5/commit pressure applies a smooth progressive damper: as `commit_spare` glides
/// between `commit_soft_floor` and `commit_downgrade_floor`, `SoftCapped` smoothly tapers from
/// `75%` down toward `max(35%, 2 GiB)` so heavy driving sheds commit gradually instead of
/// holding flat at `75%` until a sudden cliff drop at `commit_downgrade_floor`. When
/// `vram_pressure == Normal`, `avail_phys >= 2 GiB`, and `commit_spare >= commit_downgrade_floor`,
/// the ceiling NEVER drops below `min(base, 2 GiB)`. Below `commit_downgrade_floor` (or
/// `free_ram < 1.5 GiB`) it trims progressively to `<= 1.5 GiB` / `<= 512 MiB`, and imminent
/// OS OOM (`free_ram < 768 MiB` or `commit_spare < commit_emergency_floor`) drops to `0`.
#[inline]
pub const fn kept_mip_ceiling_for_split(
    soft_ceiling_bytes: u64,
    total_phys_bytes: u64,
    vram_pressure: Pressure,
    host_pressure: Pressure,
    avail_phys_bytes: Option<u64>,
    commit_spare_bytes: Option<u64>,
    explicit_cap: Option<u64>,
) -> u64 {
    let base = match explicit_cap {
        Some(bytes) => bytes,
        None => {
            let vram_cap = kept_mip_ceiling(soft_ceiling_bytes, None);
            let ram_cap = if total_phys_bytes == 0 || total_phys_bytes >= 48 * GIB {
                RESIDENT_KEPT_MAX_BYTES
            } else if total_phys_bytes >= 30 * GIB {
                RESIDENT_KEPT_32G_RAM_MAX_BYTES
            } else {
                RESIDENT_KEPT_24G_RAM_MAX_BYTES
            };
            min_u64(vram_cap, ram_cap)
        }
    };
    let vram_cap = match vram_pressure {
        Pressure::Normal => base,
        Pressure::SoftCapped => base / 2,
        Pressure::PriorityDowngrade => min_u64(base, 512 * MIB),
        Pressure::EmergencyEvict => 0,
    };
    if vram_cap == 0 {
        return 0;
    }
    let ram_oom = matches!(avail_phys_bytes, Some(a) if a < 768 * MIB);
    let ram_abundant = matches!(avail_phys_bytes, Some(a) if a >= 3 * GIB);
    let commit_emerg = commit_emergency_floor(total_phys_bytes);
    let commit_down = commit_downgrade_floor(total_phys_bytes);
    let commit_soft = commit_soft_floor(total_phys_bytes);
    // Drain kept mips before Windows hits commit exhaustion (< 768 MiB on 32+ GB, < 512 MiB on
    // 16–24 GB) or critical physical RAM exhaustion (< 768 MiB) so pagefile thrashing never starts.
    let commit_oom = matches!(commit_spare_bytes, Some(c) if c < commit_emerg);
    if ram_oom || commit_oom {
        return 0;
    }
    let ram_critical = matches!(avail_phys_bytes, Some(a) if a < 1536 * MIB);
    if ram_critical {
        return min_u64(vram_cap, 512 * MIB);
    }
    // Below `commit_downgrade_floor` (`1.5 GiB` on 32 GB, `1.0 GiB` on 16–24 GB), taper kept mips
    // smoothly: `<= 512 MiB` when `< 1.0 GiB` spare or tight physical RAM, or `min(vram_cap / 2,
    // 1.5 GiB)` across `1.0..1.5 GiB` spare with abundant DDR5 and healthy local VRAM.
    if let Some(c) = commit_spare_bytes
        && c < commit_down
    {
        if matches!(vram_pressure, Pressure::Normal) && ram_abundant && c >= 1024 * MIB {
            return min_u64(vram_cap / 2, 1536 * MIB);
        }
        return min_u64(vram_cap, 512 * MIB);
    }
    let ram_healthy = match avail_phys_bytes {
        Some(a) => a >= 2 * GIB,
        None => !matches!(host_pressure, Pressure::EmergencyEvict),
    };
    let commit_healthy = match commit_spare_bytes {
        Some(c) => c >= commit_down,
        None => !matches!(host_pressure, Pressure::EmergencyEvict),
    };
    if matches!(vram_pressure, Pressure::Normal) && ram_healthy && commit_healthy {
        let vram_floor = min_u64(base, RESIDENT_KEPT_MIN_BYTES);
        let soft_cap = match commit_spare_bytes {
            Some(c) => soft_capped_commit_taper(vram_cap, vram_floor, c, commit_down, commit_soft),
            None => max_u64((vram_cap * 3) / 4, vram_floor),
        };
        match host_pressure {
            Pressure::Normal => vram_cap,
            Pressure::SoftCapped => soft_cap,
            Pressure::PriorityDowngrade | Pressure::EmergencyEvict => {
                min_u64(max_u64(vram_cap / 2, vram_floor), soft_cap)
            }
        }
    } else {
        match host_pressure {
            Pressure::Normal => vram_cap,
            Pressure::SoftCapped => match commit_spare_bytes {
                Some(c) => soft_capped_commit_taper(vram_cap, 0, c, commit_down, commit_soft),
                None => (vram_cap * 3) / 4,
            },
            Pressure::PriorityDowngrade | Pressure::EmergencyEvict => min_u64(vram_cap, 512 * MIB),
        }
    }
}

/// Legacy single-pressure kept-mip cache ceiling helper (maps unified pressure directly onto the
/// VRAM gate with `host_pressure = Normal`). Prefer [`kept_mip_ceiling_for_split`] at live sites.
#[inline]
pub const fn kept_mip_ceiling_for(
    soft_ceiling_bytes: u64,
    total_phys_bytes: u64,
    pressure: Pressure,
    explicit_cap: Option<u64>,
) -> u64 {
    kept_mip_ceiling_for_split(
        soft_ceiling_bytes,
        total_phys_bytes,
        pressure,
        Pressure::Normal,
        None,
        None,
        explicit_cap,
    )
}

/// Parses `PEGASUS_HIGH_VRAM_RESIDENT`: `1/on/true/yes` -> `Some(true)`,
/// `0/off/false/no` -> `Some(false)`, anything else -> `None`.
pub fn parse_env_flag(raw: Option<&str>) -> Option<bool> {
    let word = raw?.trim();
    if word == "1"
        || ["on", "true", "yes"]
            .iter()
            .any(|v| word.eq_ignore_ascii_case(v))
    {
        Some(true)
    } else if word == "0"
        || ["off", "false", "no"]
            .iter()
            .any(|v| word.eq_ignore_ascii_case(v))
    {
        Some(false)
    } else {
        None
    }
}

/// Startup environment override (`PEGASUS_HIGH_VRAM_RESIDENT`), read once.
fn env_override() -> Option<bool> {
    static ENV_FLAG: OnceLock<Option<bool>> = OnceLock::new();
    *ENV_FLAG.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_HIGH_VRAM_RESIDENT").ok();
        parse_env_flag(raw.as_deref())
    })
}

/// Default policy for public builds: strictly OFF unless opted in.
pub const DEFAULT_ENABLED: bool = false;

static REQUESTED: AtomicBool = AtomicBool::new(DEFAULT_ENABLED);
static HAS_SAMPLE: AtomicBool = AtomicBool::new(false);
static ELIGIBLE: AtomicBool = AtomicBool::new(false);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static PRIORITY_ELEVATED: AtomicBool = AtomicBool::new(false);
static VRAM_PRESSURE: AtomicU8 = AtomicU8::new(Pressure::Normal as u8);
static HOST_PRESSURE: AtomicU8 = AtomicU8::new(Pressure::Normal as u8);
static PRESSURE: AtomicU8 = AtomicU8::new(Pressure::Normal as u8);

const UNKNOWN_BYTES: u64 = u64::MAX;

static LAST_DEDICATED: AtomicU64 = AtomicU64::new(0);
static LAST_BUDGET: AtomicU64 = AtomicU64::new(0);
static LAST_IN_USE: AtomicU64 = AtomicU64::new(0);
static LAST_AVAIL_PHYS: AtomicU64 = AtomicU64::new(UNKNOWN_BYTES);
static LAST_COMMIT_USED: AtomicU64 = AtomicU64::new(0);
static LAST_COMMIT_LIMIT: AtomicU64 = AtomicU64::new(0);
static LAST_COMMIT_SPARE: AtomicU64 = AtomicU64::new(UNKNOWN_BYTES);

static LOGGED_REFUSAL: AtomicBool = AtomicBool::new(false);
static BAR_UPLOAD_ALLOCS: AtomicU64 = AtomicU64::new(0);
static BAR_UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);

/// Returns whether High-VRAM Resident Mode is requested by env override or settings.
#[inline]
pub fn is_requested() -> bool {
    env_override().unwrap_or_else(|| REQUESTED.load(Ordering::Relaxed))
}

/// Updates the user-requested toggle (from `settings.ini` or live `F1` menu).
/// Immediately re-evaluates eligibility, dynamic residency priority, and spare heap caps.
pub fn set_requested(want: bool) {
    let prev = REQUESTED.swap(want, Ordering::Relaxed);
    if HAS_SAMPLE.load(Ordering::Acquire) {
        let dedicated = LAST_DEDICATED.load(Ordering::Relaxed);
        let budget = LAST_BUDGET.load(Ordering::Relaxed);
        let in_use = LAST_IN_USE.load(Ordering::Relaxed);
        apply_state(dedicated, budget, in_use);
    } else if prev != want {
        tracing::info!(
            requested = is_requested(),
            "resident: High-VRAM Resident Mode preference updated (awaiting DXGI probe)"
        );
    }
}

/// Returns whether High-VRAM Resident Mode is currently active (`requested && eligible`).
#[inline]
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Returns whether the probed GPU hardware meets the `>= 20 GiB` eligibility guard.
#[inline]
pub fn is_eligible() -> bool {
    ELIGIBLE.load(Ordering::Relaxed)
}

/// Returns the current live local-VRAM pressure tier (independent of host DDR5/commit pressure).
///
/// Pure GPU-VRAM consumers (`DXR 1.2 OMM`, `BlasVault`, WDDM VRAM residency priority, GPU VRAM
/// `TTDB` tiering, local VRAM placements) query this so host DDR5/commit pressure on a high-VRAM
/// GPU never disables or throttles pure-VRAM subsystems.
#[inline]
pub fn vram_pressure() -> Pressure {
    Pressure::from_u8(VRAM_PRESSURE.load(Ordering::Relaxed))
}

/// Returns the current live host DDR5 / Windows virtual commit pressure tier.
#[inline]
pub fn host_memory_pressure() -> Pressure {
    Pressure::from_u8(HOST_PRESSURE.load(Ordering::Relaxed))
}

/// Returns the combined `max(vram_pressure(), host_memory_pressure())` pressure tier.
///
/// Host-RAM / WDDM-commit-backed caches (kept-mip cache, host shadow idle windows, CPU upload
/// staging arenas, detile read-ahead) obey this combined tier so 16–32 GB RAM hosts protect
/// Windows commit while also shedding cleanly on tight VRAM.
#[inline]
pub fn pressure() -> Pressure {
    Pressure::from_u8(PRESSURE.load(Ordering::Relaxed))
}

/// Returns a short lowercase label for the active combined memory pressure state.
#[inline]
pub(crate) fn pressure_label() -> &'static str {
    pressure().label()
}

/// Returns the last probed physical adapter dedicated VRAM in bytes (`0` before probe).
#[inline]
pub(crate) fn last_dedicated_vram() -> u64 {
    LAST_DEDICATED.load(Ordering::Relaxed)
}

/// Returns the last sampled free physical RAM in bytes (`None` if unavailable/unprobed).
#[inline]
pub(crate) fn last_avail_phys() -> Option<u64> {
    let raw = LAST_AVAIL_PHYS.load(Ordering::Relaxed);
    (raw != UNKNOWN_BYTES).then_some(raw)
}

/// Returns the last sampled Windows virtual commit spare in bytes (`None` if unavailable/unprobed).
#[inline]
pub(crate) fn last_commit_spare() -> Option<u64> {
    let raw = LAST_COMMIT_SPARE.load(Ordering::Relaxed);
    (raw != UNKNOWN_BYTES).then_some(raw)
}

/// Returns whether Resident Mode should elevate texture/cache heaps to `HIGH` residency priority.
#[inline]
pub fn should_elevate_priority() -> bool {
    PRIORITY_ELEVATED.load(Ordering::Relaxed)
}

/// Returns cumulative `(allocations, bytes)` served via write-only ReBAR `GPU_UPLOAD` arenas.
#[inline]
pub(crate) fn bar_upload_totals() -> (u64, u64) {
    (
        BAR_UPLOAD_ALLOCS.load(Ordering::Relaxed),
        BAR_UPLOAD_BYTES.load(Ordering::Relaxed),
    )
}

/// Evaluates Resident eligibility, pressure tier, and live priority transitions from
/// the current DXGI adapter & budget sample (called at most once per frame by `cardmem`).
pub(crate) fn update_from_sample(dedicated_bytes: u64, budget_bytes: u64, in_use_bytes: u64) {
    LAST_DEDICATED.store(dedicated_bytes, Ordering::Relaxed);
    LAST_BUDGET.store(budget_bytes, Ordering::Relaxed);
    LAST_IN_USE.store(in_use_bytes, Ordering::Relaxed);
    HAS_SAMPLE.store(true, Ordering::Release);
    apply_state(dedicated_bytes, budget_bytes, in_use_bytes);
}

fn apply_state(dedicated_bytes: u64, budget_bytes: u64, in_use_bytes: u64) {
    let req = is_requested();
    let elig = hardware_eligible(dedicated_bytes, budget_bytes);
    ELIGIBLE.store(elig, Ordering::Relaxed);

    if req && !elig && !LOGGED_REFUSAL.swap(true, Ordering::Relaxed) {
        tracing::info!(
            dedicated_mb = dedicated_bytes >> 20,
            budget_mb = budget_bytes >> 20,
            min_required_mb = MIN_DEDICATED_BYTES >> 20,
            "resident: High-VRAM Resident Mode requested but refused (requires >= 20 GiB dedicated VRAM and budget)"
        );
    }

    let now_active = req && elig;
    let prev_active = ACTIVE.swap(now_active, Ordering::Relaxed);
    if now_active != prev_active {
        crate::low_vram::update_from_sample(
            dedicated_bytes,
            budget_bytes,
            in_use_bytes,
            crate::low_vram::last_shared_in_use(),
            now_active,
        );
    }

    let total_phys = crate::host::total_physical_ram().unwrap_or(0);
    let avail_phys = crate::host::available_physical_ram();
    let commit = crate::host::commit_status();
    LAST_AVAIL_PHYS.store(avail_phys.unwrap_or(UNKNOWN_BYTES), Ordering::Relaxed);
    if let Some(c) = commit {
        LAST_COMMIT_USED.store(c.committed, Ordering::Relaxed);
        LAST_COMMIT_LIMIT.store(c.limit, Ordering::Relaxed);
        LAST_COMMIT_SPARE.store(c.spare, Ordering::Relaxed);
    } else {
        LAST_COMMIT_SPARE.store(UNKNOWN_BYTES, Ordering::Relaxed);
    }

    let prev_vram_pressure = Pressure::from_u8(VRAM_PRESSURE.load(Ordering::Relaxed));
    let prev_host_pressure = Pressure::from_u8(HOST_PRESSURE.load(Ordering::Relaxed));
    let split = classify_pressure_split_with_hysteresis(
        budget_bytes,
        in_use_bytes,
        total_phys,
        avail_phys,
        commit.map(|c| c.spare),
        prev_vram_pressure,
        prev_host_pressure,
    );
    VRAM_PRESSURE.store(split.vram as u8, Ordering::Relaxed);
    HOST_PRESSURE.store(split.host as u8, Ordering::Relaxed);
    let prev_pressure = Pressure::from_u8(PRESSURE.swap(split.combined as u8, Ordering::Relaxed));

    if now_active != prev_active {
        if now_active {
            tracing::info!(
                dedicated_mb = dedicated_bytes >> 20,
                budget_mb = budget_bytes >> 20,
                soft_ceiling_mb = soft_ceiling(budget_bytes) >> 20,
                downgrade_mb = priority_downgrade_limit(budget_bytes) >> 20,
                emergency_mb = emergency_evict_limit(budget_bytes) >> 20,
                vram_pressure = split.vram.label(),
                host_pressure = split.host.label(),
                kept_mip_cap_mb = kept_mip_ceiling_for_split(
                    soft_ceiling(budget_bytes),
                    total_phys,
                    split.vram,
                    split.host,
                    avail_phys,
                    commit.map(|c| c.spare),
                    None
                ) >> 20,
                commit_soft_floor_mb = commit_soft_floor(total_phys) >> 20,
                commit_spare_mb = commit.map_or(0, |c| c.spare >> 20),
                free_ram_mb = avail_phys.map_or(0, |b| b >> 20),
                "resident: High-VRAM Resident Mode ENGAGED"
            );
        } else {
            tracing::info!(
                dedicated_mb = dedicated_bytes >> 20,
                budget_mb = budget_bytes >> 20,
                "resident: High-VRAM Resident Mode disengaged"
            );
        }
    } else if split.vram != prev_vram_pressure
        || split.host != prev_host_pressure
        || split.combined != prev_pressure
    {
        tracing::info!(
            from = prev_pressure.label(),
            to = split.combined.label(),
            vram_from = prev_vram_pressure.label(),
            vram_pressure = split.vram.label(),
            host_from = prev_host_pressure.label(),
            host_pressure = split.host.label(),
            resident_active = now_active,
            in_use_mb = in_use_bytes >> 20,
            budget_mb = budget_bytes >> 20,
            soft_ceiling_mb = vram_soft_ceiling(budget_bytes) >> 20,
            commit_used_mb = commit.map_or(0, |c| c.committed >> 20),
            commit_limit_mb = commit.map_or(0, |c| c.limit >> 20),
            commit_spare_mb = commit.map_or(0, |c| c.spare >> 20),
            free_ram_mb = avail_phys.map_or(0, |b| b >> 20),
            "resident: VRAM/host pressure transition"
        );
    }

    // Hysteresis on WDDM VRAM residency priority elevation:
    // - Elevate when Resident Mode is active and local VRAM headroom is `Normal`.
    // - Downgrade back to NORMAL when inactive OR `split.vram >= PriorityDowngrade`.
    // - Hold previous state across `SoftCapped` to avoid thrashing around the boundary.
    // Driven purely by local VRAM pressure so host DDR5/commit pressure never downgrades VRAM heaps.
    let was_elevated = PRIORITY_ELEVATED.load(Ordering::Relaxed);
    let want_elevated = if !now_active || split.vram >= Pressure::PriorityDowngrade {
        false
    } else if split.vram == Pressure::Normal {
        true
    } else {
        was_elevated
    };

    if want_elevated != was_elevated {
        PRIORITY_ELEVATED.store(want_elevated, Ordering::Relaxed);
        crate::texheap::sync_residency_priority(want_elevated);
    }

    // Immediately trim pure-VRAM BLAS vault / OMM caches ONLY on deactivation or upward local
    // VRAM pressure transitions (host DDR5/commit pressure never evicts pure-VRAM OMM/vault).
    // Kept mips are trimmed directly inside `mips::stock::Stock::look()` using combined pressure.
    if (!now_active && prev_active)
        || (split.vram >= Pressure::SoftCapped && prev_vram_pressure < split.vram)
    {
        crate::rt::trim_vault();
        crate::rt::trim_omm();
        crate::rt::trim_static_indices();
        crate::mips::trim_given_up();
        crate::mips::trim_ahead_pool();
    }
    if (!now_active && prev_active)
        || (split.vram >= Pressure::PriorityDowngrade
            && prev_vram_pressure < Pressure::PriorityDowngrade)
    {
        crate::heaps::trim_card_spares(1);
    }
    if split.host >= Pressure::PriorityDowngrade
        || (split.host >= Pressure::SoftCapped && prev_host_pressure < split.host)
    {
        static LAST_HOST_TRIM_MS: AtomicU64 = AtomicU64::new(0);
        let now_ms = elapsed_ms_since_start();
        let prev_ms = LAST_HOST_TRIM_MS.load(Ordering::Relaxed);
        let emergency = split.host == Pressure::EmergencyEvict;
        if emergency || prev_ms == 0 || now_ms.saturating_sub(prev_ms) >= 5_000 {
            LAST_HOST_TRIM_MS.store(now_ms, Ordering::Relaxed);
            crate::heaps::trim_host_spares();
            crate::heaps::trim_card_spares(card_spare_heaps());
            if emergency {
                let _ = crate::wcdemand::trim_keep_lru(0);
            }
        }
    }
}

fn elapsed_ms_since_start() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// Whether write-only staging/geometry upload buffers should use ReBAR `GPU_UPLOAD` VRAM.
/// Strictly requires active Resident Mode, `Normal` local VRAM pressure, host pressure
/// below `PriorityDowngrade`, and `cardmem::may_place(bytes)`.
#[inline]
pub(crate) fn use_bar_upload(bytes: u64) -> bool {
    is_active()
        && vram_pressure() == Pressure::Normal
        && host_memory_pressure() < Pressure::PriorityDowngrade
        && crate::cardmem::may_place(bytes)
}

/// Records a write-only `GPU_UPLOAD` BAR staging/upload allocation for telemetry.
#[inline]
pub(crate) fn note_bar_upload(bytes: u64) {
    BAR_UPLOAD_ALLOCS.fetch_add(1, Ordering::Relaxed);
    BAR_UPLOAD_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

/// Pure `CardMemory` spare-slab cap helper shared with `crate::heaps`.
#[inline]
pub(crate) const fn card_spare_heaps_for(
    active: bool,
    vram_pressure: Pressure,
    host_pressure: Pressure,
) -> usize {
    if matches!(vram_pressure, Pressure::EmergencyEvict)
        || matches!(host_pressure, Pressure::EmergencyEvict)
    {
        return 0;
    }
    if !active || !matches!(vram_pressure, Pressure::Normal) {
        return 1;
    }
    match host_pressure {
        Pressure::Normal => 3,
        Pressure::SoftCapped => 2,
        Pressure::PriorityDowngrade => 1,
        Pressure::EmergencyEvict => 0,
    }
}

/// Empty spare `128 MiB` `CardMemory` heaps retained by `crate::heaps` (scales down
/// smoothly under host commit pressure to protect Windows commit headroom).
#[inline]
pub(crate) fn card_spare_heaps() -> usize {
    card_spare_heaps_for(is_active(), vram_pressure(), host_memory_pressure())
}

/// Idle unmap timeout for `crate::sparse` reserved-buffer chunks (microseconds),
/// bounded by the proactive age-tiered VRAM trim window (`300s / 60s / 20s / 5s / 2s`).
#[inline]
pub(crate) fn sparse_idle_us() -> u64 {
    let tier_us = crate::cardmem::current_trim_age_ms().saturating_mul(1_000);
    let base_us = if !is_active() {
        2 * 1_000_000
    } else {
        match vram_pressure() {
            Pressure::Normal => 30 * 1_000_000,
            Pressure::SoftCapped | Pressure::PriorityDowngrade => 5 * 1_000_000,
            Pressure::EmergencyEvict => 500_000,
        }
    };
    base_us.min(tier_us)
}

/// Smallest title buffer promoted to VRAM (`crate::shadow::card`).
/// Keeps `CARDED` compact (`>= 256 KiB` in Resident Mode vs `1 MiB` stock) while avoiding
/// thousands of tiny buffers in `card_dirty()` and eliminating upfront L0 `SHARED` via lazy
/// `Card::cpu_side`.
#[inline]
pub(crate) fn shadow_card_least() -> u64 {
    if is_active() && vram_pressure() == Pressure::Normal {
        256 << 10
    } else {
        1 << 20
    }
}

/// Total VRAM budget for title buffer card sides (`crate::shadow::card`).
#[inline]
pub(crate) fn shadow_card_most() -> u64 {
    if is_active() && vram_pressure() == Pressure::Normal {
        4 * GIB
    } else {
        GIB
    }
}

/// Total VRAM budget for ReBAR `GPU_UPLOAD` loose windows (`crate::shadow::card`).
#[inline]
pub(crate) fn shadow_window_mapped_most() -> u64 {
    if is_active() && vram_pressure() == Pressure::Normal {
        8 * GIB
    } else {
        4 * GIB
    }
}

/// Idle retention timeout (ms) for loose title-memory shadow windows (`crate::shadow::idle`),
/// combining proactive age-tiered VRAM trim (`300s / 60s / 20s / 5s / 2s`) with host RAM headroom.
#[inline]
pub(crate) fn shadow_idle_ms(avail_phys: Option<u64>) -> u64 {
    let vram_age_ms = crate::cardmem::current_trim_age_ms();
    let host_ms = if is_active() {
        match pressure() {
            Pressure::EmergencyEvict => 2_000,
            Pressure::Normal if avail_phys.is_none_or(|free| free >= PLENTIFUL_RAM_BYTES) => 30_000,
            _ => crate::host::ram_idle_ms(avail_phys),
        }
    } else {
        crate::host::ram_idle_ms(avail_phys)
    };
    host_ms.min(vram_age_ms)
}

/// Headroom allowance for `16 MiB` GPU-owned shadow slabs (`crate::ownedslab`).
#[inline]
pub(crate) fn owned_slab_headroom() -> u64 {
    if is_active() && vram_pressure() == Pressure::Normal {
        256 * MIB
    } else {
        64 * MIB
    }
}

/// Idle retention timeout (ms) for spare upload staging arenas (`crate::staging`),
/// capped by the proactive age-tiered VRAM trim window (`300s / 60s / 20s / 5s / 2s`).
#[inline]
pub(crate) fn staging_spare_idle_ms() -> u64 {
    let vram_age_ms = crate::cardmem::current_trim_age_ms();
    let base_ms = if !is_active() {
        5_000
    } else {
        match pressure() {
            Pressure::Normal => 30_000,
            Pressure::SoftCapped | Pressure::PriorityDowngrade => 5_000,
            Pressure::EmergencyEvict => 2_000,
        }
    };
    base_ms.min(vram_age_ms)
}

/// Spare byte cap for pooled command-list scratch chunks (`crate::host::scratch`).
#[inline]
pub(crate) fn list_scratch_spare_most() -> u64 {
    if is_active() && pressure() == Pressure::Normal {
        256 * MIB
    } else {
        128 * MIB
    }
}

/// Background detile read-ahead cap (`crate::texevents::upload`).
#[inline]
pub(crate) fn tex_read_ahead_limit(avail_phys: Option<u64>) -> u64 {
    if is_active()
        && pressure() == Pressure::Normal
        && avail_phys.is_none_or(|free| free >= PLENTIFUL_RAM_BYTES)
    {
        512 * MIB
    } else {
        256 * MIB
    }
}

/// Queued geometry-piece upload backpressure cap (`crate::pieces`).
#[inline]
pub(crate) fn pieces_queue_cap() -> u64 {
    if is_active() && pressure() == Pressure::Normal {
        512 * MIB
    } else {
        256 * MIB
    }
}

/// Compact badge for the F2 performance HUD (`None` when inactive).
/// Returns `(label, is_pressure_throttled)`.
pub(crate) fn hud_status() -> Option<(String, bool)> {
    if !is_active() {
        return None;
    }
    let budget = LAST_BUDGET.load(Ordering::Relaxed);
    let ceiling_gib = soft_ceiling(budget) as f64 / (GIB as f64);
    let p = vram_pressure();
    if p >= Pressure::PriorityDowngrade {
        Some((format!("BACK-OFF ({ceiling_gib:.1}G CAP)"), true))
    } else {
        Some((format!("ON ({ceiling_gib:.1}G CAP)"), false))
    }
}

/// Localized status text for the `F1` Settings Menu footer.
pub fn status_text() -> String {
    if !HAS_SAMPLE.load(Ordering::Acquire) {
        if let Some(host) = crate::host::host_if_made() {
            let dedicated = host.card_memory_bytes();
            if dedicated > 0 && dedicated < MIN_DEDICATED_BYTES {
                let det_gb = format!("{:.1}", dedicated as f64 / (GIB as f64));
                return pegasus_core::i18n::format(
                    "status.high_vram_resident_ineligible",
                    &[&det_gb],
                );
            }
        }
        return if is_requested() {
            pegasus_core::i18n::text("status.high_vram_resident_pending").to_owned()
        } else {
            String::new()
        };
    }

    let dedicated = LAST_DEDICATED.load(Ordering::Relaxed);
    let budget = LAST_BUDGET.load(Ordering::Relaxed);
    let in_use = LAST_IN_USE.load(Ordering::Relaxed);

    if !hardware_eligible(dedicated, budget) {
        let limiting = dedicated.min(budget);
        let det_gb = format!("{:.1}", limiting as f64 / (GIB as f64));
        return pegasus_core::i18n::format("status.high_vram_resident_ineligible", &[&det_gb]);
    }

    if !is_active() {
        return String::new();
    }

    let budget_gb = format!("{:.1}", budget as f64 / (GIB as f64));
    match vram_pressure() {
        Pressure::Normal | Pressure::SoftCapped => {
            let ceil_gb = format!("{:.1}", soft_ceiling(budget) as f64 / (GIB as f64));
            pegasus_core::i18n::format("status.high_vram_resident_active", &[&budget_gb, &ceil_gb])
        }
        Pressure::PriorityDowngrade | Pressure::EmergencyEvict => {
            let used_gb = format!("{:.1}", in_use as f64 / (GIB as f64));
            pegasus_core::i18n::format(
                "status.high_vram_resident_pressure",
                &[&used_gb, &budget_gb],
            )
        }
    }
}

const TELEMETRY_PERIOD_MS: u64 = Duration::from_secs(15).as_millis() as u64;

/// Emits a concise `INFO` telemetry snapshot every 15 seconds so benchmark runs
/// capture objective VRAM, SHARED, FREE RAM, kept-mip cache, and BAR upload metrics
/// even without `RUST_LOG=debug`.
pub(crate) fn per_second_report() {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    static NEXT_MS: AtomicU64 = AtomicU64::new(0);

    let now_ms = ORIGIN.get_or_init(Instant::now).elapsed().as_millis() as u64;
    let due = NEXT_MS.load(Ordering::Relaxed);
    if now_ms < due
        || NEXT_MS
            .compare_exchange(
                due,
                now_ms + TELEMETRY_PERIOD_MS,
                Ordering::Relaxed,
                Ordering::Relaxed,
            )
            .is_err()
    {
        return;
    }

    let Some(host) = crate::host::host_if_made() else {
        return;
    };
    let Some([local, shared]) = host.video_memory_groups() else {
        return;
    };
    let avail_ram_mb = crate::host::available_physical_ram().map_or(0, |b| b >> 20);
    let game_ram_mb = crate::host::resident_private_bytes() >> 20;
    let commit = crate::host::commit_status();
    let commit_used_mb =
        commit.map_or(LAST_COMMIT_USED.load(Ordering::Relaxed), |c| c.committed) >> 20;
    let commit_limit_mb =
        commit.map_or(LAST_COMMIT_LIMIT.load(Ordering::Relaxed), |c| c.limit) >> 20;
    let commit_spare_mb =
        commit.map_or(LAST_COMMIT_SPARE.load(Ordering::Relaxed), |c| c.spare) >> 20;
    let vram_p = vram_pressure().label();
    let host_p = host_memory_pressure().label();
    let combined_p = pressure().label();
    let stock = crate::mips::stock_telemetry();
    let tex_reclaimed = crate::mips::returned_bytes();
    let uma = crate::uma_reclaim::stats();
    let total_reclaimed_mb = (tex_reclaimed + uma.extra_total_bytes()) >> 20;
    let vault = crate::rt::vault_telemetry();
    let omm = crate::rt::omm_telemetry();
    let bar_allocs = BAR_UPLOAD_ALLOCS.load(Ordering::Relaxed);
    let bar_mb = BAR_UPLOAD_BYTES.load(Ordering::Relaxed) >> 20;
    let wc_lru = crate::wcdemand::keep_lru_stats();
    let com_reaper = crate::cardmem::com_reaper_stats();
    let trim_tier = crate::cardmem::current_trim_tier().label();
    let [_, _, _, active_heaps, released_heaps] = crate::heaps::heap_counts();
    let hyperion = crate::hyperion_dstorage::global_status();
    let hyperion_backend = hyperion.as_ref().map_or("disabled", |s| s.backend.as_str());
    let hyperion_packs = hyperion.as_ref().map_or(0, |s| s.pack_count);
    let hyperion_ds_hits = hyperion.as_ref().map_or(0, |s| s.dstorage_hits);
    let hyperion_fb_hits = hyperion.as_ref().map_or(0, |s| s.fallback_hits);
    let hyperion_hits = hyperion_ds_hits + hyperion_fb_hits;
    let hyperion_misses = hyperion.as_ref().map_or(0, |s| s.misses);
    let hyperion_errors = hyperion.as_ref().map_or(0, |s| s.errors);
    let hyperion_mb = hyperion.as_ref().map_or(0, |s| s.bytes_streamed >> 20);
    let hyperion_check_ok = hyperion.as_ref().map_or(0, |s| s.check_ok);
    let hyperion_check_mismatches = hyperion.as_ref().map_or(0, |s| s.check_mismatches);
    let mode = if is_active() {
        vram_p
    } else if is_requested() {
        "refused"
    } else {
        "off"
    };

    tracing::info!(
        mode,
        vram_pressure = vram_p,
        host_pressure = host_p,
        pressure = combined_p,
        vram_mb = local[1] >> 20,
        vram_budget_mb = local[0] >> 20,
        shared_mb = shared[1] >> 20,
        free_ram_mb = avail_ram_mb,
        game_ram_mb,
        commit_used_mb,
        commit_limit_mb,
        commit_spare_mb,
        reclaimed_ddr5_mb = total_reclaimed_mb,
        reclaimed_tex_mb = tex_reclaimed >> 20,
        reclaimed_pieces_mb = uma.pieces_bytes >> 20,
        reclaimed_vertex_mb = uma.vertex_bytes >> 20,
        reclaimed_fenced_mb = uma.fence_verified_bytes >> 20,
        reclaimed_blas_mb = uma.blas_bytes >> 20,
        reclaimed_wc_mb = uma.wc_bytes >> 20,
        wc_lru_cached_mb = wc_lru.cached_bytes >> 20,
        wc_lru_hit_mb = wc_lru.hit_bytes >> 20,
        com_reaper_reaped = com_reaper.reaped_items,
        vram_trim_tier = trim_tier,
        kept_mips_mb = stock.idle_bytes >> 20,
        kept_mips_count = stock.idle_count,
        kept_mips_cap_mb = stock.ceiling >> 20,
        kept_hits = stock.hits,
        kept_misses = stock.misses,
        kept_evictions = stock.evictions,
        kept_evicted_mb = stock.evicted_bytes >> 20,
        kept_saved_mb = stock.reads_saved_bytes >> 20,
        bar_upload_allocs = bar_allocs,
        bar_upload_mb = bar_mb,
        tight_placed = crate::heaps::tight_placed_count(),
        blas_vault_hits = vault.hits,
        blas_vault_misses = vault.misses,
        blas_vault_parks = vault.parks,
        blas_vault_evictions = vault.evictions,
        blas_vault_parked_mb = vault.parked_bytes >> 20,
        blas_vault_parked_count = vault.parked_count,
        blas_vault_cap_mb = vault.cap_bytes >> 20,
        blas_compacted = vault.compactions,
        blas_compact_saved_mb = vault.compacted_saved_bytes >> 20,
        rt_refit_decimated = vault.refit_decimated,
        rt_refit_full = vault.refit_full,
        omm_arrays_built = omm.omm_arrays_built,
        omm_tris_baked = omm.omm_tris_baked,
        omm_reused_refits = omm.omm_reused_refits,
        omm_special_opaque = omm.omm_special_opaque,
        omm_special_transparent = omm.omm_special_transparent,
        omm_unknown_fallback = omm.omm_unknown_fallback,
        omm_skipped_nonalpha = omm.omm_skipped_nonalpha,
        omm_skipped_shadowcard = omm.omm_skipped_shadowcard,
        omm_skipped_multimat = omm.omm_skipped_multimat,
        omm_skipped_lowmip = omm.omm_skipped_lowmip,
        force_opaque_promoted = omm.force_opaque_promoted,
        omm_static_upgrades = omm.static_upgrades,
        omm_dynamic_upgrades = omm.dynamic_upgrades,
        omm_plain_reverts = omm.plain_reverts,
        omm_evictions = omm.evictions,
        omm_invalid_tris = omm.invalid_tris,
        omm_baked_class3 = omm.baked_class3,
        omm_baked_forbid_opaque = omm.baked_forbid_opaque,
        omm_vram_mb = omm.omm_vram_bytes >> 20,
        heaps_active = active_heaps,
        heaps_released = released_heaps,
        hyperion_backend,
        hyperion_packs,
        hyperion_hits,
        hyperion_ds_hits,
        hyperion_fb_hits,
        hyperion_misses,
        hyperion_errors,
        hyperion_mb,
        hyperion_check_ok,
        hyperion_check_mismatches,
        "resident: memory telemetry"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eligibility_refuses_sub_20gib_and_accepts_24_and_32gib_gpus() {
        // 8 GB, 12 GB, 16 GB cards must be strictly refused even when requested.
        for gib in [8u64, 12, 16, 19] {
            assert!(
                !hardware_eligible(gib * GIB, gib * GIB),
                "{gib} GiB must be refused"
            );
        }
        // Asymmetric cases: e.g. 24 GB card with --card-budget 16 GB or OS budget drop.
        assert!(!hardware_eligible(24 * GIB, 16 * GIB));
        assert!(!hardware_eligible(16 * GIB, 24 * GIB));
        assert!(!hardware_eligible(20 * GIB - 1, 20 * GIB));
        assert!(!hardware_eligible(20 * GIB, 20 * GIB - 1));

        // 20 GiB boundary, 24 GB (RTX 4090 / 3090 / RX 7900 XTX), and 32 GB (RTX 5090).
        assert!(hardware_eligible(20 * GIB, 20 * GIB));
        assert!(hardware_eligible(24 * GIB, 23 * GIB));
        assert!(hardware_eligible(32 * GIB, 31 * GIB));
    }

    #[test]
    fn dynamic_headroom_and_backoff_thresholds_match_spec() {
        for budget_gib in [24u64, 32] {
            let budget = budget_gib * GIB;
            let soft = soft_ceiling(budget);
            let downgrade = priority_downgrade_limit(budget);
            let emergency = emergency_evict_limit(budget);

            assert_eq!(budget - soft, 2560 * MIB);
            assert_eq!(budget - downgrade, 2048 * MIB);
            assert_eq!(budget - emergency, 1536 * MIB);
            assert!(soft < downgrade && downgrade < emergency && emergency < budget);

            assert_eq!(classify_pressure(budget, soft), Pressure::Normal);
            assert_eq!(classify_pressure(budget, soft + 1), Pressure::SoftCapped);
            assert_eq!(classify_pressure(budget, downgrade), Pressure::SoftCapped);
            assert_eq!(
                classify_pressure(budget, downgrade + 1),
                Pressure::PriorityDowngrade
            );
            assert_eq!(
                classify_pressure(budget, emergency),
                Pressure::PriorityDowngrade
            );
            assert_eq!(
                classify_pressure(budget, emergency + 1),
                Pressure::EmergencyEvict
            );
            assert_eq!(classify_pressure(budget, budget), Pressure::EmergencyEvict);
            assert_eq!(vram_soft_ceiling(budget), soft);
        }

        // Proportional 8 GB soft ceiling and hysteresis (eliminates 96x normal <-> soft-capped
        // ping-pong and logs real 5,996 MiB ceiling instead of 4,292 MiB on a 6,852 MiB budget).
        let budget_8g = 6_852 * MIB;
        let soft_8g = vram_soft_ceiling(budget_8g);
        assert_eq!(soft_8g >> 20, 5_995);
        let hyst_8g = vram_recovery_hysteresis(budget_8g);
        assert!(hyst_8g >= 140 * MIB && hyst_8g < (budget_8g / 8) / 5);

        // Entering SoftCapped at 6,003 MiB holds SoftCapped across 5,933..6,003 MiB dips!
        assert_eq!(
            classify_vram_pressure_with_hysteresis(budget_8g, 6_003 * MIB, Pressure::Normal),
            Pressure::SoftCapped
        );
        assert_eq!(
            classify_vram_pressure_with_hysteresis(budget_8g, 5_933 * MIB, Pressure::SoftCapped),
            Pressure::SoftCapped
        );
        // Clears back to Normal once strictly <= soft_8g - hyst_8g (~5,853 MiB).
        assert_eq!(
            classify_vram_pressure_with_hysteresis(budget_8g, 5_840 * MIB, Pressure::SoftCapped),
            Pressure::Normal
        );
    }

    #[test]
    fn kept_mip_ceiling_scales_with_vram_and_honors_explicit_cap() {
        // 24 GiB budget -> 21.5 GiB soft ceiling -> 10.75 GiB kept-mip cap.
        let ceil_24 = kept_mip_ceiling(soft_ceiling(24 * GIB), None);
        assert_eq!(ceil_24, (24 * GIB - 2560 * MIB) / 2);
        // 32 GiB budget -> 29.5 GiB soft ceiling -> clamped at 12 GiB max.
        let ceil_32 = kept_mip_ceiling(soft_ceiling(32 * GIB), None);
        assert_eq!(ceil_32, 12 * GIB);
        // Explicit PEGASUS_KEPT_MIPS_MB override always wins.
        assert_eq!(kept_mip_ceiling(soft_ceiling(32 * GIB), Some(0)), 0);
        assert_eq!(
            kept_mip_ceiling(soft_ceiling(32 * GIB), Some(4 * GIB)),
            4 * GIB
        );
    }

    #[test]
    fn default_is_off_and_env_parser_handles_bool_tokens() {
        const { assert!(!DEFAULT_ENABLED) };
        assert_eq!(parse_env_flag(None), None);
        assert_eq!(parse_env_flag(Some("")), None);
        assert_eq!(parse_env_flag(Some("maybe")), None);
        for off in ["0", "off", "OFF", "false", "FALSE", " no "] {
            assert_eq!(parse_env_flag(Some(off)), Some(false), "{off:?}");
        }
        for on in ["1", "on", "ON", "true", "TRUE", " yes "] {
            assert_eq!(parse_env_flag(Some(on)), Some(true), "{on:?}");
        }
    }

    #[test]
    fn host_commit_and_ram_pressure_scales_proportionally_with_hysteresis() {
        // 16 GiB RAM -> 2.0/1.0/0.5 GiB commit floors, 2.5/2.125/0.75 GiB RAM floors.
        assert_eq!(commit_soft_floor(16 * GIB), 2 * GIB);
        assert_eq!(commit_downgrade_floor(16 * GIB), 1024 * MIB);
        assert_eq!(commit_emergency_floor(16 * GIB), 512 * MIB);
        assert_eq!(ram_soft_floor(16 * GIB), 2560 * MIB);
        assert_eq!(ram_downgrade_floor(16 * GIB), 2176 * MIB);
        assert_eq!(ram_emergency_floor(16 * GIB), 768 * MIB);

        // 24 GiB RAM -> 2.0/1.0/0.5 GiB commit floors, 3.75/3.1875/1.125 GiB RAM floors.
        assert_eq!(commit_soft_floor(24 * GIB), 2 * GIB);
        assert_eq!(commit_downgrade_floor(24 * GIB), 1024 * MIB);
        assert_eq!(commit_emergency_floor(24 * GIB), 512 * MIB);
        assert_eq!(ram_soft_floor(24 * GIB), 3840 * MIB);
        assert_eq!(ram_downgrade_floor(24 * GIB), 3264 * MIB);
        assert_eq!(ram_emergency_floor(24 * GIB), 1152 * MIB);

        // 32 GiB RAM -> 2.5/1.5/0.75 GiB commit floors, 5.0/4.25/1.5 GiB RAM floors.
        assert_eq!(commit_soft_floor(32 * GIB), 2560 * MIB);
        assert_eq!(commit_downgrade_floor(32 * GIB), 1536 * MIB);
        assert_eq!(commit_emergency_floor(32 * GIB), 768 * MIB);
        assert_eq!(ram_soft_floor(32 * GIB), 5 * GIB);
        assert_eq!(ram_downgrade_floor(32 * GIB), 4352 * MIB);
        assert_eq!(ram_emergency_floor(32 * GIB), 1536 * MIB);

        // 64 GiB RAM -> 3.0/1.5/0.75 GiB commit floors, 5.0/4.25/1.5 GiB RAM floors.
        assert_eq!(commit_soft_floor(64 * GIB), 3 * GIB);
        assert_eq!(commit_downgrade_floor(64 * GIB), 1536 * MIB);
        assert_eq!(commit_emergency_floor(64 * GIB), 768 * MIB);
        assert_eq!(ram_soft_floor(64 * GIB), 5 * GIB);

        // Healthy 32 GiB desktop headroom (5.5-8.5 GiB free DDR5, >= 2.5 GiB commit spare) stays Normal.
        assert_eq!(
            classify_host_pressure(
                32 * GIB,
                Some(5632 * MIB),
                Some(3365 * MIB),
                Pressure::Normal
            ),
            Pressure::Normal
        );
        // Live play.log regression: commit spare at 2,547 MiB (< 2.5 GiB) engages SoftCapped
        // even with 7.6 GiB free DDR5; commit spare at 1,047 MiB (< 1.5 GiB) engages
        // PriorityDowngrade instead of falsely reporting Normal!
        assert_eq!(
            classify_host_pressure(
                32 * GIB,
                Some(7642 * MIB),
                Some(2547 * MIB),
                Pressure::Normal
            ),
            Pressure::SoftCapped
        );
        assert_eq!(
            classify_host_pressure(
                32 * GIB,
                Some(8347 * MIB),
                Some(1047 * MIB),
                Pressure::Normal
            ),
            Pressure::PriorityDowngrade
        );
        assert_eq!(
            classify_host_pressure(
                32 * GIB,
                Some(8 * GIB),
                Some(768 * MIB - 1),
                Pressure::PriorityDowngrade
            ),
            Pressure::EmergencyEvict
        );
        // Tight physical RAM (< 5 GiB free on 32 GiB) retains full RAM + commit guards.
        assert_eq!(
            classify_host_pressure(32 * GIB, Some(4 * GIB), Some(1938 * MIB), Pressure::Normal),
            Pressure::PriorityDowngrade
        );
        assert_eq!(
            classify_host_pressure(
                32 * GIB,
                Some(4608 * MIB),
                Some(1938 * MIB),
                Pressure::Normal
            ),
            Pressure::SoftCapped
        );
        assert_eq!(
            classify_host_pressure(
                32 * GIB,
                Some(1536 * MIB - 1),
                Some(4 * GIB),
                Pressure::Normal
            ),
            Pressure::EmergencyEvict
        );
        // Recovery hysteresis (+256 MiB) prevents boundary flapping without latching across tiers.
        assert_eq!(
            classify_host_pressure(
                32 * GIB,
                Some(10 * GIB),
                Some(2560 * MIB + 128 * MIB),
                Pressure::SoftCapped
            ),
            Pressure::SoftCapped
        );
        assert_eq!(
            classify_host_pressure(
                32 * GIB,
                Some(10 * GIB),
                Some(2560 * MIB + 256 * MIB),
                Pressure::SoftCapped
            ),
            Pressure::Normal
        );
        assert_eq!(
            classify_host_pressure(
                32 * GIB,
                Some(10 * GIB),
                Some(768 * MIB + 128 * MIB),
                Pressure::EmergencyEvict
            ),
            Pressure::EmergencyEvict
        );
        assert_eq!(
            classify_host_pressure(
                32 * GIB,
                Some(10 * GIB),
                Some(768 * MIB + 256 * MIB),
                Pressure::EmergencyEvict
            ),
            Pressure::PriorityDowngrade
        );
    }

    #[test]
    fn kept_mip_ceiling_for_bounds_by_ram_tier_and_scales_under_pressure() {
        let soft32 = soft_ceiling(32 * GIB);
        // 32 GiB RAM -> capped at 6 GiB normal, 3 GiB SoftCapped, 512 MiB Downgrade, 0 Emergency.
        assert_eq!(
            kept_mip_ceiling_for(soft32, 32 * GIB, Pressure::Normal, None),
            6 * GIB
        );
        assert_eq!(
            kept_mip_ceiling_for(soft32, 32 * GIB, Pressure::SoftCapped, None),
            3 * GIB
        );
        assert_eq!(
            kept_mip_ceiling_for(soft32, 32 * GIB, Pressure::PriorityDowngrade, None),
            512 * MIB
        );
        assert_eq!(
            kept_mip_ceiling_for(soft32, 32 * GIB, Pressure::EmergencyEvict, None),
            0
        );
        // 64 GiB RAM -> allows full 12 GiB normal, halved to 6 GiB on SoftCapped.
        assert_eq!(
            kept_mip_ceiling_for(soft32, 64 * GIB, Pressure::Normal, None),
            12 * GIB
        );
        assert_eq!(
            kept_mip_ceiling_for(soft32, 64 * GIB, Pressure::SoftCapped, None),
            6 * GIB
        );
        // 24 GiB RAM -> capped at 4 GiB normal.
        assert_eq!(
            kept_mip_ceiling_for(soft32, 24 * GIB, Pressure::Normal, None),
            4 * GIB
        );
    }

    #[test]
    fn kept_mip_ceiling_split_protects_vram_cache_while_enforcing_early_commit_backoff() {
        let soft32 = soft_ceiling(32 * GIB);
        let soft24 = soft_ceiling(24 * GIB);

        // SoftCapped commit headroom (1,938 MiB between 2.5 GiB soft and 1.5 GiB downgrade on 32 GB)
        // tapers proactively below 75% (4.5 GiB) while still holding >= 4 GiB without storm-evicting.
        let cap_downtown = kept_mip_ceiling_for_split(
            soft32,
            32 * GIB,
            Pressure::Normal,
            Pressure::SoftCapped,
            Some(5632 * MIB),
            Some(1938 * MIB),
            None,
        );
        assert!(
            (4 * GIB..(6 * GIB * 3) / 4).contains(&cap_downtown),
            "expected tapered cap in [4.0 GiB, 4.5 GiB), got {} MiB",
            cap_downtown >> 20
        );

        // Pure RAM-triggered SoftCapped (plentiful commit >= commit_soft) retains full 75% (4.5 GiB).
        assert_eq!(
            kept_mip_ceiling_for_split(
                soft32,
                32 * GIB,
                Pressure::Normal,
                Pressure::SoftCapped,
                Some(4608 * MIB),
                Some(4 * GIB),
                None,
            ),
            (6 * GIB * 3) / 4
        );

        // Above commit_downgrade_floor with healthy RAM (>= 2 GiB) and Normal VRAM, even
        // elevated host_pressure holds at least the 2 GiB VRAM-backed floor.
        for (soft, ram, commit) in [
            (soft32, 32 * GIB, 2 * GIB),
            (soft24, 24 * GIB, 1200 * MIB),
            (soft32, 64 * GIB, 2 * GIB),
        ] {
            let cap = kept_mip_ceiling_for_split(
                soft,
                ram,
                Pressure::Normal,
                Pressure::EmergencyEvict,
                Some(2 * GIB),
                Some(commit),
                None,
            );
            assert!(cap >= 2 * GIB, "ram={} cap={}", ram >> 30, cap >> 20);
        }

        // Live play.log regression: 1,047 MiB commit spare on 32 GB with abundant DDR5
        // smoothly caps kept mips to 1.5 GiB (below 1.0 GiB -> 512 MiB; below 768 MiB -> 0).
        assert_eq!(
            kept_mip_ceiling_for_split(
                soft32,
                32 * GIB,
                Pressure::Normal,
                Pressure::PriorityDowngrade,
                Some(7 * GIB),
                Some(1047 * MIB),
                None,
            ),
            1536 * MIB
        );
        assert_eq!(
            kept_mip_ceiling_for_split(
                soft32,
                32 * GIB,
                Pressure::Normal,
                Pressure::PriorityDowngrade,
                Some(7 * GIB),
                Some(900 * MIB),
                None,
            ),
            512 * MIB
        );
        assert_eq!(
            kept_mip_ceiling_for_split(
                soft32,
                32 * GIB,
                Pressure::Normal,
                Pressure::EmergencyEvict,
                Some(7 * GIB),
                Some(700 * MIB),
                None,
            ),
            0
        );
        // Genuine critical physical RAM pressure (< 1.5 GiB free RAM) dampens to 512 MiB;
        // imminent RAM OOM (< 768 MiB) or tight-RAM commit emergency (< 512 MiB on 24 GB) drains to 0.
        assert_eq!(
            kept_mip_ceiling_for_split(
                soft32,
                32 * GIB,
                Pressure::Normal,
                Pressure::EmergencyEvict,
                Some(1200 * MIB),
                Some(2 * GIB),
                None,
            ),
            512 * MIB
        );
        assert_eq!(
            kept_mip_ceiling_for_split(
                soft32,
                32 * GIB,
                Pressure::Normal,
                Pressure::EmergencyEvict,
                Some(512 * MIB),
                Some(2 * GIB),
                None,
            ),
            0
        );
        assert_eq!(
            kept_mip_ceiling_for_split(
                soft24,
                24 * GIB,
                Pressure::Normal,
                Pressure::EmergencyEvict,
                Some(2 * GIB),
                Some(400 * MIB),
                None,
            ),
            0
        );

        // VRAM EmergencyEvict ALWAYS drops kept mips to 0 immediately even with 64 GiB free RAM.
        assert_eq!(
            kept_mip_ceiling_for_split(
                soft32,
                64 * GIB,
                Pressure::EmergencyEvict,
                Pressure::Normal,
                Some(40 * GIB),
                Some(40 * GIB),
                None,
            ),
            0
        );
    }

    #[test]
    fn vram_and_host_pressure_domains_are_independent_for_high_vram_and_low_vram_gpus() {
        // Case 1 (RTX 5090 32 GB VRAM + 32 GB DDR5 host under real host-RAM/commit tightness):
        // 12 GiB used / 30 GiB VRAM budget is completely healthy (`Normal`), while 2.0 GiB free
        // DDR5 on 32 GiB RAM trips host `PriorityDowngrade`.
        let split_hi_vram = classify_pressure_split(
            30 * GIB,
            12 * GIB,
            32 * GIB,
            Some(2 * GIB),
            Some(1800 * MIB),
            Pressure::Normal,
        );
        assert_eq!(split_hi_vram.vram, Pressure::Normal);
        assert_eq!(split_hi_vram.host, Pressure::PriorityDowngrade);
        assert_eq!(split_hi_vram.combined, Pressure::PriorityDowngrade);

        // Pure GPU-VRAM consumers (`DXR 1.2 OMM`, `BlasVault`) obey ONLY `vram_pressure` -> stay ON!
        let omm = crate::rt::omm::omm_policy_for(
            12,
            0x69,
            true,
            32 * GIB,
            false,
            split_hi_vram.vram,
            true,
            None,
            true,
            None,
            None,
        );
        assert!(omm.omm_enabled);
        assert!(omm.allow_new_omm_bakes);
        assert_eq!(omm.budget_bytes, 512 * MIB);
        let (vault_blas, vault_pos) =
            crate::rt::vault::vault_caps_for(32 * GIB, 30 * GIB, true, false, split_hi_vram.vram);
        assert!(vault_blas >= 2048 * MIB && vault_pos == 512 * MIB);

        // VRAM-backed kept-mip cache dampens gently under host PriorityDowngrade when commit is
        // still above 1.5 GiB (holding 3 GiB on 32 GiB RAM) instead of storm-evicting to 0!
        assert_eq!(
            kept_mip_ceiling_for_split(
                soft_ceiling(30 * GIB),
                32 * GIB,
                split_hi_vram.vram,
                split_hi_vram.host,
                Some(2 * GIB),
                Some(1800 * MIB),
                None
            ),
            3 * GIB
        );

        // Case 2 (8 GB GPU tight on VRAM, plentiful 32 GB host RAM):
        // 7.3 GiB used / 8.0 GiB budget crosses 90% downgrade limit (`7.2 GiB`) -> `PriorityDowngrade`.
        let split_lo_vram = classify_pressure_split(
            8 * GIB,
            73 * GIB / 10,
            32 * GIB,
            Some(16 * GIB),
            Some(20 * GIB),
            Pressure::Normal,
        );
        assert_eq!(split_lo_vram.vram, Pressure::PriorityDowngrade);
        assert_eq!(split_lo_vram.host, Pressure::Normal);
        assert_eq!(split_lo_vram.combined, Pressure::PriorityDowngrade);

        // BOTH pure-VRAM caches (OMM, BlasVault) AND VRAM-backed kept mips shed cleanly!
        let omm_tight = crate::rt::omm::omm_policy_for(
            12,
            0x69,
            true,
            16 * GIB,
            false,
            split_lo_vram.vram,
            true,
            None,
            true,
            None,
            None,
        );
        assert!(!omm_tight.omm_enabled);
        assert!(!omm_tight.allow_new_omm_bakes);
        assert_eq!(omm_tight.budget_bytes, 0);
        assert_eq!(
            crate::rt::vault::vault_caps_for(16 * GIB, 16 * GIB, false, false, split_lo_vram.vram),
            (0, 0)
        );
        assert_eq!(
            kept_mip_ceiling_for_split(
                soft_ceiling(24 * GIB),
                32 * GIB,
                split_lo_vram.vram,
                split_lo_vram.host,
                Some(16 * GIB),
                Some(20 * GIB),
                None
            ),
            512 * MIB
        );

        // Case 3: Zero budget (pre-probe) is always Normal; 8/12/16 GiB proportional thresholds.
        assert_eq!(classify_vram_pressure(0, 10 * GIB), Pressure::Normal);
        assert_eq!(classify_vram_pressure(8 * GIB, 7 * GIB), Pressure::Normal);
        assert_eq!(
            classify_vram_pressure(8 * GIB, 7 * GIB + 1),
            Pressure::SoftCapped
        );
        let emerg_8g = 8 * GIB - (3 * GIB) / 5;
        assert_eq!(
            classify_vram_pressure(8 * GIB, emerg_8g),
            Pressure::PriorityDowngrade
        );
        assert_eq!(
            classify_vram_pressure(8 * GIB, emerg_8g + 1),
            Pressure::EmergencyEvict
        );
        assert_eq!(classify_vram_pressure(16 * GIB, 14 * GIB), Pressure::Normal);
        assert_eq!(
            classify_vram_pressure(16 * GIB, 14 * GIB + 1),
            Pressure::SoftCapped
        );
    }

    #[test]
    fn soft_capped_commit_backoff_tapers_smoothly_across_ram_tiers_without_cliff() {
        let soft32 = soft_ceiling(32 * GIB);
        let soft24 = soft_ceiling(24 * GIB);

        // Verify strictly monotonic taper from 75% at commit_soft down to max(35%, 2 GiB)
        // at commit_downgrade across 16 GiB, 24 GiB, 32 GiB, and 64 GiB RAM tiers.
        for (soft, ram, expected_base) in [
            (soft24, 16 * GIB, 4 * GIB),
            (soft24, 24 * GIB, 4 * GIB),
            (soft32, 32 * GIB, 6 * GIB),
            (soft32, 64 * GIB, 12 * GIB),
        ] {
            let c_soft = commit_soft_floor(ram);
            let c_down = commit_downgrade_floor(ram);
            let top = kept_mip_ceiling_for_split(
                soft,
                ram,
                Pressure::Normal,
                Pressure::SoftCapped,
                Some(8 * GIB),
                Some(c_soft),
                None,
            );
            let bottom = kept_mip_ceiling_for_split(
                soft,
                ram,
                Pressure::Normal,
                Pressure::SoftCapped,
                Some(8 * GIB),
                Some(c_down),
                None,
            );
            assert_eq!(top, (expected_base * 3) / 4, "ram={} GiB top", ram >> 30);
            let expected_bottom = max_u64((expected_base * 35) / 100, 2 * GIB);
            assert_eq!(bottom, expected_bottom, "ram={} GiB bottom", ram >> 30);
            assert!(
                bottom < top,
                "ram={} GiB must taper downward from {} MiB to {} MiB",
                ram >> 30,
                top >> 20,
                bottom >> 20
            );

            // Sample 16 evenly spaced points across [c_down .. c_soft] and verify zero inversions
            // and bounded per-step delta (no flat-plateau cliff).
            let mut prev_cap = top;
            let mut prev_spare = c_soft;
            for step in 1..=16u64 {
                let spare = c_soft - ((c_soft - c_down) * step) / 16;
                let cap = kept_mip_ceiling_for_split(
                    soft,
                    ram,
                    Pressure::Normal,
                    Pressure::SoftCapped,
                    Some(8 * GIB),
                    Some(spare),
                    None,
                );
                assert!(
                    (bottom..=prev_cap).contains(&cap),
                    "ram={} GiB non-monotonic at spare={} MiB (prev={} MiB -> cap={} MiB)",
                    ram >> 30,
                    spare >> 20,
                    prev_cap >> 20,
                    cap >> 20
                );
                // PriorityDowngrade must never exceed SoftCapped at the same commit spare.
                let pd_cap = kept_mip_ceiling_for_split(
                    soft,
                    ram,
                    Pressure::Normal,
                    Pressure::PriorityDowngrade,
                    Some(2 * GIB),
                    Some(spare),
                    None,
                );
                assert!(
                    (2 * GIB..=cap).contains(&pd_cap),
                    "ram={} GiB PriorityDowngrade ({} MiB) must stay <= SoftCapped ({} MiB) and >= 2 GiB",
                    ram >> 30,
                    pd_cap >> 20,
                    cap >> 20
                );
                assert!(spare <= prev_spare);
                prev_cap = cap;
                prev_spare = spare;
            }
        }

        // 32 GiB live driving regression: transition across 1.5 GiB (1536 -> 1535 MiB) drops by
        // only ~614 MiB (2,150 -> 1,536 MiB) instead of the old 3,072 MiB eviction cliff!
        let at_down = kept_mip_ceiling_for_split(
            soft32,
            32 * GIB,
            Pressure::Normal,
            Pressure::SoftCapped,
            Some(6 * GIB),
            Some(1536 * MIB),
            None,
        );
        let below_down = kept_mip_ceiling_for_split(
            soft32,
            32 * GIB,
            Pressure::Normal,
            Pressure::PriorityDowngrade,
            Some(6 * GIB),
            Some(1535 * MIB),
            None,
        );
        assert_eq!(below_down, 1536 * MIB);
        assert!(
            at_down.saturating_sub(below_down) < 768 * MIB,
            "transition across 1.5 GiB downgrade floor must not cliff-drop: {} MiB -> {} MiB",
            at_down >> 20,
            below_down >> 20
        );
    }
}
