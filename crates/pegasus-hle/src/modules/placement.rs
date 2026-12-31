//! Host-adaptive CPU affinity and thread placement for Xbox Series titles.
//!
//! Xbox Series consoles expose 14 uniform logical processors to title code
//! (7 physical cores with 2-way SMT). Titles distribute threads across those
//! 14 indices using `SetThreadGroupAffinity`, while middleware occasionally
//! calls `SetThreadAffinityMask`. On PC hardware, logical processor numbering
//! varies widely across single-CCD X3D chips, asymmetric/symmetric dual-CCD
//! Ryzen CPUs, hybrid P/E-core Intel CPUs, and Linux/Proton schedulers.
//!
//! The `PEGASUS_CORES` environment variable controls placement strategy:
//! - `fast` (default): identifies the host's optimal compute domain (highest
//!   efficiency class intersected with the preferred L3 cache domain) inside
//!   the process's allowed affinity mask. When that domain is a strict subset
//!   of the process mask, title threads and GPU frame workers are pinned to it
//!   individually on startup while background threads (shader compilation,
//!   streaming I/O, audio, host drivers) remain free across all process CPUs.
//!   When all process processors are already uniform, no thread pinning is
//!   imposed. Title `SetThreadGroupAffinity` requests are suppressed so console
//!   indices cannot misplace threads.
//! - `title`: translates console logical processor indices `0..14` one-to-one
//!   onto distinct fast physical cores when the host provides at least 14 of
//!   them within processor group 0; otherwise console masks are dropped.
//! - `free`: disables all pinning and ignores title group-affinity masks.

#![allow(non_snake_case, clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{
    Mutex, Once, OnceLock,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

use crate::modules::files::host;
use crate::{HleModule, hle_export};

/// Win32 `GROUP_AFFINITY` ABI structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Win32GroupAffinity {
    processor_mask: usize,
    processor_group: u16,
    reserved_words: [u16; 3],
}

/// Number of logical processors exposed to title code on Xbox Series hardware.
const XBOX_TITLE_THREADS: usize = 14;

/// Win32 `LOGICAL_PROCESSOR_RELATIONSHIP::RelationProcessorCore`.
const REL_PROCESSOR_CORE: u32 = 0;
/// Win32 `LOGICAL_PROCESSOR_RELATIONSHIP::RelationCache`.
const REL_CACHE: u32 = 2;
/// Win32 `CREATE_SUSPENDED` thread creation flag.
const WIN32_CREATE_SUSPENDED: u32 = 0x0000_0004;

/// Win32 thread priority levels used by RAGE and PegasusVI scheduling normalization.
pub const THREAD_PRIORITY_LOWEST: i32 = -2;
pub const THREAD_PRIORITY_NORMAL: i32 = 0;
pub const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;
pub const THREAD_PRIORITY_HIGHEST: i32 = 2;
pub const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;

/// Physical processor core reported by the host OS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CoreEntry {
    efficiency_class: u8,
    logical_mask: u64,
}

/// Level-3 cache domain within processor group 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct L3Domain {
    size_bytes: u32,
    logical_mask: u64,
}

/// Reason a host cannot supply one dedicated fast physical core per console thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TopologyIssue {
    Unavailable,
    MultiGroup,
    InsufficientFastCores(usize),
}

/// Parsed single-group CPU topology snapshot.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct HostTopology {
    cores: Vec<CoreEntry>,
    l3_domains: Vec<L3Domain>,
}

#[inline]
fn read_le_u16(buf: &[u8], offset: usize) -> Option<u16> {
    let bytes: [u8; 2] = buf.get(offset..offset + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(bytes))
}

#[inline]
fn read_le_u32(buf: &[u8], offset: usize) -> Option<u32> {
    let bytes: [u8; 4] = buf.get(offset..offset + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

#[inline]
fn read_le_u64(buf: &[u8], offset: usize) -> Option<u64> {
    let bytes: [u8; 8] = buf.get(offset..offset + 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(bytes))
}

/// Walks a raw `GetLogicalProcessorInformationEx` buffer, yielding `(relationship, record_bytes)`.
fn walk_topology_records(buf: &[u8]) -> Option<Vec<(u32, &[u8])>> {
    let mut records: Vec<(u32, &[u8])> = Vec::new();
    let mut cursor = 0usize;
    while cursor < buf.len() {
        let relationship = read_le_u32(buf, cursor)?;
        let record_len = read_le_u32(buf, cursor + 4)? as usize;
        if record_len < 8 || cursor.checked_add(record_len)? > buf.len() {
            return None;
        }
        records.push((relationship, &buf[cursor..cursor + record_len]));
        cursor += record_len;
    }
    Some(records)
}

/// Parses `RelationProcessorCore` entries from a raw OS topology buffer.
///
/// Expected `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` layout for a core entry:
/// - `0..4`: `Relationship` (`0`)
/// - `4..8`: `Size` (`>= 48`)
/// - `9`: `Processor.EfficiencyClass`
/// - `30..32`: `Processor.GroupCount`
/// - `32..40`: `Processor.GroupMask[0].Mask`
/// - `40..42`: `Processor.GroupMask[0].Group`
fn parse_core_entries(buf: &[u8]) -> Result<Vec<CoreEntry>, TopologyIssue> {
    const MIN_CORE_RECORD_LEN: usize = 48;
    let records = walk_topology_records(buf).ok_or(TopologyIssue::Unavailable)?;
    let mut cores = Vec::new();
    for (relationship, rec) in records {
        if relationship != REL_PROCESSOR_CORE {
            continue;
        }
        if rec.len() < MIN_CORE_RECORD_LEN {
            return Err(TopologyIssue::Unavailable);
        }
        let group_count = read_le_u16(rec, 30).ok_or(TopologyIssue::Unavailable)?;
        let group_id = read_le_u16(rec, 40).ok_or(TopologyIssue::Unavailable)?;
        if group_count != 1 || group_id != 0 {
            return Err(TopologyIssue::MultiGroup);
        }
        let logical_mask = read_le_u64(rec, 32).ok_or(TopologyIssue::Unavailable)?;
        cores.push(CoreEntry {
            efficiency_class: rec[9],
            logical_mask,
        });
    }
    if cores.is_empty() {
        return Err(TopologyIssue::Unavailable);
    }
    Ok(cores)
}

/// Parses group-0 L3 `RelationCache` entries from a raw OS topology buffer.
///
/// Expected `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` layout for a cache entry:
/// - `0..4`: `Relationship` (`2`)
/// - `4..8`: `Size` (`>= 56`)
/// - `8`: `Cache.Level` (`3` for L3)
/// - `12..16`: `Cache.CacheSize`
/// - `40..48`: `Cache.GroupMask.Mask`
/// - `48..50`: `Cache.GroupMask.Group`
fn parse_l3_entries(buf: &[u8]) -> Vec<L3Domain> {
    const MIN_CACHE_RECORD_LEN: usize = 56;
    let Some(records) = walk_topology_records(buf) else {
        return Vec::new();
    };
    let mut domains = Vec::new();
    for (relationship, rec) in records {
        if relationship != REL_CACHE || rec.len() < MIN_CACHE_RECORD_LEN {
            continue;
        }
        if rec[8] != 3 || read_le_u16(rec, 48) != Some(0) {
            continue;
        }
        if let (Some(size_bytes), Some(logical_mask)) = (read_le_u32(rec, 12), read_le_u64(rec, 40))
        {
            domains.push(L3Domain {
                size_bytes,
                logical_mask,
            });
        }
    }
    domains
}

/// Queries the raw `GetLogicalProcessorInformationEx` byte buffer for `relation`.
fn query_topology_bytes(relation: u32) -> Option<Vec<u8>> {
    let query_fn = host!(
        "kernel32.dll",
        "GetLogicalProcessorInformationEx": extern "system" fn(u32, *mut u8, *mut u32) -> i32
    );
    let mut required_bytes = 0u32;
    query_fn(relation, std::ptr::null_mut(), &mut required_bytes);
    if required_bytes == 0 {
        return None;
    }
    // Backing buffer aligned to 8 bytes because the OS writes 64-bit masks inside records.
    let mut aligned = vec![0u64; (required_bytes as usize).div_ceil(size_of::<u64>())];
    if query_fn(relation, aligned.as_mut_ptr().cast(), &mut required_bytes) == 0 {
        return None;
    }
    let byte_len = (required_bytes as usize).min(aligned.len() * size_of::<u64>());
    // SAFETY: `aligned` holds `aligned.len() * 8 >= byte_len` initialized bytes.
    let raw = unsafe { std::slice::from_raw_parts(aligned.as_ptr().cast::<u8>(), byte_len) };
    Some(raw.to_vec())
}

impl HostTopology {
    fn query() -> Result<Self, TopologyIssue> {
        let core_bytes =
            query_topology_bytes(REL_PROCESSOR_CORE).ok_or(TopologyIssue::Unavailable)?;
        let cores = parse_core_entries(&core_bytes)?;
        let l3_domains = query_topology_bytes(REL_CACHE)
            .map(|buf| parse_l3_entries(&buf))
            .unwrap_or_default();
        Ok(Self { cores, l3_domains })
    }

    fn fastest_class(&self) -> Option<u8> {
        self.cores.iter().map(|c| c.efficiency_class).max()
    }

    fn fastest_logical_mask(&self) -> Option<u64> {
        let top_class = self.fastest_class()?;
        let mask = self
            .cores
            .iter()
            .filter(|c| c.efficiency_class == top_class)
            .fold(0u64, |acc, c| acc | c.logical_mask);
        (mask != 0).then_some(mask)
    }

    /// Selects the optimal L3 domain subset overlapping `fast_mask`.
    ///
    /// - Asymmetric L3 domains (e.g. X3D + standard CCD): picks the largest L3
    ///   cache domain.
    /// - Symmetric multi-CCD CPUs (multiple max-size L3 domains): picks the
    ///   lowest-numbered domain when a single CCD supplies at least
    ///   [`XBOX_TITLE_THREADS`] logical processors, avoiding cross-CCD latency;
    ///   otherwise preserves the union across all max-size domains.
    fn select_l3_mask(domains: &[L3Domain], fast_mask: u64) -> u64 {
        let Some(max_l3_bytes) = domains
            .iter()
            .filter(|d| (d.logical_mask & fast_mask) != 0)
            .map(|d| d.size_bytes)
            .max()
        else {
            return 0;
        };
        let mut eligible: Vec<u64> = domains
            .iter()
            .filter(|d| d.size_bytes == max_l3_bytes)
            .map(|d| d.logical_mask & fast_mask)
            .filter(|&m| m != 0)
            .collect();
        eligible.sort_unstable_by_key(|m| (m.trailing_zeros(), *m));
        eligible.dedup();
        if eligible.len() > 1
            && let Some(&single_ccd) = eligible
                .iter()
                .find(|&&m| m.count_ones() as usize >= XBOX_TITLE_THREADS)
        {
            return single_ccd;
        }
        eligible.into_iter().fold(0u64, |acc, m| acc | m)
    }

    /// Returns the preferred logical processor bitmask for title and frame threads.
    fn preferred_mask(&self) -> Option<u64> {
        let fast_mask = self.fastest_logical_mask()?;
        let l3_subset = Self::select_l3_mask(&self.l3_domains, fast_mask);
        Some(if l3_subset != 0 { l3_subset } else { fast_mask })
    }

    /// Assigns one distinct host physical core from the fastest efficiency class
    /// to each of the 14 console logical processors, ordered by lowest CPU index.
    fn build_console_core_table(&self) -> Result<[u64; XBOX_TITLE_THREADS], TopologyIssue> {
        let top_class = self.fastest_class().ok_or(TopologyIssue::Unavailable)?;
        let mut fast_cores: Vec<u64> = self
            .cores
            .iter()
            .filter(|c| c.efficiency_class == top_class && c.logical_mask != 0)
            .map(|c| c.logical_mask)
            .collect();
        fast_cores.sort_unstable_by_key(|m| m.trailing_zeros());
        if fast_cores.len() < XBOX_TITLE_THREADS {
            return Err(TopologyIssue::InsufficientFastCores(fast_cores.len()));
        }
        Ok(std::array::from_fn(|slot| fast_cores[slot]))
    }
}

/// Active placement mode selected via `PEGASUS_CORES`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlacementPolicy {
    FastDomain,
    TranslateConsole,
    Unmanaged,
}

fn active_policy() -> PlacementPolicy {
    static POLICY: OnceLock<PlacementPolicy> = OnceLock::new();
    *POLICY.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_CORES");
        let parsed = match raw.as_deref().map(str::trim) {
            Ok("title") => PlacementPolicy::TranslateConsole,
            Ok("free") => PlacementPolicy::Unmanaged,
            Ok("fast") | Err(_) => PlacementPolicy::FastDomain,
            Ok(invalid) => {
                tracing::warn!(
                    value = invalid,
                    "placement: unrecognized PEGASUS_CORES value (expected fast, title, or free); defaulting to fast"
                );
                PlacementPolicy::FastDomain
            }
        };
        if parsed == PlacementPolicy::Unmanaged {
            tracing::info!("placement: PEGASUS_CORES=free; leaving thread affinity unmanaged");
        }
        parsed
    })
}

/// Formats a 64-bit processor affinity mask into compact ranges (e.g. `"0-7, 12, 14-15"`).
fn format_cpu_ranges(mut mask: u64) -> String {
    let mut parts = Vec::new();
    let mut bit = 0u32;
    while mask != 0 {
        let gap = mask.trailing_zeros();
        bit += gap;
        mask >>= gap;
        let run = mask.trailing_ones();
        let last = bit + run - 1;
        if run == 1 {
            parts.push(format!("{bit}"));
        } else {
            parts.push(format!("{bit}-{last}"));
        }
        if run >= 64 {
            break;
        }
        mask >>= run;
        bit += run;
    }
    parts.join(", ")
}

/// Fast-domain and background-complement affinity masks computed under `PEGASUS_CORES=fast`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DomainMasks {
    /// Preferred compute domain (X3D V-Cache CCD or Intel P-cores) when a strict subset
    /// of the process's allowed CPUs; `None` on uniform CPUs (e.g. single-CCD 7800X3D).
    fast: Option<u64>,
    /// Strict complement (`allowed & !fast`) reserved for background streaming/decompression
    /// workers so they never evict RAGE's 3D V-Cache or P-core caches. `None` on uniform CPUs.
    background: Option<u64>,
    /// Physical core count inside the active title domain (fast domain if pinned, else allowed).
    active_physical_cores: usize,
    /// Logical processor count inside the active title domain (fast domain if pinned, else allowed).
    active_logical_cpus: usize,
}

/// Minimum logical processors inside a hybrid CPU's P-core efficiency class before
/// hard-pinning title/frame threads via `SetThreadAffinityMask`.
/// Non-HT Arrow Lake (`6P+4E` 225F, `6P+8E` 245K, `8P+12E` 265K, `8P+16E` 285K) and
/// HT-off Alder/Raptor Lake chips expose `< 12` P-core logical CPUs, so hard-pinning
/// 25+ active frame threads onto 6-8 logical CPUs starves execution; leaving `fast = None`
/// lets Windows Thread Director + P-core-first `SetThreadIdealProcessor` hints keep hot
/// threads on P-cores while overflow threads run freely on E-cores.
const MIN_HYBRID_PIN_LOGICAL_CPUS: usize = 12;

/// Pure topology-to-domain solver (unit-tested across 7950X3D, 14900K, 225F, 265K, 285K, and 7800X3D).
fn compute_domain_masks(topology: &HostTopology, allowed: u64) -> DomainMasks {
    let count_phys = |mask: u64| -> usize {
        topology
            .cores
            .iter()
            .filter(|c| (c.logical_mask & mask) != 0)
            .count()
    };
    let is_hybrid_in_allowed = {
        let mut min_eff = u8::MAX;
        let mut max_eff = 0u8;
        let mut seen = false;
        for c in &topology.cores {
            if (c.logical_mask & allowed) != 0 {
                min_eff = min_eff.min(c.efficiency_class);
                max_eff = max_eff.max(c.efficiency_class);
                seen = true;
            }
        }
        seen && max_eff > min_eff
    };
    let Some(preferred) = topology.preferred_mask() else {
        return DomainMasks {
            fast: None,
            background: None,
            active_physical_cores: count_phys(allowed),
            active_logical_cpus: allowed.count_ones() as usize,
        };
    };
    let pinned = preferred & allowed;
    if pinned == 0 || pinned == allowed {
        return DomainMasks {
            fast: None,
            background: None,
            active_physical_cores: count_phys(allowed),
            active_logical_cpus: allowed.count_ones() as usize,
        };
    }
    let complement = allowed & !pinned;
    let pinned_logical = pinned.count_ones() as usize;
    if is_hybrid_in_allowed && pinned_logical < MIN_HYBRID_PIN_LOGICAL_CPUS {
        return DomainMasks {
            fast: None,
            background: (complement != 0).then_some(complement),
            active_physical_cores: count_phys(allowed),
            active_logical_cpus: allowed.count_ones() as usize,
        };
    }
    DomainMasks {
        fast: Some(pinned),
        background: (complement != 0).then_some(complement),
        active_physical_cores: count_phys(pinned),
        active_logical_cpus: pinned_logical,
    }
}

/// Ideal-processor assignment tables for cooperative soft-affinity placement:
/// P-cores (highest `efficiency_class`) before E-cores, and primary physical-core
/// CPUs first then SMT siblings within each efficiency tier, across both the active
/// compute domain and (on asymmetric CPUs) the background complement domain.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct IdealCorePlan {
    fast_cpus: Vec<u32>,
    background_cpus: Vec<u32>,
}

/// Builds an ordered list of logical CPU indices inside `mask`: highest efficiency
/// class first (P-cores before E-cores on unlocked hybrid CPUs), and within each
/// efficiency class all primary physical-core CPUs first (lowest bit ascending)
/// followed by SMT sibling CPUs (remaining bits ascending).
fn ordered_cpus_in_mask(topology: &HostTopology, mask: u64) -> Vec<u32> {
    let mut cores: Vec<(u8, u64)> = topology
        .cores
        .iter()
        .filter_map(|c| {
            let m = c.logical_mask & mask;
            (m != 0).then_some((c.efficiency_class, m))
        })
        .collect();
    cores.sort_unstable_by_key(|&(eff, m)| (std::cmp::Reverse(eff), m.trailing_zeros()));
    let mut ordered = Vec::with_capacity(mask.count_ones() as usize);
    let mut idx = 0;
    while idx < cores.len() {
        let tier = cores[idx].0;
        let mut primary = Vec::new();
        let mut siblings = Vec::new();
        while idx < cores.len() && cores[idx].0 == tier {
            let mut m = cores[idx].1;
            let first = m.trailing_zeros();
            primary.push(first);
            m &= m - 1;
            while m != 0 {
                let bit = m.trailing_zeros();
                siblings.push(bit);
                m &= m - 1;
            }
            idx += 1;
        }
        ordered.extend(primary);
        ordered.extend(siblings);
    }
    ordered
}

fn build_ideal_core_plan(
    topology: &HostTopology,
    allowed: u64,
    domains: DomainMasks,
) -> IdealCorePlan {
    let fast_mask = domains.fast.unwrap_or(allowed) & allowed;
    let fast_cpus = ordered_cpus_in_mask(topology, fast_mask);
    let background_cpus = domains
        .background
        .map(|bg| ordered_cpus_in_mask(topology, bg & allowed))
        .unwrap_or_default();
    IdealCorePlan {
        fast_cpus,
        background_cpus,
    }
}

/// Selects the hard-affinity domain mask for a newly created title thread role.
/// On asymmetric multi-CCD X3D (`7950X3D`/`9950X3D`) and Intel hybrid (`14900K`/`285K`)
/// CPUs, background `JobPool(2)` (`-2` priority) routes to `domains.background` so it
/// never pollutes the V-Cache CCD or P-core caches; all other title threads pin to
/// `domains.fast`. Uniform CPUs (`7800X3D`) remain completely unpinned (`None`).
#[inline]
fn select_role_pin_mask(role: TitleThreadRole, domains: DomainMasks) -> Option<u64> {
    match role {
        TitleThreadRole::JobPool(2) => domains.background.or(domains.fast),
        _ => domains.fast,
    }
}

/// Selects a soft `SetThreadIdealProcessor` hint for a title worker role so
/// `RenderMain` (`rage-render-main`) takes physical core 0, `Subrender` workers
/// fan out across distinct physical cores starting at core 1, `JobPool(0|1)`
/// workers spread across complementary cores/SMT siblings, and `JobPool(2)`
/// spreads across the background complement domain on asymmetric CPUs.
#[inline]
fn ideal_cpu_for_role(role: TitleThreadRole, ordinal: usize, plan: &IdealCorePlan) -> Option<u32> {
    match role {
        TitleThreadRole::RenderMain => plan.fast_cpus.first().copied(),
        TitleThreadRole::Subrender => {
            let n = plan.fast_cpus.len();
            if n == 0 {
                return None;
            }
            // Start at physical core 1 (index 1) when >= 2 CPUs exist so core 0
            // remains dedicated to `title-main` / `rage-render-main`.
            let offset = usize::from(n > 1);
            Some(plan.fast_cpus[(offset + ordinal) % n])
        }
        TitleThreadRole::JobPool(0 | 1) => {
            let n = plan.fast_cpus.len();
            if n == 0 {
                return None;
            }
            // Start halfway through the ordered list (SMT siblings on 8C/16T, or
            // upper physical cores on non-SMT P-core CPUs like 285K) so Pool 0/1
            // minimizes collision with active subrender recording on low physical cores.
            let half = n / 2;
            Some(plan.fast_cpus[(half + ordinal) % n])
        }
        TitleThreadRole::JobPool(2) => {
            let pool = if !plan.background_cpus.is_empty() {
                &plan.background_cpus
            } else {
                &plan.fast_cpus
            };
            let n = pool.len();
            if n == 0 {
                return None;
            }
            Some(pool[(n - 1 - (ordinal % n)) % n])
        }
        TitleThreadRole::JobPool(_) | TitleThreadRole::Other => None,
    }
}

static IDEAL_CORE_PLAN: OnceLock<IdealCorePlan> = OnceLock::new();
static NEXT_SUBRENDER_ORDINAL: AtomicUsize = AtomicUsize::new(0);
static NEXT_JOB_FAST_ORDINAL: AtomicUsize = AtomicUsize::new(0);
static NEXT_JOB_BG_ORDINAL: AtomicUsize = AtomicUsize::new(0);

fn ideal_core_plan() -> &'static IdealCorePlan {
    IDEAL_CORE_PLAN.get_or_init(|| {
        let get_proc =
            host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void);
        let get_mask = host!(
            "kernel32.dll",
            "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32
        );
        let mut process_mask = 0usize;
        let mut system_mask = 0usize;
        if get_mask(get_proc(), &mut process_mask, &mut system_mask) == 0 {
            return IdealCorePlan::default();
        }
        let Ok(topology) = HostTopology::query() else {
            return IdealCorePlan::default();
        };
        build_ideal_core_plan(&topology, process_mask as u64, fast_domains())
    })
}

/// Applies cooperative soft ideal-processor hints and clears Windows 11 EcoQoS
/// power throttling on performance-critical `RenderMain`, `Subrender`, and `JobPool(0|1)` threads.
fn apply_role_topology_hints(handle: *mut c_void, role: TitleThreadRole) {
    if active_policy() == PlacementPolicy::Unmanaged || handle.is_null() {
        return;
    }
    let ordinal = match role {
        TitleThreadRole::RenderMain => 0,
        TitleThreadRole::Subrender => NEXT_SUBRENDER_ORDINAL.fetch_add(1, Ordering::Relaxed),
        TitleThreadRole::JobPool(0 | 1) => NEXT_JOB_FAST_ORDINAL.fetch_add(1, Ordering::Relaxed),
        TitleThreadRole::JobPool(2) => NEXT_JOB_BG_ORDINAL.fetch_add(1, Ordering::Relaxed),
        _ => return,
    };
    if let Some(cpu) = ideal_cpu_for_role(role, ordinal, ideal_core_plan()) {
        let set_ideal = host!(
            "kernel32.dll",
            "SetThreadIdealProcessor": extern "system" fn(*mut c_void, u32) -> u32
        );
        let _ = set_ideal(handle, cpu);
    }
    if matches!(
        role,
        TitleThreadRole::RenderMain | TitleThreadRole::Subrender | TitleThreadRole::JobPool(0 | 1)
    ) {
        disable_thread_eco_qos(handle);
    }
}

/// Best-effort clear of `THREAD_POWER_THROTTLING_EXECUTION_SPEED` so Windows 11
/// Thread Director never demotes active `Subrender` or `JobPool(0|1)` threads to
/// Intel E-cores under transient power-management heuristics.
fn disable_thread_eco_qos(handle: *mut c_void) {
    #[repr(C)]
    struct ThreadPowerThrottlingState {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }
    const THREAD_POWER_THROTTLING: i32 = 3;
    const THREAD_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
    const THREAD_POWER_THROTTLING_EXECUTION_SPEED: u32 = 1;

    type SetThreadInfoFn = unsafe extern "system" fn(*mut c_void, i32, *const c_void, u32) -> i32;
    static SET_THREAD_INFO: OnceLock<Option<SetThreadInfoFn>> = OnceLock::new();
    let func = *SET_THREAD_INFO.get_or_init(|| {
        let get_mod =
            host!("kernel32.dll", "GetModuleHandleA": extern "system" fn(*const u8) -> *mut c_void);
        let get_proc = host!(
            "kernel32.dll",
            "GetProcAddress": extern "system" fn(*mut c_void, *const u8) -> *const c_void
        );
        let k32 = get_mod(c"kernel32.dll".as_ptr().cast());
        if k32.is_null() {
            return None;
        }
        let sym = get_proc(k32, c"SetThreadInformation".as_ptr().cast());
        if sym.is_null() {
            return None;
        }
        // SAFETY: Valid `SetThreadInformation` entry point exported by `kernel32.dll`.
        Some(unsafe { std::mem::transmute::<*const c_void, SetThreadInfoFn>(sym) })
    });
    if let Some(set_info) = func {
        let state = ThreadPowerThrottlingState {
            version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
            control_mask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
            state_mask: 0,
        };
        // SAFETY: Valid `handle` and `ThreadPowerThrottlingState` struct sized exactly 12 bytes.
        let _ = unsafe {
            set_info(
                handle,
                THREAD_POWER_THROTTLING,
                (&state as *const ThreadPowerThrottlingState).cast(),
                size_of::<ThreadPowerThrottlingState>() as u32,
            )
        };
    }
}

/// Computes the host processor affinity domains for `PlacementPolicy::FastDomain`.
fn compute_fast_domains() -> DomainMasks {
    let get_proc = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void);
    let get_mask = host!(
        "kernel32.dll",
        "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32
    );
    let mut process_mask = 0usize;
    let mut system_mask = 0usize;
    if get_mask(get_proc(), &mut process_mask, &mut system_mask) == 0 {
        tracing::warn!("placement: GetProcessAffinityMask failed; skipping core pinning");
        return DomainMasks::default();
    }
    let topology = match HostTopology::query() {
        Ok(topo) => topo,
        Err(issue) => {
            tracing::info!(
                ?issue,
                "placement: host CPU topology unavailable in group 0; skipping core pinning"
            );
            return DomainMasks::default();
        }
    };
    let allowed = process_mask as u64;
    let domains = compute_domain_masks(&topology, allowed);
    match (domains.fast, domains.background) {
        (Some(pinned), Some(bg)) => tracing::info!(
            pinned = format_cpu_ranges(pinned),
            background = format_cpu_ranges(bg),
            allowed = format_cpu_ranges(allowed),
            active_physical_cores = domains.active_physical_cores,
            active_logical_cpus = domains.active_logical_cpus,
            "placement: pinning title/GPU frame threads to optimal domain and background workers to complement domain"
        ),
        (Some(pinned), None) => tracing::info!(
            pinned = format_cpu_ranges(pinned),
            allowed = format_cpu_ranges(allowed),
            active_physical_cores = domains.active_physical_cores,
            active_logical_cpus = domains.active_logical_cpus,
            "placement: pinning title and GPU frame threads to optimal core domain"
        ),
        (None, Some(bg)) => tracing::info!(
            background = format_cpu_ranges(bg),
            allowed = format_cpu_ranges(allowed),
            active_physical_cores = domains.active_physical_cores,
            active_logical_cpus = domains.active_logical_cpus,
            "placement: narrow hybrid P-core slice (<12 logical CPUs); leaving title/GPU frame threads unlocked across all CPUs with P-core-first ideal hints and E-core background complement"
        ),
        (None, None) => tracing::info!(
            allowed = format_cpu_ranges(allowed),
            active_physical_cores = domains.active_physical_cores,
            active_logical_cpus = domains.active_logical_cpus,
            "placement: all process CPUs belong to the same optimal domain; no pinning required"
        ),
    }
    domains
}

fn fast_domains() -> DomainMasks {
    static DOMAINS: OnceLock<DomainMasks> = OnceLock::new();
    *DOMAINS.get_or_init(|| {
        if active_policy() == PlacementPolicy::FastDomain {
            compute_fast_domains()
        } else {
            let (phys, logical) = HostTopology::query()
                .map(|t| {
                    let logical_mask = t.cores.iter().fold(0u64, |acc, c| acc | c.logical_mask);
                    (t.cores.len(), logical_mask.count_ones() as usize)
                })
                .unwrap_or((0, 0));
            DomainMasks {
                fast: None,
                background: None,
                active_physical_cores: phys,
                active_logical_cpus: logical,
            }
        }
    })
}

fn fast_pin_mask() -> Option<usize> {
    fast_domains().fast.map(|m| m as usize)
}

/// Returns the fast-domain affinity mask when `PEGASUS_CORES=fast` isolates an asymmetric
/// compute domain (X3D V-Cache CCD or Intel P-cores), or `None` on uniform CPUs.
pub fn fast_domain_mask() -> Option<usize> {
    fast_pin_mask()
}

/// Returns the strict complement affinity mask (`allowed & !fast_domain_mask`) for
/// background workers (DirectStorage I/O, zlib/BCPack decompression) on dual-CCD X3D
/// (`7950X3D`/`9950X3D`) and hybrid Intel (`14900K`/`285K`) CPUs, or `None` on uniform
/// CPUs (`7800X3D`) where background threads remain unrestricted across the process mask.
pub fn background_domain_mask() -> Option<usize> {
    fast_domains().background.map(|m| m as usize)
}

/// Physical core count available inside the active title compute domain (`0` if unknown).
pub fn active_domain_physical_cores() -> usize {
    fast_domains().active_physical_cores
}

/// Logical CPU count available inside the active title compute domain.
pub fn active_domain_logical_cpus() -> usize {
    let count = fast_domains().active_logical_cpus;
    if count > 0 {
        count
    } else {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(16)
    }
}

// === OS Priority Inversion Fix & Dynamic Priority Boost Protection ===

fn parse_cpu_prio_fix_env(raw: Option<&str>) -> bool {
    let Some(token) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    !(token == "0"
        || token.eq_ignore_ascii_case("off")
        || token.eq_ignore_ascii_case("false")
        || token.eq_ignore_ascii_case("no"))
}

/// Whether Pass 23A OS priority inversion fixes and Windows dynamic priority boost
/// protection are enabled (`PEGASUS_CPU_PRIO_FIX=1` default ON; `=0`/`off` kill-switch).
#[inline]
pub fn cpu_prio_fix_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var_os("PEGASUS_CPU_PRIO_FIX");
        let active = parse_cpu_prio_fix_env(raw.as_deref().and_then(|v| v.to_str()));
        tracing::info!(
            active,
            "placement: OS priority inversion fix & dynamic priority boost (PEGASUS_CPU_PRIO_FIX)"
        );
        active
    })
}

/// Identified role of a title worker thread observed at `CreateThread` / `SetThreadPriority`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TitleThreadRole {
    /// Main render coordinator thread (`rage-render-main`, entry `+0x023C_EFB0`).
    /// Retail spawns it at `-1` (`BELOW_NORMAL`); normalized to `+1` (`ABOVE_NORMAL`)
    /// so it matches `Subrender` and `JobPool(0|1)` while staying strictly below audio.
    RenderMain,
    /// Parallel command-list recording worker (`rage-subrender-w*`, entry `+0x43c4140`).
    Subrender,
    /// `sysDependencyScheduler` job-pool worker (`rage-job-p{0..3}`, entry `+0x221c1f0`).
    JobPool(u32),
    /// Any other title thread (main, present, audio mixer, streaming).
    Other,
}

/// Byte-verified runtime entry addresses for classifying RAGE title threads in `CreateThread`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TitleThreadMarkers {
    pub trampoline_entry: usize,
    pub subrender_entry: usize,
    pub job_worker_entry: usize,
}

static TITLE_THREAD_MARKERS: OnceLock<TitleThreadMarkers> = OnceLock::new();
static RENDER_MAIN_ENTRY: AtomicUsize = AtomicUsize::new(0);
static THREAD_ROLES: OnceLock<Mutex<HashMap<u32, TitleThreadRole>>> = OnceLock::new();

/// Registers byte-verified retail title entry addresses used to identify RAGE
/// `rage-subrender-w*` and `rage-job-p*` threads when created by `sysIpcCreateThread`.
pub fn register_title_thread_markers(markers: TitleThreadMarkers) {
    let _ = TITLE_THREAD_MARKERS.set(markers);
}

/// Registers the byte-verified retail entry address of `rage-render-main` (`+0x023C_EFB0`)
/// so `CreateThread` / `SetThreadPriority` equalizes its priority (`-1` -> `+1`) with
/// `Subrender` and `JobPool(0|1)` while preserving audio superiority (`+2`/`+15`) and
/// Detour 45 Intel hybrid fairness.
pub fn register_render_main_entry(entry: usize) {
    RENDER_MAIN_ENTRY.store(entry, Ordering::Release);
}

fn thread_roles() -> &'static Mutex<HashMap<u32, TitleThreadRole>> {
    THREAD_ROLES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Pure, multi-hardware thread-priority normalization policy.
///
/// Eliminates BOTH the Xbox console priority inversion (13 `Prio +2` `Pool 0/1` workers
/// preempting `Prio 0` `rage-subrender-w*`) AND the Pass 23.1 reverse priority inversion
/// (13 `Prio +1` render/replay/submit threads starving `Prio 0` `Pool 0/1` visibility/LOD/
/// foliage/streaming and `dstorage` workers during high-speed driving):
/// - `+2 (HIGHEST)`: `pegasus-frame-pacer` (async FG flips) and `Pool 3` audio/DSP.
/// - `+1 (ABOVE_NORMAL)`: `rage-render-main`, `rage-subrender`, `pegasus-replay`,
///   `pegasus-submit`, `Pool 0/1` (visibility/LOD/foliage/streaming), and `dstorage` —
///   cooperative peers above `0` Windows OS noise and `-2` `Pool 2`/pipeline compilers.
#[inline]
pub fn normalize_thread_priority(
    role: TitleThreadRole,
    requested_priority: i32,
    host_physical_cores: usize,
    prio_fix_enabled: bool,
) -> i32 {
    let _ = host_physical_cores;
    if !prio_fix_enabled {
        return requested_priority;
    }
    match role {
        TitleThreadRole::RenderMain => THREAD_PRIORITY_ABOVE_NORMAL,
        TitleThreadRole::Subrender => THREAD_PRIORITY_ABOVE_NORMAL,
        TitleThreadRole::JobPool(0 | 1) => THREAD_PRIORITY_ABOVE_NORMAL,
        TitleThreadRole::JobPool(3) => requested_priority.min(THREAD_PRIORITY_HIGHEST),
        TitleThreadRole::JobPool(_) | TitleThreadRole::Other => requested_priority,
    }
}

/// Pure priority policy for a `sysDependencyScheduler` pool descriptor (`+0x1ad0d60`).
#[inline]
pub fn normalize_job_pool_priority(
    pool_id: u32,
    requested_priority: i32,
    host_physical_cores: usize,
    prio_fix_enabled: bool,
) -> i32 {
    normalize_thread_priority(
        TitleThreadRole::JobPool(pool_id),
        requested_priority,
        host_physical_cores,
        prio_fix_enabled,
    )
}

fn classify_title_thread_start_with_render_main(
    markers: TitleThreadMarkers,
    render_main_entry: usize,
    start_routine: *const c_void,
    start_param: *mut c_void,
) -> TitleThreadRole {
    if render_main_entry != 0 && start_routine as usize == render_main_entry {
        return TitleThreadRole::RenderMain;
    }
    if start_routine as usize != markers.trampoline_entry || start_param.is_null() {
        return TitleThreadRole::Other;
    }
    // SAFETY: `sysIpcCreateThread` (`+0x1ad0fd0`) allocates a 24-byte trampoline param block
    // `{ real_entry: usize, real_arg: usize, handle: usize }` before calling `CreateThread`.
    let real_entry = unsafe { (start_param as *const usize).read_unaligned() };
    if render_main_entry != 0 && real_entry == render_main_entry {
        return TitleThreadRole::RenderMain;
    }
    if real_entry == markers.subrender_entry {
        return TitleThreadRole::Subrender;
    }
    if real_entry == markers.job_worker_entry {
        // SAFETY: `real_arg` at `+0x08` points to the 0x40-byte worker context initialized
        // in `+0x1ad0d60` with `[ctx + 0x08] = pool_ptr` and `[pool_ptr + 0x10] = pool_id`.
        let real_arg = unsafe { (start_param as *const usize).add(1).read_unaligned() };
        if real_arg != 0 {
            let pool_ptr = unsafe { ((real_arg + 0x08) as *const usize).read_unaligned() };
            if pool_ptr != 0 {
                let pool_id = unsafe { ((pool_ptr + 0x10) as *const u32).read_unaligned() };
                if pool_id <= 3 {
                    return TitleThreadRole::JobPool(pool_id);
                }
            }
        }
    }
    TitleThreadRole::Other
}

fn classify_title_thread_start(
    markers: TitleThreadMarkers,
    start_routine: *const c_void,
    start_param: *mut c_void,
) -> TitleThreadRole {
    classify_title_thread_start_with_render_main(
        markers,
        RENDER_MAIN_ENTRY.load(Ordering::Acquire),
        start_routine,
        start_param,
    )
}

fn classify_created_thread(
    start_routine: *const c_void,
    start_param: *mut c_void,
) -> TitleThreadRole {
    TITLE_THREAD_MARKERS
        .get()
        .map_or(TitleThreadRole::Other, |&markers| {
            classify_title_thread_start(markers, start_routine, start_param)
        })
}

fn thread_id_for_handle(handle: *mut c_void) -> u32 {
    if handle.is_null() {
        return 0;
    }
    let get_tid = host!("kernel32.dll", "GetThreadId": extern "system" fn(*mut c_void) -> u32);
    get_tid(handle)
}

fn register_thread_role(handle: *mut c_void, role: TitleThreadRole) {
    if role == TitleThreadRole::Other {
        return;
    }
    let tid = thread_id_for_handle(handle);
    if tid != 0 {
        let mut roles = thread_roles().lock().unwrap_or_else(|e| e.into_inner());
        roles.insert(tid, role);
    }
}

fn lookup_thread_role(handle: *mut c_void) -> TitleThreadRole {
    let tid = thread_id_for_handle(handle);
    if tid == 0 {
        return TitleThreadRole::Other;
    }
    let roles = thread_roles().lock().unwrap_or_else(|e| e.into_inner());
    roles.get(&tid).copied().unwrap_or(TitleThreadRole::Other)
}

fn ensure_process_priority_boost_enabled() {
    let get_proc = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void);
    let set_boost = host!(
        "kernel32.dll",
        "SetProcessPriorityBoost": extern "system" fn(*mut c_void, i32) -> i32
    );
    let _ = set_boost(get_proc(), 0);
}

fn console_core_table() -> &'static Result<[u64; XBOX_TITLE_THREADS], TopologyIssue> {
    static TABLE: OnceLock<Result<[u64; XBOX_TITLE_THREADS], TopologyIssue>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let result = HostTopology::query().and_then(|topo| topo.build_console_core_table());
        match &result {
            Ok(table) => {
                let mut summary = String::new();
                for (idx, &mask) in table.iter().enumerate() {
                    if idx > 0 {
                        summary.push_str(", ");
                    }
                    summary.push_str(&format_cpu_ranges(mask));
                }
                tracing::info!(
                    mapping = summary,
                    "placement: console logical CPUs 0..{} mapped onto dedicated host cores",
                    XBOX_TITLE_THREADS - 1
                );
            }
            Err(issue) => {
                let reason = match issue {
                    TopologyIssue::Unavailable => "host topology could not be queried".to_owned(),
                    TopologyIssue::MultiGroup => "processors span multiple groups".to_owned(),
                    TopologyIssue::InsufficientFastCores(n) => {
                        format!("only {n} fast physical cores available")
                    }
                };
                tracing::info!(
                    reason,
                    "placement: cannot map {XBOX_TITLE_THREADS} console threads to distinct cores; suppressing title group masks"
                );
            }
        }
        result
    })
}

/// Initializes host placement policy and hooks GPU frame-thread startup binding.
///
/// Must be called once before title threads begin executing.
pub fn start() {
    if cpu_prio_fix_enabled() {
        ensure_process_priority_boost_enabled();
    }
    if fast_pin_mask().is_some() {
        pegasus_gpu::on_frame_thread(bind_frame_thread);
        #[cfg(feature = "diagnostics")]
        pegasus_gpu::on_report(log_binding_summary);
    }
}

#[derive(Clone, Copy)]
enum ThreadOrigin {
    Title,
    FrameWorker,
    BackgroundWorker,
}

struct BindTelemetry {
    title_bound: AtomicU64,
    frame_bound: AtomicU64,
    background_bound: AtomicU64,
    bind_failures: AtomicU64,
}

impl BindTelemetry {
    const fn new() -> Self {
        Self {
            title_bound: AtomicU64::new(0),
            frame_bound: AtomicU64::new(0),
            background_bound: AtomicU64::new(0),
            bind_failures: AtomicU64::new(0),
        }
    }

    fn note_failure(&self) -> u64 {
        self.bind_failures.fetch_add(1, Ordering::Relaxed)
    }

    fn note_bound(&self, origin: ThreadOrigin) {
        let counter = match origin {
            ThreadOrigin::Title => &self.title_bound,
            ThreadOrigin::FrameWorker => &self.frame_bound,
            ThreadOrigin::BackgroundWorker => &self.background_bound,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(feature = "diagnostics")]
    fn snapshot(&self) -> [u64; 4] {
        [
            self.title_bound.load(Ordering::Relaxed),
            self.frame_bound.load(Ordering::Relaxed),
            self.background_bound.load(Ordering::Relaxed),
            self.bind_failures.load(Ordering::Relaxed),
        ]
    }
}

static TELEMETRY: BindTelemetry = BindTelemetry::new();

fn pin_thread_handle_to(handle: *mut c_void, mask: usize, origin: ThreadOrigin) {
    let set_affinity = host!(
        "kernel32.dll",
        "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize
    );
    if set_affinity(handle, mask) == 0 {
        if TELEMETRY.note_failure() == 0 {
            let os_err = std::io::Error::last_os_error();
            tracing::warn!(
                error = %os_err,
                "placement: SetThreadAffinityMask rejected domain mask; thread stays on process mask"
            );
        }
        return;
    }
    TELEMETRY.note_bound(origin);
}

fn pin_thread_handle(handle: *mut c_void, origin: ThreadOrigin) {
    let Some(mask) = fast_pin_mask() else {
        return;
    };
    pin_thread_handle_to(handle, mask, origin);
}

fn current_thread_handle() -> *mut c_void {
    let get_cur = host!("kernel32.dll", "GetCurrentThread": extern "system" fn() -> *mut c_void);
    get_cur()
}

/// Applies the active placement policy to the calling title-code thread.
#[inline]
pub fn pin_title_thread() {
    pin_thread_handle(current_thread_handle(), ThreadOrigin::Title);
}

/// Pins a background worker thread (e.g. DirectStorage decompression) to the complement
/// core domain on asymmetric dual-CCD / hybrid CPUs (`7950X3D`, `9950X3D`, `14900K`, `285K`)
/// so background I/O never evicts RAGE's 3D V-Cache or P-core caches. No-op on uniform CPUs.
#[inline]
pub fn pin_background_thread() {
    if let Some(mask) = background_domain_mask() {
        pin_thread_handle_to(
            current_thread_handle(),
            mask,
            ThreadOrigin::BackgroundWorker,
        );
    }
}

fn bind_frame_thread() {
    pin_thread_handle(current_thread_handle(), ThreadOrigin::FrameWorker);
}

#[cfg(feature = "diagnostics")]
fn log_binding_summary() {
    static LAST_SNAPSHOT: Mutex<[u64; 4]> = Mutex::new([0; 4]);
    let counts = TELEMETRY.snapshot();
    let mut prev = LAST_SNAPSHOT.lock().unwrap_or_else(|e| e.into_inner());
    if *prev == counts {
        return;
    }
    *prev = counts;
    tracing::debug!(
        title_threads = counts[0],
        frame_threads = counts[1],
        background_threads = counts[2],
        refused = counts[3],
        "placement: pinned thread totals"
    );
}

/// Intercepts title thread creation so new threads are pinned before running.
pub extern "system" fn CreateThread(
    security_attrs: *const c_void,
    stack_size: usize,
    start_routine: *const c_void,
    start_param: *mut c_void,
    creation_flags: u32,
    thread_id: *mut u32,
) -> *mut c_void {
    let host_create = host!(
        "kernel32.dll",
        "CreateThread": extern "system" fn(
            *const c_void,
            usize,
            *const c_void,
            *mut c_void,
            u32,
            *mut u32,
        ) -> *mut c_void
    );
    let role = classify_created_thread(start_routine, start_param);
    let domains = fast_domains();
    let pin_mask = select_role_pin_mask(role, domains).map(|m| m as usize);
    let needs_suspend = pin_mask.is_some()
        || (active_policy() != PlacementPolicy::Unmanaged
            && matches!(
                role,
                TitleThreadRole::RenderMain
                    | TitleThreadRole::Subrender
                    | TitleThreadRole::JobPool(0..=2)
            ));
    if !needs_suspend {
        let handle = host_create(
            security_attrs,
            stack_size,
            start_routine,
            start_param,
            creation_flags,
            thread_id,
        );
        if !handle.is_null() {
            register_thread_role(handle, role);
        }
        return handle;
    }
    let handle = host_create(
        security_attrs,
        stack_size,
        start_routine,
        start_param,
        creation_flags | WIN32_CREATE_SUSPENDED,
        thread_id,
    );
    if handle.is_null() {
        return handle;
    }
    if let Some(mask) = pin_mask {
        let origin = if role == TitleThreadRole::JobPool(2) {
            ThreadOrigin::BackgroundWorker
        } else {
            ThreadOrigin::Title
        };
        pin_thread_handle_to(handle, mask, origin);
    }
    apply_role_topology_hints(handle, role);
    register_thread_role(handle, role);
    if (creation_flags & WIN32_CREATE_SUSPENDED) == 0 {
        let host_resume =
            host!("kernel32.dll", "ResumeThread": extern "system" fn(*mut c_void) -> u32);
        host_resume(handle);
    }
    handle
}

/// Intercepts `SetProcessPriorityBoost` so the console title (`+0x21b5ce0`) cannot
/// disable Windows dynamic priority boost process-wide when `PEGASUS_CPU_PRIO_FIX=1`.
pub extern "system" fn SetProcessPriorityBoost(
    process_handle: *mut c_void,
    disable_priority_boost: i32,
) -> i32 {
    static LOGGED_ONCE: Once = Once::new();
    let host_set = host!(
        "kernel32.dll",
        "SetProcessPriorityBoost": extern "system" fn(*mut c_void, i32) -> i32
    );
    if cpu_prio_fix_enabled() && disable_priority_boost != 0 {
        ensure_process_priority_boost_enabled();
        LOGGED_ONCE.call_once(|| {
            tracing::info!(
                "placement: intercepted SetProcessPriorityBoost(TRUE); keeping Windows dynamic priority boost enabled (PEGASUS_CPU_PRIO_FIX=1)"
            );
        });
        return 1;
    }
    host_set(process_handle, disable_priority_boost)
}

/// Intercepts `SetThreadPriority` to normalize RAGE job-pool and subrender worker
/// priorities, preventing console priority inversion on desktop schedulers.
pub extern "system" fn SetThreadPriority(thread_handle: *mut c_void, priority: i32) -> i32 {
    static LOGGED_RENDER_MAIN: Once = Once::new();
    static LOGGED_SUBRENDER: Once = Once::new();
    let role = lookup_thread_role(thread_handle);
    let effective = normalize_thread_priority(
        role,
        priority,
        active_domain_physical_cores(),
        cpu_prio_fix_enabled(),
    );
    if effective != priority {
        match role {
            TitleThreadRole::RenderMain => {
                LOGGED_RENDER_MAIN.call_once(|| {
                    tracing::info!(
                        from = priority,
                        to = effective,
                        "placement: elevated rage-render-main to ABOVE_NORMAL (+1) matching subrender & job workers (PEGASUS_CPU_PRIO_FIX=1)"
                    );
                });
            }
            TitleThreadRole::Subrender => {
                LOGGED_SUBRENDER.call_once(|| {
                    tracing::info!(
                        from = priority,
                        to = effective,
                        "placement: elevated rage-subrender workers to ABOVE_NORMAL (+1) (PEGASUS_CPU_PRIO_FIX=1)"
                    );
                });
            }
            TitleThreadRole::JobPool(pool_id) => {
                tracing::debug!(
                    pool_id,
                    from = priority,
                    to = effective,
                    "placement: normalized rage-job worker thread priority"
                );
            }
            TitleThreadRole::Other => {}
        }
    }
    let host_set = host!(
        "kernel32.dll",
        "SetThreadPriority": extern "system" fn(*mut c_void, i32) -> i32
    );
    host_set(thread_handle, effective)
}

/// Suppresses `SetThreadAffinityMask` when fast-domain pinning is active so
/// middleware cannot pull threads off the preferred core domain.
pub extern "system" fn SetThreadAffinityMask(
    thread_handle: *mut c_void,
    affinity_mask: usize,
) -> usize {
    static LOGGED_ONCE: Once = Once::new();
    if let Some(pinned) = fast_pin_mask() {
        LOGGED_ONCE.call_once(|| {
            tracing::debug!(
                requested = format_cpu_ranges(affinity_mask as u64),
                pinned = format_cpu_ranges(pinned as u64),
                "placement: ignoring title SetThreadAffinityMask while fast-domain pinning is active"
            );
        });
        return pinned;
    }
    let host_set = host!(
        "kernel32.dll",
        "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize
    );
    host_set(thread_handle, affinity_mask)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroupAction {
    PassThrough,
    Remapped(u64),
    Suppress,
}

fn decide_group_action(
    policy: PlacementPolicy,
    console_mask: u64,
    table: &Result<[u64; XBOX_TITLE_THREADS], TopologyIssue>,
) -> GroupAction {
    if policy != PlacementPolicy::TranslateConsole {
        return GroupAction::Suppress;
    }
    if console_mask == 0 || (console_mask >> XBOX_TITLE_THREADS) != 0 {
        return GroupAction::PassThrough;
    }
    match table {
        Ok(core_masks) => {
            let mut translated = 0u64;
            for (bit, &core_mask) in core_masks.iter().enumerate() {
                if ((console_mask >> bit) & 1) != 0 {
                    translated |= core_mask;
                }
            }
            GroupAction::Remapped(translated)
        }
        Err(_) => GroupAction::Suppress,
    }
}

fn log_group_mask_once(console_mask: u64, translated: Option<u64>, ok: bool) {
    static SEEN_MASKS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let mut seen = SEEN_MASKS.lock().unwrap_or_else(|e| e.into_inner());
    if seen.contains(&console_mask) {
        return;
    }
    seen.push(console_mask);
    match translated {
        Some(host_mask) => tracing::debug!(
            console = format_cpu_ranges(console_mask),
            host = format_cpu_ranges(host_mask),
            succeeded = ok,
            "placement: translated title SetThreadGroupAffinity mask"
        ),
        None => tracing::debug!(
            console = format_cpu_ranges(console_mask),
            "placement: suppressed title SetThreadGroupAffinity mask"
        ),
    }
}

/// Intercepts `SetThreadGroupAffinity` according to `PEGASUS_CORES`.
pub extern "system" fn SetThreadGroupAffinity(
    thread_handle: *mut c_void,
    target_affinity: *const Win32GroupAffinity,
    prev_affinity: *mut Win32GroupAffinity,
) -> i32 {
    let host_set = host!(
        "kernel32.dll",
        "SetThreadGroupAffinity": extern "system" fn(
            *mut c_void,
            *const Win32GroupAffinity,
            *mut Win32GroupAffinity,
        ) -> i32
    );
    if target_affinity.is_null() {
        return host_set(thread_handle, target_affinity, prev_affinity);
    }
    // SAFETY: title provides a valid `GROUP_AFFINITY` pointer.
    let requested = unsafe { target_affinity.read_unaligned() };
    let policy = active_policy();
    let action = if policy == PlacementPolicy::TranslateConsole {
        decide_group_action(
            policy,
            requested.processor_mask as u64,
            console_core_table(),
        )
    } else {
        GroupAction::Suppress
    };
    match action {
        GroupAction::PassThrough => host_set(thread_handle, target_affinity, prev_affinity),
        GroupAction::Remapped(host_mask) => {
            let rewritten = Win32GroupAffinity {
                processor_mask: host_mask as usize,
                ..requested
            };
            let status = host_set(thread_handle, &rewritten, prev_affinity);
            log_group_mask_once(
                requested.processor_mask as u64,
                Some(host_mask),
                status != 0,
            );
            status
        }
        GroupAction::Suppress => {
            log_group_mask_once(requested.processor_mask as u64, None, true);
            if prev_affinity.is_null() {
                return 1;
            }
            let host_get = host!(
                "kernel32.dll",
                "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut Win32GroupAffinity) -> i32
            );
            host_get(thread_handle, prev_affinity)
        }
    }
}

const SERVED_DLLS: &[&str] = &[
    "kernel32.dll",
    "kernelbase.dll",
    "api-ms-win-core-processtopology-*",
    "api-ms-win-core-processthreads-*",
];

pub(crate) fn module() -> HleModule {
    let exports = vec![
        hle_export!(SetThreadGroupAffinity),
        hle_export!(SetThreadAffinityMask),
        hle_export!(CreateThread),
        hle_export!(SetProcessPriorityBoost),
        hle_export!(SetThreadPriority),
    ];
    HleModule {
        name: "placement",
        dlls: SERVED_DLLS,
        exports,
    }
}

// Topology parsing, CCD selection, hybrid core clipping, and complement mask tests.
#[cfg(test)]
mod placement_tests {
    use super::{
        CoreEntry, GroupAction, HostTopology, L3Domain, PlacementPolicy, REL_CACHE,
        REL_PROCESSOR_CORE, TopologyIssue, XBOX_TITLE_THREADS, compute_domain_masks,
        decide_group_action, format_cpu_ranges, parse_core_entries, parse_l3_entries,
    };

    fn encode_core_record(
        efficiency_class: u8,
        mask: u64,
        group_count: u16,
        group_id: u16,
    ) -> Vec<u8> {
        let mut rec = vec![0u8; 48];
        rec[0..4].copy_from_slice(&REL_PROCESSOR_CORE.to_le_bytes());
        rec[4..8].copy_from_slice(&48u32.to_le_bytes());
        rec[9] = efficiency_class;
        rec[30..32].copy_from_slice(&group_count.to_le_bytes());
        rec[32..40].copy_from_slice(&mask.to_le_bytes());
        rec[40..42].copy_from_slice(&group_id.to_le_bytes());
        rec
    }

    fn encode_cache_record(level: u8, size_bytes: u32, mask: u64, group_id: u16) -> Vec<u8> {
        let mut rec = vec![0u8; 56];
        rec[0..4].copy_from_slice(&REL_CACHE.to_le_bytes());
        rec[4..8].copy_from_slice(&56u32.to_le_bytes());
        rec[8] = level;
        rec[12..16].copy_from_slice(&size_bytes.to_le_bytes());
        rec[40..48].copy_from_slice(&mask.to_le_bytes());
        rec[48..50].copy_from_slice(&group_id.to_le_bytes());
        rec
    }

    #[test]
    fn cpu_range_formatter_handles_edges_and_runs() {
        assert_eq!(format_cpu_ranges(0), "");
        assert_eq!(format_cpu_ranges(1), "0");
        assert_eq!(format_cpu_ranges(0b1110_0101), "0, 2, 5-7");
        assert_eq!(format_cpu_ranges(1u64 << 63), "63");
        assert_eq!(format_cpu_ranges(u64::MAX), "0-63");
        assert_eq!(format_cpu_ranges(0x00FF_00FF), "0-7, 16-23");
    }

    #[test]
    fn topology_record_parsers_decode_valid_and_reject_multigroup() {
        let mut raw = Vec::new();
        raw.extend(encode_core_record(1, 0b0011, 1, 0));
        raw.extend(encode_core_record(0, 0b0100, 1, 0));
        let cores = parse_core_entries(&raw).expect("valid group-0 cores");
        assert_eq!(
            cores,
            vec![
                CoreEntry {
                    efficiency_class: 1,
                    logical_mask: 0b0011
                },
                CoreEntry {
                    efficiency_class: 0,
                    logical_mask: 0b0100
                },
            ]
        );

        let multi = encode_core_record(1, 0b0011, 2, 0);
        assert_eq!(parse_core_entries(&multi), Err(TopologyIssue::MultiGroup));

        let non_zero_group = encode_core_record(1, 0b0011, 1, 1);
        assert_eq!(
            parse_core_entries(&non_zero_group),
            Err(TopologyIssue::MultiGroup)
        );

        let mut caches = Vec::new();
        caches.extend(encode_cache_record(2, 1 << 20, 0b0011, 0));
        caches.extend(encode_cache_record(3, 96 << 20, 0xFFFF, 0));
        caches.extend(encode_cache_record(3, 32 << 20, 0xFFFF_0000, 1));
        let parsed_l3 = parse_l3_entries(&caches);
        assert_eq!(
            parsed_l3,
            vec![L3Domain {
                size_bytes: 96 << 20,
                logical_mask: 0xFFFF
            }]
        );
    }

    #[test]
    fn asymmetric_x3d_prefers_larger_l3_ccd() {
        let ccd0 = L3Domain {
            size_bytes: 32 << 20,
            logical_mask: 0x0000_FFFF,
        };
        let ccd1 = L3Domain {
            size_bytes: 96 << 20,
            logical_mask: 0xFFFF_0000,
        };
        let all_fast = ccd0.logical_mask | ccd1.logical_mask;
        assert_eq!(
            HostTopology::select_l3_mask(&[ccd0, ccd1], all_fast),
            ccd1.logical_mask
        );

        // Even when the larger L3 CCD has fewer logical CPUs than 14, asymmetric L3 still wins.
        let small_x3d = L3Domain {
            size_bytes: 96 << 20,
            logical_mask: 0x0FFF,
        };
        let big_std = L3Domain {
            size_bytes: 32 << 20,
            logical_mask: 0xFFFF_0000,
        };
        assert_eq!(
            HostTopology::select_l3_mask(
                &[small_x3d, big_std],
                small_x3d.logical_mask | big_std.logical_mask
            ),
            small_x3d.logical_mask
        );
    }

    #[test]
    fn symmetric_dual_ccd_threshold_respects_console_thread_count() {
        let ccd0_16t = L3Domain {
            size_bytes: 32 << 20,
            logical_mask: 0x0000_FFFF,
        };
        let ccd1_16t = L3Domain {
            size_bytes: 32 << 20,
            logical_mask: 0xFFFF_0000,
        };
        // Unsorted input order still picks the lowest-numbered CCD.
        assert_eq!(
            HostTopology::select_l3_mask(
                &[ccd1_16t, ccd0_16t],
                ccd0_16t.logical_mask | ccd1_16t.logical_mask
            ),
            ccd0_16t.logical_mask
        );

        // Exact 14-thread CCD picks a single domain; 13-thread CCD unions both.
        let exact_14 = (1u64 << XBOX_TITLE_THREADS) - 1;
        let peer_14 = exact_14 << 16;
        assert_eq!(
            HostTopology::select_l3_mask(
                &[
                    L3Domain {
                        size_bytes: 32 << 20,
                        logical_mask: peer_14
                    },
                    L3Domain {
                        size_bytes: 32 << 20,
                        logical_mask: exact_14
                    },
                ],
                exact_14 | peer_14,
            ),
            exact_14
        );

        let only_13 = (1u64 << (XBOX_TITLE_THREADS - 1)) - 1;
        let peer_13 = only_13 << 16;
        assert_eq!(
            HostTopology::select_l3_mask(
                &[
                    L3Domain {
                        size_bytes: 32 << 20,
                        logical_mask: only_13
                    },
                    L3Domain {
                        size_bytes: 32 << 20,
                        logical_mask: peer_13
                    },
                ],
                only_13 | peer_13,
            ),
            only_13 | peer_13
        );
    }

    /// Direct L3 picks for inputs the other tests no longer cover: a pair of
    /// 12-thread domains in ascending order, the 13-thread pair listed high
    /// domain first, one domain clipped to the fast class, and no L3 data.
    #[test]
    fn l3_pick_keeps_small_pairs_whole_clips_to_fast_class_and_is_empty_without_data() {
        let pick = |domains: &[(u64, u64)], fast: u64| {
            let list: Vec<L3Domain> = domains
                .iter()
                .map(|&(mib, mask)| L3Domain {
                    size_bytes: (mib << 20) as _,
                    logical_mask: mask,
                })
                .collect();
            HostTopology::select_l3_mask(&list, fast)
        };
        let low_12 = 0x0fff;
        let high_12 = 0x0fff_0000;
        assert_eq!(
            pick(&[(32, low_12), (32, high_12)], low_12 | high_12),
            low_12 | high_12
        );

        let low_13 = (1u64 << (XBOX_TITLE_THREADS - 1)) - 1;
        let high_13 = low_13 << 16;
        assert_eq!(
            pick(&[(32, high_13), (32, low_13)], low_13 | high_13),
            low_13 | high_13
        );

        assert_eq!(pick(&[(96, 0xffff)], 0x00ff), 0x00ff);
        assert_eq!(pick(&[], u64::MAX), 0);
    }

    #[test]
    fn hybrid_cpu_clips_shared_l3_to_fastest_efficiency_class() {
        let p_cores: Vec<CoreEntry> = (0..8)
            .map(|i| CoreEntry {
                efficiency_class: 1,
                logical_mask: 0b11u64 << (i * 2),
            })
            .collect();
        let e_cores: Vec<CoreEntry> = (16..24)
            .map(|i| CoreEntry {
                efficiency_class: 0,
                logical_mask: 1u64 << i,
            })
            .collect();
        let mut cores = p_cores;
        cores.extend(e_cores);
        let topo = HostTopology {
            cores,
            l3_domains: vec![L3Domain {
                size_bytes: 36 << 20,
                logical_mask: 0x00FF_FFFF,
            }],
        };
        assert_eq!(topo.preferred_mask(), Some(0x0000_FFFF));

        // Missing L3 information still falls back to fastest core class.
        let no_l3 = HostTopology {
            cores: topo.cores.clone(),
            l3_domains: Vec::new(),
        };
        assert_eq!(no_l3.preferred_mask(), Some(0x0000_FFFF));
    }

    #[test]
    fn console_translation_maps_bits_and_passes_out_of_range_masks() {
        let cores: Vec<CoreEntry> = (0..16)
            .map(|i| CoreEntry {
                efficiency_class: 1,
                logical_mask: 0b11u64 << (i * 2),
            })
            .collect();
        let topo = HostTopology {
            cores,
            l3_domains: Vec::new(),
        };
        let table = topo.build_console_core_table();
        assert!(table.is_ok());

        // Console logical threads 0 and 2 -> host cores 0 (bits 0..1) and 2 (bits 4..5).
        assert_eq!(
            decide_group_action(PlacementPolicy::TranslateConsole, 0b0101, &table),
            GroupAction::Remapped(0b11_0011)
        );
        // Zero mask or mask addressing CPUs >= 14 passes straight through.
        assert_eq!(
            decide_group_action(PlacementPolicy::TranslateConsole, 0, &table),
            GroupAction::PassThrough
        );
        assert_eq!(
            decide_group_action(
                PlacementPolicy::TranslateConsole,
                1u64 << XBOX_TITLE_THREADS,
                &table
            ),
            GroupAction::PassThrough
        );
        // FastDomain and Unmanaged always suppress title group masks.
        assert_eq!(
            decide_group_action(PlacementPolicy::FastDomain, 0b0101, &table),
            GroupAction::Suppress
        );
        assert_eq!(
            decide_group_action(PlacementPolicy::Unmanaged, 0b0101, &table),
            GroupAction::Suppress
        );
    }

    #[test]
    fn domain_complement_mask_splits_7950x3d_14900k_and_leaves_7800x3d_uniform() {
        // 1. AMD Ryzen 9 7950X3D / 9950X3D (16C/32T: CCD0 96 MiB V-Cache 0..15, CCD1 32 MiB 16..31).
        let cores_7950x3d: Vec<CoreEntry> = (0..16)
            .map(|i| CoreEntry {
                efficiency_class: 0,
                logical_mask: 0b11u64 << (i * 2),
            })
            .collect();
        let topo_7950x3d = HostTopology {
            cores: cores_7950x3d,
            l3_domains: vec![
                L3Domain {
                    size_bytes: 96 << 20,
                    logical_mask: 0x0000_FFFF,
                },
                L3Domain {
                    size_bytes: 32 << 20,
                    logical_mask: 0xFFFF_0000,
                },
            ],
        };
        let d_7950 = compute_domain_masks(&topo_7950x3d, 0xFFFF_FFFF);
        assert_eq!(d_7950.fast, Some(0x0000_FFFF));
        assert_eq!(d_7950.background, Some(0xFFFF_0000));
        assert_eq!(d_7950.active_physical_cores, 8);
        assert_eq!(d_7950.fast.unwrap() & d_7950.background.unwrap(), 0);
        assert_eq!(
            d_7950.fast.unwrap() | d_7950.background.unwrap(),
            0xFFFF_FFFF
        );

        // Process already externally pinned to CCD0 -> uniform inside allowed set (no pinning).
        let d_7950_ccd0 = compute_domain_masks(&topo_7950x3d, 0x0000_FFFF);
        assert_eq!(d_7950_ccd0.fast, None);
        assert_eq!(d_7950_ccd0.background, None);
        assert_eq!(d_7950_ccd0.active_physical_cores, 8);

        // 2. Intel Core i9-14900K (8P/16T class 1 bits 0..15 + 16E class 0 bits 16..31).
        let mut cores_14900k: Vec<CoreEntry> = (0..8)
            .map(|i| CoreEntry {
                efficiency_class: 1,
                logical_mask: 0b11u64 << (i * 2),
            })
            .collect();
        cores_14900k.extend((16..32).map(|bit| CoreEntry {
            efficiency_class: 0,
            logical_mask: 1u64 << bit,
        }));
        let topo_14900k = HostTopology {
            cores: cores_14900k,
            l3_domains: vec![L3Domain {
                size_bytes: 36 << 20,
                logical_mask: 0xFFFF_FFFF,
            }],
        };
        let d_14900k = compute_domain_masks(&topo_14900k, 0xFFFF_FFFF);
        assert_eq!(d_14900k.fast, Some(0x0000_FFFF));
        assert_eq!(d_14900k.background, Some(0xFFFF_0000));
        assert_eq!(d_14900k.active_physical_cores, 8);
        assert_eq!(d_14900k.fast.unwrap() & d_14900k.background.unwrap(), 0);

        // 3. AMD Ryzen 7 7800X3D (8C/16T uniform single-CCD 96 MiB L3 bits 0..15).
        let cores_7800x3d: Vec<CoreEntry> = (0..8)
            .map(|i| CoreEntry {
                efficiency_class: 0,
                logical_mask: 0b11u64 << (i * 2),
            })
            .collect();
        let topo_7800x3d = HostTopology {
            cores: cores_7800x3d,
            l3_domains: vec![L3Domain {
                size_bytes: 96 << 20,
                logical_mask: 0x0000_FFFF,
            }],
        };
        let d_7800 = compute_domain_masks(&topo_7800x3d, 0x0000_FFFF);
        assert_eq!(d_7800.fast, None);
        assert_eq!(d_7800.background, None);
        assert_eq!(d_7800.active_physical_cores, 8);
        assert_eq!(d_7800.active_logical_cpus, 16);

        // Verify cooperative role routing & ideal-core ordering across 7800X3D, 7950X3D,
        // 14900K (SMT P+E), and Arrow Lake 285K (non-SMT 8P + 16E).
        use super::{
            TitleThreadRole, build_ideal_core_plan, ideal_cpu_for_role, select_role_pin_mask,
        };

        // 7950X3D: Subrender/Pool0/1 pin to CCD0 V-Cache; Pool 2 routes to CCD1 background!
        assert_eq!(
            select_role_pin_mask(TitleThreadRole::Subrender, d_7950),
            Some(0x0000_FFFF)
        );
        assert_eq!(
            select_role_pin_mask(TitleThreadRole::JobPool(0), d_7950),
            Some(0x0000_FFFF)
        );
        assert_eq!(
            select_role_pin_mask(TitleThreadRole::JobPool(2), d_7950),
            Some(0xFFFF_0000)
        );
        let plan_7950 = build_ideal_core_plan(&topo_7950x3d, 0xFFFF_FFFF, d_7950);
        // Primary physical cores first (0,2,4,6,8,10,12,14), then SMT siblings (1,3,...,15).
        assert_eq!(
            plan_7950.fast_cpus,
            vec![0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15]
        );
        // Subrender workers 0..7 claim physical cores 1..7 (CPUs 2,4,6,8,10,12,14) keeping core 0 clear.
        assert_eq!(
            ideal_cpu_for_role(TitleThreadRole::Subrender, 0, &plan_7950),
            Some(2)
        );
        assert_eq!(
            ideal_cpu_for_role(TitleThreadRole::Subrender, 6, &plan_7950),
            Some(14)
        );
        // JobPool(0|1) starts on SMT siblings (index 8 -> CPU 1), avoiding core-0 and primary collision.
        assert_eq!(
            ideal_cpu_for_role(TitleThreadRole::JobPool(0), 0, &plan_7950),
            Some(1)
        );
        // JobPool(2) lands inside CCD1 (bits 16..31).
        let bg_cpu = ideal_cpu_for_role(TitleThreadRole::JobPool(2), 0, &plan_7950).unwrap();
        assert!(bg_cpu >= 16);

        // 7800X3D: uniform -> no hard pinning, but soft ideal-processor hints spread across physical cores!
        assert_eq!(
            select_role_pin_mask(TitleThreadRole::Subrender, d_7800),
            None
        );
        assert_eq!(
            select_role_pin_mask(TitleThreadRole::JobPool(2), d_7800),
            None
        );
        let plan_7800 = build_ideal_core_plan(&topo_7800x3d, 0x0000_FFFF, d_7800);
        assert_eq!(
            ideal_cpu_for_role(TitleThreadRole::Subrender, 0, &plan_7800),
            Some(2)
        );
        assert_eq!(
            ideal_cpu_for_role(TitleThreadRole::JobPool(3), 0, &plan_7800),
            None
        );

        // 4. Intel Core Ultra 9 285K (8 non-SMT P-cores bits 0..7 + 16 E-cores bits 8..23):
        //    only 8 P-core logical CPUs (< 12), so title/frame threads MUST stay unlocked
        //    across all 24 CPUs while ideal hints still order P-cores 0..7 first and Pool 2
        //    routes onto E-cores 8..23!
        let mut cores_285k: Vec<CoreEntry> = (0..8)
            .map(|i| CoreEntry {
                efficiency_class: 1,
                logical_mask: 1u64 << i,
            })
            .collect();
        cores_285k.extend((8..24).map(|i| CoreEntry {
            efficiency_class: 0,
            logical_mask: 1u64 << i,
        }));
        let topo_285k = HostTopology {
            cores: cores_285k,
            l3_domains: vec![L3Domain {
                size_bytes: 36 << 20,
                logical_mask: 0x00FF_FFFF,
            }],
        };
        let d_285k = compute_domain_masks(&topo_285k, 0x00FF_FFFF);
        assert_eq!(d_285k.fast, None);
        assert_eq!(d_285k.background, Some(0x00FF_FF00));
        assert_eq!(d_285k.active_physical_cores, 24);
        assert_eq!(d_285k.active_logical_cpus, 24);
        assert_eq!(
            select_role_pin_mask(TitleThreadRole::Subrender, d_285k),
            None
        );
        assert_eq!(
            select_role_pin_mask(TitleThreadRole::JobPool(0), d_285k),
            None
        );
        assert_eq!(
            select_role_pin_mask(TitleThreadRole::JobPool(2), d_285k),
            Some(0x00FF_FF00)
        );
        let plan_285k = build_ideal_core_plan(&topo_285k, 0x00FF_FFFF, d_285k);
        assert_eq!(&plan_285k.fast_cpus[..8], &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(plan_285k.fast_cpus.len(), 24);
        assert_eq!(
            ideal_cpu_for_role(TitleThreadRole::Subrender, 0, &plan_285k),
            Some(1)
        );
        assert_eq!(
            ideal_cpu_for_role(TitleThreadRole::Subrender, 6, &plan_285k),
            Some(7)
        );
        assert_eq!(
            ideal_cpu_for_role(TitleThreadRole::JobPool(0), 0, &plan_285k),
            Some(12)
        );
        assert!(ideal_cpu_for_role(TitleThreadRole::JobPool(2), 0, &plan_285k).unwrap() >= 8);

        // 5. Intel Core Ultra 5 225F (6 non-SMT P-cores at non-contiguous bits 0-1, 6-9
        //    + 4 Skymont E-cores at bits 2-5 = 10C/10T): exact community benchmark topology!
        //    MUST NOT hard-pin to 6 P-cores; MUST order P-cores [0, 1, 6, 7, 8, 9] ahead
        //    of E-cores [2, 3, 4, 5] in `fast_cpus` for soft `SetThreadIdealProcessor` hints!
        let mut cores_225f: Vec<CoreEntry> = [0u64, 1, 6, 7, 8, 9]
            .into_iter()
            .map(|bit| CoreEntry {
                efficiency_class: 1,
                logical_mask: 1u64 << bit,
            })
            .collect();
        cores_225f.extend((2u64..=5).map(|bit| CoreEntry {
            efficiency_class: 0,
            logical_mask: 1u64 << bit,
        }));
        let topo_225f = HostTopology {
            cores: cores_225f,
            l3_domains: vec![L3Domain {
                size_bytes: 20 << 20,
                logical_mask: 0x03FF,
            }],
        };
        let d_225f = compute_domain_masks(&topo_225f, 0x03FF);
        assert_eq!(d_225f.fast, None);
        assert_eq!(d_225f.background, Some(0x003C));
        assert_eq!(d_225f.active_physical_cores, 10);
        assert_eq!(d_225f.active_logical_cpus, 10);
        assert_eq!(
            select_role_pin_mask(TitleThreadRole::Subrender, d_225f),
            None
        );
        assert_eq!(
            select_role_pin_mask(TitleThreadRole::JobPool(0), d_225f),
            None
        );
        assert_eq!(
            select_role_pin_mask(TitleThreadRole::JobPool(2), d_225f),
            Some(0x003C)
        );
        let plan_225f = build_ideal_core_plan(&topo_225f, 0x03FF, d_225f);
        assert_eq!(plan_225f.fast_cpus, vec![0, 1, 6, 7, 8, 9, 2, 3, 4, 5]);
        assert_eq!(plan_225f.background_cpus, vec![2, 3, 4, 5]);
        // Subrender workers fill P-cores 1, 6, 7, 8, 9 first before overflowing to E-cores 2, 3.
        assert_eq!(
            ideal_cpu_for_role(TitleThreadRole::Subrender, 0, &plan_225f),
            Some(1)
        );
        assert_eq!(
            ideal_cpu_for_role(TitleThreadRole::Subrender, 1, &plan_225f),
            Some(6)
        );
        assert_eq!(
            ideal_cpu_for_role(TitleThreadRole::Subrender, 4, &plan_225f),
            Some(9)
        );
        assert_eq!(
            ideal_cpu_for_role(TitleThreadRole::Subrender, 5, &plan_225f),
            Some(2)
        );
        // Pool 2 stays on E-cores 2..=5.
        assert!(
            (2..=5)
                .contains(&ideal_cpu_for_role(TitleThreadRole::JobPool(2), 0, &plan_225f).unwrap())
        );

        // 6. Intel Core Ultra 7 265K (8 non-SMT P-cores + 12 E-cores = 20C/20T): unlocked.
        let mut cores_265k: Vec<CoreEntry> = (0..8)
            .map(|i| CoreEntry {
                efficiency_class: 1,
                logical_mask: 1u64 << i,
            })
            .collect();
        cores_265k.extend((8..20).map(|i| CoreEntry {
            efficiency_class: 0,
            logical_mask: 1u64 << i,
        }));
        let topo_265k = HostTopology {
            cores: cores_265k,
            l3_domains: vec![L3Domain {
                size_bytes: 30 << 20,
                logical_mask: 0x000F_FFFF,
            }],
        };
        let d_265k = compute_domain_masks(&topo_265k, 0x000F_FFFF);
        assert_eq!(d_265k.fast, None);
        assert_eq!(d_265k.background, Some(0x000F_FF00));
        assert_eq!(d_265k.active_physical_cores, 20);
        assert_eq!(d_265k.active_logical_cpus, 20);

        // 7. 6C/6T uniform non-HT CPU: no pinning, exact 6 phys / 6 logical reported.
        let cores_6c6t: Vec<CoreEntry> = (0..6)
            .map(|i| CoreEntry {
                efficiency_class: 0,
                logical_mask: 1u64 << i,
            })
            .collect();
        let topo_6c6t = HostTopology {
            cores: cores_6c6t,
            l3_domains: vec![L3Domain {
                size_bytes: 16 << 20,
                logical_mask: 0x003F,
            }],
        };
        let d_6c6t = compute_domain_masks(&topo_6c6t, 0x003F);
        assert_eq!(d_6c6t.fast, None);
        assert_eq!(d_6c6t.background, None);
        assert_eq!(d_6c6t.active_physical_cores, 6);
        assert_eq!(d_6c6t.active_logical_cpus, 6);
    }

    #[test]
    fn cpu_prio_fix_env_defaults_on_and_honors_kill_switch() {
        use super::parse_cpu_prio_fix_env;

        for on in [
            None,
            Some(""),
            Some("1"),
            Some("on"),
            Some("TRUE"),
            Some("yes"),
        ] {
            assert!(parse_cpu_prio_fix_env(on), "{on:?} must enable fix");
        }
        for off in [
            Some("0"),
            Some("off"),
            Some("OFF"),
            Some(" false "),
            Some("no"),
        ] {
            assert!(!parse_cpu_prio_fix_env(off), "{off:?} must disable fix");
        }
    }

    #[test]
    fn thread_priority_normalization_eliminates_inversion_across_all_core_counts() {
        use super::{
            THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_LOWEST,
            THREAD_PRIORITY_NORMAL, THREAD_PRIORITY_TIME_CRITICAL, TitleThreadRole,
            normalize_job_pool_priority, normalize_thread_priority,
        };

        for cores in [6usize, 8, 12, 16, 24] {
            // Subrender workers elevate to +1 (matching rage-render-main, pegasus-submit,
            // pegasus-replay, Pool 0/1, and dstorage) strictly above 0 OS noise.
            assert_eq!(
                normalize_thread_priority(
                    TitleThreadRole::Subrender,
                    THREAD_PRIORITY_NORMAL,
                    cores,
                    true
                ),
                THREAD_PRIORITY_ABOVE_NORMAL,
                "Subrender must run at cooperative ABOVE_NORMAL (+1) on {cores}C"
            );

            // Job pools 0 and 1 drop from +2 -> +1 so they never preempt render workers
            // yet never starve behind +1 render/replay threads during driving streaming.
            assert_eq!(
                normalize_job_pool_priority(0, THREAD_PRIORITY_HIGHEST, cores, true),
                THREAD_PRIORITY_ABOVE_NORMAL,
                "Pool 0 must normalize +2 -> +1 on {cores}C"
            );
            assert_eq!(
                normalize_job_pool_priority(1, THREAD_PRIORITY_HIGHEST, cores, true),
                THREAD_PRIORITY_ABOVE_NORMAL,
                "Pool 1 must normalize +2 -> +1 on {cores}C"
            );
            // Idempotent when +0x1ad0d60 hook already normalized pool 0/1 to +1.
            assert_eq!(
                normalize_job_pool_priority(0, THREAD_PRIORITY_ABOVE_NORMAL, cores, true),
                THREAD_PRIORITY_ABOVE_NORMAL
            );

            // Pool 3 audio/DSP normalizes from +15 -> +2 (still > +1 render, won't starve OS timers).
            assert_eq!(
                normalize_job_pool_priority(3, THREAD_PRIORITY_TIME_CRITICAL, cores, true),
                THREAD_PRIORITY_HIGHEST,
                "Pool 3 must normalize +15 -> +2 on {cores}C"
            );
            assert_eq!(
                normalize_job_pool_priority(3, THREAD_PRIORITY_HIGHEST, cores, true),
                THREAD_PRIORITY_HIGHEST
            );

            // Pool 2 stays at stock -2.
            assert_eq!(
                normalize_job_pool_priority(2, THREAD_PRIORITY_LOWEST, cores, true),
                THREAD_PRIORITY_LOWEST
            );

            // Unrelated title threads (title-main +15, rage-render-main +1, Bink -1) stay untouched.
            for &prio in &[-2, -1, 0, 1, 2, 15] {
                assert_eq!(
                    normalize_thread_priority(TitleThreadRole::Other, prio, cores, true),
                    prio
                );
            }

            // Kill-switch (PEGASUS_CPU_PRIO_FIX=0) restores exact stock console priorities.
            assert_eq!(
                normalize_thread_priority(
                    TitleThreadRole::Subrender,
                    THREAD_PRIORITY_NORMAL,
                    cores,
                    false
                ),
                THREAD_PRIORITY_NORMAL
            );
            assert_eq!(
                normalize_job_pool_priority(0, THREAD_PRIORITY_HIGHEST, cores, false),
                THREAD_PRIORITY_HIGHEST
            );
            assert_eq!(
                normalize_job_pool_priority(1, THREAD_PRIORITY_HIGHEST, cores, false),
                THREAD_PRIORITY_HIGHEST
            );
            assert_eq!(
                normalize_job_pool_priority(3, THREAD_PRIORITY_TIME_CRITICAL, cores, false),
                THREAD_PRIORITY_TIME_CRITICAL
            );
            assert_eq!(
                normalize_job_pool_priority(2, THREAD_PRIORITY_LOWEST, cores, false),
                THREAD_PRIORITY_LOWEST
            );
        }
    }

    #[test]
    fn thread_start_classifier_identifies_subrender_job_pools_and_ignores_others() {
        use super::{TitleThreadMarkers, TitleThreadRole, classify_title_thread_start};

        let markers = TitleThreadMarkers {
            trampoline_entry: 0x1422_15EA0,
            subrender_entry: 0x1443_C4140,
            job_worker_entry: 0x1422_1C1F0,
        };

        // 1. Subrender worker trampoline block.
        let mut sub_param: [usize; 3] = [markers.subrender_entry, 3, 0];
        assert_eq!(
            classify_title_thread_start(
                markers,
                markers.trampoline_entry as *const _,
                sub_param.as_mut_ptr().cast()
            ),
            TitleThreadRole::Subrender
        );

        // 2. Job-pool worker trampoline block with valid worker_ctx -> pool_slot -> pool_id.
        let mut pool_slot = [0u32; 16]; // 0x40 bytes; pool_id at +0x10 (index 4)
        pool_slot[4] = 1;
        let mut worker_ctx: [usize; 8] = [0; 8]; // 0x40 bytes; pool_ptr at +0x08 (index 1)
        worker_ctx[1] = pool_slot.as_mut_ptr() as usize;
        let mut job_param: [usize; 3] = [
            markers.job_worker_entry,
            worker_ctx.as_mut_ptr() as usize,
            0,
        ];
        assert_eq!(
            classify_title_thread_start(
                markers,
                markers.trampoline_entry as *const _,
                job_param.as_mut_ptr().cast()
            ),
            TitleThreadRole::JobPool(1)
        );

        // 3. Non-trampoline or unrelated entry falls back cleanly to Other.
        assert_eq!(
            classify_title_thread_start(
                markers,
                0x1400_12340 as *const _,
                sub_param.as_mut_ptr().cast()
            ),
            TitleThreadRole::Other
        );
        let mut other_param: [usize; 3] = [0x145B_94C00, 0, 0];
        assert_eq!(
            classify_title_thread_start(
                markers,
                markers.trampoline_entry as *const _,
                other_param.as_mut_ptr().cast()
            ),
            TitleThreadRole::Other
        );
    }

    #[test]
    fn render_main_priority_equalization_preserves_audio_superiority_and_hybrid_fairness() {
        use super::{
            CoreEntry, HostTopology, L3Domain, THREAD_PRIORITY_ABOVE_NORMAL,
            THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_NORMAL, THREAD_PRIORITY_TIME_CRITICAL,
            TitleThreadMarkers, TitleThreadRole, build_ideal_core_plan,
            classify_title_thread_start_with_render_main, compute_domain_masks, ideal_cpu_for_role,
            normalize_job_pool_priority, normalize_thread_priority, select_role_pin_mask,
        };

        // 1. Classifier identifies rage-render-main both via sysIpcCreateThread trampoline and directly.
        let markers = TitleThreadMarkers {
            trampoline_entry: 0x1422_15EA0,
            subrender_entry: 0x1443_C4140,
            job_worker_entry: 0x1422_1C1F0,
        };
        let render_main_entry = 0x1423_CEFB0;
        let mut rm_param: [usize; 3] = [render_main_entry, 0, 0];
        assert_eq!(
            classify_title_thread_start_with_render_main(
                markers,
                render_main_entry,
                markers.trampoline_entry as *const _,
                rm_param.as_mut_ptr().cast()
            ),
            TitleThreadRole::RenderMain
        );
        assert_eq!(
            classify_title_thread_start_with_render_main(
                markers,
                render_main_entry,
                render_main_entry as *const _,
                std::ptr::null_mut()
            ),
            TitleThreadRole::RenderMain
        );

        // 2. Retail spawns rage-render-main at -1 (BELOW_NORMAL); equalization elevates it to +1
        //    matching Subrender & JobPool(0|1) while audio Pool 3 (+2) and mixer (+15) stay strictly higher.
        for cores in [6usize, 8, 12, 16, 24] {
            let rm_prio = normalize_thread_priority(TitleThreadRole::RenderMain, -1, cores, true);
            let sub_prio = normalize_thread_priority(
                TitleThreadRole::Subrender,
                THREAD_PRIORITY_NORMAL,
                cores,
                true,
            );
            let job0_prio = normalize_job_pool_priority(0, THREAD_PRIORITY_HIGHEST, cores, true);
            let audio_pool3 =
                normalize_job_pool_priority(3, THREAD_PRIORITY_TIME_CRITICAL, cores, true);
            let audio_mixer = normalize_thread_priority(
                TitleThreadRole::Other,
                THREAD_PRIORITY_TIME_CRITICAL,
                cores,
                true,
            );
            assert_eq!(rm_prio, THREAD_PRIORITY_ABOVE_NORMAL);
            assert_eq!(rm_prio, sub_prio);
            assert_eq!(rm_prio, job0_prio);
            assert!(
                audio_pool3 > rm_prio,
                "Pool 3 audio must outrank RenderMain"
            );
            assert!(
                audio_mixer > audio_pool3,
                "Audio mixer (+15) must outrank Pool 3"
            );

            // Kill-switch restores exact retail -1 priority.
            assert_eq!(
                normalize_thread_priority(TitleThreadRole::RenderMain, -1, cores, false),
                -1
            );
        }

        // 3. Detour 45 Intel hybrid fairness (Core Ultra 5 225F: 6 non-HT P-cores + 4 E-cores = 10C/10T < 12):
        //    RenderMain stays unlocked across all CPUs (None mask) with P-core 0 ideal hint,
        //    while Subrender starts at P-core 1 so RenderMain and Subrender avoid core-0 collision.
        let mut cores_225f: Vec<CoreEntry> = (0..2)
            .chain(6..10)
            .map(|i| CoreEntry {
                efficiency_class: 1,
                logical_mask: 1u64 << i,
            })
            .collect();
        cores_225f.extend((2..6).map(|i| CoreEntry {
            efficiency_class: 0,
            logical_mask: 1u64 << i,
        }));
        let topo_225f = HostTopology {
            cores: cores_225f,
            l3_domains: vec![L3Domain {
                size_bytes: 20 << 20,
                logical_mask: 0x03FF,
            }],
        };
        let d_225f = compute_domain_masks(&topo_225f, 0x03FF);
        assert_eq!(
            select_role_pin_mask(TitleThreadRole::RenderMain, d_225f),
            None,
            "Detour 45: <12 P-core hybrid CPUs must keep RenderMain unlocked"
        );
        let plan_225f = build_ideal_core_plan(&topo_225f, 0x03FF, d_225f);
        assert_eq!(
            ideal_cpu_for_role(TitleThreadRole::RenderMain, 0, &plan_225f),
            Some(0)
        );
        assert_eq!(
            ideal_cpu_for_role(TitleThreadRole::Subrender, 0, &plan_225f),
            Some(1)
        );

        // 4. Dual-CCD X3D (7950X3D: 8C/16T V-Cache CCD0 + 8C/16T CCD1): RenderMain pins to V-Cache CCD0.
        let cores_7950x3d: Vec<CoreEntry> = (0..16)
            .map(|c| CoreEntry {
                efficiency_class: 0,
                logical_mask: 0b11u64 << (c * 2),
            })
            .collect();
        let topo_7950x3d = HostTopology {
            cores: cores_7950x3d,
            l3_domains: vec![
                L3Domain {
                    size_bytes: 96 << 20,
                    logical_mask: 0x0000_FFFF,
                },
                L3Domain {
                    size_bytes: 32 << 20,
                    logical_mask: 0xFFFF_0000,
                },
            ],
        };
        let d_7950x3d = compute_domain_masks(&topo_7950x3d, 0xFFFF_FFFF);
        assert_eq!(
            select_role_pin_mask(TitleThreadRole::RenderMain, d_7950x3d),
            Some(0x0000_FFFF)
        );
    }
}
