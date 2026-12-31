//! Clean-room multi-hardware CPU topology analyzer and role-based thread placer.
//!
//! Uses `GetLogicalProcessorInformationEx` (`RelationProcessorCore` +
//! `RelationCache`) on Windows (with safe Wine/Proton and non-Windows fallbacks)
//! to classify:
//! 1. **Highest-L3-cache CCD** (e.g. 96 MiB V-Cache CCD0 vs 32 MiB CCD1 on
//!    Ryzen 9 7950X3D / 9950X3D, or unified 96 MiB CCD on Ryzen 7 7800X3D).
//! 2. **P-cores vs E-cores** on Intel Hybrid CPUs via `EfficiencyClass` (e.g.
//!    Core i9-14900K 8P+16E, Core Ultra 9 285K).
//! 3. **Physical core SMT sibling pairs**, placing latency-critical threads
//!    (`title-main`, `pegasus-submit`, `pegasus-frame-pacer`, `rage-subrender`)
//!    onto **distinct physical cores** inside the preferred V-Cache / P-core
//!    cluster while steering background work (PSO compilation, DirectStorage
//!    decompression, Sentinel I/O, DXCache trim) onto secondary CCDs, E-cores,
//!    or lower-contention upper cores.
//!
//! Controlled via `PEGASUS_TOPOLOGY=0` kill switch (default ON on this lab
//! branch; also automatically yields when `PEGASUS_CORES=free`).

use std::ffi::OsStr;
use std::sync::OnceLock;

/// Win32 `LOGICAL_PROCESSOR_RELATIONSHIP::RelationProcessorCore`.
const REL_PROCESSOR_CORE: u32 = 0;
/// Win32 `LOGICAL_PROCESSOR_RELATIONSHIP::RelationCache`.
const REL_CACHE: u32 = 2;

/// Minimum safe worker count per scalable RAGE `sysDependencyScheduler` pool.
pub const MIN_RAGE_POOL_WORKERS: u32 = 1;
/// Hard ceiling per scalable RAGE pool (bounds per-worker 350 KiB stack + queue memory).
pub const MAX_RAGE_POOL_WORKERS: u32 = 24;
/// Stock retail Xbox Series X worker count for `sysDependencyScheduler` Pool 0 (`+0x6188d28+4`).
pub const STOCK_RAGE_POOL0_WORKERS: u32 = 8;
/// Stock retail Xbox Series X worker count for `sysDependencyScheduler` Pool 1 (`+0x6188d40+4`).
pub const STOCK_RAGE_POOL1_WORKERS: u32 = 5;

/// Semantic scheduling role for a PegasusVI or RAGE engine thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ThreadRole {
    /// Main simulation & frame coordinator thread (`title-main`).
    TitleMain,
    /// Async D3D12 submission & Ring-3 `MWAITX`/`UMWAIT` worker (`pegasus-submit`).
    PegasusSubmit,
    /// Present / frame pacing thread (`pegasus-frame-pacer`).
    FramePacer,
    /// Parallel command-list recording worker `index` (`rage-subrender-w*`).
    RageSubrender(usize),
    /// Parallel `DeferredClose` micro-stream replay worker `index` (`pegasus-replay-*`).
    ReplayWorker(usize),
    /// Background / non-frame-critical worker (PSO compile, DirectStorage, Sentinel I/O, trim).
    Background,
}

/// One physical CPU core discovered in processor group 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalCore {
    /// Dense physical core ordinal (`0..cores.len()`).
    pub id: u16,
    /// Windows processor group (currently group `0` for `u64` affinity masks).
    pub group: u16,
    /// Win32 `EfficiencyClass` (higher = faster P-core on Intel Hybrid; uniform `0` on AMD).
    pub efficiency_class: u8,
    /// Logical processor bitmask belonging to this physical core (1 bit = no SMT, 2 bits = 2-way SMT).
    pub logical_mask: u64,
    /// First (primary) logical processor index on this core (`0..64`).
    pub primary_cpu: u8,
    /// Optional SMT sibling logical processor index on this core.
    pub smt_cpu: Option<u8>,
    /// Index into [`CpuTopology::l3_domains`] if covered by an L3 cache record.
    pub l3_domain: Option<u16>,
    /// Size in bytes of the L3 cache serving this core (`0` if unavailable).
    pub l3_bytes: u32,
}

/// One L3 cache cluster (typically one AMD CCD or one Intel ring/shared L3 slice).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L3Cluster {
    pub id: u16,
    pub group: u16,
    pub size_bytes: u32,
    pub logical_mask: u64,
}

/// Classification of the host CPU's microarchitectural symmetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopologyKind {
    /// Single unified L3 cluster and uniform efficiency class (e.g. Ryzen 7 7800X3D, 6C/12T).
    UniformSingleCluster,
    /// Asymmetric dual/multi-CCD L3 cache (e.g. Ryzen 9 7950X3D / 9950X3D: 96 MiB + 32 MiB).
    AsymmetricMultiCcd,
    /// Symmetric multi-CCD L3 cache (e.g. Ryzen 9 7950X / 9950X: 32 MiB + 32 MiB).
    SymmetricMultiCcd,
    /// Heterogeneous efficiency classes (e.g. Intel 12th-15th Gen P-cores + E-cores).
    HybridPerformanceEfficiency,
    /// OS topology query unavailable or Wine/Proton fallback (synthesized from parallelism).
    Fallback,
}

/// Complete analyzed processor topology within the process's allowed affinity mask.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuTopology {
    pub kind: TopologyKind,
    /// Allowed group-0 logical CPU bitmask from `GetProcessAffinityMask`.
    pub process_mask: u64,
    pub cores: Vec<PhysicalCore>,
    pub l3_domains: Vec<L3Cluster>,
    /// Physical core indices belonging to the preferred gaming cluster (highest-L3 CCD / P-cores).
    pub preferred_cores: Vec<u16>,
    /// Physical core indices outside the preferred cluster (secondary CCD / E-cores).
    pub secondary_cores: Vec<u16>,
    /// Logical CPU mask covering all [`Self::preferred_cores`].
    pub preferred_mask: u64,
    /// Logical CPU mask covering all [`Self::secondary_cores`] (`0` on single-cluster CPUs).
    pub secondary_mask: u64,
    /// Total logical CPUs active inside `process_mask`.
    pub logical_cpus: u32,
    /// Total physical cores active inside `process_mask`.
    pub physical_cores: u32,
    /// Size in bytes of the preferred cluster's L3 cache (`0` if unknown).
    pub preferred_l3_bytes: u32,
}

/// Concrete placement directive for one [`ThreadRole`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoleAssignment {
    /// Optional affinity mask to apply via `SetThreadAffinityMask` (`0` = leave OS process mask).
    pub affinity_mask: u64,
    /// Optional preferred logical processor for `SetThreadIdealProcessorEx`.
    pub ideal_cpu: Option<u8>,
    /// Physical core id owning `ideal_cpu` (for diagnostics & verification).
    pub physical_core: Option<u16>,
}

/// Precomputed role-to-core placement plan derived once from [`CpuTopology`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementPlan {
    pub kind: TopologyKind,
    pub title_main: RoleAssignment,
    pub pegasus_submit: RoleAssignment,
    pub frame_pacer: RoleAssignment,
    /// Distinct physical core primary CPUs (then SMT siblings) inside the preferred cluster
    /// assigned to `rage-subrender-w*` workers without colliding with `title_main`/`pegasus_submit`.
    pub subrender_cpus: Vec<(u8, u16)>,
    pub subrender_mask: u64,
    /// Preferred-cluster CPUs assigned to `pegasus-replay-*` workers.
    pub replay_cpus: Vec<(u8, u16)>,
    pub replay_mask: u64,
    /// Background thread assignment (secondary CCD / E-cores / low-contention upper cores).
    pub background: RoleAssignment,
}

/// Outcome of applying a topology placement directive to the current thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppliedPlacement {
    /// Topology engine disabled (`PEGASUS_TOPOLOGY=0` or `PEGASUS_CORES=free`) or non-Windows.
    Disabled,
    /// Host topology unavailable/unrestricted; thread kept on OS default mask.
    Skipped,
    /// Placement applied (`affinity_mask` and/or `ideal_cpu` configured).
    Applied {
        affinity_mask: u64,
        ideal_cpu: Option<u8>,
    },
}

/// Requested or topology-computed RAGE `sysDependencyScheduler` Pool 0 / Pool 1 worker counts
/// (Tray 11: `+0x1ad0d60`, `.rdata` descriptors `+0x6188d28` & `+0x6188d40`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RageWorkerOverride {
    /// Leave retail stock (`Pool 0 = 8, Pool 1 = 5`).
    Stock,
    /// Apply topology-balanced Tray 11 worker counts (`Pool 0`, `Pool 1`).
    Auto,
    /// Apply signed relative delta to stock (`Pool 0 = 8 + delta`, `Pool 1 = 5 + delta/2`).
    Delta(i32),
    /// Explicit `(pool0, pool1)` worker counts.
    Explicit { pool0: u32, pool1: u32 },
}

/// Resolved worker counts for all 4 RAGE `sysDependencyScheduler` pools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RageWorkerPlan {
    pub pool0: u32,
    pub pool1: u32,
    /// Fixed at 1 by title design (`+0x6188d70`, `pool_id = 2`).
    pub pool2: u32,
    /// Fixed at 1 by title design (`+0x6188d58`, `pool_id = 3`).
    pub pool3: u32,
    pub subrender_assumed: u32,
    pub logical_cpus: u32,
}

impl RageWorkerPlan {
    #[inline]
    pub const fn total_job_workers(self) -> u32 {
        self.pool0 + self.pool1 + self.pool2 + self.pool3
    }

    #[inline]
    pub const fn is_stock(self) -> bool {
        self.pool0 == STOCK_RAGE_POOL0_WORKERS && self.pool1 == STOCK_RAGE_POOL1_WORKERS
    }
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

fn walk_ex_records(buf: &[u8]) -> Option<Vec<(u32, &[u8])>> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while cursor < buf.len() {
        let rel = read_le_u32(buf, cursor)?;
        let size = read_le_u32(buf, cursor + 4)? as usize;
        if size < 8 || cursor.checked_add(size)? > buf.len() {
            return None;
        }
        out.push((rel, &buf[cursor..cursor + size]));
        cursor += size;
    }
    Some(out)
}

/// Raw core entry parsed from `RelationProcessorCore` or synthetic test specs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawCoreSpec {
    pub efficiency_class: u8,
    pub logical_mask: u64,
    pub group: u16,
}

/// Raw L3 cache entry parsed from `RelationCache` or synthetic test specs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawL3Spec {
    pub size_bytes: u32,
    pub logical_mask: u64,
    pub group: u16,
}

/// Parses group-0 `RelationProcessorCore` entries from a raw `GetLogicalProcessorInformationEx` buffer.
pub fn parse_core_records(buf: &[u8]) -> Option<Vec<RawCoreSpec>> {
    const MIN_LEN: usize = 48;
    let records = walk_ex_records(buf)?;
    let mut cores = Vec::new();
    for (rel, rec) in records {
        if rel != REL_PROCESSOR_CORE {
            continue;
        }
        if rec.len() < MIN_LEN {
            return None;
        }
        let group_count = read_le_u16(rec, 30)?;
        let group = read_le_u16(rec, 40)?;
        if group_count == 0 || group != 0 {
            continue;
        }
        let mask = read_le_u64(rec, 32)?;
        if mask != 0 {
            cores.push(RawCoreSpec {
                efficiency_class: rec[9],
                logical_mask: mask,
                group,
            });
        }
    }
    (!cores.is_empty()).then_some(cores)
}

/// Parses group-0 L3 `RelationCache` entries from a raw `GetLogicalProcessorInformationEx` buffer.
pub fn parse_l3_records(buf: &[u8]) -> Vec<RawL3Spec> {
    const MIN_LEN: usize = 56;
    let Some(records) = walk_ex_records(buf) else {
        return Vec::new();
    };
    let mut domains = Vec::new();
    for (rel, rec) in records {
        if rel != REL_CACHE || rec.len() < MIN_LEN {
            continue;
        }
        let level = rec[8];
        if level != 3 {
            continue;
        }
        let group = read_le_u16(rec, 48).unwrap_or(u16::MAX);
        if group != 0 {
            continue;
        }
        let size_bytes = read_le_u32(rec, 12).unwrap_or(0);
        let mask = read_le_u64(rec, 40).unwrap_or(0);
        if mask != 0 {
            domains.push(RawL3Spec {
                size_bytes,
                logical_mask: mask,
                group,
            });
        }
    }
    domains
}

impl CpuTopology {
    /// Constructs a [`CpuTopology`] from parsed OS records or synthetic hardware specs,
    /// intersecting every core and L3 domain against `process_mask`.
    pub fn from_raw(raw_cores: &[RawCoreSpec], raw_l3: &[RawL3Spec], process_mask: u64) -> Self {
        let mut l3_domains = Vec::new();
        for (i, d) in raw_l3.iter().enumerate() {
            if d.group != 0 {
                continue;
            }
            let allowed = d.logical_mask & process_mask;
            if allowed == 0 {
                continue;
            }
            // Deduplicate identical L3 masks (some BIOS/ACPI tables emit duplicate cache nodes).
            if l3_domains
                .iter()
                .any(|prev: &L3Cluster| prev.logical_mask == allowed)
            {
                continue;
            }
            l3_domains.push(L3Cluster {
                id: i as u16,
                group: 0,
                size_bytes: d.size_bytes,
                logical_mask: allowed,
            });
        }
        // Renumber L3 clusters densely by lowest logical CPU index.
        l3_domains.sort_by_key(|c| c.logical_mask.trailing_zeros());
        for (idx, c) in l3_domains.iter_mut().enumerate() {
            c.id = idx as u16;
        }

        let mut cores = Vec::new();
        for rc in raw_cores {
            if rc.group != 0 {
                continue;
            }
            let allowed = rc.logical_mask & process_mask;
            if allowed == 0 {
                continue;
            }
            let primary_cpu = allowed.trailing_zeros() as u8;
            let rest = allowed & !(1u64 << primary_cpu);
            let smt_cpu = (rest != 0).then_some(rest.trailing_zeros() as u8);
            let l3_match = l3_domains
                .iter()
                .find(|d| (d.logical_mask & allowed) != 0)
                .map(|d| (d.id, d.size_bytes));
            cores.push(PhysicalCore {
                id: 0,
                group: 0,
                efficiency_class: rc.efficiency_class,
                logical_mask: allowed,
                primary_cpu,
                smt_cpu,
                l3_domain: l3_match.map(|(id, _)| id),
                l3_bytes: l3_match.map_or(0, |(_, sz)| sz),
            });
        }
        // Order cores deterministically by primary logical CPU index.
        cores.sort_by_key(|c| c.primary_cpu);
        for (idx, c) in cores.iter_mut().enumerate() {
            c.id = idx as u16;
        }

        if cores.is_empty() {
            return Self::fallback(process_mask.count_ones().max(1));
        }

        let max_eff = cores.iter().map(|c| c.efficiency_class).max().unwrap_or(0);
        let min_eff = cores.iter().map(|c| c.efficiency_class).min().unwrap_or(0);
        let is_hybrid = max_eff > min_eff;

        let distinct_l3 = l3_domains.len();
        let max_l3_bytes = l3_domains.iter().map(|d| d.size_bytes).max().unwrap_or(0);
        let min_l3_bytes = l3_domains.iter().map(|d| d.size_bytes).min().unwrap_or(0);
        let is_asymmetric_l3 = distinct_l3 > 1 && max_l3_bytes > min_l3_bytes;

        let (kind, preferred_cores, secondary_cores, preferred_l3_bytes) = if is_hybrid {
            // Intel Hybrid (e.g. 14900K 8P+16E): highest EfficiencyClass = P-cores.
            let mut pref = Vec::new();
            let mut sec = Vec::new();
            let mut pref_l3 = 0u32;
            for c in &cores {
                if c.efficiency_class == max_eff {
                    pref.push(c.id);
                    pref_l3 = pref_l3.max(c.l3_bytes);
                } else {
                    sec.push(c.id);
                }
            }
            (
                TopologyKind::HybridPerformanceEfficiency,
                pref,
                sec,
                pref_l3,
            )
        } else if is_asymmetric_l3 {
            // Dual-CCD X3D (e.g. 7950X3D / 9950X3D): pick the highest-L3 V-Cache CCD!
            let best_l3_id = l3_domains
                .iter()
                .max_by_key(|d| (d.size_bytes, d.logical_mask.count_ones(), u16::MAX - d.id))
                .map(|d| d.id);
            let mut pref = Vec::new();
            let mut sec = Vec::new();
            for c in &cores {
                if c.l3_domain == best_l3_id {
                    pref.push(c.id);
                } else {
                    sec.push(c.id);
                }
            }
            (TopologyKind::AsymmetricMultiCcd, pref, sec, max_l3_bytes)
        } else if distinct_l3 > 1 {
            // Symmetric multi-CCD (e.g. 7950X / 9950X): prefer CCD0 (largest allowed core count,
            // tie-broken by lowest cluster id) so all latency-critical frame threads share L3!
            let best_l3_id = l3_domains
                .iter()
                .max_by_key(|d| (d.logical_mask.count_ones(), d.size_bytes, u16::MAX - d.id))
                .map(|d| d.id);
            let mut pref = Vec::new();
            let mut sec = Vec::new();
            for c in &cores {
                if c.l3_domain == best_l3_id {
                    pref.push(c.id);
                } else {
                    sec.push(c.id);
                }
            }
            (TopologyKind::SymmetricMultiCcd, pref, sec, max_l3_bytes)
        } else {
            // Single-CCD / unified L3 (e.g. 7800X3D 8C/16T, 6C/12T, 4C/8T).
            let pref: Vec<u16> = cores.iter().map(|c| c.id).collect();
            (
                TopologyKind::UniformSingleCluster,
                pref,
                Vec::new(),
                max_l3_bytes,
            )
        };

        let mut preferred_mask = 0u64;
        for &cid in &preferred_cores {
            preferred_mask |= cores[usize::from(cid)].logical_mask;
        }
        let mut secondary_mask = 0u64;
        for &cid in &secondary_cores {
            secondary_mask |= cores[usize::from(cid)].logical_mask;
        }
        let actual_mask = preferred_mask | secondary_mask;
        let logical_cpus = actual_mask.count_ones();
        let physical_cores = cores.len() as u32;

        Self {
            kind,
            process_mask: actual_mask,
            cores,
            l3_domains,
            preferred_cores,
            secondary_cores,
            preferred_mask,
            secondary_mask,
            logical_cpus,
            physical_cores,
            preferred_l3_bytes,
        }
    }

    /// Graceful fallback topology when OS cache/core APIs are unavailable (e.g. Wine/Proton).
    pub fn fallback(logical_count: u32) -> Self {
        let count = logical_count.clamp(1, 64);
        let mask = if count == 64 {
            u64::MAX
        } else {
            (1u64 << count) - 1
        };
        let mut cores = Vec::with_capacity(count as usize);
        let mut preferred_cores = Vec::with_capacity(count as usize);
        for cpu in 0..count {
            cores.push(PhysicalCore {
                id: cpu as u16,
                group: 0,
                efficiency_class: 0,
                logical_mask: 1u64 << cpu,
                primary_cpu: cpu as u8,
                smt_cpu: None,
                l3_domain: None,
                l3_bytes: 0,
            });
            preferred_cores.push(cpu as u16);
        }
        Self {
            kind: TopologyKind::Fallback,
            process_mask: mask,
            cores,
            l3_domains: Vec::new(),
            preferred_cores,
            secondary_cores: Vec::new(),
            preferred_mask: mask,
            secondary_mask: 0,
            logical_cpus: count,
            physical_cores: count,
            preferred_l3_bytes: 0,
        }
    }

    /// Convenience builder for synthetic topologies in unit tests and offline verification.
    pub fn from_synthetic(cores: &[RawCoreSpec], l3: &[RawL3Spec]) -> Self {
        let full_mask = cores.iter().fold(0u64, |acc, c| acc | c.logical_mask);
        Self::from_raw(cores, l3, full_mask)
    }
}

/// Minimum logical processors in a hybrid CPU's P-core cluster before hard-pinning
/// frame roles (`TitleMain`, `PegasusSubmit`, `FramePacer`, `RageSubrender`, `ReplayWorker`)
/// via `SetThreadAffinityMask`. Non-HT hybrid CPUs (`225F` 6P+4E, `265K` 8P+12E, `285K` 8P+16E)
/// expose `< 12` P-core logical CPUs and stay unlocked (`affinity_mask = 0`) with P-core-first
/// `ideal_cpu` hints so overflow threads execute freely on E-cores instead of starving.
pub const MIN_HYBRID_PIN_LOGICAL_CPUS: u32 = 12;

impl PlacementPlan {
    /// Builds a deterministic, SMT-contention-free placement plan from `topo`.
    pub fn build(topo: &CpuTopology) -> Self {
        if topo.kind == TopologyKind::Fallback || topo.preferred_cores.is_empty() {
            let unpinned = RoleAssignment {
                affinity_mask: 0,
                ideal_cpu: None,
                physical_core: None,
            };
            return Self {
                kind: topo.kind,
                title_main: unpinned,
                pegasus_submit: unpinned,
                frame_pacer: unpinned,
                subrender_cpus: Vec::new(),
                subrender_mask: 0,
                replay_cpus: Vec::new(),
                replay_mask: 0,
                background: unpinned,
            };
        }

        let pref_n = topo.preferred_cores.len();
        let has_secondary = topo.secondary_mask != 0;
        let pin_preferred = has_secondary
            && !(topo.kind == TopologyKind::HybridPerformanceEfficiency
                && topo.preferred_mask.count_ones() < MIN_HYBRID_PIN_LOGICAL_CPUS);
        let frame_affinity = if pin_preferred {
            topo.preferred_mask
        } else {
            0
        };

        let core_of = |pref_idx: usize| -> PhysicalCore {
            let cid = topo.preferred_cores[pref_idx % pref_n];
            topo.cores[usize::from(cid)]
        };

        let c0 = core_of(0);
        let c1 = core_of(if pref_n >= 2 { 1 } else { 0 });
        let c2 = core_of(if pref_n >= 3 { 2 } else { pref_n - 1 });

        // TitleMain: anchored on preferred physical core 0 via ideal CPU.
        // Hard-confined strictly on multi-CCD X3D / high-concurrency HT hybrid (`>= 12` P-core
        // logical CPUs); unlocked (`0`) on uniform single-cluster and narrow non-HT hybrid CPUs.
        let title_main = RoleAssignment {
            affinity_mask: frame_affinity,
            ideal_cpu: Some(c0.primary_cpu),
            physical_core: Some(c0.id),
        };

        // PegasusSubmit: soft-preferred onto preferred physical core 1 (distinct from TitleMain).
        // NEVER hard-pin to a single 1-bit logical CPU (`1 << c1.primary_cpu`).
        let pegasus_submit = RoleAssignment {
            affinity_mask: frame_affinity,
            ideal_cpu: Some(c1.primary_cpu),
            physical_core: Some(c1.id),
        };

        // FramePacer: distinct preferred physical core 2 ideal hint.
        let frame_pacer = RoleAssignment {
            affinity_mask: frame_affinity,
            ideal_cpu: Some(c2.primary_cpu),
            physical_core: Some(c2.id),
        };

        // RageSubrender workers: prefer preferred-cluster physical cores 3..pref_n first
        // (primary CPUs), then core 2 primary, then preferred SMT siblings, then on unlocked
        // non-HT hybrid CPUs (`!pin_preferred && has_secondary`) overflow onto secondary E-core
        // primaries before wrapping back onto reserved P-core 0/1.
        let mut subrender_cpus = Vec::with_capacity(pref_n * 2 + topo.secondary_cores.len());
        let start_sub = if pref_n >= 4 {
            3
        } else if pref_n >= 3 {
            2
        } else {
            0
        };
        for idx in start_sub..pref_n {
            let c = core_of(idx);
            subrender_cpus.push((c.primary_cpu, c.id));
        }
        if start_sub > 2 {
            subrender_cpus.push((c2.primary_cpu, c2.id));
        }
        // Second wave: SMT siblings of non-TitleMain/non-Submit preferred cores first.
        for idx in 2..pref_n {
            let c = core_of(idx);
            if let Some(smt) = c.smt_cpu {
                subrender_cpus.push((smt, c.id));
            }
        }
        if pref_n >= 2
            && let Some(smt) = c1.smt_cpu
        {
            subrender_cpus.push((smt, c1.id));
        }
        if let Some(smt) = c0.smt_cpu {
            subrender_cpus.push((smt, c0.id));
        }
        // On unlocked narrow hybrid CPUs (e.g. Core Ultra 5 225F 6P+4E, 265K 8P+12E, 285K 8P+16E),
        // overflow remaining worker hints onto E-cores after P-cores are filled.
        if !pin_preferred && has_secondary {
            for &cid in &topo.secondary_cores {
                let c = topo.cores[usize::from(cid)];
                subrender_cpus.push((c.primary_cpu, c.id));
            }
        }
        if subrender_cpus.is_empty() {
            subrender_cpus.push((c0.primary_cpu, c0.id));
        }
        let subrender_mask = frame_affinity;

        // ReplayWorkers (`pegasus-replay-0..2`): upper preferred-cluster physical cores.
        let mut replay_cpus = Vec::with_capacity(4);
        for idx in (1..pref_n).rev() {
            let c = core_of(idx);
            if c.id != c1.id || pref_n <= 2 {
                replay_cpus.push((c.primary_cpu, c.id));
            }
        }
        if replay_cpus.is_empty() {
            replay_cpus.push((c1.primary_cpu, c1.id));
        }
        let replay_mask = frame_affinity;

        // Background workers (PSO compile, DirectStorage decompression, Sentinel I/O, trim):
        // - Dual-CCD / Hybrid Intel: strictly confined to secondary CCD / E-cores!
        // - Single-CCD 6C/8C: steered off TitleMain (core 0) & PegasusSubmit (core 1) physical cores!
        // - 4C: steered off TitleMain (core 0) physical core so background work keeps cores 1..3!
        let background = if has_secondary {
            let first_sec = topo.cores[usize::from(topo.secondary_cores[0])];
            RoleAssignment {
                affinity_mask: topo.secondary_mask,
                ideal_cpu: Some(first_sec.primary_cpu),
                physical_core: Some(first_sec.id),
            }
        } else if pref_n >= 6 {
            let bg_mask = topo.preferred_mask & !c0.logical_mask & !c1.logical_mask;
            let last_core = core_of(pref_n - 1);
            RoleAssignment {
                affinity_mask: bg_mask,
                ideal_cpu: Some(last_core.primary_cpu),
                physical_core: Some(last_core.id),
            }
        } else if pref_n >= 4 {
            let bg_mask = topo.preferred_mask & !c0.logical_mask;
            let last_core = core_of(pref_n - 1);
            RoleAssignment {
                affinity_mask: bg_mask,
                ideal_cpu: Some(last_core.primary_cpu),
                physical_core: Some(last_core.id),
            }
        } else {
            RoleAssignment {
                affinity_mask: 0,
                ideal_cpu: None,
                physical_core: None,
            }
        };

        Self {
            kind: topo.kind,
            title_main,
            pegasus_submit,
            frame_pacer,
            subrender_cpus,
            subrender_mask,
            replay_cpus,
            replay_mask,
            background,
        }
    }

    /// Resolves the exact [`RoleAssignment`] for `role`.
    #[inline]
    pub fn assignment_for(&self, role: ThreadRole) -> RoleAssignment {
        match role {
            ThreadRole::TitleMain => self.title_main,
            ThreadRole::PegasusSubmit => self.pegasus_submit,
            ThreadRole::FramePacer => self.frame_pacer,
            ThreadRole::RageSubrender(idx) => {
                if self.subrender_cpus.is_empty() {
                    RoleAssignment {
                        affinity_mask: self.subrender_mask,
                        ideal_cpu: None,
                        physical_core: None,
                    }
                } else {
                    let (cpu, core) = self.subrender_cpus[idx % self.subrender_cpus.len()];
                    RoleAssignment {
                        affinity_mask: self.subrender_mask,
                        ideal_cpu: Some(cpu),
                        physical_core: Some(core),
                    }
                }
            }
            ThreadRole::ReplayWorker(idx) => {
                if self.replay_cpus.is_empty() {
                    RoleAssignment {
                        affinity_mask: self.replay_mask,
                        ideal_cpu: None,
                        physical_core: None,
                    }
                } else {
                    let (cpu, core) = self.replay_cpus[idx % self.replay_cpus.len()];
                    RoleAssignment {
                        affinity_mask: self.replay_mask,
                        ideal_cpu: Some(cpu),
                        physical_core: Some(core),
                    }
                }
            }
            ThreadRole::Background => self.background,
        }
    }
}

/// Parses `PEGASUS_TOPOLOGY` kill switch (default ON on this lab branch; also yields
/// cleanly if `PEGASUS_CORES=free` is explicitly requested by the user).
pub fn parse_topology_enabled(raw_topology: Option<&OsStr>, raw_cores: Option<&OsStr>) -> bool {
    if let Some(cores) = raw_cores.and_then(OsStr::to_str).map(str::trim)
        && cores.eq_ignore_ascii_case("free")
    {
        return false;
    }
    let Some(tok) = raw_topology.and_then(OsStr::to_str).map(str::trim) else {
        return true;
    };
    !(tok == "0"
        || tok.eq_ignore_ascii_case("off")
        || tok.eq_ignore_ascii_case("false")
        || tok.eq_ignore_ascii_case("no"))
}

/// Returns whether the clean-room CPU topology placer is enabled (`PEGASUS_TOPOLOGY=0` disables).
#[inline]
pub fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = parse_topology_enabled(
            crate::env::var_os("PEGASUS_TOPOLOGY").as_deref(),
            crate::env::var_os("PEGASUS_CORES").as_deref(),
        );
        tracing::info!(
            flag = "PEGASUS_TOPOLOGY",
            enabled = on,
            "pegasus-core: CPU topology placement switch"
        );
        on
    })
}

/// Parses `PEGASUS_RAGE_EXTRA_WORKERS` (`0`/`off` = stock, `auto`/`on` = Tray 11 topology formula,
/// `+N`/`-N`/`N` = relative delta, `P0:P1` = explicit Pool 0 & Pool 1 counts).
pub fn parse_rage_worker_override(raw: Option<&OsStr>) -> RageWorkerOverride {
    let Some(tok) = raw
        .and_then(OsStr::to_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return RageWorkerOverride::Stock;
    };
    if tok == "0"
        || tok.eq_ignore_ascii_case("off")
        || tok.eq_ignore_ascii_case("false")
        || tok.eq_ignore_ascii_case("stock")
    {
        return RageWorkerOverride::Stock;
    }
    if tok.eq_ignore_ascii_case("auto")
        || tok.eq_ignore_ascii_case("on")
        || tok.eq_ignore_ascii_case("true")
    {
        return RageWorkerOverride::Auto;
    }
    if let Some((a, b)) = tok.split_once(':')
        && let (Ok(p0), Ok(p1)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>())
    {
        return RageWorkerOverride::Explicit {
            pool0: p0.clamp(MIN_RAGE_POOL_WORKERS, MAX_RAGE_POOL_WORKERS),
            pool1: p1.clamp(MIN_RAGE_POOL_WORKERS, MAX_RAGE_POOL_WORKERS),
        };
    }
    if let Ok(delta) = tok.parse::<i32>() {
        return if delta == 0 {
            RageWorkerOverride::Stock
        } else {
            RageWorkerOverride::Delta(delta)
        };
    }
    RageWorkerOverride::Stock
}

/// Computes safe RAGE `sysDependencyScheduler` Pool 0..3 worker counts from `topo`,
/// `subrender_workers` (typically `8..=12`), and `mode` using the verified Tray 11 formula.
///
/// Tray 11 §3.3 formula (preserving the stock `8:5` ratio between Pool 0 and Pool 1 while
/// keeping Pool 2 = 1 and Pool 3 = 1 fixed):
/// - `budget = max(2, L - 2 - subrender_workers)`
/// - `pool0 = clamp(round(budget * 8 / 13), 1, budget - 1)`
/// - `pool1 = clamp(budget - pool0, 1, budget - 1)`
pub fn compute_rage_worker_plan(
    topo: &CpuTopology,
    subrender_workers: u32,
    mode: RageWorkerOverride,
) -> RageWorkerPlan {
    let logical = topo.logical_cpus.max(4);
    let (pool0, pool1) = match mode {
        RageWorkerOverride::Stock => (STOCK_RAGE_POOL0_WORKERS, STOCK_RAGE_POOL1_WORKERS),
        RageWorkerOverride::Auto => {
            const FIXED_POOLS: u32 = 2; // Pool 2 + Pool 3 strictly 1 each.
            let budget = logical
                .saturating_sub(FIXED_POOLS + subrender_workers)
                .max(2);
            let max_one = budget.saturating_sub(1).max(1);
            let p0 = ((budget * 8 + 6) / 13)
                .clamp(MIN_RAGE_POOL_WORKERS, max_one.min(MAX_RAGE_POOL_WORKERS));
            let p1 = budget
                .saturating_sub(p0)
                .clamp(MIN_RAGE_POOL_WORKERS, MAX_RAGE_POOL_WORKERS);
            (p0, p1)
        }
        RageWorkerOverride::Delta(delta) => {
            let p0 = (STOCK_RAGE_POOL0_WORKERS as i32 + delta)
                .clamp(MIN_RAGE_POOL_WORKERS as i32, MAX_RAGE_POOL_WORKERS as i32)
                as u32;
            let p1 = (STOCK_RAGE_POOL1_WORKERS as i32 + delta / 2)
                .clamp(MIN_RAGE_POOL_WORKERS as i32, MAX_RAGE_POOL_WORKERS as i32)
                as u32;
            (p0, p1)
        }
        RageWorkerOverride::Explicit { pool0, pool1 } => (
            pool0.clamp(MIN_RAGE_POOL_WORKERS, MAX_RAGE_POOL_WORKERS),
            pool1.clamp(MIN_RAGE_POOL_WORKERS, MAX_RAGE_POOL_WORKERS),
        ),
    };
    RageWorkerPlan {
        pool0,
        pool1,
        pool2: 1,
        pool3: 1,
        subrender_assumed: subrender_workers,
        logical_cpus: logical,
    }
}

/// Returns the active process [`RageWorkerPlan`] from host topology and `PEGASUS_RAGE_EXTRA_WORKERS`.
pub fn recommended_rage_worker_plan(subrender_workers: u32) -> RageWorkerPlan {
    let mode =
        parse_rage_worker_override(crate::env::var_os("PEGASUS_RAGE_EXTRA_WORKERS").as_deref());
    compute_rage_worker_plan(host(), subrender_workers, mode)
}

#[cfg(windows)]
mod win32 {
    use super::*;

    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

    #[repr(C)]
    struct ProcessorNumber {
        group: u16,
        number: u8,
        reserved: u8,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship_type: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
        fn GetLastError() -> u32;
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn GetCurrentThread() -> *mut core::ffi::c_void;
        fn GetProcessAffinityMask(
            h_process: *mut core::ffi::c_void,
            lp_process_affinity_mask: *mut usize,
            lp_system_affinity_mask: *mut usize,
        ) -> i32;
        fn SetThreadAffinityMask(
            h_thread: *mut core::ffi::c_void,
            dw_thread_affinity_mask: usize,
        ) -> usize;
        fn SetThreadIdealProcessorEx(
            h_thread: *mut core::ffi::c_void,
            lp_ideal_processor: *const ProcessorNumber,
            lp_previous_ideal_processor: *mut ProcessorNumber,
        ) -> i32;
    }

    fn query_relation(rel: u32) -> Option<Vec<u8>> {
        let mut needed: u32 = 0;
        // SAFETY: first call probes required byte length with null buffer.
        let ok =
            unsafe { GetLogicalProcessorInformationEx(rel, core::ptr::null_mut(), &mut needed) };
        if ok != 0 {
            return None;
        }
        // SAFETY: reads thread-local Win32 last error immediately after probe.
        if unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER
            || needed == 0
            || needed > (4 << 20)
        {
            return None;
        }
        let mut buf = vec![0u8; needed as usize];
        // SAFETY: `buf` is valid writable memory of length `needed`.
        let ok2 = unsafe { GetLogicalProcessorInformationEx(rel, buf.as_mut_ptr(), &mut needed) };
        if ok2 == 0 {
            return None;
        }
        buf.truncate(needed as usize);
        Some(buf)
    }

    fn query_process_mask() -> u64 {
        let mut proc_mask: usize = 0;
        let mut sys_mask: usize = 0;
        // SAFETY: valid process pseudo-handle and stack output pointers.
        let ok =
            unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut proc_mask, &mut sys_mask) };
        if ok != 0 && proc_mask != 0 {
            proc_mask as u64
        } else {
            let n = std::thread::available_parallelism()
                .map(|v| v.get() as u32)
                .unwrap_or(8)
                .clamp(1, 64);
            if n == 64 { u64::MAX } else { (1u64 << n) - 1 }
        }
    }

    pub(super) fn detect_host_topology() -> CpuTopology {
        let proc_mask = query_process_mask();
        let Some(core_bytes) = query_relation(REL_PROCESSOR_CORE) else {
            return CpuTopology::fallback(proc_mask.count_ones().max(1));
        };
        let Some(raw_cores) = parse_core_records(&core_bytes) else {
            return CpuTopology::fallback(proc_mask.count_ones().max(1));
        };
        let raw_l3 = query_relation(REL_CACHE)
            .map(|b| parse_l3_records(&b))
            .unwrap_or_default();
        CpuTopology::from_raw(&raw_cores, &raw_l3, proc_mask)
    }

    pub(super) fn apply_assignment(assign: RoleAssignment) -> AppliedPlacement {
        if assign.affinity_mask == 0 && assign.ideal_cpu.is_none() {
            return AppliedPlacement::Skipped;
        }
        // SAFETY: pseudo-handle to current thread.
        let thread = unsafe { GetCurrentThread() };
        let mut applied_mask = 0u64;
        if assign.affinity_mask != 0 {
            // SAFETY: valid thread handle and non-zero subset of process affinity mask.
            let prev = unsafe { SetThreadAffinityMask(thread, assign.affinity_mask as usize) };
            if prev != 0 {
                applied_mask = assign.affinity_mask;
            }
        }
        let mut applied_ideal = None;
        if let Some(cpu) = assign.ideal_cpu {
            let wanted = ProcessorNumber {
                group: 0,
                number: cpu,
                reserved: 0,
            };
            // SAFETY: valid stack `ProcessorNumber` and thread handle.
            let ok = unsafe { SetThreadIdealProcessorEx(thread, &wanted, core::ptr::null_mut()) };
            if ok != 0 {
                applied_ideal = Some(cpu);
            }
        }
        if applied_mask == 0 && applied_ideal.is_none() {
            AppliedPlacement::Skipped
        } else {
            AppliedPlacement::Applied {
                affinity_mask: applied_mask,
                ideal_cpu: applied_ideal,
            }
        }
    }
}

#[cfg(not(windows))]
mod win32 {
    use super::*;

    pub(super) fn detect_host_topology() -> CpuTopology {
        let n = std::thread::available_parallelism()
            .map(|v| v.get() as u32)
            .unwrap_or(8);
        CpuTopology::fallback(n)
    }

    pub(super) fn apply_assignment(_assign: RoleAssignment) -> AppliedPlacement {
        AppliedPlacement::Disabled
    }
}

/// Returns the cached host [`CpuTopology`] (probed once via `GetLogicalProcessorInformationEx`).
pub fn host() -> &'static CpuTopology {
    static HOST: OnceLock<CpuTopology> = OnceLock::new();
    HOST.get_or_init(|| {
        let topo = win32::detect_host_topology();
        tracing::info!(
            kind = ?topo.kind,
            physical_cores = topo.physical_cores,
            logical_cpus = topo.logical_cpus,
            l3_domains = topo.l3_domains.len(),
            preferred_cores = topo.preferred_cores.len(),
            secondary_cores = topo.secondary_cores.len(),
            preferred_l3_mib = topo.preferred_l3_bytes >> 20,
            preferred_mask = format_args!("{:#x}", topo.preferred_mask),
            secondary_mask = format_args!("{:#x}", topo.secondary_mask),
            "pegasus-core: host CPU topology analyzed"
        );
        topo
    })
}

/// Returns the cached host [`PlacementPlan`].
pub fn plan() -> &'static PlacementPlan {
    static PLAN: OnceLock<PlacementPlan> = OnceLock::new();
    PLAN.get_or_init(|| PlacementPlan::build(host()))
}

/// Applies the role-specific CPU topology placement to the calling thread.
/// Respects `PEGASUS_TOPOLOGY=0` and degrades gracefully on Wine/Proton or non-Windows hosts.
pub fn apply_current_thread(role: ThreadRole) -> AppliedPlacement {
    if !enabled() {
        return AppliedPlacement::Disabled;
    }
    let assign = plan().assignment_for(role);
    let outcome = win32::apply_assignment(assign);
    tracing::debug!(
        ?role,
        ?outcome,
        physical_core = assign.physical_core,
        "pegasus-core: applied thread topology placement"
    );
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    fn smt_cores(count: usize, start_cpu: usize, eff: u8) -> Vec<RawCoreSpec> {
        (0..count)
            .map(|i| {
                let c0 = start_cpu + i * 2;
                RawCoreSpec {
                    efficiency_class: eff,
                    logical_mask: (1u64 << c0) | (1u64 << (c0 + 1)),
                    group: 0,
                }
            })
            .collect()
    }

    fn non_smt_cores(count: usize, start_cpu: usize, eff: u8) -> Vec<RawCoreSpec> {
        (0..count)
            .map(|i| RawCoreSpec {
                efficiency_class: eff,
                logical_mask: 1u64 << (start_cpu + i),
                group: 0,
            })
            .collect()
    }

    fn mask_range(start: usize, count: usize) -> u64 {
        let mut m = 0u64;
        for cpu in start..start + count {
            m |= 1u64 << cpu;
        }
        m
    }

    #[test]
    fn topology_7800x3d_8c16t_places_critical_threads_on_distinct_physical_cores() {
        // Ryzen 7 7800X3D: 8C/16T, single 96 MiB V-Cache CCD, uniform EfficiencyClass=0.
        let cores = smt_cores(8, 0, 0);
        let l3 = [RawL3Spec {
            size_bytes: 96 << 20,
            logical_mask: mask_range(0, 16),
            group: 0,
        }];
        let topo = CpuTopology::from_synthetic(&cores, &l3);
        assert_eq!(topo.kind, TopologyKind::UniformSingleCluster);
        assert_eq!(topo.physical_cores, 8);
        assert_eq!(topo.logical_cpus, 16);
        assert_eq!(topo.preferred_cores.len(), 8);
        assert_eq!(topo.secondary_cores.len(), 0);
        assert_eq!(topo.preferred_l3_bytes, 96 << 20);

        let plan = PlacementPlan::build(&topo);
        let main = plan.assignment_for(ThreadRole::TitleMain);
        let submit = plan.assignment_for(ThreadRole::PegasusSubmit);
        let pacer = plan.assignment_for(ThreadRole::FramePacer);
        let sub0 = plan.assignment_for(ThreadRole::RageSubrender(0));
        let sub1 = plan.assignment_for(ThreadRole::RageSubrender(1));
        let bg = plan.assignment_for(ThreadRole::Background);

        // Distinct physical cores (no SMT collision between title-main, submit, pacer, subrender!).
        assert_eq!(main.physical_core, Some(0));
        assert_eq!(submit.physical_core, Some(1));
        assert_eq!(pacer.physical_core, Some(2));
        assert_eq!(sub0.physical_core, Some(3));
        assert_eq!(sub1.physical_core, Some(4));

        // PegasusSubmit gets core 1 ideal hint without single-CPU hard pinning
        // (hard-pinning `1 << 2` serialized graphics + compute FifoWorkers onto 1 CPU!).
        assert_eq!(submit.affinity_mask, 0);
        assert_ne!(submit.affinity_mask.count_ones(), 1);
        assert_eq!(submit.ideal_cpu, Some(2));

        // Background steered off physical cores 0 and 1 (CPUs 0..=3 excluded).
        assert_eq!(bg.affinity_mask & mask_range(0, 4), 0);
        assert_eq!(bg.affinity_mask, mask_range(4, 12));
    }

    #[test]
    fn topology_7950x3d_dual_ccd_asymmetric_l3_isolates_vcache_ccd0_and_steers_bg_to_ccd1() {
        // Ryzen 9 7950X3D: CCD0 = 8C/16T w/ 96 MiB V-Cache, CCD1 = 8C/16T w/ 32 MiB L3.
        let cores = smt_cores(16, 0, 0);
        let ccd0_mask = mask_range(0, 16);
        let ccd1_mask = mask_range(16, 16);
        let l3 = [
            RawL3Spec {
                size_bytes: 96 << 20,
                logical_mask: ccd0_mask,
                group: 0,
            },
            RawL3Spec {
                size_bytes: 32 << 20,
                logical_mask: ccd1_mask,
                group: 0,
            },
        ];
        let topo = CpuTopology::from_synthetic(&cores, &l3);
        assert_eq!(topo.kind, TopologyKind::AsymmetricMultiCcd);
        assert_eq!(topo.preferred_mask, ccd0_mask);
        assert_eq!(topo.secondary_mask, ccd1_mask);
        assert_eq!(topo.preferred_l3_bytes, 96 << 20);

        let plan = PlacementPlan::build(&topo);
        let main = plan.assignment_for(ThreadRole::TitleMain);
        let submit = plan.assignment_for(ThreadRole::PegasusSubmit);
        let sub0 = plan.assignment_for(ThreadRole::RageSubrender(0));
        let bg = plan.assignment_for(ThreadRole::Background);

        // Every latency-critical frame role confined strictly inside V-Cache CCD0
        // (and NEVER single-CPU 1-bit pinned so multi-queue FifoWorkers run concurrently!).
        assert_eq!(main.affinity_mask, ccd0_mask);
        assert_eq!(submit.affinity_mask, ccd0_mask);
        assert_ne!(submit.affinity_mask.count_ones(), 1);
        assert_eq!(sub0.affinity_mask, ccd0_mask);
        assert_ne!(main.physical_core, submit.physical_core);
        assert_ne!(submit.physical_core, sub0.physical_core);
        // Background strictly confined to CCD1!
        assert_eq!(bg.affinity_mask, ccd1_mask);
        assert_eq!(bg.affinity_mask & ccd0_mask, 0);

        // Reversed ACPI order (32 MiB CCD0 + 96 MiB CCD1) MUST still pick the 96 MiB V-Cache CCD!
        let l3_reversed = [
            RawL3Spec {
                size_bytes: 32 << 20,
                logical_mask: ccd0_mask,
                group: 0,
            },
            RawL3Spec {
                size_bytes: 96 << 20,
                logical_mask: ccd1_mask,
                group: 0,
            },
        ];
        let topo_rev = CpuTopology::from_synthetic(&cores, &l3_reversed);
        assert_eq!(topo_rev.preferred_mask, ccd1_mask);
        assert_eq!(topo_rev.secondary_mask, ccd0_mask);
        let plan_rev = PlacementPlan::build(&topo_rev);
        assert_eq!(
            plan_rev.assignment_for(ThreadRole::TitleMain).affinity_mask,
            ccd1_mask
        );
        assert_eq!(
            plan_rev
                .assignment_for(ThreadRole::Background)
                .affinity_mask,
            ccd0_mask
        );
    }

    #[test]
    fn topology_i9_14900k_8p16e_pins_frame_work_to_p_cores_and_bg_to_e_cores() {
        // Intel Core i9-14900K: 8 P-cores (16T, EfficiencyClass=1) + 16 E-cores (16T, EfficiencyClass=0).
        let mut cores = smt_cores(8, 0, 1);
        cores.extend(non_smt_cores(16, 16, 0));
        let p_mask = mask_range(0, 16);
        let e_mask = mask_range(16, 16);
        let l3 = [RawL3Spec {
            size_bytes: 36 << 20,
            logical_mask: p_mask | e_mask,
            group: 0,
        }];
        let topo = CpuTopology::from_synthetic(&cores, &l3);
        assert_eq!(topo.kind, TopologyKind::HybridPerformanceEfficiency);
        assert_eq!(topo.preferred_cores.len(), 8);
        assert_eq!(topo.secondary_cores.len(), 16);
        assert_eq!(topo.preferred_mask, p_mask);
        assert_eq!(topo.secondary_mask, e_mask);

        let plan = PlacementPlan::build(&topo);
        assert_eq!(
            plan.assignment_for(ThreadRole::TitleMain).affinity_mask,
            p_mask
        );
        assert_eq!(
            plan.assignment_for(ThreadRole::PegasusSubmit).affinity_mask,
            p_mask
        );
        assert_ne!(
            plan.assignment_for(ThreadRole::PegasusSubmit)
                .affinity_mask
                .count_ones(),
            1
        );
        assert_eq!(
            plan.assignment_for(ThreadRole::RageSubrender(0))
                .affinity_mask,
            p_mask
        );
        assert_eq!(
            plan.assignment_for(ThreadRole::Background).affinity_mask,
            e_mask
        );
        assert_eq!(
            plan.assignment_for(ThreadRole::TitleMain).physical_core,
            Some(0)
        );
        assert_eq!(
            plan.assignment_for(ThreadRole::PegasusSubmit).physical_core,
            Some(1)
        );
    }

    #[test]
    fn topology_non_ht_hybrid_225f_265k_285k_unlocks_frame_affinity_with_p_core_first_hints() {
        // 1. Core Ultra 5 225F (6P at 0-1, 6-9 + 4E at 2-5 = 10C/10T, zero HT).
        let mut cores_225f: Vec<RawCoreSpec> = [0usize, 1, 6, 7, 8, 9]
            .into_iter()
            .map(|cpu| RawCoreSpec {
                efficiency_class: 1,
                logical_mask: 1u64 << cpu,
                group: 0,
            })
            .collect();
        cores_225f.extend(non_smt_cores(4, 2, 0));
        let topo_225f = CpuTopology::from_synthetic(
            &cores_225f,
            &[RawL3Spec {
                size_bytes: 20 << 20,
                logical_mask: mask_range(0, 10),
                group: 0,
            }],
        );
        assert_eq!(topo_225f.kind, TopologyKind::HybridPerformanceEfficiency);
        assert_eq!(topo_225f.preferred_mask, 0x03C3);
        assert_eq!(topo_225f.secondary_mask, 0x003C);
        let plan_225f = PlacementPlan::build(&topo_225f);
        // Frame roles MUST stay unlocked (`affinity_mask = 0`) so overflow runs on E-cores!
        assert_eq!(
            plan_225f
                .assignment_for(ThreadRole::TitleMain)
                .affinity_mask,
            0
        );
        assert_eq!(
            plan_225f
                .assignment_for(ThreadRole::PegasusSubmit)
                .affinity_mask,
            0
        );
        assert_eq!(
            plan_225f
                .assignment_for(ThreadRole::FramePacer)
                .affinity_mask,
            0
        );
        assert_eq!(
            plan_225f
                .assignment_for(ThreadRole::RageSubrender(0))
                .affinity_mask,
            0
        );
        assert_eq!(
            plan_225f
                .assignment_for(ThreadRole::ReplayWorker(0))
                .affinity_mask,
            0
        );
        // Ideal hints still anchor TitleMain/Submit/Pacer/Subrender on P-cores first!
        assert_eq!(
            plan_225f.assignment_for(ThreadRole::TitleMain).ideal_cpu,
            Some(0)
        );
        assert_eq!(
            plan_225f
                .assignment_for(ThreadRole::PegasusSubmit)
                .ideal_cpu,
            Some(1)
        );
        assert_eq!(
            plan_225f.assignment_for(ThreadRole::FramePacer).ideal_cpu,
            Some(6)
        );
        assert_eq!(
            plan_225f
                .assignment_for(ThreadRole::RageSubrender(0))
                .ideal_cpu,
            Some(7)
        );
        assert_eq!(
            plan_225f
                .assignment_for(ThreadRole::RageSubrender(1))
                .ideal_cpu,
            Some(8)
        );
        assert_eq!(
            plan_225f
                .assignment_for(ThreadRole::RageSubrender(2))
                .ideal_cpu,
            Some(9)
        );
        assert_eq!(
            plan_225f
                .assignment_for(ThreadRole::RageSubrender(3))
                .ideal_cpu,
            Some(6)
        );
        // Overflow subrender hints land on E-cores 2..5 instead of colliding on P-core 0/1.
        assert_eq!(
            plan_225f
                .assignment_for(ThreadRole::RageSubrender(4))
                .ideal_cpu,
            Some(2)
        );
        // Background stays on E-cores.
        assert_eq!(
            plan_225f
                .assignment_for(ThreadRole::Background)
                .affinity_mask,
            0x003C
        );

        // 2. Core Ultra 7 265K (8P+12E = 20C/20T) & Core Ultra 9 285K (8P+16E = 24C/24T).
        for (e_cnt, l3_mib) in [(12usize, 30u32), (16usize, 36u32)] {
            let mut cores = non_smt_cores(8, 0, 1);
            cores.extend(non_smt_cores(e_cnt, 8, 0));
            let total = 8 + e_cnt;
            let topo = CpuTopology::from_synthetic(
                &cores,
                &[RawL3Spec {
                    size_bytes: l3_mib << 20,
                    logical_mask: mask_range(0, total),
                    group: 0,
                }],
            );
            let plan = PlacementPlan::build(&topo);
            assert_eq!(plan.assignment_for(ThreadRole::TitleMain).affinity_mask, 0);
            assert_eq!(
                plan.assignment_for(ThreadRole::RageSubrender(0))
                    .affinity_mask,
                0
            );
            assert_eq!(
                plan.assignment_for(ThreadRole::TitleMain).ideal_cpu,
                Some(0)
            );
            assert_eq!(
                plan.assignment_for(ThreadRole::PegasusSubmit).ideal_cpu,
                Some(1)
            );
            assert_eq!(
                plan.assignment_for(ThreadRole::Background).affinity_mask,
                mask_range(8, e_cnt)
            );
        }
    }

    #[test]
    fn topology_6c12t_and_4c8t_preserve_distinct_cores_and_safe_background_headroom() {
        // 6C/12T
        let topo6 = CpuTopology::from_synthetic(
            &smt_cores(6, 0, 0),
            &[RawL3Spec {
                size_bytes: 32 << 20,
                logical_mask: mask_range(0, 12),
                group: 0,
            }],
        );
        let plan6 = PlacementPlan::build(&topo6);
        assert_eq!(plan6.title_main.physical_core, Some(0));
        assert_eq!(plan6.pegasus_submit.physical_core, Some(1));
        assert_eq!(plan6.frame_pacer.physical_core, Some(2));
        assert_eq!(plan6.background.affinity_mask, mask_range(4, 8));

        // 4C/8T
        let topo4 = CpuTopology::from_synthetic(
            &smt_cores(4, 0, 0),
            &[RawL3Spec {
                size_bytes: 16 << 20,
                logical_mask: mask_range(0, 8),
                group: 0,
            }],
        );
        let plan4 = PlacementPlan::build(&topo4);
        assert_eq!(plan4.title_main.physical_core, Some(0));
        assert_eq!(plan4.pegasus_submit.physical_core, Some(1));
        assert_eq!(plan4.frame_pacer.physical_core, Some(2));
        // On 4C, background avoids core 0 (TitleMain) while keeping cores 1..3 (6 threads).
        assert_eq!(plan4.background.affinity_mask, mask_range(2, 6));
    }

    #[test]
    fn tray11_rage_worker_formula_matches_verified_multi_hardware_table() {
        let make = |logical: u32| CpuTopology::fallback(logical);
        // 6C/12T (P=8): budget=2 -> 1+1+1+1 = 4 job workers (total 12 = 1.00x)
        let w6 = compute_rage_worker_plan(&make(12), 8, RageWorkerOverride::Auto);
        assert_eq!((w6.pool0, w6.pool1, w6.pool2, w6.pool3), (1, 1, 1, 1));
        assert_eq!(w6.total_job_workers(), 4);

        // 8C/16T 7800X3D (P=8): budget=6 -> 4+2+1+1 = 8 job workers (total 16 = 1.00x)
        let w8 = compute_rage_worker_plan(&make(16), 8, RageWorkerOverride::Auto);
        assert_eq!((w8.pool0, w8.pool1, w8.pool2, w8.pool3), (4, 2, 1, 1));
        assert_eq!(w8.total_job_workers(), 8);

        // 12C/24T (P=10): budget=12 -> 7+5+1+1 = 14 job workers (total 24 = 1.00x)
        let w12 = compute_rage_worker_plan(&make(24), 10, RageWorkerOverride::Auto);
        assert_eq!((w12.pool0, w12.pool1, w12.pool2, w12.pool3), (7, 5, 1, 1));
        assert_eq!(w12.total_job_workers(), 14);

        // 16C/32T dual-CCD (P=12): budget=18 -> 11+7+1+1 = 20 job workers (total 32 = 1.00x)
        let w16 = compute_rage_worker_plan(&make(32), 12, RageWorkerOverride::Auto);
        assert_eq!((w16.pool0, w16.pool1, w16.pool2, w16.pool3), (11, 7, 1, 1));
        assert_eq!(w16.total_job_workers(), 20);

        // Explicit & Delta parsing
        assert_eq!(parse_rage_worker_override(None), RageWorkerOverride::Stock);
        assert_eq!(
            parse_rage_worker_override(Some(OsStr::new("auto"))),
            RageWorkerOverride::Auto
        );
        assert_eq!(
            parse_rage_worker_override(Some(OsStr::new("10:6"))),
            RageWorkerOverride::Explicit {
                pool0: 10,
                pool1: 6
            }
        );
        assert_eq!(
            parse_rage_worker_override(Some(OsStr::new("+2"))),
            RageWorkerOverride::Delta(2)
        );
    }

    #[test]
    fn env_kill_switches_and_live_host_probe_work_cleanly() {
        assert!(parse_topology_enabled(None, None));
        assert!(parse_topology_enabled(Some(OsStr::new("1")), None));
        assert!(!parse_topology_enabled(Some(OsStr::new("0")), None));
        assert!(!parse_topology_enabled(Some(OsStr::new("off")), None));
        assert!(!parse_topology_enabled(None, Some(OsStr::new("free"))));

        // Live host probe on this machine must succeed cleanly without panicking.
        let h = host();
        assert!(h.physical_cores >= 1);
        assert!(h.logical_cpus >= h.physical_cores);
        let p = plan();
        let main = p.assignment_for(ThreadRole::TitleMain);
        let submit = p.assignment_for(ThreadRole::PegasusSubmit);
        let pacer = p.assignment_for(ThreadRole::FramePacer);
        let bg = p.assignment_for(ThreadRole::Background);
        eprintln!(
            "LIVE HOST TOPOLOGY: kind={:?} phys={} logical={} l3={}MiB pref_mask=0x{:x} sec_mask=0x{:x} | TitleMain=core {:?} mask=0x{:x} ideal={:?} | PegasusSubmit=core {:?} mask=0x{:x} ideal={:?} | FramePacer=core {:?} mask=0x{:x} | Background=mask=0x{:x}",
            h.kind,
            h.physical_cores,
            h.logical_cpus,
            h.preferred_l3_bytes >> 20,
            h.preferred_mask,
            h.secondary_mask,
            main.physical_core,
            main.affinity_mask,
            main.ideal_cpu,
            submit.physical_core,
            submit.affinity_mask,
            submit.ideal_cpu,
            pacer.physical_core,
            pacer.affinity_mask,
            bg.affinity_mask
        );
        if h.preferred_cores.len() >= 2 {
            assert_ne!(
                main.physical_core, submit.physical_core,
                "live host must separate TitleMain and PegasusSubmit onto distinct physical cores"
            );
        }
    }
}
