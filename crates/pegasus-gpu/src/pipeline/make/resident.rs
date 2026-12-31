//! Which built pipelines stay alive, and the Windows commit guard on that.
//!
//! By default a graphics pipeline built before any draw needed it is only
//! wanted for its blob on disk and is dropped right after. Kept alive,
//! every one of ~95,000 held its own copy of driver code and SPIR-V (11.7 GB
//! resident in one run) for the few thousand a session draws with. Kept:
//! compute pipelines (the title creates them all before its world), quad
//! mask variants, pipelines earlier runs drew with (`drawn-pipelines.txt`),
//! and everything when `PEGASUS_KEEP_GRAPHICS_PIPELINES=1` asks for it.
//! Retention of drawn pipelines and quad variants pauses for the rest of
//! the run once the system's commit headroom drops under 4 GiB, so PCs
//! with 16-32 GiB cannot run out of commit.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::super::host::HostPipeline;

/// Commit headroom under which startup warns when everything is kept: the
/// resident run reached about 65 GiB of private commit.
const STARTUP_WARNING: u64 = 64 << 30;
/// Headroom under which a running resident session warns.
const RUNNING_WARNING: u64 = 8 << 30;
/// Headroom under which drawn-pipeline and quad-variant retention pauses (`1 GiB` minimum).
pub(super) const DRAWN_FLOOR: u64 = 1 << 30;
/// Kept pipelines between two looks at the commit headroom.
pub(super) const LOOK_EVERY: u64 = 64;
const LOOK_PERIOD: Duration = Duration::from_secs(30);

static KEEP_ALL: OnceLock<bool> = OnceLock::new();
static PAUSED: AtomicBool = AtomicBool::new(false);
static PAUSE_SAID: AtomicBool = AtomicBool::new(false);

/// Sets, once and before any pipeline is built, whether every graphics
/// pipeline stays resident.
pub fn keep_pso_resident(keep_all: bool) {
    if KEEP_ALL.set(keep_all).is_err() {
        return;
    }
    tracing::info!(
        keep_graphics_pipelines = keep_all,
        "pipelines: graphics residency chosen"
    );
    if !keep_all {
        return;
    }
    match Commit::read() {
        Some(commit) => commit.say(STARTUP_WARNING, "startup"),
        None => tracing::warn!("resident graphics pipelines: the system commit could not be read"),
    }
}

pub(super) fn keep_all_graphics() -> bool {
    KEEP_ALL.get() == Some(&true)
}

/// The system's committed bytes and its commit limit.
pub(super) struct Commit {
    pub(super) committed: u64,
    pub(super) ceiling: u64,
}

impl From<crate::host::CommitStatus> for Commit {
    fn from(c: crate::host::CommitStatus) -> Self {
        Commit {
            committed: c.committed,
            ceiling: c.limit,
        }
    }
}

impl Commit {
    fn read() -> Option<Commit> {
        crate::host::commit_status().map(Commit::from)
    }

    pub(super) fn spare(&self) -> u64 {
        self.ceiling.saturating_sub(self.committed)
    }

    fn say(&self, warn_under: u64, phase: &str) {
        let (used_mib, limit_mib, spare_mib) =
            (self.committed >> 20, self.ceiling >> 20, self.spare() >> 20);
        if self.spare() >= warn_under {
            tracing::info!(
                phase,
                used_mib,
                limit_mib,
                spare_mib,
                "resident graphics pipelines: system commit"
            );
            return;
        }
        tracing::warn!(
            phase,
            used_mib,
            limit_mib,
            spare_mib,
            warn_under_mib = warn_under >> 20,
            "resident graphics pipelines: little commit headroom left; close other programs, check the page file, \
             or turn retention off and restart"
        );
    }
}

/// Proportional commit floor for drawn-pipeline retention aligned with the unified
/// `resident::commit_downgrade_floor`: `1 GiB` on 16–32 GB RAM, `1.25 GiB` on 48–64+ GB.
pub(super) fn drawn_floor_for(total_phys_bytes: Option<u64>) -> u64 {
    let dynamic = total_phys_bytes.map_or(DRAWN_FLOOR, crate::resident::commit_downgrade_floor);
    dynamic.max(DRAWN_FLOOR)
}

/// Whether `spare` commit bytes are under the minimum retention floor (`DRAWN_FLOOR`).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn under_floor(spare: u64) -> bool {
    spare < DRAWN_FLOOR
}

/// Abundant physical RAM threshold (`3 GiB`): above this, transient Windows pagefile-growth
/// commit dips (`256..1024 MiB`) do not trip pipeline-retention pause.
const ABUNDANT_PHYS_RAM: u64 = 3 << 30;
/// Hard commit ceiling floor (`256 MiB`) that still pauses retention even with abundant RAM.
const HARD_COMMIT_FLOOR: u64 = 256 << 20;
/// Recovery hysteresis (`512 MiB`) above the pause threshold before retention resumes.
const RESUME_HYSTERESIS: u64 = 512 << 20;

/// Pure pause/resume policy for drawn-pipeline and quad-variant retention.
///
/// Prevents a single `< 1s` transient Windows pagefile-growth commit dip (while `>= 3 GiB`
/// physical RAM is free) from permanently disabling pipeline retention for the entire session,
/// and automatically resumes retention with `512 MiB` hysteresis once commit headroom recovers.
pub(super) const fn should_pause_retention(
    spare: u64,
    avail_phys: Option<u64>,
    floor: u64,
    was_paused: bool,
) -> bool {
    let ram_abundant = matches!(avail_phys, Some(a) if a >= ABUNDANT_PHYS_RAM);
    let effective_floor = if ram_abundant {
        HARD_COMMIT_FLOOR
    } else {
        floor
    };
    if was_paused {
        let resume_at = effective_floor.saturating_add(RESUME_HYSTERESIS);
        spare < resume_at
    } else {
        spare < effective_floor
    }
}

/// Looks at live commit headroom and free physical RAM, pausing or resuming drawn-pipeline
/// retention with hysteresis so transient pagefile expansions never permanently disable it.
pub(super) fn recheck() {
    let Some(commit) = Commit::read() else { return };
    let floor = drawn_floor_for(crate::host::total_physical_ram());
    let avail_phys = crate::host::available_physical_ram();
    let was_paused = PAUSED.load(Ordering::Relaxed);
    let next_paused = should_pause_retention(commit.spare(), avail_phys, floor, was_paused);
    if next_paused != was_paused {
        PAUSED.store(next_paused, Ordering::Relaxed);
        if next_paused {
            if !PAUSE_SAID.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    used_mib = commit.committed >> 20,
                    limit_mib = commit.ceiling >> 20,
                    spare_mib = commit.spare() >> 20,
                    avail_phys_mib = avail_phys.unwrap_or(0) >> 20,
                    floor_mib = floor >> 20,
                    "pipelines: commit headroom under retention floor; pausing drawn pipeline and quad mask variant retention until headroom recovers"
                );
            }
        } else {
            PAUSE_SAID.store(false, Ordering::Relaxed);
            tracing::info!(
                used_mib = commit.committed >> 20,
                limit_mib = commit.ceiling >> 20,
                spare_mib = commit.spare() >> 20,
                avail_phys_mib = avail_phys.unwrap_or(0) >> 20,
                "pipelines: commit headroom recovered; resuming drawn pipeline and quad mask variant retention"
            );
        }
    }
    // Trim the commit-budgeted graphics/mesh PSO LRU whenever commit headroom tightens.
    lru_trim_to(live_lru_capacity(Some(commit.spare()), next_paused));
}

pub(super) fn paused() -> bool {
    PAUSED.load(Ordering::Relaxed)
}

/// Drawn-pipeline retention: asked for (default on) and not a preload run.
pub(super) fn drawn_retention() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_KEEP_DRAWN_PIPELINES").ok();
        !super::settings::preload_run() && super::settings::drawn_retention_wanted(raw.as_deref())
    })
}

/// Whether a quad mask variant stays resident: a variant, while retention
/// is not paused.
pub(super) fn keeps_variant(is_variant: bool, paused: bool) -> bool {
    is_variant && !paused
}

/// Whether the pipeline with `key` was drawn with in an earlier run and is
/// to be kept.
pub(super) fn keeps_drawn(pipeline_key: &str) -> bool {
    static DRAWN_KEYS: OnceLock<HashSet<String>> = OnceLock::new();
    if !drawn_retention() || paused() {
        return false;
    }
    let keys = DRAWN_KEYS.get_or_init(|| {
            recheck();
            let earlier = super::super::created::drawn();
            tracing::info!(
                count = earlier.len(),
                "pipelines: those drawn with in earlier runs stay resident (PEGASUS_KEEP_DRAWN_PIPELINES=0 turns it off)"
            );
            earlier
        });
    keys.contains(pipeline_key)
}

/// The progress thread's periodic look at the commit headroom.
pub(super) struct Watch {
    looked: Instant,
    warned: bool,
}

impl Watch {
    pub(super) fn start() -> Self {
        Watch {
            looked: Instant::now(),
            warned: false,
        }
    }

    pub(super) fn tick(&mut self) {
        let keep_all = keep_all_graphics();
        if !(keep_all || drawn_retention()) || self.looked.elapsed() < LOOK_PERIOD {
            return;
        }
        self.looked = Instant::now();
        let Some(commit) = Commit::read() else { return };
        if keep_all {
            let low = commit.spare() < RUNNING_WARNING;
            if low && !self.warned {
                commit.say(RUNNING_WARNING, "running");
            }
            self.warned = low;
        }
        if drawn_retention() {
            recheck();
        } else {
            lru_trim_to(live_lru_capacity(Some(commit.spare()), paused()));
        }
    }
}

// -----------------------------------------------------------------------------
// Commit-Budgeted Resident Graphics/Mesh PSO LRU
// -----------------------------------------------------------------------------

const LRU_HARD_MAX: usize = 16_384;

/// Pure multi-hardware capacity curve for the commit-budgeted resident graphics/mesh PSO LRU:
/// - `0` when commit retention is paused or commit headroom `< 1 GiB` (immediately evicts LRU).
/// - `4,096..8,192` hot PSOs on `32+ GiB` RAM / `> 16 GiB` VRAM rigs with `>= 6..10 GiB` spare.
/// - Gracefully scales down to `512..2,048` on `16 GiB` RAM rigs and `512..1,024` on `8 GB`
///   (`AnvilSim 8 GB`) GPUs so commit and VRAM budgets stay safely bounded everywhere.
pub(super) fn lru_capacity_for(
    commit_spare: u64,
    total_phys: Option<u64>,
    vram_budget: Option<u64>,
    is_paused: bool,
    env_override: Option<usize>,
) -> usize {
    if is_paused || commit_spare < DRAWN_FLOOR {
        return 0;
    }
    if let Some(cap) = env_override {
        return cap.min(LRU_HARD_MAX);
    }
    let commit_tier = if commit_spare >= (10 << 30) {
        8_192
    } else if commit_spare >= (6 << 30) {
        4_096
    } else if commit_spare >= (4 << 30) {
        2_048
    } else if commit_spare >= (2 << 30) {
        1_024
    } else {
        512
    };
    let ram_cap = match total_phys {
        Some(ram) if ram <= (16 << 30) => {
            if commit_spare < (4 << 30) {
                1_024
            } else {
                2_048
            }
        }
        Some(ram) if ram <= (24 << 30) => 4_096,
        _ => 8_192,
    };
    let vram_cap = match vram_budget {
        Some(vram) if vram <= (8 << 30) => {
            if commit_spare < (4 << 30) {
                512
            } else {
                1_024
            }
        }
        Some(vram) if vram <= (12 << 30) => 2_048,
        Some(vram) if vram <= (16 << 30) => 4_096,
        _ => 8_192,
    };
    commit_tier.min(ram_cap).min(vram_cap)
}

fn lru_env_override() -> Option<usize> {
    static OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_PSO_LRU_CAP")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
    })
}

fn live_lru_capacity(commit_spare: Option<u64>, is_paused: bool) -> usize {
    if super::settings::preload_run() || keep_all_graphics() {
        return 0;
    }
    let Some(spare) = commit_spare.or_else(|| Commit::read().map(|c| c.spare())) else {
        return 0;
    };
    let total_phys = crate::host::total_physical_ram();
    let vram_budget = crate::host::host_if_made()
        .and_then(|h| h.video_memory().map(|[budget, ..]| budget))
        .map(|b| b.min(crate::cardmem::effective_vram_bytes()));
    lru_capacity_for(
        spare,
        total_phys,
        vram_budget,
        is_paused,
        lru_env_override(),
    )
}

/// Generic O(1)-amortized monotonic-stamp LRU cache returning evicted values so COM drops
/// always execute outside the cache mutex.
pub(super) struct PsoLruCache<V> {
    entries: HashMap<String, (u64, V)>,
    order: VecDeque<(u64, String)>,
    clock: u64,
}

impl<V> Default for PsoLruCache<V> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            clock: 0,
        }
    }
}

impl<V> PsoLruCache<V> {
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn insert(&mut self, key: String, value: V, cap: usize) -> Vec<V> {
        if cap == 0 {
            let mut evicted = self.trim_to(0);
            evicted.push(value);
            return evicted;
        }
        self.clock = self.clock.wrapping_add(1);
        let stamp = self.clock;
        let mut evicted = Vec::new();
        if let Some((_, old)) = self.entries.insert(key.clone(), (stamp, value)) {
            evicted.push(old);
        }
        self.order.push_back((stamp, key));
        if self.order.len() > self.entries.len().saturating_mul(4).max(1024) {
            self.compact_order();
        }
        evicted.extend(self.trim_to(cap));
        evicted
    }

    pub(super) fn take(&mut self, key: &str) -> Option<V> {
        self.entries.remove(key).map(|(_, v)| v)
    }

    pub(super) fn contains(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }

    pub(super) fn trim_to(&mut self, cap: usize) -> Vec<V> {
        if cap == 0 {
            self.order.clear();
            return self.entries.drain().map(|(_, (_, v))| v).collect();
        }
        let mut evicted = Vec::new();
        while self.entries.len() > cap {
            let Some((stamp, key)) = self.order.pop_front() else {
                break;
            };
            let is_live = self
                .entries
                .get(&key)
                .is_some_and(|(cur_stamp, _)| *cur_stamp == stamp);
            if is_live && let Some((_, val)) = self.entries.remove(&key) {
                evicted.push(val);
            }
        }
        evicted
    }

    fn compact_order(&mut self) {
        self.order.retain(|(stamp, key)| {
            self.entries
                .get(key)
                .is_some_and(|(cur_stamp, _)| *cur_stamp == *stamp)
        });
    }
}

pub(super) struct CachedHostPso {
    pub(super) pipeline: HostPipeline,
    pub(super) blob_bytes: u64,
}

static RESIDENT_LRU: LazyLock<Mutex<PsoLruCache<CachedHostPso>>> = LazyLock::new(Mutex::default);
static LRU_RESIDENT_BYTES: AtomicU64 = AtomicU64::new(0);
static LRU_PROMOTIONS: AtomicU64 = AtomicU64::new(0);
static LRU_EVICTIONS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn lru_entry_bytes(entry: &CachedHostPso) -> u64 {
    if entry.blob_bytes != 0 {
        entry.blob_bytes
    } else {
        entry
            .pipeline
            .stages
            .iter()
            .map(|s| s.translated().host.dxil.len() as u64)
            .sum::<u64>()
            .max(64 << 10)
    }
}

/// Live estimated driver-code/blob bytes currently held inside `RESIDENT_LRU`.
#[inline]
pub(super) fn lru_resident_bytes() -> u64 {
    LRU_RESIDENT_BYTES.load(Ordering::Relaxed)
}

/// Snapshot of `(live_entries, live_bytes, promotions, evictions)` for telemetry.
#[inline]
pub(super) fn lru_stats() -> (usize, u64, u64, u64) {
    let len = RESIDENT_LRU.lock().unwrap_or_else(|e| e.into_inner()).len();
    (
        len,
        LRU_RESIDENT_BYTES.load(Ordering::Relaxed),
        LRU_PROMOTIONS.load(Ordering::Relaxed),
        LRU_EVICTIONS.load(Ordering::Relaxed),
    )
}

/// Stores a compiled, unasked graphics/mesh `HostPipeline` in the commit-budgeted LRU
/// (if capacity allows) instead of immediately releasing it; drops any evicted COM PSOs
/// strictly outside the LRU mutex. Returns `true` if kept in the LRU, `false` if dropped.
pub(super) fn lru_try_store(key: &str, pipeline: HostPipeline, blob_bytes: u64) -> bool {
    // Never cache an unpaired promoted PSO; only self-contained PSOs may promote directly.
    if pipeline.has_promoted && pipeline.baseline_fallback().is_none() {
        return false;
    }
    let cap = live_lru_capacity(None, paused());
    if cap == 0 {
        return false;
    }
    let entry = CachedHostPso {
        pipeline,
        blob_bytes,
    };
    let added_bytes = lru_entry_bytes(&entry);
    let evicted = {
        let mut cache = RESIDENT_LRU.lock().unwrap_or_else(|e| e.into_inner());
        cache.insert(key.to_owned(), entry, cap)
    };
    let evicted_bytes: u64 = evicted.iter().map(lru_entry_bytes).sum();
    if added_bytes >= evicted_bytes {
        LRU_RESIDENT_BYTES.fetch_add(added_bytes - evicted_bytes, Ordering::Relaxed);
    } else {
        let delta = evicted_bytes - added_bytes;
        let _ = LRU_RESIDENT_BYTES.try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            Some(cur.saturating_sub(delta))
        });
    }
    if !evicted.is_empty() {
        LRU_EVICTIONS.fetch_add(evicted.len() as u64, Ordering::Relaxed);
        drop(evicted);
    }
    true
}

/// Promotes a warm graphics/mesh `HostPipeline` out of the commit-budgeted LRU on first
/// draw demand with zero driver compilation call.
pub(super) fn lru_take(key: &str) -> Option<CachedHostPso> {
    let hit = RESIDENT_LRU
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take(key);
    if let Some(ref taken) = hit {
        let removed_bytes = lru_entry_bytes(taken);
        let _ = LRU_RESIDENT_BYTES.try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            Some(cur.saturating_sub(removed_bytes))
        });
        LRU_PROMOTIONS.fetch_add(1, Ordering::Relaxed);
    }
    hit
}

/// Returns `true` if `key` currently holds a warm compiled graphics/mesh PSO in the LRU
/// (so background predictive warming never wastes a recompile on an already-warm PSO).
pub(super) fn lru_contains(key: &str) -> bool {
    RESIDENT_LRU
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(key)
}

fn lru_trim_to(cap: usize) {
    let evicted = {
        let mut cache = RESIDENT_LRU.lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() <= cap {
            return;
        }
        cache.trim_to(cap)
    };
    if !evicted.is_empty() {
        let evicted_bytes: u64 = evicted.iter().map(lru_entry_bytes).sum();
        let _ = LRU_RESIDENT_BYTES.try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            Some(cur.saturating_sub(evicted_bytes))
        });
        LRU_EVICTIONS.fetch_add(evicted.len() as u64, Ordering::Relaxed);
        tracing::debug!(
            evicted = evicted.len(),
            cap,
            "pipelines: trimmed commit-budgeted resident PSO LRU"
        );
        drop(evicted);
    }
}

#[cfg(test)]
mod lru_tests {
    use super::*;

    #[test]
    fn lru_capacity_scales_across_32gb_16gb_and_anvilsim_8gb_rigs() {
        const GIB: u64 = 1 << 30;
        // 32 GiB RAM + 32 GiB VRAM (RTX 5090): 8,192 at >=10 GiB spare, 4,096 at 6 GiB spare.
        assert_eq!(
            lru_capacity_for(12 * GIB, Some(32 * GIB), Some(32 * GIB), false, None),
            8_192
        );
        assert_eq!(
            lru_capacity_for(6 * GIB, Some(32 * GIB), Some(32 * GIB), false, None),
            4_096
        );
        // 16 GiB RAM rig caps cleanly at 2,048 (and 1,024 under 4 GiB spare).
        assert_eq!(
            lru_capacity_for(8 * GIB, Some(16 * GIB), Some(16 * GIB), false, None),
            2_048
        );
        assert_eq!(
            lru_capacity_for(3 * GIB, Some(16 * GIB), Some(16 * GIB), false, None),
            1_024
        );
        // AnvilSim 8 GB (7,372 MB budget) caps strictly at 1,024 (512 under 4 GiB spare).
        assert_eq!(
            lru_capacity_for(8 * GIB, Some(32 * GIB), Some(7_372 << 20), false, None),
            1_024
        );
        assert_eq!(
            lru_capacity_for(3 * GIB, Some(32 * GIB), Some(7_372 << 20), false, None),
            512
        );
        // Low commit (< 1 GiB) or paused ALWAYS drops to 0.
        assert_eq!(
            lru_capacity_for(512 << 20, Some(32 * GIB), Some(32 * GIB), false, None),
            0
        );
        assert_eq!(
            lru_capacity_for(12 * GIB, Some(32 * GIB), Some(32 * GIB), true, Some(4_096)),
            0
        );
        // Env override respected when headroom allows.
        assert_eq!(
            lru_capacity_for(8 * GIB, Some(16 * GIB), Some(8 * GIB), false, Some(3_000)),
            3_000
        );
    }

    #[test]
    fn pso_lru_cache_evicts_oldest_and_promotes_on_take() {
        let mut lru = PsoLruCache::default();
        assert!(lru.insert("a".into(), 1, 2).is_empty());
        assert!(lru.insert("b".into(), 2, 2).is_empty());
        // Refresh "a" so "b" becomes the oldest entry.
        assert_eq!(lru.insert("a".into(), 10, 2), vec![1]);
        // Inserting "c" evicts "b", keeping "a" and "c".
        assert_eq!(lru.insert("c".into(), 3, 2), vec![2]);
        assert_eq!(lru.len(), 2);
        assert_eq!(lru.take("a"), Some(10));
        assert_eq!(lru.take("b"), None);
        assert_eq!(lru.len(), 1);
        // Trimming to 0 evicts everything.
        assert_eq!(lru.trim_to(0), vec![3]);
        assert_eq!(lru.len(), 0);
    }
}
