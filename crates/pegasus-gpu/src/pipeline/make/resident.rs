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

use std::collections::HashSet;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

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
    if next_paused == was_paused {
        return;
    }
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
        }
    }
}
