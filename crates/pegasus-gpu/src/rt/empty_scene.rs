//! Phase 4A `bvh_empty_scene`: detect `non-empty -> empty` TLAS scene
//! transitions and guarantee a fresh 0-instance TLAS build is recorded so
//! occlusion-proxy shaders never wild-read freed BLAS GPU VAs.
//!
//! # Root Cause Solved
//! When a ray-tracing scene empties (all dynamic/streamed instances leave),
//! RAGE can either pass `count == 0` with `PERFORM_UPDATE` (illegal in D3D12
//! when changing instance count from `N -> 0`) or skip rebuilding that TLAS
//! altogether while freeing the referenced BLASes frames later. Occlusion-proxy
//! shaders then trace against the stale TLAS and dereference freed BLAS GPU
//! VAs, triggering GPU TDR hangs.
//!
//! # Guarantees
//! - Tracks each live TLAS VA's last built instance count (`last_count`).
//! - On an explicit `count == 0` build after `last_count > 0`, returns
//!   [`EmptySceneAction::ForceZeroInstanceBuild`], instructing the builder to
//!   clear `PERFORM_UPDATE`, force an immediate 0-instance full TLAS build
//!   (never skipped/deferred behind superbatch), and release stale `BottomKeep`.
//! - Supports implicit empty-scene notification (`mark_scene_empty(tlas_va)`)
//!   queued into `pending_zero_builds` and drained automatically right before
//!   shader submission inside `records::record_unbuilt_tlas_inits`.
//! - Diagnostic opt-out: `PEGASUS_BVH_EMPTY_SCENE=0` (or `off`/`false`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, OnceLock};

/// Diagnostic opt-out parser for `PEGASUS_BVH_EMPTY_SCENE` (default ON).
pub(crate) fn parse_enabled_env(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") => true,
        Some(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")),
    }
}

/// Returns whether empty-scene 0-instance TLAS transition protection is enabled.
#[inline]
pub(crate) fn is_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_BVH_EMPTY_SCENE").ok();
        let on = parse_enabled_env(raw.as_deref());
        tracing::info!(
            enabled = on,
            "rt/empty_scene: non-empty->empty 0-instance TLAS transition guard"
        );
        on
    })
}

/// Decision produced when observing a TLAS build with `instance_count`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EmptySceneAction {
    /// Non-empty TLAS build (`instance_count > 0`).
    NonEmpty,
    /// Transitioned `non-empty (prev > 0) -> empty (0)`: MUST record a full
    /// 0-instance TLAS build (`flags &= !PERFORM_UPDATE`) and drop old `BottomKeep`.
    ForceZeroInstanceBuild { previous_count: u32 },
    /// TLAS was already empty (or never had instances) and received `0` instances.
    AlreadyEmpty,
}

/// Cumulative empty-scene TLAS guard statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EmptySceneStats {
    pub(crate) transitions_detected: u64,
    pub(crate) implicit_zero_builds_queued: u64,
    pub(crate) implicit_zero_builds_drained: u64,
    pub(crate) tracked_tlases: usize,
    pub(crate) pending_zero_builds: usize,
}

/// Pure deterministic TLAS scene occupancy tracker.
#[derive(Default)]
pub(crate) struct TlasSceneTracker {
    /// Last built instance count per live TLAS GPU VA.
    last_count: BTreeMap<u64, u32>,
    /// TLAS GPU VAs that transitioned `non-empty -> empty` implicitly and need
    /// a 0-instance TLAS build emitted before the next RT shader read.
    pending_zero_builds: BTreeSet<u64>,
    transitions_detected: u64,
    implicit_zero_builds_queued: u64,
    implicit_zero_builds_drained: u64,
}

impl TlasSceneTracker {
    /// Observes a title TLAS build for `tlas_va` with `instance_count`.
    pub(crate) fn on_tlas_build(
        &mut self,
        enabled: bool,
        tlas_va: u64,
        instance_count: u32,
    ) -> EmptySceneAction {
        if tlas_va == 0 {
            return if instance_count > 0 {
                EmptySceneAction::NonEmpty
            } else {
                EmptySceneAction::AlreadyEmpty
            };
        }
        let prev = self.last_count.insert(tlas_va, instance_count).unwrap_or(0);
        // Any explicit build (empty or non-empty) supersedes a pending implicit rebuild.
        self.pending_zero_builds.remove(&tlas_va);
        if instance_count > 0 {
            return EmptySceneAction::NonEmpty;
        }
        if enabled && prev > 0 {
            self.transitions_detected += 1;
            EmptySceneAction::ForceZeroInstanceBuild {
                previous_count: prev,
            }
        } else {
            EmptySceneAction::AlreadyEmpty
        }
    }

    /// Marks `tlas_va` as having transitioned implicitly to an empty scene
    /// (without an explicit title TLAS build), queuing a 0-instance build iff
    /// its previous instance count was `> 0`.
    pub(crate) fn mark_implicit_empty(&mut self, enabled: bool, tlas_va: u64) -> bool {
        if !enabled || tlas_va == 0 {
            return false;
        }
        let prev = self.last_count.get(&tlas_va).copied().unwrap_or(0);
        if prev == 0 {
            return false;
        }
        self.last_count.insert(tlas_va, 0);
        self.transitions_detected += 1;
        if self.pending_zero_builds.insert(tlas_va) {
            self.implicit_zero_builds_queued += 1;
            true
        } else {
            false
        }
    }

    /// Drains any pending implicit 0-instance TLAS rebuilds whose addresses
    /// appear in `candidate_tlases` (or all pending if `candidate_tlases` is empty).
    pub(crate) fn take_pending_zero_builds(&mut self, candidate_tlases: &[u64]) -> Vec<u64> {
        if self.pending_zero_builds.is_empty() {
            return Vec::new();
        }
        let mut due = Vec::new();
        if candidate_tlases.is_empty() {
            due.extend(std::mem::take(&mut self.pending_zero_builds));
        } else {
            for &addr in candidate_tlases {
                if self.pending_zero_builds.remove(&addr) {
                    due.push(addr);
                }
            }
        }
        self.implicit_zero_builds_drained += due.len() as u64;
        due
    }

    /// Forgets a freed TLAS GPU VA.
    pub(crate) fn forget(&mut self, tlas_va: u64) {
        self.last_count.remove(&tlas_va);
        self.pending_zero_builds.remove(&tlas_va);
    }

    /// Forgets all TLAS GPU VAs inside `[start, end)`.
    pub(crate) fn forget_range(&mut self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        self.last_count.retain(|&va, _| va < start || va >= end);
        self.pending_zero_builds
            .retain(|&va| va < start || va >= end);
    }

    #[allow(dead_code)]
    pub(crate) fn stats(&self) -> EmptySceneStats {
        EmptySceneStats {
            transitions_detected: self.transitions_detected,
            implicit_zero_builds_queued: self.implicit_zero_builds_queued,
            implicit_zero_builds_drained: self.implicit_zero_builds_drained,
            tracked_tlases: self.last_count.len(),
            pending_zero_builds: self.pending_zero_builds.len(),
        }
    }
}

static GLOBAL_TRACKER: OnceLock<Mutex<TlasSceneTracker>> = OnceLock::new();

fn global_tracker() -> &'static Mutex<TlasSceneTracker> {
    GLOBAL_TRACKER.get_or_init(|| Mutex::new(TlasSceneTracker::default()))
}

/// Evaluates and records a TLAS build for `tlas_va` with `instance_count`.
pub(super) fn on_tlas_build(tlas_va: u64, instance_count: u32) -> EmptySceneAction {
    let enabled = is_enabled();
    let mut tracker = global_tracker().lock().unwrap_or_else(|e| e.into_inner());
    tracker.on_tlas_build(enabled, tlas_va, instance_count)
}

/// Marks `tlas_va` as having transitioned implicitly from non-empty to empty,
/// queuing a 0-instance TLAS rebuild prior to the next RT shader read.
#[allow(dead_code)]
pub(crate) fn mark_scene_empty(tlas_va: u64) -> bool {
    let enabled = is_enabled();
    let mut tracker = global_tracker().lock().unwrap_or_else(|e| e.into_inner());
    tracker.mark_implicit_empty(enabled, tlas_va)
}

/// Drains pending implicit 0-instance TLAS rebuilds intersecting `candidates`.
pub(super) fn take_pending_zero_builds(candidates: &[u64]) -> Vec<u64> {
    if GLOBAL_TRACKER.get().is_none() || !is_enabled() {
        return Vec::new();
    }
    let mut tracker = global_tracker().lock().unwrap_or_else(|e| e.into_inner());
    tracker.take_pending_zero_builds(candidates)
}

/// Removes a freed TLAS from scene transition tracking.
pub(super) fn forget(tlas_va: u64) {
    if GLOBAL_TRACKER.get().is_none() || tlas_va == 0 {
        return;
    }
    let mut tracker = global_tracker().lock().unwrap_or_else(|e| e.into_inner());
    tracker.forget(tlas_va);
}

/// Removes all TLASes inside `[start, end)` from scene transition tracking.
pub(super) fn forget_range(start: u64, end: u64) {
    if GLOBAL_TRACKER.get().is_none() || start >= end {
        return;
    }
    let mut tracker = global_tracker().lock().unwrap_or_else(|e| e.into_inner());
    tracker.forget_range(start, end);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_scene_detects_non_empty_to_empty_transition_and_avoids_redundant_empty_builds() {
        let mut t = TlasSceneTracker::default();
        let tlas = 0x5000_0000u64;

        // Cold empty -> empty: AlreadyEmpty (no spurious transition).
        assert_eq!(
            t.on_tlas_build(true, tlas, 0),
            EmptySceneAction::AlreadyEmpty
        );
        assert_eq!(t.stats().transitions_detected, 0);

        // Non-empty build with 240 instances.
        assert_eq!(t.on_tlas_build(true, tlas, 240), EmptySceneAction::NonEmpty);

        // Non-empty -> empty (0 instances): MUST force 0-instance TLAS build!
        assert_eq!(
            t.on_tlas_build(true, tlas, 0),
            EmptySceneAction::ForceZeroInstanceBuild {
                previous_count: 240
            }
        );
        assert_eq!(t.stats().transitions_detected, 1);

        // Subsequent empty -> empty: already cleared, no redundant force.
        assert_eq!(
            t.on_tlas_build(true, tlas, 0),
            EmptySceneAction::AlreadyEmpty
        );
        assert_eq!(t.stats().transitions_detected, 1);

        // Re-populate -> empty again triggers a fresh transition!
        assert_eq!(t.on_tlas_build(true, tlas, 12), EmptySceneAction::NonEmpty);
        assert_eq!(
            t.on_tlas_build(true, tlas, 0),
            EmptySceneAction::ForceZeroInstanceBuild { previous_count: 12 }
        );
        assert_eq!(t.stats().transitions_detected, 2);
    }

    #[test]
    fn empty_scene_queues_and_drains_implicit_transitions_and_honors_forget_and_opt_out() {
        let mut t = TlasSceneTracker::default();
        let tlas_a = 0x6000_0000u64;
        let tlas_b = 0x6001_0000u64;

        // Opt-out never triggers transitions or implicit queues.
        t.on_tlas_build(false, tlas_a, 50);
        assert_eq!(
            t.on_tlas_build(false, tlas_a, 0),
            EmptySceneAction::AlreadyEmpty
        );
        assert!(!t.mark_implicit_empty(false, tlas_a));

        // Populate both TLASes, then mark tlas_a implicitly empty.
        t.on_tlas_build(true, tlas_a, 80);
        t.on_tlas_build(true, tlas_b, 30);
        assert!(t.mark_implicit_empty(true, tlas_a));
        // Second implicit mark on now-empty tlas_a is a no-op.
        assert!(!t.mark_implicit_empty(true, tlas_a));

        // Draining against unrelated candidates leaves tlas_a pending; matching drains once.
        assert!(t.take_pending_zero_builds(&[tlas_b]).is_empty());
        assert_eq!(t.take_pending_zero_builds(&[tlas_a, tlas_b]), vec![tlas_a]);
        assert!(t.take_pending_zero_builds(&[tlas_a]).is_empty());

        // Range forget clears tracked state cleanly.
        t.forget_range(0x6000_0000, 0x6002_0000);
        assert_eq!(t.stats().tracked_tlases, 0);
        assert_eq!(
            t.on_tlas_build(true, tlas_b, 0),
            EmptySceneAction::AlreadyEmpty
        );
    }

    #[test]
    fn empty_scene_env_parser_defaults_on_and_honors_opt_out() {
        assert!(parse_enabled_env(None));
        assert!(parse_enabled_env(Some("1")));
        assert!(!parse_enabled_env(Some("0")));
        assert!(!parse_enabled_env(Some("off")));
        assert!(!parse_enabled_env(Some("FALSE")));
    }
}
