//! Phase 4C `given_up`: deferred mip shrinking with unified VRAM retention
//! budgeting, zero-copy camera-pan re-upgrades, and race-safe asynchronous
//! background shrinking on budget overflow.
//!
//! # Lifecycle
//! 1. **Mip Drop (`set_levels(id, first)` with `first > current`):** Instead of
//!    immediately allocating a smaller texture and issuing a GPU copy, keep the
//!    existing larger backing texture live and account the excess top-mip bytes
//!    (`given_up_bytes`) against the unified retention cap (`idle_bytes +
//!    given_up_bytes <= ceiling`), strictly respecting `resident::vram_pressure`
//!    and `AnvilSim 8 GB` (`low_vram`) tight ceilings.
//! 2. **Zero-Copy Upgrade (`set_levels(id, new_first)` with `backing_first <=
//!    new_first < logical_first`):** The requested mips are STILL resident in
//!    the live backing texture -> instant zero-copy upgrade with `wants_reads ==
//!    false`, zero disk I/O, zero detile, zero GPU copy!
//! 3. **Budget Overflow Async Shrink:** When `idle_bytes + given_up_bytes >
//!    ceiling` (or on VRAM pressure transition), pop the oldest lowered handles
//!    (FIFO) and dispatch async background shrink jobs off the render thread and
//!    off `LAYER` lock. Before publishing `DrainStep::Copy` + `DrainStep::Swap`,
//!    verify handle liveness, monotonic `shrink_gen`, empty `open_changes`, and
//!    backing `Arc::ptr_eq` — aborting cleanly with zero corruption if a
//!    concurrent upgrade, growth, or handle destruction raced ahead.
//! 4. **Diagnostic Opt-Out:** `PEGASUS_DEFERRED_MIP_SHRINK=0` (or `off`/`false`).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::detile::{copyable, host_sub, layout_layers};
use super::report::{Tally, tally};
use super::{DrainStep, with_layer};
use crate::texevents::{FirstNeed, LevelShape, RegistryTexture};

/// Maximum queued async shrink jobs to keep background memory strictly bounded.
const MAX_PENDING_ASYNC_SHRINKS: usize = 128;

/// Diagnostic opt-out parser for `PEGASUS_DEFERRED_MIP_SHRINK` (default ON).
pub(crate) fn parse_enabled_env(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") => true,
        Some(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")),
    }
}

/// Returns whether deferred mip shrinking (`given_up`) is active.
#[inline]
pub(crate) fn is_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_DEFERRED_MIP_SHRINK").ok();
        let on = parse_enabled_env(raw.as_deref());
        tracing::info!(
            enabled = on,
            "mips/given_up: deferred mip shrinking & unified retention policy"
        );
        on
    })
}

#[cfg(test)]
thread_local! {
    /// Optional test-only unified retention ceiling override (bytes) so unit tests
    /// can exercise deferred shrinking & overflow eviction without a live D3D12 device.
    pub(super) static TEST_CEILING: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// One live mip handle whose backing texture retains higher top mips than the
/// title's current logical residency level (`backing_first < logical_first`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GivenUpEntry {
    pub(super) handle: u64,
    pub(super) backing_first: u32,
    pub(super) logical_first: u32,
    pub(super) given_up_bytes: u64,
    pub(super) generation: u64,
    pub(super) seq: u64,
}

/// Snapshot of deferred mip-shrinking telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GivenUpTelemetry {
    pub(crate) live_count: usize,
    pub(crate) live_bytes: u64,
    pub(crate) deferred_shrinks: u64,
    pub(crate) zero_copy_upgrades: u64,
    pub(crate) zero_copy_bytes_saved: u64,
    pub(crate) overflow_dispatched: u64,
    pub(crate) async_completed: u64,
    pub(crate) async_aborted_race: u64,
}

static ASYNC_COMPLETED: AtomicU64 = AtomicU64::new(0);
static ASYNC_ABORTED_RACE: AtomicU64 = AtomicU64::new(0);

/// Pure, deterministic FIFO retention tracker for deferred mip shrinks.
#[derive(Default)]
pub(super) struct GivenUpTracker {
    entries: HashMap<u64, GivenUpEntry>,
    /// FIFO eviction order (`seq -> handle`, oldest first).
    by_age: BTreeMap<u64, u64>,
    total_bytes: u64,
    next_seq: u64,
    deferred_shrinks: u64,
    zero_copy_upgrades: u64,
    zero_copy_bytes_saved: u64,
    overflow_dispatched: u64,
}

impl GivenUpTracker {
    #[inline]
    pub(super) fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn get(&self, handle: u64) -> Option<GivenUpEntry> {
        self.entries.get(&handle).copied()
    }

    /// Records or updates a deferred mip shrink for `handle` keeping its backing
    /// texture at `backing_first` while the title lowered residency to `logical_first`.
    pub(super) fn defer(
        &mut self,
        handle: u64,
        backing_first: u32,
        logical_first: u32,
        given_up_bytes: u64,
        generation: u64,
    ) {
        if logical_first <= backing_first || given_up_bytes == 0 {
            self.cancel(handle);
            return;
        }
        if let Some(old) = self.entries.remove(&handle) {
            self.by_age.remove(&old.seq);
            self.total_bytes = self.total_bytes.saturating_sub(old.given_up_bytes);
        }
        self.next_seq = self.next_seq.wrapping_add(1);
        let seq = self.next_seq;
        let entry = GivenUpEntry {
            handle,
            backing_first,
            logical_first,
            given_up_bytes,
            generation,
            seq,
        };
        self.entries.insert(handle, entry);
        self.by_age.insert(seq, handle);
        self.total_bytes = self.total_bytes.saturating_add(given_up_bytes);
        self.deferred_shrinks += 1;
    }

    /// Attempts a zero-copy upgrade when RAGE raises residency back to `new_first`
    /// where `backing_first <= new_first < logical_first`.
    ///
    /// Returns `Some(reclaimed_given_up_bytes)` on hit.
    pub(super) fn apply_zero_copy_upgrade(
        &mut self,
        handle: u64,
        new_first: u32,
        new_given_up_bytes: u64,
        generation: u64,
    ) -> Option<u64> {
        let old = *self.entries.get(&handle)?;
        if new_first < old.backing_first || new_first >= old.logical_first {
            return None;
        }
        let saved = old.given_up_bytes.saturating_sub(new_given_up_bytes);
        self.by_age.remove(&old.seq);
        self.entries.remove(&handle);
        self.total_bytes = self.total_bytes.saturating_sub(old.given_up_bytes);
        if new_first > old.backing_first && new_given_up_bytes > 0 {
            self.next_seq = self.next_seq.wrapping_add(1);
            let seq = self.next_seq;
            self.entries.insert(
                handle,
                GivenUpEntry {
                    handle,
                    backing_first: old.backing_first,
                    logical_first: new_first,
                    given_up_bytes: new_given_up_bytes,
                    generation,
                    seq,
                },
            );
            self.by_age.insert(seq, handle);
            self.total_bytes = self.total_bytes.saturating_add(new_given_up_bytes);
        }
        self.zero_copy_upgrades += 1;
        self.zero_copy_bytes_saved = self.zero_copy_bytes_saved.saturating_add(saved);
        Some(saved)
    }

    /// Cancels deferred-shrink tracking for `handle` (on release, growth past
    /// `backing_first`, or shrink completion).
    pub(super) fn cancel(&mut self, handle: u64) -> Option<GivenUpEntry> {
        let old = self.entries.remove(&handle)?;
        self.by_age.remove(&old.seq);
        self.total_bytes = self.total_bytes.saturating_sub(old.given_up_bytes);
        Some(old)
    }

    /// Pops the oldest deferred-shrink handles (FIFO) whose eligibility check
    /// passes until `idle_stock_bytes + self.total_bytes <= unified_ceiling`
    /// (or `max_batch` victims have been chosen). Ineligible entries (e.g.
    /// handles with open changes pending) stay accounted in `self` so zero
    /// VRAM bytes are ever leaked.
    pub(super) fn pop_overflow_victims_where(
        &mut self,
        idle_stock_bytes: u64,
        unified_ceiling: u64,
        max_batch: usize,
        mut eligible: impl FnMut(&GivenUpEntry) -> bool,
    ) -> Vec<GivenUpEntry> {
        let mut victims = Vec::new();
        if max_batch == 0 || self.by_age.is_empty() {
            return victims;
        }
        let ordered: Vec<(u64, u64)> = self.by_age.iter().map(|(&s, &h)| (s, h)).collect();
        for (seq, handle) in ordered {
            if victims.len() >= max_batch {
                break;
            }
            if unified_ceiling != 0
                && idle_stock_bytes.saturating_add(self.total_bytes) <= unified_ceiling
            {
                break;
            }
            let Some(&entry) = self.entries.get(&handle) else {
                self.by_age.remove(&seq);
                continue;
            };
            if !eligible(&entry) {
                continue;
            }
            self.by_age.remove(&seq);
            if let Some(removed) = self.entries.remove(&handle) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.given_up_bytes);
                self.overflow_dispatched += 1;
                victims.push(removed);
            }
        }
        victims
    }

    #[cfg(test)]
    pub(super) fn pop_overflow_victims(
        &mut self,
        idle_stock_bytes: u64,
        unified_ceiling: u64,
        max_batch: usize,
    ) -> Vec<GivenUpEntry> {
        self.pop_overflow_victims_where(idle_stock_bytes, unified_ceiling, max_batch, |_| true)
    }

    pub(super) fn telemetry(&self) -> GivenUpTelemetry {
        GivenUpTelemetry {
            live_count: self.entries.len(),
            live_bytes: self.total_bytes,
            deferred_shrinks: self.deferred_shrinks,
            zero_copy_upgrades: self.zero_copy_upgrades,
            zero_copy_bytes_saved: self.zero_copy_bytes_saved,
            overflow_dispatched: self.overflow_dispatched,
            async_completed: ASYNC_COMPLETED.load(Ordering::Relaxed),
            async_aborted_race: ASYNC_ABORTED_RACE.load(Ordering::Relaxed),
        }
    }
}

/// Computes the exact byte delta between a backing texture starting at
/// `backing_first` and a lowered target starting at `logical_first`.
pub(super) fn estimate_given_up_bytes(
    desc_key: &[u32; 14],
    backing_shape: &LevelShape,
    backing_tex: &RegistryTexture,
    logical_first: u32,
) -> Option<u64> {
    let target_shape = crate::texevents::handle_shape(desc_key, logical_first)?;
    let (backing_top, _) = backing_shape.top_and_first_read();
    let (target_top, _) = target_shape.top_and_first_read();
    if target_top <= backing_top {
        return Some(0);
    }
    let console = backing_shape.layout();
    let backing_console = console.bytes_from(backing_top);
    let target_console = console.bytes_from(target_top);
    let full_bytes = backing_tex.bytes().unwrap_or(backing_console);
    let target_est = if backing_console > 0 && full_bytes != backing_console {
        ((u128::from(full_bytes) * u128::from(target_console)) / u128::from(backing_console)) as u64
    } else {
        target_console
    };
    Some(full_bytes.saturating_sub(target_est))
}

/// Work item executed off `LAYER` lock on the background shrink worker.
pub(super) struct AsyncShrinkJob {
    pub(super) handle: u64,
    pub(super) desc_key: [u32; 14],
    pub(super) backing_first: u32,
    pub(super) target_first: u32,
    pub(super) given_up_bytes: u64,
    pub(super) expected_generation: u64,
    pub(super) expected_backing: Arc<RegistryTexture>,
    pub(super) target_shape: Arc<LevelShape>,
}

/// Pure race-validation result checked under `LAYER` lock before publishing an
/// async shrink's `DrainStep::Copy` + `DrainStep::Swap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ShrinkCommitCheck {
    Commit,
    AbortMissingHandle,
    AbortGenerationMismatch,
    AbortOpenChangesPending,
    AbortBackingChanged,
}

#[inline]
pub(super) fn validate_shrink_commit(
    handle_exists: bool,
    current_gen: u64,
    expected_gen: u64,
    open_changes_empty: bool,
    backing_matches: bool,
) -> ShrinkCommitCheck {
    if !handle_exists {
        ShrinkCommitCheck::AbortMissingHandle
    } else if current_gen != expected_gen {
        ShrinkCommitCheck::AbortGenerationMismatch
    } else if !open_changes_empty {
        ShrinkCommitCheck::AbortOpenChangesPending
    } else if !backing_matches {
        ShrinkCommitCheck::AbortBackingChanged
    } else {
        ShrinkCommitCheck::Commit
    }
}

/// Re-inserts unqueued or transiently failed shrink jobs back into
/// `layer.given_up` so oversized backing textures never leak outside the
/// unified VRAM retention cap.
pub(super) fn requeue_failed_shrinks(jobs: Vec<AsyncShrinkJob>) {
    if jobs.is_empty() {
        return;
    }
    with_layer(|layer| {
        for job in jobs {
            let Ok(held) = layer.table.get(job.handle) else {
                continue;
            };
            let backing_matches = held.showing.as_ref().is_some_and(|s| {
                s.first == job.backing_first && Arc::ptr_eq(&s.texture, &job.expected_backing)
            });
            if held.shrink_gen == job.expected_generation
                && backing_matches
                && held.aim == job.target_first
                && job.target_first > job.backing_first
                && job.given_up_bytes > 0
            {
                layer.given_up.defer(
                    job.handle,
                    job.backing_first,
                    job.target_first,
                    job.given_up_bytes,
                    job.expected_generation,
                );
            }
        }
    });
}

/// Controls texture allocation in [`execute_async_shrink_job`].
pub(super) enum ShrinkAllocMode {
    /// Production path: allocate real host texture off-lock on the worker thread.
    Live,
    /// Unit-test path: deterministically simulate transient D3D12 allocation failure.
    #[cfg(test)]
    SimulateAllocFailure,
    /// Unit-test path: use an injected unhosted mock texture.
    #[cfg(test)]
    Inject(Arc<RegistryTexture>),
}

/// Executes the off-lock creation step of an [`AsyncShrinkJob`] and commits
/// the copy + swap strictly if all 4 race guards pass under `LAYER` lock.
/// On transient resource-creation failure (e.g. VRAM pressure), re-inserts the
/// victim back into `layer.given_up` so zero VRAM accounting bytes leak.
pub(super) fn execute_async_shrink_job(
    job: AsyncShrinkJob,
    mode: ShrinkAllocMode,
) -> ShrinkCommitCheck {
    let new_tex = match mode {
        #[cfg(test)]
        ShrinkAllocMode::Inject(t) => t,
        #[cfg(test)]
        ShrinkAllocMode::SimulateAllocFailure => {
            ASYNC_ABORTED_RACE.fetch_add(1, Ordering::Relaxed);
            requeue_failed_shrinks(vec![job]);
            return ShrinkCommitCheck::AbortBackingChanged;
        }
        ShrinkAllocMode::Live => {
            let created = RegistryTexture::for_handle(&job.target_shape)
                .filter(|t| t.texture(FirstNeed::ReaderThread).is_some());
            let Some(t) = created else {
                ASYNC_ABORTED_RACE.fetch_add(1, Ordering::Relaxed);
                requeue_failed_shrinks(vec![job]);
                return ShrinkCommitCheck::AbortBackingChanged;
            };
            t
        }
    };

    with_layer(|layer| {
        let Ok(held) = layer.table.get(job.handle) else {
            ASYNC_ABORTED_RACE.fetch_add(1, Ordering::Relaxed);
            return ShrinkCommitCheck::AbortMissingHandle;
        };
        let backing_matches = held
            .showing
            .as_ref()
            .is_some_and(|s| Arc::ptr_eq(&s.texture, &job.expected_backing));
        let check = validate_shrink_commit(
            true,
            held.shrink_gen,
            job.expected_generation,
            held.open_changes.is_empty(),
            backing_matches,
        );
        if check != ShrinkCommitCheck::Commit {
            ASYNC_ABORTED_RACE.fetch_add(1, Ordering::Relaxed);
            return check;
        }
        let Some(old) = held.showing.as_ref() else {
            ASYNC_ABORTED_RACE.fetch_add(1, Ordering::Relaxed);
            return ShrinkCommitCheck::AbortBackingChanged;
        };
        let laid = job.target_shape.layout();
        let layers = layout_layers(laid);
        let old_mask = old.texture.filled_levels();
        let mut pairs = Vec::new();
        let mut copy_bytes = 0u64;
        let mut filled_mask = 0u32;
        for level in job.target_first..laid.desc.mips {
            let mut level_ok = true;
            for slice in 0..layers {
                let Some(src) = host_sub(&old.form, &old.texture, level, slice) else {
                    level_ok = false;
                    continue;
                };
                let Some(dst) = host_sub(&job.target_shape, &new_tex, level, slice) else {
                    level_ok = false;
                    continue;
                };
                pairs.push((src, dst));
                copy_bytes += copyable(new_tex.host_description(), dst).map_or(0, |c| c.3);
            }
            if level_ok && level < 32 && (old_mask == 0 || (old_mask & (1u32 << level)) != 0) {
                filled_mask |= 1u32 << level;
            }
        }
        new_tex.record_filled_levels(filled_mask);
        let mut ops = Vec::with_capacity(2);
        if !pairs.is_empty() {
            tally(Tally::CardCopies, pairs.len() as u64);
            tally(Tally::CardBytes, copy_bytes);
            ops.push(DrainStep::Copy {
                from: Arc::clone(&old.texture),
                into: Arc::clone(&new_tex),
                subresources: pairs,
            });
        }
        // Bump generation before swapping so no duplicate shrink can ever commit.
        held.shrink_gen = held.shrink_gen.wrapping_add(1);
        layer.given_up.cancel(job.handle);
        super::changes::show(
            job.handle,
            job.desc_key,
            job.target_first,
            &job.target_shape,
            &new_tex,
            ops,
        );
        let whole = old.whole;
        let hashes = old.hashes.clone();
        super::changes::replace_showing_after_async_shrink(
            &mut layer.store,
            held,
            job.target_first,
            job.target_shape,
            new_tex,
            whole,
            hashes,
        );
        ASYNC_COMPLETED.fetch_add(1, Ordering::Relaxed);
        ShrinkCommitCheck::Commit
    })
}

struct ShrinkQueue {
    jobs: Mutex<VecDeque<AsyncShrinkJob>>,
    wake: Condvar,
}

static SHRINK_WORKER: OnceLock<Arc<ShrinkQueue>> = OnceLock::new();

fn shrink_worker() -> &'static Arc<ShrinkQueue> {
    SHRINK_WORKER.get_or_init(|| {
        let queue = Arc::new(ShrinkQueue {
            jobs: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        });
        let worker_q = Arc::clone(&queue);
        let _ = std::thread::Builder::new()
            .name("pegasus: mip-shrink".to_owned())
            .spawn(move || {
                loop {
                    let job = {
                        let mut guard = worker_q.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        while guard.is_empty() {
                            guard = worker_q.wake.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                        guard.pop_front()
                    };
                    if let Some(job) = job {
                        let _ = execute_async_shrink_job(job, ShrinkAllocMode::Live);
                    }
                }
            });
        queue
    })
}

/// Returns remaining capacity in the background shrink queue without spawning
/// the worker thread prematurely.
pub(super) fn available_async_shrink_slots() -> usize {
    let Some(q) = SHRINK_WORKER.get() else {
        return MAX_PENDING_ASYNC_SHRINKS;
    };
    let guard = q.jobs.lock().unwrap_or_else(|e| e.into_inner());
    MAX_PENDING_ASYNC_SHRINKS.saturating_sub(guard.len())
}

/// Pushes up to `cap - queue.len()` jobs into `queue`, returning any overflow
/// jobs that did not fit so the caller can re-account them in `layer.given_up`.
pub(super) fn enqueue_shrink_jobs_bounded(
    queue: &mut VecDeque<AsyncShrinkJob>,
    jobs: Vec<AsyncShrinkJob>,
    cap: usize,
) -> Vec<AsyncShrinkJob> {
    let mut overflow = Vec::new();
    for job in jobs {
        if queue.len() < cap {
            queue.push_back(job);
        } else {
            overflow.push(job);
        }
    }
    overflow
}

/// Dispatches overflow async shrink jobs off `LAYER` lock onto the background worker.
/// Any jobs that cannot fit because the bounded queue filled concurrently are
/// immediately re-inserted into `layer.given_up` so zero VRAM bytes leak.
pub(super) fn dispatch_async_shrinks(jobs: Vec<AsyncShrinkJob>) {
    if jobs.is_empty() {
        return;
    }
    let q = shrink_worker();
    let overflow = {
        let mut guard = q.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let before = guard.len();
        let overflow = enqueue_shrink_jobs_bounded(&mut guard, jobs, MAX_PENDING_ASYNC_SHRINKS);
        if guard.len() > before {
            q.wake.notify_one();
        }
        overflow
    };
    if !overflow.is_empty() {
        requeue_failed_shrinks(overflow);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;

    #[test]
    fn given_up_tracker_defers_shrink_allows_zero_copy_upgrade_and_evicts_fifo_on_overflow() {
        let mut tracker = GivenUpTracker::default();
        // Lower 3 textures: each gives up 8 MiB of top mips.
        tracker.defer(101, 0, 2, 8 * MIB, 1);
        tracker.defer(102, 0, 2, 8 * MIB, 1);
        tracker.defer(103, 0, 3, 12 * MIB, 1);
        assert_eq!(tracker.len(), 3);
        assert_eq!(tracker.total_bytes(), 28 * MIB);

        // Partial zero-copy upgrade on handle 103 (3 -> 1 still keeps 4 MiB given up, saves 8 MiB!).
        assert_eq!(
            tracker.apply_zero_copy_upgrade(103, 1, 4 * MIB, 2),
            Some(8 * MIB)
        );
        assert_eq!(tracker.total_bytes(), 20 * MIB);
        assert_eq!(tracker.get(103).unwrap().logical_first, 1);

        // Full zero-copy upgrade on handle 102 (2 -> 0): leaves given_up completely!
        assert_eq!(tracker.apply_zero_copy_upgrade(102, 0, 0, 2), Some(8 * MIB));
        assert_eq!(tracker.len(), 2);
        assert_eq!(tracker.total_bytes(), 12 * MIB);
        assert!(tracker.get(102).is_none());

        // Unified cap = 16 MiB, idle Stock = 10 MiB -> 10 + 12 = 22 > 16 -> pops oldest (101, 8 MiB)!
        let victims = tracker.pop_overflow_victims(10 * MIB, 16 * MIB, 8);
        assert_eq!(victims.len(), 1);
        assert_eq!(victims[0].handle, 101);
        // Now 10 + 4 = 14 <= 16 -> handle 103 survives!
        assert_eq!(tracker.total_bytes(), 4 * MIB);
        assert_eq!(tracker.len(), 1);

        // Emergency 0 ceiling (e.g. AnvilSim 8 GB tight budget / EmergencyEvict) drains all!
        let drained = tracker.pop_overflow_victims(0, 0, 8);
        assert_eq!(drained.len(), 1);
        assert_eq!(drained[0].handle, 103);
        assert_eq!(tracker.total_bytes(), 0);
        assert_eq!(tracker.len(), 0);

        let t = tracker.telemetry();
        assert_eq!(t.deferred_shrinks, 3);
        assert_eq!(t.zero_copy_upgrades, 2);
        assert_eq!(t.zero_copy_bytes_saved, 16 * MIB);
        assert_eq!(t.overflow_dispatched, 2);
    }

    #[test]
    fn given_up_race_validation_rejects_missing_upgraded_open_or_swapped_handles() {
        assert_eq!(
            validate_shrink_commit(true, 7, 7, true, true),
            ShrinkCommitCheck::Commit
        );
        // Handle released/destroyed while async shrink was in flight.
        assert_eq!(
            validate_shrink_commit(false, 7, 7, true, true),
            ShrinkCommitCheck::AbortMissingHandle
        );
        // Handle upgraded concurrently (bumped shrink_gen 7 -> 8).
        assert_eq!(
            validate_shrink_commit(true, 8, 7, true, true),
            ShrinkCommitCheck::AbortGenerationMismatch
        );
        // Handle opened a new title mip change while shrink was in flight.
        assert_eq!(
            validate_shrink_commit(true, 7, 7, false, true),
            ShrinkCommitCheck::AbortOpenChangesPending
        );
        // Backing texture pointer changed concurrently.
        assert_eq!(
            validate_shrink_commit(true, 7, 7, true, false),
            ShrinkCommitCheck::AbortBackingChanged
        );
    }

    #[test]
    fn given_up_env_parser_defaults_on_and_honors_opt_out() {
        assert!(parse_enabled_env(None));
        assert!(parse_enabled_env(Some("1")));
        assert!(!parse_enabled_env(Some("0")));
        assert!(!parse_enabled_env(Some("off")));
        assert!(!parse_enabled_env(Some("FALSE")));
    }
}
