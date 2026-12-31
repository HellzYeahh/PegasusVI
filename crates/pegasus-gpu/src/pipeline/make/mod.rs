//! Building host pipelines in parallel, from the first frame on.
//!
//! Every pipeline the title creates, and every one earlier runs listed
//! (`super::created`), is queued at once for the compile threads
//! ([`workers`]). The title is held at its menu until the queue has drained
//! ([`input_held`]), with a progress bar across the top. Translation plus
//! the driver's compile takes milliseconds to seconds per pipeline, and the
//! title may draw with any of its ~84,000 pipelines without warning: built
//! lazily at first draw, each one stalled a title thread (one run: 1,050
//! first uses in 19 minutes of driving, 809 built on title threads).
//!
//! A draw or dispatch whose pipeline is not built yet moves it to the front
//! of the queue and waits ([`ready`], [`waits`]). Which built pipelines stay
//! resident is [`residency`]'s call; the rest leave only their blob on disk
//! and are rebuilt from it, in milliseconds, at their first draw.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::Shader;
use super::host::{BuildMode, HostPipeline, TitleGraphics};

mod boost;
mod lanes;
mod predict;
mod progress;
mod resident;
mod settings;
mod waits;
mod workers;

pub(super) use predict::shutdown;
pub use progress::gameplay_active;
pub use resident::keep_pso_resident;
pub use settings::compile_host_flags;

/// Counters shared by the parts of this module.
struct Tally {
    /// Pipelines queued and not built yet.
    queued: AtomicU64,
    /// The most queued at once since the queue last ran dry, and since start.
    batch_peak: AtomicU64,
    run_peak: AtomicU64,
    /// Queued pipelines that came out built.
    finished: AtomicU64,
    /// Built on the title thread that waited for them, and being built
    /// there right now.
    made_here: AtomicU64,
    here_now: AtomicU64,
    /// Compile threads running, and those building right now.
    threads: AtomicU64,
    busy: AtomicU64,
    /// Compile threads raised to normal priority.
    raises: AtomicU64,
    /// Kept resident: graphics and compute; released right after building.
    kept_graphics: AtomicU64,
    kept_compute: AtomicU64,
    released: AtomicU64,
    /// Title creations with shaders: graphics (and mesh), compute.
    created: [AtomicU64; 2],
    /// Currently queued pipelines split by kind (`[0]` = graphics/mesh, `[1]` = compute).
    queued_by_kind: [AtomicU64; 2],
    /// Pipelines actively building right now split by kind (`[0]` = graphics/mesh, `[1]` = compute).
    making_by_kind: [AtomicU64; 2],
    /// Estimated resident driver code/blob bytes split by kind (`[0]` = graphics/mesh, `[1]` = compute).
    resident_code_bytes: [AtomicU64; 2],
    /// Compile threads' time waiting for work, and building, in ns.
    idle_ns: AtomicU64,
    build_ns: AtomicU64,
}

static TALLY: Tally = Tally {
    queued: AtomicU64::new(0),
    batch_peak: AtomicU64::new(0),
    run_peak: AtomicU64::new(0),
    finished: AtomicU64::new(0),
    made_here: AtomicU64::new(0),
    here_now: AtomicU64::new(0),
    threads: AtomicU64::new(0),
    busy: AtomicU64::new(0),
    raises: AtomicU64::new(0),
    kept_graphics: AtomicU64::new(0),
    kept_compute: AtomicU64::new(0),
    released: AtomicU64::new(0),
    created: [const { AtomicU64::new(0) }; 2],
    queued_by_kind: [const { AtomicU64::new(0) }; 2],
    making_by_kind: [const { AtomicU64::new(0) }; 2],
    resident_code_bytes: [const { AtomicU64::new(0) }; 2],
    idle_ns: AtomicU64::new(0),
    build_ns: AtomicU64::new(0),
};

/// Notified every time a pipeline's build ends, whatever the outcome.
static BUILT: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

fn announce_built() {
    let (signal_lock, signal) = &BUILT;
    let _guard = signal_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    signal.notify_all();
}

/// Blobs loaded or compiled so far.
fn blobs_done() -> u64 {
    use super::blobs as stored;
    [&stored::MADE, &stored::LOADED]
        .iter()
        .map(|count| count.load(Ordering::Relaxed))
        .sum()
}

const NOT_ASKED: u64 = u64::MAX;

/// A title pipeline: what its host pipeline is built from, where it stands
/// in the queue, and the host pipeline once built.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    state: Option<Arc<TitleGraphics>>,
    /// Its place in the queue (`lanes::IDLE` .. `lanes::TAKEN`).
    place: AtomicU8,
    /// The compile thread building it, as `boost::tag_of`; 0 when none.
    builder: AtomicU32,
    /// `Some(None)` when it cannot be built; that answer is kept too.
    built: OnceLock<Option<HostPipeline>>,
    /// A demanded primary awaiting its baseline. Never visible to binders.
    retry_primary: Mutex<Option<Box<(HostPipeline, u64)>>>,
    retry_at_ms: AtomicU64,
    /// Its identity across runs (shader containers and graphics state).
    key: String,
    /// The frame a draw or dispatch first asked for it; [`NOT_ASKED`] until then.
    first_ask: AtomicU64,
    /// Built with nobody asking and released, leaving its blob: the title's
    /// creation no longer queues it, its first draw does.
    released_warm: AtomicBool,
    /// Set once this process actually ran D3D12 PSO creation for this pipeline
    /// (warming this executable's `D3DSCache`/driver cache), so predictive
    /// warming never re-builds the same pipeline after LRU eviction.
    driver_warmed: AtomicBool,
    /// Process commit at admission, zero for ordinary work.
    prediction: AtomicU64,
    /// Draws and dispatches dropped while it was being built: count, first
    /// and last frame.
    #[cfg(feature = "diagnostics")]
    drops: Mutex<Option<(u64, u64, u64)>>,
    /// Monotonic millisecond timestamp (1-based; `0` = never dropped) when a capped wait
    /// first deferred a draw for this pipeline, bounding deferral to `drop_timeout()`.
    first_drop_ms: AtomicU64,
    /// For a quad mask variant, the pipeline it varies.
    variant_of: Option<Arc<Pending>>,
}

// SAFETY: D3D12 objects are free-threaded, and the graphics state (whose
// input elements point into its own strings) is only read once created.
unsafe impl Send for Pending {}
// SAFETY: as for Send.
unsafe impl Sync for Pending {}

impl Pending {
    fn with_key(
        shaders: Vec<Arc<Shader>>,
        state: Option<Arc<TitleGraphics>>,
        key: String,
        variant_of: Option<Arc<Pending>>,
    ) -> Pending {
        Pending {
            shaders,
            state,
            place: AtomicU8::new(lanes::IDLE),
            builder: AtomicU32::new(0),
            built: OnceLock::new(),
            retry_primary: Mutex::new(None),
            retry_at_ms: AtomicU64::new(0),
            key,
            first_ask: AtomicU64::new(NOT_ASKED),
            released_warm: AtomicBool::new(false),
            driver_warmed: AtomicBool::new(false),
            prediction: AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            drops: Mutex::new(None),
            first_drop_ms: AtomicU64::new(0),
            variant_of,
        }
    }

    pub(crate) fn new(stages: Vec<Arc<Shader>>, state: Option<Arc<TitleGraphics>>) -> Self {
        let text = state
            .as_deref()
            .map(TitleGraphics::describe)
            .unwrap_or_default();
        Self::from_description(stages, state, &text)
    }

    /// As [`Pending::new`], with the graphics state already described.
    pub(crate) fn from_description(
        stages: Vec<Arc<Shader>>,
        state: Option<Arc<TitleGraphics>>,
        state_text: &str,
    ) -> Pending {
        let key = described_key(
            stages.iter().map(|shader| (shader.stage, &*shader.hash)),
            state_text,
        );
        Self::with_key(stages, state, key, None)
    }

    /// The quad mask variant of `base` (`super::masked_pipeline`): the same
    /// shaders, built with `base`'s graphics state, under a key of its own.
    pub(crate) fn quad_of(base: &Arc<Pending>) -> Self {
        Self::with_key(
            base.shaders.clone(),
            None,
            variant_key(&base.key),
            Some(Arc::clone(base)),
        )
    }

    /// Its identity across runs ([`key_of`]).
    pub(crate) fn run_key(&self) -> &str {
        self.key.as_str()
    }

    #[inline]
    pub(super) fn is_driver_warmed(&self) -> bool {
        self.driver_warmed.load(Ordering::Acquire)
    }

    fn asked_in_frame(&self) -> Option<u64> {
        Some(self.first_ask.load(Ordering::Relaxed)).filter(|&frame| frame != NOT_ASKED)
    }

    pub(super) fn is_compute(&self) -> bool {
        matches!(self.shaders.as_slice(), [one] if one.stage == "compute")
    }

    /// Whether losing a draw or dispatch with it loses something for good:
    /// a dispatch's output is read by later passes and frames, and the
    /// title's decoration bake draws its characters' skin once, at load.
    pub(super) fn loss_lasts(&self) -> bool {
        self.is_compute()
            || self
                .shaders
                .iter()
                .any(|s| crate::draw::BAKED_PIXEL_HASHES.contains(&s.hash.as_str()))
    }

    /// Whether it would be built only for its blob: not resident, and not
    /// asked for by any draw.
    fn blob_only(&self, resident: bool) -> bool {
        !resident && self.asked_in_frame().is_none()
    }

    /// Releases a pipeline built only for its blob, so its first draw
    /// queues it again; refused when resident or once a draw asked. Under
    /// the queue lock, where an ask is recorded, so the two cannot cross.
    fn let_go_if_unasked(&self, resident: bool) -> bool {
        if resident {
            return false;
        }
        let _lanes = lanes::lock();
        if self.asked_in_frame().is_some() {
            return false;
        }
        self.released_warm.store(true, Ordering::Relaxed);
        self.place.store(lanes::IDLE, Ordering::Relaxed);
        true
    }

    fn attempt_finished(&self) -> bool {
        self.built.get().is_some() || self.retry_at_ms.load(Ordering::Acquire) != 0
    }

    fn defer_companion(&self, now_ms: u64) {
        // Leave the lane TAKEN so callers racing the failure cannot requeue
        // it on every draw. A nonzero deadline also releases current waiters.
        const RETRY_DELAY_MS: u64 = 250;
        self.retry_at_ms
            .store(now_ms.saturating_add(RETRY_DELAY_MS), Ordering::Release);
    }

    fn allow_demand(&self, now_ms: u64) -> bool {
        let deadline = self.retry_at_ms.load(Ordering::Acquire);
        if deadline == 0 {
            return true;
        }
        if now_ms < deadline {
            return false;
        }
        let _lanes = lanes::lock();
        if self.retry_at_ms.load(Ordering::Acquire) == deadline {
            self.place.store(lanes::IDLE, Ordering::Relaxed);
            self.retry_at_ms.store(0, Ordering::Release);
        }
        true
    }

    pub(super) fn prepare_stages(&self) -> &[Arc<Shader>] {
        &self.shaders
    }

    pub(super) fn prepare_exclusion(&self) -> Option<&'static str> {
        super::skipped_shader(&self.shaders)
            .map(|_| "PEGASUS_SKIP_PIPELINES")
            .or_else(|| settings::never_built(&self.shaders))
    }

    pub(super) fn prepare_ui_pruned(&self) -> Option<&'static str> {
        if self.variant_of.is_some() && super::ui_prune::should_skip_ui_quad_variant(&self.shaders)
        {
            return Some("ui_quad_variant");
        }
        super::ui_prune::prune_unreachable_ui_pso(&self.shaders, self.state.as_deref())
    }

    pub(super) fn prepare_kind(&self) -> &'static str {
        if self.variant_of.is_some() {
            "quad"
        } else if self.is_compute() {
            "compute"
        } else if self.shaders.iter().any(|s| s.stage == "mesh") {
            "mesh"
        } else {
            "graphics"
        }
    }

    /// A standalone replay must describe the actual pipeline, even if the manifest
    /// names a file. Driver rejection, ephemeral sampler slots and skipped entries
    /// are never proof of a reusable blob. Drop the COM object after extraction.
    pub(super) fn prepare_blob(&self) -> Option<PreparedBlobs> {
        prepare_variants(|baseline_only| {
            clear_last_description();
            let mode = if baseline_only {
                BuildMode::Baseline
            } else {
                BuildMode::Primary
            };
            let built = self.host_pipeline(mode);
            let key = super::blobs::take_probed_key();
            let ephemeral = super::samplers::claim_own_run();
            Some((key.filter(|_| !ephemeral)?, built?.has_promoted))
        })
    }

    /// (quad mask, force baseline) for runtime builds and offline recipes.
    fn build_mode(&self, baseline_only: bool) -> (bool, bool) {
        // A masked variant must be usable without waiting for a companion.
        // The mask still selects the masked PS or synthesizes it for depth-only.
        let quad = self.variant_of.is_some();
        (quad, baseline_only || quad)
    }

    fn host_pipeline(&self, mode: BuildMode<'_>) -> Option<HostPipeline> {
        super::blobs::with_run_key(&self.key, || {
            let (quad, force_baseline) = self.build_mode(matches!(mode, BuildMode::Baseline));
            if !force_baseline {
                return HostPipeline::build(&self.shaders, self.state.as_deref(), mode);
            }
            let base = self.variant_of.as_deref().unwrap_or(self);
            let pipeline = HostPipeline::build_with_mode(
                &self.shaders,
                base.state.as_deref(),
                quad,
                BuildMode::Baseline,
            )?;
            if quad {
                tracing::debug!(shaders = ?self.shaders, pixel_stage_added = pipeline.pixel_stage_added, "quad mask variant built");
                #[cfg(feature = "diagnostics")]
                crate::draw::quad_variant_made(pipeline.pixel_stage_added);
            }
            Some(pipeline)
        })
    }

    /// Builds the host pipeline and decides whether it stays.
    ///
    /// Kept: compute pipelines, resident ones ([`residency`]), ones a draw
    /// asked for, and a failure (kept as the answer). A graphics pipeline
    /// nobody asked for is built only for its blob: not built at all when
    /// the blob is on disk already (`super::blobs::unless_on_disk`), or when
    /// the warm manifest names it with its blob on disk (then not even
    /// described: no translation, no root signature). At a second start,
    /// 102,687 listed pipelines went through that path in 43-47 s of the
    /// hold. The keep-or-release decision is taken under the queue lock
    /// ([`Pending::let_go_if_unasked`]).
    fn build(&self) {
        let mut ticket = predict::Ticket::claim(self);
        if self.built.get().is_some() {
            return;
        }
        if let Some(reason) = settings::never_built(&self.shaders) {
            tracing::info!(pipeline = %self.key, reason, "pipeline: not built");
            let _ = self.built.set(None);
            announce_built();
            return;
        }
        let compute = self.is_compute();
        let drawn_before = !compute && resident::keeps_drawn(&self.key);
        let variant_kept =
            !compute && resident::keeps_variant(self.variant_of.is_some(), resident::paused());
        let pin_permanently =
            compute || variant_kept || drawn_before || resident::keep_all_graphics();
        // Predictive tickets MUST build (never manifest-skip) so the active native
        // executable's `D3DSCache` warms and the live PSO lands in `RESIDENT_LRU`.
        let must_build_now = ticket.is_some() || pin_permanently;
        let warming = self.blob_only(must_build_now);

        use super::manifest::{self, WarmChoice};
        let listed_blob = warming.then(|| manifest::expected(&self.key)).flatten();
        let blob_there = listed_blob.as_deref().is_some_and(super::blobs::on_disk);
        let mode_now = manifest::current_mode();
        let decision =
            manifest::warm_decision(mode_now, warming, listed_blob.is_some(), blob_there);
        let manifest_skips = decision == WarmChoice::Skip;

        // No worker (including spawn failure), or the title took the job:
        // compile just the safe ABI inline. A retry already owns its primary.
        let inline = self.builder.load(Ordering::Relaxed) == 0;
        // Speculative background warming strictly requires a pre-built cached blob (~5–25 ms
        // driver warm) so the single idle warmer NEVER clogs for 1.5–3.5 s compiling cold
        // `with_blob=false` pipelines or contending on the driver compiler lock during gameplay.
        let cached_only = ticket.is_some();
        let mut cached_only_aborted = false;
        let mut retained_bytes = None;
        let outcome = settle_warm(
            manifest_skips,
            || {
                clear_last_description();
                if !warming
                    && let Some(parked) = self
                        .retry_primary
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                {
                    let (primary, bytes) = *parked;
                    retained_bytes = Some(bytes);
                    return (Some(primary), false);
                }
                let mut primary_probe = None;
                let mode = if inline {
                    BuildMode::Baseline
                } else if warming {
                    BuildMode::Primary
                } else {
                    BuildMode::Retained(&mut primary_probe)
                };
                let ((host, stepped_over), skipped_cold) =
                    super::blobs::only_if_cached(cached_only, || {
                        super::blobs::unless_on_disk(warming, || self.host_pipeline(mode))
                    });
                cached_only_aborted = skipped_cold;
                // Consume the driver's probe even on an early selection. Only
                // the verified promoted key belongs in the warm manifest.
                let blob = primary_probe.or(super::blobs::take_probed_key());
                if !skipped_cold {
                    let agrees = match (decision, listed_blob.as_deref()) {
                        (WarmChoice::Recheck, Some(listed)) => {
                            manifest::verified(&self.key, listed, blob.as_deref())
                        }
                        _ => true,
                    };
                    if host.is_some() || stepped_over {
                        manifest::note(&self.key, blob, super::samplers::claim_own_run());
                    } else if !agrees {
                        manifest::forget(&self.key);
                    }
                }
                (host, stepped_over)
            },
            || self.let_go_if_unasked(must_build_now),
            || {
                clear_last_description();
                let mode = if inline {
                    BuildMode::Baseline
                } else {
                    BuildMode::Primary
                };
                let made = self.host_pipeline(mode);
                if made.is_some() {
                    manifest::note(
                        &self.key,
                        super::blobs::take_probed_key(),
                        super::samplers::claim_own_run(),
                    );
                }
                made
            },
        );

        let (count_pass, count_skip) =
            pass_counts(manifest_skips, matches!(outcome, Settled::LetGo));
        super::blobs::WARM_PASSED.fetch_add(u64::from(count_pass), Ordering::Relaxed);
        manifest::WARM_SKIPS.fetch_add(u64::from(count_skip), Ordering::Relaxed);
        let Settled::Done(mut host) = outcome else {
            announce_built();
            return;
        };
        // A transient speculative failure or cached-only miss abort must not poison the
        // first real use. If a real draw raced in right as `only_if_cached` aborted, run
        // an unrestricted primary compile immediately so the waiting draw gets a real PSO!
        if ticket.is_some() && host.is_none() {
            if self.let_go_if_unasked(false) {
                if cached_only_aborted {
                    self.driver_warmed.store(true, Ordering::Release);
                }
                super::blobs::take_last_blob_bytes();
                announce_built();
                return;
            }
            if cached_only_aborted {
                clear_last_description();
                let mode = if inline {
                    BuildMode::Baseline
                } else {
                    BuildMode::Primary
                };
                host = self.host_pipeline(mode);
                if host.is_some() {
                    manifest::note(
                        &self.key,
                        super::blobs::take_probed_key(),
                        super::samplers::claim_own_run(),
                    );
                }
            }
        }
        if host.is_some() {
            self.driver_warmed.store(true, Ordering::Release);
        }
        if host.is_some() && self.let_go_if_unasked(pin_permanently) {
            let blob_bytes = retained_bytes.unwrap_or_else(super::blobs::take_last_blob_bytes);
            if !compute
                && let Some(ready) = host
                && resident::lru_try_store(&self.key, ready, blob_bytes)
            {
                if let Some(t) = &mut ticket {
                    t.code = blob_bytes;
                }
                announce_built();
                #[cfg(feature = "diagnostics")]
                diagnostics::report_drops_after_build(self);
                return;
            }
            TALLY.released.fetch_add(1, Ordering::Relaxed);
        } else {
            // Primary manifest registration is complete. Never pair discarded warm builds.
            let mut blob_bytes = retained_bytes.unwrap_or_else(super::blobs::take_last_blob_bytes);
            let host = match host {
                Some(primary) if primary.uses_lazy_compute_baseline() => {
                    primary.mark_lazy_compute_ready();
                    Some(primary)
                }
                Some(primary) if primary.has_promoted => {
                    let paired = pair_retained(primary, !inline, |primary| {
                        clear_last_description();
                        let baseline = self.host_pipeline(BuildMode::Baseline);
                        let bytes = super::blobs::take_last_blob_bytes();
                        super::blobs::take_probed_key();
                        super::samplers::claim_own_run();
                        if !primary.pair_for_publication(baseline) {
                            return false;
                        }
                        // The manifest still describes the primary probe on both
                        // warm and cold builds. Only residency follows selection.
                        blob_bytes = retained_pair_bytes(
                            primary,
                            primary.baseline_fallback(),
                            blob_bytes,
                            bytes,
                            resident_bytes,
                        );
                        true
                    });
                    match paired {
                        Ok(ready) => Some(ready),
                        Err(primary) => {
                            if !self.let_go_if_unasked(false) {
                                // Keep the successful primary private. Only the missing
                                // baseline is rebuilt on the next eligible demand.
                                *self.retry_primary.lock().unwrap_or_else(|e| e.into_inner()) =
                                    Some(Box::new((primary, blob_bytes)));
                                self.defer_companion(monotonic_ms());
                            }
                            announce_built();
                            return;
                        }
                    }
                }
                other => other,
            };
            if let Some(ready) = &host {
                let code_bytes = resident_bytes(ready, blob_bytes);
                if let Some(t) = &mut ticket {
                    t.code = code_bytes;
                }
                TALLY.resident_code_bytes[usize::from(compute)]
                    .fetch_add(code_bytes, Ordering::Relaxed);
            }
            let tally = if compute {
                &TALLY.kept_compute
            } else {
                &TALLY.kept_graphics
            };
            let before = tally.fetch_add(u64::from(host.is_some()), Ordering::Relaxed);
            let watched = drawn_before || variant_kept;
            if watched && host.is_some() && (before + 1) % resident::LOOK_EVERY == 0 {
                resident::recheck();
            }
            let _ = self.built.set(host);
        }
        announce_built();
        #[cfg(feature = "diagnostics")]
        diagnostics::report_drops_after_build(self);
    }
}

// An uncached PSO must use its own selected bytecode for the residency estimate.
fn resident_bytes(pipeline: &HostPipeline, blob: u64) -> u64 {
    if blob != 0 {
        return blob;
    }
    pipeline
        .stages
        .iter()
        .map(|s| s.translated().host.dxil.len() as u64)
        .sum()
}

fn retained_pair_bytes<T>(
    published: &T,
    fallback: Option<&T>,
    primary_blob: u64,
    baseline_blob: u64,
    size: impl Fn(&T, u64) -> u64,
) -> u64 {
    match fallback {
        Some(base) => size(published, primary_blob).saturating_add(size(base, baseline_blob)),
        None => size(published, baseline_blob),
    }
}

fn pair_retained<T>(
    mut primary: T,
    worker: bool,
    mut attach: impl FnMut(&mut T) -> bool,
) -> Result<T, T> {
    // Absorb one transient driver failure without waking the waiting draw.
    if attach(&mut primary) || (worker && attach(&mut primary)) {
        Ok(primary)
    } else {
        Err(primary)
    }
}

pub(super) enum PreparedBlobs {
    Single(String),
    Pair { primary: String, baseline: String },
    // A successfully built primary makes a missing companion a persistence
    // failure, even if the normal stale-recipe allowance is nonzero.
    MissingCompanion,
}

impl PreparedBlobs {
    pub(super) fn verified_primary(&self, persisted: impl Fn(&str) -> bool) -> Option<String> {
        match self {
            Self::Single(key) if persisted(key) => Some(key.clone()),
            Self::Pair { primary, baseline } if persisted(primary) && persisted(baseline) => {
                Some(primary.clone())
            }
            _ => None,
        }
    }
}

fn prepare_variants(
    mut build: impl FnMut(bool) -> Option<(String, bool)>,
) -> Option<PreparedBlobs> {
    let (primary, promoted) = build(false)?;
    if !promoted {
        return Some(PreparedBlobs::Single(primary));
    }
    Some(match build(true) {
        Some((baseline, false)) if baseline != primary => PreparedBlobs::Pair { primary, baseline },
        _ => PreparedBlobs::MissingCompanion,
    })
}

#[test]
fn d47_space2_quad_builds_masked_baseline_without_a_companion() {
    let base = Arc::new(Pending::new(vec![], None));
    let masked = Pending::quad_of(&base);
    assert_eq!(base.build_mode(false), (false, false));
    assert_eq!(base.build_mode(true), (false, true));
    for inline in [false, true] {
        assert_eq!(masked.build_mode(inline), (true, true));
    }
    let mut builds = 0;
    let recipe = prepare_variants(|requested| {
        builds += 1;
        let (quad, baseline) = masked.build_mode(requested);
        assert!(quad);
        Some(("masked".into(), !baseline))
    });
    assert!(matches!(recipe, Some(PreparedBlobs::Single(_))));
    assert_eq!(builds, 1);
}

#[test]
fn d47_cost_credits_only_resident_variants_after_retry() {
    let mut attempts = 0;
    let mut bytes = 101;
    let size = |dxil: &u64, blob| if blob == 0 { *dxil } else { blob };
    let retained = pair_retained(17, true, |slot| {
        attempts += 1;
        if attempts == 1 {
            return false;
        }
        *slot = 19;
        bytes = retained_pair_bytes(slot, None, bytes, 37, size);
        true
    });
    assert_eq!((retained, attempts, bytes), (Ok(19), 2, 37));
    assert_eq!(retained_pair_bytes(&19, None, 101, 0, size), 19);
    assert_eq!(retained_pair_bytes(&17, Some(&19), 101, 37, size), 138);
    assert_eq!(retained_pair_bytes(&17, Some(&19), 0, 37, size), 54);
    assert_eq!(
        retained_pair_bytes(&17, Some(&19), u64::MAX, 37, size),
        u64::MAX
    );
}

#[test]
fn d47_space2_transient_companion_failure_keeps_the_same_primary() {
    let mut attempts = 0;
    let recovered = pair_retained("primary", true, |p| {
        assert_eq!(*p, "primary");
        attempts += 1;
        attempts == 2
    });
    assert_eq!(recovered, Ok("primary"));
    assert_eq!(attempts, 2);
    let retained = pair_retained("primary", false, |_| {
        attempts += 1;
        false
    });
    assert_eq!(retained, Err("primary"));
    assert_eq!(attempts, 3, "no synchronous retry loop");
}

#[test]
fn d47_space2_failed_demand_wakes_waiters_and_allows_one_later_claim() {
    let p = Pending::new(vec![], None);
    p.first_ask.store(1, Ordering::Relaxed);
    p.place.store(lanes::TAKEN, Ordering::Relaxed);
    assert!(!p.let_go_if_unasked(false));
    std::thread::scope(|scope| {
        let waiter = scope.spawn(|| {
            waits::until_built_or(&p, std::time::Duration::from_secs(5));
            assert!(p.attempt_finished());
        });
        p.defer_companion(100);
        announce_built();
        waiter.join().unwrap();
    });
    assert!(p.attempt_finished());
    assert!(
        p.built.get().is_none(),
        "no terminal failure or unpaired publication"
    );
    assert!(!p.allow_demand(349));
    assert_eq!(p.place.load(Ordering::Relaxed), lanes::TAKEN);
    assert!(p.allow_demand(350));
    assert_eq!(p.place.load(Ordering::Relaxed), lanes::IDLE);
    assert!(!p.attempt_finished());
    p.place.store(lanes::TAKEN, Ordering::Relaxed);
    assert!(p.allow_demand(351));
    assert_eq!(p.place.load(Ordering::Relaxed), lanes::TAKEN);
}

#[test]
fn d47_space2_prepare_verifies_both_blobs_only_for_promoted_recipes() {
    for promoted in [false, true] {
        let mut modes = Vec::new();
        let recipe = prepare_variants(|baseline| {
            modes.push(baseline);
            Some(if baseline {
                ("base".into(), false)
            } else {
                ("primary".into(), promoted)
            })
        })
        .unwrap();
        assert_eq!(
            modes,
            if promoted {
                vec![false, true]
            } else {
                vec![false]
            }
        );
        assert_eq!(
            recipe.verified_primary(|k| k == "primary").is_some(),
            !promoted
        );
        assert!(recipe.verified_primary(|k| k == "base").is_none());
        assert_eq!(
            recipe.verified_primary(|_| true).as_deref(),
            Some("primary")
        );
    }
}

#[test]
fn d47_space2_missing_or_invalid_companion_is_a_failed_write_not_a_stale_recipe() {
    for bad in [
        None,
        Some(("primary".into(), false)),
        Some(("base".into(), true)),
    ] {
        let recipe = prepare_variants(|baseline| {
            if baseline {
                bad.clone()
            } else {
                Some(("primary".into(), true))
            }
        })
        .expect("a built primary must participate in persistence checks");
        assert!(recipe.verified_primary(|_| true).is_none());
    }
}

/// How [`Pending::build`]'s blob-only path ended.
#[derive(Debug, PartialEq, Eq)]
enum Settled<T> {
    /// Passed over for its blob and released: not built.
    LetGo,
    /// Built, or failed (`None`).
    Done(Option<T>),
}

/// The blob-only path. With `skip` the warm manifest passes the pipeline
/// over without describing it; otherwise `describe` builds, loads or passes
/// it over for its blob, returning what it built and whether it passed.
/// Passed over either way, it is released (`let_go`) only if no draw asked
/// meanwhile; if one did, it is built after all (`rebuild`) rather than
/// left unbuilt for the draw that waits on it.
fn settle_warm<T>(
    manifest_skips: bool,
    try_blob: impl FnOnce() -> (Option<T>, bool),
    let_go: impl FnOnce() -> bool,
    rebuild: impl FnOnce() -> Option<T>,
) -> Settled<T> {
    let (host, passed) = (!manifest_skips).then(try_blob).unwrap_or((None, true));
    match (passed, passed && let_go()) {
        (false, _) => Settled::Done(host),
        (true, true) => Settled::LetGo,
        (true, false) => Settled::Done(rebuild()),
    }
}

/// Which counters a passed-over pipeline adds to: blobs passed over, and
/// manifest skips when the manifest passed it. Only once it was actually
/// released; one a draw asked for meanwhile is counted as built.
fn pass_counts(skip: bool, released: bool) -> (bool, bool) {
    (released, skip && released)
}

/// Drops what this thread's previous description left for the warm
/// manifest, so what [`Pending::build`] notes belongs to this pipeline.
fn clear_last_description() {
    super::blobs::take_probed_key();
    super::blobs::take_last_blob_bytes();
    super::samplers::claim_own_run();
}

/// A title pipeline's identity across runs: each shader's stage and
/// container hash, then the described graphics state; the first 32 hex
/// digits of their BLAKE3.
pub(crate) fn described_key<'a>(
    stage_hashes: impl Iterator<Item = (&'a str, &'a str)>,
    state_text: &str,
) -> String {
    let mut digest = blake3::Hasher::default();
    stage_hashes.for_each(|(stage, hash)| {
        digest.update(stage.as_bytes()).update(hash.as_bytes());
    });
    digest.update(state_text.as_bytes());
    short_hex(digest)
}

/// As [`described_key`], describing `graphics` itself.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn key_of<'a>(
    stages: impl Iterator<Item = (&'a str, &'a str)>,
    state: Option<&TitleGraphics>,
) -> String {
    let text = state.map(TitleGraphics::describe).unwrap_or_default();
    described_key(stages, &text)
}

fn short_hex(hasher: blake3::Hasher) -> String {
    let mut text = hasher.finalize().to_hex().to_string();
    text.truncate(32);
    text
}

/// The key of the quad mask variant of the pipeline with `base_key`.
fn variant_key(base_key: &str) -> String {
    let mut digest = blake3::Hasher::default();
    digest.update(base_key.as_bytes()).update(b" quad mask");
    short_hex(digest)
}

pub(super) fn prepare_threads() -> (usize, Option<usize>) {
    (settings::thread_counts().1, settings::compile_stack_bytes())
}

/// Pipelines queued and not built yet.
pub(crate) fn waiting() -> u64 {
    TALLY.queued.load(Ordering::Relaxed)
}

/// Pipelines being built right now, by compile threads and title threads.
#[inline]
pub(crate) fn builds_running() -> u64 {
    TALLY.busy.load(Ordering::Relaxed) + TALLY.here_now.load(Ordering::Relaxed)
}

/// Lock-free Graphics (`[0]`) vs Compute (`[1]`) active build counts, queue depths,
/// and estimated resident driver shader-code bytes for the Extended F2 HUD.
#[inline]
pub(crate) fn hud_counts() -> ([u64; 2], [u64; 2], [u64; 2]) {
    let making = [
        TALLY.making_by_kind[0].load(Ordering::Relaxed),
        TALLY.making_by_kind[1].load(Ordering::Relaxed),
    ];
    let waiting = [
        TALLY.queued_by_kind[0].load(Ordering::Relaxed),
        TALLY.queued_by_kind[1].load(Ordering::Relaxed),
    ];
    let resident_bytes = [
        TALLY.resident_code_bytes[0].load(Ordering::Relaxed),
        TALLY.resident_code_bytes[1].load(Ordering::Relaxed),
    ];
    (making, waiting, resident_bytes)
}

/// The host pipeline, if built or built within this wait; the first ask
/// moves it to the front of the queue.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    let frame = crate::frame::frame_index();
    let first_ask = p.asked_in_frame().is_none()
        && p.first_ask
            .compare_exchange(NOT_ASKED, frame, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok();
    if first_ask {
        // Remembered for the next start: the variant is built with its base
        // pipeline, and a drawn graphics pipeline stays resident.
        if let Some(base) = &p.variant_of
            && !super::ui_prune::should_skip_ui_quad_variant(&base.shaders)
        {
            super::created::note_quad(base.run_key());
        }
        if !p.is_compute() {
            if let Some(reason) =
                super::ui_prune::prune_unreachable_ui_pso(&p.shaders, p.state.as_deref())
            {
                super::ui_prune::audit_pruned_pso_bound(p.run_key(), reason);
            }
            super::created::note_drawn(p.run_key());
            predict::activate(p);
            predict::enqueue_quad_for_drawn(p);
        }
    }
    // Fast-path O(1) promotion from the commit-budgeted resident PSO LRU before enqueueing.
    if p.built.get().is_none()
        && !p.is_compute()
        && let Some(cached) = resident::lru_take(p.run_key())
    {
        let code_bytes = resident_bytes(&cached.pipeline, cached.blob_bytes);
        if p.built.set(Some(cached.pipeline)).is_ok() {
            claim_lru_promotion_place(p);
            TALLY.resident_code_bytes[0].fetch_add(code_bytes, Ordering::Relaxed);
            TALLY.kept_graphics.fetch_add(1, Ordering::Relaxed);
            announce_built();
        }
        return p.built.get()?.as_ref();
    }
    if p.built.get().is_none() && p.allow_demand(monotonic_ms()) {
        // Include queueing and the no-worker inline fallback. Do not time
        // a warm lookup, or double-count the capped path inside waits.
        let presented = crate::queue::presented();
        let start = std::time::Instant::now();
        lanes::enqueue(p, lanes::ASKED);
        // When a base mesh pipeline misses into a real demand wait, immediately dispatch
        // its cached `quad` fade-mask variant on a second idle compile worker (`lanes::HOT`)
        // so RAGE's same-frame faded draw overlaps with the base compile instead of
        // stacking a back-to-back serial stall.
        if p.variant_of.is_none()
            && !p.is_compute()
            && p.state.is_some()
            && p.shaders.iter().any(|s| s.stage == "mesh")
            && !super::ui_prune::should_skip_ui_quad_variant(&p.shaders)
            && super::manifest::expected(&variant_key(p.run_key())).is_some()
        {
            let quad = shared(Pending::quad_of(p));
            if quad.built.get().is_none() && quad.prepare_exclusion().is_none() {
                lanes::enqueue(&quad, lanes::HOT);
            }
        }
        wait_as_planned(p, frame);
        let wait_us = start.elapsed().as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::PipelineWaitUs, wait_us);
        let ready = matches!(p.built.get(), Some(Some(_)));
        if wait_us >= 2_000 {
            tracing::info!(
                frame,
                presented,
                pipeline = p.run_key(),
                kind = p.prepare_kind(),
                wait_us,
                ready,
                "pipeline: demand wait"
            );
        } else {
            tracing::trace!(
                frame,
                presented,
                pipeline = p.run_key(),
                kind = p.prepare_kind(),
                wait_us,
                ready,
                "pipeline: demand wait"
            );
        }
    }
    p.built.get()?.as_ref()
}

/// Transitions a graphics/mesh `Pending` promoted directly from `RESIDENT_LRU` into
/// `lanes::TAKEN` under the queue lock, balancing `TALLY.queued` / `TALLY.queued_by_kind[0]`
/// via `progress::one_done(false)` whenever a queued/hot/asked lane entry is superseded so
/// stale worker discards can never leak `TALLY.queued` (stalling `predict::tick` or `all_made`).
fn claim_lru_promotion_place(p: &Pending) -> bool {
    let was_queued = {
        let _lanes = lanes::lock();
        let was = p.place.swap(lanes::TAKEN, Ordering::Relaxed);
        matches!(was, lanes::QUEUED | lanes::HOT | lanes::ASKED)
    };
    if was_queued {
        progress::one_done(false);
    }
    was_queued
}

#[test]
fn lru_promotion_balances_tally_queued_for_queued_hot_asked_and_preserves_idle_taken() {
    // Hold the queue lock across checks? No: `claim_lru_promotion_place` acquires `lanes::lock()`.
    // Verify exact delta on `TALLY.queued` and `TALLY.queued_by_kind[0]` across every prior state.
    for (initial_place, expect_decrement) in [
        (lanes::IDLE, false),
        (lanes::QUEUED, true),
        (lanes::HOT, true),
        (lanes::ASKED, true),
        (lanes::TAKEN, false),
    ] {
        let p = Pending::new(vec![], None);
        p.place.store(initial_place, Ordering::Relaxed);
        if expect_decrement {
            TALLY.queued.fetch_add(1, Ordering::Relaxed);
            TALLY.queued_by_kind[0].fetch_add(1, Ordering::Relaxed);
        }
        let q_before = TALLY.queued.load(Ordering::Relaxed);
        let k_before = TALLY.queued_by_kind[0].load(Ordering::Relaxed);

        let balanced = claim_lru_promotion_place(&p);
        assert_eq!(balanced, expect_decrement, "initial_place={initial_place}");
        assert_eq!(p.place.load(Ordering::Relaxed), lanes::TAKEN);
        let q_after = TALLY.queued.load(Ordering::Relaxed);
        let k_after = TALLY.queued_by_kind[0].load(Ordering::Relaxed);
        if expect_decrement {
            assert_eq!(q_after, q_before - 1);
            assert_eq!(k_after, k_before - 1);
        } else {
            assert_eq!(q_after, q_before);
            assert_eq!(k_after, k_before);
        }
    }
}

/// Monotonic 1-based millisecond clock for bounded cold-PSO drop timeouts.
#[inline]
fn monotonic_ms() -> u64 {
    static ORIGIN: OnceLock<std::time::Instant> = OnceLock::new();
    let origin = *ORIGIN.get_or_init(std::time::Instant::now);
    (origin.elapsed().as_millis().min(u128::from(u64::MAX - 1)) as u64) + 1
}

/// Pure check deciding whether a pipeline that previously deferred draws at `first_drop_ms`
/// (`0` = never deferred) has exceeded the bounded `timeout`.
#[inline]
pub(super) fn has_drop_timed_out(
    first_drop_ms: u64,
    now_ms: u64,
    timeout: Option<std::time::Duration>,
) -> bool {
    if first_drop_ms == 0 {
        return false;
    }
    let Some(limit) = timeout else {
        return false;
    };
    now_ms.saturating_sub(first_drop_ms) >= limit.as_millis() as u64
}

fn wait_as_planned(p: &Arc<Pending>, frame: u64) {
    wait_as_planned_with(
        p,
        frame,
        settings::wait_budget(),
        settings::drop_timeout(),
        settings::quad_variants_waited_for(),
    );
}

fn wait_as_planned_with(
    p: &Arc<Pending>,
    frame: u64,
    per_frame_cap: Option<std::time::Duration>,
    timeout: Option<std::time::Duration>,
    variants_waited_for: bool,
) {
    let now_ms = monotonic_ms();
    let timed_out = has_drop_timed_out(p.first_drop_ms.load(Ordering::Relaxed), now_ms, timeout);
    let plan = settings::plan_wait(
        p.loss_lasts(),
        p.variant_of.is_some(),
        timed_out,
        per_frame_cap,
        variants_waited_for,
    );
    match plan {
        // Under the 1 ms per-frame budget (or `PEGASUS_QUAD_VARIANT_WAIT=0`), quad mask
        // variants fall back seamlessly to the base pipeline while compiling in background.
        settings::WaitPlan::NoWait => {}
        settings::WaitPlan::Capped(cap) => {
            waits::capped(p, frame, cap);
            if p.built.get().is_none() {
                let _ = p.first_drop_ms.compare_exchange(
                    0,
                    monotonic_ms(),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
            }
        }
        // Compute, baked skin/decoration shaders, unbounded opt-out, or post-timeout escalation.
        settings::WaitPlan::Usual => waits::until_built(p, frame),
    }
}

/// The title's watchdog heartbeat is at `address` (`pegasus_loader`).
pub(crate) fn feed_watchdog_at(address: usize) {
    waits::heartbeat_at(address);
}

/// Every title pipeline, by key: a creation of one the list named, or a
/// second creation of the same, gets the one already queued or built.
static BY_KEY: Mutex<Option<HashMap<String, Arc<Pending>>>> = Mutex::new(None);

/// The pipeline standing for `candidate`'s key: the first one seen with it.
pub(crate) fn shared(candidate: Pending) -> Arc<Pending> {
    let mut table = BY_KEY
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let table = table.get_or_insert_with(HashMap::new);
    Arc::clone(
        table
            .entry(candidate.key.clone())
            .or_insert_with(|| Arc::new(candidate)),
    )
}

/// Queues `p` for the compile threads, unless it was released warm (its
/// first draw rebuilds it), has no shaders, is a pruned unreachable UI
/// permutation, or one of its shaders is skipped (`PEGASUS_SKIP_PIPELINES`).
fn offer(p: &Arc<Pending>, hot: bool) {
    let warm = p.released_warm.load(Ordering::Relaxed);
    if !warm
        && !p.shaders.is_empty()
        && super::skipped_shader(&p.shaders).is_none()
        && (hot
            || super::ui_prune::prune_unreachable_ui_pso(&p.shaders, p.state.as_deref()).is_none())
    {
        lanes::enqueue(p, if hot { lanes::HOT } else { lanes::QUEUED });
    }
}

/// First bind is a hint. Never start a new build or register a draw here.
pub(super) fn promote_bound(p: &Arc<Pending>) {
    if !p.is_compute() && p.place.load(Ordering::Relaxed) == lanes::QUEUED {
        lanes::promote(p);
    }
}

/// At the title's creation of a pipeline: the one with its key, queued.
/// The first creation queues the listed ones too.
pub(crate) fn created(fresh: Pending) -> Arc<Pending> {
    static LIST_STARTED: std::sync::Once = std::sync::Once::new();
    LIST_STARTED.call_once(progress::queue_listed);
    predict::note_title_create();
    TALLY.created[usize::from(fresh.is_compute())].fetch_add(1, Ordering::Relaxed);
    let p = shared(fresh);
    offer(&p, false);
    p
}

/// Whether the title is still held at its menu, getting no input
/// ([`progress`]).
#[inline]
pub fn input_held() -> bool {
    progress::holding()
}

/// Returns once nothing is queued or being built ([`progress`]).
#[inline]
pub fn block_until_built() {
    progress::all_made();
}

#[cfg(feature = "diagnostics")]
pub(crate) use diagnostics::{missing, note_dropped};

#[cfg(feature = "diagnostics")]
mod diagnostics {
    use super::Pending;

    /// The title's name for a shader (`PS_<name>_<hash>_Wrapped`), found in
    /// its container.
    fn title_name(code: &[u8]) -> Option<&str> {
        const SUFFIX: &[u8] = b"_Wrapped";
        let end = code.windows(SUFFIX.len()).position(|w| w == SUFFIX)? + SUFFIX.len();
        let is_name = |b: &u8| b.is_ascii_alphanumeric() || *b == b'_';
        let start = code[..end]
            .iter()
            .rposition(|b| !is_name(b))
            .map_or(0, |at| at + 1);
        std::str::from_utf8(code.get(start..end)?).ok()
    }

    fn names(p: &Pending) -> String {
        let parts: Vec<String> = p
            .shaders
            .iter()
            .map(|s| {
                format!(
                    "{} {} {}",
                    s.stage,
                    s.hash,
                    title_name(&s.console_code).unwrap_or("?")
                )
            })
            .collect();
        parts.join(", ")
    }

    /// A draw or dispatch with `p` was dropped while it was being built:
    /// the first is said at once with the shaders' names; the count and
    /// frames when it is built.
    pub(crate) fn note_dropped(dropped_for: &Pending) {
        let this_frame = crate::frame::frame_index();
        let mut drops = dropped_for
            .drops
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match drops.as_mut() {
            Some((count, _, last)) => {
                *count += 1;
                *last = this_frame;
            }
            None => {
                *drops = Some((1, this_frame, this_frame));
                drop(drops);
                tracing::debug!(
                    frame = this_frame,
                    lasting = dropped_for.loss_lasts(),
                    shaders = %names(dropped_for),
                    "pipeline: first draw or dispatch dropped while it is being built"
                );
            }
        }
    }

    pub(super) fn report_drops_after_build(p: &Pending) {
        let taken = p
            .drops
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some((count, first, last)) = taken {
            tracing::debug!(count, first, last, shaders = %names(p), "pipeline: built after draws or dispatches with it were dropped");
        }
    }

    /// Summarizes why `p` has no host pipeline yet (`"being made"`, translated
    /// stage failures joined by `" + "`, or `"refused ..."`), or `None` once built.
    pub(crate) fn missing(p: &Pending) -> Option<String> {
        use std::fmt::Write as _;

        match p.built.get() {
            None if p.retry_at_ms.load(super::Ordering::Acquire) != 0 => {
                Some(String::from("waiting to retry baseline companion"))
            }
            None => Some(String::from("being made")),
            Some(Some(_)) => None,
            Some(None) => {
                let mut detail = String::new();
                for shader in &p.shaders {
                    if matches!(shader.translated.get(), Some(None)) {
                        if !detail.is_empty() {
                            detail.push_str(" + ");
                        }
                        let _ = write!(detail, "{} {}", shader.stage, shader.hash);
                    }
                }
                if detail.is_empty() {
                    let _ = write!(detail, "refused {:?}", p.shaders);
                }
                Some(detail)
            }
        }
    }
}

#[cfg(test)]
mod test_support {
    use std::sync::{Arc, OnceLock};

    use super::super::Shader;
    use super::Pending;

    /// A pipeline with one shader of `stage`, named `name`.
    pub(super) fn one_shader(stage: &'static str, name: &str, bytes: usize) -> Arc<Pending> {
        let shader = Shader {
            stage,
            hash: String::from(name),
            console_code: vec![0u8; bytes],
            translated: OnceLock::new(),
            baseline: OnceLock::new(),
            masked: OnceLock::default(),
            mesh_pixel: OnceLock::new(),
            mesh_baseline: OnceLock::new(),
            mesh_masked: OnceLock::new(),
        };
        Arc::new(Pending::new(vec![Arc::new(shader)], None))
    }
}

#[cfg(test)]
mod cases;

#[cfg(test)]
mod pinned_tests;
