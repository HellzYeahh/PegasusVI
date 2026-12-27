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
use super::host::{HostPipeline, TitleGraphics};

mod boost;
mod lanes;
mod progress;
mod resident;
mod settings;
mod waits;
mod workers;

pub use resident::keep_pso_resident;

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
    /// Its identity across runs (shader containers and graphics state).
    key: String,
    /// The frame a draw or dispatch first asked for it; [`NOT_ASKED`] until then.
    first_ask: AtomicU64,
    /// Built with nobody asking and released, leaving its blob: the title's
    /// creation no longer queues it, its first draw does.
    released_warm: AtomicBool,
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
            key,
            first_ask: AtomicU64::new(NOT_ASKED),
            released_warm: AtomicBool::new(false),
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

    pub(super) fn prepare_stages(&self) -> &[Arc<Shader>] {
        &self.shaders
    }

    pub(super) fn prepare_exclusion(&self) -> Option<&'static str> {
        super::skipped_shader(&self.shaders)
            .map(|_| "PEGASUS_SKIP_PIPELINES")
            .or_else(|| settings::never_built(&self.shaders))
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
    pub(super) fn prepare_blob(&self) -> Option<String> {
        // Only submitted from Prepare after prepare_exclusion.
        super::blobs::take_probed_key();
        super::samplers::claim_own_run();
        let built = self.host_pipeline().is_some();
        let key = super::blobs::take_probed_key();
        let ephemeral = super::samplers::claim_own_run();
        key.filter(|_| built && !ephemeral)
    }

    fn host_pipeline(&self) -> Option<HostPipeline> {
        let Some(base) = &self.variant_of else {
            return HostPipeline::build(&self.shaders, self.state.as_deref(), false);
        };
        let variant = HostPipeline::build(&self.shaders, base.state.as_deref(), true);
        if let Some(pipeline) = &variant {
            tracing::debug!(shaders = ?self.shaders, pixel_stage_added = pipeline.pixel_stage_added, "quad mask variant built");
            #[cfg(feature = "diagnostics")]
            crate::draw::quad_variant_made(pipeline.pixel_stage_added);
        }
        variant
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
        let resident = compute || variant_kept || drawn_before || resident::keep_all_graphics();
        let warming = self.blob_only(resident);

        use super::manifest::{self, WarmChoice};
        let listed_blob = warming.then(|| manifest::expected(&self.key)).flatten();
        let blob_there = listed_blob.as_deref().is_some_and(super::blobs::on_disk);
        let mode_now = manifest::current_mode();
        let decision =
            manifest::warm_decision(mode_now, warming, listed_blob.is_some(), blob_there);
        let manifest_skips = decision == WarmChoice::Skip;

        let outcome = settle_warm(
            manifest_skips,
            || {
                clear_last_description();
                let (host, stepped_over) =
                    super::blobs::unless_on_disk(warming, || self.host_pipeline());
                let blob = super::blobs::take_probed_key();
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
                (host, stepped_over)
            },
            || self.let_go_if_unasked(resident),
            || {
                clear_last_description();
                let made = self.host_pipeline();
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
        let Settled::Done(host) = outcome else {
            announce_built();
            return;
        };
        if host.is_some() && self.let_go_if_unasked(resident) {
            super::blobs::take_last_blob_bytes();
            TALLY.released.fetch_add(1, Ordering::Relaxed);
            std::mem::drop(host);
        } else {
            let blob_bytes = super::blobs::take_last_blob_bytes();
            if host.is_some() {
                let code_bytes = if blob_bytes > 0 {
                    blob_bytes
                } else {
                    self.shaders
                        .iter()
                        .filter_map(|sh| sh.translated.get().and_then(|opt| opt.as_ref()))
                        .map(|tr| tr.host.dxil.len() as u64)
                        .sum()
                };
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
        if let Some(base) = &p.variant_of {
            super::created::note_quad(base.run_key());
        }
        if !p.is_compute() {
            super::created::note_drawn(p.run_key());
        }
    }
    if p.built.get().is_none() {
        lanes::enqueue(p, lanes::ASKED);
        wait_as_planned(p, frame);
    }
    p.built.get()?.as_ref()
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
/// first draw rebuilds it), has no shaders, or one of its shaders is
/// skipped (`PEGASUS_SKIP_PIPELINES`).
fn offer(p: &Arc<Pending>) {
    let warm = p.released_warm.load(Ordering::Relaxed);
    if !warm && !p.shaders.is_empty() && super::skipped_shader(&p.shaders).is_none() {
        lanes::enqueue(p, lanes::QUEUED);
    }
}

/// At the title's creation of a pipeline: the one with its key, queued.
/// The first creation queues the listed ones too.
pub(crate) fn created(fresh: Pending) -> Arc<Pending> {
    static LIST_STARTED: std::sync::Once = std::sync::Once::new();
    LIST_STARTED.call_once(progress::queue_listed);
    TALLY.created[usize::from(fresh.is_compute())].fetch_add(1, Ordering::Relaxed);
    let p = shared(fresh);
    offer(&p);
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
