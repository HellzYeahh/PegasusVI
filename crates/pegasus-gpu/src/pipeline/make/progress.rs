//! The startup batch: queueing what earlier runs listed, holding the title
//! at its menu until the queue has drained, the progress bar across the
//! top of the picture, and the summary lines when a batch is done.
//!
//! The title creates its first pipelines in its opening seconds, before
//! its menu; from then on the compile threads have the whole listed set,
//! including the second batch the title itself creates only when its world
//! loads. The menu's own first batch (58,003 graphics pipelines once) is
//! created within 4 s of the first creation, far faster than it can be
//! built, so a queue that has stayed empty for [`EMPTY_FOR`] with the list
//! fully queued has nothing more coming before a button is pressed. The
//! hold happens once; pipelines created later are built beside the title.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::{Pending, TALLY, resident, settings};

const EMPTY_FOR: Duration = Duration::from_secs(3);
/// How often the progress thread looks when idle or holding.
const TICK_EVERY: Duration = Duration::from_millis(250);
/// Tighter polling interval while background predictive warming has queued items.
const TICK_EVERY_PREDICT: Duration = Duration::from_millis(20);
/// After the hold, batches smaller than this get no bar: a handful built
/// in play would only flash it.
const BAR_FROM: u64 = 10;

static HOLDING: AtomicBool = AtomicBool::new(false);
static LIST_QUEUED: AtomicBool = AtomicBool::new(false);
/// The title stands in [`all_made`]; its watchdog is fed meanwhile.
static AT_RENDER_PHASES: AtomicBool = AtomicBool::new(false);

// Only admit speculative work once world-load compilation and its trim
// have finished. Without the title hook, stick to normal priorities.
static RENDER_READY: AtomicBool = AtomicBool::new(false);

/// Returns `true` once world-load render-phase compilation has completed and active
/// gameplay is running (used by `pipeline_jobs` to pass loading screens through at
/// full speed while isolating runtime PSO compiles off RAGE's Queue-0 frame workers).
#[inline]
pub fn gameplay_active() -> bool {
    RENDER_READY.load(Ordering::Acquire) && !holding() && !title_waits_for_all()
}

pub(super) fn can_predict() -> bool {
    RENDER_READY.load(Ordering::Acquire)
        && !holding()
        && !title_waits_for_all()
        && LIST_QUEUED.load(Ordering::Acquire)
        && !super::super::dxcache_trim::in_progress()
}

pub(super) fn holding() -> bool {
    HOLDING.load(Ordering::Relaxed)
}

pub(super) fn title_waits_for_all() -> bool {
    AT_RENDER_PHASES.load(Ordering::Relaxed)
}

/// One queued pipeline came out built (by a compile or a title thread).
pub(super) fn one_done(is_compute: bool) {
    TALLY.finished.fetch_add(1, Ordering::Relaxed);
    let slot = &TALLY.queued_by_kind[usize::from(is_compute)];
    let mut cur = slot.load(Ordering::Relaxed);
    while cur > 0 {
        match slot.compare_exchange_weak(cur, cur - 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
    if TALLY.queued.fetch_sub(1, Ordering::Relaxed) == 1 {
        report_drained();
    }
}

/// Returns once nothing is queued or being built. Called on the title
/// thread at the end of the routine that builds its render phases
/// (`frame_render_phases_create`), where the title waits for all its own
/// pipeline jobs. That routine creates the second batch (some 23,500
/// pipelines) after start is pressed; creation returns at once here, so
/// without this the world started 23 s later with the batch unbuilt. With a
/// list from earlier runs the queue is empty by then.
pub(super) fn all_made() {
    let began = Instant::now();
    let queued_then = TALLY.queued.load(Ordering::Relaxed);
    super::waits::start_feeding();
    {
        // Serialize the idle check and queue insertion against the start
        // of a new phase. Never hold this lock during drain or DXCache trim.
        let _lanes = super::lanes::lock();
        AT_RENDER_PHASES.store(true, Ordering::Relaxed);
        RENDER_READY.store(false, Ordering::Release);
    }
    while TALLY.queued.load(Ordering::Relaxed) != 0 {
        std::thread::sleep(Duration::from_millis(50));
    }
    AT_RENDER_PHASES.store(false, Ordering::Relaxed);
    tracing::info!(
        queued_then,
        ms = began.elapsed().as_millis() as u64,
        "pipelines: render phases built; the title was held until every queued pipeline was built"
    );
    // Trim cold driver shader-cache mapped pages accumulated during render-phase PSO loads
    // asynchronously so we never delay the title thread returning to world load.
    if super::super::dxcache_trim::enabled() {
        let trim = std::thread::Builder::new()
            .name("pegasus-dxcache-trim".into())
            .spawn(|| {
                let _ = super::super::dxcache_trim::trim_cold_shader_caches("post-render-phases");
                RENDER_READY.store(true, Ordering::Release);
            });
        if trim.is_ok() {
            return;
        }
    }
    RENDER_READY.store(true, Ordering::Release);
}

/// At the title's first pipeline creation: queue everything earlier runs
/// listed, on a thread of its own, and start the progress thread. Quad mask
/// variants are queued only for keys whose variant a draw asked for before:
/// many pipelines share targets with fading draws but never use the mask.
pub(super) fn queue_listed() {
    let tier = settings::effective_prewarm_tier(settings::prewarm_tier(), settings::preload_run());
    HOLDING.store(tier != settings::PrewarmTier::Off, Ordering::Relaxed);
    let thread = std::thread::Builder::new().name("pegasus-pipelines-listed".into()).spawn(move || {
        let began = Instant::now();
        // Always load the warm manifest so on-demand draws hit pre-warmed disk blobs cleanly
        // regardless of startup prewarm tier.
        super::super::manifest::read_in();
        let want_variant = super::super::created::quads();
        let drawn_keys = super::super::created::drawn();
        let keep_all = resident::keep_all_graphics();
        // [0] = queued pipelines, [1] = queued quad variants, [2] = deferred by Smart/Fast/Off tier,
        // [3] = pruned unreachable Scaleform/UI permutations.
        let mut counted = [0u64; 4];
        // What is read here also seeds the first save of the list
        // (`created::seed`), so the blob writer never truncates `created-pipelines.bin`
        // even when `Smart` / `Fast` / `Off` skips eager startup queueing.
        let outcome = super::super::blobs::cache_root().map(|dir| {
            super::super::created::read_catalog(dir, |listed| {
                let p = super::shared(listed);
                let is_drawn = drawn_keys.contains(p.run_key());
                if !is_drawn
                    && super::super::ui_prune::prune_unreachable_ui_pso(
                        &p.shaders,
                        p.state.as_deref(),
                    )
                    .is_some()
                {
                    counted[3] += 1;
                    return p;
                }
                let queue_now = settings::should_prewarm_listed(
                    tier,
                    p.is_compute(),
                    p.loss_lasts(),
                    is_drawn,
                    keep_all,
                );
                if queue_now {
                    super::offer(&p, is_drawn && !settings::preload_run());
                    counted[0] += 1;
                    if p.state.is_some()
                        && !super::super::ui_prune::should_skip_ui_quad_variant(&p.shaders)
                    {
                        if want_variant.contains(p.run_key()) {
                            super::offer(
                                &super::shared(Pending::quad_of(&p)),
                                !settings::preload_run(),
                            );
                            counted[1] += 1;
                        } else if is_drawn
                            && !settings::preload_run()
                            && p.shaders.iter().any(|s| s.stage == "mesh")
                        {
                            // Proactively warm quad fade variants of previously drawn
                            // mesh pipelines in background Priority 0 before a fade draw hits.
                            super::predict::seed_drawn_quad(super::shared(Pending::quad_of(&p)));
                        }
                    }
                } else {
                    super::predict::remember(&p);
                    counted[2] += 1;
                }
                p
            })
        });
        let missing_shader = match outcome {
            Some(Ok(listing)) => {
                let missing = listing.missing_shader;
                super::super::created::seed(listing);
                missing
            }
            Some(Err(error)) => {
                tracing::warn!(%error, "pipelines: the list of earlier creations could not be read");
                0
            }
            None => 0,
        };
        tracing::info!(
            tier = tier.as_str(),
            listed = counted[0] + counted[2] + counted[3] + missing_shader,
            queued = counted[0],
            deferred_by_tier = counted[2],
            pruned_ui = counted[3],
            quad_variants = counted[1],
            no_stored_shader = missing_shader,
            ms = began.elapsed().as_millis() as u64,
            "pipelines: earlier runs' creations processed"
        );
        LIST_QUEUED.store(true, Ordering::Relaxed);
    });
    if let Err(error) = thread {
        tracing::warn!(%error, "pipelines: no thread to queue the listed ones");
        LIST_QUEUED.store(true, Ordering::Relaxed);
    }
    start_bar();
}

/// The thread that draws the bar, ends the hold, and samples commit.
fn start_bar() {
    let thread = std::thread::Builder::new()
        .name("pegasus-pipelines-progress".into())
        .spawn(|| {
            let mut batch_start = TALLY.finished.load(Ordering::Relaxed);
            let mut drained_at = None::<Instant>;
            let mut on_screen: Option<(u64, u64)> = None;
            let mut commit = resident::Watch::start();
            loop {
                let fast_predict = !holding() && super::predict::has_pending_work();
                if fast_predict {
                    super::predict::wait_for_tick(TICK_EVERY_PREDICT);
                } else {
                    std::thread::sleep(TICK_EVERY);
                }
                commit.tick();
                let queued = TALLY.queued.load(Ordering::Relaxed);
                let pred_active = super::predict::active_count();
                let external_queued = queued.saturating_sub(pred_active);
                let done = TALLY
                    .finished
                    .load(Ordering::Relaxed)
                    .saturating_sub(batch_start);
                let total = done + external_queued;
                let held = holding();
                if external_queued != 0 {
                    drained_at = None;
                } else {
                    let since = *drained_at.get_or_insert_with(Instant::now);
                    if held
                        && queued == 0
                        && LIST_QUEUED.load(Ordering::Relaxed)
                        && since.elapsed() >= EMPTY_FOR
                    {
                        end_hold(done);
                    }
                    if !holding() {
                        batch_start = TALLY.finished.load(Ordering::Relaxed);
                        if on_screen.take().is_some() {
                            crate::overlay::clear_top_card()
                        }
                        // Background predictive warming stays silent (never flashes the
                        // top-screen compile bar during gameplay).
                        super::predict::tick();
                        continue;
                    }
                }
                if (held || total >= BAR_FROM) && on_screen != Some((done, total)) {
                    on_screen = Some((done, total));
                    crate::overlay::pin_top_card(bar(done, total));
                }
            }
        });
    if let Err(error) = thread {
        tracing::warn!(%error, "pipelines: no progress thread, so the title is not held at its menu");
        HOLDING.store(false, Ordering::Relaxed);
    }
}

fn end_hold(done: u64) {
    HOLDING.store(false, Ordering::Relaxed);
    let (cache_hits, cache_misses) = crate::shader_cache::counts();
    // Thread-seconds summed over all threads since start, so they exceed
    // wall time with threads running side by side.
    let seconds = |ns: &AtomicU64| ns.load(Ordering::Relaxed) as f64 / 1e9;
    let blobs = blob_counts();
    let translation_wait_s = seconds(&super::super::TRANSLATION_NS[1]);
    tracing::info!(
        built = done,
        resident_graphics = TALLY.kept_graphics.load(Ordering::Relaxed),
        loaded_with_blob = blobs.loaded,
        skipped_with_blob = blobs.skipped,
        created_without_blob = blobs.compiled,
        manifest_skipped = super::super::manifest::WARM_SKIPS.load(Ordering::Relaxed),
        translating_s = format_args!("{:.1}", seconds(&super::super::TRANSLATION_NS[0])),
        waiting_for_translations_s = format_args!("{translation_wait_s:.1}"),
        compile_threads_building_s = format_args!("{:.1}", seconds(&TALLY.build_ns)),
        queue_peak = TALLY.run_peak.load(Ordering::Relaxed),
        blob_writer_queue_peak = super::super::blobs::writes_peak(),
        shader_cache_hits = cache_hits,
        shader_cache_misses = cache_misses,
        priority_raises = TALLY.raises.load(Ordering::Relaxed),
        "pipelines: every queued one is built; the title gets its input"
    );
    if settings::preload_run() {
        finish_preload(done);
    }
    // We are already on the background `pegasus-pipelines-progress` thread: trim cold
    // NVIDIA/AMD/Intel DXCache mapped sections now that initial startup preload is done.
    let _ = super::super::dxcache_trim::trim_cold_shader_caches("post-preload");
}

/// The bar: a caption with the count at the right, and a meter under it.
fn bar(done: u64, total: u64) -> crate::overlay::Card {
    use crate::overlay as ui;
    const WIDTH: u16 = 40;
    const AMBER: [u8; 3] = [229, 184, 105];
    let caption = pegasus_core::i18n::text("overlay.compiling_pipelines");
    let count = format!("{done} / {total}");
    let count_at = WIDTH.saturating_sub(pegasus_core::i18n::display_width(&count) as u16);
    let fill = match total {
        0 => u16::MAX,
        _ => (done * u64::from(u16::MAX) / total) as u16,
    };
    let caption_span = ui::Piece {
        column: 0,
        text: caption.into(),
        tone: ui::Shade::Text,
    };
    let count_span = ui::Piece {
        column: count_at,
        text: count,
        tone: ui::Shade::Value,
    };
    let text_row = ui::Line {
        look: ui::RowStyle::Body,
        pieces: vec![caption_span, count_span],
    };
    let meter = ui::RowStyle::Meter {
        parts: vec![(fill, AMBER)],
        mark: None,
        thick: 5,
    };
    let meter_row = ui::Line {
        look: meter,
        pieces: Vec::new(),
    };
    ui::Card {
        columns: WIDTH,
        rows: vec![text_row, meter_row],
    }
}

/// A preload run (`PEGASUS_PRELOAD=1`) builds what the list names, saves
/// the list, waits for the blob writer (`PEGASUS_PRELOAD_FLUSH_S`, default
/// 120 s at most) and exits before any input, so the next start finds
/// everything on disk.
fn finish_preload(done: u64) {
    super::super::blobs::write_catalogs();
    let raw = pegasus_core::env::var("PEGASUS_PRELOAD_FLUSH_S").ok();
    let limit = Duration::from_secs(settings::flush_seconds(raw.as_deref()));
    let began = Instant::now();
    while !settings::writer_drained(super::super::blobs::unwritten(), began.elapsed(), limit) {
        std::thread::sleep(Duration::from_millis(100));
    }
    tracing::info!(
        built = done,
        blobs_unwritten = super::super::blobs::unwritten(),
        "pipelines: preload finished, exiting"
    );
    std::process::exit(0);
}

/// The queue ran dry after a batch of ten or more: one summary line.
fn report_drained() {
    if TALLY.batch_peak.swap(0, Ordering::Relaxed) < 10 {
        return;
    }
    let read = |n: &AtomicU64| n.load(Ordering::Relaxed);
    let blobs = blob_counts();
    let short = &super::waits::SHORT_EPISODES;
    let resident_gb = crate::host::resident_private_bytes() as f64 / 1e9;
    tracing::debug!(
        compiled = blobs.compiled,
        loaded = blobs.loaded,
        built_by_title_threads = read(&TALLY.made_here),
        kept_graphics = read(&TALLY.kept_graphics),
        kept_compute = read(&TALLY.kept_compute),
        released_unasked = read(&TALLY.released),
        passed_over_blob_on_disk = blobs.skipped,
        created_graphics = read(&TALLY.created[0]),
        created_compute = read(&TALLY.created[1]),
        short_wait_episodes = read(&short[0]),
        short_wait_episode_ms = read(&short[1]),
        watchdog_feeds = read(&super::waits::FEED_COUNT),
        resident_gb = format_args!("{resident_gb:.1}"),
        compile_threads_idle_s = read(&TALLY.idle_ns) / 1_000_000_000,
        compile_threads_building_s = read(&TALLY.build_ns) / 1_000_000_000,
        translating_s = read(&super::super::TRANSLATION_NS[0]) / 1_000_000_000,
        waiting_for_translations_s = read(&super::super::TRANSLATION_NS[1]) / 1_000_000_000,
        "pipelines: queue drained"
    );
}

/// The blob cache's counts: compiled anew, loaded, and passed over.
struct BlobCounts {
    compiled: u64,
    loaded: u64,
    skipped: u64,
}

fn blob_counts() -> BlobCounts {
    use super::super::blobs;
    BlobCounts {
        compiled: blobs::MADE.load(Ordering::Relaxed),
        loaded: blobs::LOADED.load(Ordering::Relaxed),
        skipped: blobs::WARM_PASSED.load(Ordering::Relaxed),
    }
}
