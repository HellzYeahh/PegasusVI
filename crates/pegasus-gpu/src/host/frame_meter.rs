//! What the presenter measures at every present: the profiler's plots, the frame rate in the
//! window's caption every second, and the report lines (every second, and every five seconds).
//!
//! The counters read here belong to the rest of the layer. Most are taken (swapped to 0) by the
//! line that reports them, so the order of the reads below is the order of the lines.
//!
//! `tools/bench_gate/bench_parse.py` reads two of these lines: the frame line (under the
//! target `pegasus_gpu::host`, from "fps," to "indirect") and the start of the line of times
//! between presents. Their wording stays as that script expects.

use std::time::{Duration, Instant};

use super::*;
use crate::{cardzones, hostmem, overlay, reflex, shadow};
#[cfg(feature = "diagnostics")]
use crate::{descriptor, shows};

/// The counters plotted at each present, by their place in [`ProfilerPlots::read`]'s array.
/// The copy statistics' counters are read in diagnostics builds only; other builds keep their
/// places, at 0.
#[derive(Clone, Copy)]
#[repr(usize)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
enum Counter {
    Draws,
    Dispatches,
    DrawsDropped,
    Submissions,
    PreparingUs,
    CardWaitUs,
    CopyUs,
    CopyBytes,
    CopyBackUs,
    CopyBackBytes,
    TitleCopies,
    TitleCopyBytes,
    Refreshes,
    RefreshBytes,
    ListCalls,
    ListNs,
    WatchUs,
}

/// How many counters [`ProfilerPlots`] follows.
const COUNTERS: usize = Counter::WatchUs as usize + 1;

/// The counters the one-second lines take (reset to 0).
const TAKEN_EACH_SECOND: [Counter; 7] = [
    Counter::DrawsDropped,
    Counter::PreparingUs,
    Counter::CardWaitUs,
    Counter::CopyUs,
    Counter::CopyBytes,
    Counter::CopyBackUs,
    Counter::CopyBackBytes,
];

/// The counters the diagnostics report lines (every five seconds) take.
#[cfg(feature = "diagnostics")]
const TAKEN_BY_REPORT: [Counter; 7] = [
    Counter::TitleCopies,
    Counter::TitleCopyBytes,
    Counter::Refreshes,
    Counter::RefreshBytes,
    Counter::ListCalls,
    Counter::ListNs,
    Counter::WatchUs,
];

/// The profiler's plots (`pegasus_tracy`), made at every present: the time since the present
/// before, and how much each counter grew since then. A counter some line took starts from 0.
struct ProfilerPlots {
    last_present: Option<Instant>,
    previous: [u64; COUNTERS],
}

/// How much each counter grew from `before` to `now`; a counter that went back reads 0.
fn growth(now: &[u64; COUNTERS], before: &[u64; COUNTERS]) -> [f64; COUNTERS] {
    std::array::from_fn(|slot| now[slot].saturating_sub(before[slot]) as f64)
}

impl ProfilerPlots {
    fn new() -> Self {
        ProfilerPlots {
            last_present: None,
            previous: Self::read(),
        }
    }

    /// The counters now; all 0 in a build without the profiler.
    fn read() -> [u64; COUNTERS] {
        let mut counts = [0u64; COUNTERS];
        let profiling = pegasus_tracy::ON;
        if !profiling {
            return counts;
        }
        let mut put = |counter: Counter, value: u64| counts[counter as usize] = value;
        put(Counter::Draws, crate::draw::drawn());
        put(Counter::Dispatches, crate::draw::dispatched());
        put(Counter::DrawsDropped, crate::draw::drops_so_far());
        put(Counter::Submissions, STARTED.load(Ordering::Relaxed));
        put(
            Counter::PreparingUs,
            SUBMISSION_US[0].load(Ordering::Relaxed),
        );
        put(
            Counter::CardWaitUs,
            SUBMISSION_US[1].load(Ordering::Relaxed),
        );
        put(Counter::CopyUs, PREPARING[0].load(Ordering::Relaxed));
        put(Counter::CopyBytes, PREPARING[1].load(Ordering::Relaxed));
        put(Counter::CopyBackUs, COPY_BACK[0].load(Ordering::Relaxed));
        put(Counter::CopyBackBytes, COPY_BACK[1].load(Ordering::Relaxed));
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C as Stat, count as stat};
            put(Counter::TitleCopies, stat(Stat::Copies));
            put(Counter::TitleCopyBytes, stat(Stat::CopyBytes));
            put(Counter::Refreshes, stat(Stat::Refreshes));
            put(Counter::RefreshBytes, stat(Stat::RefreshBytes));
            put(Counter::ListCalls, stat(Stat::RecordCalls));
            put(Counter::ListNs, stat(Stat::RecordNs));
            put(Counter::WatchUs, stat(Stat::WatchUs));
        }
        counts
    }

    /// ProfilerPlots one presented frame.
    fn plot_frame(&mut self) {
        let profiling = pegasus_tracy::ON;
        if !profiling {
            return;
        }
        let now = Self::read();
        let grew = growth(&now, &self.previous);
        self.previous = now;
        let presented_at = Instant::now();
        if let Some(before) = self.last_present.replace(presented_at) {
            pegasus_tracy::plot!(
                "frame ms",
                presented_at.duration_since(before).as_secs_f64() * 1e3
            );
        }
        let of = |counter: Counter| grew[counter as usize];
        pegasus_tracy::plot!("draws", of(Counter::Draws));
        pegasus_tracy::plot!("dispatches", of(Counter::Dispatches));
        pegasus_tracy::plot!("draws dropped", of(Counter::DrawsDropped));
        let pipelines_in_making = crate::pipeline::making();
        pegasus_tracy::plot!("pipelines being made", pipelines_in_making as f64);
        pegasus_tracy::plot!("submissions", of(Counter::Submissions));
        pegasus_tracy::plot!("submissions: preparing ms", of(Counter::PreparingUs) / 1e3);
        pegasus_tracy::plot!(
            "submissions: waiting for the card ms",
            of(Counter::CardWaitUs) / 1e3
        );
        pegasus_tracy::plot!("copies ms", of(Counter::CopyUs) / 1e3);
        pegasus_tracy::plot!("copies MB", of(Counter::CopyBytes) / 1e6);
        pegasus_tracy::plot!("copying back ms", of(Counter::CopyBackUs) / 1e3);
        pegasus_tracy::plot!("copying back MB", of(Counter::CopyBackBytes) / 1e6);
        #[cfg(feature = "diagnostics")]
        {
            pegasus_tracy::plot!("title copies", of(Counter::TitleCopies));
            pegasus_tracy::plot!("title copies MB", of(Counter::TitleCopyBytes) / 1e6);
            pegasus_tracy::plot!("refreshes", of(Counter::Refreshes));
            pegasus_tracy::plot!("refreshes MB", of(Counter::RefreshBytes) / 1e6);
            pegasus_tracy::plot!("list calls", of(Counter::ListCalls));
            pegasus_tracy::plot!("list calls ms", of(Counter::ListNs) / 1e6);
            pegasus_tracy::plot!("write-watch askings ms", of(Counter::WatchUs) / 1e3);
        }
    }

    /// A line took (reset to 0) the counters `taken`: they grow from 0 again.
    fn restart(&mut self, taken: &[Counter]) {
        for &counter in taken {
            self.previous[counter as usize] = 0;
        }
    }
}

/// The spread of the times between presents, in milliseconds.
#[derive(PartialEq, Debug)]
struct PresentSpread {
    frames: usize,
    /// Shortest, median, 95th and 99th percentile, longest.
    times: [f64; 5],
    /// Of the changes from one time to the next: median, 95th percentile, largest.
    changes: [f64; 3],
}

/// The value at `share` (0 to 1) of `sorted`, a list of microseconds, in milliseconds: the
/// element at the nearest index.
fn at_share(sorted: &[u32], share: f64) -> f64 {
    let last = (sorted.len() - 1) as f64;
    f64::from(sorted[(last * share).round() as usize]) / 1e3
}

/// The spread of `intervals` (microseconds between presents, in order), or `None` for fewer
/// than two. Sorts `intervals` in place.
fn present_spread(intervals: &mut [u32]) -> Option<PresentSpread> {
    if intervals.len() < 2 {
        return None;
    }
    let mut changes: Vec<u32> = intervals
        .windows(2)
        .map(|pair| pair[0].abs_diff(pair[1]))
        .collect();
    intervals.sort_unstable();
    changes.sort_unstable();
    Some(PresentSpread {
        frames: intervals.len(),
        times: [0.0, 0.5, 0.95, 0.99, 1.0].map(|share| at_share(intervals, share)),
        changes: [0.5, 0.95, 1.0].map(|share| at_share(&changes, share)),
    })
}

/// Text a thread of ours puts in the window's caption, newest first come.
///
/// Setting a window's text waits for the thread that owns the window (a title thread, which may
/// not pump messages for a while), so presenting never does it itself. It leaves the newest
/// text here, and the caption thread sets whatever it finds when it is free.
static CAPTION_WAITING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);

fn hand_caption_over(window: HWND, text: Vec<u16>) {
    static CAPTION_THREAD: std::sync::Once = std::sync::Once::new();
    *CAPTION_WAITING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some((window.0 as usize, text));
    CAPTION_THREAD.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("pegasus-caption".into())
            .spawn(|| {
                loop {
                    let waiting = CAPTION_WAITING
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .take();
                    let Some((window, text)) = waiting else {
                        std::thread::sleep(Duration::from_millis(100));
                        continue;
                    };
                    // SAFETY: a window handle (a closed window only fails the call) and a text
                    // ending in NUL.
                    unsafe {
                        let _ = SetWindowTextW(HWND(window as *mut _), PCWSTR(text.as_ptr()));
                    }
                }
            });
    });
}

/// The frame rate and the report lines, counted at every present.
pub(super) struct Meter {
    /// Start of the current one-second window, and the frames and draws in it so far.
    window_start: Instant,
    window_frames: u32,
    draws_at_start: u64,
    /// Frames since the last copy statistics line (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    frames_since_copy_stats: u64,
    /// When the five-second report last went out.
    reported_at: Instant,
    /// When the previous frame was presented, and the microseconds between presents since the
    /// last report ([`Meter::report_present_spread`]).
    previous_present: Option<Instant>,
    present_gaps: Vec<u32>,
    /// Per-frame delta state for the 300-frame `diag_snapshot` frametime ring buffer.
    ring_last_draws: u64,
    ring_last_dropped: u64,
    ring_last_gpu_ms: f32,
    /// Previous 1 Hz cumulative Omnissiah Frame Graph counters for live F2 HUD rates.
    prev_fg_counters: [u64; 4],
    /// Monotonic `CardClock` idle microseconds observed at the previous present, for Chronos.
    prev_card_idle_us: u64,
    /// The window's own caption, read once, that the frame rate is appended to.
    own_caption: Option<Vec<u16>>,
    plots: ProfilerPlots,
}

/// What one second of frames gave.
struct Second {
    frames: f64,
    fps: f64,
    ms_per_frame: f64,
    draws_per_frame: f64,
}

impl Meter {
    pub(super) fn start() -> Self {
        let started = Instant::now();
        let prev_fg_counters = Self::read_fg_cumulative();
        Meter {
            window_start: started,
            window_frames: 0,
            draws_at_start: crate::draw::drawn(),
            #[cfg(feature = "diagnostics")]
            frames_since_copy_stats: 0,
            reported_at: started,
            previous_present: None,
            present_gaps: Vec::new(),
            ring_last_draws: crate::draw::drawn(),
            ring_last_dropped: crate::draw::drops_so_far(),
            ring_last_gpu_ms: f32::NAN,
            prev_fg_counters,
            prev_card_idle_us: total_idle_us(),
            own_caption: None,
            plots: ProfilerPlots::new(),
        }
    }

    fn read_fg_cumulative() -> [u64; 4] {
        if !pegasus_framegraph::framegraph_enabled() {
            return [0; 4];
        }
        let fg = pegasus_framegraph::snapshot_cumulative();
        let mega = crate::omnissiah_mega_indirect::cumulative_telemetry_snapshot();
        let rt = crate::rt::superbatch_telemetry_snapshot();
        [
            fg.dag_waves_packed,
            fg.parallel_replay_lists,
            mega.mega_draws_collapsed
                .saturating_sub(mega.mega_batches_out),
            rt.blases_fused,
        ]
    }

    /// Logs the spread of the times between the title's presents since the last such line, each
    /// taken when the present call returned. The frame line's average hides how evenly frames
    /// reach the screen. The title moves its world by how long its previous frame took, so
    /// motion looks uneven where one time differs from the next: hence the changes too.
    fn report_present_spread(&mut self) {
        let mut intervals = std::mem::take(&mut self.present_gaps);
        if let Some(spread) = present_spread(&mut intervals) {
            let [shortest, median, p95, p99, longest] = spread.times;
            let [change_median, change_p95, change_largest] = spread.changes;
            tracing::info!(
                target: "pegasus_gpu::host",
                "times between presents over {} frames: shortest {shortest:.1} ms, median \
                 {median:.1}, 95th percentile {p95:.1}, 99th {p99:.1}, longest {longest:.1}; from \
                 each time to the next it changed by: median {change_median:.1} ms, 95th \
                 percentile {change_p95:.1}, most {change_largest:.1}",
                spread.frames,
            );
        }
        // Keep the allocation for the next five seconds.
        intervals.clear();
        self.present_gaps = intervals;
    }

    /// Counts one presented frame into the window `window`'s caption and the report lines.
    pub(super) fn frame(&mut self, window: HWND) {
        let presented_at = Instant::now();
        let dt_ms = if let Some(before) = self.previous_present.replace(presented_at) {
            let micros = presented_at.duration_since(before).as_micros();
            self.present_gaps
                .push(micros.min(u128::from(u32::MAX)) as u32);
            micros as f32 / 1000.0
        } else {
            0.0
        };
        let draws_now = crate::draw::drawn();
        let dropped_now = crate::draw::drops_so_far();
        let frame_draws = draws_now
            .saturating_sub(self.ring_last_draws)
            .min(u64::from(u32::MAX)) as u32;
        let frame_dropped = dropped_now
            .saturating_sub(self.ring_last_dropped)
            .min(u64::from(u32::MAX)) as u32;
        self.ring_last_draws = draws_now;
        self.ring_last_dropped = dropped_now;
        let frame_seq = crate::queue::presented();
        crate::diag_snapshot::record_frame_sample(
            frame_seq,
            dt_ms,
            frame_draws,
            frame_dropped,
            self.ring_last_gpu_ms,
        );
        let _ = crate::stall_prof::on_present_frame(frame_seq, dt_ms, frame_draws);
        #[cfg(feature = "diagnostics")]
        {
            let token = crate::frame::frame_index();
            tracing::trace!(target: "pegasus_gpu::frame", token, "present: counted");
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        self.window_frames += 1;
        #[cfg(feature = "diagnostics")]
        {
            self.frames_since_copy_stats += 1;
        }
        self.plots.plot_frame();
        crate::hud_telemetry::note_present_frame();
        overlay::perf::frame();
        cardzones::frame();

        // Mark frame submission burst inactive once Present completes so Chronos
        // never extends Ring-3 hot spin across inter-frame idle intervals.
        crate::chronos::mark_frame_submission_active(false);
        let idle_now_us = total_idle_us();
        let idle_delta_ms = idle_now_us.saturating_sub(self.prev_card_idle_us) as f64 / 1000.0;
        self.prev_card_idle_us = idle_now_us;
        let frame_ms = f64::from(dt_ms);
        if frame_ms > 0.0 {
            if let Some((unsent_ms, between_lists_ms, gpu_active_ms)) =
                cardzones::latest_chronos_timing()
            {
                crate::chronos::record_frame(crate::chronos::ChronosFrameSample {
                    not_yet_sent_ms: unsent_ms,
                    between_lists_ms,
                    gpu_active_ms,
                    frame_ms,
                });
            } else if has_observed_gpu_work() {
                let active_est_ms = (frame_ms - idle_delta_ms).max(0.0);
                crate::chronos::record_frame(crate::chronos::ChronosFrameSample {
                    not_yet_sent_ms: idle_delta_ms,
                    between_lists_ms: idle_delta_ms,
                    gpu_active_ms: active_est_ms,
                    frame_ms,
                });
            }
        }

        let window_length = self.window_start.elapsed();
        if window_length < Duration::from_secs(1) {
            return;
        }
        let second = self.close_window(window_length);
        self.report_second(&second);
        self.show_rate_in_caption(window, &second);
    }

    /// Ends the one-second window that lasted `length`, and starts the next.
    fn close_window(&mut self, length: Duration) -> Second {
        let draws_now = crate::draw::drawn();
        let frames = f64::from(self.window_frames);
        let ended = Second {
            frames,
            fps: frames / length.as_secs_f64(),
            ms_per_frame: length.as_secs_f64() * 1000.0 / frames,
            draws_per_frame: (draws_now - self.draws_at_start) as f64 / frames,
        };
        self.window_start = Instant::now();
        self.window_frames = 0;
        self.draws_at_start = draws_now;
        ended
    }

    /// The lines of each second, and every five seconds the report.
    fn report_second(&mut self, second: &Second) {
        let frame_count = second.frames;
        let taken = |counter: &std::sync::atomic::AtomicU64| counter.swap(0, Ordering::Relaxed);
        let per_frame = |counter: &std::sync::atomic::AtomicU64, unit: f64| {
            taken(counter) as f64 / unit / frame_count
        };
        // Per frame: ms preparing submissions and ms waiting for the card.
        let preparing_ms = per_frame(&SUBMISSION_US[0], 1000.0);
        crate::hud_telemetry::publish_second_submit(preparing_ms);
        let card_ms = per_frame(&SUBMISSION_US[1], 1000.0);
        let copy_ms = per_frame(&PREPARING[0], 1e3);
        let copy_mb = per_frame(&PREPARING[1], 1e6);
        let back_ms = per_frame(&COPY_BACK[0], 1e3);
        let back_mb = per_frame(&COPY_BACK[1], 1e6);
        let dropped = crate::draw::take_dropped() as f64 / frame_count;
        self.plots.restart(&TAKEN_EACH_SECOND);
        let indirect = crate::list::take_indirect() as f64 / frame_count;

        let largest_mesh = taken(&MESH_GROUPS[0]);
        let mesh_per_frame = per_frame(&MESH_GROUPS[1], 1.0);
        let most_spent = taken(&BUDGET_SPENT[0]);
        let runs_spent = taken(&BUDGET_SPENT[1]);
        tracing::debug!(
            "indirect mesh dispatches: largest group count asked {largest_mesh} (run: at most \
             65535), {mesh_per_frame:.0} groups a frame from records clamped for their own draw \
             (alone or replayed); most of a list's indirect budget one run used {:.2}%, \
             {runs_spent} runs used all of it (their later records ran empty)",
            most_spent as f64 * 100.0 / f64::from(1u32 << 27),
        );
        let clamp_changed = per_frame(&CLAMP_NOTES[0], 1.0);
        let clamp_all = per_frame(&CLAMP_NOTES[1], 1.0);
        tracing::debug!(
            "indirect records bounded by the clamp a frame, for their own execution: \
             {clamp_all:.1}, of which {clamp_changed:.2} had their counts changed (bounds or \
             budget)"
        );
        self.mapped_memory_lines(frame_count);
        late_line(frame_count);
        #[cfg(feature = "diagnostics")]
        {
            crate::queues::line(frame_count);
            crate::safecopy::steps_line(frame_count);
            crate::fillclose::line(frame_count);
            crate::constcheck::line(frame_count);
            crate::passrec::line(frame_count);
            crate::descriptor::host::drawstat::line(frame_count);
            crate::descriptor::stage::line(frame_count);
            crate::list::dispatch_x_line(frame_count);
            crate::skinstat::line(frame_count);
            crate::nullviews::line(frame_count);
        }
        let gpu_busy_pct = say_card_clock(frame_count, second.ms_per_frame);
        let active_gpu_ms = if gpu_busy_pct.is_finite() && second.ms_per_frame.is_finite() {
            (second.ms_per_frame * (gpu_busy_pct / 100.0)).max(0.0)
        } else {
            f64::NAN
        };
        self.ring_last_gpu_ms = if active_gpu_ms.is_finite() && active_gpu_ms >= 0.0 {
            active_gpu_ms as f32
        } else {
            f32::NAN
        };
        crate::overlay::perf::second(gpu_busy_pct, back_mb, second.draws_per_frame, dropped);
        if pegasus_framegraph::framegraph_enabled() {
            let now = Self::read_fg_cumulative();
            let d = frame_count.max(1.0);
            crate::overlay::perf::second_framegraph(
                now[0].saturating_sub(self.prev_fg_counters[0]) as f64 / d,
                now[1].saturating_sub(self.prev_fg_counters[1]) as f64 / d,
                now[2].saturating_sub(self.prev_fg_counters[2]) as f64 / d,
                now[3].saturating_sub(self.prev_fg_counters[3]) as f64 / d,
            );
            self.prev_fg_counters = now;
        }
        hostmem::per_second();
        crate::resident::per_second_report();
        crate::heapfeed::line(frame_count);
        copy_line(frame_count);
        say_presents_ahead();
        crate::shadow::back_line(frame_count);

        let hash_passes = per_frame(&CARD_PASSES[0], 1.0);
        let hashed_pieces = per_frame(&CARD_PASSES[1], 1.0);
        let compare_passes = per_frame(&CARD_PASSES[2], 1.0);
        if hash_passes + compare_passes > 0.0 {
            tracing::debug!(
                "passes of ours over copies in the card's memory, a frame: {hash_passes:.0} \
                 hashing {hashed_pieces:.0} pieces after ranges went up, {compare_passes:.0} \
                 comparing"
            );
        }
        self.remapping_lines(frame_count);

        // Passes over the heap's buffer views, for shaders that pick them by index.
        let index_passes = per_frame(&crate::draw::HEAP_BUFFER_PASSES, 1.0);
        let index_pass_ms = per_frame(&crate::draw::HEAP_BUFFER_MICROS, 1e3);
        let index_views = per_frame(&crate::draw::HEAP_PASS_VIEWS[0], 1.0);
        let index_refreshes = per_frame(&crate::draw::HEAP_PASS_VIEWS[1], 1.0);
        // Copies between depth textures and their colour twins, each way, and depth planes
        // drawn from their twins.
        let into_depth = per_frame(&crate::resource::TWINS[2], 1.0);
        let into_twins = per_frame(&crate::resource::TWINS[3], 1.0);
        let planes_drawn = per_frame(&crate::resource::PLANES[0], 1.0);
        // Copies in the card's memory (`crate::shadow::cards`).
        let card_copies = crate::shadow::card_stats();
        // Over the same frame_count as everything above.
        #[cfg(feature = "diagnostics")]
        let slow_asks = crate::watch::slow_asks();
        #[cfg(feature = "diagnostics")]
        let dropped_why = crate::pipeline::take_drops();

        if self.reported_at.elapsed() < Duration::from_secs(5) {
            return;
        }
        let report_frames = (self.present_gaps.len() as f64).max(frame_count);
        self.reported_at = Instant::now();
        self.report_present_spread();
        reflex::line();
        crate::latewarp::emit_telemetry_line();
        #[cfg(feature = "diagnostics")]
        {
            descriptor::makings_report();
            tracing::debug!(
                "write-watch askings of 1 ms or longer: {:.1} a frame taking {:.1} ms a frame, \
                 the longest {:.1} ms",
                slow_asks[0] as f64 / frame_count,
                slow_asks[1] as f64 / 1e3 / frame_count,
                slow_asks[2] as f64 / 1e3
            );
        }
        {
            use crate::shadow::{MERGE_SETTLES, SMALL};
            let small_on_card = per_frame(&SMALL[1], 1.0);
            let small_in_ram = per_frame(&SMALL[2], 1.0);
            let settles = MERGE_SETTLES.each_ref().map(|why| per_frame(why, 1.0));
            let [unwatched, journal_silent, no_snapshot, too_many_runs] = settles;
            let small_alive = SMALL[0].load(Ordering::Relaxed);
            tracing::debug!(
                "copies of small title buffers (below the smallest copy kept in the card's \
                 memory) alive in the PC's memory: {}; a frame: {small_on_card:.0} asked for in \
                 the card's memory, {small_in_ram:.0} kept in the PC's memory only; settles the \
                 merge of title bytes under flights' writes asked for, a frame, by reason: not \
                 write-watched {unwatched:.2}, journal could not tell {journal_silent:.2}, no \
                 snapshot {no_snapshot:.2}, too many changed runs for copies in the card's \
                 memory {too_many_runs:.2}",
                small_alive,
            );
        }
        {
            let card_per_frame = |slot: usize| card_copies[slot] as f64 / frame_count;
            tracing::debug!(
                "host copies kept in the card's memory: {} copies of {} MB holding {} MB of \
                 earlier bytes; a frame: {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared \
                 on the card and {:.0} fetched ({:.1} MB), costing {:.1} more waits for the card \
                 ({:.1} ms)",
                card_copies[7],
                card_copies[8] >> 20,
                card_copies[9] >> 20,
                card_per_frame(0) / 1e6,
                card_per_frame(1),
                card_per_frame(2),
                card_per_frame(3),
                card_per_frame(4) / 1e6,
                card_per_frame(5),
                card_per_frame(6) / 1e3
            );
        }
        crate::made::log(frame_count);
        crate::allocators::log(frame_count);
        self.index_pick_lines(
            frame_count,
            [index_passes, index_pass_ms, index_views, index_refreshes],
        );
        tracing::debug!(
            "depth textures with unordered access so far: {} made, bound as depth {} times, \
             cleared as depth {} times, unordered views refused {} times; depth twins: {} alive, \
             {} depth textures without one; a frame: {into_depth:.1} twin copies into depth \
             textures and {into_twins:.1} into twins, {planes_drawn:.1} depth planes drawn from \
             their twins; depth planes not copied back into a twin so far: {}",
            crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
            crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
            crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
            crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
            crate::resource::TWINS[0].load(Ordering::Relaxed),
            crate::resource::TWINS[1].load(Ordering::Relaxed),
            crate::resource::PLANES[1].load(Ordering::Relaxed),
        );
        // `bench_parse.py` reads this line, after the target, word for word up to "indirect".
        let (fps, frame_ms, draws) = (second.fps, second.ms_per_frame, second.draws_per_frame);
        tracing::info!(
            target: "pegasus_gpu::host",
            "{fps:.1} fps, {frame_ms:.1} ms/frame ({preparing_ms:.1} ms preparing: copies \
             {copy_ms:.1} ms {copy_mb:.1} MB; {card_ms:.1} ms on the GPU; {back_ms:.1} ms copying \
             back {back_mb:.1} MB), {draws:.0} draws/frame; dropped per frame: {dropped:.0} \
             without a host pipeline ({being_made} being made), {indirect:.0} indirect executions",
            being_made = crate::pipeline::making(),
        );
        crate::queues::hw_compute_line(report_frames);
        crate::agility12::report_line(frame_count);
        crate::pegasus_coalesce::report_line(report_frames);
        crate::barriers::report_framegraph_line(report_frames);
        crate::draw::indirect_coalesce_report(report_frames);
        crate::omnissiah_mega_indirect::report_framegraph_phase4_line(report_frames);
        crate::rt::report_superbatch_line(report_frames);
        crate::pegasus_submit::report_line(report_frames);
        crate::pegasus_async::report_line(report_frames);
        crate::native_book::report_line(report_frames);
        crate::native_desc::report_line(report_frames);
        crate::direct_native::report_line(report_frames);
        crate::hyperion_pieces::report_line(report_frames);
        crate::csm_stagger::report_line();
        crate::shadow_atlas::report_rr_bypass_line();
        cardzones::report();
        shadow::log_memory_line();
        hooks::every_report_line();
        #[cfg(feature = "diagnostics")]
        {
            let copy_frames = std::mem::take(&mut self.frames_since_copy_stats);
            crate::copystat::log(copy_frames as f64);
            hooks::diagnostics_lines();
            self.plots.restart(&TAKEN_BY_REPORT);
            for (why, count) in dropped_why.iter().take(40) {
                tracing::debug!(
                    "draws dropped for want of a host pipeline: {:.1} a frame, {why}",
                    *count as f64 / frame_count
                );
            }
        }
    }

    /// The lines about buffers in the card's memory that the CPU maps.
    fn mapped_memory_lines(&self, frame_count: f64) {
        let mapped = |slot: usize| crate::shadow::MAPPED[slot].load(Ordering::Relaxed);
        let scratch = |slot: usize| SCRATCH_ON_CARD[slot].load(Ordering::Relaxed);
        tracing::debug!(
            "buffers in the card's memory the CPU maps (GPU upload heaps) since the start: \
             windows outside buffers {} MB alive ({} made, {} kept in the PC's memory for want \
             of room), {} declared shader writes into them (the CPU reads those over the bus); \
             list scratch {} chunks of {} MB",
            mapped(0) >> 20,
            mapped(1),
            mapped(2),
            mapped(3),
            scratch(0),
            scratch(1) >> 20
        );
        let read = crate::shadow::MAPPED_READ
            .each_ref()
            .map(|counter| counter.swap(0, Ordering::Relaxed) as f64 / 1e6 / frame_count);
        tracing::debug!(
            "  MB a frame the CPU read from copies mapped in the card's memory (write-combined, \
             over the bus: tens of ms a MB): snapshots of declared ranges {:.3}, compares once \
             the card is done {:.3}, merges at landing {:.3}, diagnostics {:.3}",
            read[0],
            read[1],
            read[3],
            read[4],
        );
        let risks = crate::shadow::RACE
            .each_ref()
            .map(|counter| counter.swap(0, Ordering::Relaxed));
        tracing::debug!(
            "  shader-written bytes at risk since the last line (the first 8 of each kind \
             warned): declared ranges let go while a flight in the air still declared them {} \
             (diagnostics builds), let go twice by one landing {}, snapshots returned with parts \
             not taken {}, compares or merges without a snapshot {}, merges whose title memory \
             was gone {}; snapshot parts taken {}; failed 4 KiB pieces of our writes into title \
             memory {}",
            risks[0],
            risks[1],
            risks[2],
            risks[4],
            risks[5],
            risks[6],
            risks[7],
        );
    }

    /// The lines about changes of title memory's mapping, and the allocator's and slots' own.
    fn remapping_lines(&self, frame_count: f64) {
        #[cfg(feature = "diagnostics")]
        crate::texture::unfed_line(frame_count);
        let remaps = &crate::watch::REMAPS;
        let changes = remaps[0].swap(0, Ordering::Relaxed) as f64 / frame_count;
        let waiting_ms = remaps[1].swap(0, Ordering::Relaxed) as f64 / 1e3 / frame_count;
        let under_way_ms = remaps[2].swap(0, Ordering::Relaxed) as f64 / 1e3 / frame_count;
        if changes != 0.0 {
            let calls = crate::watch::VIEW_CALLS
                .each_ref()
                .map(|counter| counter.swap(0, Ordering::Relaxed) as f64 / frame_count);
            let [maps, mapped, unmaps, unmapped, cuts, again] =
                [0, 1, 2, 3, 4, 5].map(|n| calls[n]);
            let views_alive = crate::watch::VIEWS_ALIVE.load(Ordering::Relaxed);
            let [faults, refound, section, place, singly, joined] =
                [6, 7, 8, 9, 10, 11].map(|n| calls[n]);
            tracing::debug!(
                "changes of title memory's mapping a frame: {changes:.0}, {waiting_ms:.1} ms of \
                 them waiting for reads in place, {under_way_ms:.1} ms in progress (each holds \
                 the bytes it changes); views mapped {maps:.1} over {mapped:.1} pages, taken away \
                 {unmaps:.1} over {unmapped:.1} pages, {cuts:.1} of those for a part only \
                 ({again:.1} pages mapped again) and {joined:.1} to be mapped again inside a \
                 longer view; views ending short of the pages asked for: {section:.1} at a page \
                 of another section, {place:.1} at a page out of the section's order, \
                 {singly:.1} pages mapped one at a time over placeholders that would not join; \
                 title threads faulting in such a gap: {faults:.2} waited out, {refound:.2} found \
                 the address mapped again; views alive now {}",
                views_alive
            );
        }
        // The layer's own allocator makes no such changes; it reports on its own.
        crate::pager::line(frame_count);
        crate::mips::line(frame_count);
        crate::slotfree::line(frame_count);
        #[cfg(feature = "diagnostics")]
        {
            shows::line();
            crate::tableslots::line(frame_count);
        }
    }

    /// The report's lines about buffer views picked by index. `passes` holds this second's
    /// passes, their ms, the views looked at and the host copies refreshed, all a frame.
    fn index_pick_lines(&self, frame_count: f64, passes: [f64; 4]) {
        let looked = crate::draw::HEAP_PASS_WHY
            .each_ref()
            .map(|counter| counter.swap(0, Ordering::Relaxed) as f64 / frame_count);
        let [freed_slots, freed_buffers] = crate::descriptor::host::FREED_SLOTS
            .each_ref()
            .map(|counter| counter.swap(0, Ordering::Relaxed) as f64 / frame_count);
        // Only a diagnostics build sweeps (`crate::draw`'s pass).
        #[cfg(feature = "diagnostics")]
        let sweep_text = {
            let found = crate::draw::HEAP_SWEEP_FOUND
                .each_ref()
                .map(|counter| counter.load(Ordering::Relaxed));
            format!(
                "{:.0} by the sweep; slots the sweep found changed that nothing else had named, \
                 so far: {} whose view had ended, {} whose memory lost its copy, {} that gained a \
                 copy, {} with another copy, {} reading another range of the same copy",
                looked[4], found[0], found[1], found[2], found[3], found[4],
            )
        };
        #[cfg(not(feature = "diagnostics"))]
        let sweep_text = "no sweep in this build";
        tracing::debug!(
            "buffer views picked by index, looked at a frame by what named them: {:.0} written, \
             {:.0} whose view a release ended, {:.0} whose memory's host copies changed, {:.0} \
             in a pass over all, {sweep_text}; view slots the title freed a frame: {:.0}, {:.0} of \
             them with a buffer view (named as written)",
            looked[0],
            looked[1],
            looked[2],
            looked[3],
            freed_slots,
            freed_buffers,
        );
        let [count, ms, views, refreshed] = passes;
        tracing::debug!(
            "passes over heap buffer views picked by index, a frame: {count:.1} taking {ms:.1} \
             ms, {views:.0} buffer views looked at, {refreshed:.0} host copies refreshed; texture \
             slots written so far: {} placed, {} of objects; buffer views left null because the \
             host would refuse them, so far: {}",
            crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
            crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed),
            crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
        );
    }

    /// Appends the frame rate to the window's own caption.
    fn show_rate_in_caption(&mut self, window: HWND, second: &Second) {
        let own = self.own_caption.get_or_insert_with(|| {
            // The window's text as it is, read without sending it a message.
            let mut read = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of the length passed.
            let length = unsafe { InternalGetWindowText(window, &mut read) };
            read.truncate(length.max(0) as usize);
            read
        });
        let rate = format!(
            " | PegasusVI {:.0} fps {:.1} ms/frame {:.0} draws/frame",
            second.fps, second.ms_per_frame, second.draws_per_frame
        );
        let mut caption: Vec<u16> = own.iter().copied().chain(rate.encode_utf16()).collect();
        caption.push(0);
        hand_caption_over(window, caption);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_and_what_each_line_takes() {
        assert_eq!(COUNTERS, 17);
        assert_eq!(
            TAKEN_EACH_SECOND.map(|counter| counter as usize),
            [2, 4, 5, 6, 7, 8, 9]
        );
        #[cfg(feature = "diagnostics")]
        assert_eq!(
            TAKEN_BY_REPORT.map(|counter| counter as usize),
            [10, 11, 12, 13, 14, 15, 16]
        );
    }

    #[test]
    fn growth_is_per_counter_and_never_negative() {
        let mut before = [0u64; COUNTERS];
        let mut now = [0u64; COUNTERS];
        before[0] = 10;
        now[0] = 25;
        before[5] = 7;
        now[5] = 3;
        now[16] = 1_000;
        let grew = growth(&now, &before);
        assert_eq!(grew[0], 15.0);
        assert_eq!(grew[5], 0.0);
        assert_eq!(grew[16], 1_000.0);
        assert_eq!(grew[1], 0.0);
    }

    #[test]
    fn restarted_counters_grow_from_zero() {
        let mut plots = ProfilerPlots {
            last_present: None,
            previous: [9; COUNTERS],
        };
        plots.restart(&TAKEN_EACH_SECOND);
        let expected: [u64; COUNTERS] = std::array::from_fn(|slot| {
            if [2, 4, 5, 6, 7, 8, 9].contains(&slot) {
                0
            } else {
                9
            }
        });
        assert_eq!(plots.previous, expected);
    }

    #[test]
    fn spread_of_present_times() {
        assert_eq!(present_spread(&mut []), None);
        assert_eq!(present_spread(&mut [16_000]), None);

        // 16.0, 17.0, 15.0, 33.0, 16.5 ms: changes 1.0, 2.0, 18.0, 16.5.
        let mut times = [16_000, 17_000, 15_000, 33_000, 16_500];
        let spread = present_spread(&mut times).unwrap();
        assert_eq!(spread.frames, 5);
        // Sorted 15.0 16.0 16.5 17.0 33.0; indices round(4 * share): 0, 2, 4, 4, 4.
        assert_eq!(spread.times, [15.0, 16.5, 33.0, 33.0, 33.0]);
        // Changes sorted 1.0 2.0 16.5 18.0; indices round(3 * share): 2, 3, 3.
        assert_eq!(spread.changes, [16.5, 18.0, 18.0]);
        assert_eq!(times, [15_000, 16_000, 16_500, 17_000, 33_000]);

        // Two frames: one change.
        let spread = present_spread(&mut [10_000, 12_500]).unwrap();
        assert_eq!(spread.times, [10.0, 12.5, 12.5, 12.5, 12.5]);
        assert_eq!(spread.changes, [2.5, 2.5, 2.5]);
    }

    #[test]
    fn share_picks_the_nearest_index() {
        let sorted: Vec<u32> = (1..=101).map(|n| n * 1000).collect();
        assert_eq!(at_share(&sorted, 0.0), 1.0);
        assert_eq!(at_share(&sorted, 0.5), 51.0);
        assert_eq!(at_share(&sorted, 0.95), 96.0);
        assert_eq!(at_share(&sorted, 0.99), 100.0);
        assert_eq!(at_share(&sorted, 1.0), 101.0);
    }
}
