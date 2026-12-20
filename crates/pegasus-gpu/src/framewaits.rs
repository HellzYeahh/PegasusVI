//! Title-thread pacing, GPU call duration, fence latency, and guest `Sleep`
//! telemetry activated by `PEGASUS_CARD_TIMES`.
//!
//! When `PEGASUS_CARD_TIMES` is disabled, every entrypoint exits on a single
//! cached atomic check. When enabled, per-frame reports preserve the exact
//! structured phrasing parsed by `tools/bench_gate/bench_parse.py`.

use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// GPU-layer entrypoints timed across title threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum LayerCall {
    Execute = 0,
    Signal = 1,
    Wait = 2,
    Present = 3,
    EventPoll = 4,
    EventWait = 5,
}
pub(crate) use LayerCall as Call;

impl LayerCall {
    const ALL: [Self; 6] = [
        Self::Execute,
        Self::Signal,
        Self::Wait,
        Self::Present,
        Self::EventPoll,
        Self::EventWait,
    ];

    /// Exact series name parsed by `tools/bench_gate/bench_parse.py`.
    const fn bench_label(self) -> &'static str {
        match self {
            Self::Execute => "ExecuteCommandLists",
            Self::Signal => "a queue's Signal",
            Self::Wait => "a queue's Wait",
            Self::Present => "the present",
            Self::EventPoll => "polls of a frame event",
            Self::EventWait => "blocking waits for a frame event",
        }
    }
}

/// Post-Present frame-timeline event categories.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum TimelineEvent {
    Draw = 0,
    Execute = 1,
}
pub(crate) use TimelineEvent as Then;

const HISTOGRAM_BUCKETS: usize = 48;
const IN_FLIGHT_FENCE_CAP: usize = 4096;
const SLEEP_SLOTS: usize = 256;
const LOOP_GAP_LIMIT: Duration = Duration::from_micros(100);

struct DurationBucket {
    calls: AtomicU64,
    sum_us: AtomicU64,
    max_us: AtomicU64,
}

impl DurationBucket {
    const fn zero() -> Self {
        Self {
            calls: AtomicU64::new(0),
            sum_us: AtomicU64::new(0),
            max_us: AtomicU64::new(0),
        }
    }

    fn add_sample(&self, elapsed_us: u64) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.sum_us.fetch_add(elapsed_us, Ordering::Relaxed);
        self.max_us.fetch_max(elapsed_us, Ordering::Relaxed);
    }

    fn take_and_reset(&self) -> (u64, u64, u64) {
        (
            self.calls.swap(0, Ordering::Relaxed),
            self.sum_us.swap(0, Ordering::Relaxed),
            self.max_us.swap(0, Ordering::Relaxed),
        )
    }
}

static LAYER_CALL_BUCKETS: [DurationBucket; 6] = [const { DurationBucket::zero() }; 6];
static POST_PRESENT_HIST: [[AtomicU64; HISTOGRAM_BUCKETS]; 2] =
    [const { [const { AtomicU64::new(0) }; HISTOGRAM_BUCKETS] }; 2];
static PRESENT_MARK_NS: AtomicU64 = AtomicU64::new(0);
static FRAME_WAIT_SLEEPS: AtomicU64 = AtomicU64::new(0);
static FRAME_WAIT_SLEEP_US: AtomicU64 = AtomicU64::new(0);

fn clock_ns() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

#[inline]
fn enabled() -> bool {
    crate::cardzones::times()
}

/// Tallies a draw/dispatch or `ExecuteCommandLists` event by millisecond since `Present`.
pub(crate) fn happened(event: TimelineEvent) {
    if !enabled() {
        return;
    }
    let since_present_ms =
        clock_ns().saturating_sub(PRESENT_MARK_NS.load(Ordering::Relaxed)) / 1_000_000;
    let bin = (since_present_ms as usize).min(HISTOGRAM_BUCKETS - 1);
    POST_PRESENT_HIST[event as usize][bin].fetch_add(1, Ordering::Relaxed);
}

thread_local! {
    static REENTRY_GUARD: Cell<bool> = const { Cell::new(false) };
    static LAST_SLEEP_EXIT: Cell<Option<(usize, Instant)>> = const { Cell::new(None) };
}

/// Scoped timer guard returned by [`call`].
pub(crate) struct CallTimer {
    running: Option<(LayerCall, Instant)>,
}

/// Starts non-reentrant timing for a title thread entering the GPU layer.
pub(crate) fn call(kind: LayerCall) -> CallTimer {
    if !enabled() || REENTRY_GUARD.replace(true) {
        return CallTimer { running: None };
    }
    match kind {
        LayerCall::Present => PRESENT_MARK_NS.store(clock_ns(), Ordering::Relaxed),
        LayerCall::Execute => happened(TimelineEvent::Execute),
        _ => {}
    }
    CallTimer {
        running: Some((kind, Instant::now())),
    }
}

impl Drop for CallTimer {
    fn drop(&mut self) {
        let Some((kind, begun)) = self.running.take() else {
            return;
        };
        REENTRY_GUARD.set(false);
        let us = begun.elapsed().as_micros() as u64;
        LAYER_CALL_BUCKETS[kind as usize].add_sample(us);
    }
}

/// Records microseconds slept during a `WaitFrameEventX` interval wait.
pub(crate) fn slept(micros: u64) {
    if micros != 0 && enabled() {
        FRAME_WAIT_SLEEPS.fetch_add(1, Ordering::Relaxed);
        FRAME_WAIT_SLEEP_US.fetch_add(micros, Ordering::Relaxed);
    }
}

#[derive(Default)]
struct FenceSummary {
    signals: u64,
    sum_us: u64,
    peak_us: u64,
}

#[derive(Default)]
struct FenceLatencyBook {
    pending: Vec<(usize, u64, Instant)>,
    finished: HashMap<usize, FenceSummary>,
}

fn fence_book() -> &'static Mutex<FenceLatencyBook> {
    static BOOK: OnceLock<Mutex<FenceLatencyBook>> = OnceLock::new();
    BOOK.get_or_init(|| Mutex::new(FenceLatencyBook::default()))
}

/// Notes a title queue signal on `fence` for `target_value`.
pub(crate) fn signalled(fence: usize, target_value: u64) {
    if !enabled() {
        return;
    }
    let mut book = fence_book().lock().unwrap_or_else(|e| e.into_inner());
    if book.pending.len() >= IN_FLIGHT_FENCE_CAP {
        book.pending.clear();
    }
    book.pending.push((fence, target_value, Instant::now()));
}

/// Completes all queued signals on `fence` with `target <= reached_value`.
pub(crate) fn reached(fence: usize, reached_value: u64) {
    if !enabled() {
        return;
    }
    let mut book = fence_book().lock().unwrap_or_else(|e| e.into_inner());
    let FenceLatencyBook { pending, finished } = &mut *book;
    pending.retain(|&(addr, target, issued)| {
        if addr != fence || target > reached_value {
            return true;
        }
        let elapsed_us = issued.elapsed().as_micros() as u64;
        let row = finished.entry(fence).or_default();
        row.signals += 1;
        row.sum_us += elapsed_us;
        row.peak_us = row.peak_us.max(elapsed_us);
        false
    });
}

struct SleepSite {
    tag: AtomicUsize,
    hits: AtomicU64,
    asleep_ns: AtomicU64,
    gap_ns: AtomicU64,
    peak_ms: AtomicU64,
}

impl SleepSite {
    const fn empty() -> Self {
        Self {
            tag: AtomicUsize::new(0),
            hits: AtomicU64::new(0),
            asleep_ns: AtomicU64::new(0),
            gap_ns: AtomicU64::new(0),
            peak_ms: AtomicU64::new(0),
        }
    }
}

static SLEEP_TABLE: [SleepSite; SLEEP_SLOTS + 1] = [const { SleepSite::empty() }; SLEEP_SLOTS + 1];

fn acquire_sleep_slot(tag: usize) -> &'static SleepSite {
    for entry in &SLEEP_TABLE[..SLEEP_SLOTS] {
        let cur = entry.tag.load(Ordering::Relaxed);
        if cur == tag {
            return entry;
        }
        if cur == 0 {
            match entry
                .tag
                .compare_exchange(0, tag, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => return entry,
                Err(existing) if existing == tag => return entry,
                Err(_) => {}
            }
        }
    }
    &SLEEP_TABLE[SLEEP_SLOTS]
}

/// Instruments a title `Sleep(ms)` call attributed to caller image offset `rva`.
pub fn title_sleep(rva: usize, ms: u32, invoke_sleep: impl FnOnce()) {
    if !enabled() {
        invoke_sleep();
        return;
    }
    let site_tag = rva.saturating_add(1);
    let slot = acquire_sleep_slot(site_tag);
    let before = Instant::now();

    if let Some((prev_tag, prev_done)) = LAST_SLEEP_EXIT.get()
        && prev_tag == site_tag
    {
        let gap = before.saturating_duration_since(prev_done);
        if gap < LOOP_GAP_LIMIT {
            let gap_val = gap.as_nanos() as u64;
            slot.gap_ns.fetch_add(gap_val, Ordering::Relaxed);
        }
    }

    invoke_sleep();
    let after = Instant::now();
    let slept_val = after.saturating_duration_since(before).as_nanos() as u64;
    slot.hits.fetch_add(1, Ordering::Relaxed);
    slot.asleep_ns.fetch_add(slept_val, Ordering::Relaxed);
    slot.peak_ms.fetch_max(u64::from(ms), Ordering::Relaxed);
    LAST_SLEEP_EXIT.set(Some((site_tag, after)));
}

fn log_sleep_summary(frames: f64) {
    let mut rows: Vec<(usize, u64, u64, u64, u64)> = SLEEP_TABLE
        .iter()
        .filter_map(|site| {
            let hits = site.hits.swap(0, Ordering::Relaxed);
            if hits == 0 {
                return None;
            }
            let asleep_ns = site.asleep_ns.swap(0, Ordering::Relaxed);
            let gap_ns = site.gap_ns.swap(0, Ordering::Relaxed);
            let peak_ms = site.peak_ms.swap(0, Ordering::Relaxed);
            Some((
                site.tag.load(Ordering::Relaxed),
                hits,
                asleep_ns,
                gap_ns,
                peak_ms,
            ))
        })
        .collect();

    if rows.is_empty() {
        return;
    }
    rows.sort_by_key(|&(_, _, s, g, _)| Reverse(s.saturating_add(g)));
    let total_ns: u64 = rows
        .iter()
        .map(|&(_, _, s, g, _)| s.saturating_add(g))
        .sum();

    let rendered: Vec<String> = rows
        .iter()
        .take(12)
        .map(|&(tag, hits, asleep_ns, gap_ns, peak_ms)| {
            let origin = match tag {
                0 => String::from("further places"),
                1 => String::from("below the title's image"),
                k => format!("+{:#x}", k - 1),
            };
            format!(
                "{origin} Sleep({peak_ms}) {:.1} calls, {:.3} ms asleep, {:.3} ms between the calls of a loop",
                hits as f64 / frames,
                asleep_ns as f64 / 1e6 / frames,
                gap_ns as f64 / 1e6 / frames,
            )
        })
        .collect();

    // Preserve exact phrasing parsed by `tools/bench_gate/bench_parse.py`.
    tracing::info!(
        "the title's own Sleep calls (PEGASUS_CARD_TIMES), per frame over {frames:.0} frames, by where in the \
         title's image the call came from (its return address; the heaviest of {} places, {:.2} ms over all \
         of them, threads added up): {}",
        rows.len(),
        total_ns as f64 / 1e6 / frames,
        rendered.join("; "),
    );
}

fn drain_timeline_series(kind: TimelineEvent, frames: f64, decimals: usize) -> String {
    let mut counts: Vec<u64> = POST_PRESENT_HIST[kind as usize]
        .iter()
        .map(|c| c.swap(0, Ordering::Relaxed))
        .collect();
    let active_len = counts.iter().rposition(|&n| n != 0).map_or(0, |i| i + 1);
    counts.truncate(active_len);
    counts
        .into_iter()
        .map(|n| format!("{:.decimals$}", n as f64 / frames))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Flushes and logs all `PEGASUS_CARD_TIMES` per-frame pacing metrics.
pub(crate) fn report(frame_count: f64) {
    let frames = frame_count.max(1.0);
    log_sleep_summary(frames);

    let draws_series = drain_timeline_series(Then::Draw, frames, 0);
    let exec_series = drain_timeline_series(Then::Execute, frames, 1);
    if !draws_series.is_empty() {
        tracing::info!(
            "the title's frame by millisecond after its present (PEGASUS_CARD_TIMES), per frame over {frames:.0} \
             frames, starting at the first millisecond (the {HISTOGRAM_BUCKETS}th holds everything later): draws \
             and dispatches recorded: {draws_series}; ExecuteCommandLists begun: {exec_series}",
        );
    }

    let mut call_parts = Vec::new();
    for kind in LayerCall::ALL {
        let (hits, sum_us, max_us) = LAYER_CALL_BUCKETS[kind as usize].take_and_reset();
        if hits != 0 {
            call_parts.push(format!(
                "{} {:.2} ({:.1}, {:.2})",
                kind.bench_label(),
                sum_us as f64 / 1000.0 / frames,
                hits as f64 / frames,
                max_us as f64 / 1000.0,
            ));
        }
    }

    let sleeps = FRAME_WAIT_SLEEPS.swap(0, Ordering::Relaxed);
    let sleep_us = FRAME_WAIT_SLEEP_US.swap(0, Ordering::Relaxed);

    let mut fence_entries: Vec<(usize, FenceSummary)> = {
        let mut book = fence_book().lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut book.finished).into_iter().collect()
    };
    fence_entries.sort_by_key(|(_, st)| Reverse(st.signals));
    let fence_parts: Vec<String> = fence_entries
        .iter()
        .map(|(addr, st)| {
            format!(
                "{addr:#x} {:.1} a frame, {:.2} ms on average, {:.2} at most",
                st.signals as f64 / frames,
                st.sum_us as f64 / 1000.0 / st.signals.max(1) as f64,
                st.peak_us as f64 / 1000.0,
            )
        })
        .collect();

    if call_parts.is_empty() && fence_parts.is_empty() {
        return;
    }

    let fence_text = if fence_parts.is_empty() {
        String::from("none signalled")
    } else {
        fence_parts.join("; ")
    };

    tracing::info!(
        "the title's frame in the layer (PEGASUS_CARD_TIMES), per frame over {frames:.0} frames: its calls as ms \
         inside (calls a frame, the longest in ms): {}; of the waits for a frame event {:.1} a frame slept, \
         {:.2} ms; from the title's signal of a fence to the fence's value: {fence_text}",
        call_parts.join("; "),
        sleeps as f64 / frames,
        sleep_us as f64 / 1000.0 / frames,
    );
}

/// Test-only tracing subscriber capturing formatted `<LEVEL> <message> <k=v...>` lines.
#[cfg(test)]
pub(crate) mod log_capture {
    use std::fmt::{Debug, Write};
    use std::sync::{Arc, Mutex};

    use tracing::field::{Field, Visit};
    use tracing::{Event, Metadata, Subscriber, span};

    #[derive(Default)]
    struct LineCollector {
        msg: String,
        kv: String,
    }

    impl Visit for LineCollector {
        fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
            match field.name() {
                "message" => {
                    self.msg.clear();
                    let _ = write!(&mut self.msg, "{value:?}");
                }
                key => {
                    let _ = write!(&mut self.kv, " {key}={value:?}");
                }
            }
        }

        fn record_str(&mut self, field: &Field, value: &str) {
            match field.name() {
                "message" => {
                    self.msg.clear();
                    self.msg.push_str(value);
                }
                key => {
                    let _ = write!(&mut self.kv, " {key}={value}");
                }
            }
        }
    }

    struct CaptureSink {
        lines: Arc<Mutex<Vec<String>>>,
    }

    impl Subscriber for CaptureSink {
        fn enabled(&self, _meta: &Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _attrs: &span::Attributes<'_>) -> span::Id {
            span::Id::from_u64(1)
        }

        fn record(&self, _span: &span::Id, _values: &span::Record<'_>) {}

        fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

        fn event(&self, ev: &Event<'_>) {
            let mut collector = LineCollector::default();
            ev.record(&mut collector);
            let lvl = ev.metadata().level();
            let line = format!("{lvl} {}{}", collector.msg, collector.kv);
            self.lines.lock().unwrap().push(line);
        }

        fn enter(&self, _span: &span::Id) {}

        fn exit(&self, _span: &span::Id) {}
    }

    /// Runs `body` under a thread-default subscriber and returns captured log lines.
    pub(crate) fn lines_of(body: impl FnOnce()) -> Vec<String> {
        let storage = Arc::new(Mutex::new(Vec::new()));
        let sink = CaptureSink {
            lines: Arc::clone(&storage),
        };
        tracing::subscriber::with_default(sink, body);
        let captured = std::mem::take(&mut *storage.lock().unwrap());
        captured
    }
}

// Bench-script log wording contract verification.
#[cfg(test)]
mod unit_tests {
    use super::{
        FRAME_WAIT_SLEEP_US, FRAME_WAIT_SLEEPS, FenceSummary, LAYER_CALL_BUCKETS, LayerCall,
        POST_PRESENT_HIST, Then, acquire_sleep_slot, fence_book, log_capture, report,
    };
    use std::sync::atomic::Ordering as AtomicOrder;

    #[test]
    fn report_lines_match_bench_parse_patterns() {
        let slot = acquire_sleep_slot(0x1234 + 1);
        slot.hits.store(30, AtomicOrder::Relaxed);
        slot.asleep_ns.store(45_000_000, AtomicOrder::Relaxed);
        slot.gap_ns.store(3_000_000, AtomicOrder::Relaxed);
        slot.peak_ms.store(1, AtomicOrder::Relaxed);

        LAYER_CALL_BUCKETS[LayerCall::Present as usize].add_sample(2_500);
        LAYER_CALL_BUCKETS[LayerCall::Execute as usize].add_sample(400);
        LAYER_CALL_BUCKETS[LayerCall::Execute as usize].add_sample(600);
        FRAME_WAIT_SLEEPS.store(6, AtomicOrder::Relaxed);
        FRAME_WAIT_SLEEP_US.store(9_000, AtomicOrder::Relaxed);
        POST_PRESENT_HIST[Then::Draw as usize][2].store(300, AtomicOrder::Relaxed);

        fence_book().lock().unwrap().finished.insert(
            0xabc0,
            FenceSummary {
                signals: 12,
                sum_us: 24_000,
                peak_us: 5_000,
            },
        );

        let lines = log_capture::lines_of(|| report(3.0));
        for line in &lines {
            println!("BENCHLINE:{line}");
        }
        let joined = lines.join("\n");
        assert!(
            joined.contains("+0x1234 Sleep(1) 10.0 calls, 15.000 ms asleep, 1.000 ms between"),
            "{joined}"
        );
        assert!(joined.contains("threads added up): +0x1234"), "{joined}");
        assert!(joined.contains("the present 0.83 (0.3, 2.50)"), "{joined}");
        assert!(
            joined.contains("ExecuteCommandLists 0.33 (0.7, 0.60)"),
            "{joined}"
        );
        assert!(
            joined.contains("of the waits for a frame event 2.0 a frame slept, 3.00 ms;"),
            "{joined}"
        );
        assert!(
            joined.contains("0xabc0 4.0 a frame, 2.00 ms on average, 5.00 at most"),
            "{joined}"
        );
        assert!(
            joined.contains("draws and dispatches recorded: 0 0 100; ExecuteCommandLists begun: "),
            "{joined}"
        );
        assert!(lines.iter().all(|l| l.starts_with("INFO ")), "{joined}");
    }
}
