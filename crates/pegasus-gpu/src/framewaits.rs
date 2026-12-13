//! PegasusVI title-thread pacing, fence latency, and Sleep telemetry (`PEGASUS_CARD_TIMES`).
//!
//! Measures where title CPU threads spend time inside the GPU layer (queue calls,
//! frame-event waits, fence signal-to-completion latency, per-ms draw/submit
//! cadence after Present, and title-originated `Sleep` loops). Inactive with
//! minimal branch overhead unless `PEGASUS_CARD_TIMES` is enabled.

use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Layer entrypoints timed per title thread.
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

const CALL_COUNT: usize = 6;
/// The calls' names in the report; `tools/bench_gate/bench_parse.py` keys its
/// per-call series by them, so they stay as earlier runs printed them.
const CALL_LABELS: [&str; CALL_COUNT] = [
    "ExecuteCommandLists",
    "a queue's Signal",
    "a queue's Wait",
    "the present",
    "polls of a frame event",
    "blocking waits for a frame event",
];

/// Frame-timeline activity buckets relative to the most recent `Present`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum TimelineEvent {
    Draw = 0,
    Execute = 1,
}
pub(crate) use TimelineEvent as Then;

const MS_BUCKETS: usize = 48;
const MAX_PENDING_FENCES: usize = 4096;
const SLEEP_TABLE_SLOTS: usize = 256;
const SPIN_LOOP_THRESHOLD: Duration = Duration::from_micros(100);

struct CallAccumulator {
    invocations: AtomicU64,
    total_us: AtomicU64,
    peak_us: AtomicU64,
}

impl CallAccumulator {
    const fn new() -> Self {
        Self {
            invocations: AtomicU64::new(0),
            total_us: AtomicU64::new(0),
            peak_us: AtomicU64::new(0),
        }
    }

    fn record(&self, elapsed_us: u64) {
        self.invocations.fetch_add(1, Ordering::Relaxed);
        self.total_us.fetch_add(elapsed_us, Ordering::Relaxed);
        self.peak_us.fetch_max(elapsed_us, Ordering::Relaxed);
    }

    fn drain(&self) -> (u64, u64, u64) {
        (
            self.invocations.swap(0, Ordering::Relaxed),
            self.total_us.swap(0, Ordering::Relaxed),
            self.peak_us.swap(0, Ordering::Relaxed),
        )
    }
}

static CALL_STATS: [CallAccumulator; CALL_COUNT] = [const { CallAccumulator::new() }; CALL_COUNT];
static TIMELINE_MS: [[AtomicU64; MS_BUCKETS]; 2] =
    [const { [const { AtomicU64::new(0) }; MS_BUCKETS] }; 2];
static LAST_PRESENT_NS: AtomicU64 = AtomicU64::new(0);
static EVENT_SLEEP_COUNT: AtomicU64 = AtomicU64::new(0);
static EVENT_SLEEP_US: AtomicU64 = AtomicU64::new(0);

fn monotonic_ns() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

#[inline]
fn timing_active() -> bool {
    crate::cardzones::times()
}

/// Records an occurrence of `event` into the post-Present millisecond histogram.
pub(crate) fn happened(event: TimelineEvent) {
    if !timing_active() {
        return;
    }
    let delta_ms =
        monotonic_ns().saturating_sub(LAST_PRESENT_NS.load(Ordering::Relaxed)) / 1_000_000;
    let bucket = (delta_ms as usize).min(MS_BUCKETS - 1);
    TIMELINE_MS[event as usize][bucket].fetch_add(1, Ordering::Relaxed);
}

thread_local! {
    static IN_TIMED_CALL: Cell<bool> = const { Cell::new(false) };
    static PREV_TITLE_SLEEP: Cell<Option<(usize, Instant)>> = const { Cell::new(None) };
}

/// RAII timer guard returned by [`call`].
pub(crate) struct CallTimer {
    active: Option<(LayerCall, Instant)>,
}

/// Begins timing a non-reentrant title call into the GPU layer.
pub(crate) fn call(kind: LayerCall) -> CallTimer {
    if !timing_active() || IN_TIMED_CALL.replace(true) {
        return CallTimer { active: None };
    }
    if matches!(kind, LayerCall::Present) {
        LAST_PRESENT_NS.store(monotonic_ns(), Ordering::Relaxed);
    } else if matches!(kind, LayerCall::Execute) {
        happened(TimelineEvent::Execute);
    }
    CallTimer {
        active: Some((kind, Instant::now())),
    }
}

impl Drop for CallTimer {
    fn drop(&mut self) {
        let Some((kind, started)) = self.active.take() else {
            return;
        };
        IN_TIMED_CALL.set(false);
        CALL_STATS[kind as usize].record(started.elapsed().as_micros() as u64);
    }
}

/// Records microseconds spent sleeping inside a frame-event wait.
pub(crate) fn slept(micros: u64) {
    if micros > 0 && timing_active() {
        EVENT_SLEEP_COUNT.fetch_add(1, Ordering::Relaxed);
        EVENT_SLEEP_US.fetch_add(micros, Ordering::Relaxed);
    }
}

#[derive(Default)]
struct FenceLatencyStats {
    completed: u64,
    total_us: u64,
    max_us: u64,
}

struct FenceTracker {
    in_flight: Vec<(usize, u64, Instant)>,
    completed: HashMap<usize, FenceLatencyStats>,
}

fn fence_tracker() -> &'static Mutex<FenceTracker> {
    static TRACKER: OnceLock<Mutex<FenceTracker>> = OnceLock::new();
    TRACKER.get_or_init(|| {
        Mutex::new(FenceTracker {
            in_flight: Vec::new(),
            completed: HashMap::new(),
        })
    })
}

/// Notes that the title queued a GPU signal for `fence` to `target_value`.
pub(crate) fn signalled(fence: usize, target_value: u64) {
    if !timing_active() {
        return;
    }
    let mut state = fence_tracker().lock().unwrap_or_else(|p| p.into_inner());
    if state.in_flight.len() >= MAX_PENDING_FENCES {
        state.in_flight.clear();
    }
    state.in_flight.push((fence, target_value, Instant::now()));
}

/// Resolves any queued signals on `fence` whose target is `<= observed_value`.
pub(crate) fn reached(fence: usize, observed_value: u64) {
    if !timing_active() {
        return;
    }
    let mut state = fence_tracker().lock().unwrap_or_else(|p| p.into_inner());
    let FenceTracker {
        in_flight,
        completed,
    } = &mut *state;
    in_flight.retain(|&(f_addr, target, issued_at)| {
        if f_addr != fence || target > observed_value {
            return true;
        }
        let elapsed_us = issued_at.elapsed().as_micros() as u64;
        let agg = completed.entry(fence).or_default();
        agg.completed += 1;
        agg.total_us += elapsed_us;
        agg.max_us = agg.max_us.max(elapsed_us);
        false
    });
}

struct SleepBucket {
    key: AtomicUsize,
    calls: AtomicU64,
    sleep_ns: AtomicU64,
    loop_gap_ns: AtomicU64,
    max_arg_ms: AtomicU64,
}

impl SleepBucket {
    const fn empty() -> Self {
        Self {
            key: AtomicUsize::new(0),
            calls: AtomicU64::new(0),
            sleep_ns: AtomicU64::new(0),
            loop_gap_ns: AtomicU64::new(0),
            max_arg_ms: AtomicU64::new(0),
        }
    }
}

static SLEEP_BUCKETS: [SleepBucket; SLEEP_TABLE_SLOTS + 1] =
    [const { SleepBucket::empty() }; SLEEP_TABLE_SLOTS + 1];

fn lookup_sleep_bucket(key: usize) -> &'static SleepBucket {
    for slot in &SLEEP_BUCKETS[..SLEEP_TABLE_SLOTS] {
        let current = slot.key.load(Ordering::Relaxed);
        if current == key {
            return slot;
        }
        if current == 0 {
            let cas = slot
                .key
                .compare_exchange(0, key, Ordering::Relaxed, Ordering::Relaxed);
            if cas.is_ok() || cas == Err(key) {
                return slot;
            }
        }
    }
    &SLEEP_BUCKETS[SLEEP_TABLE_SLOTS]
}

/// Wraps a guest `Sleep(ms)` call attributed to image offset `rva` (0 if outside image).
pub fn title_sleep(rva: usize, ms: u32, perform_sleep: impl FnOnce()) {
    if !timing_active() {
        perform_sleep();
        return;
    }
    let bucket_key = rva.saturating_add(1);
    let bucket = lookup_sleep_bucket(bucket_key);
    let started_at = Instant::now();

    if let Some((prev_key, prev_end)) = PREV_TITLE_SLEEP.get()
        && prev_key == bucket_key
    {
        let between = started_at.saturating_duration_since(prev_end);
        if between < SPIN_LOOP_THRESHOLD {
            bucket
                .loop_gap_ns
                .fetch_add(between.as_nanos() as u64, Ordering::Relaxed);
        }
    }

    perform_sleep();
    let ended_at = Instant::now();
    bucket.calls.fetch_add(1, Ordering::Relaxed);
    bucket.sleep_ns.fetch_add(
        ended_at.saturating_duration_since(started_at).as_nanos() as u64,
        Ordering::Relaxed,
    );
    bucket
        .max_arg_ms
        .fetch_max(u64::from(ms), Ordering::Relaxed);
    PREV_TITLE_SLEEP.set(Some((bucket_key, ended_at)));
}

fn emit_sleep_report(denom: f64) {
    let mut active: Vec<(usize, u64, u64, u64, u64)> = SLEEP_BUCKETS
        .iter()
        .filter_map(|b| {
            let calls = b.calls.swap(0, Ordering::Relaxed);
            if calls == 0 {
                return None;
            }
            let sleep_ns = b.sleep_ns.swap(0, Ordering::Relaxed);
            let gap_ns = b.loop_gap_ns.swap(0, Ordering::Relaxed);
            let max_ms = b.max_arg_ms.swap(0, Ordering::Relaxed);
            Some((
                b.key.load(Ordering::Relaxed),
                calls,
                sleep_ns,
                gap_ns,
                max_ms,
            ))
        })
        .collect();

    if active.is_empty() {
        return;
    }
    active.sort_by_key(|&(_, _, s, g, _)| Reverse(s.saturating_add(g)));
    let total_ns: u64 = active
        .iter()
        .map(|&(_, _, s, g, _)| s.saturating_add(g))
        .sum();
    let summary: Vec<String> = active
        .iter()
        .take(12usize)
        .map(|&(key, calls, sleep_ns, gap_ns, max_ms)| {
            // Bucket 0 takes the places past the table's room, bucket 1
            // every caller outside the title's image.
            let site = match key {
                0 => String::from("further places"),
                1 => String::from("below the title's image"),
                k => format!("+{:#x}", k - 1),
            };
            // `tools/bench_gate/bench_parse.py` reads each part by pattern.
            format!(
                "{site} Sleep({max_ms}) {:.1} calls, {:.3} ms asleep, {:.3} ms between the calls of a loop",
                calls as f64 / denom,
                sleep_ns as f64 / 1e6 / denom,
                gap_ns as f64 / 1e6 / denom,
            )
        })
        .collect();

    // Parsed by `tools/bench_gate/bench_parse.py`: the words up to "threads
    // added up): " and each part's shape must stay.
    tracing::info!(
        "the title's own Sleep calls (PEGASUS_CARD_TIMES), per frame over {denom:.0} frames, by where in the \
         title's image the call came from (its return address; the heaviest of {} places, {:.2} ms over all \
         of them, threads added up): {}",
        active.len(),
        total_ns as f64 / 1e6 / denom,
        summary.join("; "),
    );
}

fn format_histogram(kind: TimelineEvent, denom: f64, prec: usize) -> String {
    let mut bins: Vec<u64> = TIMELINE_MS[kind as usize]
        .iter()
        .map(|c| c.swap(0, Ordering::Relaxed))
        .collect();
    let trim_len = bins.iter().rposition(|&v| v > 0).map_or(0, |idx| idx + 1);
    bins.truncate(trim_len);
    let formatted: Vec<String> = bins
        .into_iter()
        .map(|v| format!("{:.prec$}", v as f64 / denom))
        .collect();
    formatted.join(" ")
}

/// Emits all per-frame pacing, call-duration, fence-latency, and Sleep telemetry.
pub(crate) fn report(frame_count: f64) {
    let denom = frame_count.max(1.0);
    emit_sleep_report(denom);

    let draws_hist = format_histogram(Then::Draw, denom, 0);
    let exec_hist = format_histogram(Then::Execute, denom, 1);
    if !draws_hist.is_empty() {
        tracing::info!(
            "the title's frame by millisecond after its present (PEGASUS_CARD_TIMES), per frame over {denom:.0} \
             frames, starting at the first millisecond (the {MS_BUCKETS}th holds everything later): draws \
             and dispatches recorded: {draws_hist}; ExecuteCommandLists begun: {exec_hist}",
        );
    }

    let call_lines: Vec<String> = CALL_STATS
        .iter()
        .zip(CALL_LABELS)
        .filter_map(|(acc, label)| {
            let (cnt, us, peak) = acc.drain();
            (cnt > 0).then(|| {
                // "<name> <ms> (<calls>, <longest ms>)", as bench_parse.py reads it.
                format!(
                    "{label} {:.2} ({:.1}, {:.2})",
                    us as f64 / 1000.0 / denom,
                    cnt as f64 / denom,
                    peak as f64 / 1000.0,
                )
            })
        })
        .collect();

    let ev_sleeps = EVENT_SLEEP_COUNT.swap(0, Ordering::Relaxed);
    let ev_us = EVENT_SLEEP_US.swap(0, Ordering::Relaxed);

    let mut fence_rows: Vec<(usize, FenceLatencyStats)> = {
        let mut state = fence_tracker().lock().unwrap_or_else(|p| p.into_inner());
        std::mem::take(&mut state.completed).into_iter().collect()
    };
    fence_rows.sort_by_key(|(_, st)| Reverse(st.completed));
    let fence_lines: Vec<String> = fence_rows
        .iter()
        .map(|(addr, st)| {
            format!(
                "{addr:#x} {:.1} a frame, {:.2} ms on average, {:.2} at most",
                st.completed as f64 / denom,
                st.total_us as f64 / 1000.0 / st.completed.max(1) as f64,
                st.max_us as f64 / 1000.0,
            )
        })
        .collect();

    if call_lines.is_empty() && fence_lines.is_empty() {
        return;
    }

    let fences = if fence_lines.is_empty() {
        String::from("none signalled")
    } else {
        fence_lines.join("; ")
    };
    // Parsed by `tools/bench_gate/bench_parse.py`: keep the fixed words
    // around each value.
    tracing::info!(
        "the title's frame in the layer (PEGASUS_CARD_TIMES), per frame over {denom:.0} frames: its calls as ms \
         inside (calls a frame, the longest in ms): {}; of the waits for a frame event {:.1} a frame slept, \
         {:.2} ms; from the title's signal of a fence to the fence's value: {fences}",
        call_lines.join("; "),
        ev_sleeps as f64 / denom,
        ev_us as f64 / 1000.0 / denom,
    );
}

/// Test-only `tracing` subscriber that keeps each event as one line: the
/// message, then ` name=value` for every other field (values in their
/// `Debug` form, as the log writer prints them).
#[cfg(test)]
pub(crate) mod log_capture {
    use std::fmt::Debug;
    use std::sync::{Arc, Mutex};

    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Metadata, Subscriber};

    #[derive(Default)]
    struct EventText {
        message: String,
        fields: String,
    }

    impl Visit for EventText {
        fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
            if field.name() == "message" {
                self.message = format!("{value:?}");
            } else {
                self.fields += &format!(" {}={value:?}", field.name());
            }
        }

        fn record_str(&mut self, field: &Field, value: &str) {
            if field.name() == "message" {
                self.message = value.to_owned();
            } else {
                self.fields += &format!(" {}={value}", field.name());
            }
        }
    }

    struct Keeper(Arc<Mutex<Vec<String>>>);

    impl Subscriber for Keeper {
        fn enabled(&self, _: &Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }
        fn record(&self, _: &Id, _: &Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn event(&self, event: &Event<'_>) {
            let mut text = EventText::default();
            event.record(&mut text);
            let level = event.metadata().level();
            self.0
                .lock()
                .unwrap()
                .push(format!("{level} {}{}", text.message, text.fields));
        }
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}
    }

    /// Runs `work` on this thread with every event it logs kept, and returns
    /// them as `<LEVEL> <message> <fields>` lines.
    pub(crate) fn lines_of(work: impl FnOnce()) -> Vec<String> {
        let kept = Arc::new(Mutex::new(Vec::new()));
        tracing::subscriber::with_default(Keeper(kept.clone()), work);
        std::mem::take(&mut *kept.lock().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The report's lines with fixed counters; printed with a `BENCHLINE:`
    /// prefix so the bench script's own patterns can be run over them.
    #[test]
    fn report_lines_keep_the_bench_wording() {
        let key = 0x1234 + 1;
        let bucket = lookup_sleep_bucket(key);
        bucket.calls.store(30, Ordering::Relaxed);
        bucket.sleep_ns.store(45_000_000, Ordering::Relaxed);
        bucket.loop_gap_ns.store(3_000_000, Ordering::Relaxed);
        bucket.max_arg_ms.store(1, Ordering::Relaxed);
        CALL_STATS[LayerCall::Present as usize].record(2_500);
        CALL_STATS[LayerCall::Execute as usize].record(400);
        CALL_STATS[LayerCall::Execute as usize].record(600);
        EVENT_SLEEP_COUNT.store(6, Ordering::Relaxed);
        EVENT_SLEEP_US.store(9_000, Ordering::Relaxed);
        TIMELINE_MS[Then::Draw as usize][2].store(300, Ordering::Relaxed);
        fence_tracker().lock().unwrap().completed.insert(
            0xabc0,
            FenceLatencyStats {
                completed: 12,
                total_us: 24_000,
                max_us: 5_000,
            },
        );
        let lines = log_capture::lines_of(|| report(3.0));
        for line in &lines {
            println!("BENCHLINE:{line}");
        }
        let all = lines.join("\n");
        assert!(
            all.contains("+0x1234 Sleep(1) 10.0 calls, 15.000 ms asleep, 1.000 ms between"),
            "{all}"
        );
        assert!(all.contains("threads added up): +0x1234"), "{all}");
        assert!(all.contains("the present 0.83 (0.3, 2.50)"), "{all}");
        assert!(
            all.contains("ExecuteCommandLists 0.33 (0.7, 0.60)"),
            "{all}"
        );
        assert!(
            all.contains("of the waits for a frame event 2.0 a frame slept, 3.00 ms;"),
            "{all}"
        );
        assert!(
            all.contains("0xabc0 4.0 a frame, 2.00 ms on average, 5.00 at most"),
            "{all}"
        );
        assert!(
            all.contains("draws and dispatches recorded: 0 0 100; ExecuteCommandLists begun: "),
            "{all}"
        );
        assert!(lines.iter().all(|l| l.starts_with("INFO ")), "{all}");
    }
}
