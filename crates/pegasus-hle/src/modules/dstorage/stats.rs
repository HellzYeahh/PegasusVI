//! DirectStorage execution telemetry for `diagnostics` builds.
//!
//! Tracks request volume by compression pipeline and destination size,
//! exclusive per-stage worker timings via RAII nesting guards, queue and
//! status completion latency percentiles, and staging backpressure.
//! Compiles to zero-cost no-ops when the `diagnostics` feature is disabled.

/// Exclusive execution phase within a DirectStorage worker request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum Stage {
    /// Reading source bytes from disk or copying from title memory.
    SourceRead = 0,
    /// RFC 1950 zlib stream decompression.
    ZlibInflate = 1,
    /// Hardware-equivalent BCPack block texture decompression.
    BcpackDecode = 2,
    /// Destination memory writing and page-guard synchronization.
    DestWrite = 3,
    /// Persistent decoded-BCPack cache lookup, read, or queue copy.
    CacheIo = 4,
}

/// Terminal disposition of a completed DirectStorage request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Outcome {
    /// Copied directly with no decompression stage.
    DirectCopy,
    /// Decompressed via zlib and/or BCPack.
    Decompressed,
    /// Satisfied from the persistent decoded-BCPack cache.
    CacheHit,
    /// Terminated with an error HRESULT.
    Errored,
}

#[cfg(any(test, feature = "diagnostics"))]
mod model {
    use std::fmt;

    use super::Stage;
    use crate::modules::dstorage::{OPT_BCPACK_MASK, OPT_ZLIB};

    pub(super) const STAGE_COUNT: usize = 5;
    pub(super) const CODEC_SLOT_COUNT: usize = 34;
    pub(super) const SIZE_BUCKET_COUNT: usize = 8;

    /// Classification of a request's decompression pipeline into a fixed table slot.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum CodecKind {
        Direct,
        ZlibOnly,
        Bcpack(u8),
        ZlibBcpack(u8),
    }

    impl CodecKind {
        #[inline]
        pub(super) fn from_options(options: u64) -> Self {
            let has_zlib = (options & OPT_ZLIB) != 0;
            let bc_fmt = ((options & OPT_BCPACK_MASK) >> 1) as u8;
            match (has_zlib, bc_fmt) {
                (false, 0) => Self::Direct,
                (true, 0) => Self::ZlibOnly,
                (false, fmt) => Self::Bcpack(fmt),
                (true, fmt) => Self::ZlibBcpack(fmt),
            }
        }

        #[inline]
        pub(super) fn slot_index(self) -> usize {
            match self {
                Self::Direct => 0,
                Self::ZlibOnly => 1,
                Self::Bcpack(fmt) => 2 + usize::from(fmt),
                Self::ZlibBcpack(fmt) => 18 + usize::from(fmt),
            }
        }

        pub(super) fn from_slot(slot: usize) -> Self {
            match slot {
                0 => Self::Direct,
                1 => Self::ZlibOnly,
                2..=17 => Self::Bcpack((slot - 2) as u8),
                _ => Self::ZlibBcpack(slot.saturating_sub(18) as u8),
            }
        }
    }

    impl fmt::Display for CodecKind {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match *self {
                Self::Direct => f.write_str("direct"),
                Self::ZlibOnly => f.write_str("zlib"),
                Self::Bcpack(fmt) => write!(f, "BC{fmt}"),
                Self::ZlibBcpack(fmt) => write!(f, "zlib+BC{fmt}"),
            }
        }
    }

    /// Maps a destination byte length to one of 8 logarithmic size buckets:
    /// `<=4 KiB`, `4-16 KiB`, `16-64 KiB`, `64-256 KiB`, `256 KiB-1 MiB`,
    /// `1-4 MiB`, `4-16 MiB`, `>16 MiB`.
    #[inline]
    pub(super) fn size_bucket(bytes: u64) -> usize {
        const THRESHOLDS: [u64; SIZE_BUCKET_COUNT - 1] = [
            4 << 10,
            16 << 10,
            64 << 10,
            256 << 10,
            1 << 20,
            4 << 20,
            16 << 20,
        ];
        THRESHOLDS.partition_point(|&limit| bytes > limit)
    }

    /// Computed latency percentiles in milliseconds from microsecond samples.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub(super) struct LatencySummary {
        pub(super) count: usize,
        pub(super) p50_ms: f64,
        pub(super) p99_ms: f64,
        pub(super) max_ms: f64,
    }

    impl LatencySummary {
        pub(super) fn from_micros(samples: &mut [u32]) -> Option<Self> {
            if samples.is_empty() {
                return None;
            }
            samples.sort_unstable();
            let last = samples.len() - 1;
            let pick = |pct: f64| -> f64 {
                let idx = ((last as f64) * pct).floor() as usize;
                f64::from(samples[idx.min(last)]) / 1_000.0
            };
            Some(Self {
                count: samples.len(),
                p50_ms: pick(0.50),
                p99_ms: pick(0.99),
                max_ms: f64::from(samples[last]) / 1_000.0,
            })
        }
    }

    impl fmt::Display for LatencySummary {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "p50 {:.2} ms, p99 {:.1} ms, max {:.1} ms (n={})",
                self.p50_ms, self.p99_ms, self.max_ms, self.count
            )
        }
    }

    /// Exclusive per-stage nanosecond accumulator driven by monotonic timestamps.
    #[derive(Debug, Default)]
    pub(super) struct ExclusiveStageClock {
        active: Option<(Stage, u64)>,
        totals_ns: [u64; STAGE_COUNT],
    }

    impl ExclusiveStageClock {
        pub(super) fn switch_to(&mut self, next: Option<Stage>, now_ns: u64) -> Option<Stage> {
            let previous = self.active.map(|(st, _)| st);
            if let Some((current, started_ns)) = self.active {
                self.totals_ns[current as usize] = self.totals_ns[current as usize]
                    .saturating_add(now_ns.saturating_sub(started_ns));
            }
            self.active = next.map(|st| (st, now_ns));
            previous
        }

        pub(super) fn finish_and_reset(&mut self, now_ns: u64) -> [u64; STAGE_COUNT] {
            self.switch_to(None, now_ns);
            std::mem::replace(&mut self.totals_ns, [0; STAGE_COUNT])
        }
    }
}

#[cfg(not(feature = "diagnostics"))]
mod disabled {
    use super::{Outcome, Stage};
    use crate::modules::dstorage::RawRequest;

    /// Zero-sized placeholder timestamp for non-diagnostics builds.
    #[derive(Clone, Copy)]
    pub struct SubmitMark;

    impl SubmitMark {
        #[inline]
        pub fn capture() -> Self {
            Self
        }
    }

    #[inline]
    pub fn measure_stage<T>(_: Stage, work: impl FnOnce() -> T) -> T {
        work()
    }

    #[inline]
    pub fn record_dispatch(_: SubmitMark) {}

    #[inline]
    pub fn record_completion(_: &RawRequest, _: Outcome) {}

    #[inline]
    pub fn record_status_signal(_: SubmitMark) {}

    #[inline]
    pub fn record_queue_backlog(_: usize) {}

    #[inline]
    pub fn record_staging_stall() {}
}

#[cfg(not(feature = "diagnostics"))]
pub(super) use disabled::*;

#[cfg(feature = "diagnostics")]
mod enabled {
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    use super::model::{
        CODEC_SLOT_COUNT, CodecKind, ExclusiveStageClock, LatencySummary, SIZE_BUCKET_COUNT,
        STAGE_COUNT, size_bucket,
    };
    use super::{Outcome, Stage};
    use crate::modules::dstorage::{OPT_SRC_MEMORY, RawRequest, disk_cache, queue_depth_snapshot};

    const OUTCOME_COUNT: usize = 3;

    /// Monotonic submission timestamp captured when work enters the scheduler.
    #[derive(Clone, Copy)]
    pub struct SubmitMark(Instant);

    impl SubmitMark {
        #[inline]
        pub fn capture() -> Self {
            Self(Instant::now())
        }
    }

    struct TelemetryBank {
        codec_counts: [AtomicU64; CODEC_SLOT_COUNT],
        codec_bytes: [AtomicU64; CODEC_SLOT_COUNT],
        size_buckets: [AtomicU64; SIZE_BUCKET_COUNT],
        file_sources: AtomicU64,
        memory_sources: AtomicU64,
        errored: AtomicU64,
        outcome_counts: [AtomicU64; OUTCOME_COUNT],
        outcome_bytes: [AtomicU64; OUTCOME_COUNT],
        stage_ns: [[AtomicU64; STAGE_COUNT]; OUTCOME_COUNT],
        peak_backlog: AtomicU64,
        staging_stalls: AtomicU64,
        queue_wait_us: Mutex<Vec<u32>>,
        status_wait_us: Mutex<Vec<u32>>,
        window_origin: Mutex<Option<Instant>>,
    }

    impl TelemetryBank {
        const fn new() -> Self {
            Self {
                codec_counts: [const { AtomicU64::new(0) }; CODEC_SLOT_COUNT],
                codec_bytes: [const { AtomicU64::new(0) }; CODEC_SLOT_COUNT],
                size_buckets: [const { AtomicU64::new(0) }; SIZE_BUCKET_COUNT],
                file_sources: AtomicU64::new(0),
                memory_sources: AtomicU64::new(0),
                errored: AtomicU64::new(0),
                outcome_counts: [const { AtomicU64::new(0) }; OUTCOME_COUNT],
                outcome_bytes: [const { AtomicU64::new(0) }; OUTCOME_COUNT],
                stage_ns: [const { [const { AtomicU64::new(0) }; STAGE_COUNT] }; OUTCOME_COUNT],
                peak_backlog: AtomicU64::new(0),
                staging_stalls: AtomicU64::new(0),
                queue_wait_us: Mutex::new(Vec::new()),
                status_wait_us: Mutex::new(Vec::new()),
                window_origin: Mutex::new(None),
            }
        }
    }

    static TELEMETRY: TelemetryBank = TelemetryBank::new();

    fn monotonic_ns() -> u64 {
        static EPOCH: OnceLock<Instant> = OnceLock::new();
        let origin = *EPOCH.get_or_init(Instant::now);
        origin.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
    }

    thread_local! {
        static WORKER_CLOCK: RefCell<ExclusiveStageClock> =
            RefCell::new(ExclusiveStageClock::default());
    }

    /// RAII guard restoring the enclosing stage even if `work` unwinds.
    struct StageGuard {
        enclosing: Option<Stage>,
    }

    impl StageGuard {
        fn enter(stage: Stage) -> Self {
            let now = monotonic_ns();
            let enclosing = WORKER_CLOCK.with_borrow_mut(|clk| clk.switch_to(Some(stage), now));
            Self { enclosing }
        }
    }

    impl Drop for StageGuard {
        fn drop(&mut self) {
            let now = monotonic_ns();
            WORKER_CLOCK.with_borrow_mut(|clk| {
                clk.switch_to(self.enclosing, now);
            });
        }
    }

    /// Executes `work` while charging exclusive time to `stage`.
    pub fn measure_stage<T>(stage: Stage, work: impl FnOnce() -> T) -> T {
        let _guard = StageGuard::enter(stage);
        work()
    }

    fn record_micros(samples: &Mutex<Vec<u32>>, elapsed_us: u128) {
        let clamped = elapsed_us.min(u128::from(u32::MAX)) as u32;
        samples
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .push(clamped);
    }

    /// Records the moment a worker pops a submitted request for execution.
    pub fn record_dispatch(enqueued_at: SubmitMark) {
        record_micros(
            &TELEMETRY.queue_wait_us,
            enqueued_at.0.elapsed().as_micros(),
        );
        let mut origin = TELEMETRY
            .window_origin
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        origin.get_or_insert_with(Instant::now);
    }

    /// Records request counters and drains the worker thread's exclusive stage clock.
    pub fn record_completion(req: &RawRequest, outcome: Outcome) {
        let now = monotonic_ns();
        let spent = WORKER_CLOCK.with_borrow_mut(|clk| clk.finish_and_reset(now));

        let codec_slot = CodecKind::from_options(req.options).slot_index();
        let dest_bytes = u64::from(req.destination_size);
        TELEMETRY.codec_counts[codec_slot].fetch_add(1, Relaxed);
        TELEMETRY.codec_bytes[codec_slot].fetch_add(dest_bytes, Relaxed);
        TELEMETRY.size_buckets[size_bucket(dest_bytes)].fetch_add(1, Relaxed);

        if (req.options & OPT_SRC_MEMORY) != 0 {
            TELEMETRY.memory_sources.fetch_add(1, Relaxed);
        } else {
            TELEMETRY.file_sources.fetch_add(1, Relaxed);
        }

        let outcome_idx = match outcome {
            Outcome::DirectCopy => 0,
            Outcome::Decompressed => 1,
            Outcome::CacheHit => 2,
            Outcome::Errored => {
                TELEMETRY.errored.fetch_add(1, Relaxed);
                return;
            }
        };

        TELEMETRY.outcome_counts[outcome_idx].fetch_add(1, Relaxed);
        TELEMETRY.outcome_bytes[outcome_idx].fetch_add(dest_bytes, Relaxed);
        for idx in 0..STAGE_COUNT {
            TELEMETRY.stage_ns[outcome_idx][idx].fetch_add(spent[idx], Relaxed);
        }
    }

    /// Records Submit-to-status completion latency.
    pub fn record_status_signal(submitted_at: SubmitMark) {
        record_micros(
            &TELEMETRY.status_wait_us,
            submitted_at.0.elapsed().as_micros(),
        );
    }

    /// Tracks peak queued-read backlog observed immediately after a Submit.
    pub fn record_queue_backlog(waiting_reads: usize) {
        TELEMETRY
            .peak_backlog
            .fetch_max(waiting_reads as u64, Relaxed);
    }

    /// Increments the count of dispatch attempts blocked by staging budget.
    pub fn record_staging_stall() {
        TELEMETRY.staging_stalls.fetch_add(1, Relaxed);
    }

    fn drain_counter(counter: &AtomicU64) -> u64 {
        counter.swap(0, Relaxed)
    }

    fn bytes_to_mb(bytes: u64) -> f64 {
        (bytes as f64) / 1_000_000.0
    }

    fn format_latencies(bucket: &Mutex<Vec<u32>>) -> String {
        let mut drained =
            std::mem::take(&mut *bucket.lock().unwrap_or_else(|poison| poison.into_inner()));
        match LatencySummary::from_micros(&mut drained) {
            Some(summary) => summary.to_string(),
            None => String::from("none"),
        }
    }

    /// Periodic diagnostics report invoked on the GPU telemetry cadence.
    pub fn emit_report() {
        let mut origin_guard = TELEMETRY
            .window_origin
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let Some(window_start) = origin_guard.take() else {
            return;
        };

        let counts: [u64; CODEC_SLOT_COUNT] =
            std::array::from_fn(|i| drain_counter(&TELEMETRY.codec_counts[i]));
        let total_reqs: u64 = counts.iter().sum();
        if total_reqs > 0 {
            *origin_guard = Some(Instant::now());
        }
        drop(origin_guard);

        let elapsed_s = window_start.elapsed().as_secs_f64().max(1e-6);
        let bytes: [u64; CODEC_SLOT_COUNT] =
            std::array::from_fn(|i| drain_counter(&TELEMETRY.codec_bytes[i]));
        let total_bytes: u64 = bytes.iter().sum();

        let mut breakdown = Vec::new();
        for slot in 0..CODEC_SLOT_COUNT {
            if counts[slot] > 0 {
                breakdown.push(format!(
                    "{} {} ({:.1} MB)",
                    CodecKind::from_slot(slot),
                    counts[slot],
                    bytes_to_mb(bytes[slot])
                ));
            }
        }

        let file_cnt = drain_counter(&TELEMETRY.file_sources);
        let mem_cnt = drain_counter(&TELEMETRY.memory_sources);
        let err_cnt = drain_counter(&TELEMETRY.errored);
        tracing::debug!(
            "pegasus dstorage [{elapsed_s:.1}s]: reqs={total_reqs} ({:.1} MB dest, file={file_cnt}, mem={mem_cnt}, err={err_cnt}) | codecs: {}",
            bytes_to_mb(total_bytes),
            breakdown.join(", ")
        );

        let hist: [u64; SIZE_BUCKET_COUNT] =
            std::array::from_fn(|i| drain_counter(&TELEMETRY.size_buckets[i]));
        tracing::debug!(
            "pegasus dstorage sizes: <=4K={} 4-16K={} 16-64K={} 64-256K={} 256K-1M={} 1-4M={} 4-16M={} >16M={}",
            hist[0],
            hist[1],
            hist[2],
            hist[3],
            hist[4],
            hist[5],
            hist[6],
            hist[7]
        );

        let labels = ["direct", "decoded", "cached"];
        let mut active_ns_total = 0u64;
        let mut phase_lines = Vec::with_capacity(OUTCOME_COUNT);
        for (idx, label) in labels.iter().enumerate() {
            let n = drain_counter(&TELEMETRY.outcome_counts[idx]);
            let vol = drain_counter(&TELEMETRY.outcome_bytes[idx]);
            let stage_totals: [u64; STAGE_COUNT] =
                std::array::from_fn(|st| drain_counter(&TELEMETRY.stage_ns[idx][st]));
            let sum_ns: u64 = stage_totals.iter().sum();
            active_ns_total = active_ns_total.saturating_add(sum_ns);
            let denom = n.max(1) as f64;
            let avg_ms = |st: Stage| (stage_totals[st as usize] as f64) / 1_000_000.0 / denom;
            phase_lines.push(format!(
                "{label} {n} ({:.1} MB): read={:.2} inflate={:.2} bcpack={:.2} write={:.2} cache={:.2} ms ({:.2}s total)",
                bytes_to_mb(vol),
                avg_ms(Stage::SourceRead),
                avg_ms(Stage::ZlibInflate),
                avg_ms(Stage::BcpackDecode),
                avg_ms(Stage::DestWrite),
                avg_ms(Stage::CacheIo),
                (sum_ns as f64) / 1_000_000_000.0
            ));
        }

        let avg_concurrency = (active_ns_total as f64) / 1_000_000_000.0 / elapsed_s;
        tracing::debug!(
            "pegasus dstorage stages (avg active workers={avg_concurrency:.2}): {}",
            phase_lines.join(" | ")
        );

        let (waiting, active) = queue_depth_snapshot();
        tracing::debug!(
            "pegasus dstorage latency: queue=[{}] status=[{}] | live waiting={waiting} active={active} peak_backlog={} staging_stalls={}",
            format_latencies(&TELEMETRY.queue_wait_us),
            format_latencies(&TELEMETRY.status_wait_us),
            drain_counter(&TELEMETRY.peak_backlog),
            drain_counter(&TELEMETRY.staging_stalls),
        );

        disk_cache::emit_report();
    }
}

#[cfg(feature = "diagnostics")]
pub(super) use enabled::*;

#[cfg(test)]
mod tests {
    use super::Stage;
    use super::model::{
        CODEC_SLOT_COUNT, CodecKind, ExclusiveStageClock, LatencySummary, size_bucket,
    };
    use crate::modules::dstorage::OPT_ZLIB;

    #[test]
    fn codec_kind_roundtrips_all_slots_and_labels() {
        assert_eq!(CodecKind::from_options(0), CodecKind::Direct);
        assert_eq!(CodecKind::from_options(OPT_ZLIB), CodecKind::ZlibOnly);
        assert_eq!(CodecKind::from_options(7 << 1), CodecKind::Bcpack(7));
        assert_eq!(
            CodecKind::from_options(OPT_ZLIB | (4 << 1)),
            CodecKind::ZlibBcpack(4)
        );

        assert_eq!(CodecKind::Direct.to_string(), "direct");
        assert_eq!(CodecKind::ZlibOnly.to_string(), "zlib");
        assert_eq!(CodecKind::Bcpack(7).to_string(), "BC7");
        assert_eq!(CodecKind::ZlibBcpack(1).to_string(), "zlib+BC1");

        for slot in 0..CODEC_SLOT_COUNT {
            let kind = CodecKind::from_slot(slot);
            assert_eq!(kind.slot_index(), slot);
        }
    }

    #[test]
    fn size_buckets_partition_exact_boundaries() {
        assert_eq!(size_bucket(0), 0);
        assert_eq!(size_bucket(4096), 0);
        assert_eq!(size_bucket(4097), 1);
        assert_eq!(size_bucket(16 << 10), 1);
        assert_eq!(size_bucket((16 << 10) + 1), 2);
        assert_eq!(size_bucket(64 << 10), 2);
        assert_eq!(size_bucket((64 << 10) + 1), 3);
        assert_eq!(size_bucket(256 << 10), 3);
        assert_eq!(size_bucket((256 << 10) + 1), 4);
        assert_eq!(size_bucket(1 << 20), 4);
        assert_eq!(size_bucket((1 << 20) + 1), 5);
        assert_eq!(size_bucket(4 << 20), 5);
        assert_eq!(size_bucket((4 << 20) + 1), 6);
        assert_eq!(size_bucket(16 << 20), 6);
        assert_eq!(size_bucket((16 << 20) + 1), 7);
    }

    #[test]
    fn latency_summary_handles_empty_and_percentiles() {
        assert!(LatencySummary::from_micros(&mut []).is_none());

        let mut single = [2_500u32];
        let one = LatencySummary::from_micros(&mut single).unwrap();
        assert_eq!(one.count, 1);
        assert!((one.p50_ms - 2.5).abs() < 1e-6);
        assert!((one.max_ms - 2.5).abs() < 1e-6);

        let mut samples: Vec<u32> = (1..=100).rev().map(|v| v * 1_000).collect();
        let summary = LatencySummary::from_micros(&mut samples).unwrap();
        assert_eq!(summary.count, 100);
        assert!((summary.p50_ms - 50.0).abs() < 1e-6);
        assert!((summary.p99_ms - 99.0).abs() < 1e-6);
        assert!((summary.max_ms - 100.0).abs() < 1e-6);
        assert!(summary.to_string().contains("n=100"));
    }

    #[test]
    fn exclusive_stage_clock_attributes_nested_intervals_without_double_counting() {
        let mut clock = ExclusiveStageClock::default();
        let prev0 = clock.switch_to(Some(Stage::DestWrite), 1_000);
        assert_eq!(prev0, None);
        // Nested BcpackDecode runs from 1_300..2_100 (800 ns).
        let prev1 = clock.switch_to(Some(Stage::BcpackDecode), 1_300);
        assert_eq!(prev1, Some(Stage::DestWrite));
        // Inside BcpackDecode, CacheIo runs from 2_100..2_350 (250 ns).
        let prev2 = clock.switch_to(Some(Stage::CacheIo), 2_100);
        assert_eq!(prev2, Some(Stage::BcpackDecode));
        clock.switch_to(prev2, 2_350);
        // Resume BcpackDecode 2_350..2_500 (+150 ns = 950 ns).
        clock.switch_to(prev1, 2_500);
        // Resume DestWrite 2_500..2_900 (+400 ns, total 300 + 400 = 700 ns).
        let totals = clock.finish_and_reset(2_900);
        assert_eq!(totals[Stage::SourceRead as usize], 0);
        assert_eq!(totals[Stage::ZlibInflate as usize], 0);
        assert_eq!(totals[Stage::BcpackDecode as usize], 950);
        assert_eq!(totals[Stage::DestWrite as usize], 700);
        assert_eq!(totals[Stage::CacheIo as usize], 250);
        // After reset, totals are zeroed.
        assert_eq!(clock.finish_and_reset(3_000), [0; 5]);
    }
}
