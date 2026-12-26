//! DirectStorage diagnostics telemetry and stage-level timing ledger.
//!
//! Tracks codec-mix volume, destination size distributions, nested exclusive
//! worker execution phases via RAII guards, queue/status completion latency
//! percentiles, and staging budget backpressure. When the `diagnostics` feature
//! is disabled, every instrumentation hook compiles to an inline no-op.

use super::RawRequest;

/// Exclusive worker phase attributed inside a single DirectStorage request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(usize)]
pub(super) enum Stage {
    /// Reading source bytes from disk or title memory.
    SourceRead = 0,
    /// RFC 1950 zlib stream inflation.
    ZlibInflate = 1,
    /// BCPack hardware-equivalent texture block decompression.
    BcpackDecode = 2,
    /// Destination buffer writes and GPU page-guard coordination.
    DestWrite = 3,
    /// Persistent decoded-BCPack disk cache I/O and serialization queuing.
    CacheIo = 4,
}

impl Stage {
    #[cfg(any(test, feature = "diagnostics"))]
    const COUNT: usize = 5;

    #[cfg(any(test, feature = "diagnostics"))]
    #[inline]
    const fn index(self) -> usize {
        self as usize
    }
}

/// Terminal classification of a completed DirectStorage request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Outcome {
    /// Uncompressed copy without decompression.
    DirectCopy,
    /// Decoded via zlib and/or BCPack.
    Decompressed,
    /// Served directly from the persistent decoded-BCPack disk cache.
    CacheHit,
    /// Failed with an error HRESULT.
    Errored,
}

impl Outcome {
    #[cfg(feature = "diagnostics")]
    #[inline]
    const fn bucket_index(self) -> Option<usize> {
        match self {
            Self::DirectCopy => Some(0),
            Self::Decompressed => Some(1),
            Self::CacheHit => Some(2),
            Self::Errored => None,
        }
    }
}

/// Monotonic submission marker captured when work enters the DirectStorage scheduler.
#[derive(Clone, Copy)]
pub(super) struct SubmitMark {
    #[cfg(feature = "diagnostics")]
    captured_at: std::time::Instant,
}

impl SubmitMark {
    #[inline]
    pub(super) fn capture() -> Self {
        Self {
            #[cfg(feature = "diagnostics")]
            captured_at: std::time::Instant::now(),
        }
    }
}

/// Runs `work` while charging exclusive wall time to `stage` in `diagnostics` builds.
#[inline]
pub(super) fn measure_stage<T>(stage: Stage, work: impl FnOnce() -> T) -> T {
    #[cfg(feature = "diagnostics")]
    {
        live::measure_stage_inner(stage, work)
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = stage;
        work()
    }
}

/// Records queue wait latency when a worker dequeues a submitted read.
#[inline]
pub(super) fn record_dispatch(mark: SubmitMark) {
    #[cfg(feature = "diagnostics")]
    live::record_dispatch_inner(mark);
    #[cfg(not(feature = "diagnostics"))]
    let _ = mark;
}

/// Records codec/size histograms and drains exclusive stage timings for a finished read.
#[inline]
pub(super) fn record_completion(req: &RawRequest, outcome: Outcome) {
    #[cfg(feature = "diagnostics")]
    live::record_completion_inner(req, outcome);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (req, outcome);
}

/// Records submit-to-signal latency for an `IDStorageStatusArrayX` completion marker.
#[inline]
pub(super) fn record_status_signal(mark: SubmitMark) {
    #[cfg(feature = "diagnostics")]
    live::record_status_signal_inner(mark);
    #[cfg(not(feature = "diagnostics"))]
    let _ = mark;
}

/// Updates the high-water mark of queued ready reads observed after a `Submit`.
#[inline]
pub(super) fn record_queue_backlog(waiting_reads: usize) {
    #[cfg(feature = "diagnostics")]
    live::record_queue_backlog_inner(waiting_reads);
    #[cfg(not(feature = "diagnostics"))]
    let _ = waiting_reads;
}

/// Increments the count of dispatch attempts paused due to staging memory backpressure.
#[inline]
pub(super) fn record_staging_stall() {
    #[cfg(feature = "diagnostics")]
    live::record_staging_stall_inner();
}

/// Emits periodic DirectStorage and disk-cache telemetry on the GPU report cadence.
#[cfg(feature = "diagnostics")]
pub(super) fn emit_report() {
    live::emit_report_inner();
}

#[cfg(any(test, feature = "diagnostics"))]
mod analytics {
    use std::fmt;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::Stage;
    use crate::modules::dstorage::{OPT_BCPACK_MASK, OPT_ZLIB};

    pub(super) const CODEC_SLOTS: usize = 34;
    pub(super) const SIZE_BINS: usize = 8;

    /// Categorizes a DirectStorage request's decompression pipeline into a fixed table slot.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(super) enum PipelineCodec {
        Direct,
        Zlib,
        Bcpack(u8),
        ZlibThenBcpack(u8),
    }

    impl PipelineCodec {
        #[inline]
        pub(super) fn decode_options(options: u64) -> Self {
            let zlib_on = (options & OPT_ZLIB) != 0;
            let bc_id = ((options & OPT_BCPACK_MASK) >> 1) as u8;
            match (zlib_on, bc_id) {
                (false, 0) => Self::Direct,
                (true, 0) => Self::Zlib,
                (false, fmt) => Self::Bcpack(fmt),
                (true, fmt) => Self::ZlibThenBcpack(fmt),
            }
        }

        #[inline]
        pub(super) fn table_slot(self) -> usize {
            match self {
                Self::Direct => 0,
                Self::Zlib => 1,
                Self::Bcpack(fmt) => 2 + usize::from(fmt),
                Self::ZlibThenBcpack(fmt) => 18 + usize::from(fmt),
            }
        }

        pub(super) fn from_table_slot(slot: usize) -> Self {
            match slot {
                0 => Self::Direct,
                1 => Self::Zlib,
                2..=17 => Self::Bcpack((slot - 2) as u8),
                _ => Self::ZlibThenBcpack(slot.saturating_sub(18) as u8),
            }
        }
    }

    impl fmt::Display for PipelineCodec {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match *self {
                Self::Direct => f.write_str("direct"),
                Self::Zlib => f.write_str("zlib"),
                Self::Bcpack(fmt) => write!(f, "BC{fmt}"),
                Self::ZlibThenBcpack(fmt) => write!(f, "zlib+BC{fmt}"),
            }
        }
    }

    /// Maps a destination byte count to one of 8 logarithmic buckets:
    /// `<=4 KiB`, `4-16 KiB`, `16-64 KiB`, `64-256 KiB`, `256 KiB-1 MiB`,
    /// `1-4 MiB`, `4-16 MiB`, and `>16 MiB`.
    #[inline]
    pub(super) fn dest_size_bin(bytes: u64) -> usize {
        const UPPER_BOUNDS: [u64; SIZE_BINS - 1] = [
            4 << 10,
            16 << 10,
            64 << 10,
            256 << 10,
            1 << 20,
            4 << 20,
            16 << 20,
        ];
        UPPER_BOUNDS.partition_point(|&cap| bytes > cap)
    }

    /// Summary latency percentiles (in milliseconds) computed from microsecond samples.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(super) struct PercentileStats {
        pub(super) samples: usize,
        pub(super) p50_ms: f64,
        pub(super) p99_ms: f64,
        pub(super) max_ms: f64,
    }

    impl PercentileStats {
        pub(super) fn compute(micros: &mut [u32]) -> Option<Self> {
            if micros.is_empty() {
                return None;
            }
            micros.sort_unstable();
            let max_idx = micros.len() - 1;
            let quantile_ms = |q: f64| -> f64 {
                let idx = ((max_idx as f64) * q).floor() as usize;
                f64::from(micros[idx.min(max_idx)]) / 1_000.0
            };
            Some(Self {
                samples: micros.len(),
                p50_ms: quantile_ms(0.50),
                p99_ms: quantile_ms(0.99),
                max_ms: f64::from(micros[max_idx]) / 1_000.0,
            })
        }
    }

    impl fmt::Display for PercentileStats {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "p50 {:.2} ms, p99 {:.1} ms, max {:.1} ms (n={})",
                self.p50_ms, self.p99_ms, self.max_ms, self.samples
            )
        }
    }

    /// Monotonic exclusive stage accumulator supporting nested stage scopes.
    #[derive(Debug, Default)]
    pub(super) struct WorkerStageTimer {
        running: Option<(Stage, u64)>,
        accumulated_ns: [u64; Stage::COUNT],
    }

    impl WorkerStageTimer {
        pub(super) fn transition(&mut self, next: Option<Stage>, now_ns: u64) -> Option<Stage> {
            let prev = self.running.map(|(st, _)| st);
            if let Some((active, entered_ns)) = self.running {
                let slot = &mut self.accumulated_ns[active.index()];
                *slot = slot.saturating_add(now_ns.saturating_sub(entered_ns));
            }
            self.running = next.map(|st| (st, now_ns));
            prev
        }

        pub(super) fn drain_totals(&mut self, now_ns: u64) -> [u64; Stage::COUNT] {
            self.transition(None, now_ns);
            std::mem::replace(&mut self.accumulated_ns, [0; Stage::COUNT])
        }
    }

    /// Atomic per-outcome request volume and per-stage nanosecond accumulator.
    pub(super) struct OutcomeBucket {
        count: AtomicU64,
        bytes: AtomicU64,
        stage_ns: [AtomicU64; Stage::COUNT],
    }

    impl OutcomeBucket {
        pub(super) const fn new() -> Self {
            Self {
                count: AtomicU64::new(0),
                bytes: AtomicU64::new(0),
                stage_ns: [const { AtomicU64::new(0) }; Stage::COUNT],
            }
        }

        pub(super) fn record(&self, dest_bytes: u64, spent_ns: &[u64; Stage::COUNT]) {
            self.count.fetch_add(1, Ordering::Relaxed);
            self.bytes.fetch_add(dest_bytes, Ordering::Relaxed);
            for (slot, &delta) in self.stage_ns.iter().zip(spent_ns.iter()) {
                slot.fetch_add(delta, Ordering::Relaxed);
            }
        }

        pub(super) fn drain_summary(&self, label: &str) -> (u64, String) {
            let reqs = self.count.swap(0, Ordering::Relaxed);
            let vol_bytes = self.bytes.swap(0, Ordering::Relaxed);
            let stage_totals: [u64; Stage::COUNT] =
                std::array::from_fn(|i| self.stage_ns[i].swap(0, Ordering::Relaxed));
            let total_ns: u64 = stage_totals.iter().sum();
            let denom = reqs.max(1) as f64;
            let avg_ms = |st: Stage| (stage_totals[st.index()] as f64) / 1_000_000.0 / denom;
            let line = format!(
                "{label} {reqs} ({:.1} MB): read={:.2} inflate={:.2} bcpack={:.2} write={:.2} cache={:.2} ms ({:.2}s total)",
                (vol_bytes as f64) / 1_000_000.0,
                avg_ms(Stage::SourceRead),
                avg_ms(Stage::ZlibInflate),
                avg_ms(Stage::BcpackDecode),
                avg_ms(Stage::DestWrite),
                avg_ms(Stage::CacheIo),
                (total_ns as f64) / 1_000_000_000.0,
            );
            (total_ns, line)
        }
    }
}

#[cfg(feature = "diagnostics")]
mod live {
    use std::cell::RefCell;
    use std::sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    };
    use std::time::Instant;

    use super::analytics::{
        CODEC_SLOTS, OutcomeBucket, PercentileStats, PipelineCodec, SIZE_BINS, WorkerStageTimer,
        dest_size_bin,
    };
    use super::{Outcome, Stage, SubmitMark};
    use crate::modules::dstorage::{OPT_SRC_MEMORY, RawRequest, disk_cache, queue_depth_snapshot};

    const TRACKED_OUTCOMES: usize = 3;

    struct LatencySeries {
        samples_us: Mutex<Vec<u32>>,
    }

    impl LatencySeries {
        const fn new() -> Self {
            Self {
                samples_us: Mutex::new(Vec::new()),
            }
        }

        fn push_since(&self, origin: Instant) {
            let clamped = origin.elapsed().as_micros().min(u128::from(u32::MAX)) as u32;
            self.samples_us
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(clamped);
        }

        fn drain_formatted(&self) -> String {
            let mut drained =
                std::mem::take(&mut *self.samples_us.lock().unwrap_or_else(|p| p.into_inner()));
            PercentileStats::compute(&mut drained)
                .map_or_else(|| String::from("none"), |st| st.to_string())
        }
    }

    struct MetricsHub {
        codec_reqs: [AtomicU64; CODEC_SLOTS],
        codec_vol: [AtomicU64; CODEC_SLOTS],
        dest_bins: [AtomicU64; SIZE_BINS],
        src_file_reqs: AtomicU64,
        src_mem_reqs: AtomicU64,
        failed_reqs: AtomicU64,
        outcomes: [OutcomeBucket; TRACKED_OUTCOMES],
        peak_waiting: AtomicU64,
        staging_pauses: AtomicU64,
        queue_latency: LatencySeries,
        status_latency: LatencySeries,
        window_start: Mutex<Option<Instant>>,
    }

    impl MetricsHub {
        const fn new() -> Self {
            Self {
                codec_reqs: [const { AtomicU64::new(0) }; CODEC_SLOTS],
                codec_vol: [const { AtomicU64::new(0) }; CODEC_SLOTS],
                dest_bins: [const { AtomicU64::new(0) }; SIZE_BINS],
                src_file_reqs: AtomicU64::new(0),
                src_mem_reqs: AtomicU64::new(0),
                failed_reqs: AtomicU64::new(0),
                outcomes: [const { OutcomeBucket::new() }; TRACKED_OUTCOMES],
                peak_waiting: AtomicU64::new(0),
                staging_pauses: AtomicU64::new(0),
                queue_latency: LatencySeries::new(),
                status_latency: LatencySeries::new(),
                window_start: Mutex::new(None),
            }
        }
    }

    static METRICS: MetricsHub = MetricsHub::new();

    fn clock_ns() -> u64 {
        static START_EPOCH: OnceLock<Instant> = OnceLock::new();
        let epoch = *START_EPOCH.get_or_init(Instant::now);
        epoch.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
    }

    thread_local! {
        static STAGE_LEDGER: RefCell<WorkerStageTimer> =
            RefCell::new(WorkerStageTimer::default());
    }

    struct StageScope {
        outer_stage: Option<Stage>,
    }

    impl StageScope {
        fn push(stage: Stage) -> Self {
            let now = clock_ns();
            let outer_stage =
                STAGE_LEDGER.with_borrow_mut(|timer| timer.transition(Some(stage), now));
            Self { outer_stage }
        }
    }

    impl Drop for StageScope {
        fn drop(&mut self) {
            let now = clock_ns();
            STAGE_LEDGER.with_borrow_mut(|timer| {
                timer.transition(self.outer_stage, now);
            });
        }
    }

    pub(super) fn measure_stage_inner<T>(stage: Stage, work: impl FnOnce() -> T) -> T {
        let _scope = StageScope::push(stage);
        work()
    }

    pub(super) fn record_dispatch_inner(mark: SubmitMark) {
        METRICS.queue_latency.push_since(mark.captured_at);
        let mut window = METRICS
            .window_start
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        window.get_or_insert_with(Instant::now);
    }

    pub(super) fn record_completion_inner(req: &RawRequest, outcome: Outcome) {
        let now = clock_ns();
        let spent_ns = STAGE_LEDGER.with_borrow_mut(|timer| timer.drain_totals(now));

        let slot = PipelineCodec::decode_options(req.options).table_slot();
        let dest_bytes = u64::from(req.destination_size);
        METRICS.codec_reqs[slot].fetch_add(1, Ordering::Relaxed);
        METRICS.codec_vol[slot].fetch_add(dest_bytes, Ordering::Relaxed);
        METRICS.dest_bins[dest_size_bin(dest_bytes)].fetch_add(1, Ordering::Relaxed);

        let src_counter = if (req.options & OPT_SRC_MEMORY) != 0 {
            &METRICS.src_mem_reqs
        } else {
            &METRICS.src_file_reqs
        };
        src_counter.fetch_add(1, Ordering::Relaxed);

        match outcome.bucket_index() {
            Some(idx) => METRICS.outcomes[idx].record(dest_bytes, &spent_ns),
            None => {
                METRICS.failed_reqs.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub(super) fn record_status_signal_inner(mark: SubmitMark) {
        METRICS.status_latency.push_since(mark.captured_at);
    }

    pub(super) fn record_queue_backlog_inner(waiting_reads: usize) {
        METRICS
            .peak_waiting
            .fetch_max(waiting_reads as u64, Ordering::Relaxed);
    }

    pub(super) fn record_staging_stall_inner() {
        METRICS.staging_pauses.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn take_u64(counter: &AtomicU64) -> u64 {
        counter.swap(0, Ordering::Relaxed)
    }

    pub(super) fn emit_report_inner() {
        let window_origin = {
            let mut guard = METRICS
                .window_start
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let Some(started) = guard.take() else {
                return;
            };
            started
        };

        let counts: [u64; CODEC_SLOTS] = std::array::from_fn(|i| take_u64(&METRICS.codec_reqs[i]));
        let total_reqs: u64 = counts.iter().sum();
        if total_reqs > 0 {
            *METRICS
                .window_start
                .lock()
                .unwrap_or_else(|p| p.into_inner()) = Some(Instant::now());
        }

        let elapsed_s = window_origin.elapsed().as_secs_f64().max(1e-6);
        let volumes: [u64; CODEC_SLOTS] = std::array::from_fn(|i| take_u64(&METRICS.codec_vol[i]));
        let total_mb = (volumes.iter().sum::<u64>() as f64) / 1_000_000.0;

        let codec_summary: Vec<String> = (0..CODEC_SLOTS)
            .filter(|&slot| counts[slot] > 0)
            .map(|slot| {
                format!(
                    "{} {} ({:.1} MB)",
                    PipelineCodec::from_table_slot(slot),
                    counts[slot],
                    (volumes[slot] as f64) / 1_000_000.0,
                )
            })
            .collect();

        let file_reqs = take_u64(&METRICS.src_file_reqs);
        let mem_reqs = take_u64(&METRICS.src_mem_reqs);
        let err_reqs = take_u64(&METRICS.failed_reqs);
        let codecs_joined = codec_summary.join(", ");
        tracing::debug!(
            "pegasus dstorage [{elapsed_s:.1}s]: reqs={total_reqs} ({total_mb:.1} MB dest, file={file_reqs}, mem={mem_reqs}, err={err_reqs}) | codecs: {codecs_joined}"
        );

        let bins: [u64; SIZE_BINS] = std::array::from_fn(|i| take_u64(&METRICS.dest_bins[i]));
        tracing::debug!(
            "pegasus dstorage sizes: <=4K={} 4-16K={} 16-64K={} 64-256K={} 256K-1M={} 1-4M={} 4-16M={} >16M={}",
            bins[0],
            bins[1],
            bins[2],
            bins[3],
            bins[4],
            bins[5],
            bins[6],
            bins[7]
        );

        const OUTCOME_LABELS: [&str; TRACKED_OUTCOMES] = ["direct", "decoded", "cached"];
        let mut active_ns = 0u64;
        let mut outcome_parts = Vec::with_capacity(TRACKED_OUTCOMES);
        for (bucket, label) in METRICS.outcomes.iter().zip(OUTCOME_LABELS.iter()) {
            let (ns, text) = bucket.drain_summary(label);
            active_ns = active_ns.saturating_add(ns);
            outcome_parts.push(text);
        }

        let avg_workers = (active_ns as f64) / 1_000_000_000.0 / elapsed_s;
        let stages_joined = outcome_parts.join(" | ");
        tracing::debug!(
            "pegasus dstorage stages (avg active workers={avg_workers:.2}): {stages_joined}"
        );

        let (waiting, active) = queue_depth_snapshot();
        let q_lat = METRICS.queue_latency.drain_formatted();
        let s_lat = METRICS.status_latency.drain_formatted();
        let peak_backlog = take_u64(&METRICS.peak_waiting);
        let staging_stalls = take_u64(&METRICS.staging_pauses);
        let (coal_batches, coal_reqs, coal_saved, coal_bytes) =
            crate::modules::dstorage::coalesce_telemetry();
        tracing::debug!(
            "pegasus dstorage latency: queue=[{q_lat}] status=[{s_lat}] | live waiting={waiting} active={active} peak_backlog={peak_backlog} staging_stalls={staging_stalls} | coalesced: batches={coal_batches} reqs={coal_reqs} saved_reads={coal_saved} ({:.1} MB)",
            (coal_bytes as f64) / 1_000_000.0
        );

        disk_cache::emit_report();
    }
}

// Unit tests covering codec classification, size binning, latency percentiles, and stage timers.
#[cfg(test)]
mod stats_tests {
    use super::Stage;
    use super::analytics::{
        CODEC_SLOTS, OutcomeBucket, PercentileStats, PipelineCodec, WorkerStageTimer, dest_size_bin,
    };
    use crate::modules::dstorage::OPT_ZLIB;

    #[test]
    fn codec_kind_roundtrips_all_slots_and_labels() {
        assert_eq!(PipelineCodec::decode_options(0), PipelineCodec::Direct);
        assert_eq!(PipelineCodec::decode_options(OPT_ZLIB), PipelineCodec::Zlib);
        assert_eq!(
            PipelineCodec::decode_options(7 << 1),
            PipelineCodec::Bcpack(7)
        );
        assert_eq!(
            PipelineCodec::decode_options(OPT_ZLIB | (4 << 1)),
            PipelineCodec::ZlibThenBcpack(4)
        );

        assert_eq!(PipelineCodec::Direct.to_string(), "direct");
        assert_eq!(PipelineCodec::Zlib.to_string(), "zlib");
        assert_eq!(PipelineCodec::Bcpack(7).to_string(), "BC7");
        assert_eq!(PipelineCodec::ZlibThenBcpack(1).to_string(), "zlib+BC1");

        for slot in 0..CODEC_SLOTS {
            assert_eq!(PipelineCodec::from_table_slot(slot).table_slot(), slot);
        }
    }

    #[test]
    fn size_buckets_partition_exact_boundaries() {
        assert_eq!(dest_size_bin(0), 0);
        assert_eq!(dest_size_bin(4096), 0);
        assert_eq!(dest_size_bin(4097), 1);
        assert_eq!(dest_size_bin(16 << 10), 1);
        assert_eq!(dest_size_bin((16 << 10) + 1), 2);
        assert_eq!(dest_size_bin(64 << 10), 2);
        assert_eq!(dest_size_bin((64 << 10) + 1), 3);
        assert_eq!(dest_size_bin(256 << 10), 3);
        assert_eq!(dest_size_bin((256 << 10) + 1), 4);
        assert_eq!(dest_size_bin(1 << 20), 4);
        assert_eq!(dest_size_bin((1 << 20) + 1), 5);
        assert_eq!(dest_size_bin(4 << 20), 5);
        assert_eq!(dest_size_bin((4 << 20) + 1), 6);
        assert_eq!(dest_size_bin(16 << 20), 6);
        assert_eq!(dest_size_bin((16 << 20) + 1), 7);
    }

    #[test]
    fn latency_summary_handles_empty_and_percentiles() {
        assert!(PercentileStats::compute(&mut []).is_none());

        let mut single = [2_500u32];
        let one = PercentileStats::compute(&mut single).expect("single sample");
        assert_eq!(one.samples, 1);
        assert!((one.p50_ms - 2.5).abs() < 1e-6);
        assert!((one.max_ms - 2.5).abs() < 1e-6);

        let mut samples: Vec<u32> = (1..=100).rev().map(|v| v * 1_000).collect();
        let summary = PercentileStats::compute(&mut samples).expect("100 samples");
        assert_eq!(summary.samples, 100);
        assert!((summary.p50_ms - 50.0).abs() < 1e-6);
        assert!((summary.p99_ms - 99.0).abs() < 1e-6);
        assert!((summary.max_ms - 100.0).abs() < 1e-6);
        assert!(summary.to_string().contains("n=100"));
    }

    #[test]
    fn exclusive_stage_clock_attributes_nested_intervals_without_double_counting() {
        let mut timer = WorkerStageTimer::default();
        let prev0 = timer.transition(Some(Stage::DestWrite), 1_000);
        assert_eq!(prev0, None);
        let prev1 = timer.transition(Some(Stage::BcpackDecode), 1_300);
        assert_eq!(prev1, Some(Stage::DestWrite));
        let prev2 = timer.transition(Some(Stage::CacheIo), 2_100);
        assert_eq!(prev2, Some(Stage::BcpackDecode));
        timer.transition(prev2, 2_350);
        timer.transition(prev1, 2_500);
        let totals = timer.drain_totals(2_900);
        assert_eq!(totals[Stage::SourceRead as usize], 0);
        assert_eq!(totals[Stage::ZlibInflate as usize], 0);
        assert_eq!(totals[Stage::BcpackDecode as usize], 950);
        assert_eq!(totals[Stage::DestWrite as usize], 700);
        assert_eq!(totals[Stage::CacheIo as usize], 250);
        assert_eq!(timer.drain_totals(3_000), [0; 5]);
    }

    #[test]
    fn outcome_bucket_records_drains_and_resets_counters() {
        let bucket = OutcomeBucket::new();
        bucket.record(1_000_000, &[1_000_000, 0, 2_000_000, 500_000, 0]);
        let (ns, text) = bucket.drain_summary("decoded");
        assert_eq!(ns, 3_500_000);
        assert!(text.starts_with("decoded 1 (1.0 MB):"));
        let (ns_after, text_after) = bucket.drain_summary("decoded");
        assert_eq!(ns_after, 0);
        assert!(text_after.starts_with("decoded 0 (0.0 MB):"));
    }
}
