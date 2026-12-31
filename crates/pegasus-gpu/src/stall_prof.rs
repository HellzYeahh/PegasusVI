//! Zero-overhead per-subsystem CPU stall and wait attribution (`Detour 41`).
//!
//! Captures lock-free atomic per-frame and cumulative session stall durations
//! across hot CPU, sync, streaming, RT, and present hooks with zero per-frame
//! heap allocation. Feeds:
//! - `F10` Black-Box Forensic Snapshots (`state.json -> stall_attribution`)
//! - Augur Sentinel spike records (`events.jsonl` when `frame_ms > 40 ms`)
//! - Live `WARN` attribution lines when an active 3D frame exceeds `60 ms`

use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::diag_snapshot::json::JsonWriter;

/// Minimum frame delta (ms) for attaching per-subsystem stall breakdown to Sentinel records.
pub(crate) const SENTINEL_SPIKE_THRESHOLD_MS: f32 = 40.0;
/// Minimum active-3D frame delta (ms) for emitting a live structured `WARN` attribution line.
const LIVE_WARN_SPIKE_THRESHOLD_MS: f32 = 60.0;
/// Minimum draw count to classify a frame as active 3D gameplay (skips 2D menus/loading screens).
const LIVE_WARN_MIN_3D_DRAWS: u32 = 500;
/// Single-call duration threshold (µs) counted as a heavy spike event (`10 ms`).
const HEAVY_SPIKE_CALL_US: u64 = 10_000;

/// Attributed CPU/sync/streaming/RT wait & work buckets.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StallBucket {
    CpuTurboFenceWait = 0,
    CpuTurboJobSpin = 1,
    FgLeadSleep = 2,
    SubrenderSchedHold = 3,
    SubrenderSchedExec = 4,
    ClwbDeliver = 5,
    ClwbDrain = 6,
    DirectRage = 7,
    RtSlotsRemake = 8,
    RrObjectMvs = 9,
    DstorageEnqueueWait = 10,
    DstorageCoalesce = 11,
    ResidentBarUpload = 12,
    FenceWait = 13,
    PresentWait = 14,
    QueueSubmitLock = 15,
    SubmitClearTheWay = 16,
    RelayWait = 17,
    ReflexSleep = 18,
    TexReaderDrain = 19,
    ShadowRefresh = 20,
}

/// Number of tracked [`StallBucket`] entries.
pub const BUCKET_COUNT: usize = 21;

/// Ordered table of `(bucket, stable_json_key)` pairs.
pub const BUCKET_META: [(StallBucket, &str); BUCKET_COUNT] = [
    (StallBucket::CpuTurboFenceWait, "cpu_turbo_fence_wait"),
    (StallBucket::CpuTurboJobSpin, "cpu_turbo_job_spin"),
    (StallBucket::FgLeadSleep, "fg_lead_sleep"),
    (StallBucket::SubrenderSchedHold, "subrender_sched_hold"),
    (StallBucket::SubrenderSchedExec, "subrender_sched_exec"),
    (StallBucket::ClwbDeliver, "clwb_deliver"),
    (StallBucket::ClwbDrain, "clwb_drain"),
    (StallBucket::DirectRage, "direct_rage"),
    (StallBucket::RtSlotsRemake, "rt_slots_remake"),
    (StallBucket::RrObjectMvs, "rr_object_mvs"),
    (StallBucket::DstorageEnqueueWait, "dstorage_enqueue_wait"),
    (StallBucket::DstorageCoalesce, "dstorage_coalesce"),
    (StallBucket::ResidentBarUpload, "resident_bar_upload"),
    (StallBucket::FenceWait, "fence_wait"),
    (StallBucket::PresentWait, "present_wait"),
    (StallBucket::QueueSubmitLock, "queue_submit_lock"),
    (StallBucket::SubmitClearTheWay, "submit_clear_the_way"),
    (StallBucket::RelayWait, "relay_wait"),
    (StallBucket::ReflexSleep, "reflex_sleep"),
    (StallBucket::TexReaderDrain, "tex_reader_drain"),
    (StallBucket::ShadowRefresh, "shadow_refresh"),
];

impl StallBucket {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        BUCKET_META[self as usize].1
    }
}

#[repr(align(64))]
struct AtomicBucket {
    frame_total_us: AtomicU64,
    frame_max_us: AtomicU64,
    frame_calls: AtomicU64,
    session_total_us: AtomicU64,
    session_max_us: AtomicU64,
    session_calls: AtomicU64,
    session_spikes_10ms: AtomicU64,
}

impl AtomicBucket {
    const fn new() -> Self {
        Self {
            frame_total_us: AtomicU64::new(0),
            frame_max_us: AtomicU64::new(0),
            frame_calls: AtomicU64::new(0),
            session_total_us: AtomicU64::new(0),
            session_max_us: AtomicU64::new(0),
            session_calls: AtomicU64::new(0),
            session_spikes_10ms: AtomicU64::new(0),
        }
    }

    #[inline]
    fn record(&self, elapsed_us: u64) {
        self.frame_calls.fetch_add(1, Ordering::Relaxed);
        self.session_calls.fetch_add(1, Ordering::Relaxed);
        if elapsed_us == 0 {
            return;
        }
        self.frame_total_us.fetch_add(elapsed_us, Ordering::Relaxed);
        self.frame_max_us.fetch_max(elapsed_us, Ordering::Relaxed);
        self.session_total_us
            .fetch_add(elapsed_us, Ordering::Relaxed);
        self.session_max_us.fetch_max(elapsed_us, Ordering::Relaxed);
        if elapsed_us >= HEAVY_SPIKE_CALL_US {
            self.session_spikes_10ms.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    fn take_frame(&self) -> (u64, u64, u64) {
        (
            self.frame_total_us.swap(0, Ordering::Relaxed),
            self.frame_max_us.swap(0, Ordering::Relaxed),
            self.frame_calls.swap(0, Ordering::Relaxed),
        )
    }

    #[inline]
    fn read_session(&self) -> BucketSessionTotals {
        BucketSessionTotals {
            total_us: self.session_total_us.load(Ordering::Relaxed),
            max_us: self.session_max_us.load(Ordering::Relaxed),
            calls: self.session_calls.load(Ordering::Relaxed),
            spikes_10ms: self.session_spikes_10ms.load(Ordering::Relaxed),
        }
    }
}

static BUCKETS: [AtomicBucket; BUCKET_COUNT] = [const { AtomicBucket::new() }; BUCKET_COUNT];

/// Per-frame zero-allocation stall breakdown captured on Present.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameStallSnapshot {
    pub frame_seq: u64,
    pub frame_ms: f32,
    pub draws: u32,
    pub total_us: [u64; BUCKET_COUNT],
    pub max_us: [u64; BUCKET_COUNT],
    pub calls: [u64; BUCKET_COUNT],
}

impl Default for FrameStallSnapshot {
    fn default() -> Self {
        Self {
            frame_seq: 0,
            frame_ms: 0.0,
            draws: 0,
            total_us: [0; BUCKET_COUNT],
            max_us: [0; BUCKET_COUNT],
            calls: [0; BUCKET_COUNT],
        }
    }
}

impl FrameStallSnapshot {
    /// Writes non-zero per-subsystem buckets into a compact JSON object (`total_ms`,
    /// `max_ms`, `calls`) for Sentinel spike records and F10 `state.json`.
    pub(crate) fn write_json_fields(&self, w: &mut JsonWriter) {
        w.key_u64("frame_seq", self.frame_seq);
        w.key_f64("frame_ms", f64::from(self.frame_ms));
        w.key_u64("draws", u64::from(self.draws));
        w.key_object("buckets");
        for &(bucket, name) in &BUCKET_META {
            let i = bucket.index();
            if self.total_us[i] == 0 && self.calls[i] == 0 {
                continue;
            }
            w.key_object(name);
            w.key_f64("total_ms", self.total_us[i] as f64 / 1000.0);
            w.key_f64("max_ms", self.max_us[i] as f64 / 1000.0);
            w.key_u64("calls", self.calls[i]);
            w.end_object();
        }
        w.end_object();
    }

    /// Formats the top non-zero contributors (>= 0.1 ms) sorted by descending `total_us`.
    pub(crate) fn format_top_contributors(&self) -> String {
        let mut ranked: Vec<(usize, u64, u64, u64)> = (0..BUCKET_COUNT)
            .filter_map(|i| {
                let tot = self.total_us[i];
                (tot >= 100).then_some((i, tot, self.max_us[i], self.calls[i]))
            })
            .collect();
        ranked.sort_by_key(|a| std::cmp::Reverse(a.1));
        if ranked.is_empty() {
            return String::from("(none>=0.1ms)");
        }
        let mut out = String::with_capacity(ranked.len() * 32);
        for (idx, (b, tot, max, calls)) in ranked.into_iter().take(8).enumerate() {
            if idx > 0 {
                out.push(' ');
            }
            let _ = write!(
                out,
                "{}={:.2}ms(max={:.2}ms,n={})",
                BUCKET_META[b].1,
                tot as f64 / 1000.0,
                max as f64 / 1000.0,
                calls
            );
        }
        out
    }
}

/// Cumulative session totals for one [`StallBucket`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BucketSessionTotals {
    pub total_us: u64,
    pub max_us: u64,
    pub calls: u64,
    pub spikes_10ms: u64,
}

/// Full session + worst-spike snapshot exported into F10 `state.json`.
#[derive(Clone, Copy, Debug)]
pub struct StallStateSnapshot {
    pub last_frame: FrameStallSnapshot,
    pub worst_3d_spike: Option<FrameStallSnapshot>,
    pub last_spike_gt40ms: Option<FrameStallSnapshot>,
    pub session: [BucketSessionTotals; BUCKET_COUNT],
}

impl Default for StallStateSnapshot {
    fn default() -> Self {
        Self {
            last_frame: FrameStallSnapshot::default(),
            worst_3d_spike: None,
            last_spike_gt40ms: None,
            session: [BucketSessionTotals::default(); BUCKET_COUNT],
        }
    }
}

impl StallStateSnapshot {
    pub(crate) fn write_json(&self, w: &mut JsonWriter) {
        w.key_object("last_frame");
        self.last_frame.write_json_fields(w);
        w.end_object();

        if let Some(spike) = &self.last_spike_gt40ms {
            w.key_object("last_spike_gt40ms");
            spike.write_json_fields(w);
            w.end_object();
        } else {
            w.key_null("last_spike_gt40ms");
        }

        if let Some(worst) = &self.worst_3d_spike {
            w.key_object("worst_3d_spike");
            worst.write_json_fields(w);
            w.end_object();
        } else {
            w.key_null("worst_3d_spike");
        }

        w.key_object("session_totals");
        for &(bucket, name) in &BUCKET_META {
            let s = self.session[bucket.index()];
            if s.calls == 0 && s.total_us == 0 {
                continue;
            }
            w.key_object(name);
            w.key_f64("total_ms", s.total_us as f64 / 1000.0);
            w.key_f64("max_ms", s.max_us as f64 / 1000.0);
            w.key_u64("calls", s.calls);
            w.key_u64("spikes_gt10ms", s.spikes_10ms);
            w.end_object();
        }
        w.end_object();
    }
}

struct RecordedFrames {
    last_frame: FrameStallSnapshot,
    last_spike_gt40ms: Option<FrameStallSnapshot>,
    worst_3d_spike: Option<FrameStallSnapshot>,
}

impl RecordedFrames {
    const fn new() -> Self {
        Self {
            last_frame: FrameStallSnapshot {
                frame_seq: 0,
                frame_ms: 0.0,
                draws: 0,
                total_us: [0; BUCKET_COUNT],
                max_us: [0; BUCKET_COUNT],
                calls: [0; BUCKET_COUNT],
            },
            last_spike_gt40ms: None,
            worst_3d_spike: None,
        }
    }
}

static RECORDED: Mutex<RecordedFrames> = Mutex::new(RecordedFrames::new());

/// Records an already-measured duration (`elapsed_us`) into `bucket` with zero
/// heap allocation and zero extra clock calls.
#[inline]
pub fn record_us(bucket: StallBucket, elapsed_us: u64) {
    BUCKETS[bucket.index()].record(elapsed_us);
}

/// Scoped RAII guard measuring elapsed wall time around a lock, wait, or heavy
/// hook boundary and recording it into `bucket` on drop.
pub struct StallScope {
    bucket: StallBucket,
    started: Instant,
}

impl StallScope {
    #[inline]
    pub fn enter(bucket: StallBucket) -> Self {
        Self {
            bucket,
            started: Instant::now(),
        }
    }
}

impl Drop for StallScope {
    #[inline]
    fn drop(&mut self) {
        let us = self.started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        record_us(self.bucket, us);
    }
}

/// Convenience helper returning a [`StallScope`] for `bucket`.
#[inline]
pub fn scope(bucket: StallBucket) -> StallScope {
    StallScope::enter(bucket)
}

/// Called once per Present from `host/frame_meter.rs`: atomically drains all
/// per-frame buckets, updates the latest & worst-spike snapshots, and logs a
/// structured attribution `WARN` when an active 3D frame exceeds `60 ms`.
pub(crate) fn on_present_frame(frame_seq: u64, frame_ms: f32, draws: u32) -> FrameStallSnapshot {
    let mut snap = FrameStallSnapshot {
        frame_seq,
        frame_ms,
        draws,
        total_us: [0; BUCKET_COUNT],
        max_us: [0; BUCKET_COUNT],
        calls: [0; BUCKET_COUNT],
    };
    for i in 0..BUCKET_COUNT {
        let (tot, max, calls) = BUCKETS[i].take_frame();
        snap.total_us[i] = tot;
        snap.max_us[i] = max;
        snap.calls[i] = calls;
    }

    let is_3d = draws >= LIVE_WARN_MIN_3D_DRAWS;
    let suppressed = pegasus_core::inquisitor::is_autopsy_suppressed(frame_seq);
    {
        let mut rec = RECORDED.lock().unwrap_or_else(|p| p.into_inner());
        rec.last_frame = snap;
        if !suppressed && frame_ms > SENTINEL_SPIKE_THRESHOLD_MS && is_3d {
            rec.last_spike_gt40ms = Some(snap);
            let replace_worst = rec
                .worst_3d_spike
                .is_none_or(|prev| frame_ms >= prev.frame_ms);
            if replace_worst {
                rec.worst_3d_spike = Some(snap);
            }
        }
    }

    if !suppressed && is_3d && frame_ms >= LIVE_WARN_SPIKE_THRESHOLD_MS {
        tracing::warn!(
            frame_seq,
            frame_ms = format_args!("{frame_ms:.1}"),
            draws,
            top = %snap.format_top_contributors(),
            "stall_prof: 3D frame spike >60ms"
        );
    }

    snap
}

/// Returns the most recent per-frame snapshot captured at Present (for Sentinel).
pub(crate) fn last_frame_snapshot() -> FrameStallSnapshot {
    RECORDED
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .last_frame
}

/// Returns the full session + worst-spike attribution snapshot for F10 `state.json`.
pub(crate) fn capture_state_snapshot() -> StallStateSnapshot {
    let mut session = [BucketSessionTotals::default(); BUCKET_COUNT];
    for (i, slot) in session.iter_mut().enumerate() {
        *slot = BUCKETS[i].read_session();
    }
    let rec = RECORDED.lock().unwrap_or_else(|p| p.into_inner());
    StallStateSnapshot {
        last_frame: rec.last_frame,
        worst_3d_spike: rec.worst_3d_spike,
        last_spike_gt40ms: rec.last_spike_gt40ms,
        session,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_indices_match_meta_table() {
        for (idx, &(bucket, name)) in BUCKET_META.iter().enumerate() {
            assert_eq!(bucket.index(), idx);
            assert_eq!(bucket.name(), name);
            assert!(!name.is_empty());
        }
    }

    #[test]
    fn frame_snapshot_ranks_top_contributors_and_emits_valid_json() {
        let mut snap = FrameStallSnapshot {
            frame_seq: 42,
            frame_ms: 145.5,
            draws: 9100,
            ..FrameStallSnapshot::default()
        };
        snap.total_us[StallBucket::FenceWait.index()] = 82_400;
        snap.max_us[StallBucket::FenceWait.index()] = 82_400;
        snap.calls[StallBucket::FenceWait.index()] = 1;
        snap.total_us[StallBucket::QueueSubmitLock.index()] = 14_200;
        snap.max_us[StallBucket::QueueSubmitLock.index()] = 7_500;
        snap.calls[StallBucket::QueueSubmitLock.index()] = 3;

        let summary = snap.format_top_contributors();
        assert!(
            summary.starts_with("fence_wait=82.40ms(max=82.40ms,n=1) queue_submit_lock=14.20ms"),
            "unexpected summary: {summary}"
        );

        let mut w = JsonWriter::compact(256);
        w.begin_object();
        snap.write_json_fields(&mut w);
        w.end_object();
        let json = w.into_string();
        assert!(json.contains("\"fence_wait\""));
        assert!(json.contains("\"queue_submit_lock\""));
        assert!(!json.contains("\"reflex_sleep\""));
    }

    #[test]
    fn autopsy_suppressed_frame_does_not_overwrite_worst_3d_spike() {
        let _guard = crate::inquisitor_bridge::INQUISITOR_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        {
            let mut rec = RECORDED.lock().unwrap_or_else(|p| p.into_inner());
            rec.worst_3d_spike = None;
            rec.last_spike_gt40ms = None;
        }
        pegasus_core::inquisitor::suppress_autopsy_frames_until(5002);

        // Suppressed capture frame 5001 and +1 grace frame 5002 MUST NOT record as spikes.
        let _ = on_present_frame(5001, 1680.0, 12_000);
        let _ = on_present_frame(5002, 140.0, 12_000);
        let snap_suppressed = capture_state_snapshot();
        assert!(snap_suppressed.worst_3d_spike.is_none());
        assert!(snap_suppressed.last_spike_gt40ms.is_none());

        // Real gameplay spike on unsuppressed frame 5003 MUST still record cleanly.
        let _ = on_present_frame(5003, 72.5, 12_000);
        let snap_real = capture_state_snapshot();
        assert_eq!(
            snap_real.worst_3d_spike.expect("real spike").frame_seq,
            5003
        );
        pegasus_core::inquisitor::clear_autopsy_suppression();
    }
}
