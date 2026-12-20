//! Input pipeline diagnostics and end-to-end latency telemetry.
//!
//! Collects per-reporting-window statistics for `gameinput.dll` (reading call
//! rates, reading freshness, poll-thread timing, XInput/rumble durations,
//! input-change-to-present latency, and cross-device echo detection) and emits
//! structured `tracing::debug!` summaries on `pegasus_gpu::on_every_report`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::thread::ThreadId;
use std::time::Duration;

use super::{DEVICES, PADS, PadState};

const RESERVOIR_LIMIT: usize = 16_384;
const MAX_UNREAD_PER_PAD: usize = 128;
const RECENT_ACTIVE_CAP: usize = 128;
const ECHO_WINDOW_US: u64 = 10_000_000;
const PAD_SLOT_COUNT: usize = PADS + 1;
const QUERY_OP_COUNT: usize = 4;
const ACTIVE_AXIS_THRESHOLD: f32 = 0.25;
const MATCH_AXIS_EPSILON: f32 = 0.03;

/// `IGameInput` reading query operations tracked per device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QueryOp {
    Current,
    Next,
    Previous,
    Temporal,
}

impl QueryOp {
    const ALL: [Self; QUERY_OP_COUNT] = [Self::Current, Self::Next, Self::Previous, Self::Temporal];

    const fn slot_index(self) -> usize {
        match self {
            Self::Current => 0,
            Self::Next => 1,
            Self::Previous => 2,
            Self::Temporal => 3,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Current => "current",
            Self::Next => "next",
            Self::Previous => "previous",
            Self::Temporal => "temporal",
        }
    }
}

#[derive(Default)]
struct MetricReservoir {
    samples: Vec<u32>,
    total: u64,
    peak: u64,
}

impl MetricReservoir {
    fn push(&mut self, value: u64) {
        self.total += 1;
        if value > self.peak {
            self.peak = value;
        }
        if self.samples.len() < RESERVOIR_LIMIT {
            self.samples.push(value.min(u64::from(u32::MAX)) as u32);
        }
    }

    fn push_duration(&mut self, elapsed: Duration) {
        self.push(elapsed.as_micros() as u64);
    }

    fn sample_count(&self) -> u64 {
        self.total
    }

    /// Consumes the reservoir and returns `(count, median, peak)`.
    fn drain(&mut self) -> Option<(u64, u64, u64)> {
        let count = std::mem::take(&mut self.total);
        let peak = std::mem::take(&mut self.peak);
        let mut buf = std::mem::take(&mut self.samples);
        if count == 0 {
            return None;
        }
        let median = if buf.is_empty() {
            0
        } else {
            let mid = buf.len() / 2;
            u64::from(*buf.select_nth_unstable(mid).1)
        };
        Some((count, median, peak))
    }

    fn drain_ms_summary(&mut self) -> String {
        match self.drain() {
            None => String::from("-"),
            Some((_, med, peak)) => {
                format!("{:.1}/{:.1}", med as f64 / 1000.0, peak as f64 / 1000.0)
            }
        }
    }

    fn drain_count_summary(&mut self) -> String {
        match self.drain() {
            None => String::from("-"),
            Some((_, med, peak)) => format!("{med}/{peak}"),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct DeviceQueryWindow {
    totals: [u64; QUERY_OP_COUNT],
    active_frame: u64,
    frame_burst: [u32; QUERY_OP_COUNT],
    peak_burst: [u32; QUERY_OP_COUNT],
    missing_readings: u64,
    stale_references: u64,
}

impl DeviceQueryWindow {
    fn record_op(&mut self, op: QueryOp, frame: u64) {
        if self.active_frame != frame {
            self.active_frame = frame;
            self.frame_burst = [0; QUERY_OP_COUNT];
        }
        let idx = op.slot_index();
        self.totals[idx] += 1;
        self.frame_burst[idx] += 1;
        if self.frame_burst[idx] > self.peak_burst[idx] {
            self.peak_burst[idx] = self.frame_burst[idx];
        }
    }

    fn has_activity(&self) -> bool {
        self.totals.iter().any(|&n| n != 0)
            || self.missing_readings != 0
            || self.stale_references != 0
    }

    fn take_and_reset(&mut self) -> Self {
        let snapshot = *self;
        let keep_frame = self.active_frame;
        *self = Self {
            active_frame: keep_frame,
            ..Self::default()
        };
        snapshot
    }
}

#[derive(Clone, Copy)]
struct PickupMark {
    at_us: u64,
    presents_since: u32,
}

struct PendingTransition {
    pad_slot: usize,
    seq: u64,
    observed_us: u64,
    observed_frame: u64,
    presents_total: u32,
    pickup: Option<PickupMark>,
}

#[derive(Default)]
struct LatencyPipeline {
    transitions: VecDeque<PendingTransition>,
    created: [u64; PAD_SLOT_COUNT],
    evicted: [u64; PAD_SLOT_COUNT],
    change_to_pickup: MetricReservoir,
    change_to_pickup_frames: MetricReservoir,
    change_to_present: MetricReservoir,
    change_to_present_frames: MetricReservoir,
    pickup_to_first_present: MetricReservoir,
    pickup_to_second_present: MetricReservoir,
}

impl LatencyPipeline {
    fn record_change(&mut self, pad_slot: usize, seq: u64, at_us: u64, frame: u64) {
        self.created[pad_slot] += 1;
        let unread_count = self
            .transitions
            .iter()
            .filter(|t| t.pad_slot == pad_slot && t.pickup.is_none())
            .count();
        if unread_count >= MAX_UNREAD_PER_PAD
            && let Some(pos) = self
                .transitions
                .iter()
                .position(|t| t.pad_slot == pad_slot && t.pickup.is_none())
        {
            self.transitions.remove(pos);
            self.evicted[pad_slot] += 1;
        }
        self.transitions.push_back(PendingTransition {
            pad_slot,
            seq,
            observed_us: at_us,
            observed_frame: frame,
            presents_total: 0,
            pickup: None,
        });
    }

    fn record_pickup(&mut self, pad_slot: usize, seq: u64, at_us: u64, frame: u64) {
        for item in &mut self.transitions {
            if item.pad_slot == pad_slot && item.seq <= seq && item.pickup.is_none() {
                item.pickup = Some(PickupMark {
                    at_us,
                    presents_since: 0,
                });
                self.change_to_pickup
                    .push(at_us.saturating_sub(item.observed_us));
                self.change_to_pickup_frames
                    .push(frame.saturating_sub(item.observed_frame));
            }
        }
    }

    fn on_present(&mut self, at_us: u64, frame: u64) {
        for item in &mut self.transitions {
            item.presents_total += 1;
            if item.presents_total == 1 {
                self.change_to_present
                    .push(at_us.saturating_sub(item.observed_us));
                self.change_to_present_frames
                    .push(frame.saturating_sub(item.observed_frame));
            }
            if let Some(mark) = &mut item.pickup {
                mark.presents_since += 1;
                match mark.presents_since {
                    1 => self
                        .pickup_to_first_present
                        .push(at_us.saturating_sub(mark.at_us)),
                    2 => self
                        .pickup_to_second_present
                        .push(at_us.saturating_sub(mark.at_us)),
                    _ => {}
                }
            }
        }
        self.transitions
            .retain(|item| !matches!(item.pickup, Some(mark) if mark.presents_since >= 2));
    }

    fn unread_for(&self, pad_slot: usize) -> usize {
        self.transitions
            .iter()
            .filter(|t| t.pad_slot == pad_slot && t.pickup.is_none())
            .count()
    }
}

#[derive(Default)]
struct EchoDetector {
    recent_active: [VecDeque<(PadState, u64)>; PAD_SLOT_COUNT],
    lag_matrix: [[MetricReservoir; PAD_SLOT_COUNT]; PAD_SLOT_COUNT],
}

impl EchoDetector {
    fn is_active_state(pad: &PadState) -> bool {
        pad.buttons != 0
            || pad.left_trigger.abs() > ACTIVE_AXIS_THRESHOLD
            || pad.right_trigger.abs() > ACTIVE_AXIS_THRESHOLD
            || pad.left_x.abs() > ACTIVE_AXIS_THRESHOLD
            || pad.left_y.abs() > ACTIVE_AXIS_THRESHOLD
            || pad.right_x.abs() > ACTIVE_AXIS_THRESHOLD
            || pad.right_y.abs() > ACTIVE_AXIS_THRESHOLD
    }

    fn states_match(lhs: &PadState, rhs: &PadState) -> bool {
        lhs.buttons == rhs.buttons
            && (lhs.left_trigger - rhs.left_trigger).abs() < MATCH_AXIS_EPSILON
            && (lhs.right_trigger - rhs.right_trigger).abs() < MATCH_AXIS_EPSILON
            && (lhs.left_x - rhs.left_x).abs() < MATCH_AXIS_EPSILON
            && (lhs.left_y - rhs.left_y).abs() < MATCH_AXIS_EPSILON
            && (lhs.right_x - rhs.right_x).abs() < MATCH_AXIS_EPSILON
            && (lhs.right_y - rhs.right_y).abs() < MATCH_AXIS_EPSILON
    }

    fn observe(&mut self, pad_slot: usize, at_us: u64, state: &PadState) {
        if !Self::is_active_state(state) {
            return;
        }
        for other_slot in 0..PAD_SLOT_COUNT {
            if other_slot == pad_slot {
                continue;
            }
            if let Some(&(_, earlier_us)) = self.recent_active[other_slot]
                .iter()
                .rev()
                .take_while(|&&(_, ts)| at_us.saturating_sub(ts) <= ECHO_WINDOW_US)
                .find(|&&(ref prev, _)| Self::states_match(prev, state))
            {
                self.lag_matrix[pad_slot][other_slot].push(at_us.saturating_sub(earlier_us));
            }
        }
        let ring = &mut self.recent_active[pad_slot];
        if ring.len() >= RECENT_ACTIVE_CAP {
            ring.pop_front();
        }
        ring.push_back((*state, at_us));
    }
}

#[derive(Default)]
struct TelemetryState {
    queries: [DeviceQueryWindow; DEVICES + 1],
    timestamp_calls: u64,
    reading_age: MetricReservoir,
    sequence_lag: MetricReservoir,
    poll_staleness: MetricReservoir,
    reader_threads: Vec<ThreadId>,
    poll_cadence: MetricReservoir,
    source_lock_wait: MetricReservoir,
    keyboard_poll: MetricReservoir,
    xinput_connected: MetricReservoir,
    xinput_empty: MetricReservoir,
    rumble_apply: MetricReservoir,
    rumble_submit: MetricReservoir,
    rumble_calls: u64,
    pipeline: LatencyPipeline,
    echo: EchoDetector,
    prev_poll_start_us: u64,
    prev_report_frame: u64,
}

static TELEMETRY: LazyLock<Mutex<TelemetryState>> = LazyLock::new(Mutex::default);
static LAST_POLL_DONE_US: AtomicU64 = AtomicU64::new(0);

fn lock_telemetry() -> MutexGuard<'static, TelemetryState> {
    TELEMETRY
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub(super) fn record_query(op: QueryOp, device: Option<usize>) {
    let frame_idx = pegasus_gpu::frame::frame_index();
    let bucket = device.unwrap_or(DEVICES).min(DEVICES);
    lock_telemetry().queries[bucket].record_op(op, frame_idx);
}

pub(super) fn record_query_miss(device: Option<usize>, stale_reference: bool) {
    let bucket = device.unwrap_or(DEVICES).min(DEVICES);
    let mut state = lock_telemetry();
    let window = &mut state.queries[bucket];
    if stale_reference {
        window.stale_references += 1;
    } else {
        window.missing_readings += 1;
    }
}

pub(super) fn record_timestamp_query() {
    lock_telemetry().timestamp_calls += 1;
}

pub(super) fn record_pad_delivery(
    pad_slot: usize,
    sequence: u64,
    timestamp_us: u64,
    latest_sequence: u64,
    is_current: bool,
) {
    let sample_us = super::now();
    let frame_idx = pegasus_gpu::frame::frame_index();
    let caller_tid = std::thread::current().id();
    let mut guard = lock_telemetry();
    guard
        .reading_age
        .push(sample_us.saturating_sub(timestamp_us));
    guard
        .sequence_lag
        .push(latest_sequence.saturating_sub(sequence));
    if !is_current {
        return;
    }
    let last_poll = LAST_POLL_DONE_US.load(Ordering::Relaxed);
    guard
        .poll_staleness
        .push(sample_us.saturating_sub(last_poll));
    if guard.reader_threads.len() < 16 && !guard.reader_threads.contains(&caller_tid) {
        guard.reader_threads.push(caller_tid);
    }
    guard
        .pipeline
        .record_pickup(pad_slot, sequence, sample_us, frame_idx);
}

pub(super) fn record_poll_start() {
    let start_us = super::now();
    let mut guard = lock_telemetry();
    if guard.prev_poll_start_us != 0 {
        let delta = start_us.saturating_sub(guard.prev_poll_start_us);
        guard.poll_cadence.push(delta);
    }
    guard.prev_poll_start_us = start_us;
}

pub(super) fn record_host_poll(lock_wait: Duration, keyboard_elapsed: Duration) {
    let mut guard = lock_telemetry();
    guard.source_lock_wait.push_duration(lock_wait);
    guard.keyboard_poll.push_duration(keyboard_elapsed);
}

pub(super) fn mark_poll_complete() {
    LAST_POLL_DONE_US.store(super::now(), Ordering::Relaxed);
}

pub(super) fn record_xinput_poll(elapsed: Duration, is_attached: bool) {
    let mut guard = lock_telemetry();
    let bucket = if is_attached {
        &mut guard.xinput_connected
    } else {
        &mut guard.xinput_empty
    };
    bucket.push_duration(elapsed);
}

pub(super) fn record_xinput_rumble(elapsed: Duration) {
    lock_telemetry().rumble_apply.push_duration(elapsed);
}

pub(super) fn record_rumble_submit(elapsed: Duration) {
    let mut guard = lock_telemetry();
    guard.rumble_calls += 1;
    guard.rumble_submit.push_duration(elapsed);
}

pub(super) fn record_pad_transition(pad_slot: usize, sequence: u64, at_us: u64, state: &PadState) {
    if pad_slot >= PAD_SLOT_COUNT {
        return;
    }
    let frame_idx = pegasus_gpu::frame::frame_index();
    let mut guard = lock_telemetry();
    guard.echo.observe(pad_slot, at_us, state);
    guard
        .pipeline
        .record_change(pad_slot, sequence, at_us, frame_idx);
}

pub(super) fn on_present() {
    let at_us = super::now();
    let frame_idx = pegasus_gpu::frame::frame_index();
    lock_telemetry().pipeline.on_present(at_us, frame_idx);
}

pub(super) fn emit_report() {
    let (packet_changes, packet_deltas, any_host_used) = super::take_host_packet_telemetry();
    tracing::debug!(
        changes = ?packet_changes,
        deltas = ?packet_deltas,
        host_pad_seen = any_host_used,
        "input telemetry: host packet summary"
    );

    let frame_idx = pegasus_gpu::frame::frame_index();
    let mut guard = lock_telemetry();
    let state = &mut *guard;
    let span_frames = frame_idx.saturating_sub(state.prev_report_frame).max(1);
    state.prev_report_frame = frame_idx;

    let mut query_sections = Vec::new();
    for (dev_idx, window) in state.queries.iter_mut().enumerate() {
        if !window.has_activity() {
            continue;
        }
        let snap = window.take_and_reset();
        let dev_label = if dev_idx == DEVICES {
            String::from("unspecified")
        } else {
            format!("dev{dev_idx}")
        };
        let op_parts: Vec<String> = QueryOp::ALL
            .iter()
            .filter_map(|&op| {
                let total = snap.totals[op.slot_index()];
                if total == 0 {
                    return None;
                }
                Some(format!(
                    "{}={:.2}/f(max {})",
                    op.label(),
                    total as f64 / span_frames as f64,
                    snap.peak_burst[op.slot_index()]
                ))
            })
            .collect();
        query_sections.push(format!(
            "{dev_label}[{} miss={} stale={}]",
            op_parts.join(" "),
            snap.missing_readings,
            snap.stale_references
        ));
    }

    let thread_count = std::mem::take(&mut state.reader_threads).len();
    let mut transition_sections = Vec::new();
    for slot in 0..PAD_SLOT_COUNT {
        let created = std::mem::take(&mut state.pipeline.created[slot]);
        let evicted = std::mem::take(&mut state.pipeline.evicted[slot]);
        if created != 0 || evicted != 0 {
            let unread = state.pipeline.unread_for(slot);
            transition_sections.push(format!(
                "pad{slot}={created}(unread={unread},evicted={evicted})"
            ));
        }
    }

    let mut echo_sections = Vec::new();
    for (follower, row) in state.echo.lag_matrix.iter_mut().enumerate() {
        for (leader, reservoir) in row.iter_mut().enumerate() {
            let hits = reservoir.sample_count();
            if hits != 0 {
                echo_sections.push(format!(
                    "pad{follower}<-pad{leader}:{}ms({hits})",
                    reservoir.drain_ms_summary()
                ));
            }
        }
    }

    let empty_probes = state.xinput_empty.sample_count();
    let timestamp_calls = std::mem::take(&mut state.timestamp_calls);
    let rumble_rate = std::mem::take(&mut state.rumble_calls) as f64 / span_frames as f64;
    let queries_text = if query_sections.is_empty() {
        String::from("none")
    } else {
        query_sections.join("; ")
    };
    let transitions_text = if transition_sections.is_empty() {
        String::from("none")
    } else {
        transition_sections.join(", ")
    };
    let echoes_text = if echo_sections.is_empty() {
        String::from("none")
    } else {
        echo_sections.join(", ")
    };

    tracing::debug!(
        frames = span_frames,
        queries = %queries_text,
        timestamps = timestamp_calls,
        age_ms = %state.reading_age.drain_ms_summary(),
        seq_lag = %state.sequence_lag.drain_count_summary(),
        poll_stale_ms = %state.poll_staleness.drain_ms_summary(),
        reader_threads = thread_count,
        poll_interval_ms = %state.poll_cadence.drain_ms_summary(),
        lock_wait_ms = %state.source_lock_wait.drain_ms_summary(),
        kb_ms = %state.keyboard_poll.drain_ms_summary(),
        xinput_active_ms = %state.xinput_connected.drain_ms_summary(),
        xinput_empty_ms = %state.xinput_empty.drain_ms_summary(),
        xinput_empty_calls = empty_probes,
        rumble_per_frame = format_args!("{rumble_rate:.2}"),
        rumble_apply_ms = %state.rumble_apply.drain_ms_summary(),
        rumble_submit_ms = %state.rumble_submit.drain_ms_summary(),
        transitions = %transitions_text,
        echoes = %echoes_text,
        to_pickup_ms = %state.pipeline.change_to_pickup.drain_ms_summary(),
        to_pickup_f = %state.pipeline.change_to_pickup_frames.drain_count_summary(),
        to_present_ms = %state.pipeline.change_to_present.drain_ms_summary(),
        to_present_f = %state.pipeline.change_to_present_frames.drain_count_summary(),
        pickup_p1_ms = %state.pipeline.pickup_to_first_present.drain_ms_summary(),
        pickup_p2_ms = %state.pipeline.pickup_to_second_present.drain_ms_summary(),
        "input telemetry: window summary"
    );
}

#[cfg(test)]
mod stats_unit_tests {
    use crate::modules::gameinput::{A, PadState};

    use super::{
        DeviceQueryWindow, EchoDetector, LatencyPipeline, MAX_UNREAD_PER_PAD, MetricReservoir,
        QueryOp,
    };

    #[test]
    fn reservoir_computes_median_peak_and_resets_cleanly() {
        let mut r = MetricReservoir::default();
        assert_eq!(r.drain_ms_summary(), "-");
        for v in [10_000, 2_000, 4_000] {
            r.push(v);
        }
        assert_eq!(r.drain_ms_summary(), "4.0/10.0");
        assert_eq!(r.sample_count(), 0);
        assert_eq!(r.drain_count_summary(), "-");
    }

    #[test]
    fn latency_pipeline_tracks_pickup_presents_and_isolates_eviction_per_pad() {
        let mut p = LatencyPipeline::default();
        // Saturate pad 1 without reading it; pad 0's unread change must survive.
        p.record_change(0, 1, 1_000, 10);
        for seq in 1..=(MAX_UNREAD_PER_PAD as u64 + 5) {
            p.record_change(1, seq, 2_000 + seq * 100, 10);
        }
        assert_eq!(p.unread_for(0), 1);
        assert_eq!(p.unread_for(1), MAX_UNREAD_PER_PAD);
        assert_eq!(p.evicted[1], 5);

        // Title reads pad 0 at 4_000 us (frame 11), then two presents occur.
        p.record_pickup(0, 1, 4_000, 11);
        assert_eq!(p.unread_for(0), 0);
        p.on_present(8_000, 11);
        p.on_present(16_000, 12);

        assert_eq!(p.change_to_pickup.drain(), Some((1, 3_000, 3_000)));
        assert_eq!(p.change_to_pickup_frames.drain(), Some((1, 1, 1)));
        assert_eq!(p.pickup_to_first_present.drain(), Some((1, 4_000, 4_000)));
        assert_eq!(
            p.pickup_to_second_present.drain(),
            Some((1, 12_000, 12_000))
        );
        // Completed transition for pad 0 must have been pruned after 2nd present.
        assert!(p.transitions.iter().all(|t| t.pad_slot != 0));
    }

    #[test]
    fn echo_detector_records_cross_pad_lag_for_matching_active_state() {
        let mut echo = EchoDetector::default();
        let active = PadState {
            buttons: A,
            left_x: 0.75,
            ..Default::default()
        };
        let close = PadState {
            buttons: A,
            left_x: 0.76,
            ..Default::default()
        };
        echo.observe(0, 50_000, &active);
        echo.observe(1, 56_000, &close);
        assert_eq!(echo.lag_matrix[1][0].drain(), Some((1, 6_000, 6_000)));
        assert_eq!(echo.lag_matrix[0][1].drain(), None);
    }

    #[test]
    fn device_query_window_tracks_per_frame_peaks() {
        let mut w = DeviceQueryWindow::default();
        w.record_op(QueryOp::Current, 5);
        w.record_op(QueryOp::Current, 5);
        w.record_op(QueryOp::Current, 6);
        assert_eq!(w.totals[QueryOp::Current.slot_index()], 3);
        assert_eq!(w.peak_burst[QueryOp::Current.slot_index()], 2);
        let snap = w.take_and_reset();
        assert_eq!(snap.totals[QueryOp::Current.slot_index()], 3);
        assert!(!w.has_activity());
    }
}
