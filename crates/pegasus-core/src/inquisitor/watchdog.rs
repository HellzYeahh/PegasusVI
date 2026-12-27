//! Independent 2 ms Watchdog thread, frame heartbeat & pacing analyzer, and
//! bounded Pause-on-Anomaly autopsy coordinator.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::classifier::{
    FrameAnomalyPacket, FrameContextEntry, PacingAnomalyKind, process_frame_anomaly,
    push_context_frame,
};
use super::config::{is_enabled, is_gameplay_active, is_pause_enabled, sensitivity};
use super::locks::{LockContentionInfo, snapshot_lock_contention};
use super::spans::{ThreadSpanSnapshot, snapshot_all_threads, tag_current_thread_role};
use super::stackwalk::{CapturedStack, capture_thread_stack};
use super::{current_tid, qpc_elapsed_ms, qpc_now, qpc_to_ms};

/// Watchdog polling cadence (`2 ms`).
const WATCHDOG_POLL_MS: u64 = 2;

/// Hard-hang threshold (`3000 ms`): triggers immediate all-thread stack walk and
/// disk flush even if `beat_frame_present` never executes.
const HARD_HANG_MS: f32 = 3000.0;

/// Absolute safety ceiling (`2500 ms`) for Pause-on-Anomaly so the game can NEVER
/// remain frozen even if an autopsy hook stalls or leaks its token.
pub const MAX_AUTOPSY_PAUSE_MS: u64 = 2500;

/// Maximum Pause-on-Anomaly freezes granted per session to prevent stutter loops.
pub const MAX_AUTOPSY_PAUSES_PER_SESSION: u32 = 10;

/// Minimum cooldown between consecutive Pause-on-Anomaly grants (`5 s`).
const PAUSE_COOLDOWN_MS: f32 = 5000.0;

const ROLLING_MEDIAN_CAP: usize = 120;
const ROLLING_DRAWS_CAP: usize = 60;
const MAX_MONITORED_THREADS: usize = 32;

/// Minimum open duration (ms) for an in-flight span on a worker thread to trigger
/// a targeted remote stack walk during mid-stall Watchdog capture.
const ACTIVE_SPAN_WALK_MIN_MS: f32 = 5.0;

/// Maximum additional worker span-holder TIDs walked per mid-stall capture
/// (sorted longest-first) so total suspend latency remains `< 150 µs`.
const MAX_SPAN_HOLDER_WALKS: usize = 6;

/// Engine role of a thread registered with the Inquisitor Watchdog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ThreadRole {
    MainRender = 0,
    PresentThread = 1,
    SimThread = 2,
    SubmitWorker = 3,
    RtWorker = 4,
    IoWorker = 5,
}

impl ThreadRole {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MainRender => "MainRender",
            Self::PresentThread => "PresentThread",
            Self::SimThread => "SimThread",
            Self::SubmitWorker => "SubmitWorker",
            Self::RtWorker => "RtWorker",
            Self::IoWorker => "IoWorker",
        }
    }

    #[inline]
    pub(crate) const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::MainRender),
            1 => Some(Self::PresentThread),
            2 => Some(Self::SimThread),
            3 => Some(Self::SubmitWorker),
            4 => Some(Self::RtWorker),
            5 => Some(Self::IoWorker),
            _ => None,
        }
    }
}

/// Per-frame pipeline & draw telemetry passed into [`beat_frame_present`].
#[derive(Debug, Clone, Default)]
pub struct FrameTelemetrySnapshot {
    pub sim_ms: f32,
    pub submit_ms: f32,
    pub present_ms: f32,
    pub driver_ms: f32,
    pub queue_ms: f32,
    pub gpu_ms: f32,
    pub draws_total: u32,
    pub draws_dropped: u32,
    pub dispatches_total: u32,
    pub bar_upload_mb: f32,
    pub rt_build_ms: f32,
    pub omm_bake_ms: f32,
    pub barrier_flushes: u32,
    pub camera_delta_deg: f32,
    pub cpu_starved: bool,
}

/// Red-handed mid-stall evidence captured by the 2 ms Watchdog while a frame was
/// actively blocked or spinning past the adaptive threshold.
#[derive(Debug, Clone)]
pub struct MidStallSample {
    pub frame_seq: u64,
    pub frame_owner_tid: u32,
    pub elapsed_at_capture_ms: f32,
    pub capture_qpc: u64,
    pub stalled_stacks: Vec<CapturedStack>,
    pub lock_owner_stacks: Vec<CapturedStack>,
    pub lock_contentions: Vec<LockContentionInfo>,
    pub span_snapshots: Vec<ThreadSpanSnapshot>,
}

/// Outcome returned by [`wait_if_paused_at_frame_boundary`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PauseWaitResult {
    /// No autopsy pause was active (`0.00 ms` fast path).
    NotPaused,
    /// Autopsy completed cleanly and released its [`AutopsyPauseToken`].
    ResumedByToken { waited_ms: f32 },
    /// Safety ceiling or caller timeout expired; pause latch cleared automatically.
    TimedOut { waited_ms: f32 },
}

#[derive(Debug, Clone)]
struct MonitoredThreadEntry {
    tid: u32,
    role: ThreadRole,
    name: String,
}

// Fast-path heartbeat atomics read every 2 ms by Watchdog without locking.
static IN_FRAME: AtomicBool = AtomicBool::new(false);
static CURRENT_FRAME_SEQ: AtomicU64 = AtomicU64::new(0);
static FRAME_START_QPC: AtomicU64 = AtomicU64::new(0);
static FRAME_OWNER_TID: AtomicU32 = AtomicU32::new(0);
static MID_STALL_CAPTURED_SEQ: AtomicU64 = AtomicU64::new(u64::MAX);
static HARD_HANG_FIRED_SEQ: AtomicU64 = AtomicU64::new(u64::MAX);
static ROLLING_MEDIAN_MS_BITS: AtomicU32 = AtomicU32::new(16.667_f32.to_bits());
/// Inclusive upper frame sequence suppressed from self-reporting during intentional
/// `F10` / Pause-on-Anomaly `diag_snapshot` captures (`frame_seq` + `frame_seq + 1`).
static AUTOPSY_SUPPRESS_UNTIL_FRAME: AtomicU64 = AtomicU64::new(0);

/// Marks frames up to `until_frame` (inclusive) as intentional `F10`/autopsy capture
/// frames so Watchdog, `beat_frame_present`, `record_gpu_bottleneck_frame`, and
/// `stall_prof` never self-report our own capture overhead as a game bug.
#[inline]
pub fn suppress_autopsy_frames_until(until_frame: u64) {
    if until_frame > 0 {
        AUTOPSY_SUPPRESS_UNTIL_FRAME.fetch_max(until_frame, Ordering::Release);
    }
}

/// Returns `true` when `frame_seq` falls inside an active intentional autopsy/F10
/// capture grace window (`0.00 ms` single atomic load).
#[inline]
pub fn is_autopsy_suppressed(frame_seq: u64) -> bool {
    let until = AUTOPSY_SUPPRESS_UNTIL_FRAME.load(Ordering::Acquire);
    until > 0 && frame_seq <= until
}

/// Clears any active intentional autopsy/F10 frame suppression window.
#[inline]
pub fn clear_autopsy_suppression() {
    AUTOPSY_SUPPRESS_UNTIL_FRAME.store(0, Ordering::Release);
}

static MONITORED_THREADS: OnceLock<Mutex<Vec<MonitoredThreadEntry>>> = OnceLock::new();
static PENDING_MID_STALL: OnceLock<(Mutex<PendingMidStallState>, Condvar)> = OnceLock::new();
static PACING_STATE: OnceLock<Mutex<PacingTracker>> = OnceLock::new();

struct PendingMidStallState {
    in_flight_seq: Option<u64>,
    sample: Option<MidStallSample>,
}

fn monitored_threads() -> &'static Mutex<Vec<MonitoredThreadEntry>> {
    MONITORED_THREADS.get_or_init(|| Mutex::new(Vec::with_capacity(16)))
}

fn pending_mid_stall() -> &'static (Mutex<PendingMidStallState>, Condvar) {
    PENDING_MID_STALL.get_or_init(|| {
        (
            Mutex::new(PendingMidStallState {
                in_flight_seq: None,
                sample: None,
            }),
            Condvar::new(),
        )
    })
}

fn pacing_state() -> &'static Mutex<PacingTracker> {
    PACING_STATE.get_or_init(|| Mutex::new(PacingTracker::new()))
}

struct PacingTracker {
    frame_times_ms: VecDeque<f32>,
    draw_counts: VecDeque<u32>,
    recent_spike_qpcs: VecDeque<(u64, f32)>,
    prev_draws: u32,
    prev_draw_dropped: bool,
    consecutive_cpu_starved: u32,
    ever_saw_unstarved: bool,
    last_1pct_alert_frame: Option<u64>,
    last_burst_alert_qpc: u64,
    last_starved_alert_frame: Option<u64>,
}

impl PacingTracker {
    fn new() -> Self {
        Self {
            frame_times_ms: VecDeque::with_capacity(ROLLING_MEDIAN_CAP),
            draw_counts: VecDeque::with_capacity(ROLLING_DRAWS_CAP),
            recent_spike_qpcs: VecDeque::with_capacity(16),
            prev_draws: 0,
            prev_draw_dropped: false,
            consecutive_cpu_starved: 0,
            ever_saw_unstarved: false,
            last_1pct_alert_frame: None,
            last_burst_alert_qpc: 0,
            last_starved_alert_frame: None,
        }
    }

    fn median_ms(&self) -> f32 {
        if self.frame_times_ms.len() < 8 {
            return 16.667;
        }
        let mut sorted: Vec<f32> = self.frame_times_ms.iter().copied().collect();
        sorted.sort_by(f32::total_cmp);
        sorted[sorted.len() / 2]
    }

    fn p99_ms_recent_60(&self) -> Option<f32> {
        if self.frame_times_ms.len() < 60 {
            return None;
        }
        let mut slice: Vec<f32> = self
            .frame_times_ms
            .iter()
            .rev()
            .take(60)
            .copied()
            .collect();
        slice.sort_by(f32::total_cmp);
        let idx = ((slice.len() * 99) / 100).min(slice.len() - 1);
        Some(slice[idx])
    }

    fn median_draws(&self) -> u32 {
        if self.draw_counts.len() < 8 {
            return 0;
        }
        let mut sorted: Vec<u32> = self.draw_counts.iter().copied().collect();
        sorted.sort_unstable();
        sorted[sorted.len() / 2]
    }

    fn observe_frame(
        &mut self,
        frame_seq: u64,
        frame_ms: f32,
        now_qpc: u64,
        telemetry: &FrameTelemetrySnapshot,
    ) -> (f32, Option<PacingAnomalyKind>) {
        let current_median = self.median_ms();

        // Filter extreme non-gameplay outliers (>250 ms) from polluting baseline median.
        if frame_ms.is_finite() && frame_ms > 0.1 && frame_ms <= 250.0 {
            if self.frame_times_ms.len() == ROLLING_MEDIAN_CAP {
                self.frame_times_ms.pop_front();
            }
            self.frame_times_ms.push_back(frame_ms);
        }

        let updated_median = self.median_ms();
        ROLLING_MEDIAN_MS_BITS.store(updated_median.to_bits(), Ordering::Relaxed);

        let mut detected: Option<PacingAnomalyKind> = None;

        // 1. Sawtooth draw split detection.
        let med_draws = self.median_draws();
        if telemetry.draws_total > 0 {
            if med_draws >= 200 {
                let is_drop = telemetry.draws_total < (med_draws * 55) / 100;
                let is_double = telemetry.draws_total > (med_draws * 150) / 100;
                if (self.prev_draw_dropped && is_double)
                    || (is_drop && (frame_ms > current_median * 1.4 || telemetry.queue_ms >= 8.0))
                {
                    detected = Some(PacingAnomalyKind::DrawSplitSawtooth {
                        prev_draws: self.prev_draws,
                        curr_draws: telemetry.draws_total,
                        median_draws: med_draws,
                    });
                }
                self.prev_draw_dropped = is_drop;
            } else {
                self.prev_draw_dropped = false;
            }
            self.prev_draws = telemetry.draws_total;
            if self.draw_counts.len() == ROLLING_DRAWS_CAP {
                self.draw_counts.pop_front();
            }
            self.draw_counts.push_back(telemetry.draws_total);
        }

        // 2. Micro-stutter burst (>= 3 spikes > 1.8x median within 1.0 s).
        let burst_thresh = (current_median * 1.8).max(22.0);
        if frame_ms >= burst_thresh {
            self.recent_spike_qpcs.push_back((now_qpc, frame_ms));
            while let Some(&(old_qpc, _)) = self.recent_spike_qpcs.front() {
                if qpc_to_ms(now_qpc.saturating_sub(old_qpc)) > 1000.0 {
                    self.recent_spike_qpcs.pop_front();
                } else {
                    break;
                }
            }
            if detected.is_none()
                && self.recent_spike_qpcs.len() >= 3
                && qpc_to_ms(now_qpc.saturating_sub(self.last_burst_alert_qpc)) > 1000.0
            {
                let worst = self
                    .recent_spike_qpcs
                    .iter()
                    .map(|(_, ms)| *ms)
                    .fold(0.0_f32, f32::max);
                self.last_burst_alert_qpc = now_qpc;
                detected = Some(PacingAnomalyKind::MicroStutterBurst {
                    spike_count: self.recent_spike_qpcs.len() as u32,
                    worst_spike_ms: worst,
                    median_ms: updated_median,
                });
            }
        }

        // 3. 1% low collapse (< 55% of median FPS => p99_ms > median_ms / 0.55).
        let one_pct_ready = self
            .last_1pct_alert_frame
            .is_none_or(|prev| frame_seq.saturating_sub(prev) >= 60);
        if detected.is_none()
            && one_pct_ready
            && let Some(p99) = self.p99_ms_recent_60()
            && p99 > (updated_median / 0.55)
            && p99 >= 25.0
        {
            self.last_1pct_alert_frame = Some(frame_seq);
            detected = Some(PacingAnomalyKind::OnePercentLowCollapse {
                p99_ms: p99,
                median_ms: updated_median,
            });
        }

        // 4. `cpu_starved` regime flip (sustained >= 3 frames after normal operation).
        if telemetry.cpu_starved {
            self.consecutive_cpu_starved = self.consecutive_cpu_starved.saturating_add(1);
            let starved_ready = self
                .last_starved_alert_frame
                .is_none_or(|prev| frame_seq.saturating_sub(prev) >= 120);
            if detected.is_none()
                && self.ever_saw_unstarved
                && self.consecutive_cpu_starved == 3
                && starved_ready
            {
                self.last_starved_alert_frame = Some(frame_seq);
                detected = Some(PacingAnomalyKind::CpuStarvedFlip {
                    sustained_frames: self.consecutive_cpu_starved,
                });
            }
        } else {
            self.ever_saw_unstarved = true;
            self.consecutive_cpu_starved = 0;
        }

        (updated_median, detected)
    }
}

/// Returns the current rolling gameplay median frametime in milliseconds.
#[inline]
pub fn current_median_ms() -> f32 {
    f32::from_bits(ROLLING_MEDIAN_MS_BITS.load(Ordering::Relaxed))
}

/// Registers the calling thread with the Inquisitor Watchdog under `role`.
pub fn register_monitored_thread(role: ThreadRole) {
    let tid = current_tid();
    let name = std::thread::current()
        .name()
        .unwrap_or(role.as_str())
        .to_string();
    tag_current_thread_role(role);
    if let Ok(mut list) = monitored_threads().lock() {
        if let Some(existing) = list.iter_mut().find(|e| e.tid == tid) {
            existing.role = role;
            existing.name = name;
        } else {
            if list.len() >= MAX_MONITORED_THREADS {
                list.remove(0);
            }
            list.push(MonitoredThreadEntry { tid, role, name });
        }
    }
}

/// Unregisters the calling thread from the monitored thread list (optional clean exit).
pub fn unregister_monitored_thread() {
    let tid = current_tid();
    if let Ok(mut list) = monitored_threads().lock() {
        list.retain(|e| e.tid != tid);
    }
}

/// Heartbeat called at the beginning of a frame by the main render/frame thread.
///
/// Zero-overhead fast path when `!inquisitor::is_enabled()`.
#[inline]
pub fn beat_frame_start(frame_seq: u64) {
    if !is_enabled() {
        return;
    }
    let now = qpc_now();
    let tid = current_tid();
    FRAME_OWNER_TID.store(tid, Ordering::Relaxed);
    CURRENT_FRAME_SEQ.store(frame_seq, Ordering::Relaxed);
    FRAME_START_QPC.store(now, Ordering::Release);
    IN_FRAME.store(true, Ordering::Release);
}

/// Heartbeat called when a frame finishes and presents.
///
/// Fuses any red-handed [`MidStallSample`] captured mid-frame by the 2 ms Watchdog
/// with final frame timing, completed spans (`>= 0.5 ms`), shader/PSO misses, GPU
/// breakdowns, and pacing anomaly checks.
pub fn beat_frame_present(frame_seq: u64, frame_ms: f32, telemetry: FrameTelemetrySnapshot) {
    if !is_enabled() {
        return;
    }
    let now = qpc_now();
    let start_qpc = FRAME_START_QPC.load(Ordering::Acquire);
    IN_FRAME.store(false, Ordering::Release);

    // Strictly drop non-gameplay, unfocused window, and intentional F10/autopsy capture
    // frames so loading/menu/alt-tab/autopsy transitions NEVER emit false hitch/pacing
    // incidents or pollute baseline median.
    if !is_gameplay_active() || is_autopsy_suppressed(frame_seq) {
        let (lock, _) = pending_mid_stall();
        if let Ok(mut st) = lock.lock()
            && st.sample.as_ref().is_some_and(|s| s.frame_seq == frame_seq)
        {
            st.sample = None;
        }
        return;
    }

    let measured_ms = if frame_ms.is_finite() && frame_ms > 0.0 {
        frame_ms
    } else if start_qpc > 0 {
        qpc_to_ms(now.saturating_sub(start_qpc))
    } else {
        0.0
    };

    let (median_ms, pacing_anomaly) = match pacing_state().lock() {
        Ok(mut tracker) => tracker.observe_frame(frame_seq, measured_ms, now, &telemetry),
        Err(_) => (16.667, None),
    };
    let threshold_ms = sensitivity().threshold_ms(median_ms);

    // Always keep clean & anomalous frames in the 60-frame RAM-only context ring.
    push_context_frame(FrameContextEntry {
        frame_seq,
        frame_ms: measured_ms,
        median_ms,
        sim_ms: telemetry.sim_ms,
        submit_ms: telemetry.submit_ms,
        present_ms: telemetry.present_ms,
        driver_ms: telemetry.driver_ms,
        queue_ms: telemetry.queue_ms,
        gpu_ms: telemetry.gpu_ms,
        draws_total: telemetry.draws_total,
        draws_dropped: telemetry.draws_dropped,
        bar_upload_mb: telemetry.bar_upload_mb,
        rt_build_ms: telemetry.rt_build_ms,
        omm_bake_ms: telemetry.omm_bake_ms,
        cpu_starved: telemetry.cpu_starved,
    });

    // Claim any mid-stall evidence captured by the 2 ms Watchdog for this frame.
    // Fast path: if Watchdog never triggered on `frame_seq`, zero lock and zero wait.
    let mut mid_stall = if MID_STALL_CAPTURED_SEQ.load(Ordering::Acquire) == frame_seq {
        let (lock, cvar) = pending_mid_stall();
        lock.lock().ok().and_then(|mut st| {
            let deadline = Instant::now() + Duration::from_millis(250);
            while st.in_flight_seq == Some(frame_seq)
                && !st.sample.as_ref().is_some_and(|s| s.frame_seq == frame_seq)
            {
                let now_inst = Instant::now();
                if now_inst >= deadline {
                    break;
                }
                match cvar.wait_timeout(st, deadline - now_inst) {
                    Ok((next, _)) => st = next,
                    Err(_) => return None,
                }
            }
            if st.sample.as_ref().is_some_and(|s| s.frame_seq == frame_seq) {
                st.sample.take()
            } else {
                None
            }
        })
    } else {
        None
    };

    let is_hitch = measured_ms >= threshold_ms;
    let is_anomaly = is_hitch || mid_stall.is_some() || pacing_anomaly.is_some();
    if !is_anomaly {
        return;
    }

    // Merge post-stall completed spans >= 0.5 ms into the evidence bundle so the
    // dossier includes both in-flight mid-stall spans AND full frame span timings.
    let since_qpc = if start_qpc > 0 {
        start_qpc
    } else {
        now.saturating_sub(super::qpc_freq() / 4)
    };
    let final_spans = snapshot_all_threads(now, since_qpc, 0.5);
    if let Some(ms) = &mut mid_stall {
        merge_completed_spans(&mut ms.span_snapshots, final_spans);
    } else if !final_spans.is_empty() {
        mid_stall = Some(MidStallSample {
            frame_seq,
            frame_owner_tid: FRAME_OWNER_TID.load(Ordering::Relaxed),
            elapsed_at_capture_ms: measured_ms,
            capture_qpc: now,
            stalled_stacks: Vec::new(),
            lock_owner_stacks: Vec::new(),
            lock_contentions: Vec::new(),
            span_snapshots: final_spans,
        });
    }

    process_frame_anomaly(FrameAnomalyPacket {
        frame_seq,
        frame_ms: measured_ms,
        median_ms,
        threshold_ms,
        is_hard_hang: false,
        telemetry,
        mid_stall,
        pacing: pacing_anomaly,
    });
}

fn merge_completed_spans(dst: &mut Vec<ThreadSpanSnapshot>, src: Vec<ThreadSpanSnapshot>) {
    for incoming in src {
        if let Some(existing) = dst.iter_mut().find(|d| d.tid == incoming.tid) {
            for span in incoming.completed_spans {
                let dup = existing
                    .completed_spans
                    .iter()
                    .any(|e| e.start_qpc == span.start_qpc && e.tag == span.tag);
                if !dup {
                    existing.completed_spans.push(span);
                }
            }
            existing
                .completed_spans
                .sort_by(|a, b| b.duration_ms.total_cmp(&a.duration_ms));
        } else if !incoming.completed_spans.is_empty() || !incoming.active_spans.is_empty() {
            dst.push(incoming);
        }
    }
}

// ---------------------------------------------------------------------------
// 2 ms Watchdog Thread Lifecycle
// ---------------------------------------------------------------------------

struct WatchdogControl {
    stop: bool,
    handle: Option<JoinHandle<()>>,
    #[cfg(windows)]
    stop_event: usize,
}

static WATCHDOG_CTL: OnceLock<(Mutex<WatchdogControl>, Condvar)> = OnceLock::new();

fn watchdog_ctl() -> &'static (Mutex<WatchdogControl>, Condvar) {
    WATCHDOG_CTL.get_or_init(|| {
        (
            Mutex::new(WatchdogControl {
                stop: false,
                handle: None,
                #[cfg(windows)]
                stop_event: 0,
            }),
            Condvar::new(),
        )
    })
}

/// Ensures the independent 2 ms Watchdog thread is running (spawned lazily only on
/// first enable; never spawned while Inquisitor stays OFF).
pub(crate) fn ensure_started() {
    let (lock, cvar) = watchdog_ctl();
    let Ok(mut ctl) = lock.lock() else {
        return;
    };
    if ctl.handle.is_some() {
        ctl.stop = false;
        cvar.notify_all();
        return;
    }
    ctl.stop = false;
    #[cfg(windows)]
    let stop_event_handle = {
        use windows_sys::Win32::System::Threading::CreateEventW;
        // Manual-reset event, initially nonsignaled; signaled on `stop()` for instant wake.
        // SAFETY: valid Win32 event creation with default security and unnamed event.
        let h = unsafe { CreateEventW(core::ptr::null(), 1, 0, core::ptr::null()) };
        ctl.stop_event = h as usize;
        h as usize
    };
    let builder = std::thread::Builder::new().name("pegasus-inquisitor-wd".to_string());
    #[cfg(windows)]
    let spawned = builder.spawn(move || watchdog_thread_main(stop_event_handle));
    #[cfg(not(windows))]
    let spawned = builder.spawn(watchdog_thread_main);

    match spawned {
        Ok(h) => ctl.handle = Some(h),
        Err(err) => {
            #[cfg(windows)]
            if stop_event_handle != 0 {
                use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
                // SAFETY: closes unused handle on spawn failure.
                unsafe { CloseHandle(stop_event_handle as HANDLE) };
                ctl.stop_event = 0;
            }
            tracing::warn!(error = %err, "inquisitor: failed to spawn 2ms watchdog thread");
        }
    }
}

/// Cleanly stops and joins the Watchdog thread.
pub(crate) fn stop() {
    let (lock, cvar) = watchdog_ctl();
    let handle = {
        let Ok(mut ctl) = lock.lock() else {
            return;
        };
        ctl.stop = true;
        #[cfg(windows)]
        if ctl.stop_event != 0 {
            use windows_sys::Win32::Foundation::HANDLE;
            use windows_sys::Win32::System::Threading::SetEvent;
            // SAFETY: valid event handle owned by Watchdog until thread join completes.
            unsafe { SetEvent(ctl.stop_event as HANDLE) };
        }
        cvar.notify_all();
        ctl.handle.take()
    };
    if let Some(h) = handle {
        let _ = h.join();
    }
    #[cfg(windows)]
    if let Ok(mut ctl) = lock.lock()
        && ctl.stop_event != 0
    {
        use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
        let ev = ctl.stop_event;
        ctl.stop_event = 0;
        // SAFETY: Watchdog thread has joined; no other references remain.
        unsafe { CloseHandle(ev as HANDLE) };
    }
}

#[cfg(windows)]
fn create_high_res_timer() -> usize {
    use windows_sys::Win32::System::Threading::{
        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW,
    };
    const TIMER_ALL_ACCESS: u32 = 0x001F_0003;
    // SAFETY: creates an unnamed auto-reset high-resolution waitable timer (~1-2 ms
    // precision on Windows 10 1803+ / Windows 11 without changing global timer period).
    let h = unsafe {
        CreateWaitableTimerExW(
            core::ptr::null(),
            core::ptr::null(),
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
            TIMER_ALL_ACCESS,
        )
    };
    h as usize
}

#[cfg(windows)]
fn wait_poll_interval(stop_event: usize, hi_res_timer: usize) -> bool {
    use windows_sys::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{SetWaitableTimer, WaitForMultipleObjects};

    if stop_event != 0 && hi_res_timer != 0 {
        // Negative value = relative time in 100-nanosecond intervals (`2 ms = -20_000`).
        let due_time: i64 = -(WATCHDOG_POLL_MS as i64) * 10_000;
        // SAFETY: valid high-res timer handle and stack `due_time`.
        let armed = unsafe {
            SetWaitableTimer(
                hi_res_timer as HANDLE,
                &due_time,
                0,
                None,
                core::ptr::null(),
                0,
            )
        };
        if armed != 0 {
            let handles = [stop_event as HANDLE, hi_res_timer as HANDLE];
            // SAFETY: both handles remain open until after `watchdog_thread_main` returns.
            let res = unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, 50) };
            return res != WAIT_OBJECT_0;
        }
    }
    wait_poll_condvar()
}

fn wait_poll_condvar() -> bool {
    let (lock, cvar) = watchdog_ctl();
    let poll = Duration::from_millis(WATCHDOG_POLL_MS);
    let Ok(ctl) = lock.lock() else {
        return false;
    };
    if ctl.stop {
        return false;
    }
    let Ok((ctl2, _)) = cvar.wait_timeout(ctl, poll) else {
        return false;
    };
    !ctl2.stop
}

#[cfg(windows)]
fn watchdog_thread_main(stop_event: usize) {
    super::stackwalk::warm_up();
    let hi_res_timer = create_high_res_timer();
    struct TimerGuard(usize);
    impl Drop for TimerGuard {
        fn drop(&mut self) {
            if self.0 != 0 {
                use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
                // SAFETY: closes timer handle owned exclusively by this thread.
                unsafe { CloseHandle(self.0 as HANDLE) };
            }
        }
    }
    let _timer_guard = TimerGuard(hi_res_timer);

    while wait_poll_interval(stop_event, hi_res_timer) {
        watchdog_tick();
    }
}

#[cfg(not(windows))]
fn watchdog_thread_main() {
    super::stackwalk::warm_up();
    while wait_poll_condvar() {
        watchdog_tick();
    }
}

fn watchdog_tick() {
    if !is_enabled() || !is_gameplay_active() {
        return;
    }
    if !IN_FRAME.load(Ordering::Acquire) {
        return;
    }

    let start_qpc = FRAME_START_QPC.load(Ordering::Acquire);
    if start_qpc == 0 {
        return;
    }
    let frame_seq = CURRENT_FRAME_SEQ.load(Ordering::Acquire);
    if is_autopsy_suppressed(frame_seq) || is_pause_active() {
        return;
    }
    let owner_tid = FRAME_OWNER_TID.load(Ordering::Acquire);
    let elapsed_ms = qpc_elapsed_ms(start_qpc);
    let median_ms = current_median_ms();
    let threshold_ms = sensitivity().threshold_ms(median_ms);

    // Phase 1: Red-handed mid-stall capture (fires ONCE per stalled frame).
    if elapsed_ms >= threshold_ms && MID_STALL_CAPTURED_SEQ.load(Ordering::Acquire) != frame_seq {
        let (lock, cvar) = pending_mid_stall();
        if let Ok(mut st) = lock.lock() {
            st.in_flight_seq = Some(frame_seq);
        }
        MID_STALL_CAPTURED_SEQ.store(frame_seq, Ordering::Release);
        let sample = capture_mid_stall_sample(frame_seq, owner_tid, start_qpc, elapsed_ms, false);
        if let Ok(mut st) = lock.lock() {
            st.sample = Some(sample);
            if st.in_flight_seq == Some(frame_seq) {
                st.in_flight_seq = None;
            }
            cvar.notify_all();
        }
    }

    // Phase 2: Hard-hang capture (> 3000 ms) — immediately emit & flush since
    // `beat_frame_present` may never run.
    if elapsed_ms >= HARD_HANG_MS && HARD_HANG_FIRED_SEQ.load(Ordering::Acquire) != frame_seq {
        HARD_HANG_FIRED_SEQ.store(frame_seq, Ordering::Release);
        let hang_sample =
            capture_mid_stall_sample(frame_seq, owner_tid, start_qpc, elapsed_ms, true);
        process_frame_anomaly(FrameAnomalyPacket {
            frame_seq,
            frame_ms: elapsed_ms,
            median_ms,
            threshold_ms,
            is_hard_hang: true,
            telemetry: FrameTelemetrySnapshot::default(),
            mid_stall: Some(hang_sample),
            pacing: None,
        });
        super::report::flush();
    }
}

fn capture_mid_stall_sample(
    frame_seq: u64,
    frame_owner_tid: u32,
    frame_start_qpc: u64,
    elapsed_ms: f32,
    walk_all_monitored: bool,
) -> MidStallSample {
    let now = qpc_now();
    let self_tid = current_tid();

    // 1. Read active lock contentions & in-flight spans across all threads.
    let lock_contentions = snapshot_lock_contention(now);
    let span_snapshots = snapshot_all_threads(now, frame_start_qpc, 0.5);

    let thread_names: Vec<(u32, String)> = monitored_threads()
        .lock()
        .map(|l| l.iter().map(|e| (e.tid, e.name.clone())).collect())
        .unwrap_or_default();
    let name_for = |tid: u32| -> Option<String> {
        thread_names
            .iter()
            .find(|(t, _)| *t == tid)
            .map(|(_, n)| n.clone())
            .or_else(|| {
                span_snapshots
                    .iter()
                    .find(|s| s.tid == tid && !s.thread_name.is_empty())
                    .map(|s| s.thread_name.clone())
            })
    };

    // 2. Collect unique target TIDs to walk:
    //    - Primary frame thread (`frame_owner_tid`)
    //    - Any contended lock waiter threads
    //    - Up to `MAX_SPAN_HOLDER_WALKS` (6) worker threads currently holding an open
    //      in-flight span `>= 5.0 ms` (sorted longest-first so total suspend stays `< 150 µs`)
    //    - On hard hang (`> 3000 ms`), every monitored thread as well
    let mut stalled_tids: Vec<u32> = Vec::with_capacity(12);
    let push_unique = |vec: &mut Vec<u32>, tid: u32| {
        if tid != 0 && tid != self_tid && !vec.contains(&tid) {
            vec.push(tid);
        }
    };
    push_unique(&mut stalled_tids, frame_owner_tid);
    for c in &lock_contentions {
        push_unique(&mut stalled_tids, c.waiter_tid);
    }

    let mut span_holder_candidates: Vec<(u32, f32)> = span_snapshots
        .iter()
        .filter_map(|snap| {
            if snap.tid == 0 || snap.tid == self_tid {
                return None;
            }
            let max_open = snap
                .active_spans
                .iter()
                .map(|sp| sp.elapsed_ms)
                .filter(|ms| ms.is_finite() && *ms >= ACTIVE_SPAN_WALK_MIN_MS)
                .fold(0.0_f32, f32::max);
            (max_open >= ACTIVE_SPAN_WALK_MIN_MS).then_some((snap.tid, max_open))
        })
        .collect();
    span_holder_candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut extra_holders = 0usize;
    for (tid, _) in span_holder_candidates {
        if extra_holders >= MAX_SPAN_HOLDER_WALKS {
            break;
        }
        if !stalled_tids.contains(&tid) {
            stalled_tids.push(tid);
            extra_holders += 1;
        }
    }

    if walk_all_monitored {
        for &(tid, _) in &thread_names {
            push_unique(&mut stalled_tids, tid);
        }
    }

    let mut stalled_stacks = Vec::with_capacity(stalled_tids.len());
    for tid in &stalled_tids {
        let mut st = capture_thread_stack(*tid, 32);
        if st.thread_name.is_none() {
            st.thread_name = name_for(*tid);
        }
        stalled_stacks.push(st);
    }

    // 3. Walk EVERY contended lock owner thread as well!
    let mut owner_tids: Vec<u32> = Vec::with_capacity(4);
    for c in &lock_contentions {
        if let Some(owner_tid) = c.owner_tid {
            push_unique(&mut owner_tids, owner_tid);
        }
    }
    let mut lock_owner_stacks = Vec::with_capacity(owner_tids.len());
    for owner_tid in owner_tids {
        if let Some(existing) = stalled_stacks.iter().find(|s| s.tid == owner_tid) {
            lock_owner_stacks.push(existing.clone());
        } else {
            let mut st = capture_thread_stack(owner_tid, 32);
            if st.thread_name.is_none() {
                st.thread_name = name_for(owner_tid);
            }
            lock_owner_stacks.push(st);
        }
    }

    MidStallSample {
        frame_seq,
        frame_owner_tid,
        elapsed_at_capture_ms: elapsed_ms,
        capture_qpc: now,
        stalled_stacks,
        lock_owner_stacks,
        lock_contentions,
        span_snapshots,
    }
}

// ---------------------------------------------------------------------------
// Pause-on-Anomaly Coordinator (Hard 2500 ms Safety Ceiling)
// ---------------------------------------------------------------------------

static PAUSE_ACTIVE_FAST: AtomicBool = AtomicBool::new(false);

struct PauseState {
    active: bool,
    token_id: u64,
    pauses_used: u32,
    reason: String,
    deadline: Instant,
    last_pause_qpc: u64,
}

static PAUSE_COORD: OnceLock<(Mutex<PauseState>, Condvar)> = OnceLock::new();

fn pause_coord() -> &'static (Mutex<PauseState>, Condvar) {
    PAUSE_COORD.get_or_init(|| {
        (
            Mutex::new(PauseState {
                active: false,
                token_id: 0,
                pauses_used: 0,
                reason: String::new(),
                deadline: Instant::now(),
                last_pause_qpc: 0,
            }),
            Condvar::new(),
        )
    })
}

/// Returns how many Pause-on-Anomaly grants remain in the current session budget.
#[inline]
pub fn autopsy_pauses_remaining() -> u32 {
    let (lock, _) = pause_coord();
    lock.lock()
        .map(|st| MAX_AUTOPSY_PAUSES_PER_SESSION.saturating_sub(st.pauses_used))
        .unwrap_or(0)
}

/// RAII token holding an active Pause-on-Anomaly frame-boundary latch.
///
/// Dropping this token immediately wakes any render thread waiting inside
/// [`wait_if_paused_at_frame_boundary`]. Even if leaked, the hard `2500 ms`
/// safety ceiling guarantees the game can never stay permanently frozen.
#[must_use]
pub struct AutopsyPauseToken {
    token_id: u64,
}

impl AutopsyPauseToken {
    /// Returns the monotonic pause token identifier.
    #[inline]
    pub const fn id(&self) -> u64 {
        self.token_id
    }
}

impl Drop for AutopsyPauseToken {
    fn drop(&mut self) {
        let (lock, cvar) = pause_coord();
        if let Ok(mut st) = lock.lock()
            && st.active
            && st.token_id == self.token_id
        {
            st.active = false;
            PAUSE_ACTIVE_FAST.store(false, Ordering::Release);
            cvar.notify_all();
        }
    }
}

/// Requests a bounded frame-boundary autopsy pause so GPU pass timestamps,
/// active shaders, target PNGs, and all-thread stacks can be captured cleanly
/// without racing the next frame.
///
/// Returns `None` if Inquisitor or Pause-on-Anomaly is disabled, a pause is
/// already active, or the 5 s cooldown has not elapsed.
/// `max_pause_ms` is clamped to `1..=2500 ms`.
pub fn request_autopsy_pause(reason: &str, max_pause_ms: u64) -> Option<AutopsyPauseToken> {
    if !is_enabled() || !is_pause_enabled() {
        return None;
    }
    let clamped_ms = max_pause_ms.clamp(1, MAX_AUTOPSY_PAUSE_MS);
    let now_qpc = qpc_now();
    let (lock, cvar) = pause_coord();
    let Ok(mut st) = lock.lock() else {
        return None;
    };

    // Expire any stale pause whose safety deadline passed.
    if st.active && Instant::now() >= st.deadline {
        st.active = false;
        PAUSE_ACTIVE_FAST.store(false, Ordering::Release);
        cvar.notify_all();
    }
    if st.active {
        return None;
    }
    if st.pauses_used >= MAX_AUTOPSY_PAUSES_PER_SESSION {
        return None;
    }
    if st.last_pause_qpc != 0
        && qpc_to_ms(now_qpc.saturating_sub(st.last_pause_qpc)) < PAUSE_COOLDOWN_MS
    {
        return None;
    }

    st.token_id = st.token_id.saturating_add(1);
    st.pauses_used = st.pauses_used.saturating_add(1);
    st.active = true;
    st.reason = reason.to_string();
    st.deadline = Instant::now() + Duration::from_millis(clamped_ms);
    st.last_pause_qpc = now_qpc;
    PAUSE_ACTIVE_FAST.store(true, Ordering::Release);
    Some(AutopsyPauseToken {
        token_id: st.token_id,
    })
}

/// Called by the render thread at a clean frame boundary.
///
/// Single relaxed atomic load (`0.00 ms`) when no pause is active. When paused,
/// blocks cleanly until either the [`AutopsyPauseToken`] is dropped, the hard
/// `2500 ms` safety deadline expires, or `max_wait_ms` expires.
pub fn wait_if_paused_at_frame_boundary(max_wait_ms: u64) -> PauseWaitResult {
    if !PAUSE_ACTIVE_FAST.load(Ordering::Acquire) {
        return PauseWaitResult::NotPaused;
    }
    let start = Instant::now();
    let caller_deadline = start + Duration::from_millis(max_wait_ms.clamp(1, MAX_AUTOPSY_PAUSE_MS));
    let (lock, cvar) = pause_coord();
    let Ok(mut st) = lock.lock() else {
        PAUSE_ACTIVE_FAST.store(false, Ordering::Release);
        return PauseWaitResult::NotPaused;
    };

    while st.active {
        let now = Instant::now();
        if now >= st.deadline {
            // Hard safety ceiling expired — forcibly clear pause so game never freezes!
            st.active = false;
            PAUSE_ACTIVE_FAST.store(false, Ordering::Release);
            cvar.notify_all();
            return PauseWaitResult::TimedOut {
                waited_ms: start.elapsed().as_secs_f32() * 1000.0,
            };
        }
        if now >= caller_deadline {
            return PauseWaitResult::TimedOut {
                waited_ms: start.elapsed().as_secs_f32() * 1000.0,
            };
        }
        let target_deadline = st.deadline.min(caller_deadline);
        let wait_dur = target_deadline.saturating_duration_since(now);
        let Ok((next, _)) = cvar.wait_timeout(st, wait_dur) else {
            PAUSE_ACTIVE_FAST.store(false, Ordering::Release);
            return PauseWaitResult::TimedOut {
                waited_ms: start.elapsed().as_secs_f32() * 1000.0,
            };
        };
        st = next;
    }

    PauseWaitResult::ResumedByToken {
        waited_ms: start.elapsed().as_secs_f32() * 1000.0,
    }
}

/// Returns `true` if a Pause-on-Anomaly latch is currently active.
#[inline]
pub fn is_pause_active() -> bool {
    PAUSE_ACTIVE_FAST.load(Ordering::Relaxed)
}

/// Immediately releases any active Pause-on-Anomaly latch (called on disable/shutdown).
pub(crate) fn release_all_pauses() {
    let (lock, cvar) = pause_coord();
    if let Ok(mut st) = lock.lock() {
        st.active = false;
        if !is_enabled() {
            st.pauses_used = 0;
            st.last_pause_qpc = 0;
            AUTOPSY_SUPPRESS_UNTIL_FRAME.store(0, Ordering::Release);
        }
        PAUSE_ACTIVE_FAST.store(false, Ordering::Release);
        cvar.notify_all();
    }
}

#[cfg(test)]
pub(crate) fn is_watchdog_running_for_tests() -> bool {
    let (lock, _) = watchdog_ctl();
    lock.lock().map(|c| c.handle.is_some()).unwrap_or(false)
}

#[cfg(test)]
pub(crate) fn reset_watchdog_for_tests() {
    stop();
    release_all_pauses();
    IN_FRAME.store(false, Ordering::SeqCst);
    CURRENT_FRAME_SEQ.store(0, Ordering::SeqCst);
    FRAME_START_QPC.store(0, Ordering::SeqCst);
    FRAME_OWNER_TID.store(0, Ordering::SeqCst);
    MID_STALL_CAPTURED_SEQ.store(u64::MAX, Ordering::SeqCst);
    HARD_HANG_FIRED_SEQ.store(u64::MAX, Ordering::SeqCst);
    ROLLING_MEDIAN_MS_BITS.store(16.667_f32.to_bits(), Ordering::SeqCst);
    AUTOPSY_SUPPRESS_UNTIL_FRAME.store(0, Ordering::SeqCst);
    if let Ok(mut l) = monitored_threads().lock() {
        l.clear();
    }
    let (plock, pcvar) = pending_mid_stall();
    if let Ok(mut s) = plock.lock() {
        s.in_flight_seq = None;
        s.sample = None;
        pcvar.notify_all();
    }
    if let Ok(mut p) = pacing_state().lock() {
        *p = PacingTracker::new();
    }
    let (lock, _) = pause_coord();
    if let Ok(mut st) = lock.lock() {
        st.active = false;
        st.pauses_used = 0;
        st.last_pause_qpc = 0;
        st.reason.clear();
    }
}
