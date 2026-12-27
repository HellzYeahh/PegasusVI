//! Unified anomaly feed, strict zero-false-positive gate, incident deduplication,
//! and deterministic root-cause verdict classifier.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use super::config::{
    EnvironmentContext, SceneState, environment_context, is_enabled, is_gameplay_active,
    is_pause_enabled, scene_state, sensitivity,
};
use super::locks::LockContentionInfo;
use super::spans::{ActiveSpanSample, CompletedSpanSample, ThreadSpanSnapshot};
use super::stackwalk::CapturedStack;
use super::watchdog::{FrameTelemetrySnapshot, MidStallSample};

/// Rolling clean-frame context ring capacity (kept strictly in RAM, never dumped
/// to disk unless a verified incident attaches `[T-5 .. T+0 .. T+2]`).
const CONTEXT_RING_CAP: usize = 60;

/// Maximum per-culprit latency samples retained for `p95_ms` computation.
const MAX_P95_SAMPLES: usize = 128;

/// Kind of shader or pipeline state object miss reported by `pegasus-gpu` / `pegasus-shader`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderMissKind {
    ShaderTranslateMiss,
    PsoCacheMiss,
    RootSigMismatch,
    CompilerFallback,
}

impl ShaderMissKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ShaderTranslateMiss => "ShaderTranslateMiss",
            Self::PsoCacheMiss => "PsoCacheMiss",
            Self::RootSigMismatch => "RootSigMismatch",
            Self::CompilerFallback => "CompilerFallback",
        }
    }
}

/// Structured shader translation or PSO compile miss event.
#[derive(Debug, Clone)]
pub struct ShaderMissEvent {
    pub shader_hash: u64,
    pub stage: String,
    pub kind: ShaderMissKind,
    pub reason: String,
    pub compile_ms: f32,
    pub pass_name: String,
    pub frame_seq: u64,
    pub stack: Option<CapturedStack>,
}

/// Per-pass GPU timing sample inside a [`GpuFrameBreakdown`].
#[derive(Debug, Clone)]
pub struct GpuPassSample {
    pub pass_name: String,
    pub gpu_ms: f32,
    pub draws: u32,
    pub dispatches: u32,
    pub shader_hash: Option<u64>,
}

/// Structured GPU pass/RT/OMM/BAR breakdown pushed by `pegasus-gpu`.
#[derive(Debug, Clone)]
pub struct GpuFrameBreakdown {
    pub frame_seq: u64,
    pub frame_ms: f32,
    pub total_gpu_ms: f32,
    pub top_passes: Vec<GpuPassSample>,
    pub bar_upload_mb: f32,
    pub rt_build_ms: f32,
    pub omm_bake_ms: f32,
    pub barrier_flushes: u32,
    pub que_ms: f32,
    pub draws_total: u32,
    pub draws_dropped: u32,
    pub active_gpu_ms_divergence: f32,
}

/// Visual anomaly taxonomy pushed by Augur Sentinel or runtime validators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VisualAnomalyKind {
    LightFlicker,
    ExposureFlash,
    ShadowDrop,
    NanPoison,
    ObjectPopout,
    DrawError,
    Ghosting,
    Custom,
}

impl VisualAnomalyKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LightFlicker => "LIGHT_FLICKER",
            Self::ExposureFlash => "EXPOSURE_FLASH",
            Self::ShadowDrop => "SHADOW_DROP",
            Self::NanPoison => "NAN_POISON",
            Self::ObjectPopout => "OBJECT_POPOUT",
            Self::DrawError => "DRAW_ERROR",
            Self::Ghosting => "GHOSTING",
            Self::Custom => "VISUAL_CUSTOM",
        }
    }
}

/// Structured visual anomaly observation fed through the strict false-positive gate.
#[derive(Debug, Clone)]
pub struct VisualAnomalyInput {
    pub kind: VisualAnomalyKind,
    pub frame_seq: u64,
    pub region: String,
    pub cluster_tiles: u32,
    pub pre_delta: f32,
    pub post_delta: f32,
    pub suspect_shader_hashes: Vec<u64>,
    pub suspect_pass_name: Option<String>,
    pub camera_delta_deg: f32,
    pub sustained_frames: u32,
}

/// High-level root-cause incident classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IncidentCategory {
    LockContention,
    ShaderMiss,
    PsoCompileStall,
    CpuStall,
    HardHang,
    DrawSplitStarvation,
    GpuBottleneck,
    PacingCollapse,
    VisualAnomaly,
}

impl IncidentCategory {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LockContention => "LOCK_CONTENTION",
            Self::ShaderMiss => "SHADER_MISS",
            Self::PsoCompileStall => "PSO_COMPILE_STALL",
            Self::CpuStall => "CPU_STALL",
            Self::HardHang => "HARD_HANG",
            Self::DrawSplitStarvation => "DRAW_SPLIT",
            Self::GpuBottleneck => "GPU_BOTTLENECK",
            Self::PacingCollapse => "PACING_COLLAPSE",
            Self::VisualAnomaly => "VISUAL_ANOMALY",
        }
    }

    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::LockContention => "lock_contention",
            Self::ShaderMiss => "shader_miss",
            Self::PsoCompileStall => "pso_stall",
            Self::CpuStall => "cpu_stall",
            Self::HardHang => "hard_hang",
            Self::DrawSplitStarvation => "draw_split",
            Self::GpuBottleneck => "gpu_bottleneck",
            Self::PacingCollapse => "pacing",
            Self::VisualAnomaly => "visual",
        }
    }

    /// Sorting severity weight (higher = more critical in `SUMMARY.md`).
    #[inline]
    pub const fn severity_rank(self) -> u8 {
        match self {
            Self::HardHang => 100,
            Self::LockContention => 90,
            Self::PsoCompileStall => 85,
            Self::ShaderMiss => 82,
            Self::CpuStall => 80,
            Self::DrawSplitStarvation => 75,
            Self::GpuBottleneck => 70,
            Self::VisualAnomaly => 65,
            Self::PacingCollapse => 60,
        }
    }
}

/// Deterministic root-cause verdict produced for a verified incident.
#[derive(Debug, Clone)]
pub struct CulpritVerdict {
    pub category: IncidentCategory,
    /// Confidence score in `0..=100`.
    pub confidence: u8,
    /// Deterministic deduplication key (e.g. `LOCK_CONTENTION::HOST_SUBMIT_LOCK::...`).
    pub culprit_signature: String,
    /// Single-line headline culprit (function, `file:line`, title RVA, shader hash, or pass).
    pub primary_culprit: String,
    /// Ordered causal chain steps from symptom down to root mechanism.
    pub causal_chain: Vec<String>,
    /// Impact metric in milliseconds (frame time, compile time, hang duration, etc.).
    pub impact_ms: f32,
}

/// Compact per-frame telemetry entry stored in the 60-frame in-memory context ring.
#[derive(Debug, Clone)]
pub struct FrameContextEntry {
    pub frame_seq: u64,
    pub frame_ms: f32,
    pub median_ms: f32,
    pub sim_ms: f32,
    pub submit_ms: f32,
    pub present_ms: f32,
    pub driver_ms: f32,
    pub queue_ms: f32,
    pub gpu_ms: f32,
    pub draws_total: u32,
    pub draws_dropped: u32,
    pub bar_upload_mb: f32,
    pub rt_build_ms: f32,
    pub omm_bake_ms: f32,
    pub cpu_starved: bool,
}

/// Complete surgical autopsy payload written to `inc_NNN_<cat>_f<frame>\VERDICT.md`
/// and `autopsy.json`.
#[derive(Debug, Clone)]
pub struct IncidentDossier {
    pub incident_id: u32,
    pub frame_seq: u64,
    pub frame_owner_tid: u32,
    pub scene_state: SceneState,
    pub verdict: CulpritVerdict,
    pub occurrences: u64,
    pub worst_ms: f32,
    pub p95_ms: f32,
    pub first_frame: u64,
    pub last_frame: u64,
    pub stalled_stacks: Vec<CapturedStack>,
    pub lock_owner_stacks: Vec<CapturedStack>,
    pub lock_contentions: Vec<LockContentionInfo>,
    pub active_spans: Vec<ActiveSpanSample>,
    pub completed_spans: Vec<CompletedSpanSample>,
    pub shader_misses: Vec<ShaderMissEvent>,
    pub gpu_breakdown: Option<GpuFrameBreakdown>,
    pub visual_anomaly: Option<VisualAnomalyInput>,
    pub frame_context: Vec<FrameContextEntry>,
    pub env_context: EnvironmentContext,
    pub sensitivity_label: &'static str,
}

/// Summary passed to the Pause-on-Anomaly autopsy hook whenever a NEW unique
/// high-severity incident fires while `inquisitor_pause = on`.
#[derive(Debug, Clone)]
pub struct AutopsyTriggerInfo {
    pub incident_id: u32,
    pub frame_seq: u64,
    pub category: IncidentCategory,
    pub confidence: u8,
    pub impact_ms: f32,
    pub folder_name: String,
    pub session_dir: Option<PathBuf>,
}

static AUTOPSY_CALLBACK: OnceLock<fn(&AutopsyTriggerInfo)> = OnceLock::new();

/// Registers the runtime deep-autopsy callback (e.g. `pegasus-gpu`'s `diag_snapshot`
/// 1-frame GPU pass/target/PIX capture hook) invoked on NEW unique high-severity
/// incidents when `is_enabled() && is_pause_enabled()`.
pub fn register_autopsy_callback(cb: fn(&AutopsyTriggerInfo)) {
    let _ = AUTOPSY_CALLBACK.set(cb);
}

/// One row of the live deduplicated `SUMMARY.md` table.
#[derive(Debug, Clone)]
pub struct IncidentSummaryRow {
    pub incident_id: u32,
    pub folder_name: String,
    pub category: IncidentCategory,
    pub occurrences: u64,
    pub worst_ms: f32,
    pub p95_ms: f32,
    pub confidence: u8,
    pub culprit_signature: String,
    pub primary_culprit: String,
    pub causal_chain_compact: String,
    pub first_frame: u64,
    pub last_frame: u64,
}

/// Kind of automatic frame-pacing anomaly detected by [`super::watchdog::beat_frame_present`].
#[derive(Debug, Clone)]
pub(crate) enum PacingAnomalyKind {
    DrawSplitSawtooth {
        prev_draws: u32,
        curr_draws: u32,
        median_draws: u32,
    },
    OnePercentLowCollapse {
        p99_ms: f32,
        median_ms: f32,
    },
    MicroStutterBurst {
        spike_count: u32,
        worst_spike_ms: f32,
        median_ms: f32,
    },
    CpuStarvedFlip {
        sustained_frames: u32,
    },
}

/// Fused evidence packet for a frame stall / hang / pacing event.
pub(crate) struct FrameAnomalyPacket {
    pub frame_seq: u64,
    pub frame_ms: f32,
    pub median_ms: f32,
    pub threshold_ms: f32,
    pub is_hard_hang: bool,
    pub telemetry: FrameTelemetrySnapshot,
    pub mid_stall: Option<MidStallSample>,
    pub pacing: Option<PacingAnomalyKind>,
}

struct DedupeEntry {
    incident_id: u32,
    folder_name: String,
    category: IncidentCategory,
    confidence: u8,
    culprit_signature: String,
    primary_culprit: String,
    causal_chain: Vec<String>,
    occurrences: u64,
    worst_ms: f32,
    samples_ms: VecDeque<f32>,
    first_frame: u64,
    last_frame: u64,
}

impl DedupeEntry {
    fn p95_ms(&self) -> f32 {
        if self.samples_ms.is_empty() {
            return self.worst_ms;
        }
        let mut sorted: Vec<f32> = self.samples_ms.iter().copied().collect();
        sorted.sort_by(f32::total_cmp);
        let idx = ((sorted.len() * 95) / 100).min(sorted.len() - 1);
        sorted[idx]
    }

    fn to_summary_row(&self) -> IncidentSummaryRow {
        IncidentSummaryRow {
            incident_id: self.incident_id,
            folder_name: self.folder_name.clone(),
            category: self.category,
            occurrences: self.occurrences,
            worst_ms: self.worst_ms,
            p95_ms: self.p95_ms(),
            confidence: self.confidence,
            culprit_signature: self.culprit_signature.clone(),
            primary_culprit: self.primary_culprit.clone(),
            causal_chain_compact: self.causal_chain.join(" -> "),
            first_frame: self.first_frame,
            last_frame: self.last_frame,
        }
    }
}

struct ClassifierState {
    next_incident_id: u32,
    total_incident_hits: u64,
    last_verdict_short: String,
    entries: HashMap<String, DedupeEntry>,
    frame_ring: VecDeque<FrameContextEntry>,
    gpu_times_ms: VecDeque<f32>,
    pending_shader_misses: VecDeque<ShaderMissEvent>,
    pending_gpu_breakdowns: VecDeque<GpuFrameBreakdown>,
    recent_hitch_frames: VecDeque<u64>,
}

impl ClassifierState {
    fn new() -> Self {
        Self {
            next_incident_id: 1,
            total_incident_hits: 0,
            last_verdict_short: String::new(),
            entries: HashMap::new(),
            frame_ring: VecDeque::with_capacity(CONTEXT_RING_CAP),
            gpu_times_ms: VecDeque::with_capacity(120),
            pending_shader_misses: VecDeque::with_capacity(32),
            pending_gpu_breakdowns: VecDeque::with_capacity(16),
            recent_hitch_frames: VecDeque::with_capacity(16),
        }
    }

    fn rolling_median_gpu_ms(&self) -> f32 {
        if self.gpu_times_ms.len() < 8 {
            return 16.667;
        }
        let mut sorted: Vec<f32> = self.gpu_times_ms.iter().copied().collect();
        sorted.sort_by(f32::total_cmp);
        sorted[sorted.len() / 2]
    }

    fn observe_gpu_ms(&mut self, gpu_ms: f32) {
        if gpu_ms.is_finite() && gpu_ms > 0.1 && gpu_ms <= 250.0 {
            if self.gpu_times_ms.len() == 120 {
                self.gpu_times_ms.pop_front();
            }
            self.gpu_times_ms.push_back(gpu_ms);
        }
    }

    fn push_frame_context(&mut self, entry: FrameContextEntry) {
        if self.frame_ring.len() == CONTEXT_RING_CAP {
            self.frame_ring.pop_front();
        }
        self.frame_ring.push_back(entry);
    }

    fn context_window_around(&self, frame_seq: u64) -> Vec<FrameContextEntry> {
        let min_f = frame_seq.saturating_sub(5);
        let max_f = frame_seq.saturating_add(2);
        self.frame_ring
            .iter()
            .filter(|f| f.frame_seq >= min_f && f.frame_seq <= max_f)
            .cloned()
            .collect()
    }

    fn take_shader_misses_for(&mut self, frame_seq: u64) -> Vec<ShaderMissEvent> {
        let mut matched = Vec::new();
        let mut keep = VecDeque::with_capacity(self.pending_shader_misses.len());
        while let Some(ev) = self.pending_shader_misses.pop_front() {
            if ev.frame_seq == frame_seq || (frame_seq > 0 && ev.frame_seq + 1 == frame_seq) {
                matched.push(ev);
            } else if ev.frame_seq + 8 >= frame_seq {
                keep.push_back(ev);
            }
        }
        self.pending_shader_misses = keep;
        matched
    }

    fn take_gpu_breakdown_for(&mut self, frame_seq: u64) -> Option<GpuFrameBreakdown> {
        let mut found = None;
        let mut keep = VecDeque::with_capacity(self.pending_gpu_breakdowns.len());
        while let Some(bd) = self.pending_gpu_breakdowns.pop_front() {
            if bd.frame_seq == frame_seq && found.is_none() {
                found = Some(bd);
            } else if bd.frame_seq + 8 >= frame_seq {
                keep.push_back(bd);
            }
        }
        self.pending_gpu_breakdowns = keep;
        found
    }

    fn sorted_summary_rows(&self) -> Vec<IncidentSummaryRow> {
        let mut rows: Vec<IncidentSummaryRow> = self
            .entries
            .values()
            .map(DedupeEntry::to_summary_row)
            .collect();
        rows.sort_by(|a, b| {
            b.category
                .severity_rank()
                .cmp(&a.category.severity_rank())
                .then_with(|| b.worst_ms.total_cmp(&a.worst_ms))
                .then_with(|| b.occurrences.cmp(&a.occurrences))
                .then_with(|| a.incident_id.cmp(&b.incident_id))
        });
        rows
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_verdict(
        &mut self,
        frame_seq: u64,
        frame_owner_tid: u32,
        verdict: CulpritVerdict,
        stalled_stacks: Vec<CapturedStack>,
        lock_owner_stacks: Vec<CapturedStack>,
        lock_contentions: Vec<LockContentionInfo>,
        active_spans: Vec<ActiveSpanSample>,
        completed_spans: Vec<CompletedSpanSample>,
        shader_misses: Vec<ShaderMissEvent>,
        gpu_breakdown: Option<GpuFrameBreakdown>,
        visual_anomaly: Option<VisualAnomalyInput>,
    ) -> (
        Option<IncidentDossier>,
        bool,
        Vec<IncidentSummaryRow>,
        u64,
        Option<AutopsyTriggerInfo>,
    ) {
        self.total_incident_hits = self.total_incident_hits.saturating_add(1);
        let impact = verdict.impact_ms.max(0.0);

        let is_new;
        let should_update_dossier;
        let should_append_jsonl;
        let (inc_id, folder_name, occurrences, worst_ms, p95_ms, first_frame, last_frame);

        if let Some(entry) = self.entries.get_mut(&verdict.culprit_signature) {
            is_new = false;
            entry.occurrences = entry.occurrences.saturating_add(1);
            entry.last_frame = frame_seq;
            if entry.samples_ms.len() == MAX_P95_SAMPLES {
                entry.samples_ms.pop_front();
            }
            entry.samples_ms.push_back(impact);
            let prev_worst = entry.worst_ms;
            if impact > entry.worst_ms {
                entry.worst_ms = impact;
            }
            should_update_dossier = impact > prev_worst * 1.15;
            should_append_jsonl =
                matches!(entry.occurrences, 10 | 50 | 100 | 500 | 1000) || should_update_dossier;
            inc_id = entry.incident_id;
            folder_name = entry.folder_name.clone();
            occurrences = entry.occurrences;
            worst_ms = entry.worst_ms;
            p95_ms = entry.p95_ms();
            first_frame = entry.first_frame;
            last_frame = entry.last_frame;
        } else {
            is_new = true;
            should_update_dossier = true;
            should_append_jsonl = true;
            inc_id = self.next_incident_id;
            self.next_incident_id = self.next_incident_id.saturating_add(1);
            folder_name = format!("inc_{inc_id:03}_{}_f{frame_seq}", verdict.category.slug());
            let mut samples_ms = VecDeque::with_capacity(16);
            samples_ms.push_back(impact);
            let entry = DedupeEntry {
                incident_id: inc_id,
                folder_name: folder_name.clone(),
                category: verdict.category,
                confidence: verdict.confidence,
                culprit_signature: verdict.culprit_signature.clone(),
                primary_culprit: verdict.primary_culprit.clone(),
                causal_chain: verdict.causal_chain.clone(),
                occurrences: 1,
                worst_ms: impact,
                samples_ms,
                first_frame: frame_seq,
                last_frame: frame_seq,
            };
            occurrences = 1;
            worst_ms = impact;
            p95_ms = impact;
            first_frame = frame_seq;
            last_frame = frame_seq;
            self.entries
                .insert(verdict.culprit_signature.clone(), entry);
        }

        self.last_verdict_short = format!(
            "{} ({:.1} ms, {}%): {}",
            verdict.category.as_str(),
            impact,
            verdict.confidence,
            truncate_str(&verdict.primary_culprit, 96)
        );

        let is_high_severity = match verdict.category {
            IncidentCategory::PacingCollapse => impact >= 35.0,
            IncidentCategory::VisualAnomaly => true,
            _ => impact >= 15.0,
        };
        let autopsy_trigger = (is_new && is_high_severity && is_enabled() && is_pause_enabled())
            .then(|| AutopsyTriggerInfo {
                incident_id: inc_id,
                frame_seq,
                category: verdict.category,
                confidence: verdict.confidence,
                impact_ms: impact,
                folder_name: folder_name.clone(),
                session_dir: None,
            });

        let dossier = if is_new || should_update_dossier || should_append_jsonl {
            Some(IncidentDossier {
                incident_id: inc_id,
                frame_seq,
                frame_owner_tid,
                scene_state: scene_state(),
                verdict,
                occurrences,
                worst_ms,
                p95_ms,
                first_frame,
                last_frame,
                stalled_stacks,
                lock_owner_stacks,
                lock_contentions,
                active_spans,
                completed_spans,
                shader_misses,
                gpu_breakdown,
                visual_anomaly,
                frame_context: self.context_window_around(frame_seq),
                env_context: environment_context(),
                sensitivity_label: sensitivity().as_str(),
            })
        } else {
            None
        };

        let summary_rows = self.sorted_summary_rows();
        (
            dossier,
            is_new || should_update_dossier,
            summary_rows,
            self.total_incident_hits,
            autopsy_trigger,
        )
    }
}

static CLASSIFIER: OnceLock<Mutex<ClassifierState>> = OnceLock::new();

fn state() -> &'static Mutex<ClassifierState> {
    CLASSIFIER.get_or_init(|| Mutex::new(ClassifierState::new()))
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars.saturating_sub(3)).collect();
    out.push_str("...");
    out
}

fn sanitize_sig_token(s: &str) -> String {
    let mut out = String::with_capacity(s.len().min(72));
    for ch in s.chars().take(72) {
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | ':' | '+' | '.') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "unknown".to_string()
    } else {
        out
    }
}

/// Evaluates whether a visual anomaly passes the strict zero-false-positive gate.
pub(crate) fn passes_visual_fp_gate(input: &VisualAnomalyInput) -> bool {
    // Drop non-gameplay and unfocused window observations unconditionally.
    if !is_gameplay_active() {
        return false;
    }
    // Single-frame camera-cut / teleport exposure shifts.
    if input.camera_delta_deg > 35.0
        && input.sustained_frames <= 1
        && matches!(
            input.kind,
            VisualAnomalyKind::LightFlicker
                | VisualAnomalyKind::ExposureFlash
                | VisualAnomalyKind::ShadowDrop
        )
    {
        return false;
    }
    // Eliminate single/dual-tile specular glints & highway light pass-bys during
    // fast camera turns (`> 1.5 deg/frame`) while preserving multi-tile or sustained strobes.
    if input.kind == VisualAnomalyKind::LightFlicker
        && input.cluster_tiles < 3
        && input.camera_delta_deg > 1.5
        && (input.pre_delta < 0.04 || input.sustained_frames <= 1)
    {
        return false;
    }
    true
}

/// Returns `true` for internal `diag_snapshot` readback zones that must NEVER be blamed
/// as a game GPU pass bottleneck.
#[inline]
pub(crate) fn is_internal_diag_pass(name: &str) -> bool {
    name.to_ascii_lowercase().contains("diag_snapshot")
}

/// Computes the adaptive GPU frametime threshold (ms) for real `GPU_BOTTLENECK` classification:
/// `max(35.0, 2.0 * rolling_median_gpu_ms)` (or `max(50.0, 2.5 * med)` on `Relaxed`), so
/// healthy steady `18-22 ms` 4K frames NEVER false-fire.
#[inline]
pub(crate) fn adaptive_gpu_threshold_ms(rolling_median_gpu_ms: f32) -> f32 {
    let med = if rolling_median_gpu_ms.is_finite() && rolling_median_gpu_ms > 0.0 {
        rolling_median_gpu_ms
    } else {
        16.667
    };
    match sensitivity() {
        super::config::InquisitorSensitivity::Relaxed => (2.5 * med).max(50.0),
        super::config::InquisitorSensitivity::Strict
        | super::config::InquisitorSensitivity::Standard => (2.0 * med).max(35.0),
    }
}

/// Single-frame ReBAR `GPU_UPLOAD` surge threshold (MiB).
///
/// Pooled `BarUpload` slabs hold `64 MiB` (`48 MiB` max piece size), so normal `32-48 MiB`
/// streaming slabs must never trigger false `GPU_BOTTLENECK::BAR_UPLOAD` alerts.
pub(crate) const BAR_UPLOAD_SURGE_MB: f32 = 64.0;

/// Minimum frame or GPU time (ms) required before a `BAR_UPLOAD` surge counts as a real
/// bottleneck (prevents healthy `0.0 ms` or `16-20 ms` frames from false-firing).
pub(crate) const BAR_UPLOAD_MIN_BOTTLENECK_MS: f32 = 25.0;

/// Returns `true` only when a single-frame BAR upload exceeds the `64 MiB` slab ceiling AND
/// the frame actually suffered a real frame/GPU bottleneck (`>= 25.0 ms`).
#[inline]
pub(crate) fn is_bar_upload_bottleneck(
    bar_upload_mb: f32,
    total_gpu_ms: f32,
    frame_ms: f32,
) -> bool {
    bar_upload_mb > BAR_UPLOAD_SURGE_MB
        && (total_gpu_ms >= BAR_UPLOAD_MIN_BOTTLENECK_MS
            || frame_ms >= BAR_UPLOAD_MIN_BOTTLENECK_MS)
}

/// Strict real-GPU-anomaly gate: NEVER classifies a CPU stall with low `gpu_ms` and high
/// `active_gpu_ms_divergence` or a normal `32-48 MiB` BAR slab upload as a `GPU_BOTTLENECK`.
#[inline]
pub(crate) fn is_real_gpu_bottleneck(
    total_gpu_ms: f32,
    frame_ms: f32,
    draws_dropped: u32,
    bar_upload_mb: f32,
    rt_build_ms: f32,
    omm_bake_ms: f32,
    adaptive_threshold_ms: f32,
) -> bool {
    total_gpu_ms > adaptive_threshold_ms
        || draws_dropped > 0
        || is_bar_upload_bottleneck(bar_upload_mb, total_gpu_ms, frame_ms)
        || rt_build_ms > 12.0
        || omm_bake_ms > 8.0
}

/// Pushes a shader translation or PSO compile miss event from `pegasus-gpu` / `pegasus-shader`.
///
/// Severe misses (`compile_ms > 10.0`) are accepted even outside `Gameplay` (e.g. heavy
/// shader stutter entering a scene), while minor misses outside `Gameplay` are dropped.
pub fn record_shader_or_pso_miss(event: ShaderMissEvent) {
    if !is_enabled() {
        return;
    }
    let severe = event.compile_ms > 10.0;
    if !is_gameplay_active() && !severe {
        return;
    }

    let emit_standalone = severe;
    let Ok(mut st) = state().lock() else {
        return;
    };

    if st.pending_shader_misses.len() == 32 {
        st.pending_shader_misses.pop_front();
    }
    st.pending_shader_misses.push_back(event.clone());

    if !emit_standalone {
        return;
    }

    let verdict = build_shader_miss_verdict(&event, None);
    let stacks = event.stack.clone().into_iter().collect();
    let frame_seq = event.frame_seq;
    let (dossier, write_folder, summary_rows, total_hits, autopsy_trigger) = st.commit_verdict(
        frame_seq,
        0,
        verdict,
        stacks,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        vec![event],
        None,
        None,
    );
    drop(st);
    dispatch_to_report(
        dossier,
        write_folder,
        summary_rows,
        total_hits,
        autopsy_trigger,
    );
}

/// Pushes a GPU pass / RT / OMM / BAR breakdown frame from `pegasus-gpu`.
///
/// Clean frames below the strict adaptive GPU bottleneck gate are kept only briefly in
/// memory for correlation with `beat_frame_present` and NEVER written to disk.
pub fn record_gpu_bottleneck_frame(mut breakdown: GpuFrameBreakdown) {
    if !is_enabled()
        || !is_gameplay_active()
        || super::watchdog::is_autopsy_suppressed(breakdown.frame_seq)
    {
        return;
    }

    // Never attribute our own `diag_snapshot` readback pass as a game GPU bottleneck.
    breakdown
        .top_passes
        .retain(|p| !is_internal_diag_pass(&p.pass_name));

    let Ok(mut st) = state().lock() else {
        return;
    };
    let rolling_med_gpu = st.rolling_median_gpu_ms();
    let threshold = adaptive_gpu_threshold_ms(rolling_med_gpu);
    let is_bottleneck = is_real_gpu_bottleneck(
        breakdown.total_gpu_ms,
        breakdown.frame_ms,
        breakdown.draws_dropped,
        breakdown.bar_upload_mb,
        breakdown.rt_build_ms,
        breakdown.omm_bake_ms,
        threshold,
    );
    st.observe_gpu_ms(breakdown.total_gpu_ms);

    if st.pending_gpu_breakdowns.len() == 16 {
        st.pending_gpu_breakdowns.pop_front();
    }
    st.pending_gpu_breakdowns.push_back(breakdown.clone());

    if !is_bottleneck {
        return;
    }

    let verdict = build_gpu_bottleneck_verdict(&breakdown, threshold);
    let frame_seq = breakdown.frame_seq;
    let (dossier, write_folder, summary_rows, total_hits, autopsy_trigger) = st.commit_verdict(
        frame_seq,
        0,
        verdict,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Some(breakdown),
        None,
    );
    drop(st);
    dispatch_to_report(
        dossier,
        write_folder,
        summary_rows,
        total_hits,
        autopsy_trigger,
    );
}

/// Pushes a visual anomaly observation (from Augur Sentinel or runtime validators).
///
/// Filtered through the strict zero-false-positive gate before classification.
pub fn record_visual_anomaly(input: VisualAnomalyInput) {
    if !is_enabled() || !passes_visual_fp_gate(&input) {
        return;
    }

    let Ok(mut st) = state().lock() else {
        return;
    };
    let synced_with_hitch = st
        .recent_hitch_frames
        .iter()
        .any(|&hf| hf.abs_diff(input.frame_seq) <= 2);
    let verdict = build_visual_verdict(&input, synced_with_hitch);
    let frame_seq = input.frame_seq;
    let (dossier, write_folder, summary_rows, total_hits, autopsy_trigger) = st.commit_verdict(
        frame_seq,
        0,
        verdict,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        None,
        Some(input),
    );
    drop(st);
    dispatch_to_report(
        dossier,
        write_folder,
        summary_rows,
        total_hits,
        autopsy_trigger,
    );
}

/// Records a clean or anomalous gameplay frame into the 60-frame in-memory context ring.
pub(crate) fn push_context_frame(entry: FrameContextEntry) {
    if let Ok(mut st) = state().lock() {
        st.push_frame_context(entry);
    }
}

/// Classifies a fused frame-stall, hard-hang, or pacing-anomaly packet emitted by the
/// 2 ms Watchdog or `beat_frame_present`.
pub(crate) fn process_frame_anomaly(packet: FrameAnomalyPacket) {
    let Ok(mut st) = state().lock() else {
        return;
    };

    if st.recent_hitch_frames.len() == 16 {
        st.recent_hitch_frames.pop_front();
    }
    st.recent_hitch_frames.push_back(packet.frame_seq);

    let shader_misses = st.take_shader_misses_for(packet.frame_seq);
    let gpu_breakdown = st.take_gpu_breakdown_for(packet.frame_seq);
    let rolling_med_gpu = st.rolling_median_gpu_ms();
    let frame_owner_tid = packet.mid_stall.as_ref().map_or(0, |ms| ms.frame_owner_tid);

    let (stalled_stacks, lock_owner_stacks, lock_contentions, active_spans, completed_spans) =
        extract_mid_stall_evidence(packet.mid_stall.as_ref());

    let verdict = classify_fused_evidence(
        &packet,
        rolling_med_gpu,
        &stalled_stacks,
        &lock_owner_stacks,
        &lock_contentions,
        &active_spans,
        &completed_spans,
        &shader_misses,
        gpu_breakdown.as_ref(),
    );

    let frame_seq = packet.frame_seq;
    let (dossier, write_folder, summary_rows, total_hits, autopsy_trigger) = st.commit_verdict(
        frame_seq,
        frame_owner_tid,
        verdict,
        stalled_stacks,
        lock_owner_stacks,
        lock_contentions,
        active_spans,
        completed_spans,
        shader_misses,
        gpu_breakdown,
        None,
    );
    drop(st);
    dispatch_to_report(
        dossier,
        write_folder,
        summary_rows,
        total_hits,
        autopsy_trigger,
    );
}

fn dispatch_to_report(
    dossier: Option<IncidentDossier>,
    write_folder: bool,
    summary_rows: Vec<IncidentSummaryRow>,
    total_hits: u64,
    autopsy_trigger: Option<AutopsyTriggerInfo>,
) {
    if let Some(d) = dossier {
        super::report::enqueue_incident(d, write_folder, summary_rows, total_hits);
    } else {
        super::report::enqueue_summary_only(summary_rows, total_hits);
    }
    if let Some(mut trigger) = autopsy_trigger
        && let Some(cb) = AUTOPSY_CALLBACK.get()
    {
        trigger.session_dir = super::report::ensure_session_dir_sync();
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(&trigger)));
    }
}

fn extract_mid_stall_evidence(
    mid_stall: Option<&MidStallSample>,
) -> (
    Vec<CapturedStack>,
    Vec<CapturedStack>,
    Vec<LockContentionInfo>,
    Vec<ActiveSpanSample>,
    Vec<CompletedSpanSample>,
) {
    let Some(ms) = mid_stall else {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    };
    let (active_spans, completed_spans) = flatten_span_snapshots(&ms.span_snapshots);
    (
        ms.stalled_stacks.clone(),
        ms.lock_owner_stacks.clone(),
        ms.lock_contentions.clone(),
        active_spans,
        completed_spans,
    )
}

fn flatten_span_snapshots(
    snaps: &[ThreadSpanSnapshot],
) -> (Vec<ActiveSpanSample>, Vec<CompletedSpanSample>) {
    let mut active = Vec::new();
    let mut completed = Vec::new();
    for s in snaps {
        active.extend(s.active_spans.iter().cloned());
        completed.extend(s.completed_spans.iter().cloned());
    }
    active.sort_by(|a, b| b.elapsed_ms.total_cmp(&a.elapsed_ms));
    completed.sort_by(|a, b| b.duration_ms.total_cmp(&a.duration_ms));
    completed.truncate(24);
    (active, completed)
}

#[allow(clippy::too_many_arguments)]
fn classify_fused_evidence(
    packet: &FrameAnomalyPacket,
    rolling_median_gpu_ms: f32,
    stalled_stacks: &[CapturedStack],
    lock_owner_stacks: &[CapturedStack],
    lock_contentions: &[LockContentionInfo],
    active_spans: &[ActiveSpanSample],
    completed_spans: &[CompletedSpanSample],
    shader_misses: &[ShaderMissEvent],
    gpu_breakdown: Option<&GpuFrameBreakdown>,
) -> CulpritVerdict {
    let spike_ms = packet.frame_ms;

    // Priority 1: Contended Lock Owner (98% confidence).
    if let Some(contention) = lock_contentions
        .iter()
        .find(|c| c.owner_tid.is_some())
        .or_else(|| lock_contentions.first())
    {
        let owner_stack_culprit = lock_owner_stacks
            .iter()
            .find(|s| Some(s.tid) == contention.owner_tid)
            .and_then(CapturedStack::first_culprit_frame);
        let waiter_stack_culprit = stalled_stacks
            .iter()
            .find(|s| s.tid == contention.waiter_tid)
            .and_then(CapturedStack::first_culprit_frame);

        let owner_token = owner_stack_culprit
            .map(|f| f.culprit_token())
            .or_else(|| contention.owner_location.clone())
            .unwrap_or_else(|| format!("tid_{}", contention.owner_tid.unwrap_or(0)));
        let owner_display = owner_stack_culprit
            .map(|f| f.format_display())
            .or_else(|| contention.owner_location.clone())
            .unwrap_or_else(|| format!("TID {}", contention.owner_tid.unwrap_or(0)));
        let waiter_display = waiter_stack_culprit
            .map(|f| f.format_display())
            .unwrap_or_else(|| contention.waiter_location.clone());

        let sig = format!(
            "LOCK_CONTENTION::{}::{}",
            sanitize_sig_token(&contention.lock_name),
            sanitize_sig_token(&owner_token)
        );
        let owner_tid_str = contention
            .owner_tid
            .map(|t| format!("TID {t}"))
            .unwrap_or_else(|| "unknown owner".to_string());

        let mut chain = vec![
            format!(
                "Frame {} stalled {:.1} ms (threshold {:.1} ms)",
                packet.frame_seq, spike_ms, packet.threshold_ms
            ),
            format!(
                "Waiter TID {} blocked {:.1} ms on lock `{}` at {}",
                contention.waiter_tid, contention.wait_ms, contention.lock_name, waiter_display
            ),
            format!(
                "Lock `{}` held by {owner_tid_str} for {:.1} ms at {}",
                contention.lock_name, contention.owner_hold_ms, owner_display
            ),
        ];
        if let Some(loc) = &contention.owner_location {
            chain.push(format!("Lock acquired at {loc}"));
        }

        return CulpritVerdict {
            category: IncidentCategory::LockContention,
            confidence: if contention.owner_tid.is_some() {
                98
            } else {
                92
            },
            culprit_signature: sig,
            primary_culprit: format!(
                "Lock `{}` held by {owner_tid_str} in {owner_display} ({:.1} ms)",
                contention.lock_name, contention.owner_hold_ms
            ),
            causal_chain: chain,
            impact_ms: spike_ms.max(contention.wait_ms),
        };
    }

    // Priority 2: Shader / PSO Cache Miss >= 40% of frame spike (99% confidence).
    if let Some(worst_miss) = shader_misses
        .iter()
        .max_by(|a, b| a.compile_ms.total_cmp(&b.compile_ms))
        && (worst_miss.compile_ms >= spike_ms * 0.40 || worst_miss.compile_ms >= 10.0)
    {
        return build_shader_miss_verdict(worst_miss, Some(packet));
    }

    // Priority 3: Dominant In-Flight Span / Symbolized Stack Frame (92..=97% confidence).
    let main_stack = stalled_stacks.first();
    let main_waiting = main_stack.is_none_or(CapturedStack::is_waiting_on_os);

    // When `MainRender` is merely blocked waiting on workers (`NtWaitForSingleObject`),
    // prefer the longest open span holder (`>= 5.0 ms`) whose walked stack has a live
    // `[PEGASUS]` or `[TITLE]` frame so `primary_culprit` fingers the worker directly!
    let promoted_worker = if main_waiting {
        active_spans
            .iter()
            .filter(|sp| sp.elapsed_ms >= 5.0 && Some(sp.tid) != main_stack.map(|m| m.tid))
            .find_map(|sp| {
                let stack = stalled_stacks.iter().find(|s| s.tid == sp.tid)?;
                let frame = stack
                    .first_culprit_frame()
                    .filter(|f| f.is_pegasus_code || f.is_title_code)?;
                Some((sp, stack, frame))
            })
    } else {
        None
    };

    let (primary_stack, culprit_frame, dominant_active_span) = match promoted_worker {
        Some((sp, st, fr)) => (Some(st), Some(fr), Some(sp)),
        None => (
            main_stack,
            main_stack.and_then(CapturedStack::first_culprit_frame),
            active_spans.first(),
        ),
    };
    let dominant_completed_span = completed_spans.first();

    if packet.is_hard_hang
        || culprit_frame.is_some()
        || dominant_active_span.is_some()
        || dominant_completed_span.is_some_and(|s| s.duration_ms >= spike_ms * 0.35)
    {
        let category = if packet.is_hard_hang {
            IncidentCategory::HardHang
        } else {
            IncidentCategory::CpuStall
        };

        let span_label = dominant_active_span
            .map(|s| format!("{}::{}", s.kind.as_str(), s.tag))
            .or_else(|| {
                dominant_completed_span
                    .filter(|s| s.duration_ms >= 2.0)
                    .map(|s| format!("{}::{}", s.kind.as_str(), s.tag))
            });

        let has_app_frame = culprit_frame.is_some_and(|f| f.is_pegasus_code || f.is_title_code);
        let confidence = match (span_label.is_some(), has_app_frame) {
            (true, true) => 97,
            (false, true) => 95,
            (true, false) => 93,
            (false, false) => 92,
        };

        let frame_token = culprit_frame
            .map(|f| f.culprit_token())
            .unwrap_or_else(|| "no_stack".to_string());
        let frame_display = culprit_frame
            .map(|f| f.format_display())
            .unwrap_or_else(|| "unsymbolized".to_string());
        let exec_state = primary_stack
            .map(|s| s.exec_state.as_str())
            .unwrap_or("unknown");

        let sig = format!(
            "{}::{}::{}",
            category.as_str(),
            sanitize_sig_token(span_label.as_deref().unwrap_or("no_span")),
            sanitize_sig_token(&frame_token)
        );

        let primary_culprit = match &span_label {
            Some(sp) if culprit_frame.is_some() => {
                format!("{sp} -> {frame_display} [{exec_state}]")
            }
            Some(sp) => format!("{sp} [{exec_state}]"),
            None => format!("{frame_display} [{exec_state}]"),
        };

        let mut chain = vec![format!(
            "Frame {} {} for {:.1} ms (median {:.1} ms, threshold {:.1} ms)",
            packet.frame_seq,
            if packet.is_hard_hang {
                "hard-hung"
            } else {
                "stalled"
            },
            spike_ms,
            packet.median_ms,
            packet.threshold_ms
        )];
        if let Some(sp) = dominant_active_span {
            chain.push(format!(
                "In-flight span `{}::{}` open {:.1} ms (detail=0x{:X}, TID {})",
                sp.kind.as_str(),
                sp.tag,
                sp.elapsed_ms,
                sp.detail,
                sp.tid
            ));
        } else if let Some(sp) = dominant_completed_span {
            chain.push(format!(
                "Dominant completed span `{}::{}` took {:.1} ms (TID {})",
                sp.kind.as_str(),
                sp.tag,
                sp.duration_ms,
                sp.tid
            ));
        }
        if let Some(st) = primary_stack {
            let walk_label = if promoted_worker.is_some() {
                "Stalled span holder stack walk"
            } else {
                "Mid-stall stack walk"
            };
            chain.push(format!(
                "{walk_label} on TID {} ({}, suspend={} us): {}",
                st.tid,
                st.exec_state.as_str(),
                st.suspend_us,
                frame_display
            ));
        }
        if promoted_worker.is_some()
            && let Some(ms) = main_stack
        {
            let main_disp = ms
                .first_culprit_frame()
                .map(|f| f.format_display())
                .unwrap_or_else(|| "unsymbolized".to_string());
            chain.push(format!(
                "MainRender TID {} waiting ({}, suspend={} us): {main_disp}",
                ms.tid,
                ms.exec_state.as_str(),
                ms.suspend_us,
            ));
        }

        return CulpritVerdict {
            category,
            confidence,
            culprit_signature: sig,
            primary_culprit,
            causal_chain: chain,
            impact_ms: spike_ms,
        };
    }

    // Priority 4: Draw-Split / Queue-Starvation (90% confidence).
    if let Some(PacingAnomalyKind::DrawSplitSawtooth {
        prev_draws,
        curr_draws,
        median_draws,
    }) = &packet.pacing
    {
        let stage = dominant_telemetry_stage(&packet.telemetry);
        return CulpritVerdict {
            category: IncidentCategory::DrawSplitStarvation,
            confidence: 90,
            culprit_signature: format!("DRAW_SPLIT::{stage}"),
            primary_culprit: format!(
                "Draw-split sawtooth ({curr_draws} vs median {median_draws} draws; que={:.1} ms, sim={:.1} ms)",
                packet.telemetry.queue_ms, packet.telemetry.sim_ms
            ),
            causal_chain: vec![
                format!(
                    "Frame {} draw count collapsed {prev_draws} -> {curr_draws} (median {median_draws})",
                    packet.frame_seq
                ),
                format!(
                    "Pipeline stages: sim={:.1} ms, sub={:.1} ms, drv={:.1} ms, que={:.1} ms, gpu={:.1} ms",
                    packet.telemetry.sim_ms,
                    packet.telemetry.submit_ms,
                    packet.telemetry.driver_ms,
                    packet.telemetry.queue_ms,
                    packet.telemetry.gpu_ms
                ),
            ],
            impact_ms: spike_ms,
        };
    }

    // Priority 5: GPU Pass / RT / OMM / BAR Upload Bottleneck (90..=95% confidence).
    let gpu_thresh = adaptive_gpu_threshold_ms(rolling_median_gpu_ms);
    if let Some(bd) = gpu_breakdown
        && is_real_gpu_bottleneck(
            bd.total_gpu_ms,
            bd.frame_ms.max(spike_ms),
            bd.draws_dropped,
            bd.bar_upload_mb,
            bd.rt_build_ms,
            bd.omm_bake_ms,
            gpu_thresh,
        )
    {
        return build_gpu_bottleneck_verdict(bd, gpu_thresh);
    }

    if is_real_gpu_bottleneck(
        packet.telemetry.gpu_ms,
        spike_ms,
        packet.telemetry.draws_dropped,
        packet.telemetry.bar_upload_mb,
        packet.telemetry.rt_build_ms,
        packet.telemetry.omm_bake_ms,
        gpu_thresh,
    ) {
        let subsys = if packet.telemetry.draws_dropped > 0 {
            "DRAWS_DROPPED"
        } else if packet.telemetry.rt_build_ms > 12.0 {
            "RT_AS_BUILD"
        } else if packet.telemetry.omm_bake_ms > 8.0 {
            "OMM_BAKE"
        } else if is_bar_upload_bottleneck(
            packet.telemetry.bar_upload_mb,
            packet.telemetry.gpu_ms,
            spike_ms,
        ) {
            "BAR_UPLOAD"
        } else {
            "GPU_ACTIVE"
        };
        return CulpritVerdict {
            category: IncidentCategory::GpuBottleneck,
            confidence: 90,
            culprit_signature: format!("GPU_BOTTLENECK::{subsys}"),
            primary_culprit: format!(
                "{subsys}: gpu={:.1} ms (rt={:.1} ms, omm={:.1} ms, bar={:.1} MB, dropped={})",
                packet.telemetry.gpu_ms,
                packet.telemetry.rt_build_ms,
                packet.telemetry.omm_bake_ms,
                packet.telemetry.bar_upload_mb,
                packet.telemetry.draws_dropped
            ),
            causal_chain: vec![format!(
                "Frame {} GPU spike {:.1} ms (draws={}, dropped={}, barriers={})",
                packet.frame_seq,
                packet.telemetry.gpu_ms,
                packet.telemetry.draws_total,
                packet.telemetry.draws_dropped,
                packet.telemetry.barrier_flushes
            )],
            impact_ms: spike_ms.max(packet.telemetry.gpu_ms),
        };
    }

    // Priority 7: Pacing Collapse (when frame did not already exceed the single-frame
    // stall threshold, keeping repeated single-frame stalls deduplicated cleanly under
    // their dominant stage while still catching sub-threshold bursts & 1% low collapse).
    if spike_ms < packet.threshold_ms
        && let Some(pacing) = &packet.pacing
    {
        let stage = dominant_telemetry_stage(&packet.telemetry);
        let (subkind, desc, impact) = match pacing {
            PacingAnomalyKind::OnePercentLowCollapse { p99_ms, median_ms } => (
                "1PCT_LOW",
                format!(
                    "1% low collapse: p99={p99_ms:.1} ms vs median {median_ms:.1} ms ({stage})"
                ),
                *p99_ms,
            ),
            PacingAnomalyKind::MicroStutterBurst {
                spike_count,
                worst_spike_ms,
                median_ms,
            } => (
                "MICROSTUTTER_BURST",
                format!(
                    "Micro-stutter burst: {spike_count} spikes > 1.8x median ({median_ms:.1} ms), worst {worst_spike_ms:.1} ms ({stage})"
                ),
                *worst_spike_ms,
            ),
            PacingAnomalyKind::CpuStarvedFlip { sustained_frames } => (
                "CPU_STARVED",
                format!("CPU-starved regime flip sustained {sustained_frames} frames ({stage})"),
                spike_ms,
            ),
            PacingAnomalyKind::DrawSplitSawtooth { .. } => unreachable!(),
        };
        return CulpritVerdict {
            category: IncidentCategory::PacingCollapse,
            confidence: 86,
            culprit_signature: format!("PACING::{subkind}::{stage}"),
            primary_culprit: desc.clone(),
            causal_chain: vec![desc],
            impact_ms: impact,
        };
    }

    let stage = dominant_telemetry_stage(&packet.telemetry);
    CulpritVerdict {
        category: IncidentCategory::CpuStall,
        confidence: 85,
        culprit_signature: format!("CPU_STALL::STAGE::{stage}"),
        primary_culprit: format!("Frame hitch {:.1} ms dominated by stage {stage}", spike_ms),
        causal_chain: vec![format!(
            "Frame {} hit {:.1} ms vs median {:.1} ms (sim={:.1}, sub={:.1}, prs={:.1}, drv={:.1}, que={:.1}, gpu={:.1})",
            packet.frame_seq,
            spike_ms,
            packet.median_ms,
            packet.telemetry.sim_ms,
            packet.telemetry.submit_ms,
            packet.telemetry.present_ms,
            packet.telemetry.driver_ms,
            packet.telemetry.queue_ms,
            packet.telemetry.gpu_ms
        )],
        impact_ms: spike_ms,
    }
}

fn dominant_telemetry_stage(t: &FrameTelemetrySnapshot) -> &'static str {
    let stages = [
        ("SIM", t.sim_ms),
        ("SUBMIT", t.submit_ms),
        ("PRESENT", t.present_ms),
        ("DRIVER", t.driver_ms),
        ("QUEUE", t.queue_ms),
        ("GPU", t.gpu_ms),
    ];
    stages
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .filter(|(_, ms)| *ms > 0.0)
        .map_or("FRAME", |(name, _)| name)
}

fn build_shader_miss_verdict(
    event: &ShaderMissEvent,
    packet: Option<&FrameAnomalyPacket>,
) -> CulpritVerdict {
    let category = match event.kind {
        ShaderMissKind::PsoCacheMiss => IncidentCategory::PsoCompileStall,
        ShaderMissKind::ShaderTranslateMiss
        | ShaderMissKind::RootSigMismatch
        | ShaderMissKind::CompilerFallback => IncidentCategory::ShaderMiss,
    };
    let sig = format!(
        "{}::{:016x}::{}",
        category.as_str(),
        event.shader_hash,
        event.kind.as_str()
    );
    let pass_label = if event.pass_name.is_empty() {
        "<unnamed-pass>"
    } else {
        event.pass_name.as_str()
    };
    let primary_culprit = format!(
        "0x{:016x} ({} {} in `{pass_label}`: {:.1} ms — {})",
        event.shader_hash,
        event.stage,
        event.kind.as_str(),
        event.compile_ms,
        event.reason
    );

    let mut chain = vec![format!(
        "{} on shader 0x{:016x} (stage={}, pass=`{pass_label}`) took {:.1} ms",
        event.kind.as_str(),
        event.shader_hash,
        event.stage,
        event.compile_ms
    )];
    chain.push(format!("Miss reason: {}", event.reason));
    if let Some(p) = packet {
        let share = if p.frame_ms > 0.0 {
            (event.compile_ms / p.frame_ms * 100.0).min(100.0)
        } else {
            100.0
        };
        chain.push(format!(
            "Accounted for {:.0}% of frame {} spike ({:.1} ms)",
            share, p.frame_seq, p.frame_ms
        ));
    }
    if let Some(st) = &event.stack
        && let Some(cf) = st.first_culprit_frame()
    {
        chain.push(format!("Triggered from {}", cf.format_display()));
    }

    CulpritVerdict {
        category,
        confidence: 99,
        culprit_signature: sig,
        primary_culprit,
        causal_chain: chain,
        impact_ms: packet.map_or(event.compile_ms, |p| p.frame_ms.max(event.compile_ms)),
    }
}

fn build_gpu_bottleneck_verdict(bd: &GpuFrameBreakdown, threshold_ms: f32) -> CulpritVerdict {
    let top_pass = bd
        .top_passes
        .iter()
        .filter(|p| !is_internal_diag_pass(&p.pass_name))
        .max_by(|a, b| a.gpu_ms.total_cmp(&b.gpu_ms));

    let (subsys_key, hash_key, headline, confidence) = if bd.draws_dropped > 0 {
        (
            "DRAWS_DROPPED".to_string(),
            "none".to_string(),
            format!(
                "GPU dropped {} draw(s) on frame {} (total GPU {:.1} ms)",
                bd.draws_dropped, bd.frame_seq, bd.total_gpu_ms
            ),
            95u8,
        )
    } else if is_bar_upload_bottleneck(bd.bar_upload_mb, bd.total_gpu_ms, bd.frame_ms)
        && bd.total_gpu_ms <= threshold_ms
    {
        (
            "BAR_UPLOAD".to_string(),
            "none".to_string(),
            format!(
                "Resident BAR upload surge {:.1} MB (frame {:.1} ms, GPU {:.1} ms)",
                bd.bar_upload_mb, bd.frame_ms, bd.total_gpu_ms
            ),
            92u8,
        )
    } else if bd.rt_build_ms > 12.0 && bd.total_gpu_ms <= threshold_ms {
        (
            "RT_AS_BUILD".to_string(),
            "none".to_string(),
            format!(
                "RT acceleration-structure build {:.1} ms (total GPU {:.1} ms)",
                bd.rt_build_ms, bd.total_gpu_ms
            ),
            93u8,
        )
    } else if bd.omm_bake_ms > 8.0 && bd.total_gpu_ms <= threshold_ms {
        (
            "OMM_BAKE".to_string(),
            "none".to_string(),
            format!(
                "OMM bake spike {:.1} ms (total GPU {:.1} ms)",
                bd.omm_bake_ms, bd.total_gpu_ms
            ),
            93u8,
        )
    } else if let Some(pass) = top_pass {
        let hk = pass
            .shader_hash
            .map(|h| format!("{h:016x}"))
            .unwrap_or_else(|| "none".to_string());
        let hash_disp = pass
            .shader_hash
            .map(|h| format!(" shader=0x{h:016x}"))
            .unwrap_or_default();
        (
            sanitize_sig_token(&pass.pass_name),
            hk,
            format!(
                "GPU pass `{}` took {:.1} ms / {:.1} ms total ({} draws, {} dispatches{hash_disp})",
                pass.pass_name, pass.gpu_ms, bd.total_gpu_ms, pass.draws, pass.dispatches
            ),
            95u8,
        )
    } else if bd.rt_build_ms > 12.0 {
        (
            "RT_AS_BUILD".to_string(),
            "none".to_string(),
            format!(
                "RT acceleration-structure build {:.1} ms (total GPU {:.1} ms)",
                bd.rt_build_ms, bd.total_gpu_ms
            ),
            93u8,
        )
    } else if bd.omm_bake_ms > 8.0 {
        (
            "OMM_BAKE".to_string(),
            "none".to_string(),
            format!(
                "OMM bake spike {:.1} ms (total GPU {:.1} ms)",
                bd.omm_bake_ms, bd.total_gpu_ms
            ),
            93u8,
        )
    } else if is_bar_upload_bottleneck(bd.bar_upload_mb, bd.total_gpu_ms, bd.frame_ms) {
        (
            "BAR_UPLOAD".to_string(),
            "none".to_string(),
            format!(
                "Resident BAR upload surge {:.1} MB (frame {:.1} ms, GPU {:.1} ms)",
                bd.bar_upload_mb, bd.frame_ms, bd.total_gpu_ms
            ),
            92u8,
        )
    } else {
        (
            "GPU_FRAME".to_string(),
            "none".to_string(),
            format!(
                "GPU frame bottleneck {:.1} ms (threshold {:.1} ms)",
                bd.total_gpu_ms, threshold_ms
            ),
            90u8,
        )
    };

    let mut chain = vec![headline.clone()];
    chain.push(format!(
        "GPU counters: total={:.1} ms, rt={:.1} ms, omm={:.1} ms, bar={:.1} MB, barriers={}, que={:.1} ms, draws={} (dropped={}), active_div={:.1} ms",
        bd.total_gpu_ms,
        bd.rt_build_ms,
        bd.omm_bake_ms,
        bd.bar_upload_mb,
        bd.barrier_flushes,
        bd.que_ms,
        bd.draws_total,
        bd.draws_dropped,
        bd.active_gpu_ms_divergence
    ));

    let impact_ms = if subsys_key == "BAR_UPLOAD" {
        bd.total_gpu_ms
            .max(bd.frame_ms)
            .max(bd.rt_build_ms)
            .max(bd.omm_bake_ms)
    } else {
        bd.total_gpu_ms.max(bd.rt_build_ms).max(bd.omm_bake_ms)
    };

    CulpritVerdict {
        category: IncidentCategory::GpuBottleneck,
        confidence,
        culprit_signature: format!("GPU_BOTTLENECK::{subsys_key}::{hash_key}"),
        primary_culprit: headline,
        causal_chain: chain,
        impact_ms,
    }
}

fn build_visual_verdict(input: &VisualAnomalyInput, synced_with_hitch: bool) -> CulpritVerdict {
    let stage = if input.pre_delta >= 0.04 && input.post_delta >= 0.04 {
        "pre+post-upscale"
    } else if input.pre_delta >= 0.04 {
        "pre-upscale"
    } else {
        "post-upscale"
    };
    let pass_token = input.suspect_pass_name.as_deref().unwrap_or(&input.region);
    let first_hash_token = input
        .suspect_shader_hashes
        .first()
        .map(|h| format!("{h:016x}"))
        .unwrap_or_else(|| "none".to_string());
    let hashes_disp = if input.suspect_shader_hashes.is_empty() {
        "none".to_string()
    } else {
        input
            .suspect_shader_hashes
            .iter()
            .take(4)
            .map(|h| format!("0x{h:016x}"))
            .collect::<Vec<_>>()
            .join(", ")
    };

    let confidence = if input.pre_delta >= 0.04 && !input.suspect_shader_hashes.is_empty() {
        95
    } else if input.cluster_tiles >= 4 || input.sustained_frames >= 2 {
        90
    } else {
        85
    };

    let primary_culprit = format!(
        "{} ({stage}, {} tiles in `{}`) pass=`{pass_token}` shaders=[{hashes_disp}]",
        input.kind.as_str(),
        input.cluster_tiles,
        input.region
    );

    let mut chain = vec![
        format!(
            "Frame {} visual anomaly {} in region `{}`: cluster={} tiles, pre_delta={:.3}, post_delta={:.3}, sustained={}f, cam_delta={:.1} deg",
            input.frame_seq,
            input.kind.as_str(),
            input.region,
            input.cluster_tiles,
            input.pre_delta,
            input.post_delta,
            input.sustained_frames,
            input.camera_delta_deg
        ),
        format!("Suspect pass=`{pass_token}`, shaders=[{hashes_disp}]"),
    ];
    if synced_with_hitch {
        chain.push("Synchronized within +/-2 frames of a frame-split/hitch incident".to_string());
    }

    CulpritVerdict {
        category: IncidentCategory::VisualAnomaly,
        confidence,
        culprit_signature: format!(
            "VISUAL::{}::{}::{first_hash_token}",
            input.kind.as_str(),
            sanitize_sig_token(pass_token)
        ),
        primary_culprit,
        causal_chain: chain,
        impact_ms: (input.post_delta.max(input.pre_delta) * 100.0).max(1.0),
    }
}

/// Returns `(total_incident_hits, unique_culprits, last_verdict_short)` for HUD status.
pub(crate) fn hud_counters() -> (u64, usize, String) {
    state()
        .lock()
        .map(|s| {
            (
                s.total_incident_hits,
                s.entries.len(),
                s.last_verdict_short.clone(),
            )
        })
        .unwrap_or_default()
}

/// Returns a sorted snapshot of all deduplicated incident summary rows.
pub fn current_summary_rows() -> Vec<IncidentSummaryRow> {
    state()
        .lock()
        .map(|s| s.sorted_summary_rows())
        .unwrap_or_default()
}

#[cfg(test)]
pub(crate) fn reset_classifier_for_tests() {
    if let Ok(mut st) = state().lock() {
        *st = ClassifierState::new();
    }
}
