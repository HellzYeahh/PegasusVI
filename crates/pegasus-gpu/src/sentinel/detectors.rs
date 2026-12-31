//! Pure, deterministic visual & engine anomaly detectors and 120-frame forensic ring
//! for PegasusVI Augur Sentinel.

use std::collections::BTreeMap;

use crate::diag_snapshot::json::JsonWriter;

/// Pre-upscale & post-upscale world color reduction grid (`32x18 = 576` tiles).
pub(crate) const COLOR_TILES_X: usize = 32;
pub(crate) const COLOR_TILES_Y: usize = 18;
pub(crate) const COLOR_TILE_COUNT: usize = COLOR_TILES_X * COLOR_TILES_Y;

/// Local RT shadow mask (`R8_UINT`) reduction grid (`16x16 = 256` tiles).
pub(crate) const MASK_TILES_X: usize = 16;
pub(crate) const MASK_TILES_Y: usize = 16;
pub(crate) const MASK_TILE_COUNT: usize = MASK_TILES_X * MASK_TILES_Y;

/// Offsets inside the `MAIN`-queue `TileStats` structured buffer (per ring slot).
/// Post-upscale tiles live in a disjoint `PostReadbackSlot` ring so `Pegasus PRESENT`
/// and `Pegasus MAIN` never share UAV/readback buffers across queues.
pub(crate) const PRE_TILE_OFFSET: usize = 0;
pub(crate) const MASK_TILE_OFFSET: usize = COLOR_TILE_COUNT;
pub(crate) const TOTAL_TILE_SLOTS: usize = COLOR_TILE_COUNT + MASK_TILE_COUNT;

/// Rolling CPU forensic ring depth (120 frames).
pub(crate) const FRAME_RING_CAP: usize = 120;

/// Minimum total draws on a frame before treating it as an active 3D world scene
/// (prevents loading screens and 2D menus from triggering false `OBJECT_POP_OUT` /
/// `LIGHT_FLICKER` / `EXPOSURE_FLASH` hits).
const MIN_3D_SCENE_DRAWS: u32 = 500;

/// Minimum world-space camera translation per frame (`m/frame`, ~45-54 km/h at 50-60 FPS)
/// classified as fast driving for the lamp and specular glint filters.
pub(crate) const FAST_DRIVE_SPEED_M_PER_FRAME: f32 = 0.25;

/// Moving lamps can briefly affect 3–9 tiles on the 32x18 pre-upscale grid.
/// Keep larger events eligible on the first reversal.
const MAX_PASSING_LAMP_TILES: u32 = 9;

/// Single-frame world-space translation threshold (`m/frame`) treated as a camera teleport/cut.
const TELEPORT_POS_DELTA_M: f32 = 25.0;

/// Exact 8-hex-char prefixes for key lighting/shadow/cloud/foliage/GI shaders
/// tracked every frame when Sentinel is enabled for `OBJECT_POP_OUT` attribution.
pub(crate) const WATCHED_SHADER_PREFIXES: [&str; 11] = [
    "b1eb5db3", "c0782359", "96ccb14e", "0e64f14f", "002e93a6", "dbdbf362", "7c649c42", "34fb51b8",
    "915ed81e", "8bbcbda6", "a3d1a26a",
];

/// Binary ABI matching `struct TileStats` in `shaders/sentinel_reduce.hlsl` (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct TileStats {
    pub(crate) mean_luma: f32,
    pub(crate) max_luma: f32,
    pub(crate) clipped_white_frac: f32,
    pub(crate) dark_frac: f32,
    pub(crate) nan_inf_count: u32,
    pub(crate) mean_r: f32,
    pub(crate) mean_g: f32,
    pub(crate) mean_b: f32,
}

const _: () = assert!(std::mem::size_of::<TileStats>() == 32);

/// Maps a 16-char (or 8-char) shader hash string to its watched bucket index (`0..11`).
#[inline]
pub(crate) fn watched_shader_bucket(hash: &str) -> Option<usize> {
    if hash.len() < 8 {
        return None;
    }
    let prefix = &hash.as_bytes()[..8];
    for (idx, &target) in WATCHED_SHADER_PREFIXES.iter().enumerate() {
        if prefix.eq_ignore_ascii_case(target.as_bytes()) {
            return Some(idx);
        }
    }
    None
}

/// Anomaly classes detected automatically by Augur Sentinel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AnomalyKind {
    LightFlicker,
    ExposureFlash,
    ShadowMaskDrop,
    NanInfPoison,
    ObjectPopOut,
    DrawError,
}

impl AnomalyKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LightFlicker => "LIGHT_FLICKER",
            Self::ExposureFlash => "EXPOSURE_FLASH",
            Self::ShadowMaskDrop => "SHADOW_MASK_DROP",
            Self::NanInfPoison => "NAN_INF_POISON",
            Self::ObjectPopOut => "OBJECT_POP_OUT",
            Self::DrawError => "DRAW_ERROR",
        }
    }

    pub const fn is_high_severity_visual(self) -> bool {
        matches!(
            self,
            Self::LightFlicker
                | Self::ExposureFlash
                | Self::ShadowMaskDrop
                | Self::NanInfPoison
                | Self::ObjectPopOut
        )
    }
}

/// Compact GPU readback summary attached to a completed `FrameRecord`.
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuSummary {
    pub has_pre: bool,
    pub has_post: bool,
    pub has_mask: bool,
    pub pre_mean_luma: f32,
    pub post_mean_luma: f32,
    pub post_clipped_white_frac: f32,
    pub post_lower_half_white_frac: f32,
    pub mask_mean_val: f32,
    pub mask_nonzero_frac: f32,
    pub nan_inf_pixels: u32,
}

/// Rich per-frame CPU, GPU, shader, and environment forensic snapshot stored in the
/// 120-frame rolling ring while Sentinel is ON.
#[derive(Debug, Clone, Default)]
pub struct FrameRecord {
    pub frame_seq: u64,
    pub qpc_ns: u64,
    pub frame_ms: f32,
    pub fps_est: f32,
    /// 6-stage pipeline latency breakdown `[sim, sub, prs, drv, que, gpu]` in ms.
    pub hud_stages_ms: [f32; 6],
    pub draws_total: u32,
    pub draws_dropped: u32,
    pub indirect_execs: u32,
    pub mega_indirect_collapsed: u32,
    pub mesh_draws: u32,
    pub compute_dispatches: u32,
    pub null_clamped_views: u32,
    pub watched_shaders: [u32; 11],
    pub console_profile: &'static str,
    pub render_dims: [u32; 2],
    pub output_dims: [u32; 2],
    pub upscaler_mode: String,
    pub upscaler_model: String,
    pub rr_preset: String,
    pub fg_provider: &'static str,
    pub fg_rate_x: u32,
    pub fg_pacing: &'static str,
    pub cam_fov_y_deg: f32,
    pub cam_aspect: f32,
    pub cam_jitter: [f32; 2],
    pub cam_yaw_deg: f32,
    pub cam_pitch_deg: f32,
    /// Frame-to-frame camera rotation delta (deg) derived directly from `world_to_view`.
    pub cam_delta_deg: f32,
    /// Frame-to-frame world-space camera translation distance (`m/frame`).
    pub cam_speed_m_per_f: f32,
    pub warp_turn_latency_ms: f32,
    pub warp_delta_deg: f32,
    pub warp_bypass: &'static str,
    pub timecycle_overrides: Vec<(String, f32)>,
    pub shadow_atlas_backups: u64,
    pub shadow_atlas_unpacks: u64,
    pub shadow_atlas_restores: u64,
    pub async_rt_batches: u64,
    pub async_rt_blas: u64,
    pub async_rt_tlas: u64,
    pub omm_arrays_built: u64,
    pub barriers_pruned_globals: u64,
    pub barriers_pruned_noop: u64,
    pub barriers_merged_calls: u64,
    pub vram_used_mb: u64,
    pub vram_budget_mb: u64,
    pub commit_used_mb: u64,
    pub kept_evictions: u64,
    pub pressure_state: &'static str,
    pub reset_marker: bool,
    pub non_default_settings: Vec<(String, String)>,
    pub gpu: GpuSummary,
    /// Per-subsystem CPU/sync/streaming/RT stall breakdown (populated only on `frame_ms > 40ms`).
    pub stall_breakdown: Option<crate::stall_prof::FrameStallSnapshot>,
}

impl FrameRecord {
    pub(crate) fn write_json(&self, j: &mut JsonWriter) {
        j.begin_object();
        j.key_u64("frame_seq", self.frame_seq);
        j.key_u64("qpc_ns", self.qpc_ns);
        j.key_f64("frame_ms", f64::from(self.frame_ms));
        j.key_f64("fps_est", f64::from(self.fps_est));
        j.key_object("hud_telemetry");
        j.key_f64("sim_ms", f64::from(self.hud_stages_ms[0]));
        j.key_f64("sub_ms", f64::from(self.hud_stages_ms[1]));
        j.key_f64("prs_ms", f64::from(self.hud_stages_ms[2]));
        j.key_f64("drv_ms", f64::from(self.hud_stages_ms[3]));
        j.key_f64("que_ms", f64::from(self.hud_stages_ms[4]));
        j.key_f64("gpu_ms", f64::from(self.hud_stages_ms[5]));
        j.end_object();
        j.key_u64("draws_total", u64::from(self.draws_total));
        j.key_u64("draws_dropped", u64::from(self.draws_dropped));
        j.key_u64("indirect_execs", u64::from(self.indirect_execs));
        j.key_u64(
            "mega_indirect_collapsed",
            u64::from(self.mega_indirect_collapsed),
        );
        j.key_u64("mesh_draws", u64::from(self.mesh_draws));
        j.key_u64("compute_dispatches", u64::from(self.compute_dispatches));
        j.key_u64("null_clamped_views", u64::from(self.null_clamped_views));
        j.key_object("watched_shaders");
        for (idx, &prefix) in WATCHED_SHADER_PREFIXES.iter().enumerate() {
            if self.watched_shaders[idx] > 0 {
                j.key_u64(prefix, u64::from(self.watched_shaders[idx]));
            }
        }
        j.end_object();
        j.key_str("console_profile", self.console_profile);
        j.key_u32_array("render_dims", &self.render_dims);
        j.key_u32_array("output_dims", &self.output_dims);
        j.key_str("upscaler_mode", &self.upscaler_mode);
        j.key_str("upscaler_model", &self.upscaler_model);
        j.key_str("rr_preset", &self.rr_preset);
        j.key_str("fg_provider", self.fg_provider);
        j.key_u64("fg_rate_x", u64::from(self.fg_rate_x));
        j.key_str("fg_pacing", self.fg_pacing);
        j.key_object("camera");
        j.key_f64("fov_y_deg", f64::from(self.cam_fov_y_deg));
        j.key_f64("aspect", f64::from(self.cam_aspect));
        j.key_f64("jitter_x", f64::from(self.cam_jitter[0]));
        j.key_f64("jitter_y", f64::from(self.cam_jitter[1]));
        j.key_f64("yaw_deg", f64::from(self.cam_yaw_deg));
        j.key_f64("pitch_deg", f64::from(self.cam_pitch_deg));
        j.key_f64("delta_deg", f64::from(self.cam_delta_deg));
        j.key_f64("speed_m_per_f", f64::from(self.cam_speed_m_per_f));
        j.end_object();
        j.key_object("warpforge");
        j.key_f64("turn_latency_ms", f64::from(self.warp_turn_latency_ms));
        j.key_f64("delta_deg", f64::from(self.warp_delta_deg));
        j.key_str("bypass", self.warp_bypass);
        j.end_object();
        if !self.timecycle_overrides.is_empty() {
            j.key_object("timecycle_overrides");
            for (k, v) in &self.timecycle_overrides {
                j.key_f64(k, f64::from(*v));
            }
            j.end_object();
        }
        j.key_object("shadow_atlas");
        j.key_u64("backups", self.shadow_atlas_backups);
        j.key_u64("unpacks", self.shadow_atlas_unpacks);
        j.key_u64("restores", self.shadow_atlas_restores);
        j.end_object();
        j.key_object("async_rt");
        j.key_u64("batches", self.async_rt_batches);
        j.key_u64("blas", self.async_rt_blas);
        j.key_u64("tlas", self.async_rt_tlas);
        j.key_u64("omm_arrays_built", self.omm_arrays_built);
        j.end_object();
        j.key_object("barriers");
        j.key_u64("pruned_globals", self.barriers_pruned_globals);
        j.key_u64("pruned_noop", self.barriers_pruned_noop);
        j.key_u64("merged_calls", self.barriers_merged_calls);
        j.end_object();
        j.key_object("memory");
        j.key_u64("vram_used_mb", self.vram_used_mb);
        j.key_u64("vram_budget_mb", self.vram_budget_mb);
        j.key_u64("commit_used_mb", self.commit_used_mb);
        j.key_u64("kept_evictions", self.kept_evictions);
        j.key_str("pressure", self.pressure_state);
        j.end_object();
        j.key_bool("reset_marker", self.reset_marker);
        if self.gpu.has_pre || self.gpu.has_post || self.gpu.has_mask {
            j.key_object("gpu_stats");
            j.key_f64("pre_mean_luma", f64::from(self.gpu.pre_mean_luma));
            j.key_f64("post_mean_luma", f64::from(self.gpu.post_mean_luma));
            j.key_f64(
                "post_clipped_white_frac",
                f64::from(self.gpu.post_clipped_white_frac),
            );
            j.key_f64("mask_mean_val", f64::from(self.gpu.mask_mean_val));
            j.key_f64("mask_nonzero_frac", f64::from(self.gpu.mask_nonzero_frac));
            j.key_u64("nan_inf_pixels", u64::from(self.gpu.nan_inf_pixels));
            j.end_object();
        }
        if let Some(stall) = &self.stall_breakdown {
            j.key_object("stall_attribution");
            stall.write_json_fields(j);
            j.end_object();
        }
        j.end_object();
    }
}

/// One detected anomaly event serialized as a single JSON line into `events.jsonl`.
#[derive(Debug, Clone)]
pub struct AnomalyEvent {
    pub kind: AnomalyKind,
    pub frame_seq: u64,
    pub qpc_ns: u64,
    pub stage: &'static str,
    pub summary: String,
    pub tile_xy: Option<(u32, u32)>,
    pub tile_bbox: Option<[u32; 4]>,
    pub cluster_tiles: u32,
    pub delta_metric: f32,
    pub pre_delta: f32,
    pub post_delta: f32,
    pub camera_delta_deg: f32,
    pub cam_speed_m_per_f: f32,
    pub sustained_frames: u32,
    pub shadow_mask_delta: Option<f32>,
    pub nan_pixel_count: u32,
    pub culprit_shaders: Vec<(String, u32, u32, u32)>,
    pub recent_5_frames: Vec<FrameRecord>,
}

impl AnomalyEvent {
    pub(crate) fn to_jsonl(&self) -> String {
        let mut j = JsonWriter::compact(2048);
        j.begin_object();
        j.key_str("kind", self.kind.as_str());
        j.key_u64("frame_seq", self.frame_seq);
        j.key_u64("qpc_ns", self.qpc_ns);
        j.key_str("stage", self.stage);
        j.key_str("summary", &self.summary);
        if let Some((tx, ty)) = self.tile_xy {
            j.key_u32_array("tile", &[tx, ty]);
        }
        if let Some(bb) = self.tile_bbox {
            j.key_u32_array("tile_bbox", &bb);
        }
        j.key_u64("cluster_tiles", u64::from(self.cluster_tiles));
        j.key_f64("delta_metric", f64::from(self.delta_metric));
        if self.kind == AnomalyKind::LightFlicker {
            j.key_u64("sustained_frames", u64::from(self.sustained_frames));
            j.key_f64("pre_delta", f64::from(self.pre_delta));
            j.key_f64("post_delta", f64::from(self.post_delta));
        }
        j.key_f64("cam_delta_deg", f64::from(self.camera_delta_deg));
        j.key_f64("cam_speed_m_per_f", f64::from(self.cam_speed_m_per_f));
        if let Some(sm) = self.shadow_mask_delta {
            j.key_f64("shadow_mask_delta", f64::from(sm));
        }
        if self.nan_pixel_count > 0 {
            j.key_u64("nan_pixel_count", u64::from(self.nan_pixel_count));
        }
        if !self.culprit_shaders.is_empty() {
            j.key_array("culprit_shaders");
            for (hash, before, during, after) in &self.culprit_shaders {
                j.begin_object();
                j.key_str("shader", hash);
                j.key_u64("before", u64::from(*before));
                j.key_u64("during", u64::from(*during));
                j.key_u64("after", u64::from(*after));
                j.end_object();
            }
            j.end_array();
        }
        j.key_array("preceding_frames");
        for fr in &self.recent_5_frames {
            fr.write_json(&mut j);
        }
        j.end_array();
        j.end_object();
        j.into_string()
    }
}

/// 120-frame rolling ring buffer of [`FrameRecord`] snapshots.
pub(crate) struct FrameRing {
    buf: Vec<FrameRecord>,
    head: usize,
    full: bool,
}

impl FrameRing {
    pub(crate) fn new() -> Self {
        Self {
            buf: Vec::with_capacity(FRAME_RING_CAP),
            head: 0,
            full: false,
        }
    }

    pub(crate) fn push(&mut self, rec: FrameRecord) {
        if self.buf.len() < FRAME_RING_CAP {
            self.buf.push(rec);
            if self.buf.len() == FRAME_RING_CAP {
                self.full = true;
                self.head = 0;
            }
        } else {
            self.buf[self.head] = rec;
            self.head = (self.head + 1) % FRAME_RING_CAP;
            self.full = true;
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.buf.len()
    }

    fn slices(&self) -> (&[FrameRecord], &[FrameRecord]) {
        if !self.full {
            (&self.buf[..], &[])
        } else {
            (&self.buf[self.head..], &self.buf[..self.head])
        }
    }

    /// Zero-clone double-ended iterator over all records in chronological order (oldest first).
    pub(crate) fn iter_chronological(&self) -> impl DoubleEndedIterator<Item = &FrameRecord> {
        let (first, second) = self.slices();
        first.iter().chain(second.iter())
    }

    /// Zero-clone double-ended iterator over up to the latest `n` records in chronological order.
    pub(crate) fn iter_last_n(&self, n: usize) -> impl DoubleEndedIterator<Item = &FrameRecord> {
        let (first, second) = self.slices();
        let total = first.len() + second.len();
        let skip = total.saturating_sub(n);
        let (s1, s2) = if skip < first.len() {
            (&first[skip..], second)
        } else {
            (&[][..], &second[skip - first.len()..])
        };
        s1.iter().chain(s2.iter())
    }

    /// Returns all records in strictly chronological order (oldest first).
    pub(crate) fn chronological(&self) -> Vec<FrameRecord> {
        let mut out = Vec::with_capacity(self.buf.len());
        out.extend(self.iter_chronological().cloned());
        out
    }

    /// Returns up to the latest `n` records in chronological order, cloning only those trailing `n`.
    pub(crate) fn last_n(&self, n: usize) -> Vec<FrameRecord> {
        let mut out = Vec::with_capacity(self.buf.len().min(n));
        out.extend(self.iter_last_n(n).cloned());
        out
    }

    pub(crate) fn find(&self, frame_seq: u64) -> Option<&FrameRecord> {
        self.iter_chronological()
            .rev()
            .find(|rec| rec.frame_seq == frame_seq)
    }

    pub(crate) fn attach_gpu_summary(&mut self, frame_seq: u64, summary: GpuSummary) {
        if !self.full {
            for rec in self.buf.iter_mut().rev() {
                if rec.frame_seq == frame_seq {
                    rec.gpu = summary;
                    return;
                }
            }
            return;
        }
        let (older, newer) = self.buf.split_at_mut(self.head);
        for rec in older.iter_mut().rev().chain(newer.iter_mut().rev()) {
            if rec.frame_seq == frame_seq {
                rec.gpu = summary;
                return;
            }
        }
    }
}

/// Completed GPU readback payload for one frame.
#[derive(Debug, Clone)]
pub(crate) struct GpuFrameReadback {
    pub(crate) frame_seq: u64,
    pub(crate) qpc_ns: u64,
    pub(crate) cam_yaw_deg: f32,
    pub(crate) cam_pitch_deg: f32,
    pub(crate) reset_marker: bool,
    pub(crate) shadow_unpacks: u64,
    pub(crate) shadow_restores: u64,
    pub(crate) pre_tiles: Option<Vec<TileStats>>,
    pub(crate) post_tiles: Option<Vec<TileStats>>,
    pub(crate) mask_tiles: Option<Vec<TileStats>>,
}

/// Session-wide aggregate metrics serialized to `session_summary.json`.
#[derive(Debug, Clone, Default)]
pub struct SessionSummary {
    pub frames_watched: u64,
    pub total_anomalies: u64,
    pub counts_by_kind: BTreeMap<String, u64>,
    pub offending_tiles: BTreeMap<(u32, u32), u64>,
    pub offending_shaders: BTreeMap<String, u64>,
    pub settings_timeline: Vec<(u64, Vec<(String, String)>)>,
    pub worst_frame_spikes: Vec<(u64, f32)>,
}

impl SessionSummary {
    pub(crate) fn record_frame(&mut self, rec: &FrameRecord) {
        self.frames_watched = self.frames_watched.saturating_add(1);
        if rec.frame_ms.is_finite()
            && rec.frame_ms > 0.0
            && (self.worst_frame_spikes.len() < 10
                || self
                    .worst_frame_spikes
                    .last()
                    .is_some_and(|&(_, ms)| rec.frame_ms > ms))
        {
            self.worst_frame_spikes.push((rec.frame_seq, rec.frame_ms));
            self.worst_frame_spikes.sort_by(|a, b| b.1.total_cmp(&a.1));
            self.worst_frame_spikes.truncate(10);
        }
        let changed = self
            .settings_timeline
            .last()
            .is_none_or(|(_, prev)| prev != &rec.non_default_settings);
        if changed && self.settings_timeline.len() < 64 {
            self.settings_timeline
                .push((rec.frame_seq, rec.non_default_settings.clone()));
        }
    }

    pub(crate) fn record_anomaly(&mut self, ev: &AnomalyEvent) {
        self.total_anomalies = self.total_anomalies.saturating_add(1);
        *self
            .counts_by_kind
            .entry(ev.kind.as_str().to_owned())
            .or_insert(0) += 1;
        if let Some(xy) = ev.tile_xy {
            *self.offending_tiles.entry(xy).or_insert(0) += 1;
        }
        for (shader, _, _, _) in &ev.culprit_shaders {
            *self.offending_shaders.entry(shader.clone()).or_insert(0) += 1;
        }
    }

    pub(crate) fn to_json(&self) -> String {
        let mut j = JsonWriter::with_capacity(2048);
        j.begin_object();
        j.key_u64("frames_watched", self.frames_watched);
        j.key_u64("total_anomalies", self.total_anomalies);

        j.key_object("anomalies_by_kind");
        for (k, &v) in &self.counts_by_kind {
            j.key_u64(k, v);
        }
        j.end_object();

        let mut top_tiles: Vec<((u32, u32), u64)> =
            self.offending_tiles.iter().map(|(&k, &v)| (k, v)).collect();
        top_tiles.sort_by_key(|a| std::cmp::Reverse(a.1));
        top_tiles.truncate(16);
        j.key_array("top_offending_tiles");
        for ((tx, ty), count) in top_tiles {
            j.begin_object();
            j.key_u64("tx", u64::from(tx));
            j.key_u64("ty", u64::from(ty));
            j.key_u64("hits", count);
            j.end_object();
        }
        j.end_array();

        let mut top_shaders: Vec<(String, u64)> = self
            .offending_shaders
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        top_shaders.sort_by_key(|a| std::cmp::Reverse(a.1));
        top_shaders.truncate(16);
        j.key_array("top_offending_shaders");
        for (shader, count) in top_shaders {
            j.begin_object();
            j.key_str("shader", &shader);
            j.key_u64("hits", count);
            j.end_object();
        }
        j.end_array();

        j.key_array("worst_frame_spikes");
        for &(seq, ms) in &self.worst_frame_spikes {
            j.begin_object();
            j.key_u64("frame_seq", seq);
            j.key_f64("frame_ms", f64::from(ms));
            j.end_object();
        }
        j.end_array();

        j.key_array("settings_timeline");
        for (seq, entries) in &self.settings_timeline {
            j.begin_object();
            j.key_u64("frame_seq", *seq);
            j.key_object("overrides");
            for (k, v) in entries {
                j.key_str(k, v);
            }
            j.end_object();
            j.end_object();
        }
        j.end_array();

        j.end_object();
        j.into_string()
    }
}

// One bit per affected tile, accumulated in the existing pre-upscale scan.
type FlickerTiles = [u64; COLOR_TILE_COUNT.div_ceil(64)];

#[derive(Default)]
struct FlickerStreak<T> {
    frame: u64,
    region: T,
    count: u32,
}

const FLICKER_WINDOW: usize = 3;

#[derive(Default)]
struct FlickerHistory {
    pre_only: [FlickerStreak<FlickerTiles>; FLICKER_WINDOW],
    post: FlickerStreak<(u32, u32)>,
}

impl FlickerHistory {
    fn observe_pre(&mut self, frame: u64, region: FlickerTiles) -> u32 {
        // Read before replacing the oldest slot. A strobe every third frame
        // can share this window with two unrelated flashes.
        let count = self
            .pre_only
            .iter()
            .filter(|prev| {
                (1..=FLICKER_WINDOW as u64).contains(&frame.saturating_sub(prev.frame))
                    && prev
                        .region
                        .iter()
                        .zip(&region)
                        .any(|(old, new)| old & new != 0)
            })
            .max_by_key(|prev| prev.frame)
            .map_or(1, |prev| prev.count.saturating_add(1));
        self.pre_only[frame as usize % FLICKER_WINDOW] = FlickerStreak {
            frame,
            region,
            count,
        };
        count
    }

    fn observe_post(&mut self, frame: u64, region: (u32, u32)) -> u32 {
        let count = if (1..=FLICKER_WINDOW as u64).contains(&frame.saturating_sub(self.post.frame))
            && region.0.abs_diff(self.post.region.0) <= 1
            && region.1.abs_diff(self.post.region.1) <= 1
        {
            self.post.count.saturating_add(1)
        } else {
            1
        };
        self.post = FlickerStreak {
            frame,
            region,
            count,
        };
        count
    }
}

/// Stateful anomaly detection engine consuming CPU `FrameRecord`s and lagged GPU readbacks.
pub(crate) struct DetectorEngine {
    pub(crate) ring: FrameRing,
    pub(crate) summary: SessionSummary,
    gpu_hist: Vec<GpuFrameReadback>,
    last_null_views: u32,
    flicker: FlickerHistory,
}

impl DetectorEngine {
    pub(crate) fn new() -> Self {
        Self {
            ring: FrameRing::new(),
            summary: SessionSummary::default(),
            gpu_hist: Vec::with_capacity(4),
            last_null_views: 0,
            flicker: FlickerHistory::default(),
        }
    }

    /// Ingests one CPU frame record, updates the 120-frame ring and session summary,
    /// and runs CPU-side `OBJECT_POP_OUT` and `DRAW_ERROR` detectors.
    pub(crate) fn ingest_cpu_frame(&mut self, rec: FrameRecord) -> Vec<AnomalyEvent> {
        self.summary.record_frame(&rec);
        self.ring.push(rec);
        let mut events = Vec::new();
        let Some(cur) = self.ring.iter_last_n(1).next() else {
            return events;
        };
        let mut recent_buf = [cur; 6];
        let mut recent_len = 0usize;
        for r in self.ring.iter_last_n(6) {
            recent_buf[recent_len] = r;
            recent_len += 1;
        }
        let recent = &recent_buf[..recent_len];

        // 1. DRAW_ERROR: any dropped draws OR sudden surge in null-clamped descriptor views.
        let null_surge = cur.null_clamped_views.saturating_sub(self.last_null_views) >= 64;
        if cur.draws_dropped > 0 || null_surge {
            let ev = AnomalyEvent {
                kind: AnomalyKind::DrawError,
                frame_seq: cur.frame_seq,
                qpc_ns: cur.qpc_ns,
                stage: "cpu_submit",
                summary: format!(
                    "draws_dropped={} null_clamped_views={} (+{})",
                    cur.draws_dropped,
                    cur.null_clamped_views,
                    cur.null_clamped_views.saturating_sub(self.last_null_views)
                ),
                tile_xy: None,
                tile_bbox: None,
                cluster_tiles: 0,
                delta_metric: cur.draws_dropped as f32,
                pre_delta: 0.0,
                post_delta: 0.0,
                camera_delta_deg: cur.cam_delta_deg.max(cur.warp_delta_deg),
                cam_speed_m_per_f: cur.cam_speed_m_per_f,
                sustained_frames: 1,
                shadow_mask_delta: None,
                nan_pixel_count: 0,
                culprit_shaders: Vec::new(),
                recent_5_frames: self.ring.last_n(5),
            };
            self.summary.record_anomaly(&ev);
            events.push(ev);
        }
        self.last_null_views = cur.null_clamped_views;

        // 2. OBJECT_POP_OUT & DRAW-SPLIT DETECTION: total draws OR a major watched shader
        //    bucket drops >25% for 1-3 frames and snaps back (including severe draw-split
        //    collapse -> double-draw recovery like `316 -> 17,104`, even across >250ms hitches!).
        if recent.len() >= 3 && !cur.reset_marker {
            let max_gap = (recent.len() - 2).min(3);
            'pop: for gap in 1..=max_gap {
                let before_idx = recent.len() - 1 - gap - 1;
                let before = &recent[before_idx];
                let during_slice = &recent[before_idx + 1..recent.len() - 1];
                if before.reset_marker || during_slice.iter().any(|f| f.reset_marker) {
                    continue;
                }
                let mut culprits: Vec<(String, u32, u32, u32)> = Vec::new();
                let mut worst_drop_frac = 0.0f32;
                let mut is_draw_split_double = false;

                // Only run draw/shader pop-out detection on active 3D world frames
                // (loading screens and 2D menus naturally fluctuate between 4 and 90 draws).
                if before.draws_total < MIN_3D_SCENE_DRAWS || cur.draws_total < MIN_3D_SCENE_DRAWS {
                    continue;
                }

                // Check total draw count dip: ALL frames in `during_slice` must be
                // depressed so a single 1-3f dip fires ONCE on the exact recovery frame.
                // Reject minor zero-sum pipelined worker boundary shifts (<45% drop) while
                // ALWAYS catching severe draw-split collapses (`316 -> 17,104`).
                let baseline_draws = before.draws_total.min(cur.draws_total);
                let max_during = during_slice
                    .iter()
                    .map(|f| f.draws_total)
                    .max()
                    .unwrap_or(baseline_draws);
                let drop_frac = 1.0 - (max_during as f32 / baseline_draws.max(1) as f32);
                let double_recovery =
                    cur.draws_total as f32 >= before.draws_total as f32 * 1.45 && drop_frac > 0.45;
                if cur.draws_total as f32 >= before.draws_total as f32 * 0.85 || double_recovery {
                    let boundary_conserved = gap == 1
                        && drop_frac < 0.45
                        && (before.draws_total.saturating_add(max_during) as f32)
                            >= (cur.draws_total as f32 * 1.85);
                    if !boundary_conserved && drop_frac > 0.25 {
                        worst_drop_frac = worst_drop_frac.max(drop_frac);
                        is_draw_split_double = double_recovery;
                        culprits.push((
                            String::from("draws_total"),
                            before.draws_total,
                            max_during,
                            cur.draws_total,
                        ));
                    }
                }

                // Check each of the 11 watched shader buckets.
                for (b_idx, &prefix) in WATCHED_SHADER_PREFIXES.iter().enumerate() {
                    let b_cnt = before.watched_shaders[b_idx];
                    let a_cnt = cur.watched_shaders[b_idx];
                    if b_cnt >= 4 && a_cnt as f32 >= b_cnt as f32 * 0.85 {
                        let max_d = during_slice
                            .iter()
                            .map(|f| f.watched_shaders[b_idx])
                            .max()
                            .unwrap_or(b_cnt);
                        let drop_frac = 1.0 - (max_d as f32 / b_cnt as f32);
                        if drop_frac > 0.25 {
                            worst_drop_frac = worst_drop_frac.max(drop_frac);
                            culprits.push((prefix.to_owned(), b_cnt, max_d, a_cnt));
                        }
                    }
                }

                if !culprits.is_empty() {
                    let names: Vec<&str> = culprits.iter().map(|(s, _, _, _)| s.as_str()).collect();
                    let stage = if is_draw_split_double {
                        "cpu_draw_split"
                    } else {
                        "cpu_draws"
                    };
                    let summary = if is_draw_split_double {
                        format!(
                            "draw-split collapse -> double-draw recovery ({} -> {} -> {}, -{:.0}%): {}",
                            before.draws_total,
                            max_during,
                            cur.draws_total,
                            worst_drop_frac * 100.0,
                            names.join(",")
                        )
                    } else {
                        format!(
                            "1-{}f draw/shader dip -{:.0}% recovered: {}",
                            gap,
                            worst_drop_frac * 100.0,
                            names.join(",")
                        )
                    };
                    let ev = AnomalyEvent {
                        kind: AnomalyKind::ObjectPopOut,
                        frame_seq: cur.frame_seq,
                        qpc_ns: cur.qpc_ns,
                        stage,
                        summary,
                        tile_xy: None,
                        tile_bbox: None,
                        cluster_tiles: culprits.len() as u32,
                        delta_metric: worst_drop_frac,
                        pre_delta: worst_drop_frac,
                        post_delta: worst_drop_frac,
                        camera_delta_deg: cur.cam_delta_deg.max(cur.warp_delta_deg),
                        cam_speed_m_per_f: cur.cam_speed_m_per_f,
                        sustained_frames: gap as u32,
                        shadow_mask_delta: None,
                        nan_pixel_count: 0,
                        culprit_shaders: culprits,
                        recent_5_frames: self.ring.last_n(5),
                    };
                    self.summary.record_anomaly(&ev);
                    events.push(ev);
                    break 'pop;
                }
            }
        }

        events
    }

    fn is_steady_3d_scene(&self, rb: &GpuFrameReadback) -> bool {
        if rb.pre_tiles.is_none() || rb.reset_marker {
            return false;
        }
        // Keep loading screens and 2D menus gated strictly by 3D draw count without
        // imposing a `250 ms` ceiling that would blind Sentinel to severe gameplay hitches!
        match self.ring.find(rb.frame_seq) {
            Some(rec) => rec.draws_total >= MIN_3D_SCENE_DRAWS && !rec.reset_marker,
            None => true,
        }
    }

    fn frame_cam_delta_deg(&self, frame_seq: u64) -> f32 {
        self.ring
            .find(frame_seq)
            .map_or(0.0, |rec| rec.cam_delta_deg.max(rec.warp_delta_deg))
    }

    fn frame_cam_speed(&self, frame_seq: u64) -> f32 {
        self.ring
            .find(frame_seq)
            .map_or(0.0, |rec| rec.cam_speed_m_per_f)
    }

    /// Evaluates one completed lagged GPU tile readback against the preceding 2 GPU frames.
    pub(crate) fn evaluate_gpu_frame(&mut self, cur: GpuFrameReadback) -> Vec<AnomalyEvent> {
        let gpu_sum = summarize_gpu(&cur);
        self.ring.attach_gpu_summary(cur.frame_seq, gpu_sum);

        let mut events = Vec::new();

        // 1. NAN_INF_POISON: any NaN/Inf texel in pre-upscale OR post-upscale world surface.
        if let Some(ev) = detect_nan_inf(&cur, &self.ring) {
            self.summary.record_anomaly(&ev);
            events.push(ev);
        }

        let cur_3d = self.is_steady_3d_scene(&cur);

        if let Some(prev) = self.gpu_hist.last() {
            let prev_3d = self.is_steady_3d_scene(prev);
            let step_cam_deg =
                camera_step_deg(prev, &cur).max(self.frame_cam_delta_deg(cur.frame_seq));
            let step_speed = self.frame_cam_speed(cur.frame_seq);
            let is_cut = cur.reset_marker
                || prev.reset_marker
                || step_cam_deg > 12.0
                || step_speed > TELEPORT_POS_DELTA_M
                || !cur_3d
                || !prev_3d;

            // 2. EXPOSURE_FLASH: sudden clipped-white surge >25% or mean luma >2.2x in 1-2 frames.
            if !is_cut
                && let Some(ev) =
                    detect_exposure_flash(prev, &cur, step_cam_deg, step_speed, &self.ring)
            {
                self.summary.record_anomaly(&ev);
                events.push(ev);
            }

            // 3. SHADOW_MASK_DROP: >20% coverage or mean drop in local_shadow_mask without cut/reset.
            if !is_cut
                && let Some(ev) =
                    detect_shadow_mask_drop(prev, &cur, step_cam_deg, step_speed, &self.ring)
            {
                self.summary.record_anomaly(&ev);
                events.push(ev);
            }
        }

        // 4. LIGHT_FLICKER: 3-frame V-shape or Lambda-shape tile luminance strobe,
        //    camera-pan, driving-speed, 3D-scene, and Sentinel-v2 cluster/sustained gated so
        //    menus, loading fades, fast panning, and 1-2 tile highway specular glints do
        //    not false-positive.
        if cur_3d && self.gpu_hist.len() >= 2 {
            let f0 = &self.gpu_hist[self.gpu_hist.len() - 2];
            let f1 = &self.gpu_hist[self.gpu_hist.len() - 1];
            let all_3d = self.is_steady_3d_scene(f0) && self.is_steady_3d_scene(f1);
            let pan01 = camera_step_deg(f0, f1).max(self.frame_cam_delta_deg(f1.frame_seq));
            let pan12 = camera_step_deg(f1, &cur).max(self.frame_cam_delta_deg(cur.frame_seq));
            let max_pan_deg = pan01.max(pan12);
            let max_speed_m_per_f = self
                .frame_cam_speed(f0.frame_seq)
                .max(self.frame_cam_speed(f1.frame_seq))
                .max(self.frame_cam_speed(cur.frame_seq));
            let any_reset = f0.reset_marker || f1.reset_marker || cur.reset_marker;
            if all_3d
                && !any_reset
                && max_pan_deg <= 1.5
                && max_speed_m_per_f <= TELEPORT_POS_DELTA_M
                && let Some(ev) = detect_light_flicker(
                    f0,
                    f1,
                    &cur,
                    max_pan_deg,
                    max_speed_m_per_f,
                    &mut self.flicker,
                    &self.ring,
                )
            {
                self.summary.record_anomaly(&ev);
                events.push(ev);
            }
        }

        if self.gpu_hist.len() >= 3 {
            self.gpu_hist.remove(0);
        }
        self.gpu_hist.push(cur);

        events
    }
}

fn camera_step_deg(a: &GpuFrameReadback, b: &GpuFrameReadback) -> f32 {
    let dy = b.cam_yaw_deg - a.cam_yaw_deg;
    let dp = b.cam_pitch_deg - a.cam_pitch_deg;
    let d = dy.hypot(dp);
    if d.is_finite() { d } else { 0.0 }
}

fn summarize_gpu(rb: &GpuFrameReadback) -> GpuSummary {
    let mut s = GpuSummary {
        has_pre: rb.pre_tiles.is_some(),
        has_post: rb.post_tiles.is_some(),
        has_mask: rb.mask_tiles.is_some(),
        ..GpuSummary::default()
    };
    if let Some(tiles) = &rb.pre_tiles
        && !tiles.is_empty()
    {
        let mut luma = 0.0f64;
        for t in tiles {
            luma += f64::from(t.mean_luma);
            s.nan_inf_pixels = s.nan_inf_pixels.saturating_add(t.nan_inf_count);
        }
        s.pre_mean_luma = (luma / tiles.len() as f64) as f32;
    }
    if let Some(tiles) = &rb.post_tiles
        && !tiles.is_empty()
    {
        let mut luma = 0.0f64;
        let mut white = 0.0f64;
        let mut lower_white = 0.0f64;
        let mut lower_n = 0usize;
        for (idx, t) in tiles.iter().enumerate() {
            luma += f64::from(t.mean_luma);
            white += f64::from(t.clipped_white_frac);
            s.nan_inf_pixels = s.nan_inf_pixels.saturating_add(t.nan_inf_count);
            let ty = idx / COLOR_TILES_X;
            if ty >= COLOR_TILES_Y / 2 {
                lower_white += f64::from(t.clipped_white_frac);
                lower_n += 1;
            }
        }
        s.post_mean_luma = (luma / tiles.len() as f64) as f32;
        s.post_clipped_white_frac = (white / tiles.len() as f64) as f32;
        if lower_n > 0 {
            s.post_lower_half_white_frac = (lower_white / lower_n as f64) as f32;
        }
    }
    if let Some(tiles) = &rb.mask_tiles
        && !tiles.is_empty()
    {
        let mut mv = 0.0f64;
        let mut nz = 0.0f64;
        for t in tiles {
            mv += f64::from(t.mean_luma);
            nz += f64::from(t.clipped_white_frac);
        }
        s.mask_mean_val = (mv / tiles.len() as f64) as f32;
        s.mask_nonzero_frac = (nz / tiles.len() as f64) as f32;
    }
    s
}

fn detect_nan_inf(cur: &GpuFrameReadback, ring: &FrameRing) -> Option<AnomalyEvent> {
    let scan = |tiles: &[TileStats]| -> (u32, u32, Option<[u32; 4]>, Option<(u32, u32)>) {
        let mut pixels = 0u32;
        let mut bad_tiles = 0u32;
        let mut min_x = u32::MAX;
        let mut min_y = u32::MAX;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        let mut peak = (0u32, 0u32, 0u32);
        for (idx, t) in tiles.iter().enumerate() {
            if t.nan_inf_count > 0 {
                let tx = (idx % COLOR_TILES_X) as u32;
                let ty = (idx / COLOR_TILES_X) as u32;
                pixels = pixels.saturating_add(t.nan_inf_count);
                bad_tiles += 1;
                min_x = min_x.min(tx);
                min_y = min_y.min(ty);
                max_x = max_x.max(tx);
                max_y = max_y.max(ty);
                if t.nan_inf_count > peak.2 {
                    peak = (tx, ty, t.nan_inf_count);
                }
            }
        }
        if bad_tiles == 0 {
            (0, 0, None, None)
        } else {
            (
                pixels,
                bad_tiles,
                Some([min_x, min_y, max_x, max_y]),
                Some((peak.0, peak.1)),
            )
        }
    };

    let pre = cur
        .pre_tiles
        .as_deref()
        .map(scan)
        .unwrap_or((0, 0, None, None));
    let post = cur
        .post_tiles
        .as_deref()
        .map(scan)
        .unwrap_or((0, 0, None, None));
    if pre.0 == 0 && post.0 == 0 {
        return None;
    }
    let stage = match (pre.0 > 0, post.0 > 0) {
        (true, true) => "both",
        (true, false) => "pre_upscale",
        (false, true) => "post_upscale",
        (false, false) => return None,
    };
    let (pixels, bad_tiles, bbox, peak_xy) = if pre.0 >= post.0 { pre } else { post };
    Some(AnomalyEvent {
        kind: AnomalyKind::NanInfPoison,
        frame_seq: cur.frame_seq,
        qpc_ns: cur.qpc_ns,
        stage,
        summary: format!(
            "NaN/Inf pixels detected in {stage}: {pixels} px across {bad_tiles} tile(s)"
        ),
        tile_xy: peak_xy,
        tile_bbox: bbox,
        cluster_tiles: bad_tiles,
        delta_metric: pixels as f32,
        pre_delta: if pre.0 > 0 { 1.0 } else { 0.0 },
        post_delta: if post.0 > 0 { 1.0 } else { 0.0 },
        camera_delta_deg: 0.0,
        cam_speed_m_per_f: 0.0,
        sustained_frames: 1,
        shadow_mask_delta: None,
        nan_pixel_count: pixels,
        culprit_shaders: Vec::new(),
        recent_5_frames: ring.last_n(5),
    })
}

/// Perceptual Reinhard compression `L / (1 + L)` mapping unbounded linear-HDR radiance
/// into display-like `[0, 1)` perceptual luminance so bright sunlit specular water ripples
/// (`10 -> 33 -> 10`) do not look like huge strobes while real light/shadow toggles
/// (`0.05 <-> 0.80`) retain strong perceptual contrast.
#[inline]
fn reinhard_luma(luma: f32) -> f32 {
    let clamped = luma.max(0.0);
    clamped / (1.0 + clamped)
}

fn scan_flicker_grid(
    g0: &[TileStats],
    g1: &[TileStats],
    g2: &[TileStats],
    is_linear_hdr: bool,
    mut affected: Option<&mut FlickerTiles>,
) -> Option<(u32, (u32, u32), f32, &'static str)> {
    if g0.len() != COLOR_TILE_COUNT || g1.len() != COLOR_TILE_COUNT || g2.len() != COLOR_TILE_COUNT
    {
        return None;
    }
    let mut hits = 0u32;
    let mut best_delta = 0.0f32;
    let mut best_xy = (0u32, 0u32);
    let mut best_polarity = "spike_lambda";
    for idx in 0..COLOR_TILE_COUNT {
        let r0 = g0[idx].mean_luma;
        let r1 = g1[idx].mean_luma;
        let r2 = g2[idx].mean_luma;
        if !r0.is_finite() || !r1.is_finite() || !r2.is_finite() {
            continue;
        }
        let (l0, l1, l2) = if is_linear_hdr {
            (reinhard_luma(r0), reinhard_luma(r1), reinhard_luma(r2))
        } else {
            (r0, r1, r2)
        };
        let baseline = l0.max(l2);
        let thresh = (0.35 * baseline).max(0.08);
        let endpoints_close = (l0 - l2).abs() <= thresh * 0.65;
        if !endpoints_close {
            continue;
        }
        // Lambda-shape spike (L[t-1] jumps UP then snaps back).
        let up_d = (l1 - l0).min(l1 - l2);
        // V-shape drop (L[t-1] drops DOWN then snaps back).
        let dn_d = (l0 - l1).min(l2 - l1);
        let (delta, polarity) = if up_d > thresh {
            (up_d, "spike_lambda")
        } else if dn_d > thresh {
            (dn_d, "drop_v")
        } else {
            continue;
        };
        if let Some(bits) = affected.as_mut() {
            bits[idx / 64] |= 1u64 << (idx % 64);
        }
        hits += 1;
        if delta > best_delta {
            best_delta = delta;
            best_xy = ((idx % COLOR_TILES_X) as u32, (idx / COLOR_TILES_X) as u32);
            best_polarity = polarity;
        }
    }
    (hits > 0).then_some((hits, best_xy, best_delta, best_polarity))
}

fn detect_light_flicker(
    f0: &GpuFrameReadback,
    f1: &GpuFrameReadback,
    f2: &GpuFrameReadback,
    max_pan_deg: f32,
    max_speed_m_per_f: f32,
    history: &mut FlickerHistory,
    ring: &FrameRing,
) -> Option<AnomalyEvent> {
    let mut pre_tiles = FlickerTiles::default();
    let pre_hit = match (&f0.pre_tiles, &f1.pre_tiles, &f2.pre_tiles) {
        (Some(a), Some(b), Some(c)) => scan_flicker_grid(a, b, c, true, Some(&mut pre_tiles)),
        _ => None,
    };
    let post_hit = match (&f0.post_tiles, &f1.post_tiles, &f2.post_tiles) {
        (Some(a), Some(b), Some(c)) => scan_flicker_grid(a, b, c, false, None),
        _ => None,
    };

    // Correlate with local_shadow_mask delta on f1 vs endpoints when available.
    let shadow_delta = match (&f0.mask_tiles, &f1.mask_tiles, &f2.mask_tiles) {
        (Some(m0), Some(m1), Some(m2))
            if m0.len() == MASK_TILE_COUNT
                && m1.len() == MASK_TILE_COUNT
                && m2.len() == MASK_TILE_COUNT =>
        {
            let avg = |m: &[TileStats]| -> f32 {
                m.iter().map(|t| t.mean_luma).sum::<f32>() / m.len() as f32
            };
            let base = (avg(m0) + avg(m2)) * 0.5;
            Some(avg(m1) - base)
        }
        _ => None,
    };

    let shadow_correlated = shadow_delta.is_some_and(|d| d.abs() >= 0.05);
    let pre_delta = pre_hit.map_or(0.0, |p| p.2);
    let post_delta = post_hit.map_or(0.0, |q| q.2);

    // Keep the two histories independent. A passing lamp seen only before
    // upscaling must never corroborate a later display-space glint.
    let mut sustained_frames =
        post_hit.map_or(1, |(_, xy, _, _)| history.observe_post(f1.frame_seq, xy));
    let fast_driving = max_speed_m_per_f >= FAST_DRIVE_SPEED_M_PER_FRAME;
    let (stage, (cluster, xy, delta, polarity)) = match (pre_hit, post_hit) {
        (Some(p), Some(q)) => {
            let max_cluster = p.0.max(q.0);
            if fast_driving && max_cluster < 3 && !shadow_correlated && sustained_frames < 2 {
                return None;
            }
            ("both", if p.2 >= q.2 { p } else { q })
        }
        (Some(p), None) if p.0 >= 3 || shadow_correlated => {
            // The grid scan counts hits across the frame, not connected components.
            // A moving lamp can span several tiles for just one frame.
            if fast_driving && !shadow_correlated && p.0 <= MAX_PASSING_LAMP_TILES {
                // The brightest tile can move from one end of a strobe to the other.
                sustained_frames = history.observe_pre(f1.frame_seq, pre_tiles);
                if sustained_frames < 2 {
                    return None;
                }
            }
            ("pre_upscale", p)
        }
        (Some(_), None) => return None,
        (None, Some(q)) if q.0 >= 3 || shadow_correlated || sustained_frames >= 2 => {
            ("post_upscale", q)
        }
        (None, Some(_)) => return None,
        (None, None) => return None,
    };

    Some(AnomalyEvent {
        kind: AnomalyKind::LightFlicker,
        frame_seq: f1.frame_seq,
        qpc_ns: f1.qpc_ns,
        stage,
        summary: format!(
            "3-frame {polarity} strobe in {stage} at tile ({},{}) cluster={cluster} dL={delta:.3} pre_tiles={} post_tiles={}",
            xy.0,
            xy.1,
            pre_hit.map_or(0, |p| p.0),
            post_hit.map_or(0, |q| q.0)
        ),
        tile_xy: Some(xy),
        tile_bbox: None,
        cluster_tiles: cluster,
        delta_metric: delta,
        pre_delta,
        post_delta,
        camera_delta_deg: max_pan_deg,
        cam_speed_m_per_f: max_speed_m_per_f,
        sustained_frames,
        shadow_mask_delta: shadow_delta,
        nan_pixel_count: 0,
        culprit_shaders: Vec::new(),
        recent_5_frames: ring.last_n(5),
    })
}

fn detect_exposure_flash(
    prev: &GpuFrameReadback,
    cur: &GpuFrameReadback,
    step_cam_deg: f32,
    step_speed_m_per_f: f32,
    ring: &FrameRing,
) -> Option<AnomalyEvent> {
    let check_surface = |stage: &'static str,
                         is_linear_hdr: bool,
                         p: &[TileStats],
                         c: &[TileStats]|
     -> Option<(&'static str, f32, &'static str)> {
        if p.len() != COLOR_TILE_COUNT || c.len() != COLOR_TILE_COUNT {
            return None;
        }
        let stats = |g: &[TileStats]| -> (f32, f32, f32) {
            let mut luma = 0.0f32;
            let mut white = 0.0f32;
            let mut lower_white = 0.0f32;
            let mut lower_n = 0u32;
            for (i, t) in g.iter().enumerate() {
                luma += t.mean_luma;
                white += t.clipped_white_frac;
                if i / COLOR_TILES_X >= COLOR_TILES_Y / 2 {
                    lower_white += t.clipped_white_frac;
                    lower_n += 1;
                }
            }
            let n = g.len() as f32;
            (luma / n, white / n, lower_white / lower_n.max(1) as f32)
        };
        let (p_luma, p_w, p_lw) = stats(p);
        let (c_luma, c_w, c_lw) = stats(c);
        if is_linear_hdr {
            // Linear HDR scene radiance exceeds 1.0 naturally on sunlit sky/surfaces; detect
            // genuine exposure explosions via perceptual Reinhard mean-luma surge.
            let p_perc = reinhard_luma(p_luma);
            let c_perc = reinhard_luma(c_luma);
            let perc_ratio = if p_perc > 0.05 { c_perc / p_perc } else { 0.0 };
            let raw_ratio = if p_luma > 0.05 { c_luma / p_luma } else { 0.0 };
            if perc_ratio > 2.2 && c_perc > 0.15 && raw_ratio > 3.0 {
                return Some((stage, raw_ratio, "mean_luma_spike"));
            }
            return None;
        }
        let full_w_jump = c_w - p_w;
        let lower_w_jump = c_lw - p_lw;
        let luma_ratio = if p_luma > 0.05 { c_luma / p_luma } else { 0.0 };
        if full_w_jump > 0.25 {
            Some((stage, full_w_jump, "full_frame_white_surge"))
        } else if lower_w_jump > 0.25 {
            Some((stage, lower_w_jump, "lower_half_road_white_surge"))
        } else if luma_ratio > 2.2 && c_luma > 0.15 {
            Some((stage, luma_ratio, "mean_luma_spike"))
        } else {
            None
        }
    };

    let post_hit = match (&prev.post_tiles, &cur.post_tiles) {
        (Some(p), Some(c)) => check_surface("post_upscale", false, p, c),
        _ => None,
    };
    let pre_hit = match (&prev.pre_tiles, &cur.pre_tiles) {
        (Some(p), Some(c)) => check_surface("pre_upscale", true, p, c),
        _ => None,
    };
    let (stage, metric, reason) = match (pre_hit, post_hit) {
        (Some((_, m1, r1)), Some((_, m2, r2))) => {
            if m1 >= m2 {
                ("both", m1, r1)
            } else {
                ("both", m2, r2)
            }
        }
        (Some(hit), None) => hit,
        (None, Some(hit)) => hit,
        (None, None) => return None,
    };
    let pre_d = pre_hit.map_or(0.0, |h| h.1);
    let post_d = post_hit.map_or(0.0, |h| h.1);
    Some(AnomalyEvent {
        kind: AnomalyKind::ExposureFlash,
        frame_seq: cur.frame_seq,
        qpc_ns: cur.qpc_ns,
        stage,
        summary: format!("exposure flash ({reason}) in {stage}: metric={metric:.3}"),
        tile_xy: None,
        tile_bbox: None,
        cluster_tiles: COLOR_TILE_COUNT as u32,
        delta_metric: metric,
        pre_delta: pre_d,
        post_delta: post_d,
        camera_delta_deg: step_cam_deg,
        cam_speed_m_per_f: step_speed_m_per_f,
        sustained_frames: 1,
        shadow_mask_delta: None,
        nan_pixel_count: 0,
        culprit_shaders: Vec::new(),
        recent_5_frames: ring.last_n(5),
    })
}

fn detect_shadow_mask_drop(
    prev: &GpuFrameReadback,
    cur: &GpuFrameReadback,
    step_cam_deg: f32,
    step_speed_m_per_f: f32,
    ring: &FrameRing,
) -> Option<AnomalyEvent> {
    let (p, c) = match (&prev.mask_tiles, &cur.mask_tiles) {
        (Some(a), Some(b)) if a.len() == MASK_TILE_COUNT && b.len() == MASK_TILE_COUNT => (a, b),
        _ => return None,
    };
    let stats = |g: &[TileStats]| -> (f32, f32) {
        let mut mean = 0.0f32;
        let mut cov = 0.0f32;
        for t in g {
            mean += t.mean_luma;
            cov += t.clipped_white_frac; // nonzero_frac
        }
        let n = g.len() as f32;
        (mean / n, cov / n)
    };
    let (p_mean, p_cov) = stats(p);
    let (c_mean, c_cov) = stats(c);
    let cov_drop = p_cov - c_cov;
    let mean_drop = p_mean - c_mean;
    if (p_cov >= 0.25 && cov_drop > 0.20) || (p_mean >= 0.20 && mean_drop > 0.20) {
        let worst = cov_drop.max(mean_drop);
        return Some(AnomalyEvent {
            kind: AnomalyKind::ShadowMaskDrop,
            frame_seq: cur.frame_seq,
            qpc_ns: cur.qpc_ns,
            stage: "local_shadow_mask",
            summary: format!(
                "local_shadow_mask drop cov={p_cov:.2}->{c_cov:.2} mean={p_mean:.2}->{c_mean:.2} \
                 (unpacks={} restores={})",
                cur.shadow_unpacks, cur.shadow_restores
            ),
            tile_xy: None,
            tile_bbox: None,
            cluster_tiles: MASK_TILE_COUNT as u32,
            delta_metric: worst,
            pre_delta: worst,
            post_delta: 0.0,
            camera_delta_deg: step_cam_deg,
            cam_speed_m_per_f: step_speed_m_per_f,
            sustained_frames: 1,
            shadow_mask_delta: Some(-worst),
            nan_pixel_count: 0,
            culprit_shaders: Vec::new(),
            recent_5_frames: ring.last_n(5),
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAMP: usize = 7 * COLOR_TILES_X + 12;

    // Feed both rings so the detector looks up motion on the actual readback frame.
    fn sample(
        engine: &mut DetectorEngine,
        seq: u64,
        speed: f32,
        pre: std::ops::Range<usize>,
        post: Option<std::ops::Range<usize>>,
        shadow: f32,
    ) -> Vec<AnomalyEvent> {
        let frame = prepare_frame(engine, seq, speed, pre, post, shadow);
        engine.evaluate_gpu_frame(frame)
    }

    fn prepare_frame(
        engine: &mut DetectorEngine,
        seq: u64,
        speed: f32,
        pre: std::ops::Range<usize>,
        post: Option<std::ops::Range<usize>>,
        shadow: f32,
    ) -> GpuFrameReadback {
        let tiles = |bright: std::ops::Range<usize>| {
            let mut grid = vec![
                TileStats {
                    mean_luma: 0.2,
                    ..Default::default()
                };
                COLOR_TILE_COUNT
            ];
            for tile in &mut grid[bright] {
                tile.mean_luma = 0.6;
            }
            grid
        };
        let _ = engine.ingest_cpu_frame(FrameRecord {
            frame_seq: seq,
            draws_total: 8400,
            cam_speed_m_per_f: speed,
            ..Default::default()
        });
        GpuFrameReadback {
            frame_seq: seq,
            qpc_ns: seq * 16_000_000,
            cam_yaw_deg: 0.0,
            cam_pitch_deg: 0.0,
            reset_marker: false,
            shadow_unpacks: 0,
            shadow_restores: 0,
            pre_tiles: Some(tiles(pre)),
            post_tiles: post.map(tiles),
            mask_tiles: Some(vec![
                TileStats {
                    mean_luma: shadow,
                    ..Default::default()
                };
                MASK_TILE_COUNT
            ]),
        }
    }

    #[test]
    fn fast_drive_pre_only_lamps_do_not_emit_or_promote_distant_or_stale_hits() {
        for has_post in [true, false] {
            let mut engine = DetectorEngine::new();
            for seq in 1..=10 {
                let pre = match seq {
                    2 => LAMP..LAMP + 3,
                    4 => 8..12,
                    9 => 8..17,
                    _ => 0..0,
                };
                let events = sample(&mut engine, seq, 0.65, pre, has_post.then_some(0..0), 0.7);
                assert!(
                    events.is_empty(),
                    "frame {seq}, post present {has_post}: {events:?}"
                );
            }
            assert_eq!(engine.summary.total_anomalies, 0);
            assert_eq!(engine.summary.frames_watched, 10);
        }
    }

    #[test]
    fn fast_drive_repeated_pre_only_strobe_fires_on_second_reversal() {
        let mut engine = DetectorEngine::new();
        for seq in 1..=4 {
            let pre = if seq % 2 == 0 { LAMP..LAMP + 4 } else { 0..0 };
            let events = sample(&mut engine, seq, 0.25, pre, Some(0..0), 0.7);
            if seq < 4 {
                assert!(events.is_empty(), "{events:?}");
            } else {
                assert_eq!(events.len(), 1);
                let ev = &events[0];
                assert_eq!(ev.kind, AnomalyKind::LightFlicker);
                assert_eq!(
                    (ev.stage, ev.frame_seq, ev.sustained_frames),
                    ("pre_upscale", 3, 2)
                );
                assert_eq!(ev.cluster_tiles, 4);
                assert!(ev.pre_delta > 0.0 && ev.post_delta == 0.0);
            }
        }
    }

    #[test]
    fn repeated_pre_strobe_survives_alternating_peaks_across_the_same_tiles() {
        let mut engine = DetectorEngine::new();
        for seq in 1..=9 {
            let peak = match seq {
                2 | 8 => Some(LAMP),
                5 => Some(LAMP + 2),
                _ => None,
            };
            let pre = if peak.is_some() { LAMP..LAMP + 3 } else { 0..0 };
            let mut frame = prepare_frame(&mut engine, seq, 0.65, pre, Some(0..0), 0.7);
            if let Some(idx) = peak {
                frame.pre_tiles.as_mut().unwrap()[idx].mean_luma = 0.9;
            }
            let events = engine.evaluate_gpu_frame(frame);
            if seq == 6 || seq == 9 {
                assert_eq!(events.len(), 1, "lost recurring flash at frame {seq}");
                let ev = &events[0];
                assert_eq!(ev.kind, AnomalyKind::LightFlicker);
                assert_eq!(
                    (ev.stage, ev.frame_seq, ev.cluster_tiles),
                    ("pre_upscale", seq - 1, 3)
                );
                assert_eq!(ev.sustained_frames, if seq == 6 { 2 } else { 3 });
                assert_eq!(ev.tile_xy, Some(if seq == 6 { (14, 7) } else { (12, 7) }));
            } else {
                assert!(events.is_empty(), "unexpected alert at frame {seq}");
            }
        }
    }

    #[test]
    fn adjacent_disjoint_rows_do_not_confirm_but_a_shared_tile_does() {
        let mut engine = DetectorEngine::new();
        for seq in 1..=9 {
            let pre = match seq {
                2 => 29..32,
                5 => 61..64,
                8 => 59..62,
                _ => 0..0,
            };
            let events = sample(&mut engine, seq, 0.65, pre, None, 0.7);
            if seq < 9 {
                assert!(events.is_empty(), "unrelated row promoted at frame {seq}");
            } else {
                assert_eq!(events.len(), 1);
                assert_eq!((events[0].frame_seq, events[0].sustained_frames), (8, 2));
            }
        }
    }

    #[test]
    fn interleaved_pre_strobes_keep_independent_three_frame_histories() {
        let mut engine = DetectorEngine::new();
        let other = LAMP + 4 * COLOR_TILES_X;
        for seq in 1..=10 {
            let pre = match seq {
                2 | 5 | 8 => LAMP..LAMP + 3,
                3 | 6 | 9 => other..other + 3,
                _ => 0..0,
            };
            let events = sample(&mut engine, seq, 0.65, pre, Some(0..0), 0.7);
            let expected = match seq {
                6 => (5, (12, 7), 2),
                7 => (6, (12, 11), 2),
                9 => (8, (12, 7), 3),
                10 => (9, (12, 11), 3),
                _ => {
                    assert!(events.is_empty(), "premature alert at {seq}");
                    continue;
                }
            };
            assert_eq!(events.len(), 1, "lost interleaved strobe at {seq}");
            let ev = &events[0];
            assert_eq!(
                (ev.kind, ev.stage),
                (AnomalyKind::LightFlicker, "pre_upscale")
            );
            assert_eq!(
                (ev.frame_seq, ev.tile_xy.unwrap(), ev.sustained_frames),
                expected
            );
        }
    }

    #[test]
    fn global_shadow_stationary_and_display_strobes_still_fire_immediately() {
        for (speed, pre_count, post_count, shadow, stage) in [
            (0.65, COLOR_TILE_COUNT, 0, 0.7, "pre_upscale"),
            (0.65, 10, 0, 0.7, "pre_upscale"),
            (0.65, 1, 0, 0.6, "pre_upscale"),
            (0.0, 3, 0, 0.7, "pre_upscale"),
            (0.24, 3, 0, 0.7, "pre_upscale"),
            (0.65, 0, 3, 0.7, "post_upscale"),
            (0.65, 3, 3, 0.7, "both"),
        ] {
            let mut engine = DetectorEngine::new();
            sample(&mut engine, 1, speed, 0..0, Some(0..0), 0.7);
            sample(
                &mut engine,
                2,
                speed,
                0..pre_count,
                Some(0..post_count),
                shadow,
            );
            let events = sample(&mut engine, 3, speed, 0..0, Some(0..0), 0.7);
            assert_eq!(events.len(), 1, "{stage} at {speed}: {events:?}");
            let ev = &events[0];
            assert_eq!(ev.kind, AnomalyKind::LightFlicker);
            assert_eq!((ev.stage, ev.frame_seq, ev.sustained_frames), (stage, 2, 1));
        }
    }

    #[test]
    fn pre_only_candidate_cannot_confirm_a_post_glint() {
        let mut engine = DetectorEngine::new();
        for seq in 1..=5 {
            let pre = if seq == 2 { LAMP..LAMP + 4 } else { 0..0 };
            let post = if seq == 4 { LAMP..LAMP + 1 } else { 0..0 };
            let events = sample(&mut engine, seq, 0.65, pre, Some(post), 0.7);
            assert!(events.is_empty(), "{events:?}");
        }
    }

    #[test]
    fn both_reports_distinguish_post_persistence_from_a_larger_pre_cluster() {
        // Either case can produce a one-tile peak on the stronger (post) grid.
        for (pre_count, repeated, expected_streak) in [(1, true, 2), (3, false, 1)] {
            let mut engine = DetectorEngine::new();
            for seq in 1..=6 {
                let pre = if seq == 5 {
                    LAMP..LAMP + pre_count
                } else {
                    0..0
                };
                let post = if seq == 5 || (seq == 2 && repeated) {
                    LAMP..LAMP + 1
                } else {
                    0..0
                };
                let events = sample(&mut engine, seq, 0.35, pre, Some(post), 0.7);
                if seq < 6 {
                    assert!(events.is_empty());
                    continue;
                }
                assert_eq!(events.len(), 1);
                let ev = &events[0];
                assert_eq!((ev.stage, ev.frame_seq, ev.cluster_tiles), ("both", 5, 1));
                assert_eq!(ev.sustained_frames, expected_streak);
                let json = ev.to_jsonl();
                assert!(json.contains(&format!(r#""sustained_frames":{expected_streak}"#)));
                assert!(json.contains(&format!("pre_tiles={pre_count} post_tiles=1")));
            }
        }
    }
}
