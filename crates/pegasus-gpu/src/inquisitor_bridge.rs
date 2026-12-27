//! Clean-room PegasusVI runtime bridge between `pegasus-gpu` and `pegasus_core::inquisitor`.
//!
//! # Zero-Overhead Opt-In Guarantee
//! Every hot-path helper (`ensure_thread_registered`, `note_rt_build_us`,
//! `note_omm_bake_us`, `note_barrier_flush`, `on_frame_presented`,
//! `on_frame_boundary_after_present`, `record_shader_miss_runtime`, and
//! `record_pso_miss_runtime`) starts with a single relaxed atomic load
//! (`pegasus_core::inquisitor::is_enabled()`). When Inquisitor is OFF:
//! `0.00 ms` overhead, `0` TLS registrations, `0` heap allocations, `0` files.

use std::cell::Cell;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use pegasus_core::inquisitor::{
    self, AutopsyTriggerInfo, EnvironmentContext, FrameTelemetrySnapshot, GpuFrameBreakdown,
    MAX_AUTOPSY_PAUSE_MS, SceneState, ShaderMissEvent, ShaderMissKind, ThreadRole,
};

/// Minimum 3D world draws required before promoting `SceneState` into `Gameplay`.
const MIN_GAMEPLAY_DRAWS: u32 = 500;

/// Consecutive 3D frames (`>= MIN_GAMEPLAY_DRAWS`) required to transition from
/// `Boot` / `Loading` into `Gameplay` so loading transitions never false-fire.
const GAMEPLAY_PROMOTION_FRAMES: u32 = 5;

/// Guards offline `pegasus.exe prepare` runs so offline shader translation / PSO
/// baking never reports runtime shader/PSO cache misses even if env vars are set.
static OFFLINE_PREPARE_DEPTH: AtomicU32 = AtomicU32::new(0);

/// Per-frame lock-free telemetry accumulators (only touched when Inquisitor is ON).
static LAST_PRESENT_QPC_NS: AtomicU64 = AtomicU64::new(0);
static PREV_DRAWS_TOTAL: AtomicU64 = AtomicU64::new(0);
static PREV_DISPATCHES_TOTAL: AtomicU64 = AtomicU64::new(0);
static PREV_BAR_BYTES: AtomicU64 = AtomicU64::new(0);
static FRAME_DRAWS_DROPPED: AtomicU32 = AtomicU32::new(0);
static FRAME_RT_BUILD_US: AtomicU64 = AtomicU64::new(0);
static FRAME_OMM_BAKE_US: AtomicU64 = AtomicU64::new(0);
static FRAME_BARRIER_FLUSHES: AtomicU32 = AtomicU32::new(0);
static FRAME_RESET_MARKER: AtomicBool = AtomicBool::new(false);
static CONSECUTIVE_3D_FRAMES: AtomicU32 = AtomicU32::new(0);
static ENV_REFRESH_COUNTER: AtomicU64 = AtomicU64::new(0);

/// RAII guard marking an offline `prepare` execution on this process so runtime
/// shader/PSO miss interception stays strictly silent during offline baking.
pub(crate) struct OfflinePrepareGuard;

impl OfflinePrepareGuard {
    pub(crate) fn enter() -> Self {
        OFFLINE_PREPARE_DEPTH.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for OfflinePrepareGuard {
    fn drop(&mut self) {
        OFFLINE_PREPARE_DEPTH.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Returns `true` when offline `prepare` is actively running.
#[inline]
pub(crate) fn is_offline_prepare() -> bool {
    OFFLINE_PREPARE_DEPTH.load(Ordering::Acquire) > 0
}

/// Lazily registers the calling thread with the Inquisitor Watchdog under `role`
/// ONLY when Inquisitor is armed (`1` relaxed atomic load = `0.00 ms`, zero TLS
/// writes when OFF).
#[inline]
pub fn ensure_thread_registered(role: ThreadRole) {
    if !inquisitor::is_enabled() {
        return;
    }
    ensure_thread_registered_slow(role);
}

#[cold]
#[inline(never)]
fn ensure_thread_registered_slow(role: ThreadRole) {
    thread_local! {
        static REGISTERED_ROLE: Cell<u8> = const { Cell::new(u8::MAX) };
    }
    let code = role as u8;
    if REGISTERED_ROLE.get() != code {
        REGISTERED_ROLE.set(code);
        inquisitor::register_monitored_thread(role);
    }
}

/// Records CPU microseconds spent building RT acceleration structures this frame.
#[inline]
pub(crate) fn note_rt_build_us(us: u64) {
    if inquisitor::is_enabled() && us > 0 {
        FRAME_RT_BUILD_US.fetch_add(us, Ordering::Relaxed);
    }
}

/// RAII timer accumulating CPU microseconds spent in RT AS builds (0 cost when OFF).
pub(crate) struct RtBuildTimer(Option<std::time::Instant>);

impl RtBuildTimer {
    #[inline]
    pub(crate) fn start() -> Self {
        Self(inquisitor::is_enabled().then(std::time::Instant::now))
    }
}

impl Drop for RtBuildTimer {
    #[inline]
    fn drop(&mut self) {
        if let Some(t0) = self.0 {
            note_rt_build_us(t0.elapsed().as_micros().min(u128::from(u64::MAX)) as u64);
        }
    }
}

/// Records CPU microseconds spent baking DXR 1.2 OMM batches this frame.
#[inline]
pub(crate) fn note_omm_bake_us(us: u64) {
    if inquisitor::is_enabled() && us > 0 {
        FRAME_OMM_BAKE_US.fetch_add(us, Ordering::Relaxed);
    }
}

/// RAII timer accumulating CPU microseconds spent in OMM baking (0 cost when OFF).
pub(crate) struct OmmBakeTimer(Option<std::time::Instant>);

impl OmmBakeTimer {
    #[inline]
    pub(crate) fn start() -> Self {
        Self(inquisitor::is_enabled().then(std::time::Instant::now))
    }
}

impl Drop for OmmBakeTimer {
    #[inline]
    fn drop(&mut self) {
        if let Some(t0) = self.0 {
            note_omm_bake_us(t0.elapsed().as_micros().min(u128::from(u64::MAX)) as u64);
        }
    }
}

/// Counts one enhanced barrier flush emitted this frame.
#[inline]
pub(crate) fn note_barrier_flush() {
    if inquisitor::is_enabled() {
        FRAME_BARRIER_FLUSHES.fetch_add(1, Ordering::Relaxed);
    }
}

/// Marks a live settings/upscaler reset so `SceneState` stays in `Loading` across the cut.
#[inline]
pub(crate) fn note_reset_marker() {
    if inquisitor::is_enabled() {
        FRAME_RESET_MARKER.store(true, Ordering::Release);
    }
}

/// Records a dropped draw or dispatch for the active frame.
#[inline]
pub(crate) fn note_draw_dropped() {
    if inquisitor::is_enabled() {
        FRAME_DRAWS_DROPPED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Registers the `pegasus-gpu` Pause-on-Anomaly autopsy callback once.
pub fn install_autopsy_callback() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        inquisitor::register_autopsy_callback(on_new_high_severity_incident);
    });
}

/// Minimum impact (ms) required before timing-based incidents arm Pause-on-Anomaly
/// deep GPU autopsies (never freeze steady gameplay for sub-15 ms non-hitches).
const MIN_AUTOPSY_IMPACT_MS: f32 = 15.0;

/// Returns `true` if a new unique high-severity incident warrants arming a 1-frame
/// Pause-on-Anomaly deep GPU autopsy.
///
/// Visual corruption anomalies (`VisualAnomaly`) encode luminance/coverage delta
/// rather than frametime and remain eligible; all timing/performance incidents must
/// have finite `impact_ms >= 15.0 ms`.
#[inline]
pub(crate) fn should_arm_autopsy_for_incident(info: &AutopsyTriggerInfo) -> bool {
    if info.category == inquisitor::IncidentCategory::VisualAnomaly {
        return true;
    }
    info.impact_ms.is_finite() && info.impact_ms >= MIN_AUTOPSY_IMPACT_MS
}

fn on_new_high_severity_incident(info: &AutopsyTriggerInfo) {
    if !inquisitor::is_enabled() || !inquisitor::is_pause_enabled() {
        return;
    }
    if !should_arm_autopsy_for_incident(info) {
        return;
    }
    if inquisitor::autopsy_pauses_remaining() == 0 {
        return;
    }
    let target_dir = info
        .session_dir
        .as_ref()
        .map(|sd| sd.join(&info.folder_name).join("gpu_autopsy"));
    let tag = format!(
        "INQUISITOR_{}_inc{:03}_f{}",
        info.category.as_str(),
        info.incident_id,
        info.frame_seq
    );
    let armed = crate::diag_snapshot::trigger_inquisitor_autopsy(target_dir, &tag);
    if armed {
        tracing::info!(
            incident_id = info.incident_id,
            category = info.category.as_str(),
            frame = info.frame_seq,
            impact_ms = info.impact_ms,
            "inquisitor: armed Pause-on-Anomaly 1-frame deep GPU autopsy"
        );
    }
}

/// Computes the canonical 64-bit PegasusVI shader hash from console shader container bytes
/// (matches `Shader.hash` = first 16 hex chars of `blake3::hash(container)`).
#[inline]
pub(crate) fn container_shader_hash_u64(container: &[u8]) -> u64 {
    let digest = blake3::hash(container);
    let b = digest.as_bytes();
    u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Extracts the first 16-hex-char shader hash token from a pipeline label or blob key.
pub(crate) fn parse_shader_hash_u64(text: &str) -> Option<u64> {
    let bytes = text.as_bytes();
    let mut run_start = None;
    for (i, &b) in bytes.iter().enumerate() {
        if b.is_ascii_hexdigit() {
            if run_start.is_none() {
                run_start = Some(i);
            }
        } else if let Some(start) = run_start.take()
            && i - start >= 16
            && let Ok(val) = u64::from_str_radix(&text[start..start + 16], 16)
        {
            return Some(val);
        }
    }
    if let Some(start) = run_start
        && bytes.len() - start >= 16
        && let Ok(val) = u64::from_str_radix(&text[start..start + 16], 16)
    {
        return Some(val);
    }
    None
}

/// Maps `HwStage` into a short canonical HLSL stage token.
pub(crate) const fn hw_stage_token(stage: pegasus_shader::HwStage) -> &'static str {
    match stage {
        pegasus_shader::HwStage::Vs => "VS",
        pegasus_shader::HwStage::Ps => "PS",
        pegasus_shader::HwStage::Cs => "CS",
        pegasus_shader::HwStage::Ms => "MS",
        pegasus_shader::HwStage::Gs => "GS",
        pegasus_shader::HwStage::Hs => "HS",
        pegasus_shader::HwStage::Es => "ES",
        pegasus_shader::HwStage::Ls => "LS",
    }
}

/// Classifies and forwards a runtime shader translation cache miss (`PGSP01` + `PSH4` miss)
/// into `pegasus_core::inquisitor::record_shader_or_pso_miss`.
///
/// Zero-overhead no-op when Inquisitor is OFF or during offline `prepare`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_shader_miss_runtime(
    container: &[u8],
    stage: &'static str,
    namespace: &'static str,
    pgsp_present: bool,
    has_disk_cache: bool,
    compile_ms: f32,
    pass_name: String,
) {
    if !inquisitor::is_enabled() || is_offline_prepare() {
        return;
    }
    let shader_hash = container_shader_hash_u64(container);
    let (kind, reason) = classify_shader_translate_miss(namespace, pgsp_present, has_disk_cache);
    let stack = (compile_ms >= 2.0).then(|| inquisitor::capture_current_stack(1));
    inquisitor::record_shader_or_pso_miss(ShaderMissEvent {
        shader_hash,
        stage: stage.to_owned(),
        kind,
        reason: reason.to_owned(),
        compile_ms,
        pass_name,
        frame_seq: crate::queue::presented(),
        stack,
    });
}

pub(crate) fn classify_shader_translate_miss(
    namespace: &str,
    pgsp_present: bool,
    has_disk_cache: bool,
) -> (ShaderMissKind, &'static str) {
    if namespace.contains("baseline") {
        (ShaderMissKind::CompilerFallback, "space2_baseline_fallback")
    } else if namespace.contains("quad-mask") || namespace.contains("quad") {
        (
            ShaderMissKind::ShaderTranslateMiss,
            "quad_mask_variant_miss",
        )
    } else if pgsp_present {
        (
            ShaderMissKind::ShaderTranslateMiss,
            "not_in_pgsp01_manifest",
        )
    } else if has_disk_cache {
        (ShaderMissKind::ShaderTranslateMiss, "psh4_disk_cache_miss")
    } else {
        (
            ShaderMissKind::ShaderTranslateMiss,
            "uncached_runtime_shader_translate",
        )
    }
}

/// Classifies and forwards a runtime D3D12 PSO compilation cache miss into
/// `pegasus_core::inquisitor::record_shader_or_pso_miss`.
///
/// Zero-overhead no-op when Inquisitor is OFF or during offline `prepare`.
pub(crate) fn record_pso_miss_runtime(
    blob_key: &str,
    label: &str,
    kind_tag: &str,
    miss_reason: &str,
    compile_ms: f32,
    is_fallback: bool,
) {
    if !inquisitor::is_enabled() || is_offline_prepare() {
        return;
    }
    let shader_hash = parse_shader_hash_u64(label)
        .or_else(|| parse_shader_hash_u64(blob_key))
        .unwrap_or_else(|| container_shader_hash_u64(blob_key.as_bytes()));
    let stage = match kind_tag {
        "compute" | "compute-plugin" => "CS",
        "mesh" => "MS+PS",
        "graphics" => "VS+PS",
        other => other,
    };
    let (kind, reason) = classify_pso_miss_reason(kind_tag, miss_reason, is_fallback);
    let pass_name = if label.is_empty() {
        kind_tag.to_owned()
    } else {
        label.to_owned()
    };
    let stack = (compile_ms >= 2.0).then(|| inquisitor::capture_current_stack(1));
    inquisitor::record_shader_or_pso_miss(ShaderMissEvent {
        shader_hash,
        stage: stage.to_owned(),
        kind,
        reason,
        compile_ms,
        pass_name,
        frame_seq: crate::queue::presented(),
        stack,
    });
}

pub(crate) fn classify_pso_miss_reason(
    kind_tag: &str,
    miss_reason: &str,
    is_fallback: bool,
) -> (ShaderMissKind, String) {
    let lower = miss_reason.to_ascii_lowercase();
    if is_fallback || lower.contains("fallback") || lower.contains("sm66") {
        (
            ShaderMissKind::CompilerFallback,
            if miss_reason.is_empty() {
                String::from("space2_to_baseline_fallback")
            } else {
                miss_reason.to_owned()
            },
        )
    } else if lower.contains("root") && lower.contains("sig") {
        (
            ShaderMissKind::RootSigMismatch,
            String::from("root_sig_layout_mismatch"),
        )
    } else if kind_tag == "compute-plugin" || lower.contains("dynamic_rt") {
        (
            ShaderMissKind::PsoCacheMiss,
            String::from("dynamic_rt_variant"),
        )
    } else if lower.contains("rejected") {
        (
            ShaderMissKind::RootSigMismatch,
            format!("driver_rejected_cached_blob ({miss_reason})"),
        )
    } else if lower.contains("corrupt") {
        (
            ShaderMissKind::PsoCacheMiss,
            String::from("pso_corrupt_disk_blob"),
        )
    } else {
        (
            ShaderMissKind::PsoCacheMiss,
            String::from("pso_disk_cache_miss"),
        )
    }
}

/// Refreshes `pegasus_core::inquisitor::EnvironmentContext` with live hardware,
/// resolution, preset, upscaler, Frame Gen, and optional non-default settings.
pub fn refresh_environment_context(non_default_settings: Option<Vec<(String, String)>>) {
    let specs = crate::overlay::specs_snapshot();
    let gpu_name = specs
        .gpu
        .as_ref()
        .map(|(name, _)| name.clone())
        .or_else(|| {
            crate::host::host_if_made().map(|h| match h.gpu_family() {
                crate::host::GpuFamily::Nvidia => String::from("NVIDIA GPU"),
                crate::host::GpuFamily::AmdRdna4 => String::from("AMD RDNA 4"),
                crate::host::GpuFamily::AmdRdna3 => String::from("AMD RDNA 3"),
                crate::host::GpuFamily::AmdRdna2 => String::from("AMD RDNA 2"),
                crate::host::GpuFamily::AmdOther => String::from("AMD GPU"),
                crate::host::GpuFamily::Intel => String::from("Intel Arc"),
                crate::host::GpuFamily::Other => String::from("Unknown GPU"),
            })
        })
        .unwrap_or_default();

    let driver_version = crate::host::host_if_made()
        .and_then(|h| h.nv_driver())
        .map(|v| format!("{}.{:02}", v / 100, v % 100))
        .unwrap_or_else(|| {
            if crate::host::on_wine() {
                String::from("Wine/vkd3d")
            } else {
                String::from("WDDM")
            }
        });

    let [_, _, ow, oh] = crate::dlss::last_sizes();
    let pres = crate::host::present_size();
    let resolution = if ow > 0 && oh > 0 {
        format!("{ow}x{oh}")
    } else if pres[0] > 0 && pres[1] > 0 {
        format!("{}x{}", pres[0], pres[1])
    } else {
        String::from("default")
    };

    let fg_extra = crate::dlssfg::extra_frames();
    let frame_gen = if fg_extra > 0 {
        let prov = crate::dlssfg::active_provider().map_or("FG", |p| p.label());
        format!("{prov} {}x", fg_extra + 1)
    } else {
        String::from("Off")
    };

    let prev = inquisitor::environment_context();
    let settings = non_default_settings.unwrap_or(prev.non_default_settings);

    inquisitor::set_environment_context(EnvironmentContext {
        gpu_name,
        cpu_name: specs.cpu_brand,
        driver_version,
        resolution,
        preset: crate::console::current().name().to_owned(),
        upscaler: crate::dlss::active_backend_label().to_owned(),
        frame_gen,
        pegasus_version: pegasus_core::VERSION.to_owned(),
        non_default_settings: settings,
    });
}

/// Pure scene-state transition function keeping loading screens, menus, warmup,
/// and resets cleanly suppressed from false hitch/pacing alerts.
pub(crate) fn derive_scene_state(
    frame_seq: u64,
    input_held: bool,
    menu_open: bool,
    reset_marker: bool,
    draws_total: u32,
    consecutive_3d: &mut u32,
) -> SceneState {
    if input_held || frame_seq < 15 {
        *consecutive_3d = 0;
        return SceneState::Boot;
    }
    if menu_open {
        *consecutive_3d = 0;
        return SceneState::Menu;
    }
    if reset_marker || draws_total < MIN_GAMEPLAY_DRAWS {
        *consecutive_3d = 0;
        return SceneState::Loading;
    }
    *consecutive_3d = consecutive_3d.saturating_add(1);
    if *consecutive_3d >= GAMEPLAY_PROMOTION_FRAMES {
        SceneState::Gameplay
    } else {
        SceneState::Loading
    }
}

/// Called once per presented frame (both FG and native paths in `host/presenting.rs`).
///
/// Updates `SceneState`, pushes `GpuFrameBreakdown`, and invokes `beat_frame_present`.
/// Single relaxed atomic load (`0.00 ms`) when Inquisitor is OFF.
pub(crate) fn on_frame_presented(frame_seq: u64) {
    if !inquisitor::is_enabled() {
        return;
    }
    ensure_thread_registered(ThreadRole::PresentThread);
    install_autopsy_callback();

    let refresh_tick = ENV_REFRESH_COUNTER.fetch_add(1, Ordering::Relaxed);
    if refresh_tick.is_multiple_of(120) {
        refresh_environment_context(None);
    }

    let now_ns = pegasus_core::warp_input::qpc_ns();
    let prev_ns = LAST_PRESENT_QPC_NS.swap(now_ns, Ordering::Relaxed);
    let first_sample = prev_ns == 0;
    let frame_ms = if !first_sample && now_ns > prev_ns {
        ((now_ns - prev_ns) as f64 / 1_000_000.0).min(10_000.0) as f32
    } else {
        16.667
    };

    let drawn_cum = crate::draw::drawn();
    let disp_cum = crate::draw::dispatched();
    let prev_drawn = PREV_DRAWS_TOTAL.swap(drawn_cum, Ordering::Relaxed);
    let prev_disp = PREV_DISPATCHES_TOTAL.swap(disp_cum, Ordering::Relaxed);
    let draws_delta = if first_sample {
        0
    } else {
        drawn_cum
            .saturating_sub(prev_drawn)
            .min(u64::from(u32::MAX)) as u32
    };
    let disp_delta = if first_sample {
        0
    } else {
        disp_cum.saturating_sub(prev_disp).min(u64::from(u32::MAX)) as u32
    };
    let draws_total = draws_delta.saturating_add(disp_delta);

    let (_, bar_bytes_cum) = crate::resident::bar_upload_totals();
    let prev_bar = PREV_BAR_BYTES.swap(bar_bytes_cum, Ordering::Relaxed);
    let bar_upload_mb = if first_sample {
        0.0
    } else {
        bar_bytes_cum.saturating_sub(prev_bar) as f32 / (1024.0 * 1024.0)
    };

    let draws_dropped = FRAME_DRAWS_DROPPED.swap(0, Ordering::Relaxed);
    let rt_build_ms = FRAME_RT_BUILD_US.swap(0, Ordering::Relaxed) as f32 / 1000.0;
    let omm_bake_ms = FRAME_OMM_BAKE_US.swap(0, Ordering::Relaxed) as f32 / 1000.0;
    let barrier_flushes = FRAME_BARRIER_FLUSHES.swap(0, Ordering::Relaxed);
    let reset_marker = FRAME_RESET_MARKER.swap(false, Ordering::AcqRel);

    let menu_open =
        crate::overlay::live_menu_rect().is_some() || crate::overlay::mod_overlay_rect().is_some();
    let mut consec = CONSECUTIVE_3D_FRAMES.load(Ordering::Relaxed);
    let next_scene = derive_scene_state(
        frame_seq,
        crate::pipeline::input_held(),
        menu_open,
        reset_marker,
        draws_total,
        &mut consec,
    );
    CONSECUTIVE_3D_FRAMES.store(consec, Ordering::Relaxed);
    inquisitor::set_scene_state(next_scene);

    let hud_snap = crate::hud_telemetry::latest_latency_snapshot();
    let [sim_ms, submit_ms, present_ms, driver_ms, queue_ms, gpu_ms] = hud_snap.stages_ms;
    let warp_snap = crate::latewarp::status_snapshot();
    let cam_motion = crate::sentinel::sample_camera_motion_for_frame(frame_seq);
    let camera_delta_deg = cam_motion.delta_deg.max(warp_snap.last_delta_deg);
    let cpu_starved =
        hud_snap.valid && (sim_ms + submit_ms + driver_ms) > gpu_ms && queue_ms >= 2.0;

    let autopsy_suppressed =
        inquisitor::is_autopsy_suppressed(frame_seq) || crate::diag_snapshot::is_recording();

    if !autopsy_suppressed {
        let top_passes = crate::diag_snapshot::passes::snapshot_top_gpu_passes(8);
        let active_gpu_ms_divergence = if gpu_ms > 0.0 && frame_ms > gpu_ms {
            (frame_ms - gpu_ms).max(0.0)
        } else {
            0.0
        };

        inquisitor::record_gpu_bottleneck_frame(GpuFrameBreakdown {
            frame_seq,
            frame_ms,
            total_gpu_ms: gpu_ms,
            top_passes,
            bar_upload_mb,
            rt_build_ms,
            omm_bake_ms,
            barrier_flushes,
            que_ms: queue_ms,
            draws_total,
            draws_dropped,
            active_gpu_ms_divergence,
        });
    }

    inquisitor::beat_frame_present(
        frame_seq,
        frame_ms,
        FrameTelemetrySnapshot {
            sim_ms,
            submit_ms,
            present_ms,
            driver_ms,
            queue_ms,
            gpu_ms,
            draws_total,
            draws_dropped,
            dispatches_total: disp_delta,
            bar_upload_mb,
            rt_build_ms,
            omm_bake_ms,
            barrier_flushes,
            camera_delta_deg,
            cpu_starved,
        },
    );
}

/// Called at the clean frame boundary right after `PresentX` and `diag_snapshot::on_present_completed`.
///
/// Enforces any active Pause-on-Anomaly frame-boundary hold (hard-capped at `2500 ms`)
/// and starts the next frame's Watchdog heartbeat (`beat_frame_start(frame_seq + 1)`).
/// Single relaxed atomic load (`0.00 ms`) when Inquisitor is OFF.
#[inline]
pub(crate) fn on_frame_boundary_after_present(frame_seq: u64) {
    if !inquisitor::is_enabled() {
        return;
    }
    let wait_res = inquisitor::wait_if_paused_at_frame_boundary(MAX_AUTOPSY_PAUSE_MS);
    if !matches!(wait_res, inquisitor::PauseWaitResult::NotPaused) {
        // Never let an intentional pause-wait leak into the next frame's `frame_ms` delta.
        LAST_PRESENT_QPC_NS.store(pegasus_core::warp_input::qpc_ns(), Ordering::Relaxed);
    }
    inquisitor::beat_frame_start(frame_seq.saturating_add(1));
}

#[cfg(test)]
pub(crate) static INQUISITOR_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicU64;
    use std::time::Instant;

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "pegasus-gpu-inquisitor-bridge-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn off_path_emits_zero_events_and_zero_files() {
        let _guard = INQUISITOR_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("off");
        inquisitor::set_enabled(false, Some(dir.clone()));
        assert!(!inquisitor::is_enabled());
        assert!(inquisitor::hud_line().is_none());

        ensure_thread_registered(ThreadRole::MainRender);
        record_shader_miss_runtime(
            b"fake-shader-container",
            "PS",
            "shader.dxil",
            true,
            true,
            28.5,
            "DeferredLighting".into(),
        );
        record_pso_miss_runtime(
            "0123456789abcdef0011223344556677",
            "compute 4031c6c05fa7ec48",
            "compute",
            "cache miss",
            34.0,
            false,
        );
        on_frame_presented(100);
        on_frame_boundary_after_present(100);

        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shader_and_pso_miss_interceptors_attribute_exact_hash_stage_kind_and_reason() {
        let _guard = INQUISITOR_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("shader_pso");

        inquisitor::set_sensitivity(inquisitor::InquisitorSensitivity::Standard);
        inquisitor::set_scene_state(SceneState::Gameplay);
        inquisitor::set_window_focused(true);
        inquisitor::set_enabled(true, Some(dir.clone()));

        let fake_container = b"PegasusVI-Test-Scarlett-Shader-Payload-001";
        let expected_hash = container_shader_hash_u64(fake_container);
        let expected_hex = format!("{expected_hash:016x}");

        // 1. Offline prepare guard MUST suppress runtime miss reporting completely.
        {
            let _prep = OfflinePrepareGuard::enter();
            record_shader_miss_runtime(
                fake_container,
                "CS",
                "shader.dxil",
                true,
                true,
                41.0,
                "OfflinePrepareTest".into(),
            );
        }
        inquisitor::flush_reports();
        assert!(
            inquisitor::current_summary_rows()
                .iter()
                .all(|r| !r.primary_culprit.contains(&expected_hex)),
            "offline prepare MUST NOT emit runtime shader miss incidents"
        );

        // 2. Runtime shader translate miss (not in PGSP01 manifest).
        record_shader_miss_runtime(
            fake_container,
            "CS",
            "shader.dxil",
            true,
            true,
            24.6,
            "VolumetricClouds_Runtime".into(),
        );

        // 3. Runtime PSO disk cache miss with exact 16-hex shader hash from pipeline label.
        record_pso_miss_runtime(
            "abcdef0123456789abcdef0123456789",
            "[Shader(pixel 4031c6c05fa7ec48)]",
            "graphics",
            "cache miss",
            37.8,
            false,
        );

        // 4. Runtime driver-rejected cached blob / root sig mismatch.
        record_pso_miss_runtime(
            "fedcba9876543210fedcba9876543210",
            "[Shader(compute 88aabbcc11223344)]",
            "compute",
            "root sig layout mismatch",
            19.2,
            false,
        );

        inquisitor::flush_reports();
        let rows = inquisitor::current_summary_rows();

        let sh_row = rows
            .iter()
            .find(|r| r.primary_culprit.contains(&expected_hex))
            .expect("runtime shader translate miss must be recorded");
        assert_eq!(sh_row.category, inquisitor::IncidentCategory::ShaderMiss);
        assert_eq!(sh_row.confidence, 99);
        assert!(sh_row.primary_culprit.contains("CS"));
        assert!(sh_row.primary_culprit.contains("not_in_pgsp01_manifest"));

        let pso_row = rows
            .iter()
            .find(|r| r.primary_culprit.contains("4031c6c05fa7ec48"))
            .expect("runtime PSO miss must be recorded");
        assert_eq!(
            pso_row.category,
            inquisitor::IncidentCategory::PsoCompileStall
        );
        assert_eq!(pso_row.confidence, 99);
        assert!(pso_row.primary_culprit.contains("VS+PS"));
        assert!(pso_row.primary_culprit.contains("pso_disk_cache_miss"));

        let rs_row = rows
            .iter()
            .find(|r| r.primary_culprit.contains("88aabbcc11223344"))
            .expect("root sig mismatch miss must be recorded");
        assert_eq!(rs_row.category, inquisitor::IncidentCategory::ShaderMiss);
        assert!(rs_row.primary_culprit.contains("root_sig_layout_mismatch"));

        // Verify live F2 HUD line reflects active hits when ON, and None when OFF.
        let hud = inquisitor::hud_line().expect("HUD line active when ON");
        assert!(hud.1, "alert flag must be true when hits > 0");
        assert!(hud.0.contains("HITS"), "HUD line: {}", hud.0);

        inquisitor::shutdown();
        assert!(inquisitor::hud_line().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pause_on_anomaly_trigger_respects_cooldown_and_timeout_safety() {
        let _guard = INQUISITOR_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("pause_safety");

        inquisitor::set_scene_state(SceneState::Gameplay);
        inquisitor::set_window_focused(true);
        inquisitor::set_pause_on_anomaly(true);
        inquisitor::set_enabled(true, Some(dir.clone()));

        // First pause request succeeds and switches HUD line to AUTOPSY PAUSE.
        let tok1 = inquisitor::request_autopsy_pause("first_autopsy", 80)
            .expect("first pause token granted");
        assert!(inquisitor::is_pause_active());
        let hud = inquisitor::hud_line().expect("HUD active while paused");
        assert_eq!(hud, (String::from("AUTOPSY PAUSE"), true));

        // Second immediate request while active is rejected.
        assert!(inquisitor::request_autopsy_pause("overlap", 80).is_none());

        // Leaked/unreleased token hits bounded timeout cleanly without deadlock.
        let t0 = Instant::now();
        let wait_res = inquisitor::wait_if_paused_at_frame_boundary(2500);
        let waited_ms = t0.elapsed().as_secs_f32() * 1000.0;
        assert!(matches!(
            wait_res,
            inquisitor::PauseWaitResult::TimedOut { .. }
        ));
        assert!(
            waited_ms < 500.0,
            "timeout exceeded expected ceiling: {waited_ms:.1} ms"
        );
        assert!(!inquisitor::is_pause_active());
        drop(tok1);

        // Cooldown (5s) prevents immediate back-to-back pause stutter loops!
        assert!(
            inquisitor::request_autopsy_pause("within_cooldown", 80).is_none(),
            "cooldown must block immediate back-to-back autopsy pause"
        );

        // Verify diag_snapshot autopsy trigger arms cleanly when idle and rejects double-arm.
        crate::diag_snapshot::reset_inquisitor_autopsy_for_tests();
        assert!(crate::diag_snapshot::trigger_inquisitor_autopsy(
            Some(dir.join("autopsy_bundle")),
            "TEST_AUTOPSY"
        ));
        assert!(
            !crate::diag_snapshot::trigger_inquisitor_autopsy(
                Some(dir.join("autopsy_bundle_2")),
                "TEST_AUTOPSY_2"
            ),
            "second immediate autopsy trigger must be blocked by cooldown/busy state"
        );
        crate::diag_snapshot::reset_inquisitor_autopsy_for_tests();

        inquisitor::set_pause_on_anomaly(false);
        inquisitor::shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scene_state_hysteresis_gates_boot_loading_menu_and_gameplay() {
        let mut consec = 0u32;
        assert_eq!(
            derive_scene_state(5, false, false, false, 4000, &mut consec),
            SceneState::Boot
        );
        assert_eq!(
            derive_scene_state(50, true, false, false, 4000, &mut consec),
            SceneState::Boot
        );
        assert_eq!(
            derive_scene_state(50, false, true, false, 4000, &mut consec),
            SceneState::Menu
        );
        assert_eq!(
            derive_scene_state(50, false, false, false, 120, &mut consec),
            SceneState::Loading
        );
        for f in 51..55 {
            assert_eq!(
                derive_scene_state(f, false, false, false, 4000, &mut consec),
                SceneState::Loading
            );
        }
        assert_eq!(
            derive_scene_state(55, false, false, false, 4000, &mut consec),
            SceneState::Gameplay
        );
        assert_eq!(
            derive_scene_state(56, false, false, true, 4000, &mut consec),
            SceneState::Loading
        );
        assert_eq!(consec, 0);
    }

    #[test]
    fn pause_on_anomaly_gate_rejects_non_hitch_sub_15ms_incidents() {
        let make_info =
            |category: inquisitor::IncidentCategory, impact_ms: f32| AutopsyTriggerInfo {
                incident_id: 1,
                frame_seq: 1000,
                category,
                confidence: 92,
                impact_ms,
                folder_name: String::from("inc_001"),
                session_dir: None,
            };

        // Sub-15 ms or non-finite timing incidents MUST NEVER freeze gameplay for autopsy.
        for cat in [
            inquisitor::IncidentCategory::GpuBottleneck,
            inquisitor::IncidentCategory::CpuStall,
            inquisitor::IncidentCategory::ShaderMiss,
            inquisitor::IncidentCategory::PsoCompileStall,
            inquisitor::IncidentCategory::LockContention,
        ] {
            assert!(!should_arm_autopsy_for_incident(&make_info(cat, 0.0)));
            assert!(!should_arm_autopsy_for_incident(&make_info(cat, 8.5)));
            assert!(!should_arm_autopsy_for_incident(&make_info(cat, 14.99)));
            assert!(!should_arm_autopsy_for_incident(&make_info(cat, f32::NAN)));
            assert!(should_arm_autopsy_for_incident(&make_info(cat, 15.0)));
            assert!(should_arm_autopsy_for_incident(&make_info(cat, 42.0)));
        }

        // Verified visual corruption anomalies measure tile delta, not frametime, so stay eligible.
        assert!(should_arm_autopsy_for_incident(&make_info(
            inquisitor::IncidentCategory::VisualAnomaly,
            8.0,
        )));
    }
}
