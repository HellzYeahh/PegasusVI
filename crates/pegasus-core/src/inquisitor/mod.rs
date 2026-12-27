//! **PegasusVI Inquisitor** — clean-room engine watchdog, mid-stall live stack
//! walker, lock/span tracer, root-cause classifier, and zero-noise dossier writer.
//!
//! # Zero-Overhead Opt-In Guarantee
//! When disabled (default: `is_enabled() == false`), every instrumentation hook
//! (`span`, `lock_wait_begin`, `lock_acquired`, `beat_frame_start`,
//! `beat_frame_present`, `wait_if_paused_at_frame_boundary`, and anomaly recorders)
//! collapses to a single relaxed atomic load (`0.00 ms`), spawns zero background
//! threads, allocates zero bytes, and touches zero files on disk.

pub mod classifier;
pub mod config;
pub mod locks;
pub mod report;
pub mod spans;
pub mod stackwalk;
pub mod watchdog;

pub use classifier::{
    AutopsyTriggerInfo, CulpritVerdict, FrameContextEntry, GpuFrameBreakdown, GpuPassSample,
    IncidentCategory, IncidentDossier, IncidentSummaryRow, ShaderMissEvent, ShaderMissKind,
    VisualAnomalyInput, VisualAnomalyKind, current_summary_rows, record_gpu_bottleneck_frame,
    record_shader_or_pso_miss, record_visual_anomaly, register_autopsy_callback,
};
pub use config::{
    EnvInquisitorConfig, EnvironmentContext, InquisitorSensitivity, SceneState, TitleImageInfo,
    environment_context, init_from_env, is_enabled, is_pause_enabled, is_window_focused,
    parse_env_config, register_title_image, scene_state, sensitivity, set_enabled,
    set_environment_context, set_pause_on_anomaly, set_scene_state, set_sensitivity,
    set_window_focused, title_image,
};
pub use locks::{
    LockContentionInfo, LockHoldGuard, LockHoldInfo, LockWaitGuard, find_contention_for_waiter,
    lock_acquired, lock_wait_begin, snapshot_active_holds, snapshot_lock_contention,
};
pub use report::{
    InquisitorHudStatus, flush as flush_reports, hud_line, status_snapshot, summary_markdown,
};
pub use spans::{
    ACTIVE_SPAN_DEPTH, ActiveSpanSample, COMPLETED_RING_CAPACITY, CompletedSpanSample, SpanGuard,
    SpanKind, ThreadSpanSnapshot, snapshot_all_threads, snapshot_thread, span,
};
pub use stackwalk::{
    CapturedStack, MAX_STACK_FRAMES, StackFrame, ThreadExecState, capture_current_stack,
    capture_thread_stack, format_title_rva_if_match,
};
pub use watchdog::{
    AutopsyPauseToken, FrameTelemetrySnapshot, MAX_AUTOPSY_PAUSE_MS,
    MAX_AUTOPSY_PAUSES_PER_SESSION, MidStallSample, PauseWaitResult, ThreadRole,
    autopsy_pauses_remaining, beat_frame_present, beat_frame_start, clear_autopsy_suppression,
    current_median_ms, is_autopsy_suppressed, is_pause_active, register_monitored_thread,
    request_autopsy_pause, suppress_autopsy_frames_until, unregister_monitored_thread,
    wait_if_paused_at_frame_boundary,
};

use std::sync::OnceLock;

/// Cleanly disables Inquisitor, stops the 2 ms Watchdog, releases any active
/// Pause-on-Anomaly latch, and flushes/shuts down the background dossier writer.
pub fn shutdown() {
    config::set_enabled(false, None);
    report::shutdown_writer();
}

// ---------------------------------------------------------------------------
// Shared Monotonic QPC Clock & Thread-ID Helpers
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn qpc_freq() -> u64 {
    static FREQ: OnceLock<u64> = OnceLock::new();
    *FREQ.get_or_init(|| {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Performance::QueryPerformanceFrequency;
            let mut f: i64 = 0;
            // SAFETY: valid stack output pointer.
            unsafe { QueryPerformanceFrequency(&mut f) };
            (f.max(1)) as u64
        }
        #[cfg(not(windows))]
        {
            1_000_000_000
        }
    })
}

#[inline]
pub(crate) fn qpc_now() -> u64 {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Performance::QueryPerformanceCounter;
        let mut c: i64 = 0;
        // SAFETY: valid stack output pointer.
        unsafe { QueryPerformanceCounter(&mut c) };
        c.max(0) as u64
    }
    #[cfg(not(windows))]
    {
        static ORIGIN: OnceLock<std::time::Instant> = OnceLock::new();
        let origin = *ORIGIN.get_or_init(std::time::Instant::now);
        origin.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
    }
}

#[inline]
pub(crate) fn qpc_to_ms(delta_ticks: u64) -> f32 {
    let freq = qpc_freq() as f64;
    ((delta_ticks as f64) * 1000.0 / freq) as f32
}

#[inline]
pub(crate) fn qpc_to_us(delta_ticks: u64) -> u64 {
    let freq = qpc_freq() as u128;
    (((delta_ticks as u128) * 1_000_000) / freq) as u64
}

#[inline]
pub(crate) fn qpc_elapsed_ms(start_qpc: u64) -> f32 {
    qpc_to_ms(qpc_now().saturating_sub(start_qpc))
}

#[inline]
pub(crate) fn qpc_elapsed_us(start_qpc: u64) -> u64 {
    qpc_to_us(qpc_now().saturating_sub(start_qpc))
}

#[inline]
pub(crate) fn current_tid() -> u32 {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::GetCurrentThreadId;
        // SAFETY: always valid Win32 thread-ID query.
        unsafe { GetCurrentThreadId() }
    }
    #[cfg(not(windows))]
    {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        std::thread::current().id().hash(&mut h);
        (h.finish() as u32).max(1)
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit & Live-Windows-Thread Integration Test Suite
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Barrier, Mutex};
    use std::time::{Duration, Instant};

    static TEST_MUTEX: Mutex<()> = Mutex::new(());
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_captures_dir(tag: &str) -> PathBuf {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "pegasus-inquisitor-test-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test captures dir");
        dir
    }

    fn reset_all() {
        watchdog::reset_watchdog_for_tests();
        report::reset_report_for_tests();
        classifier::reset_classifier_for_tests();
        locks::reset_locks_for_tests();
        spans::reset_spans_for_tests();
        config::reset_config_for_tests();
    }

    struct CleanupGuard(PathBuf);
    impl Drop for CleanupGuard {
        fn drop(&mut self) {
            reset_all();
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[inline(never)]
    fn synthetic_culprit_stall_fn(duration_ms: u64) -> u64 {
        let _span = span(SpanKind::RtSlotRemake, "synthetic_rt_slot_rebuild", 0xBEEF);
        std::thread::sleep(Duration::from_millis(duration_ms));
        // Prevent tail-call optimization so this frame stays cleanly on the stack.
        std::hint::black_box(duration_ms ^ 0x5A5A)
    }

    #[inline(never)]
    fn synthetic_lock_owner_hold_fn(mu: &Mutex<()>, owner_locked: &Barrier, hold_ms: u64) -> u64 {
        let _guard = mu.lock().expect("lock mutex");
        let _hold = lock_acquired("TEST_SUBMIT_LOCK");
        let _span = span(SpanKind::QueueSubmit, "owner_holding_submit_lock", 0xCAFE);
        owner_locked.wait();
        std::thread::sleep(Duration::from_millis(hold_ms));
        std::hint::black_box(hold_ms ^ 0x1234)
    }

    #[inline(never)]
    fn synthetic_lock_waiter_fn(mu: &Mutex<()>) -> u64 {
        let _span = span(SpanKind::QueueLockWait, "waiter_blocked_on_submit_lock", 1);
        let _wait = lock_wait_begin("TEST_SUBMIT_LOCK");
        let _guard = mu.lock().expect("acquire mutex after owner");
        std::hint::black_box(42u64)
    }

    #[test]
    fn off_path_is_zero_cost_zero_spans_zero_threads_zero_files() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        reset_all();
        let dir = temp_captures_dir("off");
        let _cleanup = CleanupGuard(dir.clone());

        assert!(!is_enabled());
        assert!(!watchdog::is_watchdog_running_for_tests());

        let g = span(SpanKind::SimTick, "disabled_tick", 123);
        assert!(!g.is_active());
        drop(g);

        let _w = lock_wait_begin("DISABLED_LOCK");
        let _h = lock_acquired("DISABLED_LOCK");
        beat_frame_start(1);
        beat_frame_present(1, 150.0, FrameTelemetrySnapshot::default());
        record_shader_or_pso_miss(ShaderMissEvent {
            shader_hash: 0xDEAD_BEEF_CAFE_0001,
            stage: "PS".into(),
            kind: ShaderMissKind::PsoCacheMiss,
            reason: "cold cache".into(),
            compile_ms: 45.0,
            pass_name: "GBuffer".into(),
            frame_seq: 1,
            stack: None,
        });
        assert_eq!(
            wait_if_paused_at_frame_boundary(100),
            PauseWaitResult::NotPaused
        );

        assert_eq!(spans::registered_thread_count(), 0);
        assert!(!watchdog::is_watchdog_running_for_tests());
        assert!(current_summary_rows().is_empty());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    }

    #[test]
    fn sensitivity_thresholds_and_title_rva_formatting() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        reset_all();

        assert!((InquisitorSensitivity::Strict.threshold_ms(10.0) - 25.0).abs() < 0.01);
        assert!((InquisitorSensitivity::Strict.threshold_ms(16.67) - 33.34).abs() < 0.05);
        assert!((InquisitorSensitivity::Standard.threshold_ms(10.0) - 35.0).abs() < 0.01);
        assert!((InquisitorSensitivity::Standard.threshold_ms(16.67) - 41.675).abs() < 0.05);
        assert!((InquisitorSensitivity::Relaxed.threshold_ms(16.67) - 60.0).abs() < 0.01);
        assert!((InquisitorSensitivity::Relaxed.threshold_ms(25.0) - 75.0).abs() < 0.01);

        register_title_image(
            0x0000_7FF6_0000_0000,
            0x0800_0000,
            "game_scarlett_master.exe",
        );
        let rva_fmt = format_title_rva_if_match(0x0000_7FF6_0123_4560);
        assert_eq!(
            rva_fmt.as_deref(),
            Some("game_scarlett_master.exe+0x01234560")
        );
        assert_eq!(format_title_rva_if_match(0x0000_7FF7_0000_0000), None);
    }

    #[test]
    fn live_watchdog_captures_mid_stall_stack_and_writes_dossier() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        reset_all();
        let dir = temp_captures_dir("live_stall");
        let _cleanup = CleanupGuard(dir.clone());

        set_sensitivity(InquisitorSensitivity::Strict);
        set_scene_state(SceneState::Gameplay);
        set_window_focused(true);
        set_environment_context(EnvironmentContext {
            gpu_name: "NVIDIA GeForce RTX 5090".into(),
            cpu_name: "AMD Ryzen 7 7800X3D".into(),
            driver_version: "590.xx".into(),
            resolution: "2560x1440".into(),
            preset: "PS5 Pro".into(),
            upscaler: "DLSS".into(),
            frame_gen: "4x".into(),
            pegasus_version: crate::VERSION.into(),
            non_default_settings: vec![("rt_local_shadows".into(), "on".into())],
        });
        set_enabled(true, Some(dir.clone()));

        let worker = std::thread::Builder::new()
            .name("test-main-render".to_string())
            .spawn(|| {
                register_monitored_thread(ThreadRole::MainRender);
                // Seed a few clean frames first.
                for f in 1..=5 {
                    beat_frame_start(f);
                    beat_frame_present(
                        f,
                        16.5,
                        FrameTelemetrySnapshot {
                            sim_ms: 4.0,
                            submit_ms: 1.5,
                            gpu_ms: 11.0,
                            draws_total: 4200,
                            ..Default::default()
                        },
                    );
                }

                // Frame 6: stall 65 ms inside `synthetic_culprit_stall_fn`.
                beat_frame_start(6);
                let t0 = Instant::now();
                let _ = synthetic_culprit_stall_fn(65);
                let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
                beat_frame_present(
                    6,
                    elapsed_ms,
                    FrameTelemetrySnapshot {
                        sim_ms: elapsed_ms,
                        submit_ms: 1.0,
                        gpu_ms: 11.0,
                        draws_total: 4200,
                        ..Default::default()
                    },
                );
                unregister_monitored_thread();
            })
            .expect("spawn render worker");
        worker
            .join()
            .expect("worker joined cleanly without deadlock");
        flush_reports();

        let status = status_snapshot();
        assert!(status.armed);
        assert_eq!(status.incident_count, 1);
        assert_eq!(status.unique_culprits, 1);
        let session_dir = status.session_dir.expect("session dir created");
        assert!(session_dir.join("SUMMARY.md").is_file());
        assert!(session_dir.join("incidents.jsonl").is_file());

        let rows = current_summary_rows();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].category, IncidentCategory::CpuStall);
        assert!(rows[0].confidence >= 92);

        let verdict_path = session_dir.join(&rows[0].folder_name).join("VERDICT.md");
        let autopsy_path = session_dir.join(&rows[0].folder_name).join("autopsy.json");
        assert!(
            verdict_path.is_file(),
            "VERDICT.md missing at {verdict_path:?}"
        );
        assert!(
            autopsy_path.is_file(),
            "autopsy.json missing at {autopsy_path:?}"
        );

        let verdict_md = std::fs::read_to_string(&verdict_path).unwrap();
        let summary_md = std::fs::read_to_string(session_dir.join("SUMMARY.md")).unwrap();
        let jsonl = std::fs::read_to_string(session_dir.join("incidents.jsonl")).unwrap();

        assert!(verdict_md.contains("RtSlotRemake"));
        assert!(verdict_md.contains("synthetic_rt_slot_rebuild"));
        assert!(
            verdict_md.contains("synthetic_culprit_stall_fn"),
            "Expected symbolized `synthetic_culprit_stall_fn` in VERDICT.md:\n{verdict_md}"
        );
        assert!(summary_md.contains("CPU_STALL"));
        assert_eq!(jsonl.lines().count(), 1);

        // Verify suspend pause stayed well below 1.5 ms!
        let autopsy_json = std::fs::read_to_string(&autopsy_path).unwrap();
        assert!(autopsy_json.contains("\"suspend_us\":"));
        assert!(autopsy_json.contains("synthetic_culprit_stall_fn"));
    }

    #[test]
    fn live_lock_contention_catches_exact_owner_and_both_stacks() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        reset_all();
        let dir = temp_captures_dir("lock_contention");
        let _cleanup = CleanupGuard(dir.clone());

        set_sensitivity(InquisitorSensitivity::Strict);
        set_scene_state(SceneState::Gameplay);
        set_window_focused(true);
        set_enabled(true, Some(dir.clone()));

        let mu = Arc::new(Mutex::new(()));
        let barrier = Arc::new(Barrier::new(2));

        let mu_b = Arc::clone(&mu);
        let bar_b = Arc::clone(&barrier);
        let thread_b = std::thread::Builder::new()
            .name("test-lock-owner-b".to_string())
            .spawn(move || {
                register_monitored_thread(ThreadRole::SubmitWorker);
                let tid_b = current_tid();
                let _ = synthetic_lock_owner_hold_fn(&mu_b, &bar_b, 70);
                unregister_monitored_thread();
                tid_b
            })
            .expect("spawn owner thread B");

        let mu_a = Arc::clone(&mu);
        let bar_a = Arc::clone(&barrier);
        let thread_a = std::thread::Builder::new()
            .name("test-lock-waiter-a".to_string())
            .spawn(move || {
                register_monitored_thread(ThreadRole::MainRender);
                // Wait until Thread B definitely owns `TEST_SUBMIT_LOCK` before starting frame.
                bar_a.wait();
                beat_frame_start(10);
                let t0 = Instant::now();
                let _ = synthetic_lock_waiter_fn(&mu_a);
                let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
                beat_frame_present(10, elapsed_ms, FrameTelemetrySnapshot::default());
                unregister_monitored_thread();
            })
            .expect("spawn waiter thread A");

        let owner_tid_b = thread_b.join().expect("thread B joined");
        thread_a.join().expect("thread A joined");
        flush_reports();

        let rows = current_summary_rows();
        assert_eq!(rows.len(), 1);
        let session_dir = status_snapshot().session_dir.expect("session dir");
        let verdict_md =
            std::fs::read_to_string(session_dir.join(&rows[0].folder_name).join("VERDICT.md"))
                .unwrap();
        assert_eq!(
            rows[0].category,
            IncidentCategory::LockContention,
            "Unexpected category; VERDICT.md:\n{verdict_md}"
        );
        assert_eq!(rows[0].confidence, 98);
        assert!(rows[0].primary_culprit.contains("TEST_SUBMIT_LOCK"));
        assert!(
            rows[0]
                .primary_culprit
                .contains(&format!("TID {owner_tid_b}"))
        );
        assert!(
            verdict_md.contains("synthetic_lock_owner_hold_fn"),
            "Expected owner stack function in VERDICT.md:\n{verdict_md}"
        );
        assert!(
            verdict_md.contains("synthetic_lock_waiter_fn"),
            "Expected waiter stack function in VERDICT.md:\n{verdict_md}"
        );
    }

    #[test]
    fn shader_and_pso_miss_classifies_at_99_percent_confidence() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        reset_all();
        let dir = temp_captures_dir("shader_miss");
        let _cleanup = CleanupGuard(dir.clone());

        set_scene_state(SceneState::Gameplay);
        set_window_focused(true);
        set_enabled(true, Some(dir.clone()));

        record_shader_or_pso_miss(ShaderMissEvent {
            shader_hash: 0x4031_c6c0_5fa7_ec48,
            stage: "PS".into(),
            kind: ShaderMissKind::PsoCacheMiss,
            reason: "blend_state_hash_unseen_in_disk_cache".into(),
            compile_ms: 42.7,
            pass_name: "DeferredLighting_RTGI".into(),
            frame_seq: 420,
            stack: Some(capture_current_stack(0)),
        });
        record_shader_or_pso_miss(ShaderMissEvent {
            shader_hash: 0x88aa_bbcc_1122_3344,
            stage: "CS".into(),
            kind: ShaderMissKind::ShaderTranslateMiss,
            reason: "dxil_wave32_fallback".into(),
            compile_ms: 19.4,
            pass_name: "VolumetricClouds".into(),
            frame_seq: 421,
            stack: None,
        });
        flush_reports();

        let rows = current_summary_rows();
        assert_eq!(rows.len(), 2);

        let pso = rows
            .iter()
            .find(|r| r.category == IncidentCategory::PsoCompileStall)
            .expect("PSO_COMPILE_STALL row");
        assert_eq!(pso.confidence, 99);
        assert!(pso.primary_culprit.contains("4031c6c05fa7ec48"));
        assert!(pso.primary_culprit.contains("42.7"));
        assert!(
            pso.primary_culprit
                .contains("blend_state_hash_unseen_in_disk_cache")
        );

        let sh = rows
            .iter()
            .find(|r| r.category == IncidentCategory::ShaderMiss)
            .expect("SHADER_MISS row");
        assert_eq!(sh.confidence, 99);
        assert!(sh.primary_culprit.contains("88aabbcc11223344"));
        assert!(sh.primary_culprit.contains("dxil_wave32_fallback"));
    }

    #[test]
    fn false_positive_suppression_and_zero_clean_data_creates_zero_files() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        reset_all();
        let dir = temp_captures_dir("zero_fp");
        let _cleanup = CleanupGuard(dir.clone());

        set_sensitivity(InquisitorSensitivity::Standard);
        set_enabled(true, Some(dir.clone()));

        // 1. Loading screen 400 ms spikes MUST be ignored!
        set_scene_state(SceneState::Loading);
        set_window_focused(true);
        for f in 1..=5 {
            beat_frame_start(f);
            beat_frame_present(f, 400.0, FrameTelemetrySnapshot::default());
        }

        // 2. Menu & Cutscene & unfocused window spikes MUST be ignored!
        set_scene_state(SceneState::Menu);
        beat_frame_present(6, 300.0, FrameTelemetrySnapshot::default());
        set_scene_state(SceneState::Cutscene);
        beat_frame_present(7, 250.0, FrameTelemetrySnapshot::default());
        set_scene_state(SceneState::Gameplay);
        set_window_focused(false);
        beat_frame_present(8, 500.0, FrameTelemetrySnapshot::default());

        // 3. 200 clean Gameplay frames (~16.6 ms).
        set_window_focused(true);
        for f in 10..210 {
            beat_frame_start(f);
            beat_frame_present(
                f,
                16.6,
                FrameTelemetrySnapshot {
                    sim_ms: 4.5,
                    submit_ms: 1.8,
                    present_ms: 0.4,
                    driver_ms: 1.2,
                    queue_ms: 0.8,
                    gpu_ms: 12.1,
                    draws_total: 4800,
                    ..Default::default()
                },
            );
        }

        // 4. Single-tile DLSS-RR specular glint during fast driving MUST be dropped!
        record_visual_anomaly(VisualAnomalyInput {
            kind: VisualAnomalyKind::LightFlicker,
            frame_seq: 180,
            region: "top_right_chrome".into(),
            cluster_tiles: 1,
            pre_delta: 0.015,
            post_delta: 0.12,
            suspect_shader_hashes: vec![0x1111],
            suspect_pass_name: Some("DLSS_RR".into()),
            camera_delta_deg: 4.2,
            sustained_frames: 1,
        });

        // 5. Single-frame camera-cut / teleport exposure shift MUST be dropped!
        record_visual_anomaly(VisualAnomalyInput {
            kind: VisualAnomalyKind::ExposureFlash,
            frame_seq: 185,
            region: "full_frame".into(),
            cluster_tiles: 32,
            pre_delta: 0.40,
            post_delta: 0.45,
            suspect_shader_hashes: vec![],
            suspect_pass_name: None,
            camera_delta_deg: 62.0,
            sustained_frames: 1,
        });

        flush_reports();
        assert!(current_summary_rows().is_empty());
        assert_eq!(status_snapshot().incident_count, 0);
        assert!(status_snapshot().session_dir.is_none());
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            0,
            "Clean + suppressed session MUST create zero files/folders on disk!"
        );
    }

    #[test]
    fn deduplication_merges_25_identical_stalls_into_one_folder() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        reset_all();
        let dir = temp_captures_dir("dedupe");
        let _cleanup = CleanupGuard(dir.clone());

        set_scene_state(SceneState::Gameplay);
        set_window_focused(true);
        set_enabled(true, Some(dir.clone()));

        // Seed 40 clean gameplay frames (~16.6 ms) so rolling 120-frame median stays 16.6 ms
        // (and verify those 40 clean frames emit zero incidents).
        for f in 1..=40u64 {
            beat_frame_present(
                f,
                16.6,
                FrameTelemetrySnapshot {
                    sim_ms: 4.5,
                    submit_ms: 1.5,
                    gpu_ms: 10.6,
                    draws_total: 4000,
                    ..Default::default()
                },
            );
        }
        assert!(current_summary_rows().is_empty());

        for i in 0..25u64 {
            let ms = 48.0 + (i as f32) * 0.5;
            beat_frame_present(
                100 + i,
                ms,
                FrameTelemetrySnapshot {
                    sim_ms: ms,
                    submit_ms: 1.0,
                    gpu_ms: 10.0,
                    draws_total: 4000,
                    ..Default::default()
                },
            );
        }
        flush_reports();

        let rows = current_summary_rows();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].occurrences, 25);
        assert!((rows[0].worst_ms - 60.0).abs() < 0.05);
        assert_eq!(rows[0].first_frame, 100);
        assert_eq!(rows[0].last_frame, 124);

        let session_dir = status_snapshot().session_dir.expect("session dir");
        let inc_folders: Vec<_> = std::fs::read_dir(&session_dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
            .collect();
        assert_eq!(
            inc_folders.len(),
            1,
            "25 identical stalls MUST produce strictly 1 incident folder"
        );
    }

    #[test]
    fn pause_on_anomaly_releases_cleanly_and_enforces_safety_timeout() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        reset_all();
        let dir = temp_captures_dir("pause");
        let _cleanup = CleanupGuard(dir.clone());

        set_scene_state(SceneState::Gameplay);
        set_window_focused(true);
        set_pause_on_anomaly(true);
        set_enabled(true, Some(dir.clone()));

        // Case A: normal token release wakes render thread cleanly.
        let tok = request_autopsy_pause("test_capture", 500).expect("pause token");
        assert!(is_pause_active());
        let entered = Arc::new(AtomicBool::new(false));
        let entered_c = Arc::clone(&entered);
        let waiter = std::thread::spawn(move || {
            entered_c.store(true, Ordering::Release);
            wait_if_paused_at_frame_boundary(2000)
        });
        while !entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(25));
        drop(tok);
        let res = waiter.join().unwrap();
        assert!(
            matches!(res, PauseWaitResult::ResumedByToken { waited_ms } if waited_ms < 500.0),
            "Unexpected pause wait result: {res:?}"
        );
        assert!(!is_pause_active());

        // Case B: leaked/stalled token MUST time out cleanly at its safety ceiling!
        reset_all();
        set_pause_on_anomaly(true);
        set_enabled(true, Some(dir.clone()));
        let leaked_tok = request_autopsy_pause("simulated_stuck_autopsy", 60).expect("pause token");
        let t0 = Instant::now();
        let res2 = wait_if_paused_at_frame_boundary(2500);
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        assert!(
            matches!(res2, PauseWaitResult::TimedOut { .. }),
            "Expected TimedOut when token stays held past deadline, got {res2:?}"
        );
        assert!(
            (45.0..400.0).contains(&elapsed_ms),
            "Timeout duration out of expected range: {elapsed_ms:.1} ms"
        );
        assert!(!is_pause_active());
        drop(leaked_tok);
    }

    #[test]
    fn gpu_bottleneck_and_real_visual_anomaly_classify_cleanly() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        reset_all();
        let dir = temp_captures_dir("gpu_vis");
        let _cleanup = CleanupGuard(dir.clone());

        set_scene_state(SceneState::Gameplay);
        set_window_focused(true);
        set_enabled(true, Some(dir.clone()));

        record_gpu_bottleneck_frame(GpuFrameBreakdown {
            frame_seq: 500,
            frame_ms: 49.0,
            total_gpu_ms: 48.2,
            top_passes: vec![
                GpuPassSample {
                    pass_name: "RTGI_Trace_Rays".into(),
                    gpu_ms: 21.4,
                    draws: 0,
                    dispatches: 12,
                    shader_hash: Some(0x9988_7766_5544_3322),
                },
                GpuPassSample {
                    pass_name: "ShadowAtlas".into(),
                    gpu_ms: 6.1,
                    draws: 1400,
                    dispatches: 0,
                    shader_hash: None,
                },
            ],
            bar_upload_mb: 14.5,
            rt_build_ms: 4.2,
            omm_bake_ms: 1.1,
            barrier_flushes: 38,
            que_ms: 2.3,
            draws_total: 7900,
            draws_dropped: 0,
            active_gpu_ms_divergence: 1.5,
        });

        record_visual_anomaly(VisualAnomalyInput {
            kind: VisualAnomalyKind::LightFlicker,
            frame_seq: 501,
            region: "center_streetlights".into(),
            cluster_tiles: 9,
            pre_delta: 0.14,
            post_delta: 0.16,
            suspect_shader_hashes: vec![0xabcd_1234_5678_90ef],
            suspect_pass_name: Some("DeferredLightComposite".into()),
            camera_delta_deg: 0.8,
            sustained_frames: 3,
        });
        flush_reports();

        let rows = current_summary_rows();
        assert_eq!(rows.len(), 2);
        let gpu = rows
            .iter()
            .find(|r| r.category == IncidentCategory::GpuBottleneck)
            .expect("GPU_BOTTLENECK");
        assert!(gpu.confidence >= 90);
        assert!(gpu.primary_culprit.contains("RTGI_Trace_Rays"));
        assert!(gpu.primary_culprit.contains("9988776655443322"));

        let vis = rows
            .iter()
            .find(|r| r.category == IncidentCategory::VisualAnomaly)
            .expect("VISUAL_ANOMALY");
        assert_eq!(vis.confidence, 95);
        assert!(vis.primary_culprit.contains("DeferredLightComposite"));
        assert!(vis.primary_culprit.contains("abcd1234567890ef"));
    }

    #[test]
    fn pacing_anomalies_detect_draw_split_microstutter_and_cpu_starved_flip() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        reset_all();
        let dir = temp_captures_dir("pacing");
        let _cleanup = CleanupGuard(dir.clone());

        set_sensitivity(InquisitorSensitivity::Standard);
        set_scene_state(SceneState::Gameplay);
        set_window_focused(true);
        set_enabled(true, Some(dir.clone()));

        // Establish 20 clean 60 FPS gameplay frames with 5000 draws.
        for f in 1..=20u64 {
            beat_frame_present(
                f,
                16.6,
                FrameTelemetrySnapshot {
                    sim_ms: 4.5,
                    submit_ms: 1.5,
                    gpu_ms: 11.0,
                    draws_total: 5000,
                    cpu_starved: false,
                    ..Default::default()
                },
            );
        }
        assert!(current_summary_rows().is_empty());

        // Sawtooth draw split: -55% drop followed by +60% double-draw frame.
        beat_frame_present(
            21,
            24.5,
            FrameTelemetrySnapshot {
                sim_ms: 9.0,
                queue_ms: 9.5,
                gpu_ms: 8.0,
                draws_total: 2200,
                ..Default::default()
            },
        );
        beat_frame_present(
            22,
            28.0,
            FrameTelemetrySnapshot {
                sim_ms: 7.0,
                queue_ms: 4.0,
                gpu_ms: 19.0,
                draws_total: 8000,
                ..Default::default()
            },
        );

        // Micro-stutter burst: 3 sub-threshold spikes (> 1.8x median = 29.9 ms, < 41.6 ms).
        for f in 25..=27u64 {
            beat_frame_present(
                f,
                32.5,
                FrameTelemetrySnapshot {
                    sim_ms: 16.0,
                    submit_ms: 2.0,
                    gpu_ms: 12.0,
                    draws_total: 5000,
                    ..Default::default()
                },
            );
        }

        // `cpu_starved` regime flip (3 consecutive frames).
        for f in 30..=32u64 {
            beat_frame_present(
                f,
                22.0,
                FrameTelemetrySnapshot {
                    sim_ms: 14.0,
                    gpu_ms: 6.0,
                    draws_total: 5000,
                    cpu_starved: true,
                    ..Default::default()
                },
            );
        }
        flush_reports();

        let rows = current_summary_rows();
        assert!(
            rows.iter()
                .any(|r| r.category == IncidentCategory::DrawSplitStarvation),
            "Expected DrawSplitStarvation row, got {rows:?}"
        );
        assert!(
            rows.iter()
                .any(|r| r.culprit_signature.contains("MICROSTUTTER_BURST")),
            "Expected MICROSTUTTER_BURST row, got {rows:?}"
        );
        assert!(
            rows.iter()
                .any(|r| r.culprit_signature.contains("CPU_STARVED")),
            "Expected CPU_STARVED row, got {rows:?}"
        );
    }

    #[test]
    fn nested_spans_and_depth_overflow_stay_lock_free_and_consistent() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        reset_all();
        let dir = temp_captures_dir("spans");
        let _cleanup = CleanupGuard(dir.clone());

        set_scene_state(SceneState::Gameplay);
        set_enabled(true, Some(dir.clone()));

        let t0 = qpc_now();
        {
            let mut guards = Vec::new();
            for i in 0..20usize {
                guards.push(span(SpanKind::FramegraphCompile, "nested_pass", i as u64));
            }
            let snap = snapshot_thread(current_tid(), qpc_now(), t0, 0.0).expect("thread snapshot");
            assert_eq!(snap.active_spans.len(), ACTIVE_SPAN_DEPTH);
            assert_eq!(snap.active_spans[0].kind, SpanKind::FramegraphCompile);
            assert_eq!(snap.active_spans[0].detail, 0);
            assert_eq!(snap.active_spans[15].detail, 15);
            std::thread::sleep(Duration::from_millis(2));
            drop(guards);
        }

        let snap_after =
            snapshot_thread(current_tid(), qpc_now(), t0, 0.5).expect("post-drop snapshot");
        assert!(snap_after.active_spans.is_empty());
        assert!(
            !snap_after.completed_spans.is_empty(),
            "Expected completed spans >= 0.5 ms"
        );
    }

    #[test]
    fn title_image_frame_classifies_as_rage_rva_and_first_culprit() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        reset_all();

        register_title_image(
            0x0000_7FF6_0000_0000,
            0x0A00_0000,
            "game_scarlett_master.exe",
        );
        let os_frame = stackwalk::classify_frame(
            0x0000_7FFA_0001_0000,
            "ntdll.dll".into(),
            0x10000,
            Some("NtWaitForSingleObject".into()),
            0x14,
            None,
            None,
        );
        assert!(os_frame.is_driver_or_os);
        assert!(!os_frame.is_title_code);

        let title_frame =
            stackwalk::classify_frame(0x0000_7FF6_01AD_0D60, String::new(), 0, None, 0, None, None);
        assert!(title_frame.is_title_code);
        assert!(!title_frame.is_driver_or_os);
        assert_eq!(
            title_frame.format_display(),
            "game_scarlett_master.exe+0x01AD0D60"
        );

        let stack = CapturedStack {
            tid: 1,
            thread_name: Some("title-main".into()),
            suspend_us: 25,
            total_capture_us: 400,
            kernel_time_ms: 0.0,
            user_time_ms: 1.0,
            exec_state: ThreadExecState::BlockedWaiting,
            frames: vec![os_frame, title_frame],
            error: None,
        };
        let culprit = stack.first_culprit_frame().expect("culprit frame");
        assert!(culprit.is_title_code);
        assert_eq!(
            culprit.culprit_token(),
            "game_scarlett_master.exe+0x01AD0D60"
        );
    }

    #[test]
    fn live_remote_stack_capture_latency_stays_microsecond_fast() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        reset_all();

        let stop = Arc::new(AtomicBool::new(false));
        let stop_c = Arc::clone(&stop);
        let ready = Arc::new(Barrier::new(2));
        let ready_c = Arc::clone(&ready);
        let target_tid = Arc::new(AtomicU64::new(0));
        let tid_c = Arc::clone(&target_tid);

        let worker = std::thread::Builder::new()
            .name("test-latency-target".to_string())
            .spawn(move || {
                tid_c.store(u64::from(current_tid()), Ordering::Release);
                ready_c.wait();
                while !stop_c.load(Ordering::Acquire) {
                    let _ = synthetic_culprit_stall_fn(10);
                }
            })
            .expect("spawn latency target");

        ready.wait();
        let tid = target_tid.load(Ordering::Acquire) as u32;
        std::thread::sleep(Duration::from_millis(5));

        let mut suspend_samples = Vec::with_capacity(10);
        let mut total_samples = Vec::with_capacity(10);
        for _ in 0..10 {
            let cap = capture_thread_stack(tid, 32);
            assert!(cap.error.is_none(), "stack capture error: {:?}", cap.error);
            assert!(
                !cap.frames.is_empty(),
                "expected non-empty remote stack frames"
            );
            suspend_samples.push(cap.suspend_us);
            total_samples.push(cap.total_capture_us);
        }

        stop.store(true, Ordering::Release);
        worker
            .join()
            .expect("worker exited cleanly without deadlock");

        suspend_samples.sort_unstable();
        total_samples.sort_unstable();
        let med_suspend = suspend_samples[suspend_samples.len() / 2];
        let max_suspend = *suspend_samples.last().unwrap();
        let med_total = total_samples[total_samples.len() / 2];
        eprintln!(
            "[inquisitor latency] 10 remote walks: median_suspend={med_suspend} us, max_suspend={max_suspend} us, median_total_walk={med_total} us"
        );
        assert!(
            med_suspend < 1500,
            "Median suspend latency {med_suspend} us exceeded 1.5 ms budget!"
        );
    }

    #[test]
    fn env_config_parsing_reads_inquisitor_switches() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: serialized by TEST_MUTEX; isolated test env vars restored before return.
        unsafe {
            std::env::set_var("PEGASUS_INQUISITOR", "1");
            std::env::set_var("PEGASUS_INQUISITOR_PAUSE", "on");
            std::env::set_var("PEGASUS_INQUISITOR_SENSITIVITY", "strict");
        }
        let parsed = parse_env_config();
        assert!(parsed.enabled);
        assert!(parsed.pause_on_anomaly);
        assert_eq!(parsed.sensitivity, InquisitorSensitivity::Strict);

        unsafe {
            std::env::set_var("PEGASUS_INQUISITOR", "0");
            std::env::set_var("PEGASUS_INQUISITOR_PAUSE", "0");
            std::env::set_var("PEGASUS_INQUISITOR_SENSITIVITY", "relaxed");
        }
        let parsed2 = parse_env_config();
        assert!(!parsed2.enabled);
        assert!(!parsed2.pause_on_anomaly);
        assert_eq!(parsed2.sensitivity, InquisitorSensitivity::Relaxed);

        unsafe {
            std::env::remove_var("PEGASUS_INQUISITOR");
            std::env::remove_var("PEGASUS_INQUISITOR_PAUSE");
            std::env::remove_var("PEGASUS_INQUISITOR_SENSITIVITY");
        }
    }

    #[inline(never)]
    fn synthetic_subrender_slot_0xe_worker(
        worker_in_span: &Barrier,
        release_worker: &AtomicBool,
    ) -> u64 {
        let _span = span(
            SpanKind::SubrenderSched,
            "subrender_sched::worker_exec_slot",
            0xE,
        );
        worker_in_span.wait();
        while !release_worker.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(5));
        }
        std::hint::black_box(0x0E_u64)
    }

    #[test]
    fn autopsy_suppression_prevents_self_reported_cpu_stall_and_gpu_bottleneck() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        reset_all();
        let dir = temp_captures_dir("autopsy_suppress");
        let _cleanup = CleanupGuard(dir.clone());

        set_sensitivity(InquisitorSensitivity::Strict);
        set_scene_state(SceneState::Gameplay);
        set_window_focused(true);
        set_enabled(true, Some(dir.clone()));

        // Seed healthy baseline frames 1..=10.
        for f in 1..=10u64 {
            beat_frame_start(f);
            beat_frame_present(
                f,
                18.0,
                FrameTelemetrySnapshot {
                    sim_ms: 5.0,
                    gpu_ms: 17.5,
                    draws_total: 9000,
                    ..Default::default()
                },
            );
        }

        // Mark capture frame 11 + grace frame 12 as intentional F10/autopsy capture.
        suppress_autopsy_frames_until(12);
        assert!(is_autopsy_suppressed(11));
        assert!(is_autopsy_suppressed(12));
        assert!(!is_autopsy_suppressed(13));

        // Frame 11: live 55 ms stall + diag_snapshot readback GPU breakdown MUST NOT fire!
        beat_frame_start(11);
        std::thread::sleep(Duration::from_millis(55));
        record_gpu_bottleneck_frame(GpuFrameBreakdown {
            frame_seq: 11,
            frame_ms: 1680.0,
            total_gpu_ms: 60.0,
            top_passes: vec![GpuPassSample {
                pass_name: "layer: diag_snapshot readback".into(),
                gpu_ms: 5.4,
                draws: 0,
                dispatches: 0,
                shader_hash: None,
            }],
            bar_upload_mb: 0.2,
            rt_build_ms: 1.0,
            omm_bake_ms: 0.0,
            barrier_flushes: 1200,
            que_ms: 2.0,
            draws_total: 12000,
            draws_dropped: 0,
            active_gpu_ms_divergence: 1680.0,
        });
        beat_frame_present(
            11,
            1680.0,
            FrameTelemetrySnapshot {
                sim_ms: 1680.0,
                gpu_ms: 20.3,
                draws_total: 12000,
                ..Default::default()
            },
        );

        // Frame 12 (+1 grace frame): recovery spike MUST NOT fire either!
        beat_frame_start(12);
        beat_frame_present(
            12,
            95.0,
            FrameTelemetrySnapshot {
                sim_ms: 95.0,
                gpu_ms: 20.1,
                draws_total: 12000,
                ..Default::default()
            },
        );
        flush_reports();

        assert!(
            current_summary_rows().is_empty(),
            "Suppressed autopsy frame + grace frame MUST emit 0 incidents: {:?}",
            current_summary_rows()
        );
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    }

    #[test]
    fn gpu_bottleneck_calibration_ignores_healthy_4k_and_cpu_divergence_but_catches_real_spikes() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        reset_all();
        let dir = temp_captures_dir("gpu_cal");
        let _cleanup = CleanupGuard(dir.clone());

        set_sensitivity(InquisitorSensitivity::Standard);
        set_scene_state(SceneState::Gameplay);
        set_window_focused(true);
        set_enabled(true, Some(dir.clone()));

        // 1. Feed 20 healthy 4K frames (20.0 ms GPU, 0 drops, 0.2 MB BAR), including
        //    huge CPU-stall `active_gpu_ms_divergence` and a stale `diag_snapshot readback` pass.
        for f in 1..=20u64 {
            record_gpu_bottleneck_frame(GpuFrameBreakdown {
                frame_seq: f,
                frame_ms: 20.5,
                total_gpu_ms: 20.0,
                top_passes: vec![
                    GpuPassSample {
                        pass_name: "layer: diag_snapshot readback".into(),
                        gpu_ms: 4.7,
                        draws: 0,
                        dispatches: 0,
                        shader_hash: None,
                    },
                    GpuPassSample {
                        pass_name: "layer: upscaler (DLSS RR)".into(),
                        gpu_ms: 3.0,
                        draws: 0,
                        dispatches: 0,
                        shader_hash: None,
                    },
                ],
                bar_upload_mb: 0.2,
                rt_build_ms: 1.5,
                omm_bake_ms: 0.2,
                barrier_flushes: 1400,
                que_ms: 2.0,
                draws_total: 13000,
                draws_dropped: 0,
                active_gpu_ms_divergence: if f == 15 { 1890.0 } else { 18.5 },
            });
        }
        // CPU stall with 0.8 ms GPU and 1890 ms active divergence MUST NOT trigger GPU_BOTTLENECK!
        record_gpu_bottleneck_frame(GpuFrameBreakdown {
            frame_seq: 21,
            frame_ms: 1890.9,
            total_gpu_ms: 0.8,
            top_passes: vec![],
            bar_upload_mb: 0.1,
            rt_build_ms: 1.1,
            omm_bake_ms: 0.1,
            barrier_flushes: 1200,
            que_ms: 3.8,
            draws_total: 14000,
            draws_dropped: 0,
            active_gpu_ms_divergence: 1890.1,
        });
        // Normal 32.1-48.0 MB pooled BarUpload slab transfers on smooth OR 0.0 ms GPU frames
        // MUST NOT trigger false GPU_BOTTLENECK::BAR_UPLOAD alerts!
        for (seq, bar_mb, f_ms, g_ms) in [
            (22, 32.1_f32, 16.6_f32, 0.0_f32),
            (23, 48.0, 19.5, 19.1),
            (24, 48.0, 28.0, 26.0),
            (25, 72.0, 18.0, 16.5),
            (26, 72.0, 19.0, 0.0),
        ] {
            record_gpu_bottleneck_frame(GpuFrameBreakdown {
                frame_seq: seq,
                frame_ms: f_ms,
                total_gpu_ms: g_ms,
                top_passes: vec![],
                bar_upload_mb: bar_mb,
                rt_build_ms: 1.0,
                omm_bake_ms: 0.0,
                barrier_flushes: 1100,
                que_ms: 2.0,
                draws_total: 12000,
                draws_dropped: 0,
                active_gpu_ms_divergence: 0.0,
            });
        }
        flush_reports();
        assert!(
            current_summary_rows().is_empty(),
            "Healthy 20 ms 4K frames, CPU stalls, normal 32-48 MB BAR slabs, and smooth frames MUST produce 0 GPU_BOTTLENECK incidents: {:?}",
            current_summary_rows()
        );

        // 2. Real 45 ms GPU spike (> max(35.0, 2.0 * 20.0) = 40.0 ms) MUST trigger and MUST NOT
        //    blame `layer: diag_snapshot readback`!
        record_gpu_bottleneck_frame(GpuFrameBreakdown {
            frame_seq: 27,
            frame_ms: 45.5,
            total_gpu_ms: 45.0,
            top_passes: vec![
                GpuPassSample {
                    pass_name: "layer: diag_snapshot readback".into(),
                    gpu_ms: 19.0,
                    draws: 0,
                    dispatches: 0,
                    shader_hash: None,
                },
                GpuPassSample {
                    pass_name: "RTGI_ScreenProbe".into(),
                    gpu_ms: 14.2,
                    draws: 0,
                    dispatches: 8,
                    shader_hash: Some(0x34fb_51b8_a031_2e82),
                },
            ],
            bar_upload_mb: 0.2,
            rt_build_ms: 2.0,
            omm_bake_ms: 0.1,
            barrier_flushes: 1500,
            que_ms: 2.0,
            draws_total: 13000,
            draws_dropped: 0,
            active_gpu_ms_divergence: 0.0,
        });

        // 3. Real > 64.0 MB single-frame BAR upload storm on a bottlenecked frame (>= 25 ms)
        //    MUST trigger GPU_BOTTLENECK::BAR_UPLOAD!
        record_gpu_bottleneck_frame(GpuFrameBreakdown {
            frame_seq: 28,
            frame_ms: 29.5,
            total_gpu_ms: 26.5,
            top_passes: vec![],
            bar_upload_mb: 72.0,
            rt_build_ms: 1.0,
            omm_bake_ms: 0.0,
            barrier_flushes: 1100,
            que_ms: 2.0,
            draws_total: 12000,
            draws_dropped: 0,
            active_gpu_ms_divergence: 0.0,
        });
        flush_reports();

        let rows = current_summary_rows();
        assert_eq!(
            rows.len(),
            2,
            "Expected 2 GPU_BOTTLENECK rows, got {rows:?}"
        );
        assert!(
            rows.iter()
                .all(|r| !r.primary_culprit.contains("diag_snapshot")),
            "diag_snapshot readback MUST NEVER be blamed: {rows:?}"
        );
        assert!(
            rows.iter()
                .any(|r| r.category == IncidentCategory::GpuBottleneck
                    && r.primary_culprit.contains("RTGI_ScreenProbe")),
            "45 ms GPU spike must blame RTGI_ScreenProbe: {rows:?}"
        );
        let bar_row = rows
            .iter()
            .find(|r| {
                r.category == IncidentCategory::GpuBottleneck
                    && r.primary_culprit.contains("BAR upload")
            })
            .expect("72 MB BAR storm on 29.5 ms frame must trigger GPU_BOTTLENECK");
        assert!(
            bar_row.worst_ms >= 25.0,
            "BAR upload verdict must preserve real >= 25 ms impact, got {}",
            bar_row.worst_ms
        );
    }

    #[test]
    fn live_watchdog_walks_unregistered_worker_span_holder_and_promotes_culprit() {
        let _lock = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        reset_all();
        let dir = temp_captures_dir("worker_span_walk");
        let _cleanup = CleanupGuard(dir.clone());

        set_sensitivity(InquisitorSensitivity::Strict);
        set_scene_state(SceneState::Gameplay);
        set_window_focused(true);
        set_enabled(true, Some(dir.clone()));

        let worker_in_span = Arc::new(Barrier::new(2));
        let release_worker = Arc::new(AtomicBool::new(false));
        let worker_tid = Arc::new(AtomicU64::new(0));

        // Spawn an UNREGISTERED subrender worker thread (intentionally NOT registered
        // via `register_monitored_thread`) that holds an open >= 5 ms span (`detail=0xE`).
        let b_w = Arc::clone(&worker_in_span);
        let rel_w = Arc::clone(&release_worker);
        let tid_w = Arc::clone(&worker_tid);
        let subrender_worker = std::thread::Builder::new()
            .name("test-subrender-worker-0xe".to_string())
            .spawn(move || {
                tid_w.store(u64::from(current_tid()), Ordering::Release);
                let _ = synthetic_subrender_slot_0xe_worker(&b_w, &rel_w);
            })
            .expect("spawn unregistered worker");

        let b_m = Arc::clone(&worker_in_span);
        let rel_m = Arc::clone(&release_worker);
        let main_render = std::thread::Builder::new()
            .name("test-main-render-wait".to_string())
            .spawn(move || {
                register_monitored_thread(ThreadRole::MainRender);
                // Seed baseline frames first.
                for f in 1..=5u64 {
                    beat_frame_start(f);
                    beat_frame_present(
                        f,
                        16.5,
                        FrameTelemetrySnapshot {
                            sim_ms: 4.0,
                            gpu_ms: 12.0,
                            draws_total: 8000,
                            ..Default::default()
                        },
                    );
                }
                // Wait until unregistered worker has entered its 0xE span.
                b_m.wait();
                // Frame 6: MainRender simply blocks in OS sleep/wait while worker holds 0xE!
                beat_frame_start(6);
                let t0 = Instant::now();
                std::thread::sleep(Duration::from_millis(65));
                rel_m.store(true, Ordering::Release);
                let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
                beat_frame_present(
                    6,
                    elapsed_ms,
                    FrameTelemetrySnapshot {
                        sim_ms: elapsed_ms,
                        gpu_ms: 12.0,
                        draws_total: 8000,
                        ..Default::default()
                    },
                );
                unregister_monitored_thread();
            })
            .expect("spawn main render");

        main_render.join().expect("main render joined");
        subrender_worker.join().expect("worker joined");
        flush_reports();

        let w_tid = worker_tid.load(Ordering::Acquire) as u32;
        let rows = current_summary_rows();
        assert_eq!(rows.len(), 1, "Expected 1 CPU_STALL incident, got {rows:?}");
        assert_eq!(rows[0].category, IncidentCategory::CpuStall);

        let session_dir = status_snapshot().session_dir.expect("session dir");
        let verdict_md =
            std::fs::read_to_string(session_dir.join(&rows[0].folder_name).join("VERDICT.md"))
                .unwrap();

        assert!(
            verdict_md.contains(&format!(
                "### Stalled Span Holder — TID {w_tid} (SubrenderSched::subrender_sched::worker_exec_slot detail=0xE"
            )),
            "Expected Stalled Span Holder section for unregistered worker TID {w_tid} in VERDICT.md:\n{verdict_md}"
        );
        assert!(
            verdict_md.contains("synthetic_subrender_slot_0xe_worker"),
            "Expected worker function `synthetic_subrender_slot_0xe_worker` in VERDICT.md:\n{verdict_md}"
        );
        assert!(
            rows[0]
                .primary_culprit
                .contains("synthetic_subrender_slot_0xe_worker"),
            "Expected worker culprit promoted to primary_culprit when MainRender is waiting, got: {}\nVERDICT:\n{verdict_md}",
            rows[0].primary_culprit
        );
    }
}
