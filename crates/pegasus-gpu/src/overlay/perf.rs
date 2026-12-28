//! PegasusVI Obsidian & Gold performance HUD overlay (`Mini`, `Simple`, `Medium`, `Extended`).
//!
//! Toggled live via `F2` (`PEGASUS_PERF_OVERLAY=1`), cycled via `Shift+F2`
//! (`PEGASUS_OVERLAY_STYLE=mini|simple|medium|extended`), and configurable from the
//! `F1` Settings menu. When hidden, [`frame`] checks a single atomic epoch and
//! returns immediately with zero allocation or lock traffic.

use std::sync::atomic::{self, Ordering};

/// Performance HUD detail preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)] // compact atomic storage
pub enum OverlayStyle {
    Simple = 0,
    Medium = 1,
    #[default]
    Extended = 2,
    Mini = 3,
}

impl OverlayStyle {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Simple,
            1 => Self::Medium,
            3 => Self::Mini,
            _ => Self::Extended,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "simple" | "minimal" => Some(Self::Simple),
            "1" | "medium" | "med" => Some(Self::Medium),
            "2" | "extended" | "ext" | "full" => Some(Self::Extended),
            "3" | "mini" | "compact" => Some(Self::Mini),
            _ => None,
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Mini => Self::Simple,
            Self::Simple => Self::Medium,
            Self::Medium => Self::Extended,
            Self::Extended => Self::Mini,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Simple => "simple",
            Self::Medium => "medium",
            Self::Extended => "extended",
            Self::Mini => "mini",
        }
    }
}

const EPOCH_UNINIT: u32 = u32::MAX;
const STYLE_UNINIT: u8 = u8::MAX;

/// Visibility epoch counter: odd values indicate the HUD is visible.
static VISIBILITY_EPOCH: atomic::AtomicU32 = atomic::AtomicU32::new(EPOCH_UNINIT);
static ACTIVE_STYLE: atomic::AtomicU8 = atomic::AtomicU8::new(STYLE_UNINIT);
static STYLE_REVISION: atomic::AtomicU32 = atomic::AtomicU32::new(0);

fn current_epoch() -> u32 {
    let val = VISIBILITY_EPOCH.load(Ordering::Acquire);
    if val != EPOCH_UNINIT {
        return val;
    }
    let env_val = pegasus_core::env::var("PEGASUS_PERF_OVERLAY").ok();
    let enabled = env_val.is_some_and(|v| {
        !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "" | "0" | "false" | "off"
        )
    });
    let _ = VISIBILITY_EPOCH.compare_exchange(
        EPOCH_UNINIT,
        u32::from(enabled),
        Ordering::AcqRel,
        Ordering::Acquire,
    );
    VISIBILITY_EPOCH.load(Ordering::Acquire)
}

/// Returns the active HUD style (`Simple`, `Medium`, or `Extended`).
pub fn style() -> OverlayStyle {
    let raw = ACTIVE_STYLE.load(Ordering::Acquire);
    if raw != STYLE_UNINIT {
        return OverlayStyle::from_u8(raw);
    }
    let resolved = pegasus_core::env::var("PEGASUS_OVERLAY_STYLE")
        .ok()
        .and_then(|v| OverlayStyle::parse(&v))
        .unwrap_or(OverlayStyle::Extended);
    let _ = ACTIVE_STYLE.compare_exchange(
        STYLE_UNINIT,
        resolved as u8,
        Ordering::AcqRel,
        Ordering::Acquire,
    );
    OverlayStyle::from_u8(ACTIVE_STYLE.load(Ordering::Acquire))
}

/// Switches the active HUD style immediately.
pub fn set_style(next: OverlayStyle) {
    let _ = style();
    let _guard = telemetry::lock_collector();
    ACTIVE_STYLE.store(next as u8, Ordering::Release);
    STYLE_REVISION.fetch_add(1, Ordering::AcqRel);
}

/// Cycles `Simple -> Medium -> Extended -> Simple` live, showing the HUD if hidden.
pub fn cycle_style() -> OverlayStyle {
    let cur_epoch = current_epoch();
    let cur_style = style();
    let _guard = telemetry::lock_collector();
    if cur_epoch.is_multiple_of(2) {
        VISIBILITY_EPOCH.fetch_add(1, Ordering::AcqRel);
    }
    let next = cur_style.next();
    ACTIVE_STYLE.store(next as u8, Ordering::Release);
    STYLE_REVISION.fetch_add(1, Ordering::AcqRel);
    next
}

/// Returns whether the F2 performance HUD is currently visible.
pub fn is_shown() -> bool {
    !current_epoch().is_multiple_of(2)
}

/// Explicitly shows or hides the F2 performance HUD.
pub fn set_shown(show: bool) {
    let _ = current_epoch();
    let _guard = telemetry::lock_collector();
    let visible = !VISIBILITY_EPOCH.load(Ordering::Acquire).is_multiple_of(2);
    if visible != show {
        let updated = VISIBILITY_EPOCH
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1);
        if updated.is_multiple_of(2) {
            crate::overlay::clear_corner_card();
        }
    }
}

/// Toggles the F2 performance HUD visibility.
pub fn toggle_hud() {
    // flip visibility epoch
    let _ = current_epoch();
    let _guard = telemetry::lock_collector();
    let updated = VISIBILITY_EPOCH
        .fetch_add(1, Ordering::AcqRel)
        .wrapping_add(1);
    if updated.is_multiple_of(2) {
        crate::overlay::clear_corner_card();
    }
}

/// Cumulative swap-chain presents (native frames plus generated frames).
static TOTAL_PRESENTS: atomic::AtomicU64 = atomic::AtomicU64::new(0);

/// Increments the swap-chain present counter.
pub(crate) fn count_present() {
    TOTAL_PRESENTS.fetch_add(1, Ordering::Relaxed);
}

/// Latest 1 Hz GPU / submission metrics packed as `f32` bits (`u32::MAX` = NaN/uninitialized).
static GPU_BUSY_BITS: atomic::AtomicU32 = atomic::AtomicU32::new(u32::MAX);
static COPYBACK_BITS: atomic::AtomicU32 = atomic::AtomicU32::new(u32::MAX);
static DRAWS_BITS: atomic::AtomicU32 = atomic::AtomicU32::new(u32::MAX);
static DROPPED_BITS: atomic::AtomicU32 = atomic::AtomicU32::new(u32::MAX);

/// Latest 1 Hz Frame-Graph per-frame metrics packed as `f32` bits (`u32::MAX` = uninit).
static FG_WAVES_BITS: atomic::AtomicU32 = atomic::AtomicU32::new(u32::MAX);
static FG_PAR_LISTS_BITS: atomic::AtomicU32 = atomic::AtomicU32::new(u32::MAX);
static FG_DRAWS_SAVED_BITS: atomic::AtomicU32 = atomic::AtomicU32::new(u32::MAX);
static FG_RT_FUSED_BITS: atomic::AtomicU32 = atomic::AtomicU32::new(u32::MAX);

/// Publishes the latest 1-second GPU busy, copyback, draw-call, and dropped-draw rates.
pub(crate) fn second(busy_percent: f64, copyback_mb: f64, draws: f64, dropped: f64) {
    GPU_BUSY_BITS.store((busy_percent as f32).to_bits(), Ordering::Relaxed);
    COPYBACK_BITS.store((copyback_mb as f32).to_bits(), Ordering::Relaxed);
    DRAWS_BITS.store((draws as f32).to_bits(), Ordering::Relaxed);
    DROPPED_BITS.store((dropped as f32).to_bits(), Ordering::Relaxed);
}

/// Publishes the latest 1-second Frame-Graph per-frame telemetry rates.
pub(crate) fn second_framegraph(waves: f64, par_lists: f64, draws_saved: f64, rt_fused: f64) {
    FG_WAVES_BITS.store((waves as f32).to_bits(), Ordering::Relaxed);
    FG_PAR_LISTS_BITS.store((par_lists as f32).to_bits(), Ordering::Relaxed);
    FG_DRAWS_SAVED_BITS.store((draws_saved as f32).to_bits(), Ordering::Relaxed);
    FG_RT_FUSED_BITS.store((rt_fused as f32).to_bits(), Ordering::Relaxed);
}

pub(crate) use telemetry::on_frame as frame;
#[cfg(test)]
pub(crate) use telemetry::sample_card;

mod telemetry {
    use std::collections::VecDeque;
    use std::sync::{Mutex, MutexGuard};
    use std::time::{Duration, Instant};

    use super::super::{Card, Line, Piece, PillSegment, RowStyle, Shade, StageLegendItem};
    use super::{
        COPYBACK_BITS, DRAWS_BITS, DROPPED_BITS, FG_DRAWS_SAVED_BITS, FG_PAR_LISTS_BITS,
        FG_RT_FUSED_BITS, FG_WAVES_BITS, GPU_BUSY_BITS, Ordering, OverlayStyle, STYLE_REVISION,
        TOTAL_PRESENTS, VISIBILITY_EPOCH, current_epoch, style,
    };
    use crate::hostmem;
    use crate::hud_telemetry::{
        self, HeapPressureTier, PipelineLatencySmoother, PipelineLatencySnapshot, STAGE_COLOURS,
        STAGE_LABELS, ShaderHeapSnapshot,
    };

    const COLS_SIMPLE: u16 = 34;
    const COLS_EXTENDED: u16 = 38;
    const HISTORY_CAP: usize = 160;
    const REDRAW_PERIOD: Duration = Duration::from_millis(250);
    const FPS_WINDOW_MS: f32 = 1000.0;
    const LOWS_WINDOW_MS: f32 = 60_000.0;
    const LOWS_MIN_FRAMES: usize = 100;
    /// Frame-gap threshold (ms) treated as an Alt-Tab / OS modal / pause discontinuity
    /// excluded from the live F2 HUD `1% low` / `LONGEST` rolling window.
    const FOCUS_GAP_THRESHOLD_MS: f64 = 417.0;
    /// Number of settle frames skipped after a `> FOCUS_GAP_THRESHOLD_MS` focus-regain spike.
    const FOCUS_REGAIN_SETTLE_FRAMES: u8 = 3;
    const PRESENT_WINDOW: usize = 5;
    const MIN_POOL_BYTES: u64 = 64 << 20;
    const MAX_POOL_ROWS: usize = 5;

    const ALERT_CRIMSON: [u8; 3] = [224, 108, 98];
    const GENERATED_MINT: [u8; 3] = [126, 201, 154];
    const FRAMETIME_GRAPH_CEIL_MS: f32 = 50.0;
    const GRAPH_FRAMETIME_COLOUR: [u8; 3] = [223, 175, 94];
    const GRAPH_FPS_COLOUR: [u8; 3] = [223, 175, 94];
    const GRAPH_CPU_COLOUR: [u8; 3] = [217, 120, 85];
    const GRAPH_RAM_COLOUR: [u8; 3] = [229, 200, 139];
    const GRAPH_VRAM_COLOUR: [u8; 3] = [116, 190, 148];

    const FREE_POOL: [u8; 3] = [118, 138, 168];
    const OTHER_POOL: [u8; 3] = [150, 142, 130];
    const UNNAMED_POOL: [u8; 3] = [104, 96, 86];
    const SHADER_GFX_COLOUR: [u8; 3] = [112, 172, 240];
    const SHADER_CMP_COLOUR: [u8; 3] = [188, 142, 232];
    const SHADER_WARN_COLOUR: [u8; 3] = [251, 191, 36];

    pub(super) struct TelemetrySnapshot {
        pub(super) fps: Option<f32>,
        pub(super) fg_shown_fps: Option<f64>,
        pub(super) frame_time_ms: Option<f32>,
        pub(super) low_1pct_ms: Option<f32>,
        pub(super) low_01pct_ms: Option<f32>,
        pub(super) longest_ms: Option<f32>,
        pub(super) console: &'static str,
        pub(super) build_sha: &'static str,
        pub(super) scene: Option<[u32; 2]>,
        pub(super) output: Option<[u32; 2]>,
        pub(super) upscaler: u32,
        pub(super) upscaler_scale: f32,
        pub(super) fsr_version: Option<String>,
        pub(super) fg_each: u32,
        pub(super) fg_generator: Option<&'static str>,
        pub(super) frame_warp_hud: Option<(String, bool)>,
        pub(super) sentinel_hud: Option<(String, bool)>,
        pub(super) inquisitor_hud: Option<(String, bool)>,
        pub(super) rt_active: bool,
        pub(super) rt_tier: u64,
        pub(super) rt_vram_bytes: u64,
        pub(super) gpu_busy: Option<f32>,
        pub(super) copyback_mb: Option<f32>,
        pub(super) draws: Option<f32>,
        pub(super) dropped: Option<f32>,
        pub(super) fg_graph_enabled: bool,
        pub(super) fg_waves: Option<f32>,
        pub(super) fg_par_lists: Option<f32>,
        pub(super) fg_draws_saved: Option<f32>,
        pub(super) fg_rt_fused: Option<f32>,
        pub(super) game_ram_bytes: u64,
        pub(super) vram_used: Option<u64>,
        pub(super) vram_target: Option<u64>,
        pub(super) vram_budget: Option<u64>,
        pub(super) resident_hud: Option<(String, bool)>,
        pub(super) hyperion_hud: Option<(String, bool)>,
        pub(super) shared_used: Option<u64>,
        pub(super) shared_budget: Option<u64>,
        pub(super) pools: Vec<(String, u64, [u8; 3], bool)>,
        pub(super) pools_unnamed: u64,
        pub(super) cpu_game_pct: f64,
        pub(super) cpu_pc_pct: f64,
        pub(super) free_ram: u64,
        pub(super) total_ram: u64,
        pub(super) commit_left: u64,
        pub(super) pipelines_ready: u64,
        pub(super) pipelines_making: u64,
        pub(super) pipelines_waiting: u64,
        pub(super) pipeline_latency: PipelineLatencySnapshot,
        pub(super) shader_heap: ShaderHeapSnapshot,
        pub(super) specs: [String; 4],
        pub(super) fps_ceiling: u32,
        pub(super) hist_frametime: Vec<u8>,
        pub(super) hist_fps: Vec<u8>,
        pub(super) hist_cpu: Vec<u8>,
        pub(super) hist_ram: Vec<u8>,
        pub(super) hist_vram: Vec<u8>,
    }

    pub(super) struct Collector {
        epoch: u32,
        style_rev: u32,
        prev_tick: Instant,
        recent_ms: VecDeque<f32>,
        window_60s: VecDeque<f32>,
        window_60s_sum: f32,
        focus_settle_remaining: u8,
        last_redraw: Option<Instant>,
        present_marks: VecDeque<(Instant, u64)>,
        prev_cpu: Option<((u64, u64, u64), Instant)>,
        latency_smoother: PipelineLatencySmoother,
        hist_fps: VecDeque<u8>,
        hist_cpu: VecDeque<u8>,
        hist_ram: VecDeque<u8>,
        hist_vram: VecDeque<u8>,
    }

    static COLLECTOR: Mutex<Option<Collector>> = Mutex::new(None);

    pub(super) fn lock_collector() -> MutexGuard<'static, Option<Collector>> {
        COLLECTOR
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    pub(crate) fn on_frame() {
        if current_epoch().is_multiple_of(2) {
            return;
        }
        let mut guard = lock_collector();
        let epoch = VISIBILITY_EPOCH.load(Ordering::Acquire);
        if epoch.is_multiple_of(2) {
            return;
        }
        let rev = STYLE_REVISION.load(Ordering::Acquire);
        let now = Instant::now();
        if guard.as_ref().is_none_or(|c| c.epoch != epoch) {
            *guard = Some(Collector {
                epoch,
                style_rev: rev,
                prev_tick: now,
                recent_ms: VecDeque::with_capacity(HISTORY_CAP + 1),
                window_60s: VecDeque::with_capacity(256),
                window_60s_sum: 0.0,
                focus_settle_remaining: 0,
                last_redraw: None,
                present_marks: VecDeque::with_capacity(PRESENT_WINDOW + 1),
                prev_cpu: Some((sample_cpu_ticks(), now)),
                latency_smoother: PipelineLatencySmoother::new(),
                hist_fps: VecDeque::with_capacity(HISTORY_CAP + 1),
                hist_cpu: VecDeque::with_capacity(HISTORY_CAP + 1),
                hist_ram: VecDeque::with_capacity(HISTORY_CAP + 1),
                hist_vram: VecDeque::with_capacity(HISTORY_CAP + 1),
            });
        }
        let col = guard.as_mut().expect("collector present");
        if col.last_redraw.is_some() {
            let dt_ms = now.duration_since(col.prev_tick).as_secs_f32() * 1000.0;
            col.recent_ms.push_back(dt_ms);
            if col.recent_ms.len() > HISTORY_CAP {
                col.recent_ms.pop_front();
            }
            push_lows_sample(
                &mut col.window_60s,
                &mut col.window_60s_sum,
                &mut col.focus_settle_remaining,
                dt_ms,
            );
        }
        col.prev_tick = now;

        let style_changed = col.style_rev != rev;
        if !style_changed
            && col
                .last_redraw
                .is_some_and(|t| now.duration_since(t) < REDRAW_PERIOD)
        {
            return;
        }
        col.style_rev = rev;
        col.last_redraw = Some(now);
        col.present_marks
            .push_back((now, TOTAL_PRESENTS.load(Ordering::Relaxed)));
        if col.present_marks.len() > PRESENT_WINDOW {
            col.present_marks.pop_front();
        }
        let active_style = style();
        let snap = col.capture_snapshot(now);
        super::super::pin_corner_card(build_panel(active_style, &snap));
    }

    /// Records a single frame delta into the F2 HUD rolling `1% low` / `LONGEST` ring,
    /// discarding Alt-Tab / OS modal gaps exceeding [`FOCUS_GAP_THRESHOLD_MS`] plus the next
    /// [`FOCUS_REGAIN_SETTLE_FRAMES`] settle frames without altering raw `frametimes.csv`.
    /// Returns `true` if the sample was admitted into the rolling window.
    fn push_lows_sample(
        window_60s: &mut VecDeque<f32>,
        window_60s_sum: &mut f32,
        focus_settle_remaining: &mut u8,
        dt_ms: f32,
    ) -> bool {
        if f64::from(dt_ms) > FOCUS_GAP_THRESHOLD_MS {
            *focus_settle_remaining = FOCUS_REGAIN_SETTLE_FRAMES;
            return false;
        }
        if *focus_settle_remaining > 0 {
            *focus_settle_remaining -= 1;
            return false;
        }
        window_60s.push_back(dt_ms);
        *window_60s_sum += dt_ms;
        while window_60s.len() > 1 && (*window_60s_sum - window_60s[0]) >= LOWS_WINDOW_MS {
            *window_60s_sum -= window_60s.pop_front().unwrap_or(0.0);
        }
        true
    }

    pub(super) fn push_ring(ring: &mut VecDeque<u8>, norm_0_to_1: f64) {
        if ring.len() >= HISTORY_CAP {
            ring.pop_front();
        }
        let v = (norm_0_to_1.clamp(0.0, 1.0) * 255.0).round() as u8;
        ring.push_back(v);
    }

    /// Encodes the raw per-frame `recent_ms` ring (`0..=FRAMETIME_GRAPH_CEIL_MS`) into
    /// `0..=255` strip-graph samples without temporal averaging so period-2 sawtooth
    /// oscillations and single-frame hitches stay immediately visible.
    fn encode_frametime_history(recent_ms: &VecDeque<f32>) -> Vec<u8> {
        recent_ms
            .iter()
            .map(|&ms| {
                if !ms.is_finite() || ms <= 0.0 {
                    0
                } else {
                    ((ms / FRAMETIME_GRAPH_CEIL_MS).clamp(0.0, 1.0) * 255.0).round() as u8
                }
            })
            .collect()
    }

    fn sample_cpu_ticks() -> (u64, u64, u64) {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcess, GetProcessTimes, GetSystemTimes,
        };
        let to_u64 =
            |ft: FILETIME| (u64::from(ft.dwHighDateTime) << 32) | u64::from(ft.dwLowDateTime);
        let zero = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let (mut c, mut e, mut k, mut u) = (zero, zero, zero, zero);
        // SAFETY: valid handle and writable FILETIME pointers.
        unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) };
        let (mut idle, mut sk, mut su) = (zero, zero, zero);
        // SAFETY: writable FILETIME pointers.
        unsafe { GetSystemTimes(&mut idle, &mut sk, &mut su) };
        (to_u64(k) + to_u64(u), to_u64(idle), to_u64(sk) + to_u64(su))
    }

    fn compute_cpu_pct(
        before: (u64, u64, u64),
        now: (u64, u64, u64),
        secs: f64,
        threads: f64,
    ) -> (f64, f64) {
        let proc_secs = now.0.saturating_sub(before.0) as f64 / 1e7;
        let game = 100.0 * proc_secs / (secs * threads).max(1e-9);
        let idle_dt = now.1.saturating_sub(before.1) as f64;
        let total_dt = now.2.saturating_sub(before.2) as f64;
        let pc = if total_dt > 0.0 {
            100.0 * (total_dt - idle_dt) / total_dt
        } else {
            0.0
        };
        (game.clamp(0.0, 100.0), pc.clamp(0.0, 100.0))
    }

    fn query_sys_memory() -> (u64, u64, u64) {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: POD struct zero-initialized before setting dwLength.
        let mut msx: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        msx.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: properly sized MEMORYSTATUSEX pointer.
        if unsafe { GlobalMemoryStatusEx(&mut msx) } != 0 {
            let (total, avail) = pegasus_core::sim::clamp_physical_ram_for_process(
                msx.ullTotalPhys,
                msx.ullAvailPhys,
                crate::host::resident_private_bytes(),
            );
            let avail_pf = pegasus_core::sim::clamp_avail_pagefile_for_process(
                msx.ullAvailPageFile,
                msx.ullTotalPageFile,
                msx.ullTotalPhys,
                crate::host::commit_bytes(),
            );
            (avail, total, avail_pf)
        } else {
            (0, 0, 0)
        }
    }

    fn pool_colour(kind: hostmem::HostPool) -> [u8; 3] {
        use hostmem::HostPool;
        match kind {
            HostPool::Streamed => [112, 172, 240],
            HostPool::Textures => [232, 152, 86],
            HostPool::Copies => [126, 201, 154],
            HostPool::FedHeap => [230, 196, 100],
            HostPool::Geometry => [188, 142, 232],
            HostPool::RayTracing => [228, 114, 128],
            HostPool::Bind => [106, 198, 198],
            HostPool::FrameGen => [224, 142, 196],
            HostPool::Sharpen => [146, 214, 170],
            HostPool::Upload => [176, 198, 108],
            HostPool::ReadBack => [204, 168, 130],
            HostPool::Diagnostics => [168, 168, 198],
            HostPool::AliasPool => [216, 218, 128],
        }
    }

    impl Collector {
        fn capture_snapshot(&mut self, now: Instant) -> TelemetrySnapshot {
            // Sample together before collecting system stats. Suppress a torn
            // provider change instead of attributing an old count to XeSS.
            let provider = crate::dlssfg::active_provider();
            let extra = crate::dlssfg::extra_frames();
            let (fg_generator, fg_each) = match provider {
                Some(p) if extra > 0 && provider == crate::dlssfg::active_provider() => {
                    (Some(p.label()), extra)
                }
                _ => (None, 0),
            };
            let fg_shown_fps = match (self.present_marks.front(), self.present_marks.back()) {
                (Some(&(t0, p0)), Some(&(t1, p1))) if fg_each > 0 && t1 > t0 => {
                    let dt = t1.duration_since(t0).as_secs_f64();
                    Some((p1.saturating_sub(p0)) as f64 / dt)
                }
                _ => None,
            };

            let (mut sample_cnt, mut total_ms) = (0u32, 0.0f32);
            for &dt in self.recent_ms.iter().rev() {
                if total_ms >= FPS_WINDOW_MS {
                    break;
                }
                sample_cnt += 1;
                total_ms += dt;
            }
            let fps =
                (sample_cnt > 0 && total_ms > 0.0).then(|| sample_cnt as f32 * 1000.0 / total_ms);
            let frame_time_ms = (sample_cnt > 0).then(|| total_ms / sample_cnt as f32);

            let mut sorted_desc: Vec<f32> = self.window_60s.iter().copied().collect();
            sorted_desc.sort_by(|lhs, rhs| rhs.total_cmp(lhs));
            let percentile_avg = |frac: f32| {
                let top_n = ((sorted_desc.len() as f32 * frac).ceil() as usize).max(1);
                sorted_desc[..top_n].iter().sum::<f32>() / top_n as f32
            };
            let (low_1pct_ms, low_01pct_ms, longest_ms) = if sorted_desc.len() >= LOWS_MIN_FRAMES {
                (
                    Some(percentile_avg(0.01)),
                    Some(percentile_avg(0.001)),
                    Some(sorted_desc[0]),
                )
            } else {
                (None, None, None)
            };

            let threads = std::thread::available_parallelism().map_or(1, |c| c.get()) as f64;
            let cpu_now = sample_cpu_ticks();
            let (cpu_game_pct, cpu_pc_pct) = match self.prev_cpu.replace((cpu_now, now)) {
                Some((prev_ticks, prev_at)) => compute_cpu_pct(
                    prev_ticks,
                    cpu_now,
                    now.saturating_duration_since(prev_at).as_secs_f64(),
                    threads,
                ),
                None => (0.0, 0.0),
            };
            let (free_ram, total_ram, commit_left) = query_sys_memory();
            let game_ram_bytes = crate::host::resident_private_bytes();

            let load_f32 = |atom: &super::atomic::AtomicU32| {
                let val = f32::from_bits(atom.load(Ordering::Relaxed));
                (!val.is_nan()).then_some(val)
            };
            let gpu_busy = load_f32(&GPU_BUSY_BITS);
            let copyback_mb = load_f32(&COPYBACK_BITS);
            let draws = load_f32(&DRAWS_BITS);
            let dropped = load_f32(&DROPPED_BITS);
            let fg_graph_enabled = pegasus_framegraph::framegraph_enabled();
            let (fg_waves, fg_par_lists, fg_draws_saved, fg_rt_fused) = if fg_graph_enabled {
                (
                    load_f32(&FG_WAVES_BITS),
                    load_f32(&FG_PAR_LISTS_BITS),
                    load_f32(&FG_DRAWS_SAVED_BITS),
                    load_f32(&FG_RT_FUSED_BITS),
                )
            } else {
                (None, None, None, None)
            };

            let mem_groups = crate::host::host().and_then(|host| host.video_memory_groups());
            let (vram_budget, vram_used, shared_budget, shared_used) = match mem_groups {
                Some([local, shared]) => (
                    Some(local[0]),
                    Some(local[1]),
                    Some(shared[0]),
                    Some(shared[1]),
                ),
                None => (None, None, None, None),
            };
            let vram_target =
                vram_budget.map(|b| crate::cardmem::figures().map_or(b, |f| f.working_ceiling()));

            let acct = hostmem::read_ledger();
            let rt_vram_bytes = acct.pools[hostmem::HostPool::RayTracing as usize]
                [hostmem::MemoryPlace::Vram as usize];
            let mut pools: Vec<(String, u64, [u8; 3], bool)> = acct
                .largest(hostmem::MemoryPlace::Vram)
                .into_iter()
                .map(|(p, bytes)| (p.label().to_owned(), bytes, pool_colour(p), false))
                .collect();
            if acct.free_bytes[hostmem::MemoryPlace::Vram as usize] > 0 {
                pools.push((
                    pegasus_core::i18n::text("perf.heaps_free").to_owned(),
                    acct.free_bytes[hostmem::MemoryPlace::Vram as usize],
                    FREE_POOL,
                    false,
                ));
            }
            pools.sort_by_key(|p| std::cmp::Reverse(p.1));
            let named = acct.total(hostmem::MemoryPlace::Vram);
            let pools_unnamed = vram_used.unwrap_or(0).saturating_sub(named);

            let target_fps = crate::frame::target_fps();
            let fps_ceiling = if crate::frame::is_uncapped() || target_fps == 0 || target_fps > 60 {
                120
            } else {
                60
            };

            let fps_norm = f64::from(fps.unwrap_or(0.0)) / f64::from(fps_ceiling);
            let ram_norm = if total_ram > 0 {
                game_ram_bytes as f64 / total_ram as f64
            } else {
                0.0
            };
            let vram_norm = match (vram_used, vram_budget) {
                (Some(u), Some(b)) if b > 0 => u as f64 / b as f64,
                _ => 0.0f64,
            };
            push_ring(&mut self.hist_fps, fps_norm);
            push_ring(&mut self.hist_cpu, cpu_game_pct / 100.0);
            push_ring(&mut self.hist_ram, ram_norm);
            push_ring(&mut self.hist_vram, vram_norm);

            let [rw, rh, ow, oh] = crate::dlss::last_sizes();
            let upscaler = crate::dlss::active_backend();
            let upscaler_scale = crate::dlss::active_scale();
            let pres = crate::host::present_size();
            let output = if ow > 0 && oh > 0 {
                Some([ow, oh])
            } else if pres[0] > 0 && pres[1] > 0 {
                Some(pres)
            } else {
                None
            };
            let scene = if rw > 0 && rh > 0 {
                Some([rw, rh])
            } else if !matches!(upscaler, crate::dlss::OWN | crate::dlss::XESS)
                && let Some(out) = output
            {
                let (sw, sh) = crate::dlss::render_size(out[0] as i32, out[1] as i32);
                Some([sw as u32, sh as u32])
            } else {
                None
            };

            let (rt_active, rt_tier) = crate::rt::status_info();
            let [pso_made, pso_loaded, pso_making, pso_waiting] = crate::pipeline::pso_counts();
            let raw_latency = hud_telemetry::sample_raw_latency(frame_time_ms, gpu_busy);
            let pipeline_latency = self.latency_smoother.update(raw_latency);
            let shader_heap = hud_telemetry::capture_shader_heap_snapshot();

            let console = crate::console::current().hud_label();

            TelemetrySnapshot {
                fps,
                fg_shown_fps,
                frame_time_ms,
                low_1pct_ms,
                low_01pct_ms,
                longest_ms,
                console,
                build_sha: env!("PEGASUS_GIT_SHA"),
                scene,
                output,
                upscaler,
                upscaler_scale,
                fsr_version: crate::fsr::runtime_version(),
                fg_each,
                fg_generator,
                frame_warp_hud: crate::latewarp::hud_line(),
                sentinel_hud: crate::sentinel::hud_line(),
                inquisitor_hud: crate::hud_telemetry::inquisitor_hud_line(),
                rt_active,
                rt_tier,
                rt_vram_bytes,
                gpu_busy,
                copyback_mb,
                draws,
                dropped,
                fg_graph_enabled,
                fg_waves,
                fg_par_lists,
                fg_draws_saved,
                fg_rt_fused,
                game_ram_bytes,
                vram_used,
                vram_target,
                vram_budget,
                resident_hud: crate::resident::hud_status(),
                hyperion_hud: crate::hyperion_dstorage::hud_line(),
                shared_used,
                shared_budget,
                pools,
                pools_unnamed,
                cpu_game_pct,
                cpu_pc_pct,
                free_ram,
                total_ram,
                commit_left,
                pipelines_ready: pso_made + pso_loaded,
                pipelines_making: pso_making,
                pipelines_waiting: pso_waiting,
                pipeline_latency,
                shader_heap,
                specs: super::super::specs::lines(COLS_EXTENDED as usize),
                fps_ceiling,
                hist_frametime: encode_frametime_history(&self.recent_ms),
                hist_fps: self.hist_fps.iter().copied().collect(),
                hist_cpu: self.hist_cpu.iter().copied().collect(),
                hist_ram: self.hist_ram.iter().copied().collect(),
                hist_vram: self.hist_vram.iter().copied().collect(),
            }
        }
    }

    fn make_span(col: u16, label: impl Into<String>, color: Shade) -> Piece {
        Piece {
            column: col,
            text: label.into(),
            tone: color,
        }
    }

    fn right_span(cols: u16, value: impl Into<String>, color: Shade) -> Piece {
        let s = value.into();
        let w = pegasus_core::i18n::display_width(&s) as u16;
        make_span(cols.saturating_sub(w), s, color)
    }

    fn kv_row(cols: u16, label: &str, value: impl Into<String>, color: Shade) -> Line {
        Line {
            look: RowStyle::Body,
            pieces: vec![
                make_span(0, label, Shade::Text),
                right_span(cols, value, color),
            ],
        }
    }

    fn dim_kv_row(cols: u16, label: &str, value: impl Into<String>, color: Shade) -> Line {
        Line {
            look: RowStyle::Body,
            pieces: vec![
                make_span(0, label, Shade::Dim),
                right_span(cols, value, color),
            ],
        }
    }

    fn divider_row() -> Line {
        Line {
            look: RowStyle::Divider,
            pieces: Vec::new(),
        }
    }

    fn plain_row(pieces: Vec<Piece>) -> Line {
        Line {
            look: RowStyle::Body,
            pieces,
        }
    }

    fn bytes_to_gib(bytes: u64) -> f64 {
        bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    fn size_label(bytes: u64) -> String {
        if bytes >= 1 << 30 {
            format!("{:.1} GB", bytes_to_gib(bytes))
        } else {
            format!("{} MB", bytes >> 20)
        }
    }

    fn fmt_fps_and_ms(ms: f32) -> String {
        let ms_str = if ms < 99.95 {
            format!("{ms:.1}")
        } else {
            format!("{ms:.0}")
        };
        format!("{:>3.0} FPS {ms_str:>5} ms", 1000.0 / ms.max(0.001))
    }

    fn hero_fps_row(cols: u16, snap: &TelemetrySnapshot) -> Line {
        let mut items: Vec<Piece> = Vec::with_capacity(4);
        if let Some(fps) = snap.fps {
            let rate = if snap.fg_shown_fps.is_some() {
                format!("{fps:.0}")
            } else {
                format!("{fps:.1}")
            };
            let mut cursor = (rate.chars().count() as u16) * 2 + 1;
            items.push(make_span(0, rate, Shade::Value));
            if let Some(shown) = snap.fg_shown_fps {
                let text = format!("({shown:.0})");
                let w = text.chars().count() as u16;
                items.push(make_span(cursor, text, Shade::Rgb(GENERATED_MINT)));
                cursor += w + 1;
            }
            items.push(make_span(cursor, "FPS", Shade::Dim));
        } else {
            items.push(make_span(0, "-", Shade::Dim));
            items.push(make_span(3, "FPS", Shade::Dim));
        }
        let tag = match snap.fg_generator {
            Some(fg_name) if snap.fg_each > 0 => format!("FG {}X ({fg_name})", snap.fg_each + 1),
            _ => String::new(),
        };
        if !tag.is_empty() {
            items.push(right_span(cols, tag, Shade::Active));
        }
        Line {
            look: RowStyle::Head,
            pieces: items,
        }
    }

    fn upscaler_mode_short(scale: f32) -> &'static str {
        if scale >= 0.98 {
            "AA"
        } else if scale >= 0.64 {
            "Q"
        } else if scale >= 0.56 {
            "B"
        } else if scale >= 0.46 {
            "P"
        } else {
            "UP"
        }
    }

    fn upscaler_mode_full(scale: f32) -> &'static str {
        if scale >= 0.98 {
            "DLAA"
        } else if scale >= 0.64 {
            "QUALITY"
        } else if scale >= 0.56 {
            "BALANCED"
        } else if scale >= 0.46 {
            "PERFORMANCE"
        } else {
            "ULTRA PERF"
        }
    }

    fn upscaler_text(snap: &TelemetrySnapshot, compact: bool) -> (String, Shade) {
        let ratio = match (snap.scene, snap.output) {
            (Some([sw, _]), Some([ow, _])) if ow > 0 => sw as f32 / ow as f32,
            _ => snap.upscaler_scale,
        };
        match snap.upscaler {
            crate::dlss::DLSS => {
                let name = if crate::dlss::ray_reconstruction_active() {
                    "DLSS-RR"
                } else {
                    "DLSS"
                };
                let text = if compact {
                    format!("{name} {}", upscaler_mode_short(ratio))
                } else {
                    format!("{name} {} ({ratio:.2}X)", upscaler_mode_full(ratio))
                };
                (text, Shade::Active)
            }
            crate::dlss::XESS => {
                // XeSS preset ratios vary by SDK. Display the observed horizontal
                // scale even for fixed resolutions, never guess a DLSS preset.
                let text = match (snap.scene, snap.output) {
                    (Some([sw, sh]), Some([ow, oh])) if sw > 0 && sh > 0 && ow > 0 && oh > 0 => {
                        if sw == ow && sh == oh {
                            "XeSS AA".to_owned()
                        } else if compact {
                            format!("XeSS {:.0}%", ratio * 100.0)
                        } else {
                            format!("XeSS ({ratio:.2}X)")
                        }
                    }
                    _ => "XeSS".to_owned(),
                };
                (text, Shade::Active)
            }
            crate::dlss::FSR => {
                let text = if compact {
                    format!("FSR {}", upscaler_mode_short(ratio))
                } else if let Some(v) = &snap.fsr_version {
                    format!("FSR {v} ({ratio:.2}X)")
                } else {
                    format!("FSR ({ratio:.2}X)")
                };
                (text, Shade::Active)
            }
            _ => ("OFF".to_owned(), Shade::Dim),
        }
    }

    fn fg_text(snap: &TelemetrySnapshot) -> (String, Shade) {
        if snap.fg_each > 0 {
            let mult = snap.fg_each + 1;
            let text = match snap.fg_generator {
                Some(fg_name) => format!("{fg_name} {mult}X"),
                None => format!("{mult}X"),
            };
            (text, Shade::Active)
        } else {
            ("OFF".to_owned(), Shade::Dim)
        }
    }

    fn rt_text(snap: &TelemetrySnapshot, with_mb: bool) -> (String, Shade) {
        if snap.rt_active {
            let ver = if snap.rt_tier >= 10 {
                format!("DXR {}.{}", snap.rt_tier / 10, snap.rt_tier % 10)
            } else {
                "DXR".to_owned()
            };
            let state = if crate::fullrt::on() { "FULL RT" } else { "ON" };
            let text = if with_mb && snap.rt_vram_bytes >= (1 << 20) {
                format!("{ver} {state} ({} MB)", snap.rt_vram_bytes >> 20)
            } else {
                format!("{ver} {state}")
            };
            (text, Shade::Active)
        } else {
            ("OFF".to_owned(), Shade::Dim)
        }
    }

    fn framegraph_text(snap: &TelemetrySnapshot) -> (String, Shade) {
        let Some(waves) = snap.fg_waves else {
            return ("-".to_owned(), Shade::Dim);
        };
        let w = waves.round().max(0.0) as u64;
        let l = snap.fg_par_lists.unwrap_or(0.0).round().max(0.0) as u64;
        let d = snap.fg_draws_saved.unwrap_or(0.0).round().max(0.0) as u64;
        let b = snap.fg_rt_fused.unwrap_or(0.0).round().max(0.0) as u64;
        (format!("{w}W {l}L -{d}D RT {b}B"), Shade::Active)
    }

    fn vram_tone(used: u64, budget: u64) -> Shade {
        if budget > 0 && used > budget * 90 / 100 {
            Shade::Rgb(ALERT_CRIMSON)
        } else if budget > 0 && used > budget * 75 / 100 {
            Shade::Fixed
        } else {
            Shade::Value
        }
    }

    fn push_pipeline_rows(
        rows: &mut Vec<Line>,
        cols: u16,
        snap: &TelemetrySnapshot,
        show_detail: bool,
    ) {
        if snap.pipelines_waiting > 0 {
            rows.push(kv_row(
                cols,
                "PIPELINES",
                format!(
                    "{} / {} MAKING",
                    snap.pipelines_ready, snap.pipelines_waiting
                ),
                Shade::Fixed, // warning tone while compiling
            ));
            if show_detail {
                let queued = snap.pipelines_waiting.saturating_sub(snap.pipelines_making);
                rows.push(dim_kv_row(
                    cols,
                    "COMPILING",
                    format!("{} NOW, {queued} QUEUED", snap.pipelines_making),
                    Shade::Fixed, // warning tone while compiling
                ));
            }
        } else {
            rows.push(kv_row(
                cols,
                "PIPELINES",
                format!("{} READY", snap.pipelines_ready),
                Shade::Active,
            ));
        }
    }

    fn fmt_stage_ms(ms: f32) -> String {
        let clean = hud_telemetry::sanitize_ms(ms);
        if clean < 99.95 {
            format!("{clean:.1}")
        } else {
            format!("{clean:.0}")
        }
    }

    fn push_latency_breakdown_rows(rows: &mut Vec<Line>, cols: u16, snap: &TelemetrySnapshot) {
        let lat = &snap.pipeline_latency;
        let hw_reflex_ms = lat
            .valid
            .then_some(lat.reflex_pc_latency_ms)
            .flatten()
            .map(hud_telemetry::sanitize_ms)
            .filter(|&v| v > 0.0);
        let (label, total_text, total_tone) = if let Some(hw) = hw_reflex_ms {
            let tone = if hw >= 50.0 {
                Shade::Rgb(ALERT_CRIMSON)
            } else if hw >= 25.0 {
                Shade::Fixed
            } else {
                Shade::Value
            };
            ("PC LATENCY", format!("{hw:.1} ms (REFLEX)"), tone)
        } else if lat.valid {
            let total = hud_telemetry::sanitize_ms(lat.total_ms);
            let tone = if total >= 50.0 {
                Shade::Rgb(ALERT_CRIMSON)
            } else if total >= 25.0 {
                Shade::Fixed
            } else {
                Shade::Value
            };
            ("LATENCY (EST)", format!("~{total:.1} ms"), tone)
        } else {
            ("LATENCY (EST)", "-".to_owned(), Shade::Dim)
        };
        rows.push(kv_row(cols, label, total_text, total_tone));

        rows.push(Line {
            look: RowStyle::Meter {
                parts: if lat.valid {
                    lat.stacked_bar_parts()
                } else {
                    Vec::new()
                },
                mark: None,
                thick: 5,
            },
            pieces: Vec::new(),
        });

        let legend_items: Vec<StageLegendItem> = (0..6)
            .map(|i| StageLegendItem {
                label: STAGE_LABELS[i].to_owned(),
                value: if lat.valid {
                    fmt_stage_ms(lat.stages_ms[i])
                } else {
                    "-".to_owned()
                },
                colour: STAGE_COLOURS[i],
            })
            .collect();
        rows.push(Line {
            look: RowStyle::StageLegend(legend_items),
            pieces: Vec::new(),
        });
    }

    fn push_extended_shader_heap_rows(rows: &mut Vec<Line>, cols: u16, snap: &TelemetrySnapshot) {
        let heap = &snap.shader_heap;
        let st = &heap.stats;
        let waiting = snap
            .pipelines_waiting
            .max(st.gfx_waiting.saturating_add(st.cmp_waiting));
        let making = snap
            .pipelines_making
            .max(st.gfx_making.saturating_add(st.cmp_making));

        if waiting > 0 {
            rows.push(kv_row(
                cols,
                "PIPELINES",
                format!("G:{} C:{} ({making}/{waiting})", st.gfx_ready, st.cmp_ready),
                Shade::Fixed,
            ));
            rows.push(dim_kv_row(
                cols,
                "PSO BUILD",
                format!(
                    "G:{}/{} C:{}/{} {}M {}R",
                    st.gfx_making,
                    st.gfx_waiting,
                    st.cmp_making,
                    st.cmp_waiting,
                    st.runtime_misses,
                    st.recompiled
                ),
                Shade::Fixed,
            ));
        } else {
            rows.push(kv_row(
                cols,
                "PIPELINES",
                format!("G:{} C:{} READY", st.gfx_ready, st.cmp_ready),
                Shade::Active,
            ));
            let cache_tone = if st.recompiled > 0 {
                Shade::Fixed
            } else if st.runtime_misses > 0 {
                Shade::Text
            } else {
                Shade::Dim
            };
            let cache_val = if st.manifest_entries > 0 {
                format!(
                    "{}M {}R · {} MAN",
                    st.runtime_misses, st.recompiled, st.manifest_entries
                )
            } else {
                format!("{} MISS · {} RECOMP", st.runtime_misses, st.recompiled)
            };
            rows.push(dim_kv_row(cols, "PSO CACHE", cache_val, cache_tone));
        }

        let g_mb = st.gfx_code_bytes >> 20;
        let c_mb = st.cmp_code_bytes >> 20;
        let total_mb = st.gfx_code_bytes.saturating_add(st.cmp_code_bytes) >> 20;

        if let Some(cap_mb) = heap.cap_mb {
            let heap_tone = match heap.tier {
                HeapPressureTier::Critical => Shade::Rgb(ALERT_CRIMSON),
                HeapPressureTier::Warning => Shade::Fixed,
                HeapPressureTier::Normal => {
                    if heap.is_default_cap {
                        Shade::Value
                    } else {
                        Shade::Active
                    }
                }
            };
            rows.push(kv_row(
                cols,
                "SHADER HEAP",
                format!("{total_mb} / {cap_mb} MB (G:{g_mb} C:{c_mb})"),
                heap_tone,
            ));
        } else {
            let label = match heap.vendor {
                hud_telemetry::HudGpuVendor::Amd => "AMD SHADERS",
                hud_telemetry::HudGpuVendor::Intel => "INTEL SHADERS",
                _ => "SHADER CODE",
            };
            let code_tone = if total_mb > 0 {
                Shade::Value
            } else {
                Shade::Dim
            };
            rows.push(kv_row(
                cols,
                label,
                format!("{total_mb} MB (G:{g_mb} C:{c_mb})"),
                code_tone,
            ));
        }

        let (parts, mark) = hud_telemetry::shader_heap_bar_parts(
            heap,
            SHADER_GFX_COLOUR,
            SHADER_CMP_COLOUR,
            SHADER_WARN_COLOUR,
            ALERT_CRIMSON,
        );
        rows.push(Line {
            look: RowStyle::Meter {
                parts,
                mark,
                thick: 4,
            },
            pieces: Vec::new(),
        });

        if heap.show_nv_profile_hint {
            let (warn_lbl, warn_tone) = match heap.tier {
                HeapPressureTier::Critical => ("HEAP >= 90%", Shade::Rgb(ALERT_CRIMSON)),
                _ => ("HEAP >= 75%", Shade::Fixed),
            };
            rows.push(Line {
                look: RowStyle::Body,
                pieces: vec![
                    make_span(0, warn_lbl, warn_tone),
                    right_span(cols, "nv-profile --mb 2048", warn_tone),
                ],
            });
        }
    }

    fn push_vram_pools(
        rows: &mut Vec<Line>,
        cols: u16,
        snap: &TelemetrySnapshot,
        budget: u64,
        used: u64,
    ) {
        let denom = budget.max(used).max(1);
        let frac_u16 = |b: u64| ((u128::from(b) * u128::from(u16::MAX)) / u128::from(denom)) as u16;
        let mk_bar = |segs: Vec<(u16, [u8; 3])>, tick: Option<u16>, px: u8| Line {
            look: RowStyle::Meter {
                parts: segs,
                mark: tick,
                thick: px,
            },
            pieces: Vec::new(),
        };

        let mut parts = snap.pools.clone();
        let stacked: Vec<(u16, [u8; 3])> = parts
            .iter()
            .map(|(_, bytes, c, _)| (frac_u16(*bytes), *c))
            .chain([(frac_u16(snap.pools_unnamed), UNNAMED_POOL)])
            .collect();
        rows.push(mk_bar(stacked, Some(frac_u16(budget)), 4));

        if snap.pools_unnamed > 0 {
            let at = parts
                .iter()
                .position(|p| p.1 < snap.pools_unnamed)
                .unwrap_or(parts.len());
            parts.insert(
                at,
                (
                    pegasus_core::i18n::text("perf.unnamed_vram").to_owned(),
                    snap.pools_unnamed,
                    UNNAMED_POOL,
                    true,
                ),
            );
        }

        let mut remainder_bytes = 0u64;
        let mut shown = Vec::with_capacity(MAX_POOL_ROWS + 1);
        for item in parts {
            if item.1 >= MIN_POOL_BYTES && shown.len() < MAX_POOL_ROWS {
                shown.push(item);
            } else {
                remainder_bytes += item.1;
            }
        }
        if remainder_bytes > 0 {
            shown.push((
                pegasus_core::i18n::text("perf.smaller_pools").to_owned(),
                remainder_bytes,
                OTHER_POOL,
                false,
            ));
        }

        for (name, bytes, colour, is_dim) in shown {
            let label = name.to_ascii_uppercase();
            // The inline meter carries the pool colour. Keep small labels readable
            // even for low-contrast pools, and keep the stack above at full width.
            let mut row = mk_bar(vec![(frac_u16(bytes), colour)], None, 3);
            row.pieces = vec![
                make_span(0, label, if is_dim { Shade::Dim } else { Shade::Text }),
                right_span(cols, size_label(bytes), Shade::Text),
            ];
            rows.push(row);
        }
    }

    pub(super) fn build_panel(mode: OverlayStyle, snap: &TelemetrySnapshot) -> Card {
        match mode {
            OverlayStyle::Mini => build_mini(snap),
            OverlayStyle::Simple => build_simple(snap),
            OverlayStyle::Medium => build_medium(snap),
            OverlayStyle::Extended => build_extended(snap),
        }
    }

    fn build_mini(snap: &TelemetrySnapshot) -> Card {
        let mut segments = Vec::with_capacity(3);
        let fps_val = match (snap.fps, snap.fg_shown_fps) {
            (Some(fps), Some(shown)) => format!("{fps:.0} ({shown:.0}) FPS"),
            (Some(fps), None) => format!("{fps:.1} FPS"),
            _ => "- FPS".to_owned(),
        };
        segments.push(PillSegment {
            label: String::new(),
            value: fps_val,
            value_tone: Shade::Value,
        });
        segments.push(PillSegment {
            label: "FT".to_owned(),
            value: snap
                .frame_time_ms
                .map_or_else(|| "-".to_owned(), |ms| format!("{ms:.1} ms")),
            value_tone: Shade::Text,
        });
        if snap.fg_each > 0
            && let Some(name) = snap.fg_generator
        {
            segments.push(PillSegment {
                label: "FG".to_owned(),
                value: format!("{}x {name}", snap.fg_each + 1),
                value_tone: Shade::Active,
            });
        } else {
            let gpu_val = snap
                .gpu_busy
                .map_or_else(|| "-".to_owned(), |b| format!("{b:.0}%"));
            segments.push(PillSegment {
                label: "GPU".to_owned(),
                value: gpu_val,
                value_tone: if snap.copyback_mb.is_some_and(|cb| cb >= 5.0) {
                    Shade::Rgb(ALERT_CRIMSON)
                } else {
                    Shade::Text
                },
            });
        }
        Card {
            columns: 24,
            rows: vec![Line {
                look: RowStyle::Pill(segments),
                pieces: Vec::new(),
            }],
        }
    }

    fn build_simple(snap: &TelemetrySnapshot) -> Card {
        let mut segments = Vec::with_capacity(7);
        let fps_val = match (snap.fps, snap.fg_shown_fps) {
            (Some(fps), Some(shown)) => format!("{fps:.0} ({shown:.0}) FPS"),
            (Some(fps), None) => format!("{fps:.1} FPS"),
            _ => "- FPS".to_owned(),
        };
        segments.push(PillSegment {
            label: String::new(),
            value: fps_val,
            value_tone: Shade::Value,
        });
        // Keep FG's slot through provider changes and the first presentation window.
        let (value, value_tone) = match (snap.fg_generator, snap.fg_each) {
            (_, 0) => ("OFF".to_owned(), Shade::Dim),
            (Some(name), count) => (format!("{}x {name}", count + 1), Shade::Active),
            (None, _) => ("-".to_owned(), Shade::Dim),
        };
        segments.push(PillSegment {
            label: "FG".to_owned(),
            value,
            value_tone,
        });
        segments.push(PillSegment {
            label: "FRAME".to_owned(),
            value: snap
                .frame_time_ms
                .map_or_else(|| "-".to_owned(), |ms| format!("{ms:.1} ms")),
            value_tone: Shade::Text,
        });
        segments.push(PillSegment {
            label: "CPU".to_owned(),
            value: format!("{:.0}%", snap.cpu_game_pct),
            value_tone: Shade::Text,
        });
        let gpu_val = snap
            .gpu_busy
            .map_or_else(|| "-".to_owned(), |b| format!("{b:.0}%"));
        segments.push(PillSegment {
            label: "GPU".to_owned(),
            value: gpu_val,
            value_tone: if snap.copyback_mb.is_some_and(|cb| cb >= 5.0) {
                Shade::Rgb(ALERT_CRIMSON)
            } else {
                Shade::Text
            },
        });
        segments.push(PillSegment {
            label: "RAM".to_owned(),
            value: format!("{:.1}G", bytes_to_gib(snap.game_ram_bytes)),
            value_tone: Shade::Text,
        });
        let (vram_val, vt) = match (snap.vram_used, snap.vram_budget) {
            (Some(u), Some(b)) => (
                format!("{:.1}/{:.1}G", bytes_to_gib(u), bytes_to_gib(b)),
                vram_tone(u, b),
            ),
            _ => ("-".to_owned(), Shade::Dim),
        };
        segments.push(PillSegment {
            label: "VRAM".to_owned(),
            value: vram_val,
            value_tone: vt,
        });
        Card {
            columns: COLS_SIMPLE,
            rows: vec![Line {
                look: RowStyle::Pill(segments),
                pieces: Vec::new(),
            }],
        }
    }

    fn build_medium(snap: &TelemetrySnapshot) -> Card {
        let cols = COLS_EXTENDED;
        let mut rows = vec![hero_fps_row(cols, snap)];
        rows.push(kv_row(
            cols,
            "FRAME",
            snap.frame_time_ms
                .map_or_else(|| "-".to_owned(), |ms| format!("{ms:.1} ms")),
            Shade::Text,
        ));
        rows.push(kv_row(
            cols,
            "1% LOW",
            snap.low_1pct_ms
                .map_or_else(|| "-".to_owned(), fmt_fps_and_ms),
            if snap.low_1pct_ms.is_some() {
                Shade::Value
            } else {
                Shade::Dim
            },
        ));
        rows.push(dim_kv_row(
            cols,
            "LONGEST",
            snap.longest_ms
                .map_or_else(|| "-".to_owned(), fmt_fps_and_ms),
            Shade::Dim,
        ));
        rows.push(Line {
            look: RowStyle::StripGraph {
                label: "FT/50ms".to_owned(),
                samples: snap.hist_frametime.clone(),
                capacity: HISTORY_CAP,
                colour: GRAPH_FRAMETIME_COLOUR,
            },
            pieces: Vec::new(),
        });

        rows.push(divider_row());
        let scene_text = snap
            .scene
            .map_or_else(|| "-".to_owned(), |[w, h]| format!("{w}X{h}"));
        let output_text = snap
            .output
            .map_or_else(|| "-".to_owned(), |[w, h]| format!("{w}X{h}"));
        rows.push(kv_row(cols, "SCENE", scene_text, Shade::Text));
        rows.push(kv_row(cols, "OUTPUT", output_text, Shade::Text));
        let (up_t, up_c) = upscaler_text(snap, true);
        rows.push(kv_row(cols, "UPSCALER", up_t, up_c));
        let (fg_t, fg_c) = fg_text(snap);
        rows.push(kv_row(cols, "FRAME GEN", fg_t, fg_c));
        let (rt_t, rt_c) = rt_text(snap, false);
        rows.push(kv_row(cols, "RAY TRACING", rt_t, rt_c));

        rows.push(divider_row());
        rows.push(kv_row(
            cols,
            "GPU BUSY",
            snap.gpu_busy
                .map_or_else(|| "-".to_owned(), |b| format!("{b:.0}%")),
            Shade::Text,
        ));
        let cb_tone = if snap.copyback_mb.is_some_and(|c| c >= 5.0) {
            Shade::Rgb(ALERT_CRIMSON)
        } else {
            Shade::Active
        };
        rows.push(kv_row(
            cols,
            "COPYBACK",
            snap.copyback_mb
                .map_or_else(|| "-".to_owned(), |c| format!("{c:.1} MB/F")),
            cb_tone,
        ));
        rows.push(kv_row(
            cols,
            "DRAWS",
            snap.draws
                .map_or_else(|| "-".to_owned(), |d| format!("{d:.0}")),
            Shade::Text,
        ));
        let (drop_t, drop_c) = match snap.dropped {
            Some(d) if d >= 1.0 => (format!("{d:.0}"), Shade::Rgb(ALERT_CRIMSON)),
            Some(_) => ("0".to_owned(), Shade::Active),
            None => ("-".to_owned(), Shade::Dim),
        };
        rows.push(kv_row(cols, "DROPPED", drop_t, drop_c));

        rows.push(divider_row());
        rows.push(kv_row(
            cols,
            "GAME RAM",
            format!("{:.1} GB", bytes_to_gib(snap.game_ram_bytes)),
            Shade::Text,
        ));
        let (vram_text, vt) = match (snap.vram_used, snap.vram_budget) {
            (Some(u), Some(b)) => (
                format!("{:.1} / {:.1} GB", bytes_to_gib(u), bytes_to_gib(b)),
                vram_tone(u, b),
            ),
            _ => ("-".to_owned(), Shade::Dim),
        };
        rows.push(kv_row(cols, "VRAM", vram_text, vt));
        if let Some((ref status, pressure)) = snap.resident_hud {
            rows.push(kv_row(
                cols,
                "RESIDENT",
                status.as_str(),
                if pressure {
                    Shade::Fixed
                } else {
                    Shade::Active
                },
            ));
        }
        if let Some((ref status, alert)) = snap.hyperion_hud {
            rows.push(kv_row(
                cols,
                "HYPERION",
                status.as_str(),
                if alert {
                    Shade::Rgb(ALERT_CRIMSON)
                } else {
                    Shade::Active
                },
            ));
        }
        rows.push(dim_kv_row(
            cols,
            "SHARED",
            snap.shared_used
                .map_or_else(|| "-".to_owned(), |s| format!("{:.1} GB", bytes_to_gib(s))),
            Shade::Dim,
        ));

        rows.push(divider_row());
        rows.push(kv_row(
            cols,
            "CPU GAME",
            format!("{:.0}%", snap.cpu_game_pct),
            Shade::Text,
        ));
        rows.push(kv_row(
            cols,
            "CPU PC",
            format!("{:.0}%", snap.cpu_pc_pct),
            Shade::Text,
        ));
        let free_tone = if snap.free_ram < (3u64 << 30) {
            Shade::Rgb(ALERT_CRIMSON)
        } else {
            Shade::Text
        };
        rows.push(kv_row(
            cols,
            "FREE RAM",
            format!(
                "{:.1} / {:.0} GB",
                bytes_to_gib(snap.free_ram),
                bytes_to_gib(snap.total_ram)
            ),
            free_tone,
        ));
        push_pipeline_rows(&mut rows, cols, snap, false);

        rows.push(divider_row());
        rows.push(plain_row(vec![make_span(
            0,
            format!("PegasusVI {} · {}", pegasus_core::VERSION, snap.build_sha),
            Shade::Dim,
        )]));
        Card {
            columns: cols,
            rows,
        }
    }

    fn build_extended(snap: &TelemetrySnapshot) -> Card {
        let cols = COLS_EXTENDED;
        let mut rows = vec![hero_fps_row(cols, snap)];

        rows.push(kv_row(
            cols,
            "FRAME",
            snap.frame_time_ms
                .map_or_else(|| "-".to_owned(), |ms| format!("{ms:.1} ms")),
            Shade::Text,
        ));
        rows.push(kv_row(
            cols,
            "1% LOW",
            snap.low_1pct_ms
                .map_or_else(|| "-".to_owned(), fmt_fps_and_ms),
            if snap.low_1pct_ms.is_some() {
                Shade::Value
            } else {
                Shade::Dim
            },
        ));
        rows.push(kv_row(
            cols,
            "0.1% LOW",
            snap.low_01pct_ms
                .map_or_else(|| "-".to_owned(), fmt_fps_and_ms),
            if snap.low_01pct_ms.is_some() {
                Shade::Value
            } else {
                Shade::Dim
            },
        ));
        rows.push(dim_kv_row(
            cols,
            "LONGEST",
            snap.longest_ms
                .map_or_else(|| "-".to_owned(), fmt_fps_and_ms),
            Shade::Dim,
        ));
        push_latency_breakdown_rows(&mut rows, cols, snap);

        rows.push(divider_row());
        rows.push(kv_row(cols, "CONSOLE", snap.console, Shade::Text));
        rows.push(dim_kv_row(
            cols,
            "BUILD",
            format!(
                "PEGASUSVI {} {}",
                pegasus_core::VERSION,
                snap.build_sha.to_ascii_uppercase()
            ),
            Shade::Dim,
        ));

        rows.push(divider_row());
        rows.push(kv_row(
            cols,
            "SCENE",
            snap.scene
                .map_or_else(|| "-".to_owned(), |[w, h]| format!("{w}X{h}")),
            Shade::Text,
        ));
        rows.push(kv_row(
            cols,
            "OUTPUT",
            snap.output
                .map_or_else(|| "-".to_owned(), |[w, h]| format!("{w}X{h}")),
            Shade::Text,
        ));
        let (up_t, up_c) = upscaler_text(snap, false);
        rows.push(kv_row(cols, "UPSCALER", up_t, up_c));
        let (fg_t, fg_c) = fg_text(snap);
        rows.push(kv_row(cols, "FRAME GEN", fg_t, fg_c));
        if let Some((ref fw_text, is_bypass)) = snap.frame_warp_hud {
            rows.push(kv_row(
                cols,
                "FRAME WARP",
                fw_text.as_str(),
                if is_bypass {
                    Shade::Fixed
                } else {
                    Shade::Active
                },
            ));
        }
        if let Some((ref sent_text, is_alert)) = snap.sentinel_hud {
            rows.push(kv_row(
                cols,
                "SENTINEL",
                sent_text.as_str(),
                if is_alert {
                    Shade::Fixed
                } else {
                    Shade::Active
                },
            ));
        }
        if let Some((ref inq_text, is_alert)) = snap.inquisitor_hud {
            rows.push(kv_row(
                cols,
                "INQUISITOR",
                inq_text.as_str(),
                if is_alert {
                    Shade::Fixed
                } else {
                    Shade::Active
                },
            ));
        }
        let (rt_t, rt_c) = rt_text(snap, true);
        rows.push(kv_row(cols, "RAY TRACING", rt_t, rt_c));

        rows.push(divider_row());
        rows.push(kv_row(
            cols,
            "GPU BUSY",
            snap.gpu_busy
                .map_or_else(|| "-".to_owned(), |b| format!("{b:.0}%")),
            Shade::Text,
        ));
        let cb_tone = if snap.copyback_mb.is_some_and(|c| c >= 5.0) {
            Shade::Rgb(ALERT_CRIMSON)
        } else {
            Shade::Active
        };
        rows.push(kv_row(
            cols,
            "COPYBACK",
            snap.copyback_mb
                .map_or_else(|| "-".to_owned(), |c| format!("{c:.1} MB/F")),
            cb_tone,
        ));
        rows.push(kv_row(
            cols,
            "DRAWS",
            snap.draws
                .map_or_else(|| "-".to_owned(), |d| format!("{d:.0}")),
            Shade::Text,
        ));
        let (drop_t, drop_c) = match snap.dropped {
            Some(d) if d >= 1.0 => (format!("{d:.0}"), Shade::Rgb(ALERT_CRIMSON)),
            Some(_) => ("0".to_owned(), Shade::Active),
            None => ("-".to_owned(), Shade::Dim),
        };
        rows.push(kv_row(cols, "DROPPED", drop_t, drop_c));
        if snap.fg_graph_enabled {
            let (fg_t, fg_c) = framegraph_text(snap);
            rows.push(kv_row(cols, "FRAMEGRAPH", fg_t, fg_c));
        }

        rows.push(divider_row());
        rows.push(kv_row(
            cols,
            "GAME RAM",
            format!("{:.1} GB", bytes_to_gib(snap.game_ram_bytes)),
            Shade::Text,
        ));
        if let (Some(used), Some(budget)) = (snap.vram_used, snap.vram_budget) {
            let target = snap.vram_target.unwrap_or(budget);
            rows.push(kv_row(
                cols,
                "VRAM",
                format!(
                    "{:.1} / {:.1} / {:.1} GB",
                    bytes_to_gib(used),
                    bytes_to_gib(target),
                    bytes_to_gib(budget)
                ),
                vram_tone(used, budget),
            ));
            if let Some((ref status, pressure)) = snap.resident_hud {
                rows.push(kv_row(
                    cols,
                    "RESIDENT",
                    status.as_str(),
                    if pressure {
                        Shade::Fixed
                    } else {
                        Shade::Active
                    },
                ));
            }
            if let Some((ref status, alert)) = snap.hyperion_hud {
                rows.push(kv_row(
                    cols,
                    "HYPERION",
                    status.as_str(),
                    if alert {
                        Shade::Rgb(ALERT_CRIMSON)
                    } else {
                        Shade::Active
                    },
                ));
            }
            push_vram_pools(&mut rows, cols, snap, budget, used);
            if let (Some(su), Some(sb)) = (snap.shared_used, snap.shared_budget)
                && su >= (1 << 27)
            {
                rows.push(dim_kv_row(
                    cols,
                    "SHARED",
                    format!("{:.1} / {:.1} GB", bytes_to_gib(su), bytes_to_gib(sb)),
                    if su > sb {
                        Shade::Rgb(ALERT_CRIMSON)
                    } else {
                        Shade::Dim
                    },
                ));
            }
        } else {
            rows.push(kv_row(cols, "VRAM", "-", Shade::Dim));
        }

        rows.push(divider_row());
        rows.push(kv_row(
            cols,
            "CPU GAME",
            format!("{:.0}%", snap.cpu_game_pct),
            Shade::Text,
        ));
        rows.push(kv_row(
            cols,
            "CPU PC",
            format!("{:.0}%", snap.cpu_pc_pct),
            Shade::Text,
        ));
        let free_tone = if snap.free_ram < (3u64 << 30) {
            Shade::Rgb(ALERT_CRIMSON)
        } else if snap.free_ram < (6u64 << 30) {
            Shade::Fixed
        } else {
            Shade::Text
        };
        rows.push(kv_row(
            cols,
            "FREE RAM",
            format!(
                "{:.1} / {:.0} GB",
                bytes_to_gib(snap.free_ram),
                bytes_to_gib(snap.total_ram)
            ),
            free_tone,
        ));
        rows.push(dim_kv_row(
            cols,
            "RAM+PF LEFT",
            format!("{:.1} GB", bytes_to_gib(snap.commit_left)),
            Shade::Dim,
        ));
        push_extended_shader_heap_rows(&mut rows, cols, snap);

        rows.push(divider_row());
        for spec_line in &snap.specs {
            rows.push(plain_row(vec![make_span(0, spec_line.clone(), Shade::Dim)]));
        }

        rows.push(divider_row());
        let fps_label = format!("FPS/{}", snap.fps_ceiling);
        for (label, samples, colour) in [
            (fps_label.as_str(), &snap.hist_fps, GRAPH_FPS_COLOUR),
            ("CPU", &snap.hist_cpu, GRAPH_CPU_COLOUR),
            ("RAM/PC", &snap.hist_ram, GRAPH_RAM_COLOUR),
            ("VRAM", &snap.hist_vram, GRAPH_VRAM_COLOUR),
        ] {
            let strip = RowStyle::StripGraph {
                label: label.to_owned(),
                samples: samples.clone(),
                capacity: HISTORY_CAP,
                colour,
            };
            rows.push(Line {
                look: strip,
                pieces: Vec::new(),
            });
        }

        Card {
            columns: cols,
            rows,
        }
    }

    #[cfg(test)]
    pub(crate) fn sample_card(style: OverlayStyle) -> Card {
        build_panel(style, &tests::sample_snapshot())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::overlay::{self, panel_logical_size, raster_panel};

        pub(super) fn sample_snapshot() -> TelemetrySnapshot {
            let wave = |base: f32, amp: f32, phase: f32| -> Vec<u8> {
                (0..HISTORY_CAP)
                    .map(|i| {
                        let t = i as f32 * 0.14 + phase;
                        let v = base + amp * (t.sin() * 0.6 + (t * 2.3).cos() * 0.4);
                        (v.clamp(0.05, 0.98) * 255.0).round() as u8
                    })
                    .collect()
            };
            let gib = |v: f64| (v * f64::from(1u32 << 30)) as u64;
            TelemetrySnapshot {
                fps: Some(42.5),
                fg_shown_fps: Some(85.0),
                frame_time_ms: Some(23.5),
                low_1pct_ms: Some(28.4),
                low_01pct_ms: Some(34.2),
                longest_ms: Some(41.0),
                console: "SERIES X",
                build_sha: env!("PEGASUS_GIT_SHA"),
                scene: Some([1706, 960]),
                output: Some([2560, 1440]),
                upscaler: crate::dlss::DLSS,
                upscaler_scale: 0.667,
                fsr_version: None,
                fg_each: 1,
                fg_generator: Some("DLSS"),
                frame_warp_hud: None,
                sentinel_hud: None,
                inquisitor_hud: None,
                rt_active: true,
                rt_tier: 12,
                rt_vram_bytes: 343 << 20,
                gpu_busy: Some(78.0),
                copyback_mb: Some(0.0),
                draws: Some(7412.0),
                dropped: Some(0.0),
                fg_graph_enabled: true,
                fg_waves: Some(33.2),
                fg_par_lists: Some(25.4),
                fg_draws_saved: Some(987.1),
                fg_rt_fused: Some(322.0),
                game_ram_bytes: gib(15.0),
                vram_used: Some(gib(11.2)),
                vram_target: Some(gib(28.3)),
                vram_budget: Some(gib(30.2)),
                resident_hud: None,
                hyperion_hud: None,
                shared_used: Some(gib(0.2)),
                shared_budget: Some(gib(15.6)),
                pools: vec![
                    (
                        "streamed textures".to_owned(),
                        gib(4.6),
                        pool_colour(hostmem::HostPool::Streamed),
                        false,
                    ),
                    (
                        "texture objects".to_owned(),
                        gib(3.1),
                        pool_colour(hostmem::HostPool::Textures),
                        false,
                    ),
                    (
                        "title memory copies".to_owned(),
                        gib(1.5),
                        pool_colour(hostmem::HostPool::Copies),
                        false,
                    ),
                    (
                        "ray tracing".to_owned(),
                        343 << 20,
                        pool_colour(hostmem::HostPool::RayTracing),
                        false,
                    ),
                    (
                        "geometry pieces".to_owned(),
                        260 << 20,
                        pool_colour(hostmem::HostPool::Geometry),
                        false,
                    ),
                ],
                pools_unnamed: gib(0.8),
                cpu_game_pct: 58.0,
                cpu_pc_pct: 64.0,
                free_ram: gib(14.2),
                total_ram: gib(32.0),
                commit_left: gib(18.6),
                pipelines_ready: 90556,
                pipelines_making: 0,
                pipelines_waiting: 0,
                pipeline_latency: PipelineLatencySnapshot {
                    valid: true,
                    card_times_exact: true,
                    stages_ms: [2.1, 1.4, 0.7, 0.9, 1.5, 16.9],
                    total_ms: 23.5,
                    reflex_pc_latency_ms: Some(24.8),
                    cpu_to_present_ms: Some(6.6),
                },
                shader_heap: hud_telemetry::evaluate_shader_heap(
                    hud_telemetry::HudGpuVendor::Nvidia,
                    Some(2048),
                    hud_telemetry::PipelineHeapStats {
                        gfx_ready: 88_412,
                        cmp_ready: 2_144,
                        gfx_making: 0,
                        cmp_making: 0,
                        gfx_waiting: 0,
                        cmp_waiting: 0,
                        runtime_misses: 12,
                        recompiled: 1,
                        gfx_code_bytes: 312 << 20,
                        cmp_code_bytes: 78 << 20,
                        manifest_entries: 90_556,
                    },
                ),
                // Reproducible offscreen proofs without probing the host or recording its identity.
                specs: [
                    "CPU EXAMPLE 12-CORE PROCESSOR".to_owned(),
                    "CPU 3.60 GHZ  24 THREADS".to_owned(),
                    "RAM 64 GB  5600 MT/S  2 STICKS".to_owned(),
                    "GPU EXAMPLE GRAPHICS  32 GB".to_owned(),
                ],
                fps_ceiling: 60,
                hist_frametime: wave(0.42, 0.06, 0.4),
                hist_fps: wave(0.70, 0.08, 0.0),
                hist_cpu: wave(0.56, 0.10, 1.1),
                hist_ram: wave(0.47, 0.03, 2.2),
                hist_vram: wave(0.37, 0.02, 3.0),
            }
        }

        #[test]
        fn xess_hud_uses_measured_scale_and_independent_present_results() {
            let mut snap = sample_snapshot();
            snap.upscaler = crate::dlss::XESS;
            snap.upscaler_scale = 1.0;
            assert_eq!(upscaler_text(&snap, true).0, "XeSS 67%");
            assert_eq!(upscaler_text(&snap, false).0, "XeSS (0.67X)");
            assert_eq!(fg_text(&snap).0, "DLSS 2X");

            snap.scene = snap.output;
            assert_eq!(upscaler_text(&snap, false).0, "XeSS AA");
            snap.scene = None;
            assert_eq!(upscaler_text(&snap, false).0, "XeSS");

            snap.upscaler = crate::dlss::OWN;
            snap.fg_generator = Some(crate::dlssfg::FgProvider::Xess.label());
            snap.fg_each = 0;
            assert_eq!(upscaler_text(&snap, true).0, "OFF");
            assert_eq!(fg_text(&snap).0, "OFF");
            snap.upscaler = crate::dlss::FSR;
            snap.fg_each = 2;
            assert_eq!(fg_text(&snap).0, "XeSS 3X");
            assert!(upscaler_text(&snap, false).0.starts_with("FSR"));
        }

        #[test]
        fn overlay_style_parses_and_cycles() {
            assert_eq!(OverlayStyle::default(), OverlayStyle::Extended);
            assert_eq!(OverlayStyle::parse("mini"), Some(OverlayStyle::Mini));
            assert_eq!(OverlayStyle::parse("COMPACT"), Some(OverlayStyle::Mini));
            assert_eq!(OverlayStyle::parse("3"), Some(OverlayStyle::Mini));
            assert_eq!(OverlayStyle::parse("simple"), Some(OverlayStyle::Simple));
            assert_eq!(OverlayStyle::parse("minimal"), Some(OverlayStyle::Simple));
            assert_eq!(OverlayStyle::parse("MEDIUM"), Some(OverlayStyle::Medium));
            assert_eq!(
                OverlayStyle::parse("extended"),
                Some(OverlayStyle::Extended)
            );
            assert_eq!(OverlayStyle::parse("invalid"), None);
            assert_eq!(OverlayStyle::from_u8(3), OverlayStyle::Mini);
            assert_eq!(OverlayStyle::Mini.as_str(), "mini");
            assert_eq!(OverlayStyle::Mini.next(), OverlayStyle::Simple);
            assert_eq!(OverlayStyle::Simple.next(), OverlayStyle::Medium);
            assert_eq!(OverlayStyle::Medium.next(), OverlayStyle::Extended);
            assert_eq!(OverlayStyle::Extended.next(), OverlayStyle::Mini);
        }

        #[test]
        fn ring_buffer_caps_at_160_samples() {
            let mut ring = VecDeque::new();
            for i in 0..240 {
                push_ring(&mut ring, f64::from(i) / 240.0);
            }
            assert_eq!(ring.len(), HISTORY_CAP);
            assert!(ring.front().unwrap() > &0);
            assert_eq!(ring.back().copied(), Some(254));
        }

        #[test]
        fn simple_medium_extended_panel_layouts_and_png_proof() {
            let snap = sample_snapshot();
            let mini = build_panel(OverlayStyle::Mini, &snap);
            let simple = build_panel(OverlayStyle::Simple, &snap);
            let medium = build_panel(OverlayStyle::Medium, &snap);
            let extended = build_panel(OverlayStyle::Extended, &snap);

            assert_eq!(mini.rows.len(), 1);
            assert!(matches!(mini.rows[0].look, RowStyle::Pill(ref segs) if segs.len() == 3));
            assert!(panel_logical_size(&mini).0 < panel_logical_size(&simple).0);
            assert_eq!(simple.rows.len(), 1);
            assert!(matches!(simple.rows[0].look, RowStyle::Pill(ref segs) if segs.len() >= 6));
            let medium_strips = medium
                .rows
                .iter()
                .filter(|r| matches!(r.look, RowStyle::StripGraph { .. }))
                .count();
            assert_eq!(medium_strips, 1);
            assert!(medium.rows.iter().any(|r| matches!(
                &r.look,
                RowStyle::StripGraph { label, .. } if label == "FT/50ms"
            )));
            assert!(
                !medium
                    .rows
                    .iter()
                    .any(|r| matches!(r.look, RowStyle::Meter { .. }))
            );
            let strip_count = extended
                .rows
                .iter()
                .filter(|r| matches!(r.look, RowStyle::StripGraph { .. }))
                .count();
            assert_eq!(strip_count, 4);
            assert!(
                extended
                    .rows
                    .iter()
                    .any(|r| matches!(r.look, RowStyle::Meter { .. }))
            );

            let has_text = |panel: &Card, needle: &str| {
                panel
                    .rows
                    .iter()
                    .flat_map(|r| &r.pieces)
                    .any(|s| s.text.contains(needle))
            };
            let expected_medium = format!("PegasusVI {}", pegasus_core::VERSION);
            let expected_extended = format!("PEGASUSVI {}", pegasus_core::VERSION);
            assert!(has_text(&medium, &expected_medium));
            assert!(!has_text(&medium, "PegasusVI 2.0"));
            assert!(has_text(&extended, &expected_extended));
            assert!(!has_text(&extended, "PEGASUSVI 2.0"));
            assert!(
                has_text(&medium, "SCENE")
                    && has_text(&medium, "DROPPED")
                    && !has_text(&medium, "THREADS")
            );
            assert!(
                has_text(&extended, "0.1% LOW")
                    && has_text(&extended, "THREADS")
                    && has_text(&extended, "DXR 1.2 ON")
            );

            write_png("hud_simple.png", &simple, 1.25);
            write_png("hud_medium.png", &medium, 1.25);
            write_png("hud_extended.png", &extended, 1.25);
        }

        fn write_png(name: &str, panel: &Card, scale: f32) {
            let bytes = overlay::encode_png(panel, scale);
            assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
            if let Some(dir) = std::env::var_os("PEGASUS_VISUAL_PROOF_DIR") {
                let dir = std::path::PathBuf::from(dir);
                std::fs::create_dir_all(&dir).expect("create visual proof dir");
                std::fs::write(dir.join(name), &bytes).expect("write visual png");
            }
        }

        #[test]
        fn simple_columns_stay_put_through_fg_warmup_and_digit_changes() {
            let mut snap = sample_snapshot();
            let live = build_simple(&snap);
            snap.fg_shown_fps = None;
            snap.fps = None;
            snap.frame_time_ms = None;
            snap.gpu_busy = None;
            snap.vram_used = None;
            let warm = build_simple(&snap);
            snap.fg_generator = None;
            snap.fg_each = 0;
            snap.fps = Some(9.9);
            let off = build_simple(&snap);
            snap.fps = Some(120.0);
            snap.fg_generator = Some("XeSS");
            snap.fg_each = 3;
            snap.fg_shown_fps = Some(480.0);
            snap.frame_time_ms = Some(100.0);
            snap.gpu_busy = Some(100.0);
            snap.cpu_game_pct = 100.0;
            snap.vram_used = Some(30 << 30);
            let high = build_simple(&snap);
            for scale in [0.65, 0.75, 1.0, 1.125, 1.25, 1.5, 2.0, 2.25] {
                let geometry = |panel| {
                    let img = raster_panel(panel, scale);
                    let row = img
                        .texels
                        .chunks_exact(img.width as usize)
                        .nth(img.height as usize / 2)
                        .unwrap();
                    let rules: Vec<_> = row
                        .iter()
                        .enumerate()
                        .filter_map(|(x, &rgb)| (rgb == overlay::RULE).then_some(x))
                        .collect();
                    assert!(rules.len() >= 6);
                    (img.width, img.height, rules)
                };
                let expected = geometry(&live);
                for panel in [&warm, &off, &high] {
                    assert_eq!(geometry(panel), expected, "column shift at scale {scale}");
                }
            }
        }

        #[test]
        fn extended_graphs_align_and_keep_single_sample_peaks() {
            let mut panel = build_extended(&sample_snapshot());
            let peaks = [0, HISTORY_CAP / 2, HISTORY_CAP - 1];
            let mut colors = Vec::new();
            for row in &mut panel.rows {
                if let RowStyle::StripGraph {
                    samples, colour, ..
                } = &mut row.look
                {
                    assert_eq!(samples.len(), HISTORY_CAP);
                    samples.fill(0);
                    for peak in peaks {
                        samples[peak] = 255;
                    }
                    colors.push(*colour);
                }
            }
            assert_eq!(colors.len(), 4);
            for scale in [0.65_f32, 0.75, 1.0, 1.25, 1.5, 2.25] {
                let pic = raster_panel(&panel, scale);
                let px = |x: i32| (x as f32 * scale).round() as usize;
                let w = pic.width as usize;
                let x0 = 1 + px(overlay::HUD_PAD_X) + px(68) + 2;
                let x1 = w - 1 - px(overlay::HUD_PAD_X) - 3;
                assert!(x1 - x0 + 1 >= HISTORY_CAP);
                let start = panel_logical_size(&panel).1 - overlay::HUD_PAD_Y - 4 * 32;
                for (i, color) in colors.iter().enumerate() {
                    let y = px(start + i as i32 * 32) + px(1) + 3;
                    for peak in peaks {
                        let x = x0 + peak * (x1 - x0) / (HISTORY_CAP - 1);
                        let top = &pic.texels[y * w + x - 1..=y * w + x + 1];
                        assert!(
                            top.iter()
                                .any(|rgb| rgb[0] > color[0] / 2 && rgb[1] > color[1] / 2),
                            "missing peak {peak} in strip {i} at scale {scale}"
                        );
                    }
                }
            }
            if std::env::var_os("PEGASUS_VISUAL_PROOF_DIR").is_some() {
                write_png("hud_spikes.png", &panel, 1.0);
            }
        }

        #[test]
        fn medium_frametime_graph_preserves_per_frame_sawtooth_and_renders_cleanly() {
            let mut recent = VecDeque::with_capacity(HISTORY_CAP);
            for i in 0..HISTORY_CAP {
                recent.push_back(if i % 2 == 0 { 7.6 } else { 34.0 });
            }
            let encoded = encode_frametime_history(&recent);
            assert_eq!(encoded.len(), HISTORY_CAP);
            let low = ((7.6_f32 / FRAMETIME_GRAPH_CEIL_MS) * 255.0).round() as u8;
            let high = ((34.0_f32 / FRAMETIME_GRAPH_CEIL_MS) * 255.0).round() as u8;
            assert_eq!(encoded[0], low);
            assert_eq!(encoded[1], high);
            assert_eq!(encoded[HISTORY_CAP - 2], low);
            assert_eq!(encoded[HISTORY_CAP - 1], high);
            assert!(high - low > 100, "sawtooth contrast must stay sharp");

            // Clamping: negative/NaN -> 0, >= 50ms -> 255.
            let edges = VecDeque::from([-1.0_f32, f32::NAN, 0.0, 25.0, 50.0, 120.0]);
            assert_eq!(
                encode_frametime_history(&edges),
                vec![0, 0, 0, 128, 255, 255]
            );

            let mut snap = sample_snapshot();
            snap.hist_frametime = encoded;
            let card = build_medium(&snap);
            for scale in [0.75_f32, 1.0, 1.25, 1.5, 2.0] {
                let pic = raster_panel(&card, scale);
                assert!(pic.width > 120 && pic.height > 200);
            }
        }

        #[test]
        fn busiest_hud_fits_supported_outputs() {
            let mut snap = sample_snapshot();
            snap.resident_hud = Some(("BACK-OFF (28.3G CAP)".into(), true));
            snap.pipelines_waiting = 2000;
            snap.pipelines_making = 12;
            snap.shader_heap = hud_telemetry::evaluate_shader_heap(
                hud_telemetry::HudGpuVendor::Nvidia,
                Some(512),
                hud_telemetry::PipelineHeapStats {
                    gfx_ready: 88_412,
                    cmp_ready: 2_144,
                    gfx_making: 10,
                    cmp_making: 2,
                    gfx_waiting: 1900,
                    cmp_waiting: 100,
                    runtime_misses: 99,
                    recompiled: 12,
                    gfx_code_bytes: 390 << 20,
                    cmp_code_bytes: 90 << 20,
                    manifest_entries: 90_556,
                },
            );
            assert!(snap.shader_heap.show_nv_profile_hint);
            snap.fg_each = 3;
            snap.fps = Some(120.0);
            snap.fg_shown_fps = Some(480.0);
            snap.frame_time_ms = Some(8.33);
            snap.fps_ceiling = 120;
            snap.dropped = Some(12.0);
            snap.copyback_mb = Some(6.2);
            snap.fg_draws_saved = Some(9999.0);
            snap.fg_waves = Some(450.0);
            for mode in [
                OverlayStyle::Mini,
                OverlayStyle::Simple,
                OverlayStyle::Medium,
                OverlayStyle::Extended,
            ] {
                let card = build_panel(mode, &snap);
                let logical = panel_logical_size(&card);
                for (w, h, requested) in [
                    (1280, 720, 1.0_f32),
                    (1280, 720, 2.25),
                    (1920, 1080, 1.0),
                    (2560, 1440, 1.25),
                    (3440, 1440, 1.5),
                    (3840, 2160, 2.0),
                    (3840, 2160, 2.25),
                    (5120, 1440, 1.5),
                ] {
                    let menu_width = (overlay::menu_ui::LOGICAL_W as f32
                        * overlay::menu_scale(w, h))
                    .round() as i32;
                    let menu = overlay::Rect::new(0, 0, menu_width, h as i32);
                    let budget = overlay::placement::hud_width(w, Some(menu));
                    let scale = overlay::placement::card_scale(requested, [budget, h], logical);
                    let pic = raster_panel(&card, scale);
                    let margin = (overlay::uploader::CORNER_MARGIN * scale).round() as u32;
                    let hud = overlay::placement::Content::Card
                        .destination(
                            overlay::AnchorSlot::TopLeft,
                            [w, h],
                            [pic.width, pic.height],
                            margin,
                        )
                        .unwrap();
                    let moved =
                        overlay::placement::clear_panels(hud, [w, h], [Some(menu), None]).unwrap();
                    assert!(
                        moved.x >= menu.right()
                            && moved.right() <= w as i32
                            && moved.bottom() <= h as i32
                    );
                    if h == 720
                        && requested == 1.0
                        && mode == OverlayStyle::Extended
                        && std::env::var_os("PEGASUS_VISUAL_PROOF_DIR").is_some()
                    {
                        write_png("hud_extended_720p.png", &card, scale);
                    }
                }
            }
        }

        #[test]
        fn framegraph_hud_row_fits_extended_box_without_truncation() {
            use crate::overlay::font::{self, FontRole};

            // Disabled: FRAMEGRAPH row is omitted completely.
            let mut off_snap = sample_snapshot();
            off_snap.fg_graph_enabled = false;
            let off_panel = build_panel(OverlayStyle::Extended, &off_snap);
            assert!(
                !off_panel
                    .rows
                    .iter()
                    .flat_map(|r| &r.pieces)
                    .any(|p| p.text == "FRAMEGRAPH")
            );

            // Warmup (enabled, before first 1 Hz publish): shows "-" cleanly.
            let mut warm_snap = sample_snapshot();
            warm_snap.fg_waves = None;
            assert_eq!(framegraph_text(&warm_snap), ("-".to_owned(), Shade::Dim));

            // Typical and worst-case large 4-digit counters must never overflow or
            // force truncation of either label or value across all HUD scales.
            let cases = [
                (33.0, 25.0, 987.0, 322.0, "33W 25L -987D RT 322B"),
                (450.0, 99.0, 9999.0, 999.0, "450W 99L -9999D RT 999B"),
            ];
            for (waves, lists, saved, fused, expected) in cases {
                let mut snap = sample_snapshot();
                snap.fg_waves = Some(waves);
                snap.fg_par_lists = Some(lists);
                snap.fg_draws_saved = Some(saved);
                snap.fg_rt_fused = Some(fused);
                let (val, tone) = framegraph_text(&snap);
                assert_eq!(val, expected);
                assert_eq!(tone, Shade::Active);

                let panel = build_panel(OverlayStyle::Extended, &snap);
                let row = panel
                    .rows
                    .iter()
                    .find(|r| r.pieces.first().is_some_and(|p| p.text == "FRAMEGRAPH"))
                    .expect("FRAMEGRAPH row present when framegraph enabled");
                assert_eq!(row.pieces.len(), 2);
                let left = &row.pieces[0].text;
                let right = &row.pieces[1].text;

                for scale in [0.75_f32, 1.0, 1.25, 1.5, 2.0] {
                    let (avail, label_px, value_px) =
                        crate::overlay::card_row_metrics_px(&panel, scale);
                    let lw = font::measure_text(FontRole::UiRegular, label_px, left).0;
                    let rw = font::measure_text(FontRole::MonoSemibold, value_px, right).0;
                    assert!(
                        rw <= avail,
                        "FRAMEGRAPH value `{right}` ({rw}px) exceeds card inner width ({avail}px) at scale {scale}"
                    );
                    assert!(
                        lw + rw + 10 <= avail,
                        "FRAMEGRAPH row `{left}` ({lw}px) + `{right}` ({rw}px) + 10px gap > {avail}px at scale {scale}"
                    );
                }
            }
        }

        #[test]
        fn focus_regain_outlier_discard_preserves_real_hitches_and_skips_alt_tab_plus_settle() {
            let mut ring = VecDeque::new();
            let mut sum = 0.0f32;
            let mut settle = 0u8;

            // Normal frames and heavy real hitches up to and including 417.0 ms are preserved.
            assert!(push_lows_sample(&mut ring, &mut sum, &mut settle, 16.5));
            assert!(push_lows_sample(&mut ring, &mut sum, &mut settle, 120.0));
            assert!(push_lows_sample(&mut ring, &mut sum, &mut settle, 417.0));
            assert_eq!(ring.len(), 3);
            assert_eq!(settle, 0);

            // Alt-Tab / OS modal gap (> 417.0 ms) is discarded along with the next 3 settle frames.
            assert!(!push_lows_sample(&mut ring, &mut sum, &mut settle, 417.1));
            assert_eq!(settle, FOCUS_REGAIN_SETTLE_FRAMES);
            assert!(!push_lows_sample(&mut ring, &mut sum, &mut settle, 85.0));
            assert_eq!(settle, 2);
            assert!(!push_lows_sample(&mut ring, &mut sum, &mut settle, 42.0));
            assert_eq!(settle, 1);
            assert!(!push_lows_sample(&mut ring, &mut sum, &mut settle, 21.0));
            assert_eq!(settle, 0);
            assert_eq!(ring.len(), 3);

            // 4th frame after the Alt-Tab gap resumes normal recording.
            assert!(push_lows_sample(&mut ring, &mut sum, &mut settle, 16.2));
            assert_eq!(ring.len(), 4);
            assert_eq!(ring.back().copied(), Some(16.2));

            // A second > 417 ms gap mid-settle resets the settle countdown cleanly to 3.
            assert!(!push_lows_sample(&mut ring, &mut sum, &mut settle, 1_500.0));
            assert!(!push_lows_sample(&mut ring, &mut sum, &mut settle, 18.0));
            assert_eq!(settle, 2);
            assert!(!push_lows_sample(&mut ring, &mut sum, &mut settle, 900.0));
            assert_eq!(settle, 3);
            for _ in 0..3 {
                assert!(!push_lows_sample(&mut ring, &mut sum, &mut settle, 17.0));
            }
            assert!(push_lows_sample(&mut ring, &mut sum, &mut settle, 16.0));
            assert_eq!(ring.len(), 5);
            assert!((ring.iter().copied().fold(0.0f32, f32::max) - 417.0).abs() < 1e-3);
        }

        #[test]
        fn extended_pipeline_latency_and_shader_heap_panels_render_cleanly_across_modes_and_vendors()
         {
            let has_text = |panel: &Card, needle: &str| {
                panel
                    .rows
                    .iter()
                    .flat_map(|r| &r.pieces)
                    .any(|p| p.text.contains(needle))
            };

            // 1. Simple and Medium HUD must stay completely free of the Extended latency/heap rows.
            let base = sample_snapshot();
            let simple = build_panel(OverlayStyle::Simple, &base);
            let medium = build_panel(OverlayStyle::Medium, &base);
            assert!(!has_text(&simple, "LATENCY") && !has_text(&simple, "SHADER HEAP"));
            assert!(!has_text(&medium, "LATENCY") && !has_text(&medium, "SHADER HEAP"));
            assert!(
                !medium
                    .rows
                    .iter()
                    .any(|r| matches!(r.look, RowStyle::StageLegend(_)))
            );

            // 2. Extended HUD with live hardware NVIDIA Reflex PC Latency + NVIDIA 2048 MB unlocked.
            let ext_hw = build_panel(OverlayStyle::Extended, &base);
            assert!(has_text(&ext_hw, "PC LATENCY") && !has_text(&ext_hw, "LATENCY (EST)"));
            assert!(has_text(&ext_hw, "24.8 ms (REFLEX)"));
            assert!(has_text(&ext_hw, "G:88412 C:2144 READY"));
            assert!(has_text(&ext_hw, "12M 1R · 90556 MAN"));
            assert!(has_text(&ext_hw, "SHADER HEAP"));
            assert!(has_text(&ext_hw, "390 / 2048 MB (G:312 C:78)"));
            assert!(!has_text(&ext_hw, "nv-profile --mb 2048"));
            assert!(
                ext_hw
                    .rows
                    .iter()
                    .any(|r| matches!(&r.look, RowStyle::StageLegend(items) if items.len() == 6))
            );
            {
                use crate::overlay::font::{self, FontRole};
                let row = ext_hw
                    .rows
                    .iter()
                    .find(|r| r.pieces.first().is_some_and(|p| p.text == "PC LATENCY"))
                    .expect("PC LATENCY row present");
                for scale in [0.75_f32, 1.0, 1.25, 1.5, 2.0] {
                    let (avail, label_px, value_px) =
                        crate::overlay::card_row_metrics_px(&ext_hw, scale);
                    let lw =
                        font::measure_text(FontRole::UiRegular, label_px, &row.pieces[0].text).0;
                    let rw =
                        font::measure_text(FontRole::MonoSemibold, value_px, &row.pieces[1].text).0;
                    assert!(
                        lw + rw + 10 <= avail,
                        "PC LATENCY row overflowed at scale {scale}: {lw} + {rw} + 10 > {avail}"
                    );
                }
            }
            for scale in [0.65_f32, 0.75, 1.0, 1.25, 1.5, 2.25] {
                let pic = raster_panel(&ext_hw, scale);
                assert!(pic.width > 120 && pic.height > 300);
            }

            // 3. Extended HUD without hardware Reflex (`LATENCY (EST)` + `~ms`, cross-vendor).
            let mut est_snap = sample_snapshot();
            est_snap.pipeline_latency.card_times_exact = false;
            est_snap.pipeline_latency.reflex_pc_latency_ms = None;
            let ext_est = build_panel(OverlayStyle::Extended, &est_snap);
            assert!(has_text(&ext_est, "LATENCY (EST)") && !has_text(&ext_est, "PC LATENCY"));
            assert!(has_text(&ext_est, "~23.5 ms"));

            // 4. Warmup (invalid latency) displays "-" cleanly with zero NaN/panics.
            let mut warm_snap = sample_snapshot();
            warm_snap.pipeline_latency = PipelineLatencySnapshot::default();
            let ext_warm = build_panel(OverlayStyle::Extended, &warm_snap);
            assert!(has_text(&ext_warm, "LATENCY (EST)"));
            let _ = raster_panel(&ext_warm, 1.0);

            // 5. NVIDIA default 512 MB cap at >= 75% triggers amber warning + nv-profile hint.
            let mut nv_warn = sample_snapshot();
            nv_warn.shader_heap = hud_telemetry::evaluate_shader_heap(
                hud_telemetry::HudGpuVendor::Nvidia,
                Some(512),
                hud_telemetry::PipelineHeapStats {
                    gfx_ready: 50_000,
                    cmp_ready: 2_000,
                    gfx_making: 0,
                    cmp_making: 0,
                    gfx_waiting: 0,
                    cmp_waiting: 0,
                    runtime_misses: 5,
                    recompiled: 0,
                    gfx_code_bytes: 320 << 20,
                    cmp_code_bytes: 80 << 20,
                    manifest_entries: 52_000,
                },
            );
            let ext_warn = build_panel(OverlayStyle::Extended, &nv_warn);
            assert!(has_text(&ext_warn, "400 / 512 MB (G:320 C:80)"));
            assert!(has_text(&ext_warn, "HEAP >= 75%"));
            assert!(has_text(&ext_warn, "nv-profile --mb 2048"));
            let _ = raster_panel(&ext_warn, 0.75);

            // 6. AMD and Intel GPUs display clean vendor-neutral shader footprint with zero NVIDIA hints.
            for (vendor, expected_label) in [
                (hud_telemetry::HudGpuVendor::Amd, "AMD SHADERS"),
                (hud_telemetry::HudGpuVendor::Intel, "INTEL SHADERS"),
                (hud_telemetry::HudGpuVendor::Other, "SHADER CODE"),
            ] {
                let mut non_nv = sample_snapshot();
                non_nv.shader_heap = hud_telemetry::evaluate_shader_heap(
                    vendor,
                    Some(512),
                    nv_warn.shader_heap.stats,
                );
                let ext_non_nv = build_panel(OverlayStyle::Extended, &non_nv);
                assert!(has_text(&ext_non_nv, expected_label));
                assert!(!has_text(&ext_non_nv, "SHADER HEAP"));
                assert!(has_text(&ext_non_nv, "400 MB (G:320 C:80)"));
                assert!(!has_text(&ext_non_nv, "nv-profile --mb 2048"));
                let _ = raster_panel(&ext_non_nv, 1.0);
            }
        }

        #[test]
        fn extended_hud_shows_frame_warp_readout_only_when_enabled() {
            let has_text = |panel: &Card, needle: &str| {
                panel
                    .rows
                    .iter()
                    .flat_map(|r| &r.pieces)
                    .any(|s| s.text.contains(needle))
            };
            // Default OFF: zero FRAME WARP row in Extended HUD.
            let off_snap = sample_snapshot();
            let off_panel = build_panel(OverlayStyle::Extended, &off_snap);
            assert!(!has_text(&off_panel, "FRAME WARP"));

            // Active Native warp: renders turn latency and angular delta cleanly.
            let mut active_snap = sample_snapshot();
            active_snap.frame_warp_hud = Some(("NATIVE 1.2ms Δ0.4°".to_owned(), false));
            let active_panel = build_panel(OverlayStyle::Extended, &active_snap);
            assert!(has_text(&active_panel, "FRAME WARP"));
            assert!(has_text(&active_panel, "NATIVE 1.2ms Δ0.4°"));
            let _ = raster_panel(&active_panel, 1.0);

            // Bypassed in menu: renders BYPASS (MENU) cleanly.
            let mut bypass_snap = sample_snapshot();
            bypass_snap.frame_warp_hud = Some(("BYPASS (MENU)".to_owned(), true));
            let bypass_panel = build_panel(OverlayStyle::Extended, &bypass_snap);
            assert!(has_text(&bypass_panel, "FRAME WARP"));
            assert!(has_text(&bypass_panel, "BYPASS (MENU)"));
            let _ = raster_panel(&bypass_panel, 0.75);
        }
    }
}
