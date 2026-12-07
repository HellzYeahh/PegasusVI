//! The performance HUD overlay (`Simple`, `Medium`, and `Extended` default),
//! drawn in the top-left corner ([`super::show_in_corner`]).
//!
//! Toggled with `F2` (`PEGASUS_PERF_OVERLAY=1`),
//! mode-cycled live with `Shift+F2` (`PEGASUS_OVERLAY_STYLE=simple|medium|extended`),
//! and configurable live from the `F1` Settings menu.
//!
//! Zero overhead when hidden: `frame()` checks one relaxed/acquire atomic and
//! returns immediately.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};

/// Performance HUD detail modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum OverlayStyle {
    Simple = 0,
    Medium = 1,
    #[default]
    Extended = 2,
}

impl OverlayStyle {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Simple,
            1 => Self::Medium,
            _ => Self::Extended,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "simple" => Some(Self::Simple),
            "1" | "medium" | "med" => Some(Self::Medium),
            "2" | "extended" | "ext" | "full" => Some(Self::Extended),
            _ => None,
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Simple => Self::Medium,
            Self::Medium => Self::Extended,
            Self::Extended => Self::Simple,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Simple => "simple",
            Self::Medium => "medium",
            Self::Extended => "extended",
        }
    }
}

/// Toggles of the panel so far, odd while it shows; [`UNREAD`] until the
/// environment was read.
static TOGGLES: AtomicU32 = AtomicU32::new(UNREAD);
const UNREAD: u32 = u32::MAX;

/// Active [`OverlayStyle`]; [`STYLE_UNREAD`] until environment variables are checked.
static STYLE: AtomicU8 = AtomicU8::new(STYLE_UNREAD);
const STYLE_UNREAD: u8 = u8::MAX;
/// Bumped whenever [`STYLE`] changes so the next frame refreshes immediately.
static STYLE_GEN: AtomicU32 = AtomicU32::new(0);

fn toggles() -> u32 {
    let t = TOGGLES.load(Ordering::Acquire);
    if t != UNREAD {
        return t;
    }
    let env_val = pegasus_core::env::var("PEGASUS_PERF_OVERLAY").ok();
    let on = env_val.is_some_and(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "" | "0" | "false" | "off"));
    let _ = TOGGLES.compare_exchange(UNREAD, u32::from(on), Ordering::AcqRel, Ordering::Acquire);
    TOGGLES.load(Ordering::Acquire)
}

/// Current HUD style (`Simple`, `Medium`, or `Extended`).
pub fn style() -> OverlayStyle {
    let raw = STYLE.load(Ordering::Acquire);
    if raw != STYLE_UNREAD {
        return OverlayStyle::from_u8(raw);
    }
    let env_style = pegasus_core::env::var("PEGASUS_OVERLAY_STYLE")
        .ok()
        .and_then(|v| OverlayStyle::parse(&v))
        .unwrap_or(OverlayStyle::Extended);
    let _ = STYLE.compare_exchange(STYLE_UNREAD, env_style as u8, Ordering::AcqRel, Ordering::Acquire);
    OverlayStyle::from_u8(STYLE.load(Ordering::Acquire))
}

/// Sets the active HUD style immediately.
pub fn set_style(next: OverlayStyle) {
    style();
    let _sampler = sampler::lock();
    STYLE.store(next as u8, Ordering::Release);
    STYLE_GEN.fetch_add(1, Ordering::AcqRel);
}

/// Cycles `Simple -> Medium -> Extended -> Simple` live, and shows the HUD if hidden.
pub fn cycle_style() -> OverlayStyle {
    let cur_toggles = toggles();
    let cur_style = style();
    let _sampler = sampler::lock();
    if cur_toggles % 2 == 0 {
        TOGGLES.fetch_add(1, Ordering::AcqRel);
    }
    let next = cur_style.next();
    STYLE.store(next as u8, Ordering::Release);
    STYLE_GEN.fetch_add(1, Ordering::AcqRel);
    next
}

/// Whether the F2 performance HUD is currently shown.
pub fn is_shown() -> bool {
    toggles() % 2 != 0
}

/// Explicitly shows or hides the F2 performance HUD.
pub fn set_shown(on: bool) {
    toggles();
    let _sampler = sampler::lock();
    let shown = TOGGLES.load(Ordering::Acquire) % 2 != 0;
    if shown != on {
        let next = TOGGLES.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        if next % 2 == 0 {
            super::hide_corner();
        }
    }
}

/// Shows the panel if it is hidden, hides it if it shows.
pub fn toggle() {
    toggles();
    let _sampler = sampler::lock();
    if TOGGLES.fetch_add(1, Ordering::AcqRel).wrapping_add(1) % 2 == 0 {
        super::hide_corner();
    }
}

/// Swap chain presents so far, on either path (the title's frames, and
/// frame generation's own with them).
static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// A swap chain present was made.
pub(crate) fn presented() {
    PRESENTS.fetch_add(1, Ordering::Relaxed);
}

/// Per-second GPU/submission telemetry from `host`'s `Meter::frame`, stored as f32 bits (`NaN` = `u32::MAX` before first 1s tick).
static BUSY: AtomicU32 = AtomicU32::new(u32::MAX);
static COPYBACK: AtomicU32 = AtomicU32::new(u32::MAX);
static DRAWS: AtomicU32 = AtomicU32::new(u32::MAX);
static DROPPED: AtomicU32 = AtomicU32::new(u32::MAX);

/// Updates the per-second GPU & submission counters (`host`'s meter).
pub(crate) fn second(busy_percent: f64, copyback_mb: f64, draws: f64, dropped: f64) {
    BUSY.store((busy_percent as f32).to_bits(), Ordering::Relaxed);
    COPYBACK.store((copyback_mb as f32).to_bits(), Ordering::Relaxed);
    DRAWS.store((draws as f32).to_bits(), Ordering::Relaxed);
    DROPPED.store((dropped as f32).to_bits(), Ordering::Relaxed);
}

pub(crate) use sampler::frame;

mod sampler {
    use std::collections::VecDeque;
    use std::sync::{Mutex, MutexGuard};
    use std::time::{Duration, Instant};

    use super::super::{Band, Panel, PillSegment, Row, Span, Tone};
    use super::{BUSY, COPYBACK, DRAWS, DROPPED, Ordering, OverlayStyle, PRESENTS, STYLE_GEN, TOGGLES, style, toggles};
    use crate::hostmem::{Place, Pool};

    const COLUMNS_SIMPLE: u16 = 34;
    const COLUMNS_FULL: u16 = 38;
    const GRAPH_HISTORY: usize = 160;
    const REFRESH: Duration = Duration::from_millis(250);
    const RATE_OVER_MS: f32 = 1000.0;
    const LOWS_OVER_MS: f32 = 60_000.0;
    const LOWS_LEAST: usize = 100;
    const PRESENT_SAMPLES: usize = 5;
    const ROW_LEAST: u64 = 64 << 20;
    const MAX_POOL_ROWS: usize = 5;

    const ALERT_CRIMSON: [u8; 3] = [224, 108, 98];
    const GENERATED_MINT: [u8; 3] = [126, 201, 154];
    const GRAPH_FPS_COLOUR: [u8; 3] = [223, 175, 94];
    const GRAPH_CPU_COLOUR: [u8; 3] = [217, 120, 85];
    const GRAPH_RAM_COLOUR: [u8; 3] = [229, 200, 139];
    const GRAPH_VRAM_COLOUR: [u8; 3] = [116, 190, 148];

    const FREE_POOL: [u8; 3] = [118, 138, 168];
    const OTHER_POOL: [u8; 3] = [150, 142, 130];
    const UNNAMED_POOL: [u8; 3] = [104, 96, 86];

    pub(super) struct Snapshot {
        pub(super) fps: Option<f32>,
        pub(super) fg_shown_fps: Option<f64>,
        pub(super) frame_ms: Option<f32>,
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
        pub(super) rt_active: bool,
        pub(super) rt_tier: u64,
        pub(super) rt_vram_bytes: u64,
        pub(super) gpu_busy: Option<f32>,
        pub(super) copyback_mb: Option<f32>,
        pub(super) draws: Option<f32>,
        pub(super) dropped: Option<f32>,
        pub(super) game_ram_bytes: u64,
        pub(super) vram_used: Option<u64>,
        pub(super) vram_target: Option<u64>,
        pub(super) vram_budget: Option<u64>,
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
        pub(super) specs: [String; 4],
        pub(super) fps_ceiling: u32,
        pub(super) hist_fps: Vec<u8>,
        pub(super) hist_cpu: Vec<u8>,
        pub(super) hist_ram: Vec<u8>,
        pub(super) hist_vram: Vec<u8>,
    }

    pub(super) struct Sampler {
        toggles: u32,
        style_gen: u32,
        last: Instant,
        times: VecDeque<f32>,
        minute: VecDeque<f32>,
        minute_ms: f32,
        refreshed: Option<Instant>,
        presents: VecDeque<(Instant, u64)>,
        cpu_prev: Option<((u64, u64, u64), Instant)>,
        hist_fps: VecDeque<u8>,
        hist_cpu: VecDeque<u8>,
        hist_ram: VecDeque<u8>,
        hist_vram: VecDeque<u8>,
    }

    static SAMPLER: Mutex<Option<Sampler>> = Mutex::new(None);

    pub(super) fn lock() -> MutexGuard<'static, Option<Sampler>> {
        SAMPLER.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn frame() {
        if toggles() % 2 == 0 {
            return;
        }
        let mut held = lock();
        let t = TOGGLES.load(Ordering::Acquire);
        if t % 2 == 0 {
            return;
        }
        let style_epoch = STYLE_GEN.load(Ordering::Acquire);
        let now = Instant::now();
        if held.as_ref().is_none_or(|s| s.toggles != t) {
            *held = Some(Sampler {
                toggles: t,
                style_gen: style_epoch,
                last: now,
                times: VecDeque::with_capacity(GRAPH_HISTORY + 1),
                minute: VecDeque::new(),
                minute_ms: 0.0,
                refreshed: None,
                presents: VecDeque::with_capacity(PRESENT_SAMPLES + 1),
                cpu_prev: Some((cpu_times(), now)),
                hist_fps: VecDeque::with_capacity(GRAPH_HISTORY + 1),
                hist_cpu: VecDeque::with_capacity(GRAPH_HISTORY + 1),
                hist_ram: VecDeque::with_capacity(GRAPH_HISTORY + 1),
                hist_vram: VecDeque::with_capacity(GRAPH_HISTORY + 1),
            });
        }
        let s = held.as_mut().expect("sampler initialized");
        if s.refreshed.is_some() {
            let ms = now.duration_since(s.last).as_secs_f32() * 1000.0;
            s.times.push_back(ms);
            if s.times.len() > GRAPH_HISTORY {
                s.times.pop_front();
            }
            s.minute.push_back(ms);
            s.minute_ms += ms;
            while s.minute.len() > 1 && s.minute_ms - s.minute[0] >= LOWS_OVER_MS {
                s.minute_ms -= s.minute.pop_front().unwrap_or(0.0);
            }
        }
        s.last = now;
        let style_changed = s.style_gen != style_epoch;
        if !style_changed && s.refreshed.is_some_and(|at| now.duration_since(at) < REFRESH) {
            return;
        }
        s.style_gen = style_epoch;
        s.refreshed = Some(now);
        s.presents.push_back((now, PRESENTS.load(Ordering::Relaxed)));
        if s.presents.len() > PRESENT_SAMPLES {
            s.presents.pop_front();
        }
        let active_style = style();
        let snap = s.snapshot(now);
        super::super::show_in_corner(build_panel(active_style, &snap));
    }

    pub(super) fn push_ring(ring: &mut VecDeque<u8>, norm_0_to_1: f64) {
        if ring.len() >= GRAPH_HISTORY {
            ring.pop_front();
        }
        let v = (norm_0_to_1.clamp(0.0, 1.0) * 255.0).round() as u8;
        ring.push_back(v);
    }

    fn cpu_times() -> (u64, u64, u64) {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes, GetSystemTimes};
        let t = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime);
        let z = || FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let (mut created, mut exited, mut kernel, mut user) = (z(), z(), z(), z());
        // SAFETY: current process handle and writable FILETIME structs.
        unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) };
        let (mut idle, mut sys_kernel, mut sys_user) = (z(), z(), z());
        // SAFETY: writable FILETIME structs.
        unsafe { GetSystemTimes(&mut idle, &mut sys_kernel, &mut sys_user) };
        (t(kernel) + t(user), t(idle), t(sys_kernel) + t(sys_user))
    }

    fn cpu_percent(before: (u64, u64, u64), now: (u64, u64, u64), seconds: f64, cores: f64) -> (f64, f64) {
        let ours = now.0.saturating_sub(before.0) as f64 / 1e7;
        let game = 100.0 * ours / (seconds * cores).max(1e-9);
        let (idle, all) = (
            now.1.saturating_sub(before.1) as f64,
            now.2.saturating_sub(before.2) as f64,
        );
        let pc = if all > 0.0 { 100.0 * (all - idle) / all } else { 0.0 };
        (game.clamp(0.0, 100.0), pc.clamp(0.0, 100.0))
    }

    fn pc_memory() -> (u64, u64, u64) {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: POD struct filled by GlobalMemoryStatusEx.
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: sized structure.
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
            (m.ullAvailPhys, m.ullTotalPhys, m.ullAvailPageFile)
        } else {
            (0, 0, 0)
        }
    }

    fn pool_colour(pool: Pool) -> [u8; 3] {
        match pool {
            Pool::Streamed => [112, 172, 240],
            Pool::Textures => [232, 152, 86],
            Pool::Copies => [126, 201, 154],
            Pool::FedHeap => [230, 196, 100],
            Pool::Geometry => [188, 142, 232],
            Pool::RayTracing => [228, 114, 128],
            Pool::Bind => [106, 198, 198],
            Pool::FrameGen => [224, 142, 196],
            Pool::Sharpen => [146, 214, 170],
            Pool::Upload => [176, 198, 108],
            Pool::ReadBack => [204, 168, 130],
            Pool::Diagnostics => [168, 168, 198],
            Pool::AliasPool => [216, 218, 128],
        }
    }

    impl Sampler {
        fn snapshot(&mut self, now: Instant) -> Snapshot {
            let fg_each = crate::dlssfg::generated_each();
            let fg_shown_fps = match (self.presents.front(), self.presents.back()) {
                (Some(&(t0, c0)), Some(&(t1, c1))) if fg_each > 0 && t1 > t0 => {
                    Some((c1 - c0) as f64 / t1.duration_since(t0).as_secs_f64())
                }
                _ => None,
            };
            let (mut n, mut sum) = (0u32, 0.0f32);
            for &ms in self.times.iter().rev() {
                if sum >= RATE_OVER_MS {
                    break;
                }
                (n, sum) = (n + 1, sum + ms);
            }
            let fps = (n > 0 && sum > 0.0).then(|| n as f32 * 1000.0 / sum);
            let frame_ms = (n > 0).then(|| sum / n as f32);

            let mut slowest: Vec<f32> = self.minute.iter().copied().collect();
            slowest.sort_by(|a, b| b.total_cmp(a));
            let low = |share: f32| {
                let k = ((slowest.len() as f32 * share).ceil() as usize).max(1);
                slowest[..k].iter().sum::<f32>() / k as f32
            };
            let (low_1pct_ms, low_01pct_ms, longest_ms) = if slowest.len() >= LOWS_LEAST {
                (Some(low(0.01)), Some(low(0.001)), Some(slowest[0]))
            } else {
                (None, None, None)
            };

            let cores = std::thread::available_parallelism().map_or(1, |c| c.get()) as f64;
            let now_cpu = cpu_times();
            let (cpu_game_pct, cpu_pc_pct) = match self.cpu_prev.replace((now_cpu, now)) {
                Some((before, at)) => {
                    cpu_percent(before, now_cpu, now.saturating_duration_since(at).as_secs_f64(), cores)
                }
                None => (0.0, 0.0),
            };
            let (free_ram, total_ram, commit_left) = pc_memory();
            let game_ram_bytes = crate::host::private_resident();

            let load_stat = |a: &super::AtomicU32| {
                let v = f32::from_bits(a.load(Ordering::Relaxed));
                (!v.is_nan()).then_some(v)
            };
            let gpu_busy = load_stat(&BUSY);
            let copyback_mb = load_stat(&COPYBACK);
            let draws = load_stat(&DRAWS);
            let dropped = load_stat(&DROPPED);

            let groups = crate::host::host().and_then(|h| h.video_memory_groups());
            let (vram_budget, vram_used, shared_budget, shared_used) = match groups {
                Some([own, shared]) => (Some(own[0]), Some(own[1]), Some(shared[0]), Some(shared[1])),
                None => (None, None, None, None),
            };
            let vram_target = vram_budget.map(|b| crate::cardmem::figures().map_or(b, |f| f.target()));

            let acct = crate::hostmem::now();
            let rt_vram_bytes = acct.pools[Pool::RayTracing as usize][Place::Card as usize];
            let mut pools: Vec<(String, u64, [u8; 3], bool)> = acct
                .largest(Place::Card)
                .into_iter()
                .map(|(p, bytes)| (p.name().to_owned(), bytes, pool_colour(p), false))
                .collect();
            if acct.free[Place::Card as usize] > 0 {
                pools.push((
                    pegasus_core::i18n::text("perf.heaps_free").to_owned(),
                    acct.free[Place::Card as usize],
                    FREE_POOL,
                    false,
                ));
            }
            pools.sort_by_key(|p| std::cmp::Reverse(p.1));
            let named = acct.total(Place::Card);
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
                _ => 0.0,
            };
            push_ring(&mut self.hist_fps, fps_norm);
            push_ring(&mut self.hist_cpu, cpu_game_pct / 100.0);
            push_ring(&mut self.hist_ram, ram_norm);
            push_ring(&mut self.hist_vram, vram_norm);

            let [rw, rh, ow, oh] = crate::dlss::last_sizes();
            let upscaler = crate::dlss::upscaler();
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
            } else if upscaler != crate::dlss::OWN
                && let Some(out) = output
            {
                let (sw, sh) = crate::dlss::render_size(out[0] as i32, out[1] as i32);
                Some([sw as u32, sh as u32])
            } else {
                None
            };

            let (rt_active, rt_tier) = crate::rt::status_info();
            let [made, loaded, making, waiting] = crate::pipeline::host_counts();

            let console = match crate::console::current() {
                crate::console::Console::SeriesX => "SERIES X",
                crate::console::Console::SeriesS => "SERIES S",
            };

            Snapshot {
                fps,
                fg_shown_fps,
                frame_ms,
                low_1pct_ms,
                low_01pct_ms,
                longest_ms,
                console,
                build_sha: env!("PEGASUS_GIT_SHA"),
                scene,
                output,
                upscaler,
                upscaler_scale,
                fsr_version: crate::fsr::version(),
                fg_each,
                fg_generator: crate::dlssfg::running().map(|g| g.name()),
                rt_active,
                rt_tier,
                rt_vram_bytes,
                gpu_busy,
                copyback_mb,
                draws,
                dropped,
                game_ram_bytes,
                vram_used,
                vram_target,
                vram_budget,
                shared_used,
                shared_budget,
                pools,
                pools_unnamed,
                cpu_game_pct,
                cpu_pc_pct,
                free_ram,
                total_ram,
                commit_left,
                pipelines_ready: made + loaded,
                pipelines_making: making,
                pipelines_waiting: waiting,
                specs: super::super::specs::lines(COLUMNS_FULL as usize),
                fps_ceiling,
                hist_fps: self.hist_fps.iter().copied().collect(),
                hist_cpu: self.hist_cpu.iter().copied().collect(),
                hist_ram: self.hist_ram.iter().copied().collect(),
                hist_vram: self.hist_vram.iter().copied().collect(),
            }
        }
    }

    fn span(column: u16, text: impl Into<String>, tone: Tone) -> Span {
        Span {
            column,
            text: text.into(),
            tone,
        }
    }

    fn right(cols: u16, text: impl Into<String>, tone: Tone) -> Span {
        let text = text.into();
        let w = pegasus_core::i18n::display_width(&text) as u16;
        span(cols.saturating_sub(w), text, tone)
    }

    fn line(cols: u16, label: &str, value: impl Into<String>, tone: Tone) -> Row {
        Row {
            band: Band::Plain,
            spans: vec![span(0, label, Tone::Text), right(cols, value, tone)],
        }
    }

    fn dim_line(cols: u16, label: &str, value: impl Into<String>, tone: Tone) -> Row {
        Row {
            band: Band::Plain,
            spans: vec![span(0, label, Tone::Dim), right(cols, value, tone)],
        }
    }

    fn rule() -> Row {
        Row {
            band: Band::Rule,
            spans: Vec::new(),
        }
    }

    fn gb(bytes: u64) -> f64 {
        bytes as f64 / f64::from(1u32 << 30)
    }

    fn size_label(bytes: u64) -> String {
        if bytes >= 1 << 30 {
            format!("{:.1} GB", gb(bytes))
        } else {
            format!("{} MB", bytes >> 20)
        }
    }

    fn rate_and_time(ms: f32) -> String {
        let time = if ms < 99.95 {
            format!("{ms:.1}")
        } else {
            format!("{ms:.0}")
        };
        format!("{:>3.0} FPS {time:>5} MS", 1000.0 / ms.max(0.001))
    }

    fn hero_fps_row(cols: u16, snap: &Snapshot) -> Row {
        let mut spans = Vec::new();
        if let Some(fps) = snap.fps {
            let rate = if snap.fg_shown_fps.is_some() {
                format!("{fps:.0}")
            } else {
                format!("{fps:.1}")
            };
            let mut after = rate.chars().count() as u16 * 2 + 1;
            spans.push(span(0, rate, Tone::Value));
            if let Some(shown) = snap.fg_shown_fps {
                let text = format!("({shown:.0})");
                let w = text.chars().count() as u16;
                spans.push(span(after, text, Tone::Rgb(GENERATED_MINT)));
                after += w + 1;
            }
            spans.push(span(after, "FPS", Tone::Dim));
        } else {
            spans.push(span(0, "-", Tone::Dim));
            spans.push(span(3, "FPS", Tone::Dim));
        }
        let tag = match snap.fg_generator {
            Some(fg_name) if snap.fg_each > 0 => format!("FG {}X ({fg_name})", snap.fg_each + 1),
            _ => String::new(),
        };
        if !tag.is_empty() {
            spans.push(right(cols, tag, Tone::Now));
        }
        Row {
            band: Band::Head,
            spans,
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

    fn upscaler_text(snap: &Snapshot, compact: bool) -> (String, Tone) {
        let ratio = match (snap.scene, snap.output) {
            (Some([sw, _]), Some([ow, _])) if ow > 0 => sw as f32 / ow as f32,
            _ => snap.upscaler_scale,
        };
        match snap.upscaler {
            crate::dlss::DLSS => {
                // Ray Reconstruction where it made the last frames, by what ran, not by
                // what is asked.
                let name = if crate::dlss::ray_reconstruction_active() { "DLSS-RR" } else { "DLSS" };
                let text = if compact {
                    format!("{name} {}", upscaler_mode_short(ratio))
                } else {
                    format!("{name} {} ({ratio:.2}X)", upscaler_mode_full(ratio))
                };
                (text, Tone::Now)
            }
            crate::dlss::FSR => {
                let text = if compact {
                    format!("FSR {}", upscaler_mode_short(ratio))
                } else if let Some(v) = &snap.fsr_version {
                    format!("FSR {v} ({ratio:.2}X)")
                } else {
                    format!("FSR ({ratio:.2}X)")
                };
                (text, Tone::Now)
            }
            _ => ("OFF".to_owned(), Tone::Dim),
        }
    }

    fn fg_text(snap: &Snapshot) -> (String, Tone) {
        if snap.fg_each > 0 {
            let mult = snap.fg_each + 1;
            let text = match snap.fg_generator {
                Some(fg_name) => format!("{fg_name} {mult}X"),
                None => format!("{mult}X"),
            };
            (text, Tone::Now)
        } else {
            ("OFF".to_owned(), Tone::Dim)
        }
    }

    fn rt_text(snap: &Snapshot, with_mb: bool) -> (String, Tone) {
        if snap.rt_active {
            let ver = if snap.rt_tier >= 10 {
                format!("DXR {}.{}", snap.rt_tier / 10, snap.rt_tier % 10)
            } else {
                "DXR".to_owned()
            };
            // Full RT by what this run has, not by what is asked (`crate::fullrt`).
            let state = if crate::fullrt::on() { "FULL RT" } else { "ON" };
            let text = if with_mb && snap.rt_vram_bytes >= (1 << 20) {
                format!("{ver} {state} ({} MB)", snap.rt_vram_bytes >> 20)
            } else {
                format!("{ver} {state}")
            };
            (text, Tone::Now)
        } else {
            ("OFF".to_owned(), Tone::Dim)
        }
    }

    fn vram_tone(used: u64, budget: u64) -> Tone {
        if budget > 0 && used > budget * 90 / 100 {
            Tone::Rgb(ALERT_CRIMSON)
        } else if budget > 0 && used > budget * 75 / 100 {
            Tone::Fixed
        } else {
            Tone::Value
        }
    }

    fn push_pipeline_rows(rows: &mut Vec<Row>, cols: u16, snap: &Snapshot, show_detail: bool) {
        if snap.pipelines_waiting > 0 {
            rows.push(line(
                cols,
                "PIPELINES",
                format!("{} / {} MAKING", snap.pipelines_ready, snap.pipelines_waiting),
                Tone::Fixed,
            ));
            if show_detail {
                let queued = snap.pipelines_waiting.saturating_sub(snap.pipelines_making);
                rows.push(dim_line(
                    cols,
                    "COMPILING",
                    format!("{} NOW, {queued} QUEUED", snap.pipelines_making),
                    Tone::Fixed,
                ));
            }
        } else {
            rows.push(line(cols, "PIPELINES", format!("{} READY", snap.pipelines_ready), Tone::Now));
        }
    }

    fn push_vram_pools(rows: &mut Vec<Row>, cols: u16, snap: &Snapshot, budget: u64, used: u64) {
        let scale = budget.max(used).max(1);
        let share = |bytes: u64| (u128::from(bytes) * u128::from(u16::MAX) / u128::from(scale)) as u16;
        let meter = |parts: Vec<(u16, [u8; 3])>, mark: Option<u16>, thick: u8| Row {
            band: Band::Meter { parts, mark, thick },
            spans: Vec::new(),
        };

        let mut parts = snap.pools.clone();
        let stacked: Vec<(u16, [u8; 3])> = parts
            .iter()
            .map(|(_, bytes, c, _)| (share(*bytes), *c))
            .chain([(share(snap.pools_unnamed), UNNAMED_POOL)])
            .collect();
        rows.push(meter(stacked, Some(share(budget)), 4));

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

        let mut small = 0u64;
        let mut shown = Vec::with_capacity(MAX_POOL_ROWS + 1);
        for item in parts {
            if item.1 >= ROW_LEAST && shown.len() < MAX_POOL_ROWS {
                shown.push(item);
            } else {
                small += item.1;
            }
        }
        if small > 0 {
            shown.push((
                pegasus_core::i18n::text("perf.smaller_pools").to_owned(),
                small,
                OTHER_POOL,
                false,
            ));
        }

        for (name, bytes, colour, is_dim) in shown {
            let label = name.to_ascii_uppercase();
            let t = if is_dim { Tone::Dim } else { Tone::Rgb(colour) };
            rows.push(Row {
                band: Band::Plain,
                spans: vec![span(0, label, t), right(cols, size_label(bytes), Tone::Text)],
            });
            rows.push(meter(vec![(share(bytes), colour)], None, 2));
        }
    }

    pub(super) fn build_panel(mode: OverlayStyle, snap: &Snapshot) -> Panel {
        match mode {
            OverlayStyle::Simple => build_simple(snap),
            OverlayStyle::Medium => build_medium(snap),
            OverlayStyle::Extended => build_extended(snap),
        }
    }

    fn build_simple(snap: &Snapshot) -> Panel {
        let mut segments = Vec::with_capacity(7);
        let fps_val = match (snap.fps, snap.fg_shown_fps) {
            (Some(fps), Some(shown)) => format!("{fps:.0} ({shown:.0}) FPS"),
            (Some(fps), None) => format!("{fps:.1} FPS"),
            _ => "- FPS".to_owned(),
        };
        segments.push(PillSegment {
            label: String::new(),
            value: fps_val,
            value_tone: Tone::Value,
        });
        if let Some(fg_name) = snap.fg_generator
            && snap.fg_each > 0
        {
            segments.push(PillSegment {
                label: "FG".to_owned(),
                value: format!("{}x {fg_name}", snap.fg_each + 1),
                value_tone: Tone::Now,
            });
        }
        segments.push(PillSegment {
            label: "FRAME".to_owned(),
            value: snap.frame_ms.map_or_else(|| "-".to_owned(), |ms| format!("{ms:.1} ms")),
            value_tone: Tone::Text,
        });
        segments.push(PillSegment {
            label: "CPU".to_owned(),
            value: format!("{:.0}%", snap.cpu_game_pct),
            value_tone: Tone::Text,
        });
        let gpu_val = snap.gpu_busy.map_or_else(|| "-".to_owned(), |b| format!("{b:.0}%"));
        segments.push(PillSegment {
            label: "GPU".to_owned(),
            value: gpu_val,
            value_tone: if snap.copyback_mb.is_some_and(|cb| cb >= 5.0) {
                Tone::Rgb(ALERT_CRIMSON)
            } else {
                Tone::Text
            },
        });
        segments.push(PillSegment {
            label: "RAM".to_owned(),
            value: format!("{:.1}G", gb(snap.game_ram_bytes)),
            value_tone: Tone::Text,
        });
        let (vram_val, vt) = match (snap.vram_used, snap.vram_budget) {
            (Some(u), Some(b)) => (format!("{:.1}/{:.1}G", gb(u), gb(b)), vram_tone(u, b)),
            _ => ("-".to_owned(), Tone::Dim),
        };
        segments.push(PillSegment {
            label: "VRAM".to_owned(),
            value: vram_val,
            value_tone: vt,
        });
        Panel {
            columns: COLUMNS_SIMPLE,
            rows: vec![Row {
                band: Band::Pill(segments),
                spans: Vec::new(),
            }],
        }
    }

    fn build_medium(snap: &Snapshot) -> Panel {
        let cols = COLUMNS_FULL;
        let mut rows = vec![hero_fps_row(cols, snap)];
        rows.push(line(
            cols,
            "FRAME",
            snap.frame_ms.map_or_else(|| "-".to_owned(), |ms| format!("{ms:.1} MS")),
            Tone::Text,
        ));
        rows.push(line(
            cols,
            "1% LOW",
            snap.low_1pct_ms.map_or_else(|| "-".to_owned(), rate_and_time),
            if snap.low_1pct_ms.is_some() { Tone::Value } else { Tone::Dim },
        ));
        rows.push(dim_line(
            cols,
            "LONGEST",
            snap.longest_ms.map_or_else(|| "-".to_owned(), rate_and_time),
            Tone::Dim,
        ));

        rows.push(rule());
        let scene_text = snap
            .scene
            .map_or_else(|| "-".to_owned(), |[w, h]| format!("{w}X{h}"));
        let output_text = snap
            .output
            .map_or_else(|| "-".to_owned(), |[w, h]| format!("{w}X{h}"));
        rows.push(line(cols, "SCENE", scene_text, Tone::Text));
        rows.push(line(cols, "OUTPUT", output_text, Tone::Text));
        let (up_t, up_c) = upscaler_text(snap, true);
        rows.push(line(cols, "UPSCALER", up_t, up_c));
        let (fg_t, fg_c) = fg_text(snap);
        rows.push(line(cols, "FRAME GEN", fg_t, fg_c));
        let (rt_t, rt_c) = rt_text(snap, false);
        rows.push(line(cols, "RAY TRACING", rt_t, rt_c));

        rows.push(rule());
        rows.push(line(
            cols,
            "GPU BUSY",
            snap.gpu_busy.map_or_else(|| "-".to_owned(), |b| format!("{b:.0}%")),
            Tone::Text,
        ));
        rows.push(line(
            cols,
            "COPYBACK",
            snap.copyback_mb.map_or_else(|| "-".to_owned(), |c| format!("{c:.1} MB/F")),
            if snap.copyback_mb.is_some_and(|c| c >= 5.0) {
                Tone::Rgb(ALERT_CRIMSON)
            } else {
                Tone::Now
            },
        ));
        rows.push(line(
            cols,
            "DRAWS",
            snap.draws.map_or_else(|| "-".to_owned(), |d| format!("{d:.0}")),
            Tone::Text,
        ));
        let (drop_t, drop_c) = match snap.dropped {
            Some(d) if d >= 1.0 => (format!("{d:.0}"), Tone::Rgb(ALERT_CRIMSON)),
            Some(_) => ("0".to_owned(), Tone::Now),
            None => ("-".to_owned(), Tone::Dim),
        };
        rows.push(line(cols, "DROPPED", drop_t, drop_c));

        rows.push(rule());
        rows.push(line(cols, "GAME RAM", format!("{:.1} GB", gb(snap.game_ram_bytes)), Tone::Text));
        let (vram_text, vt) = match (snap.vram_used, snap.vram_budget) {
            (Some(u), Some(b)) => (format!("{:.1} / {:.1} GB", gb(u), gb(b)), vram_tone(u, b)),
            _ => ("-".to_owned(), Tone::Dim),
        };
        rows.push(line(cols, "VRAM", vram_text, vt));
        rows.push(dim_line(
            cols,
            "SHARED",
            snap.shared_used.map_or_else(|| "-".to_owned(), |s| format!("{:.1} GB", gb(s))),
            Tone::Dim,
        ));

        rows.push(rule());
        rows.push(line(cols, "CPU GAME", format!("{:.0}%", snap.cpu_game_pct), Tone::Text));
        rows.push(line(cols, "CPU PC", format!("{:.0}%", snap.cpu_pc_pct), Tone::Text));
        let free_tone = if snap.free_ram < (3u64 << 30) {
            Tone::Rgb(ALERT_CRIMSON)
        } else {
            Tone::Text
        };
        rows.push(line(
            cols,
            "FREE RAM",
            format!("{:.1} / {:.0} GB", gb(snap.free_ram), gb(snap.total_ram)),
            free_tone,
        ));
        push_pipeline_rows(&mut rows, cols, snap, false);

        rows.push(rule());
        rows.push(Row {
            band: Band::Plain,
            spans: vec![span(0, format!("PegasusVI 2.0 · {}", snap.build_sha), Tone::Dim)],
        });
        Panel { columns: cols, rows }
    }

    fn build_extended(snap: &Snapshot) -> Panel {
        let cols = COLUMNS_FULL;
        let mut rows = vec![hero_fps_row(cols, snap)];

        // 1. Frame Pacing
        rows.push(line(
            cols,
            "FRAME",
            snap.frame_ms.map_or_else(|| "-".to_owned(), |ms| format!("{ms:.1} MS")),
            Tone::Text,
        ));
        rows.push(line(
            cols,
            "1% LOW",
            snap.low_1pct_ms.map_or_else(|| "-".to_owned(), rate_and_time),
            if snap.low_1pct_ms.is_some() { Tone::Value } else { Tone::Dim },
        ));
        rows.push(line(
            cols,
            "0.1% LOW",
            snap.low_01pct_ms.map_or_else(|| "-".to_owned(), rate_and_time),
            if snap.low_01pct_ms.is_some() { Tone::Value } else { Tone::Dim },
        ));
        rows.push(dim_line(
            cols,
            "LONGEST",
            snap.longest_ms.map_or_else(|| "-".to_owned(), rate_and_time),
            Tone::Dim,
        ));

        // 2. Build & Target
        rows.push(rule());
        rows.push(line(cols, "CONSOLE", snap.console, Tone::Text));
        rows.push(dim_line(cols, "BUILD", format!("PEGASUSVI 2.0 {}", snap.build_sha.to_ascii_uppercase()), Tone::Dim));

        // 3. Render Pipeline
        rows.push(rule());
        rows.push(line(
            cols,
            "SCENE",
            snap.scene.map_or_else(|| "-".to_owned(), |[w, h]| format!("{w}X{h}")),
            Tone::Text,
        ));
        rows.push(line(
            cols,
            "OUTPUT",
            snap.output.map_or_else(|| "-".to_owned(), |[w, h]| format!("{w}X{h}")),
            Tone::Text,
        ));
        let (up_t, up_c) = upscaler_text(snap, false);
        rows.push(line(cols, "UPSCALER", up_t, up_c));
        let (fg_t, fg_c) = fg_text(snap);
        rows.push(line(cols, "FRAME GEN", fg_t, fg_c));
        let (rt_t, rt_c) = rt_text(snap, true);
        rows.push(line(cols, "RAY TRACING", rt_t, rt_c));

        // 4. GPU & Submission
        rows.push(rule());
        rows.push(line(
            cols,
            "GPU BUSY",
            snap.gpu_busy.map_or_else(|| "-".to_owned(), |b| format!("{b:.0}%")),
            Tone::Text,
        ));
        rows.push(line(
            cols,
            "COPYBACK",
            snap.copyback_mb.map_or_else(|| "-".to_owned(), |c| format!("{c:.1} MB/F")),
            if snap.copyback_mb.is_some_and(|c| c >= 5.0) {
                Tone::Rgb(ALERT_CRIMSON)
            } else {
                Tone::Now
            },
        ));
        rows.push(line(
            cols,
            "DRAWS",
            snap.draws.map_or_else(|| "-".to_owned(), |d| format!("{d:.0}")),
            Tone::Text,
        ));
        let (drop_t, drop_c) = match snap.dropped {
            Some(d) if d >= 1.0 => (format!("{d:.0}"), Tone::Rgb(ALERT_CRIMSON)),
            Some(_) => ("0".to_owned(), Tone::Now),
            None => ("-".to_owned(), Tone::Dim),
        };
        rows.push(line(cols, "DROPPED", drop_t, drop_c));

        // 5. Memory & v2 VRAM Pool Breakdown
        rows.push(rule());
        rows.push(line(cols, "GAME RAM", format!("{:.1} GB", gb(snap.game_ram_bytes)), Tone::Text));
        if let (Some(used), Some(budget)) = (snap.vram_used, snap.vram_budget) {
            let target = snap.vram_target.unwrap_or(budget);
            rows.push(line(
                cols,
                "VRAM",
                format!("{:.1} / {:.1} / {:.1} GB", gb(used), gb(target), gb(budget)),
                vram_tone(used, budget),
            ));
            push_vram_pools(&mut rows, cols, snap, budget, used);
            if let (Some(su), Some(sb)) = (snap.shared_used, snap.shared_budget)
                && su >= (1 << 27)
            {
                rows.push(dim_line(
                    cols,
                    "SHARED",
                    format!("{:.1} / {:.1} GB", gb(su), gb(sb)),
                    if su > sb { Tone::Rgb(ALERT_CRIMSON) } else { Tone::Dim },
                ));
            }
        } else {
            rows.push(line(cols, "VRAM", "-", Tone::Dim));
        }

        // 6. System & Pipelines
        rows.push(rule());
        rows.push(line(cols, "CPU GAME", format!("{:.0}%", snap.cpu_game_pct), Tone::Text));
        rows.push(line(cols, "CPU PC", format!("{:.0}%", snap.cpu_pc_pct), Tone::Text));
        let free_tone = if snap.free_ram < (3u64 << 30) {
            Tone::Rgb(ALERT_CRIMSON)
        } else if snap.free_ram < (6u64 << 30) {
            Tone::Fixed
        } else {
            Tone::Text
        };
        rows.push(line(
            cols,
            "FREE RAM",
            format!("{:.1} / {:.0} GB", gb(snap.free_ram), gb(snap.total_ram)),
            free_tone,
        ));
        rows.push(dim_line(cols, "RAM+PF LEFT", format!("{:.1} GB", gb(snap.commit_left)), Tone::Dim));
        push_pipeline_rows(&mut rows, cols, snap, true);

        // 7. Hardware Specs Footer (cached once)
        rows.push(rule());
        for spec_line in &snap.specs {
            rows.push(Row {
                band: Band::Plain,
                spans: vec![span(0, spec_line.clone(), Tone::Dim)],
            });
        }

        // 8. 4 Rolling Strip Graphs
        rows.push(rule());
        let fps_label = format!("FPS/{}", snap.fps_ceiling);
        for (label, samples, colour) in [
            (fps_label.as_str(), &snap.hist_fps, GRAPH_FPS_COLOUR),
            ("CPU", &snap.hist_cpu, GRAPH_CPU_COLOUR),
            ("RAM/PC", &snap.hist_ram, GRAPH_RAM_COLOUR),
            ("VRAM", &snap.hist_vram, GRAPH_VRAM_COLOUR),
        ] {
            rows.push(Row {
                band: Band::StripGraph {
                    label: label.to_owned(),
                    samples: samples.clone(),
                    capacity: GRAPH_HISTORY,
                    colour,
                },
                spans: Vec::new(),
            });
        }

        Panel { columns: cols, rows }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::path::Path;

        fn sample_snapshot() -> Snapshot {
            let wave = |base: f32, amp: f32, phase: f32| -> Vec<u8> {
                (0..GRAPH_HISTORY)
                    .map(|i| {
                        let t = i as f32 * 0.14 + phase;
                        let v = base + amp * (t.sin() * 0.6 + (t * 2.3).cos() * 0.4);
                        (v.clamp(0.05, 0.98) * 255.0).round() as u8
                    })
                    .collect()
            };
            let gib = |v: f64| (v * f64::from(1u32 << 30)) as u64;
            Snapshot {
                fps: Some(42.5),
                fg_shown_fps: Some(85.0),
                frame_ms: Some(23.5),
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
                rt_active: true,
                rt_tier: 12,
                rt_vram_bytes: 343 << 20,
                gpu_busy: Some(78.0),
                copyback_mb: Some(0.0),
                draws: Some(7412.0),
                dropped: Some(0.0),
                game_ram_bytes: gib(15.0),
                vram_used: Some(gib(11.2)),
                vram_target: Some(gib(28.3)),
                vram_budget: Some(gib(30.2)),
                shared_used: Some(gib(0.2)),
                shared_budget: Some(gib(15.6)),
                pools: vec![
                    ("streamed textures".to_owned(), gib(4.6), pool_colour(Pool::Streamed), false),
                    ("texture objects".to_owned(), gib(3.1), pool_colour(Pool::Textures), false),
                    ("title memory copies".to_owned(), gib(1.5), pool_colour(Pool::Copies), false),
                    ("ray tracing".to_owned(), 343 << 20, pool_colour(Pool::RayTracing), false),
                    ("geometry pieces".to_owned(), 260 << 20, pool_colour(Pool::Geometry), false),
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
                specs: crate::overlay::specs::lines(COLUMNS_FULL as usize),
                fps_ceiling: 60,
                hist_fps: wave(0.70, 0.08, 0.0),
                hist_cpu: wave(0.56, 0.10, 1.1),
                hist_ram: wave(0.47, 0.03, 2.2),
                hist_vram: wave(0.37, 0.02, 3.0),
            }
        }

        #[test]
        fn overlay_style_parses_and_cycles() {
            assert_eq!(OverlayStyle::default(), OverlayStyle::Extended);
            assert_eq!(OverlayStyle::parse("simple"), Some(OverlayStyle::Simple));
            assert_eq!(OverlayStyle::parse("MEDIUM"), Some(OverlayStyle::Medium));
            assert_eq!(OverlayStyle::parse("extended"), Some(OverlayStyle::Extended));
            assert_eq!(OverlayStyle::parse("invalid"), None);
            assert_eq!(OverlayStyle::Simple.next(), OverlayStyle::Medium);
            assert_eq!(OverlayStyle::Medium.next(), OverlayStyle::Extended);
            assert_eq!(OverlayStyle::Extended.next(), OverlayStyle::Simple);
        }

        #[test]
        fn ring_buffer_caps_at_160_samples() {
            let mut ring = VecDeque::new();
            for i in 0..240 {
                push_ring(&mut ring, f64::from(i) / 240.0);
            }
            assert_eq!(ring.len(), GRAPH_HISTORY);
            assert!(ring.front().unwrap() > &0);
            assert_eq!(ring.back().copied(), Some(254));
        }

        #[test]
        fn simple_medium_extended_panel_layouts_and_png_proof() {
            let snap = sample_snapshot();
            let simple = build_panel(OverlayStyle::Simple, &snap);
            let medium = build_panel(OverlayStyle::Medium, &snap);
            let extended = build_panel(OverlayStyle::Extended, &snap);

            assert_eq!(simple.rows.len(), 1);
            assert!(matches!(simple.rows[0].band, Band::Pill(ref segs) if segs.len() >= 6));
            assert!(!medium.rows.iter().any(|r| matches!(r.band, Band::StripGraph { .. } | Band::Meter { .. })));
            let strip_count = extended
                .rows
                .iter()
                .filter(|r| matches!(r.band, Band::StripGraph { .. }))
                .count();
            assert_eq!(strip_count, 4);
            assert!(extended.rows.iter().any(|r| matches!(r.band, Band::Meter { .. })));

            let has_text = |panel: &Panel, needle: &str| {
                panel
                    .rows
                    .iter()
                    .flat_map(|r| &r.spans)
                    .any(|s| s.text.contains(needle))
            };
            assert!(has_text(&medium, "PegasusVI 2.0"));
            assert!(has_text(&medium, "SCENE") && has_text(&medium, "DROPPED") && !has_text(&medium, "THREADS"));
            assert!(has_text(&extended, "0.1% LOW") && has_text(&extended, "THREADS") && has_text(&extended, "DXR 1.2 ON"));

            let proof_dir = std::env::var_os("PEGASUS_VISUAL_PROOF_DIR").map(std::path::PathBuf::from);
            let write_png = |name: &str, panel: &Panel| {
                let bytes = crate::overlay::encode_png(panel, 1.25);
                assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
                if let Some(dir) = &proof_dir {
                    std::fs::create_dir_all(dir).expect("create visual proof dir");
                    std::fs::write(Path::new(dir).join(name), &bytes).expect("write visual png");
                }
            };
            write_png("hud_simple.png", &simple);
            write_png("hud_medium.png", &medium);
            write_png("hud_extended.png", &extended);
        }
    }
}
