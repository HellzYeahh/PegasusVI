//! Zero-overhead opt-in configuration, scene gating, sensitivity curves,
//! registered title image metadata, and hardware/settings context for Inquisitor.

use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};

/// Fast-path atomic switch: default `false` (`0.00 ms` single relaxed load when OFF).
/// No watchdog or background writer thread is spawned until enabled.
pub(crate) static ENABLED_FAST: AtomicBool = AtomicBool::new(false);

static PAUSE_ENABLED: AtomicBool = AtomicBool::new(false);
static SENSITIVITY: AtomicU8 = AtomicU8::new(InquisitorSensitivity::Standard as u8);
static SCENE_STATE: AtomicU8 = AtomicU8::new(SceneState::Boot as u8);
static WINDOW_FOCUSED: AtomicBool = AtomicBool::new(true);

// Lock-free registered title image range (`[base, base + size)`) for RVA formatting.
static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);
static TITLE_SIZE: AtomicUsize = AtomicUsize::new(0);
static TITLE_NAME_PTR: AtomicUsize = AtomicUsize::new(0);
static TITLE_NAME_LEN: AtomicUsize = AtomicUsize::new(0);

static CAPTURES_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);
static ENV_CONTEXT: Mutex<Option<EnvironmentContext>> = Mutex::new(None);

/// Adaptive hitch & stall detection sensitivity profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum InquisitorSensitivity {
    /// Tight threshold: `max(25.0 ms, 2.0 * median_ms)`.
    Strict = 0,
    /// Balanced default: `max(35.0 ms, 2.5 * median_ms)`.
    #[default]
    Standard = 1,
    /// Coarse threshold: `max(60.0 ms, 3.0 * median_ms)`.
    Relaxed = 2,
}

impl InquisitorSensitivity {
    /// Computes the adaptive stall/hitch threshold in milliseconds for the current
    /// rolling gameplay median frametime.
    #[inline]
    pub fn threshold_ms(self, median_ms: f32) -> f32 {
        let med = if median_ms.is_finite() && median_ms > 0.0 {
            median_ms
        } else {
            16.667
        };
        match self {
            Self::Strict => (2.0 * med).max(25.0),
            Self::Standard => (2.5 * med).max(35.0),
            Self::Relaxed => (3.0 * med).max(60.0),
        }
    }

    /// Parses a sensitivity token (`strict`, `standard`, `relaxed`), case-insensitively.
    pub fn parse(raw: &str) -> Option<Self> {
        let tok = raw.trim();
        if tok.eq_ignore_ascii_case("strict") {
            Some(Self::Strict)
        } else if tok.eq_ignore_ascii_case("standard") {
            Some(Self::Standard)
        } else if tok.eq_ignore_ascii_case("relaxed") {
            Some(Self::Relaxed)
        } else {
            None
        }
    }

    /// Canonical lowercase label for logs, reports, and UI.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Standard => "standard",
            Self::Relaxed => "relaxed",
        }
    }

    #[inline]
    pub(crate) const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Strict,
            2 => Self::Relaxed,
            _ => Self::Standard,
        }
    }
}

/// High-level runtime scene phase used to eliminate loading/menu/boot false positives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum SceneState {
    #[default]
    Boot = 0,
    Loading = 1,
    Menu = 2,
    Cutscene = 3,
    Gameplay = 4,
}

impl SceneState {
    /// Returns `true` only when the title is actively in interactive gameplay.
    #[inline]
    pub const fn is_gameplay(self) -> bool {
        matches!(self, Self::Gameplay)
    }

    /// Canonical label for dossiers and HUD readouts.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Boot => "Boot",
            Self::Loading => "Loading",
            Self::Menu => "Menu",
            Self::Cutscene => "Cutscene",
            Self::Gameplay => "Gameplay",
        }
    }

    #[inline]
    pub(crate) const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Loading,
            2 => Self::Menu,
            3 => Self::Cutscene,
            4 => Self::Gameplay,
            _ => Self::Boot,
        }
    }
}

/// Registered title PE image range used to symbolize title code as
/// `<name>+0x<RVA>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TitleImageInfo {
    pub base: usize,
    pub size: usize,
    pub name: &'static str,
}

impl TitleImageInfo {
    /// Returns the RVA if `addr` falls inside `[base, base + size)`.
    #[inline]
    pub fn rva_of(self, addr: u64) -> Option<u64> {
        let base = self.base as u64;
        let end = base.checked_add(self.size as u64)?;
        if addr >= base && addr < end {
            Some(addr - base)
        } else {
            None
        }
    }
}

/// Optional host hardware & settings metadata embedded into every dossier.
#[derive(Debug, Clone, Default)]
pub struct EnvironmentContext {
    pub gpu_name: String,
    pub cpu_name: String,
    pub driver_version: String,
    pub resolution: String,
    pub preset: String,
    pub upscaler: String,
    pub frame_gen: String,
    pub pegasus_version: String,
    pub non_default_settings: Vec<(String, String)>,
}

/// Parsed snapshot of `PEGASUS_INQUISITOR*` environment variables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnvInquisitorConfig {
    pub enabled: bool,
    pub pause_on_anomaly: bool,
    pub sensitivity: InquisitorSensitivity,
}

/// Reads `PEGASUS_INQUISITOR`, `PEGASUS_INQUISITOR_PAUSE`, and
/// `PEGASUS_INQUISITOR_SENSITIVITY` without mutating global state.
pub fn parse_env_config() -> EnvInquisitorConfig {
    let enabled = crate::env_switch::on("PEGASUS_INQUISITOR");
    let pause_on_anomaly = crate::env_switch::on("PEGASUS_INQUISITOR_PAUSE");
    let sensitivity = crate::env_switch::word(
        "PEGASUS_INQUISITOR_SENSITIVITY",
        &["strict", "standard", "relaxed"],
    )
    .and_then(InquisitorSensitivity::parse)
    .unwrap_or(InquisitorSensitivity::Standard);
    EnvInquisitorConfig {
        enabled,
        pause_on_anomaly,
        sensitivity,
    }
}

/// Applies `PEGASUS_INQUISITOR*` environment variables once at startup.
/// Returns `true` if Inquisitor was armed by the environment.
pub fn init_from_env(captures_dir: Option<PathBuf>) -> bool {
    let cfg = parse_env_config();
    set_sensitivity(cfg.sensitivity);
    set_pause_on_anomaly(cfg.pause_on_anomaly);
    if cfg.enabled {
        set_enabled(true, captures_dir);
    } else if let Some(dir) = captures_dir
        && let Ok(mut guard) = CAPTURES_DIR.lock()
    {
        *guard = Some(dir);
    }
    cfg.enabled
}

/// Returns whether Inquisitor is currently enabled (`0.00 ms` single relaxed load when OFF).
#[inline(always)]
pub fn is_enabled() -> bool {
    ENABLED_FAST.load(Ordering::Relaxed)
}

/// Returns whether Pause-on-Anomaly autopsy coordination is enabled.
#[inline(always)]
pub fn is_pause_enabled() -> bool {
    PAUSE_ENABLED.load(Ordering::Relaxed)
}

/// Enables or disables Inquisitor at runtime.
///
/// When `enabled` is `true`, updates the optional `captures_dir`, configures the
/// lazy report writer (zero directories created until a verified incident fires),
/// and spawns the 2 ms Watchdog thread if not already running.
///
/// When `enabled` is `false`, disables the fast-path flag immediately, stops the
/// Watchdog, releases any pending pause latch, and flushes queued reports.
pub fn set_enabled(enabled: bool, captures_dir: Option<PathBuf>) {
    if let Some(dir) = captures_dir {
        if let Ok(mut guard) = CAPTURES_DIR.lock() {
            *guard = Some(dir.clone());
        }
        super::report::set_captures_root(dir);
    } else if enabled {
        let fallback = resolved_captures_dir();
        super::report::set_captures_root(fallback);
    }

    if enabled {
        ENABLED_FAST.store(true, Ordering::Release);
        super::watchdog::ensure_started();
    } else {
        ENABLED_FAST.store(false, Ordering::Release);
        super::watchdog::release_all_pauses();
        super::watchdog::stop();
        super::report::flush();
    }
}

/// Toggles Pause-on-Anomaly autopsy coordination at runtime.
pub fn set_pause_on_anomaly(enabled: bool) {
    PAUSE_ENABLED.store(enabled, Ordering::Release);
    if !enabled {
        super::watchdog::release_all_pauses();
    }
}

/// Updates the adaptive sensitivity profile at runtime.
pub fn set_sensitivity(sensitivity: InquisitorSensitivity) {
    SENSITIVITY.store(sensitivity as u8, Ordering::Release);
}

/// Returns the active adaptive sensitivity profile.
#[inline]
pub fn sensitivity() -> InquisitorSensitivity {
    InquisitorSensitivity::from_u8(SENSITIVITY.load(Ordering::Relaxed))
}

/// Updates the current title scene state (`Boot | Loading | Menu | Cutscene | Gameplay`).
#[inline]
pub fn set_scene_state(state: SceneState) {
    SCENE_STATE.store(state as u8, Ordering::Release);
}

/// Returns the current title scene state.
#[inline]
pub fn scene_state() -> SceneState {
    SceneState::from_u8(SCENE_STATE.load(Ordering::Relaxed))
}

/// Updates whether the title window currently has OS foreground focus.
/// Unfocused windows automatically suppress false hitch/pacing incidents.
#[inline]
pub fn set_window_focused(focused: bool) {
    WINDOW_FOCUSED.store(focused, Ordering::Release);
}

/// Returns whether the title window currently has OS foreground focus.
#[inline]
pub fn is_window_focused() -> bool {
    WINDOW_FOCUSED.load(Ordering::Relaxed)
}

/// Returns `true` when gameplay anomaly capture is active (in `Gameplay` and window focused).
#[inline]
pub(crate) fn is_gameplay_active() -> bool {
    scene_state().is_gameplay() && is_window_focused()
}

/// Registers the mapped Xbox title executable range so mid-stall stack frames inside
/// the title image format cleanly as `<name>+0x<RVA>`.
pub fn register_title_image(base: usize, size: usize, name: &'static str) {
    if base == 0 || size == 0 || name.is_empty() {
        TITLE_SIZE.store(0, Ordering::Release);
        TITLE_BASE.store(0, Ordering::Release);
        TITLE_NAME_LEN.store(0, Ordering::Release);
        TITLE_NAME_PTR.store(0, Ordering::Release);
        return;
    }
    TITLE_NAME_PTR.store(name.as_ptr() as usize, Ordering::Relaxed);
    TITLE_NAME_LEN.store(name.len(), Ordering::Relaxed);
    TITLE_BASE.store(base, Ordering::Relaxed);
    TITLE_SIZE.store(size, Ordering::Release);
}

/// Returns the currently registered title image range, if any.
#[inline]
pub fn title_image() -> Option<TitleImageInfo> {
    let size = TITLE_SIZE.load(Ordering::Acquire);
    if size == 0 {
        return None;
    }
    let base = TITLE_BASE.load(Ordering::Relaxed);
    let ptr = TITLE_NAME_PTR.load(Ordering::Relaxed);
    let len = TITLE_NAME_LEN.load(Ordering::Relaxed);
    if base == 0 || ptr == 0 || len == 0 {
        return None;
    }
    // SAFETY: `ptr` and `len` originate exclusively from a `&'static str` passed to
    // `register_title_image` and published before `TITLE_SIZE` with `Release`.
    let bytes = unsafe { core::slice::from_raw_parts(ptr as *const u8, len) };
    let name = core::str::from_utf8(bytes).ok()?;
    Some(TitleImageInfo { base, size, name })
}

/// Stores host hardware and settings metadata for subsequent dossier reports.
pub fn set_environment_context(ctx: EnvironmentContext) {
    if let Ok(mut guard) = ENV_CONTEXT.lock() {
        *guard = Some(ctx);
    }
}

/// Returns a cloned snapshot of the current hardware/settings context.
pub fn environment_context() -> EnvironmentContext {
    let mut ctx = ENV_CONTEXT
        .lock()
        .ok()
        .and_then(|g| g.clone())
        .unwrap_or_default();
    if ctx.pegasus_version.is_empty() {
        ctx.pegasus_version = crate::VERSION.to_string();
    }
    ctx
}

/// Resolves the active captures root directory (explicit override -> sibling `captures` ->
/// `Config::data_dir/captures` -> OS temp fallback).
pub(crate) fn resolved_captures_dir() -> PathBuf {
    if let Ok(guard) = CAPTURES_DIR.lock()
        && let Some(dir) = guard.as_ref()
    {
        return dir.clone();
    }
    if let Ok(bin) = crate::config::runtime_bin_dir()
        && let Some(parent) = bin.parent()
    {
        let candidate = parent.join("captures");
        if crate::policy::ensure_outside_repo(&candidate).is_ok() {
            return candidate;
        }
    }
    if let Ok(cfg) = crate::config::Config::load() {
        return cfg.data_dir.join("captures");
    }
    std::env::temp_dir().join("pegasusvi_captures")
}

#[cfg(test)]
pub(crate) fn reset_config_for_tests() {
    ENABLED_FAST.store(false, Ordering::SeqCst);
    PAUSE_ENABLED.store(false, Ordering::SeqCst);
    SENSITIVITY.store(InquisitorSensitivity::Standard as u8, Ordering::SeqCst);
    SCENE_STATE.store(SceneState::Boot as u8, Ordering::SeqCst);
    WINDOW_FOCUSED.store(true, Ordering::SeqCst);
    TITLE_SIZE.store(0, Ordering::SeqCst);
    TITLE_BASE.store(0, Ordering::SeqCst);
    TITLE_NAME_PTR.store(0, Ordering::SeqCst);
    TITLE_NAME_LEN.store(0, Ordering::SeqCst);
    if let Ok(mut g) = CAPTURES_DIR.lock() {
        *g = None;
    }
    if let Ok(mut g) = ENV_CONTEXT.lock() {
        *g = None;
    }
}
