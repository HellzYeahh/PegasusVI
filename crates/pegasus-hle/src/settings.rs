//! PegasusVI settings controller for the title (`pegasus_game::settings`):
//! comment-preserving `settings.ini` persistence, live injection into the title's
//! graphics settings manager, host GPU/layer routing, and the interactive `F1`
//! Settings Menu.
//!
//! Runtime lifecycle:
//! 1. [`load`] reads or seeds `settings.ini`, overlays startup `PEGASUS_*`
//!    environment overrides, reconciles legacy frame-generation entries, and
//!    synchronizes host GPU/layer targets (`dlss`, `dlssfg`, `dlssnr`, `reflex`,
//!    `sharpen`, `hdr`, `cardmem`, `resident`, `omnissiah_rt_plugins`, `overlay`,
//!    `timecycle`, `i18n`).
//! 2. [`applying`] runs on every `frame_settings_mgr_apply` call, latching native
//!    baseline values on first boot apply, stamping active overrides into the
//!    settings block, syncing frame pacing + CSM far-cascade stagger, and
//!    updating the verified `g_SharpenStrength` global mirror.
//! 3. [`asking`] polls [`PENDING_PUSH`] at `frame_settings_mgr_needs_update` and
//!    submits cloned blocks carrying live menu edits via `ISettingsManager::Set`.

mod file;
mod menu;

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard};

use pegasus_game::hooks::SettingsManager as TitleSettingsMgr;
use pegasus_game::settings::{
    BLOCK_SIZE as SETTINGS_BLOCK_BYTES, Kind as FieldKind, PC_ULTRA_BASE_DIALS,
    SETTINGS as SETTING_DEFS, Setting as SettingDef, TEXTURE_BIAS_AUTO, TEXTURE_BIAS_STOCK,
    Target as SettingTarget, When as SettingWhen, is_extended_output_size, is_legacy_ignored_key,
    size as pack_dims, size_of as unpack_dims,
};

use crate::console::Console;

// Menu action flags and input/mouse entry points re-exported from `settings::menu`.
#[cfg(test)]
pub(crate) use self::menu::SWALLOW_MAX;
pub use self::menu::{BACK, CONFIRM, DOWN, LEFT, NEXT_PAGE, PREV_PAGE, RESTART, RIGHT, TOGGLE, UP};
pub(crate) use self::menu::{CloseHold, set_script_menu_view};
pub use self::menu::{cursor_is_hand, input, input_with_keys, input_with_state, is_open};
pub use self::menu::{on_mouse_down, on_mouse_move, on_mouse_up, on_mouse_wheel, on_right_click};

/// Selected index into `SettingDef::choices`, or `None` for the title/layer default.
pub(super) type ChoicePick = Option<usize>;

/// Live runtime state of one configurable setting entry.
pub(super) struct SettingSlot {
    pub(super) spec: &'static SettingDef,
    /// Choice persisted in `settings.ini`.
    pub(super) saved: ChoicePick,
    /// Choice active for the current session.
    pub(super) active: ChoicePick,
    /// Queued live edit awaiting the next title settings-manager frame poll.
    pub(super) pending_edit: Option<ChoicePick>,
    /// Native value captured from the title's first settings block apply.
    pub(super) baseline: Option<f64>,
    /// Active console profile default (e.g., PS5 Pro base dial), distinct from user picks.
    profile_base: Option<f64>,
    /// Hardware-probed automatic default (e.g. primary monitor resolution for `OutputSize`),
    /// distinct from console `profile_base` and explicit user overrides.
    auto_default: Option<f64>,
    /// Raw physical primary monitor pixel dimensions probed when `auto_default` was resolved.
    auto_monitor_dims: Option<(u32, u32)>,
    /// `true` when `resolution = title` or `PEGASUS_RESOLUTION=title` explicitly requested the
    /// title's own native saved output resolution (bypassing monitor auto-match).
    explicit_title_default: bool,
    /// `true` when `PEGASUS_RESOLUTION=title` was explicitly set in the startup environment
    /// (overrides any saved `settings.ini` resolution for this session).
    env_title_default: bool,
    /// Last value stamped into a title block so reloads never mistake our write for native.
    last_written: Option<f64>,
    /// Startup environment override `(raw_text, numeric_value)` if set.
    pub(super) env_override: Option<(String, f64)>,
}

impl SettingSlot {
    fn new_empty(spec: &'static SettingDef, env_override: Option<(String, f64)>) -> Self {
        Self {
            spec,
            saved: None,
            active: None,
            pending_edit: None,
            baseline: None,
            profile_base: None,
            auto_default: None,
            auto_monitor_dims: None,
            explicit_title_default: false,
            env_title_default: false,
            last_written: None,
            env_override,
        }
    }

    /// Numeric value currently enforced for this run, if any.
    pub(super) fn effective_value(&self) -> Option<f64> {
        if let Some((_, val)) = &self.env_override {
            return Some(*val);
        }
        self.active.map(|idx| self.spec.choices[idx].value)
    }

    /// Reports whether the saved (or env-overridden) provider requests XeSS across restart.
    fn requests_xess(&self) -> bool {
        let target_id = match self.spec.target {
            SettingTarget::Upscaler => pegasus_gpu::dlss::XESS,
            SettingTarget::FrameGenerator => pegasus_gpu::dlssfg::XESS,
            _ => return false,
        };
        let requested = match &self.env_override {
            Some((_, val)) => Some(*val),
            None => self.saved.map(|idx| self.spec.choices[idx].value),
        };
        requested == Some(f64::from(target_id))
    }

    fn pending_upscaler(&self) -> bool {
        self.spec.target == SettingTarget::Upscaler
            && self.env_override.is_none()
            && self.saved != self.active
    }

    fn default_value(&self) -> Option<f64> {
        self.profile_base.or(self.auto_default).or(self.baseline)
    }

    fn override_value(&self, forced: Option<f64>) -> Option<f64> {
        let raw = forced
            .or_else(|| self.effective_value())
            .or(self.profile_base)
            .or(self.auto_default)?;
        // Round F32 fields to exact IEEE-754 f32 representation so subsequent block
        // readbacks compare equal bit-for-bit against `last_written`.
        Some(match self.spec.target {
            SettingTarget::Field {
                kind: FieldKind::F32,
                ..
            } => f64::from(raw as f32),
            _ => raw,
        })
    }

    fn inherit_snapshot(&mut self, prior: &Self) {
        self.baseline = prior.baseline;
        self.last_written = prior.last_written;
    }

    /// Snapshots the manager's unedited value even if an F1 edit precedes first apply.
    fn stage_value(&mut self, current: f64) -> f64 {
        let native = *self.baseline.get_or_insert(current);
        match self.override_value(None) {
            Some(val) => {
                self.last_written = Some(val);
                val
            }
            None => native,
        }
    }

    fn apply_value(&mut self, incoming: f64, forced: Option<f64>) -> Option<f64> {
        let desired = self.override_value(forced);
        // Never mistake a value we previously stamped for the title's own default.
        if self.baseline.is_none() || (desired.is_none() && self.last_written != Some(incoming)) {
            self.baseline = Some(incoming);
        }
        let prior_written = std::mem::replace(&mut self.last_written, desired);
        desired.or_else(|| self.baseline.filter(|_| prior_written == Some(incoming)))
    }

    /// Effective activation timing given live title hooks, sharpen mirror, and upscaler state.
    pub(super) fn effective_when(
        &self,
        live_hooks: bool,
        sharpen_mirror_live: bool,
    ) -> SettingWhen {
        if self.spec.key == "sharpen_intensity" && (!live_hooks || !sharpen_mirror_live) {
            return SettingWhen::Start("the title reads this setting once, at start");
        }
        if self.pending_upscaler() && self.requests_xess() && !pegasus_gpu::dlss::xess_available() {
            return SettingWhen::Start("the title rebuilds these resources only on launch");
        }
        match self.spec.when {
            SettingWhen::Now | SettingWhen::Reset
                if !live_hooks && self.spec.target.writes_title_block() =>
            {
                SettingWhen::Start("no hook of the condition of the settings manager's update")
            }
            SettingWhen::Reset
                if matches!(
                    self.spec.target,
                    SettingTarget::Upscaler
                        | SettingTarget::UpscalerScale
                        | SettingTarget::RenderResolution
                        | SettingTarget::UpscalerModel
                        | SettingTarget::RayReconstruction
                ) && !pegasus_gpu::dlss::switches_live() =>
            {
                SettingWhen::Start("no compatible upscaler or frame reset hook")
            }
            other => other,
        }
    }

    /// Non-localized value label for logs and forensic snapshots.
    pub(super) fn log_label(&self, pick: ChoicePick) -> String {
        if let Some(idx) = pick {
            return self.spec.choices[idx].text.to_owned();
        }
        if let Some(layer_def) = self.spec.target.layer_default() {
            return format!("default ({layer_def})");
        }
        if let Some(val) = self.profile_base {
            let tag = if high_end_pc_enabled()
                && PC_ULTRA_BASE_DIALS
                    .iter()
                    .any(|&(key, _)| key == self.spec.key)
            {
                "PC Ultra"
            } else {
                "PS5 Pro"
            };
            return format!("{tag} ({})", self.format_numeric(val));
        }
        if let Some(val) = self.auto_default {
            return format!("auto ({})", self.format_numeric(val));
        }
        match self.baseline {
            Some(val) => format!("title ({})", self.format_numeric(val)),
            None => String::from("title"),
        }
    }

    /// Locates the choice index whose numeric value matches `val` within `1e-4`.
    pub(super) fn choice_for_value(&self, val: f64) -> Option<usize> {
        self.spec
            .choices
            .iter()
            .position(|choice| (choice.value - val).abs() < 1e-4)
    }

    /// Localized display label rendered inside the `F1` Settings Menu.
    pub(super) fn display_text(&self, pick: ChoicePick) -> String {
        if let Some(idx) = pick {
            return display_choice(self.spec.target, self.spec.choices[idx].text);
        }
        if let Some(layer_def) = self.spec.target.layer_default() {
            if matches!(self.spec.target, SettingTarget::Timecycle(_)) {
                return pegasus_core::i18n::text("menu.choice.console_default").to_owned();
            }
            let default_word = pegasus_core::i18n::text("menu.value.default");
            let resolved_default = if matches!(
                self.spec.target,
                SettingTarget::Upscaler | SettingTarget::FrameGenerator
            ) {
                String::from(pegasus_core::i18n::text("menu.default.dlss_or_fsr"))
            } else {
                display_choice(self.spec.target, layer_def)
            };
            return format!("{default_word} ({resolved_default})");
        }
        if let Some(val) = self.profile_base {
            let prefix = if high_end_pc_enabled()
                && PC_ULTRA_BASE_DIALS
                    .iter()
                    .any(|&(key, _)| key == self.spec.key)
            {
                String::from("PC Ultra")
            } else {
                display_choice(SettingTarget::ConsoleProfile, "ps5-pro")
            };
            return format!("{prefix} ({})", self.display_number(val));
        }
        if let Some(val) = self.auto_default {
            let auto_word = pegasus_core::i18n::text("menu.choice.auto");
            return format!("{auto_word} ({})", self.display_number(val));
        }
        let title_word = pegasus_core::i18n::text("menu.value.title");
        match self.baseline {
            Some(val) => format!("{title_word} ({})", self.format_numeric(val)),
            None => String::from(title_word),
        }
    }

    /// Localized display label for an arbitrary numeric value.
    pub(super) fn display_number(&self, val: f64) -> String {
        if let Some(idx) = self.choice_for_value(val) {
            return display_choice(self.spec.target, self.spec.choices[idx].text);
        }
        if matches!(
            self.spec.target,
            SettingTarget::OutputSize { .. } | SettingTarget::RenderResolution
        ) {
            if val == 0.0 && self.spec.target == SettingTarget::RenderResolution {
                return display_choice(SettingTarget::RenderResolution, "auto");
            }
            let (width, height) = unpack_dims(val);
            return format!("{width}x{height}");
        }
        self.format_numeric(val)
    }

    /// Compact ASCII representation of a numeric setting value.
    pub(super) fn format_numeric(&self, val: f64) -> String {
        if let Some(choice) = self
            .spec
            .choices
            .iter()
            .find(|c| (c.value - val).abs() < 1e-4)
        {
            return choice.text.to_owned();
        }
        if matches!(
            self.spec.target,
            SettingTarget::OutputSize { .. } | SettingTarget::RenderResolution
        ) {
            let (width, height) = unpack_dims(val);
            return format!("{width}x{height}");
        }
        let formatted = format!("{val:.3}");
        let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
        String::from(trimmed)
    }
}

/// Process-wide settings state guarded by [`RUNTIME_STATE`].
struct SettingsRuntime {
    path: PathBuf,
    doc: file::IniDoc,
    slots: Vec<SettingSlot>,
    menu: self::menu::MenuState,
    mgr_hooks: Option<&'static TitleSettingsMgr>,
    live_hooks: bool,
    sharpen_mirror_addr: Option<usize>,
    first_apply_seen: bool,
}

static RUNTIME_STATE: Mutex<Option<SettingsRuntime>> = Mutex::new(None);

/// Lock-free indicator checked every title frame before acquiring [`RUNTIME_STATE`].
pub(super) static PENDING_PUSH: AtomicBool = AtomicBool::new(false);

/// Clean-room High-Res CSM resolution override (`0` = Stock, `2048`, `3072`, `4096`).
static CSM_RESOLUTION_OVERRIDE: AtomicU32 = AtomicU32::new(0);
/// Clean-room PSSM cascade split lambda bits (`0` = Stock passthrough, else `f32::to_bits`).
static CSM_CASCADE_LAMBDA_BITS: AtomicU32 = AtomicU32::new(0);
/// Opt-in upscaler mip-streaming scale boost (`false` = Stock Series X).
static UPSCALER_MIP_SCALE_ENABLED: AtomicBool = AtomicBool::new(false);
/// Opt-in `28 m/s` fast-driving mip-upgrade freeze bypass (`false` = Stock Series X).
static FAST_DRIVE_MIP_POPIN_ENABLED: AtomicBool = AtomicBool::new(false);
/// Opt-out zero-shader CPU Vignette (`true` = Stock Series X).
static POSTFX_VIGNETTE_ENABLED: AtomicBool = AtomicBool::new(true);
/// Opt-out zero-shader Screen Dark Edges (`true` = Stock Series X).
static POSTFX_DARK_EDGES_ENABLED: AtomicBool = AtomicBool::new(true);
/// Opt-out zero-shader Lens Flare (`true` = Stock Series X).
static POSTFX_LENS_FLARE_ENABLED: AtomicBool = AtomicBool::new(true);
/// Opt-out zero-shader Heat Haze (`true` = Stock Series X).
static POSTFX_HEAT_HAZE_ENABLED: AtomicBool = AtomicBool::new(true);
/// Opt-out zero-shader Cutscene Black Bars (`true` = Stock Series X).
static CUTSCENE_BLACK_BARS_ENABLED: AtomicBool = AtomicBool::new(true);
/// Opt-in PC Ultra / High-End PC streaming & LOD 4x preset (`false` = pure console stock).
static HIGH_END_PC_ENABLED: AtomicBool = AtomicBool::new(false);
/// Opt-in GI Ultra steady probe spacing latch (`false` = Stock Series X).
static GI_PROBE_LATCH_ENABLED: AtomicBool = AtomicBool::new(false);
/// Explicit user override state for `aniso_16`: `0` = default/inherit, `1` = explicit off, `2` = explicit on.
static ANISO_16_EXPLICIT: AtomicU32 = AtomicU32::new(0);
/// Explicit user override state for `texture_bias`: `0` = default/inherit, `1` = explicit user mode set.
static TEXTURE_BIAS_EXPLICIT: AtomicU32 = AtomicU32::new(0);

/// Returns the active High-Res CSM resolution override (`0` = Stock Series X passthrough,
/// else `2048`, `3072`, or `4096`).
#[inline]
pub fn csm_resolution_override() -> u32 {
    CSM_RESOLUTION_OVERRIDE.load(Ordering::Acquire)
}

/// Returns the active PSSM cascade split lambda override (`None` = Stock Series X passthrough,
/// else `Some(0.78)` or `Some(0.85)`).
#[inline]
pub fn csm_cascade_lambda_override() -> Option<f32> {
    let bits = CSM_CASCADE_LAMBDA_BITS.load(Ordering::Acquire);
    if bits == 0 {
        return None;
    }
    let val = f32::from_bits(bits);
    (val.is_finite() && (0.50..=0.95).contains(&val)).then_some(val)
}

/// Returns `true` when upscaler mip-streaming scale (`min(out_w/render_w, 2.0)`) is enabled.
#[inline]
pub fn upscaler_mip_scale_enabled() -> bool {
    UPSCALER_MIP_SCALE_ENABLED.load(Ordering::Acquire)
}

/// Returns `true` when the `28 m/s` fast-driving mip-upgrade freeze bypass is enabled.
#[inline]
pub fn fast_drive_mip_popin_enabled() -> bool {
    FAST_DRIVE_MIP_POPIN_ENABLED.load(Ordering::Acquire)
}

/// Returns `true` when stock CPU Vignette is enabled (`false` = opt-out suppressed).
#[inline]
pub fn postfx_vignette_enabled() -> bool {
    POSTFX_VIGNETTE_ENABLED.load(Ordering::Acquire)
}

/// Returns `true` when stock Screen Dark Edges is enabled (`false` = opt-out suppressed).
#[inline]
pub fn postfx_dark_edges_enabled() -> bool {
    POSTFX_DARK_EDGES_ENABLED.load(Ordering::Acquire)
}

/// Returns `true` when stock Lens Flare is enabled (`false` = opt-out suppressed).
#[inline]
pub fn postfx_lens_flare_enabled() -> bool {
    POSTFX_LENS_FLARE_ENABLED.load(Ordering::Acquire)
}

/// Returns `true` when stock Heat Haze is enabled (`false` = opt-out suppressed).
#[inline]
pub fn postfx_heat_haze_enabled() -> bool {
    POSTFX_HEAT_HAZE_ENABLED.load(Ordering::Acquire)
}

/// Returns `true` when stock Cutscene Black Bars are enabled (`false` = opt-out removed).
#[inline]
pub fn cutscene_black_bars_enabled() -> bool {
    CUTSCENE_BLACK_BARS_ENABLED.load(Ordering::Acquire)
}

/// Returns `true` when the opt-in PC Ultra / High-End PC preset bundle is active.
#[inline]
pub fn high_end_pc_enabled() -> bool {
    HIGH_END_PC_ENABLED.load(Ordering::Acquire)
}

/// Returns `true` when GI Ultra steady probe spacing latch is enabled.
#[inline]
pub fn gi_probe_latch_enabled() -> bool {
    GI_PROBE_LATCH_ENABLED.load(Ordering::Acquire)
}

fn set_csm_resolution_override(res: u32) {
    let clamped = match res {
        2048 | 3072 | 4096 => res,
        _ => 0,
    };
    CSM_RESOLUTION_OVERRIDE.store(clamped, Ordering::Release);
}

fn set_csm_cascade_lambda_override(lambda: Option<f32>) {
    let bits = lambda
        .filter(|v| v.is_finite() && (0.50..=0.95).contains(v))
        .map_or(0, f32::to_bits);
    CSM_CASCADE_LAMBDA_BITS.store(bits, Ordering::Release);
}

#[cfg(test)]
pub(super) static TEST_STATE_SERIAL: Mutex<()> = Mutex::new(());

fn lock_runtime() -> MutexGuard<'static, Option<SettingsRuntime>> {
    RUNTIME_STATE.lock().unwrap_or_else(|err| err.into_inner())
}

fn parse_dimensions(raw: &str) -> Option<(u32, u32)> {
    let (ws, hs) = raw.trim().split_once(['x', 'X'])?;
    let w = ws.trim().parse::<u32>().ok()?.clamp(16, 16384);
    let h = hs.trim().parse::<u32>().ok()?.clamp(16, 16384);
    Some((w, h))
}

/// Explicit output-resolution preference parsed before consulting the primary monitor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExplicitOutputSize {
    /// Default (`resolution = default`, no explicit `PEGASUS_RESOLUTION`): match primary monitor.
    Default,
    /// Explicit `"title"` token (`resolution = title` or `PEGASUS_RESOLUTION=title`): leave the
    /// title's own native output resolution untouched (e.g. 4K DSR supersampling on 1440p).
    TitleDefault,
    /// Explicit `(width, height)` override from `PEGASUS_RESOLUTION` or `settings.ini`.
    Fixed(u32, u32),
}

/// Validates physical monitor pixel dimensions probed from Win32 display APIs.
/// Rejects headless/RDP/degenerate extents and odd dimensions.
pub(crate) const fn validate_monitor_dims(width: u32, height: u32) -> Option<(u32, u32)> {
    if width >= 1280
        && height >= 720
        && width <= 7680
        && height <= 4320
        && width.is_multiple_of(2)
        && height.is_multiple_of(2)
    {
        Some((width, height))
    } else {
        None
    }
}

/// Selects the best title-verified catalog output resolution matching `monitor_dims`:
/// - Exact pixel match in `OUTPUT_RES_CHOICES` whenever present (`1920x1080`, `2560x1440`,
///   `3840x2160`, `3440x1440`, `5120x1440`, `2560x1600`, `1920x1200`, etc.).
/// - Otherwise the largest catalog preset that fits within `monitor_dims` (preferring an exact
///   aspect-ratio match first, then largest area), keeping `ui_pool_for_resolution` and
///   `overlay::menu_scale` valid while never exceeding the monitor's physical pixel bounds.
pub(crate) fn match_catalog_output_size(
    choices: &[pegasus_game::settings::Choice],
    monitor_dims: (u32, u32),
) -> Option<(u32, u32)> {
    let (mw, mh) = validate_monitor_dims(monitor_dims.0, monitor_dims.1)?;
    for choice in choices {
        let (cw, ch) = unpack_dims(choice.value);
        if (cw, ch) == (mw, mh) {
            return Some((cw, ch));
        }
    }
    let mut best_same_aspect: Option<(u64, (u32, u32))> = None;
    let mut best_any: Option<(u64, (u32, u32))> = None;
    for choice in choices {
        let (cw, ch) = unpack_dims(choice.value);
        if cw > mw || ch > mh {
            continue;
        }
        let area = u64::from(cw) * u64::from(ch);
        let same_aspect = u64::from(cw) * u64::from(mh) == u64::from(ch) * u64::from(mw);
        if same_aspect && best_same_aspect.is_none_or(|(best, _)| area > best) {
            best_same_aspect = Some((area, (cw, ch)));
        }
        if best_any.is_none_or(|(best, _)| area > best) {
            best_any = Some((area, (cw, ch)));
        }
    }
    best_same_aspect.or(best_any).map(|(_, dims)| dims)
}

/// Pure resolver for startup default output resolution:
/// - `ExplicitOutputSize::Fixed(w, h)` always wins (including when `PEGASUS_HIDDEN_WINDOW=1`).
/// - `ExplicitOutputSize::TitleDefault` returns `None` so the title keeps its native default.
/// - `ExplicitOutputSize::Default` auto-matches `monitor_dims` against the verified catalog
///   (falling back cleanly to `None` on headless/RDP or invalid monitor dimensions).
pub(crate) fn resolve_default_output_size(
    explicit: ExplicitOutputSize,
    monitor_dims: Option<(u32, u32)>,
) -> Option<(u32, u32)> {
    match explicit {
        ExplicitOutputSize::Fixed(w, h) => Some((w, h)),
        ExplicitOutputSize::TitleDefault => None,
        ExplicitOutputSize::Default => {
            let spec = SETTING_DEFS
                .iter()
                .find(|s| matches!(s.target, SettingTarget::OutputSize { .. }))?;
            match_catalog_output_size(spec.choices, monitor_dims?)
        }
    }
}

/// Probes the primary monitor's true physical pixel dimensions via Win32:
/// 1. `EnumDisplaySettingsW(NULL, ENUM_CURRENT_SETTINGS, ...)` (true physical pixels,
///    completely immune to Windows 125%/150%/200% DPI scaling).
/// 2. Fallback to `MonitorFromPoint((0, 0), MONITOR_DEFAULTTOPRIMARY)` + `GetMonitorInfoW`.
/// 3. Fallback to `GetSystemMetrics(SM_CXSCREEN / SM_CYSCREEN)`.
///
/// Returns `None` cleanly on headless/RDP/degenerate sessions or non-Windows targets.
#[cfg(windows)]
fn probe_primary_monitor_dims() -> Option<(u32, u32)> {
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::Graphics::Gdi::{
        DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW, GetMonitorInfoW,
        MONITOR_DEFAULTTOPRIMARY, MONITORINFO, MonitorFromPoint,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_CXSCREEN, SM_CYSCREEN};

    // 1. Primary DPI-proof physical pixel mode query.
    // SAFETY: Zeroed `DEVMODEW` with `dmSize` initialized to its exact byte size.
    let mut dm: DEVMODEW = unsafe { std::mem::zeroed() };
    dm.dmSize = std::mem::size_of::<DEVMODEW>() as u16;
    // SAFETY: Null device name queries the primary display's current physical mode.
    if unsafe { EnumDisplaySettingsW(std::ptr::null(), ENUM_CURRENT_SETTINGS, &mut dm) } != 0
        && let Some(dims) = validate_monitor_dims(dm.dmPelsWidth, dm.dmPelsHeight)
    {
        return Some(dims);
    }

    // 2. Fallback: primary monitor bounding rect via `MonitorFromPoint` + `GetMonitorInfoW`.
    // SAFETY: Point `(0, 0)` with `MONITOR_DEFAULTTOPRIMARY` always yields a valid HMONITOR or null.
    let hmon = unsafe { MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY) };
    if !hmon.is_null() {
        let mut info = MONITORINFO {
            cbSize: std::mem::size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        // SAFETY: `hmon` is non-null and `info.cbSize` is initialized.
        if unsafe { GetMonitorInfoW(hmon, &mut info) } != 0 {
            let w = (info.rcMonitor.right - info.rcMonitor.left).max(0) as u32;
            let h = (info.rcMonitor.bottom - info.rcMonitor.top).max(0) as u32;
            if let Some(dims) = validate_monitor_dims(w, h) {
                return Some(dims);
            }
        }
    }

    // 3. Final fallback: primary desktop `GetSystemMetrics`.
    // SAFETY: `GetSystemMetrics` has no preconditions.
    let (cx, cy) = unsafe { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) };
    validate_monitor_dims(cx.max(0) as u32, cy.max(0) as u32)
}

#[cfg(not(windows))]
fn probe_primary_monitor_dims() -> Option<(u32, u32)> {
    None
}

fn parse_bool_word(raw: &str) -> Option<f64> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "no" | "off" => Some(0.0),
        "1" | "true" | "yes" | "on" => Some(1.0),
        _ => None,
    }
}

/// Retired Full RT query — always returns `false` so stale `full_rt = on` /
/// `PEGASUS_FULL_RT=1` configs auto-heal cleanly.
pub fn full_rt_asked(_path: &Path) -> bool {
    false
}

/// Retired Full RT startup latch — always returns `false`.
pub fn fix_full_rt(_path: &Path) -> bool {
    false
}

fn full_rt_forced_dial(_setting_key: &str) -> Option<f64> {
    None
}

/// Computes active profile defaults (PS5 Pro base dials and opt-in PC Ultra streaming dials).
/// Xbox Series X / Series S / PS5 Pro stock presets stay 100% untouched whenever `high_end_pc = off`.
fn update_profile_defaults(slots: &mut [SettingSlot], console: Console) {
    use pegasus_game::settings::{PS5_PRO_BASE_DIALS, PS5_PRO_MOTION_BLUR_SCALE};
    let blur_overridden = slots.iter().any(|slot| {
        matches!(slot.spec.key, "motion_blur" | "motion_blur_scale")
            && slot.effective_value().is_some()
    });
    let pc_ultra_on = slots
        .iter()
        .find(|slot| slot.spec.target == SettingTarget::HighEndPcPreset)
        .and_then(SettingSlot::effective_value)
        .is_some_and(|v| v >= 0.5);
    for slot in slots {
        let ps5_base = if console != Console::Ps5Pro {
            None
        } else if slot.spec.key == "motion_blur_scale" {
            (!blur_overridden).then_some(PS5_PRO_MOTION_BLUR_SCALE)
        } else {
            PS5_PRO_BASE_DIALS
                .iter()
                .find(|&&(key, _)| key == slot.spec.key)
                .map(|&(_, val)| val)
        };
        let pc_ultra_base = if pc_ultra_on {
            PC_ULTRA_BASE_DIALS
                .iter()
                .find(|&&(key, _)| key == slot.spec.key)
                .map(|&(_, val)| val)
        } else {
            None
        };
        slot.profile_base = pc_ultra_base.or(ps5_base);
    }
}

/// Applies all queued live edits to `active` before staging so coupled defaults
/// (such as PS5 Pro motion-blur scale) stay independent of catalog order.
fn prepare_live_edits(slots: &mut [SettingSlot], console: Console) {
    let mut blur_touched = false;
    for slot in slots.iter_mut() {
        if let Some(pick) = slot.pending_edit {
            slot.active = pick;
            blur_touched |= matches!(slot.spec.key, "motion_blur" | "motion_blur_scale");
        }
    }
    if console == Console::Ps5Pro && blur_touched {
        update_profile_defaults(slots, console);
        if let Some(scale) = slots
            .iter_mut()
            .find(|slot| slot.spec.key == "motion_blur_scale")
            && scale.effective_value().is_none()
        {
            scale.pending_edit = Some(None);
        }
    }
}

/// Finds a catalog choice index matching `target_text` case-sensitively.
fn choice_index_by_text(spec: &SettingDef, target_text: &str) -> Option<usize> {
    spec.choices
        .iter()
        .position(|choice| choice.text == target_text)
}

/// Finds a catalog choice index matching `val` within `1e-4`.
fn choice_index_by_val(spec: &SettingDef, val: f64) -> Option<usize> {
    spec.choices
        .iter()
        .position(|choice| (choice.value - val).abs() < 1e-4)
}

/// Returns the catalog value of `spec` closest to `value`.
fn nearest_choice_value(spec: &SettingDef, value: f64) -> f64 {
    spec.choices
        .iter()
        .map(|choice| choice.value)
        .min_by(|a, b| (a - value).abs().total_cmp(&(b - value).abs()))
        .unwrap_or(value)
}

fn find_choice_by_text(spec: &SettingDef, needle: &str) -> Option<f64> {
    spec.choices
        .iter()
        .find(|choice| choice.text.eq_ignore_ascii_case(needle))
        .map(|choice| choice.value)
}

/// Maps legacy Pass 8 remapped quality aliases (`low`/`medium`/`high`/`ultra`/numeric)
/// onto honest verified engine choice indices.
fn resolve_legacy_alias(spec: &SettingDef, trimmed: &str) -> Option<Option<ChoicePick>> {
    let lower = trimmed.to_ascii_lowercase();
    match spec.key {
        "frame_rate" => {
            if matches!(lower.as_str(), "uncapped" | "unlocked" | "0 (uncapped)") {
                return Some(choice_index_by_val(spec, 0.0).map(Some));
            }
        }
        "directional_shadow_quality" => {
            // Retail `.rdata:0x1463DEFF8` table is `[1536, 1280, 2048, 4096]` (raw enum
            // `0=Low/1536`, `1=Medium/1280`, `2=High/2048`, `3=Ultra/4096`). Keep the
            // ascending numeric labels in the UI while matching Rockstar's exact enum
            // tokens so Xbox Series S `Medium` maps 1:1 to raw `1` (`1280`).
            let mapped = match lower.as_str() {
                "low" => Some("1536"),
                "medium" => Some("1280"),
                "high" => Some("2048"),
                "ultra" => Some("4096"),
                _ => None,
            };
            if let Some(tok) = mapped {
                return Some(choice_index_by_text(spec, tok).map(Some));
            }
        }
        "shadow_alpha_shadow_quality" => {
            let mapped = match lower.as_str() {
                "low" | "1/4" => Some("quarter"),
                "medium" | "1/2" => Some("half"),
                "high" | "ultra" | "3" => Some("full"),
                _ => None,
            };
            if let Some(tok) = mapped {
                return Some(choice_index_by_text(spec, tok).map(Some));
            }
        }
        "directional_screen_space_shadow_quality" | "world_height_shadow_quality" => {
            let mapped = match lower.as_str() {
                "off" | "0" | "0%" | "0.0" => Some(0.0),
                "25%" | "0.25" => Some(0.25),
                "50%" | "0.5" => Some(0.5),
                "75%" | "0.75" => Some(0.75),
                "100%" | "1" | "1.0" | "2" | "3" => Some(1.0),
                _ => None,
            };
            if let Some(val) = mapped {
                return Some(choice_index_by_val(spec, val).map(Some));
            }
        }
        "reflection_quality" | "lighting_quality" => {
            if matches!(lower.as_str(), "medium" | "ultra" | "2" | "3") {
                return Some(choice_index_by_text(spec, "high").map(Some));
            }
        }
        "subsurface_scatter_quality" | "decal_quality" | "fur_display_quality" => {
            if matches!(lower.as_str(), "ultra" | "3") {
                return Some(choice_index_by_text(spec, "high").map(Some));
            }
        }
        "alpha_transmission" => {
            // Retail native Series S / Series X value is `2` (`high`). Preserve raw `0/1/2`
            // 1:1 and map legacy `on` / `ultra` / `3` -> `high` (`2`).
            let mapped = match lower.as_str() {
                "low" => Some("off"),
                "on" | "ultra" | "3" => Some("high"),
                _ => None,
            };
            if let Some(tok) = mapped {
                return Some(choice_index_by_text(spec, tok).map(Some));
            }
        }
        "shadow_grass_shadows" | "rt_directional_shadows" | "rt_local_shadows" => {
            let mapped = match lower.as_str() {
                "low" => Some("off"),
                "medium" | "high" | "ultra" | "2" | "3" => Some("on"),
                _ => None,
            };
            if let Some(tok) = mapped {
                return Some(choice_index_by_text(spec, tok).map(Some));
            }
        }
        "water_lighting_quality" => {
            // Retail native value is `2` (`high`). Legacy `settings.ini` files saved with the
            // old Off/On toggle wrote `on`; map `on` -> `high` (2) so existing profiles never
            // downgrade to `medium` (1).
            let mapped = match lower.as_str() {
                "low" => Some("off"),
                "on" | "ultra" | "3" => Some("high"),
                _ => None,
            };
            if let Some(tok) = mapped {
                return Some(choice_index_by_text(spec, tok).map(Some));
            }
        }
        "lod_scale" => {
            if let Ok(val) = trimmed.parse::<f64>()
                && val.is_finite()
                && val > 4.0
            {
                tracing::info!(
                    requested = val,
                    clamped = 4.0,
                    "settings: clamping lod_scale > 4.0 to 4.0x maximum ceiling"
                );
                return Some(choice_index_by_val(spec, 4.0).map(Some));
            }
        }
        "sharpen_intensity" => {
            if let Ok(val) = trimmed.parse::<f64>()
                && (0.0..=2.0).contains(&val)
            {
                let clamped = val.clamp(0.0, 1.0);
                let nearest = spec
                    .choices
                    .iter()
                    .enumerate()
                    .min_by(|lhs, rhs| {
                        (lhs.1.value - clamped)
                            .abs()
                            .total_cmp(&(rhs.1.value - clamped).abs())
                    })
                    .map(|(idx, _)| Some(idx));
                return Some(nearest);
            }
        }
        "render_resolution" => {
            if lower == "auto (upscaler)" {
                return Some(choice_index_by_val(spec, 0.0).map(Some));
            }
        }
        "upscaler_mode" => {
            if matches!(lower.as_str(), "dlaa" | "native (dlaa)") {
                return Some(choice_index_by_val(spec, 1.0).map(Some));
            }
            if lower == "ultra_performance" {
                return Some(
                    spec.choices
                        .iter()
                        .position(|c| c.text.eq_ignore_ascii_case("ultra performance"))
                        .map(Some),
                );
            }
        }
        _ => {}
    }
    None
}

fn parse_dlss_nr_preset_token(lower: &str) -> Option<f64> {
    match lower {
        "0" | "2" | "auto" | "b" | "preset_b" | "fast" => Some(2.0),
        "1" | "a" | "preset_a" | "quality" | "heavy" => Some(1.0),
        _ => None,
    }
}

fn parse_dlss_nr_scale_token(spec: &SettingDef, trimmed: &str) -> Option<f64> {
    if trimmed.eq_ignore_ascii_case("native") {
        return Some(1.0);
    }
    if let Some(pct) = trimmed.strip_suffix('%') {
        return pct
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && (50.0..=100.0).contains(v))
            .map(|v| nearest_choice_value(spec, v / 100.0));
    }
    trimmed
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && (0.50..=1.00).contains(v))
        .map(|v| nearest_choice_value(spec, v))
}

fn parse_dlss_nr_intensity_token(spec: &SettingDef, trimmed: &str, allow_raw: bool) -> Option<f64> {
    if let Some(pct) = trimmed.strip_suffix('%') {
        return pct
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && (1.0..=100.0).contains(v))
            .map(|v| nearest_choice_value(spec, v / 100.0));
    }
    if allow_raw {
        return trimmed
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && (0.01..=1.00).contains(v))
            .map(|v| nearest_choice_value(spec, v));
    }
    None
}

/// Resolves a textual INI value into `Some(None)` (explicit `default`),
/// `Some(Some(idx))` (matching catalog choice), or `None` (unrecognized).
fn parse_setting_value(spec: &SettingDef, raw: &str) -> Option<ChoicePick> {
    let trimmed = raw.trim_ascii();
    if trimmed.eq_ignore_ascii_case("default") {
        return Some(None);
    }
    if let Some(resolved) = resolve_legacy_alias(spec, trimmed) {
        return resolved;
    }

    let choices = spec.choices;
    if spec.target == SettingTarget::ConsoleProfile {
        let profile_val = Console::from_profile_id(trimmed)?.numeric_value();
        return choice_index_by_val(spec, profile_val).map(Some);
    }

    if let SettingTarget::Timecycle(dial) = spec.target {
        if trimmed.eq_ignore_ascii_case("console_default")
            || trimmed.eq_ignore_ascii_case("console default")
            || trimmed.eq_ignore_ascii_case("console")
        {
            return Some(None);
        }
        if dial.is_scale_dial() {
            if trimmed == "0%" {
                return choice_index_by_val(spec, 0.0).map(Some);
            }
            if let Some(pct) = trimmed.strip_suffix('%')
                && let Ok(num) = pct.trim().parse::<f64>()
                && num.is_finite()
            {
                return choice_index_by_val(spec, num / 100.0).map(Some);
            }
        } else if trimmed == "0" || trimmed.eq_ignore_ascii_case("off") {
            return Some(None);
        }
    }

    if choices.len() == 2
        && choices[0].text == "off"
        && choices[1].text == "on"
        && let Some(flag) = parse_bool_word(trimmed)
    {
        return choice_index_by_val(spec, flag).map(Some);
    }

    if let Some(exact_idx) = choices
        .iter()
        .position(|choice| choice.text.eq_ignore_ascii_case(trimmed))
    {
        return Some(Some(exact_idx));
    }

    // Strict token handling for view-width, HUD safeframe, and DLSS NR aliases.
    match spec.target {
        SettingTarget::GameplayViewWidth
        | SettingTarget::MenuTransparency
        | SettingTarget::HudTransparency => return None,
        SettingTarget::HudSafeframe => {
            let id = match trimmed.to_ascii_lowercase().as_str() {
                "0" | "autoaspect" => 0.0,
                "1" | "centered16x9" => 1.0,
                "2" | "fullwidth" => 2.0,
                _ => return None,
            };
            return choices.iter().position(|c| c.value == id).map(Some);
        }
        SettingTarget::DlssNrPreset => {
            let id = parse_dlss_nr_preset_token(&trimmed.to_ascii_lowercase())?;
            return choices.iter().position(|c| c.value == id).map(Some);
        }
        SettingTarget::DlssNrScale => {
            if let Some(val) = parse_dlss_nr_scale_token(spec, trimmed) {
                return choice_index_by_val(spec, val).map(Some);
            }
        }
        SettingTarget::DlssNrIntensity => {
            if let Some(val) = parse_dlss_nr_intensity_token(spec, trimmed, false) {
                return choice_index_by_val(spec, val).map(Some);
            }
        }
        SettingTarget::WarpBackend => {
            let backend = pegasus_gpu::latewarp::WarpBackend::parse(trimmed)?;
            return choice_index_by_val(spec, f64::from(backend as u8)).map(Some);
        }
        SettingTarget::WarpInputDelay => {
            let num_str = trimmed
                .strip_suffix("ms")
                .or_else(|| trimmed.strip_suffix("MS"))
                .unwrap_or(trimmed)
                .trim();
            if let Ok(ms) = num_str.parse::<f64>()
                && ms.is_finite()
                && (0.0..=10.0).contains(&ms)
            {
                return choice_index_by_val(spec, nearest_choice_value(spec, ms)).map(Some);
            }
            return None;
        }
        SettingTarget::WarpDrawAhead => {
            if let Ok(v) = trimmed.parse::<f64>()
                && v.is_finite()
                && (0.0..=1.0).contains(&v)
            {
                return choice_index_by_val(spec, nearest_choice_value(spec, v)).map(Some);
            }
            return None;
        }
        SettingTarget::WarpSensitivity => {
            if let Ok(v) = trimmed.parse::<f64>()
                && v.is_finite()
                && (0.25..=2.0).contains(&v)
            {
                return choice_index_by_val(spec, nearest_choice_value(spec, v)).map(Some);
            }
            return None;
        }
        SettingTarget::CsmResolution => {
            if trimmed.eq_ignore_ascii_case("stock") || trimmed == "0" {
                return choice_index_by_val(spec, 0.0).map(Some);
            }
        }
        SettingTarget::CsmCascadeLambda => {
            if trimmed.eq_ignore_ascii_case("stock") || trimmed == "0" || trimmed == "0.0" {
                return choice_index_by_val(spec, 0.0).map(Some);
            }
        }
        SettingTarget::TextureBias => {
            let lower = trimmed.to_ascii_lowercase();
            if matches!(lower.as_str(), "stock" | "off") {
                return choice_index_by_val(spec, TEXTURE_BIAS_STOCK).map(Some);
            }
            if matches!(lower.as_str(), "auto" | "nyquist") {
                return choice_index_by_val(spec, TEXTURE_BIAS_AUTO).map(Some);
            }
            if let Ok(v) = trimmed.parse::<f64>()
                && v.is_finite()
                && (-3.0..=2.0).contains(&v)
            {
                return choice_index_by_val(spec, nearest_choice_value(spec, v)).map(Some);
            }
            return None;
        }
        SettingTarget::HdrToneMapper => {
            let mapped = match trimmed.to_ascii_lowercase().as_str() {
                "stock" | "game" | "0" => Some(0.0),
                "neutral" | "pbr" | "1" => Some(1.0),
                "filmic" | "aces" | "2" => Some(2.0),
                _ => None,
            };
            if let Some(id) = mapped {
                return choice_index_by_val(spec, id).map(Some);
            }
        }
        SettingTarget::RtaoQuality => {
            let mapped = match trimmed.to_ascii_lowercase().as_str() {
                "performance" | "perf" | "low" | "0" => Some(0.0),
                "balanced" | "med" | "medium" | "1" => Some(1.0),
                "quality" | "high" | "2" => Some(2.0),
                _ => None,
            };
            if let Some(id) = mapped {
                return choice_index_by_val(spec, id).map(Some);
            }
        }
        SettingTarget::SolariusGi => {
            if let Some(mode) = pegasus_gpu::rt_solarius::SolariusMode::parse(trimmed) {
                return choice_index_by_val(spec, f64::from(mode.as_u8())).map(Some);
            }
        }
        _ => {}
    }

    let numeric = trimmed.parse::<f64>().ok()?;
    let matched_idx = choices.iter().position(|choice| {
        if choice.text == "xess" || matches!(spec.target, SettingTarget::OutputSize { .. }) {
            numeric == choice.value
        } else {
            (choice.value - numeric).abs() < 1e-4
        }
    });
    matched_idx.map(Some)
}

/// Resolves a provider override by exact catalog ID (`0`..`3`) or textual name.
fn provider_override(spec: &SettingDef, raw: &str) -> Option<f64> {
    let token = raw.trim();
    if token.len() == 1
        && let Ok(id) = token.parse::<u8>()
    {
        let numeric = f64::from(id);
        return spec
            .choices
            .iter()
            .any(|choice| choice.value == numeric)
            .then_some(numeric);
    }
    find_choice_by_text(spec, token)
}

fn fetch_env_override_raw(spec: &SettingDef) -> Option<(&'static str, String)> {
    if spec.target == SettingTarget::ConsoleProfile {
        for candidate in [
            "PEGASUS_CONSOLE_PROFILE",
            "PEGASUS_CONSOLE",
            "PEGASUS_SERIES_S",
        ] {
            if let Ok(val) = pegasus_core::env::var(candidate) {
                return Some((candidate, val));
            }
        }
        return None;
    }
    if spec.target == SettingTarget::RayTracing {
        for candidate in ["PEGASUS_DISABLE_RT", "PEGASUS_RAY_TRACING"] {
            if let Ok(val) = pegasus_core::env::var(candidate) {
                return Some((candidate, val));
            }
        }
        return None;
    }
    let var_name = spec.env?;
    let val = pegasus_core::env::var(var_name).ok()?;
    Some((var_name, val))
}

fn parse_env_value(spec: &SettingDef, var_name: &str, trimmed: &str) -> Option<f64> {
    match spec.target {
        SettingTarget::RenderResolution => {
            if trimmed.eq_ignore_ascii_case("auto")
                || trimmed.eq_ignore_ascii_case("auto (upscaler)")
                || trimmed == "0"
            {
                Some(0.0)
            } else {
                find_choice_by_text(spec, trimmed)
                    .or_else(|| parse_dimensions(trimmed).map(|(w, h)| pack_dims(w, h)))
            }
        }
        SettingTarget::UpscalerScale => match trimmed.to_ascii_lowercase().as_str() {
            "native" | "dlaa" | "native (dlaa)" => Some(1.0),
            "quality" => Some(2.0 / 3.0),
            "balanced" => Some(0.58),
            "performance" => Some(0.5),
            "ultra performance" | "ultra_performance" => Some(1.0 / 3.0),
            _ => trimmed
                .parse::<f64>()
                .ok()
                .filter(|val| (0.33..=1.0).contains(val)),
        },
        SettingTarget::UpscalerModel => match trimmed.to_ascii_lowercase().as_str() {
            "0" | "auto" => Some(0.0),
            "1" | "cnn" | "e" => Some(1.0),
            "2" | "transformer" | "m" | "k" | "j" => Some(2.0),
            _ => None,
        },
        SettingTarget::Field {
            kind: FieldKind::Bool,
            ..
        } => parse_bool_word(trimmed).or_else(|| find_choice_by_text(spec, trimmed)),
        SettingTarget::Field { .. } => {
            let is_fps = matches!(spec.key, "frame_rate" | "desired_fps");
            if is_fps
                && (trimmed.eq_ignore_ascii_case("uncapped")
                    || trimmed.eq_ignore_ascii_case("unlocked"))
            {
                Some(0.0)
            } else {
                let min_bound = if is_fps { 0 } else { 1 };
                trimmed
                    .parse::<u32>()
                    .ok()
                    .filter(|val| (min_bound..=1000).contains(val))
                    .map(f64::from)
            }
        }
        SettingTarget::Upscaler | SettingTarget::FrameGenerator => provider_override(spec, trimmed),
        SettingTarget::Sharpening => {
            if trimmed.eq_ignore_ascii_case("off") {
                Some(0.0)
            } else {
                trimmed
                    .parse::<f64>()
                    .ok()
                    .filter(|val| (0.0..=1.0).contains(val))
            }
        }
        SettingTarget::Exposure => {
            if trimmed.eq_ignore_ascii_case("off") {
                Some(0.0)
            } else {
                trimmed
                    .parse::<f64>()
                    .ok()
                    .filter(|val| (-2.0..=2.0).contains(val))
            }
        }
        SettingTarget::Reflex => find_choice_by_text(spec, trimmed),
        SettingTarget::RayTracing => {
            let parsed = parse_bool_word(trimmed)?;
            if var_name == "PEGASUS_DISABLE_RT" {
                Some(if parsed >= 0.5 { 0.0 } else { 1.0 })
            } else {
                Some(parsed)
            }
        }
        SettingTarget::FrameGenerationEnabled
        | SettingTarget::RayReconstruction
        | SettingTarget::RawReflections
        | SettingTarget::DlssNr
        | SettingTarget::Hdr10
        | SettingTarget::HighVramResident
        | SettingTarget::FgRtWater
        | SettingTarget::FgRtLights
        | SettingTarget::FrameWarp
        | SettingTarget::UpscalerMipScale
        | SettingTarget::FastDriveMipPopIn
        | SettingTarget::PostFxVignette
        | SettingTarget::PostFxDarkEdges
        | SettingTarget::PostFxLensFlare
        | SettingTarget::PostFxHeatHaze
        | SettingTarget::CutsceneBlackBars
        | SettingTarget::HighEndPcPreset
        | SettingTarget::Aniso16
        | SettingTarget::RtDistantFull
        | SettingTarget::GiProbeLatch
        | SettingTarget::RtaoEnabled => parse_bool_word(trimmed),
        SettingTarget::TextureBias => match trimmed.to_ascii_lowercase().as_str() {
            "stock" | "default" | "off" => Some(TEXTURE_BIAS_STOCK),
            "auto" | "nyquist" => Some(TEXTURE_BIAS_AUTO),
            _ => trimmed
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .map(|v| nearest_choice_value(spec, v.clamp(-3.0, 2.0))),
        },
        SettingTarget::RtaoQuality => match trimmed.to_ascii_lowercase().as_str() {
            "0" | "performance" | "perf" | "low" => Some(0.0),
            "1" | "balanced" | "med" | "medium" => Some(1.0),
            "2" | "quality" | "high" => Some(2.0),
            _ => None,
        },
        SettingTarget::SolariusGi => {
            pegasus_gpu::rt_solarius::SolariusMode::parse(trimmed).map(|m| f64::from(m.as_u8()))
        }
        SettingTarget::HdrToneMapper => match trimmed.to_ascii_lowercase().as_str() {
            "0" | "game" | "stock" => Some(0.0),
            "1" | "neutral" | "pbr" => Some(1.0),
            "2" | "filmic" | "aces" => Some(2.0),
            _ => None,
        },
        SettingTarget::CsmResolution => match trimmed.to_ascii_lowercase().as_str() {
            "0" | "stock" | "default" | "off" => Some(0.0),
            "2048" | "2048x8192" => Some(2048.0),
            "3072" | "3072x12288" => Some(3072.0),
            "4096" | "4096x16384" => Some(4096.0),
            _ => None,
        },
        SettingTarget::CsmCascadeLambda => match trimmed.to_ascii_lowercase().as_str() {
            "0" | "0.0" | "stock" | "default" | "off" => Some(0.0),
            _ => trimmed
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && (0.50..=0.95).contains(v))
                .map(|v| nearest_choice_value(spec, v)),
        },
        SettingTarget::WarpBackend => {
            pegasus_gpu::latewarp::WarpBackend::parse(trimmed).map(|b| f64::from(b as u8))
        }
        SettingTarget::WarpDrawAhead => trimmed
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .map(|v| nearest_choice_value(spec, v.clamp(0.0, 1.0))),
        SettingTarget::WarpInputDelay => trimmed
            .trim_end_matches("ms")
            .trim_end_matches("MS")
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .map(|v| nearest_choice_value(spec, v.clamp(0.0, 10.0))),
        SettingTarget::WarpSensitivity => trimmed
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .map(|v| nearest_choice_value(spec, v.clamp(0.25, 2.0))),
        SettingTarget::DlssNrPreset => parse_dlss_nr_preset_token(&trimmed.to_ascii_lowercase()),
        SettingTarget::DlssNrScale => parse_dlss_nr_scale_token(spec, trimmed),
        SettingTarget::DlssNrStyle => match trimmed.to_ascii_lowercase().as_str() {
            "0" | "natural" => Some(0.0),
            "1" | "cinematic" | "style1" | "style 1" => Some(1.0),
            "2" | "vivid" | "style2" | "style 2" => Some(2.0),
            _ => None,
        },
        SettingTarget::DlssNrIntensity => parse_dlss_nr_intensity_token(spec, trimmed, true),
        SettingTarget::HdrPaperWhite => trimmed
            .parse::<f64>()
            .ok()
            .filter(|nits| nits.is_finite())
            .map(|nits| nearest_choice_value(spec, nits.clamp(80.0, 400.0))),
        SettingTarget::HdrPeakNits => {
            if trimmed.eq_ignore_ascii_case("auto") || trimmed == "0" {
                Some(0.0)
            } else {
                trimmed
                    .parse::<f64>()
                    .ok()
                    .filter(|nits| nits.is_finite() && *nits > 0.0)
                    .map(|nits| nearest_choice_value(spec, nits.clamp(400.0, 4000.0)))
            }
        }
        SettingTarget::FrameGeneration => match trimmed.to_ascii_lowercase().as_str() {
            "0" | "off" => Some(0.0),
            "1" | "2" | "2x" => Some(1.0),
            "3" | "3x" => Some(2.0),
            "4" | "4x" => Some(3.0),
            "5" | "5x" => Some(4.0),
            "6" | "6x" => Some(5.0),
            other => find_choice_by_text(spec, other),
        },
        SettingTarget::ConsoleProfile => {
            if var_name == "PEGASUS_SERIES_S" {
                parse_bool_word(trimmed)
            } else {
                Console::from_profile_id(trimmed).map(Console::numeric_value)
            }
        }
        SettingTarget::OutputSize { .. } => find_choice_by_text(spec, trimmed),
        SettingTarget::GameplayViewWidth
        | SettingTarget::HudSafeframe
        | SettingTarget::MenuTransparency
        | SettingTarget::HudTransparency => None,
        SettingTarget::TextureDetail | SettingTarget::OverlayStyle => match trimmed {
            "0" | "1" | "2" => trimmed.parse::<f64>().ok(),
            other => find_choice_by_text(spec, other),
        },
        SettingTarget::Language => match trimmed.to_ascii_lowercase().as_str() {
            "auto" | "system" => Some(-1.0),
            _ => pegasus_core::i18n::language_tag(trimmed)
                .and_then(|canonical| find_choice_by_text(spec, canonical)),
        },
        SettingTarget::PerfOverlay
        | SettingTarget::VisualSentinel
        | SettingTarget::InquisitorMode
        | SettingTarget::InquisitorPause => {
            parse_bool_word(trimmed).or_else(|| find_choice_by_text(spec, trimmed))
        }
        SettingTarget::InquisitorSensitivity => match trimmed {
            "0" | "1" | "2" => trimmed.parse::<f64>().ok(),
            other => find_choice_by_text(spec, other),
        },
        SettingTarget::Timecycle(dial) => {
            if trimmed.eq_ignore_ascii_case("default")
                || trimmed.eq_ignore_ascii_case("console_default")
                || trimmed.eq_ignore_ascii_case("console")
                || (!dial.is_scale_dial()
                    && (trimmed == "0" || trimmed.eq_ignore_ascii_case("off")))
            {
                return None;
            }
            if dial.is_scale_dial() {
                let max_scale = dial.max_scale().unwrap_or(2.0);
                if trimmed.eq_ignore_ascii_case("off") {
                    Some(0.0)
                } else if let Some(pct) = trimmed.strip_suffix('%') {
                    pct.trim()
                        .parse::<f64>()
                        .ok()
                        .map(|n| n / 100.0)
                        .filter(|v| v.is_finite() && (0.0..=max_scale).contains(v))
                } else {
                    trimmed
                        .parse::<f64>()
                        .ok()
                        .filter(|v| v.is_finite() && (0.0..=max_scale).contains(v))
                }
            } else {
                match trimmed {
                    "1" => Some(1.0),
                    "2" => Some(2.0),
                    other => find_choice_by_text(spec, other),
                }
            }
        }
    }
}

/// Reads and validates a startup `PEGASUS_*` environment override for `spec`.
/// Returns `(env_override, env_title_default)` where `env_title_default` is `true`
/// when `PEGASUS_RESOLUTION=title` explicitly opts out of native monitor auto-match.
fn read_env_override_full(spec: &SettingDef) -> (Option<(String, f64)>, bool) {
    let Some((var_name, raw_val)) = fetch_env_override_raw(spec) else {
        return (None, false);
    };
    let trimmed = raw_val.trim();
    if matches!(spec.target, SettingTarget::OutputSize { .. })
        && trimmed.eq_ignore_ascii_case("title")
    {
        return (None, true);
    }
    if let Some(numeric) = parse_env_value(spec, var_name, trimmed) {
        return (Some((trimmed.to_owned(), numeric)), false);
    }
    tracing::warn!(
        var = var_name,
        value = raw_val,
        "ignoring unrecognized startup environment setting override"
    );
    (None, false)
}

/// Pushes a host-layer setting directly to `pegasus-gpu` or `pegasus-core`.
pub(super) fn apply_layer_target(dest: SettingTarget, value: Option<f64>) {
    use pegasus_gpu::reflex::{self as gpu_reflex, ReflexMode};

    match dest {
        SettingTarget::RenderResolution => {
            let explicit = value.filter(|&v| v > 0.0).map(unpack_dims);
            pegasus_gpu::dlss::ask_render_size(explicit);
        }
        SettingTarget::Reflex => {
            let mode = match value {
                Some(0.0) => ReflexMode::Off,
                Some(2.0) => ReflexMode::Boost,
                _ => ReflexMode::On,
            };
            gpu_reflex::request_mode(mode);
        }
        SettingTarget::FrameGenerationEnabled
        | SettingTarget::FrameGeneration
        | SettingTarget::GameplayViewWidth
        | SettingTarget::HudSafeframe
        | SettingTarget::ConsoleProfile
        | SettingTarget::Field { .. }
        | SettingTarget::OutputSize { .. } => {}
        SettingTarget::Upscaler => pegasus_gpu::dlss::request_backend(value.map(|v| v as u32)),
        SettingTarget::UpscalerModel => pegasus_gpu::dlss::ask_model(value.map(|v| v as u32)),
        SettingTarget::RayReconstruction => {
            pegasus_gpu::dlss::ask_ray_reconstruction(value.is_some_and(|v| v >= 0.5));
        }
        SettingTarget::RawReflections => {
            // Defaults ON when DLSS Ray Reconstruction is ON; strict NO-OP when RR is OFF.
            pegasus_gpu::rr::set_raw_reflections(value.is_none_or(|v| v >= 0.5));
        }
        SettingTarget::CsmResolution => {
            set_csm_resolution_override(value.map_or(0, |v| v.round() as u32));
        }
        SettingTarget::CsmCascadeLambda => {
            let lam = value
                .map(|v| v as f32)
                .filter(|v| v.is_finite() && *v > 0.0);
            set_csm_cascade_lambda_override(lam);
        }
        SettingTarget::DlssNr => {
            pegasus_gpu::dlssnr::ask_enabled(value.is_some_and(|v| v >= 0.5));
        }
        SettingTarget::DlssNrPreset => {
            pegasus_gpu::dlssnr::ask_preset(value.map(|v| v.round() as u32));
        }
        SettingTarget::DlssNrScale => {
            pegasus_gpu::dlssnr::ask_scale(
                value.unwrap_or(f64::from(pegasus_gpu::dlssnr::DEFAULT_SCALE)),
            );
        }
        SettingTarget::DlssNrStyle => {
            pegasus_gpu::dlssnr::ask_style(value.map(|v| v.round() as u32));
        }
        SettingTarget::DlssNrIntensity => {
            pegasus_gpu::dlssnr::ask_intensity(
                value.unwrap_or(f64::from(pegasus_gpu::dlssnr::DEFAULT_INTENSITY)),
            );
        }
        SettingTarget::UpscalerScale => pegasus_gpu::dlss::ask_scale(
            value.unwrap_or(f64::from(pegasus_gpu::dlss::DEFAULT_SCALE)),
        ),
        SettingTarget::Sharpening => pegasus_gpu::sharpen::ask(value.unwrap_or(0.0)),
        SettingTarget::Exposure => pegasus_gpu::planes::ask_exposure(value.unwrap_or(0.0)),
        SettingTarget::FrameGenerator => {
            pegasus_gpu::dlssfg::ask_generator(value.map(|v| v as u32));
        }
        SettingTarget::TextureDetail => {
            pegasus_gpu::cardmem::ask_texture_drop(value.unwrap_or(0.0) as u32);
        }
        SettingTarget::RayTracing => {
            pegasus_gpu::rt_control::set_user_disabled(value.is_some_and(|v| v < 0.5));
        }
        SettingTarget::HighVramResident => {
            pegasus_gpu::resident::set_requested(value.is_some_and(|v| v >= 0.5));
        }
        SettingTarget::FgRtWater => {
            pegasus_gpu::omnissiah_rt_plugins::set_rt_water(value.is_some_and(|v| v >= 0.5));
        }
        SettingTarget::FgRtLights => {
            pegasus_gpu::omnissiah_rt_plugins::set_rt_lights(value.is_some_and(|v| v >= 0.5));
        }
        SettingTarget::Hdr10 => pegasus_gpu::hdr::ask_enabled(value.is_some_and(|v| v >= 0.5)),
        SettingTarget::HdrPaperWhite => pegasus_gpu::hdr::ask_paper_white(
            value.unwrap_or(f64::from(pegasus_gpu::hdr::DEFAULT_PAPER_WHITE_NITS)),
        ),
        SettingTarget::HdrPeakNits => pegasus_gpu::hdr::ask_peak_nits(value),
        SettingTarget::FrameWarp => {
            pegasus_gpu::latewarp::ask_enabled(value.is_some_and(|v| v >= 0.5));
        }
        SettingTarget::WarpBackend => {
            let backend =
                value.map(|v| pegasus_gpu::latewarp::WarpBackend::from_u8(v.round() as u8));
            pegasus_gpu::latewarp::ask_backend(backend);
        }
        SettingTarget::WarpDrawAhead => {
            pegasus_gpu::latewarp::ask_draw_ahead(
                value.unwrap_or(f64::from(pegasus_gpu::latewarp::DEFAULT_DRAW_AHEAD)),
            );
        }
        SettingTarget::WarpInputDelay => {
            pegasus_gpu::latewarp::ask_input_delay_ms(
                value.unwrap_or(f64::from(pegasus_gpu::latewarp::DEFAULT_INPUT_DELAY_MS)),
            );
        }
        SettingTarget::WarpSensitivity => {
            pegasus_gpu::latewarp::ask_sensitivity(
                value.unwrap_or(f64::from(pegasus_gpu::latewarp::DEFAULT_SENSITIVITY)),
            );
        }
        SettingTarget::Language => apply_language_selection(value),
        SettingTarget::MenuTransparency => {
            pegasus_gpu::overlay::set_menu_transparency(
                value.map_or(pegasus_gpu::overlay::DEFAULT_TRANSPARENCY, |v| v as u8),
            );
        }
        SettingTarget::HudTransparency => {
            pegasus_gpu::overlay::set_hud_transparency(
                value.map_or(pegasus_gpu::overlay::DEFAULT_TRANSPARENCY, |v| v as u8),
            );
        }
        SettingTarget::PerfOverlay => {
            if let Some(v) = value {
                pegasus_gpu::overlay::perf::set_shown(v >= 0.5);
            }
        }
        SettingTarget::VisualSentinel => {
            pegasus_gpu::sentinel::ask_enabled(value.map(|v| v >= 0.5));
        }
        SettingTarget::InquisitorMode => {
            apply_inquisitor_mode(value.is_some_and(|v| v >= 0.5));
        }
        SettingTarget::InquisitorPause => {
            pegasus_core::inquisitor::set_pause_on_anomaly(value.is_some_and(|v| v >= 0.5));
        }
        SettingTarget::InquisitorSensitivity => {
            let sens = match value.map(|v| v.round() as i32) {
                Some(0) => pegasus_core::inquisitor::InquisitorSensitivity::Strict,
                Some(2) => pegasus_core::inquisitor::InquisitorSensitivity::Relaxed,
                _ => pegasus_core::inquisitor::InquisitorSensitivity::Standard,
            };
            pegasus_core::inquisitor::set_sensitivity(sens);
        }
        SettingTarget::OverlayStyle => {
            if let Some(v) = value {
                let style = match v.round() as i32 {
                    0 => pegasus_gpu::overlay::perf::OverlayStyle::Simple,
                    1 => pegasus_gpu::overlay::perf::OverlayStyle::Medium,
                    _ => pegasus_gpu::overlay::perf::OverlayStyle::Extended,
                };
                pegasus_gpu::overlay::perf::set_style(style);
            }
        }
        SettingTarget::Timecycle(dial) => crate::timecycle::set_dial(dial, value),
        SettingTarget::UpscalerMipScale => {
            UPSCALER_MIP_SCALE_ENABLED.store(value.is_some_and(|v| v >= 0.5), Ordering::Release);
        }
        SettingTarget::FastDriveMipPopIn => {
            FAST_DRIVE_MIP_POPIN_ENABLED.store(value.is_some_and(|v| v >= 0.5), Ordering::Release);
        }
        SettingTarget::PostFxVignette => {
            POSTFX_VIGNETTE_ENABLED.store(value.is_none_or(|v| v >= 0.5), Ordering::Release);
        }
        SettingTarget::PostFxDarkEdges => {
            POSTFX_DARK_EDGES_ENABLED.store(value.is_none_or(|v| v >= 0.5), Ordering::Release);
        }
        SettingTarget::PostFxLensFlare => {
            POSTFX_LENS_FLARE_ENABLED.store(value.is_none_or(|v| v >= 0.5), Ordering::Release);
        }
        SettingTarget::PostFxHeatHaze => {
            POSTFX_HEAT_HAZE_ENABLED.store(value.is_none_or(|v| v >= 0.5), Ordering::Release);
        }
        SettingTarget::CutsceneBlackBars => {
            CUTSCENE_BLACK_BARS_ENABLED.store(value.is_none_or(|v| v >= 0.5), Ordering::Release);
        }
        SettingTarget::HighEndPcPreset => {
            let on = value.is_some_and(|v| v >= 0.5);
            HIGH_END_PC_ENABLED.store(on, Ordering::Release);
            if ANISO_16_EXPLICIT.load(Ordering::Acquire) == 0 {
                pegasus_gpu::sampler::set_aniso_16(on);
            }
            if TEXTURE_BIAS_EXPLICIT.load(Ordering::Acquire) == 0 {
                pegasus_gpu::sampler::set_texture_bias(if on {
                    pegasus_gpu::sampler::TextureBiasMode::AutoNyquist
                } else {
                    pegasus_gpu::sampler::TextureBiasMode::Stock
                });
            }
        }
        SettingTarget::Aniso16 => {
            let effective = match value {
                Some(v) => {
                    let on = v >= 0.5;
                    ANISO_16_EXPLICIT.store(if on { 2 } else { 1 }, Ordering::Release);
                    on
                }
                None => {
                    ANISO_16_EXPLICIT.store(0, Ordering::Release);
                    high_end_pc_enabled()
                }
            };
            pegasus_gpu::sampler::set_aniso_16(effective);
        }
        SettingTarget::TextureBias => {
            let mode = match value {
                Some(v) => {
                    TEXTURE_BIAS_EXPLICIT.store(1, Ordering::Release);
                    if (v - TEXTURE_BIAS_STOCK).abs() < 0.5 {
                        pegasus_gpu::sampler::TextureBiasMode::Stock
                    } else if (v - TEXTURE_BIAS_AUTO).abs() < 0.5 {
                        pegasus_gpu::sampler::TextureBiasMode::AutoNyquist
                    } else {
                        pegasus_gpu::sampler::TextureBiasMode::Manual(v as f32)
                    }
                }
                None => {
                    TEXTURE_BIAS_EXPLICIT.store(0, Ordering::Release);
                    if high_end_pc_enabled() {
                        pegasus_gpu::sampler::TextureBiasMode::AutoNyquist
                    } else {
                        pegasus_gpu::sampler::TextureBiasMode::Stock
                    }
                }
            };
            pegasus_gpu::sampler::set_texture_bias(mode);
        }
        SettingTarget::RtDistantFull => {
            pegasus_gpu::rt_distant_shadows::set_requested(value.is_some_and(|v| v >= 0.5));
        }
        SettingTarget::GiProbeLatch => {
            GI_PROBE_LATCH_ENABLED.store(value.is_some_and(|v| v >= 0.5), Ordering::Release);
        }
        SettingTarget::RtaoEnabled => {
            pegasus_gpu::rt_rtao::set_enabled(value.is_some_and(|v| v >= 0.5));
        }
        SettingTarget::RtaoQuality => {
            let q = pegasus_gpu::rt_rtao::RtaoQuality::from_u8(
                value.map_or(1, |v| v.round().clamp(0.0, 2.0) as u8),
            );
            pegasus_gpu::rt_rtao::set_quality(q);
        }
        SettingTarget::SolariusGi => {
            let mode = pegasus_gpu::rt_solarius::SolariusMode::from_u8(
                value.map_or(0, |v| v.round().clamp(0.0, 2.0) as u8),
            );
            pegasus_gpu::rt_solarius::set_mode(mode);
        }
        SettingTarget::HdrToneMapper => {
            let tm = pegasus_gpu::hdr::HdrToneMapper::from_u8(
                value.map_or(0, |v| v.round().clamp(0.0, 2.0) as u8),
            );
            pegasus_gpu::hdr::ask_tonemapper(tm);
        }
    }
}

fn apply_language_selection(value: Option<f64>) {
    const SUPPORTED_LOCALES: &[&str] = &["en", "de", "fr", "pl", "tr", "zh-CN", "zh-TW"];
    let locale = value
        .filter(|&v| v >= 0.0)
        .and_then(|v| SUPPORTED_LOCALES.get(v as usize).copied());
    pegasus_core::i18n::set_language(locale);
}

/// Synchronizes frame generation (`dlssfg::ask`) from `frame_generation_enabled` and `frame_generation`.
pub(super) fn sync_frame_generation(slots: &[SettingSlot]) {
    let enabled = slots
        .iter()
        .find(|slot| slot.spec.target == SettingTarget::FrameGenerationEnabled)
        .and_then(SettingSlot::effective_value)
        .is_some_and(|v| v >= 0.5);
    if !enabled {
        pegasus_gpu::dlssfg::ask(0);
        return;
    }
    let mult = slots
        .iter()
        .find(|slot| slot.spec.target == SettingTarget::FrameGeneration)
        .and_then(SettingSlot::effective_value)
        .unwrap_or(1.0)
        .round()
        .clamp(1.0, 5.0) as u32;
    pegasus_gpu::dlssfg::ask(mult);
}

/// Returns the localized status line for `spec` in the `F1` Settings Menu footer.
pub(super) fn status_of(spec: &SettingDef) -> String {
    match spec.target {
        SettingTarget::Reflex => pegasus_gpu::reflex::status_text(),
        SettingTarget::FrameGenerationEnabled
        | SettingTarget::FrameGeneration
        | SettingTarget::FrameGenerator => pegasus_gpu::dlssfg::status_text(),
        SettingTarget::RenderResolution
        | SettingTarget::Upscaler
        | SettingTarget::UpscalerModel
        | SettingTarget::UpscalerScale => pegasus_gpu::dlss::status_text(),
        SettingTarget::RayReconstruction => pegasus_gpu::dlss::ray_reconstruction_status(),
        SettingTarget::RawReflections => pegasus_gpu::rr::raw_reflections_status(),
        SettingTarget::CsmResolution => match csm_resolution_override() {
            0 => String::from("Stock Series X CSM resolution"),
            res => format!(
                "High-Res CSM active ({res}x{}, OPTI low-res blocked)",
                res * 4
            ),
        },
        SettingTarget::CsmCascadeLambda => match csm_cascade_lambda_override() {
            None => String::from("Stock PSSM cascade split"),
            Some(lam) => format!("PSSM lambda {lam:.2} active (tighter near C0)"),
        },
        SettingTarget::DlssNr
        | SettingTarget::DlssNrPreset
        | SettingTarget::DlssNrScale
        | SettingTarget::DlssNrStyle
        | SettingTarget::DlssNrIntensity => pegasus_gpu::dlssnr::status_text(),
        SettingTarget::Sharpening => pegasus_gpu::sharpen::status_text(),
        SettingTarget::Exposure => pegasus_gpu::planes::exposure_status(),
        SettingTarget::TextureDetail => pegasus_gpu::cardmem::mip_drop_status(),
        SettingTarget::RayTracing => pegasus_gpu::rt_control::user_status_text(),
        SettingTarget::HighVramResident => pegasus_gpu::resident::status_text(),
        SettingTarget::FgRtWater => pegasus_gpu::omnissiah_rt_plugins::water_status_text(),
        SettingTarget::FgRtLights => pegasus_gpu::omnissiah_rt_plugins::lights_status_text(),
        SettingTarget::Timecycle(dial) => crate::timecycle::status_text(dial),
        SettingTarget::UpscalerMipScale => {
            if upscaler_mip_scale_enabled() {
                String::from("Active: scales streamed mip distance up to 2.0x while upscaling")
            } else {
                String::from("Stock Series X mip streaming scale")
            }
        }
        SettingTarget::FastDriveMipPopIn => {
            if fast_drive_mip_popin_enabled() {
                String::from("Active: 28 m/s fast-driving mip freeze bypassed")
            } else {
                String::from("Stock 28 m/s vehicle mip-freeze gate")
            }
        }
        SettingTarget::PostFxVignette => {
            if postfx_vignette_enabled() {
                String::from("Console stock vignette active")
            } else {
                String::from("CPU vignette pass suppressed live")
            }
        }
        SettingTarget::PostFxDarkEdges => {
            if postfx_dark_edges_enabled() {
                String::from("Console stock screen dark edges active")
            } else {
                String::from("Screen dark edges suppressed live")
            }
        }
        SettingTarget::PostFxLensFlare => {
            if postfx_lens_flare_enabled() {
                String::from("Console stock lens flares active")
            } else {
                String::from("Lens flare pass suppressed live")
            }
        }
        SettingTarget::PostFxHeatHaze => {
            if postfx_heat_haze_enabled() {
                String::from("Console stock heat haze active")
            } else {
                String::from("Heat haze suppressed live")
            }
        }
        SettingTarget::CutsceneBlackBars => {
            if cutscene_black_bars_enabled() {
                String::from("Console stock cutscene letterbox bars active")
            } else {
                String::from("Cutscene letterbox bars hidden live")
            }
        }
        SettingTarget::HighEndPcPreset => {
            if high_end_pc_enabled() {
                String::from(
                    "Active: 4x LOD, 40/frame tex upgrades, 8 HD vehicles, Ultra tex distances, 16x Aniso, Nyquist bias",
                )
            } else {
                String::from("Off (pure console profile defaults untouched)")
            }
        }
        SettingTarget::Aniso16 => {
            if pegasus_gpu::sampler::aniso_16_enabled() {
                String::from(
                    "Active: 16x anisotropic filtering forced live on linear/aniso samplers",
                )
            } else {
                String::from("Stock console sampler anisotropy")
            }
        }
        SettingTarget::TextureBias => match pegasus_gpu::sampler::texture_bias_mode() {
            pegasus_gpu::sampler::TextureBiasMode::Stock => {
                String::from("Stock console sampler mip LOD bias")
            }
            pegasus_gpu::sampler::TextureBiasMode::AutoNyquist => {
                format!(
                    "Auto Nyquist active ({:+.2} EV live mip bias)",
                    pegasus_gpu::sampler::effective_mip_bias()
                )
            }
            pegasus_gpu::sampler::TextureBiasMode::Manual(ev) => {
                format!("Manual live mip bias active ({ev:+.2} EV)")
            }
        },
        SettingTarget::RtDistantFull => pegasus_gpu::rt_distant_shadows::status_text(),
        SettingTarget::GiProbeLatch => {
            if gi_probe_latch_enabled() {
                String::from("Armed: latches GI Ultra probe spacing steady against dynamic drift")
            } else {
                String::from("Stock console GI probe spacing behavior")
            }
        }
        SettingTarget::RtaoEnabled | SettingTarget::RtaoQuality => {
            pegasus_gpu::rt_rtao::status_text()
        }
        SettingTarget::SolariusGi => pegasus_gpu::rt_solarius::status_text(),
        SettingTarget::Hdr10
        | SettingTarget::HdrPaperWhite
        | SettingTarget::HdrPeakNits
        | SettingTarget::HdrToneMapper => pegasus_gpu::hdr::status_text(),
        SettingTarget::VisualSentinel => pegasus_gpu::sentinel::status_text(),
        SettingTarget::InquisitorMode => inquisitor_mode_status_text(),
        SettingTarget::InquisitorPause => {
            if pegasus_core::inquisitor::is_pause_enabled() {
                format!(
                    "Armed (1-frame GPU autopsy, <=2.5s ceiling, {} left)",
                    pegasus_core::inquisitor::autopsy_pauses_remaining()
                )
            } else {
                String::from("Off")
            }
        }
        SettingTarget::InquisitorSensitivity => match pegasus_core::inquisitor::sensitivity() {
            pegasus_core::inquisitor::InquisitorSensitivity::Strict => {
                String::from("Strict: max(25 ms, 2.0x median)")
            }
            pegasus_core::inquisitor::InquisitorSensitivity::Standard => {
                String::from("Standard: max(35 ms, 2.5x median)")
            }
            pegasus_core::inquisitor::InquisitorSensitivity::Relaxed => {
                String::from("Relaxed: max(60 ms, 3.0x median)")
            }
        },
        SettingTarget::FrameWarp
        | SettingTarget::WarpBackend
        | SettingTarget::WarpDrawAhead
        | SettingTarget::WarpInputDelay
        | SettingTarget::WarpSensitivity => pegasus_gpu::latewarp::status_text(),
        SettingTarget::ConsoleProfile
        | SettingTarget::GameplayViewWidth
        | SettingTarget::HudSafeframe
        | SettingTarget::Language
        | SettingTarget::PerfOverlay
        | SettingTarget::OverlayStyle
        | SettingTarget::MenuTransparency
        | SettingTarget::HudTransparency
        | SettingTarget::Field { .. }
        | SettingTarget::OutputSize { .. } => String::new(),
    }
}

const CHOICE_I18N_SUFFIXES: &[(&str, &str)] = &[
    ("xess", "xess"),
    ("off", "off"),
    ("on", "on"),
    ("low", "low"),
    ("simple", "simple"),
    ("medium", "medium"),
    ("extended", "extended"),
    ("high", "high"),
    ("ultra", "ultra"),
    ("extreme", "extreme"),
    ("quarter", "quarter"),
    ("half", "half"),
    ("native", "native_dlaa"),
    ("quality", "quality"),
    ("balanced", "balanced"),
    ("performance", "performance"),
    ("ultra performance", "ultra_performance"),
    ("unlocked", "unlocked"),
    ("boost", "boost"),
    ("full", "full"),
    ("1 level down", "1_level_down"),
    ("2 levels down", "2_levels_down"),
    ("auto", "auto"),
    ("cnn", "cnn"),
    ("console_default", "console_default"),
    ("smooth", "smooth"),
    ("transformer", "transformer"),
];

fn lookup_choice_i18n_key(target: SettingTarget, token: &str) -> Option<String> {
    let contextual = match (target, token) {
        (SettingTarget::DlssNrPreset, "fast") => Some("nr_fast"),
        (SettingTarget::DlssNrPreset, "quality") => Some("nr_quality"),
        (SettingTarget::DlssNrStyle, "natural") => Some("nr_natural"),
        (SettingTarget::DlssNrStyle, "cinematic") => Some("nr_cinematic"),
        (SettingTarget::DlssNrStyle, "vivid") => Some("nr_vivid"),
        (SettingTarget::HudSafeframe, "centered") => Some("hud_centered"),
        (SettingTarget::HudSafeframe, "full_width") => Some("hud_full_width"),
        _ => None,
    };
    let suffix = contextual.or_else(|| {
        CHOICE_I18N_SUFFIXES
            .iter()
            .find_map(|&(raw, suf)| (raw == token).then_some(suf))
    })?;
    Some(format!("menu.choice.{suffix}"))
}

pub(super) fn display_choice(target: SettingTarget, text: &str) -> String {
    match target {
        SettingTarget::MenuTransparency | SettingTarget::HudTransparency => format!("{text}%"),
        SettingTarget::Language => {
            String::from(pegasus_core::i18n::language_name(text).unwrap_or(text))
        }
        SettingTarget::RenderResolution if text == "auto" => {
            String::from(pegasus_core::i18n::text("menu.choice.auto_upscaler"))
        }
        SettingTarget::ConsoleProfile => match text {
            "series-x" => String::from(pegasus_core::i18n::text("menu.choice.series_x")),
            "ps5-pro" => String::from(pegasus_core::i18n::text("menu.choice.ps5_pro")),
            "series-s" => String::from(pegasus_core::i18n::text("menu.choice.series_s")),
            _ => String::from(text),
        },
        SettingTarget::WarpBackend => match text {
            "auto" => String::from("Auto"),
            "native" => String::from("Native (All GPUs)"),
            "nvidia" => String::from("NVIDIA LateWarp"),
            _ => String::from(text),
        },
        SettingTarget::InquisitorSensitivity => match text {
            "strict" => String::from("Strict"),
            "standard" => String::from("Standard"),
            "relaxed" => String::from("Relaxed"),
            _ => String::from(text),
        },
        SettingTarget::TextureBias => match text {
            "stock" => String::from("Stock"),
            "auto" => String::from("Auto (Nyquist)"),
            _ => String::from(text),
        },
        SettingTarget::RtaoQuality => match text {
            "performance" => String::from("Performance (1 rpp)"),
            "balanced" => String::from("Balanced (2 rpp)"),
            "quality" => String::from("Quality (4 rpp)"),
            _ => String::from(text),
        },
        SettingTarget::SolariusGi => match text {
            "off" => String::from("Off"),
            "high" => String::from("High (2-Bounce)"),
            "overdrive" => String::from("Overdrive (4-Bounce)"),
            _ => String::from(text),
        },
        SettingTarget::HdrToneMapper => match text {
            "game" => String::from("Game (Stock)"),
            "neutral" => String::from("Neutral (PBR)"),
            "filmic" => String::from("Filmic (ACES)"),
            _ => String::from(text),
        },
        _ if text.eq_ignore_ascii_case("dlss") => String::from("DLSS"),
        _ if text.eq_ignore_ascii_case("fsr") => String::from("FSR"),
        _ => match lookup_choice_i18n_key(target, text) {
            Some(i18n_key) => String::from(pegasus_core::i18n::text(&i18n_key)),
            None => String::from(text),
        },
    }
}

/// Reads `console_profile` from `settings.ini` prior to full settings load.
pub fn console_profile_from_file(path: &Path) -> Option<Console> {
    let raw = std::fs::read_to_string(path).ok()?;
    let doc = file::IniDoc::from_str(&raw);
    let mut picked = None;
    for pair in doc.pairs() {
        if pair.name == "console_profile" {
            let trimmed = pair.val.trim();
            if trimmed.eq_ignore_ascii_case("default") {
                picked = None;
            } else if let Some(profile) = Console::from_profile_id(trimmed) {
                picked = Some(profile);
            }
        }
    }
    picked
}

/// Reads `ray_tracing` from `settings.ini` prior to full settings load.
/// Returns `true` only when explicitly set to `off`/`0`/`false`/`no`.
pub fn ray_tracing_disabled_from_file(path: &Path) -> bool {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return false;
    };
    let doc = file::IniDoc::from_str(&raw);
    let mut disabled = false;
    for pair in doc.pairs() {
        if pair.name == "ray_tracing" {
            let trimmed = pair.val.trim();
            if trimmed.eq_ignore_ascii_case("default") {
                disabled = false;
            } else if let Some(val) = parse_bool_word(trimmed) {
                disabled = val < 0.5;
            }
        }
    }
    disabled
}

/// Applies the `ray_tracing` boot preference from `settings.ini` to `pegasus-gpu`
/// before any DXR/BVH initialization runs.
pub fn apply_boot_ray_tracing(path: &Path) {
    pegasus_gpu::rt_control::set_user_disabled(ray_tracing_disabled_from_file(path));
}

/// `PEGASUS_*` user-setting override variables stripped by [`save_and_restart`] so
/// the relaunched instance honors the saved `settings.ini` while preserving structural
/// directories (`PEGASUS_DATA_DIR`, `PEGASUS_CACHE_DIR`, `PEGASUS_GAME_DIR`, etc.).
pub const RESTART_STRIPPED_ENV_VARS: &[&str] = &[
    "PEGASUS_RESOLUTION",
    "PEGASUS_SCENE_RESOLUTION",
    "PEGASUS_RENDER_RESOLUTION",
    "PEGASUS_FRAME_RATE",
    "PEGASUS_DESIRED_FPS",
    "PEGASUS_UPSCALER",
    "PEGASUS_UPSCALER_MODEL",
    "PEGASUS_UPSCALER_SCALE",
    "PEGASUS_RAY_RECONSTRUCTION",
    "PEGASUS_RAW_REFL",
    "PEGASUS_CSM_RESOLUTION",
    "PEGASUS_CSM_CASCADE_LAMBDA",
    "PEGASUS_DLSS_NR",
    "PEGASUS_DLSS_NR_PRESET",
    "PEGASUS_DLSS_NR_SCALE",
    "PEGASUS_DLSS_NR_STYLE",
    "PEGASUS_DLSS_NR_INTENSITY",
    "PEGASUS_DLSS_NR_LOCAL_TONE",
    "PEGASUS_DLSS_NR_LOCAL_STRUCTURE",
    "PEGASUS_DLSS_NR_SKIN_STRUCTURE",
    "PEGASUS_DLSS_NR_AUTO_MASK",
    "PEGASUS_DLSS_NR_MIN_DRAWS",
    "PEGASUS_FULL_RT",
    "PEGASUS_RAY_TRACING",
    "PEGASUS_DISABLE_RT",
    "PEGASUS_FRAME_GENERATION",
    "PEGASUS_FRAME_GENERATOR",
    "PEGASUS_CONSOLE_PROFILE",
    "PEGASUS_SERIES_S",
    "PEGASUS_CONSOLE",
    "PEGASUS_LANGUAGE",
    "PEGASUS_PERF_OVERLAY",
    "PEGASUS_OVERLAY_STYLE",
    "PEGASUS_SENTINEL",
    "PEGASUS_INQUISITOR",
    "PEGASUS_INQUISITOR_PAUSE",
    "PEGASUS_INQUISITOR_SENSITIVITY",
    "PEGASUS_TEXTURE_DETAIL",
    "PEGASUS_HIGH_VRAM_RESIDENT",
    "PEGASUS_FG_RT_WATER",
    "PEGASUS_FG_RT_LIGHTS",
    "PEGASUS_SHARPENING",
    "PEGASUS_EXPOSURE",
    "PEGASUS_HDR",
    "PEGASUS_HDR_PAPER_WHITE",
    "PEGASUS_HDR_MAX_NITS",
    "PEGASUS_REFLEX",
    "PEGASUS_ASYNC_COMPUTE",
    "PEGASUS_DLSS_PRESET",
    "PEGASUS_START_MENU",
    "PEGASUS_CONTROLS",
    "PEGASUS_MOUSE_CAMERA",
    "PEGASUS_MAP_MOUSE",
    "PEGASUS_PROMPTS",
    "PEGASUS_MOUSE_SENS",
    "PEGASUS_ADS_SENS",
    "PEGASUS_MOUSE_INVERT_Y",
    "PEGASUS_WHEEL_SCROLL_INVERT",
    "PEGASUS_KEYBOARD_DRIVING",
    "PEGASUS_VEHICLE_AUTO_CENTER",
    "PEGASUS_LMB_MELEE",
    "PEGASUS_WALK_KEY",
    "PEGASUS_MAP_KEY",
    "PEGASUS_TC_FILM_GRAIN",
    "PEGASUS_TC_CHROMATIC_ABERRATION",
    "PEGASUS_TC_VIGNETTE",
    "PEGASUS_TC_RT_REFLECTION_ROUGHNESS",
    "PEGASUS_TC_GI_PROBE_BOUNCE",
    "PEGASUS_TC_CRYSTAL_WATER",
    "PEGASUS_TC_SMOOTH_SLOD_FADE",
    "PEGASUS_TC_RT_BVH_DISTANCE",
    "PEGASUS_FRAME_WARP",
    "PEGASUS_WARP_BACKEND",
    "PEGASUS_WARP_DRAW_AHEAD",
    "PEGASUS_WARP_INPUT_DELAY_MS",
    "PEGASUS_WARP_SENSITIVITY",
    "PEGASUS_UPSCALER_MIP_SCALE",
    "PEGASUS_FAST_DRIVE_MIP_POPIN",
    "PEGASUS_POSTFX_VIGNETTE",
    "PEGASUS_POSTFX_DARK_EDGES",
    "PEGASUS_POSTFX_LENS_FLARE",
    "PEGASUS_POSTFX_HEAT_HAZE",
    "PEGASUS_CUTSCENE_BLACK_BARS",
    "PEGASUS_HIGH_END_PC",
    "PEGASUS_ANISO_16",
    "PEGASUS_TEXTURE_BIAS",
    "PEGASUS_RT_DISTANT_FULL",
    "PEGASUS_GI_PROBE_LATCH",
    "PEGASUS_RTAO",
    "PEGASUS_RTAO_QUALITY",
    "PEGASUS_SOLARIUS_GI",
    "PEGASUS_HDR_TONEMAPPER",
];

/// Filters CLI arguments for [`save_and_restart`], stripping `--console` / `--lang`
/// flags (before `--`) so saved `console_profile` and `language` take effect cleanly.
pub fn filter_restart_args<I: IntoIterator<Item = OsString>>(args: I) -> Vec<OsString> {
    let mut filtered = Vec::new();
    let mut iter = args.into_iter();
    let mut passthrough = false;
    while let Some(arg) = iter.next() {
        if passthrough {
            filtered.push(arg);
            continue;
        }
        let text = arg.to_string_lossy();
        if text == "--" {
            passthrough = true;
            filtered.push(arg);
            continue;
        }
        if text == "--console" || text == "--lang" {
            let _ = iter.next();
            continue;
        }
        if text.starts_with("--console=") || text.starts_with("--lang=") {
            continue;
        }
        filtered.push(arg);
    }
    filtered
}

fn restart_snapshot(rt: &SettingsRuntime) -> (PathBuf, String) {
    (rt.path.clone(), rt.doc.to_ini_string())
}

fn build_restart_command(exe: &Path, args: &[OsString]) -> Command {
    let mut command = Command::new(exe);
    command.args(args);
    for var in RESTART_STRIPPED_ENV_VARS {
        command.env_remove(var);
    }
    command
}

#[cfg(not(test))]
fn trigger_restart_shutdown(exe: PathBuf, args: Vec<OsString>) {
    crate::modules::lifecycle::end_title(
        "settings restart",
        Box::new(move || {
            let mut command = build_restart_command(&exe, &args);
            crate::modules::lifecycle::pass_relaunch_handle(&mut command);
            match command.spawn() {
                Ok(child) => println!(
                    "settings       Save & Restart: spawned replacement PID {} ({})",
                    child.id(),
                    exe.display()
                ),
                Err(err) => {
                    eprintln!(
                        "settings       Save & Restart: failed to spawn {}: {err}",
                        exe.display()
                    );
                    tracing::warn!(%err, "settings: Save & Restart failed to spawn replacement");
                }
            }
            use std::io::Write;
            let _ = std::io::stdout().flush();
            let _ = std::io::stderr().flush();
        }),
    );
}

#[cfg(test)]
pub(super) static LAST_RESTART_CAPTURE: Mutex<Option<(PathBuf, Vec<OsString>)>> = Mutex::new(None);

#[cfg(test)]
fn trigger_restart_shutdown(exe: PathBuf, args: Vec<OsString>) {
    assert!(
        RUNTIME_STATE.try_lock().is_ok(),
        "RUNTIME_STATE mutex must not be locked during restart shutdown"
    );
    let _cmd = build_restart_command(&exe, &args);
    *LAST_RESTART_CAPTURE
        .lock()
        .unwrap_or_else(|err| err.into_inner()) = Some((exe, args));
}

/// Flushes `settings.ini` to disk, releases overlays/cursor, and hands off
/// replacement launch + termination to [`crate::modules::lifecycle::end_title`].
///
/// Must never be called while [`RUNTIME_STATE`] is locked.
pub(super) fn save_and_restart_unlocked(snapshot: Option<(PathBuf, String)>) -> Result<(), String> {
    #[cfg(test)]
    assert!(
        RUNTIME_STATE.try_lock().is_ok(),
        "RUNTIME_STATE mutex must not be locked when save_and_restart_unlocked runs"
    );

    if let Some((path, content)) = snapshot {
        write_ini_atomic(&path, &content)
            .map_err(|err| format!("failed to write {}: {err}", path.display()))?;
        println!("settings       Save & Restart: flushed {}", path.display());
    }

    let exe = std::env::current_exe().map_err(|err| format!("current_exe failed: {err}"))?;
    let args = filter_restart_args(std::env::args_os().skip(1));

    crate::modules::gameinput::mouse::release_cursor();
    pegasus_gpu::overlay::hide_all();
    menu::clear_overlay_flags();

    trigger_restart_shutdown(exe, args);
    Ok(())
}

/// Flushes `settings.ini`, spawns a clean replacement without user override env
/// vars, and exits cleanly via [`crate::modules::lifecycle::end_title`].
pub fn save_and_restart() -> Result<(), String> {
    let snapshot = {
        let guard = lock_runtime();
        guard.as_ref().map(restart_snapshot)
    };
    save_and_restart_unlocked(snapshot)
}

/// Atomically writes `content` to `dest` via a sibling `.ini.new` staging file.
pub(super) fn write_ini_atomic(dest: &Path, content: &str) -> std::io::Result<()> {
    let staging = dest.with_extension("ini.new");
    std::fs::write(&staging, content)?;
    std::fs::rename(&staging, dest)
}

impl SettingsRuntime {
    fn startup_choice(&self, target: SettingTarget) -> Option<u32> {
        let slot = self.slots.iter().find(|slot| slot.spec.target == target)?;
        Some(slot.spec.choices.get(slot.active?)?.value as u32)
    }

    fn extended_output_selected(&self, next_start: bool) -> bool {
        self.slots
            .iter()
            .find(|slot| matches!(slot.spec.target, SettingTarget::OutputSize { .. }))
            .and_then(|slot| {
                let val = if next_start {
                    slot.saved
                        .and_then(|i| slot.spec.choices.get(i))
                        .map(|c| c.value)
                        .or(slot.auto_default)
                } else {
                    slot.effective_value().or(slot.auto_default)
                };
                val.map(unpack_dims)
            })
            .is_some_and(|(w, h)| is_extended_output_size(w, h))
    }
}

/// Startup gameplay view width as a percentage of the authored width.
pub fn gameplay_view_width_percent() -> u32 {
    lock_runtime()
        .as_ref()
        .and_then(|rt| rt.startup_choice(SettingTarget::GameplayViewWidth))
        .unwrap_or(100)
}

/// Startup HUD placement: `0` native, `1` centered 16:9, `2` full width.
pub fn hud_safeframe() -> u32 {
    lock_runtime()
        .as_ref()
        .filter(|rt| rt.extended_output_selected(false))
        .and_then(|rt| rt.startup_choice(SettingTarget::HudSafeframe))
        .unwrap_or(0)
}

/// Active startup output resolution from `PEGASUS_RESOLUTION`, `settings.ini`,
/// or Native Monitor Auto-Match (when `resolution = default`).
pub fn requested_resolution() -> Option<(u32, u32)> {
    let guard = lock_runtime();
    let rt = guard.as_ref()?;
    rt.slots.iter().find_map(|entry| {
        matches!(entry.spec.target, SettingTarget::OutputSize { .. })
            .then(|| {
                let explicit = if entry.env_title_default {
                    ExplicitOutputSize::TitleDefault
                } else if let Some(val) = entry.effective_value() {
                    let (w, h) = unpack_dims(val);
                    ExplicitOutputSize::Fixed(w, h)
                } else if entry.explicit_title_default {
                    ExplicitOutputSize::TitleDefault
                } else {
                    ExplicitOutputSize::Default
                };
                resolve_default_output_size(explicit, entry.auto_monitor_dims)
            })
            .flatten()
    })
}

fn read_or_seed_ini(ini_path: &Path) -> String {
    match std::fs::read_to_string(ini_path) {
        Ok(content) => content,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let template = file::generate_default_ini();
            match write_ini_atomic(ini_path, &template) {
                Ok(()) => println!("settings       created default {}", ini_path.display()),
                Err(write_err) => tracing::warn!(
                    path = %ini_path.display(),
                    error = %write_err,
                    "unable to create default settings.ini; using in-memory defaults"
                ),
            }
            template
        }
        Err(err) => {
            tracing::warn!(
                path = %ini_path.display(),
                error = %err,
                "unable to read settings.ini; using defaults"
            );
            String::new()
        }
    }
}

fn populate_slots_from_ini(
    ini_path: &Path,
    doc: &file::IniDoc,
    slots: &mut [SettingSlot],
) -> (bool, Option<bool>) {
    for bad_line in doc.invalid_lines() {
        tracing::warn!(
            path = %ini_path.display(),
            line = bad_line,
            "ignoring malformed line in settings.ini"
        );
    }

    let mut explicit_fg_toggle = false;
    let mut legacy_fg_implied: Option<bool> = None;

    for pair in doc.pairs() {
        if pair.name == "frame_generation_enabled" {
            explicit_fg_toggle = true;
        }
        let Some(slot) = slots.iter_mut().find(|item| item.spec.key == pair.name) else {
            if is_legacy_ignored_key(pair.name) {
                tracing::debug!(
                    path = %ini_path.display(),
                    line = pair.line_no,
                    key = pair.name,
                    "ignoring retired zero-backing settings.ini key"
                );
            } else {
                tracing::warn!(
                    path = %ini_path.display(),
                    line = pair.line_no,
                    key = pair.name,
                    "ignoring unknown settings.ini key"
                );
            }
            continue;
        };
        if slot.spec.key == "frame_generation"
            && (pair.val.trim() == "0" || pair.val.trim().eq_ignore_ascii_case("off"))
        {
            slot.saved = None;
            legacy_fg_implied = Some(false);
            continue;
        }
        if matches!(slot.spec.target, SettingTarget::OutputSize { .. })
            && pair.val.trim().eq_ignore_ascii_case("title")
        {
            slot.saved = None;
            slot.explicit_title_default = true;
            continue;
        }
        match parse_setting_value(slot.spec, pair.val) {
            Some(pick) => {
                slot.saved = pick;
                if matches!(slot.spec.target, SettingTarget::OutputSize { .. }) {
                    slot.explicit_title_default = false;
                }
                if slot.spec.key == "frame_generation" && pick.is_some() {
                    legacy_fg_implied = Some(true);
                }
            }
            None => {
                if matches!(
                    slot.spec.target,
                    SettingTarget::GameplayViewWidth | SettingTarget::HudSafeframe
                ) {
                    slot.saved = None;
                }
                tracing::warn!(
                    path = %ini_path.display(),
                    line = pair.line_no,
                    key = pair.name,
                    value = pair.val,
                    allowed = %file::describe_choices(slot.spec),
                    "ignoring invalid settings.ini value"
                );
            }
        }
    }
    (explicit_fg_toggle, legacy_fg_implied)
}

fn reconcile_frame_gen_overrides(
    slots: &mut [SettingSlot],
    explicit_fg_toggle: bool,
    legacy_fg_implied: Option<bool>,
) {
    if !explicit_fg_toggle
        && legacy_fg_implied == Some(true)
        && let Some(toggle_slot) = slots
            .iter_mut()
            .find(|s| s.spec.target == SettingTarget::FrameGenerationEnabled)
    {
        toggle_slot.saved = Some(1);
    }

    let fg_env = slots
        .iter()
        .position(|s| s.spec.target == SettingTarget::FrameGeneration)
        .and_then(|idx| slots[idx].env_override.clone().map(|pair| (idx, pair)));
    let Some((fg_idx, (raw_env, numeric))) = fg_env else {
        return;
    };
    if numeric < 0.5 {
        slots[fg_idx].env_override = None;
        if let Some(toggle_slot) = slots
            .iter_mut()
            .find(|s| s.spec.target == SettingTarget::FrameGenerationEnabled)
        {
            toggle_slot.env_override = Some((raw_env, 0.0));
        }
    } else if let Some(toggle_slot) = slots
        .iter_mut()
        .find(|s| s.spec.target == SettingTarget::FrameGenerationEnabled)
    {
        toggle_slot.env_override = Some((String::from("on"), 1.0));
    }
}

#[cfg(test)]
fn activate_initial_slots(slots: &mut [SettingSlot], console: Console) {
    activate_initial_slots_with_monitor(slots, console, None);
}

fn activate_initial_slots_with_monitor(
    slots: &mut [SettingSlot],
    console: Console,
    monitor_dims: Option<(u32, u32)>,
) {
    let mut deferred_inquisitor_mode: Option<Option<f64>> = None;
    ANISO_16_EXPLICIT.store(0, Ordering::Release);
    TEXTURE_BIAS_EXPLICIT.store(0, Ordering::Release);
    HIGH_END_PC_ENABLED.store(false, Ordering::Release);
    for entry in slots.iter_mut() {
        entry.active = if entry.env_title_default {
            None
        } else {
            entry
                .env_override
                .as_ref()
                .and_then(|(_, val)| entry.choice_for_value(*val))
                .or(entry.saved)
        };
        if matches!(entry.spec.target, SettingTarget::OutputSize { .. }) {
            let explicit = if entry.env_title_default || entry.explicit_title_default {
                ExplicitOutputSize::TitleDefault
            } else {
                ExplicitOutputSize::Default
            };
            let resolved = resolve_default_output_size(explicit, monitor_dims);
            entry.auto_default = resolved.map(|(w, h)| pack_dims(w, h));
            entry.auto_monitor_dims = resolved.and(monitor_dims);
        }
        if entry.spec.target == SettingTarget::ConsoleProfile {
            let current = console.numeric_value();
            entry.active = entry.choice_for_value(current);
            if entry
                .env_override
                .as_ref()
                .is_some_and(|(_, val)| *val != current)
            {
                entry.env_override = None;
            }
        }
        if entry.spec.key == "frame_rate" {
            let eff = entry.effective_value();
            pegasus_gpu::frame::set_uncapped(eff.is_some_and(|v| v == 0.0));
            if let Some(rate) = eff {
                pegasus_gpu::frame::set_target_fps(rate as u32);
            }
        }
        let env_locks_overlay = (entry.spec.target == SettingTarget::PerfOverlay
            && pegasus_core::env::is_set("PEGASUS_PERF_OVERLAY"))
            || (entry.spec.target == SettingTarget::OverlayStyle
                && pegasus_core::env::is_set("PEGASUS_OVERLAY_STYLE"));
        let should_push = !env_locks_overlay
            && (entry.spec.target != SettingTarget::Language || entry.effective_value().is_some());
        if should_push {
            if entry.spec.target == SettingTarget::InquisitorMode {
                deferred_inquisitor_mode = Some(entry.effective_value());
            } else {
                apply_layer_target(entry.spec.target, entry.effective_value());
            }
        }
    }
    if let Some(val) = deferred_inquisitor_mode {
        apply_layer_target(SettingTarget::InquisitorMode, val);
    }
    update_profile_defaults(slots, console);
    sync_frame_generation(slots);
}

fn apply_inquisitor_mode(on: bool) {
    pegasus_gpu::sentinel::set_inquisitor_auto_arm(on);
    let captures_dir = pegasus_gpu::diag_snapshot::captures_root();
    if on {
        pegasus_gpu::inquisitor_bridge::install_autopsy_callback();
        let (_, overrides) = capture_sentinel_env();
        pegasus_gpu::inquisitor_bridge::refresh_environment_context(Some(overrides));
    }
    pegasus_core::inquisitor::set_enabled(on, Some(captures_dir));
}

fn inquisitor_mode_status_text() -> String {
    let snap = pegasus_core::inquisitor::status_snapshot();
    if !snap.armed {
        return String::from("Off (0 ms / 0 B overhead)");
    }
    if snap.paused {
        return String::from("AUTOPSY PAUSE");
    }
    if snap.incident_count == 0 {
        format!("Armed ({}) · 0 hits", snap.sensitivity.as_str())
    } else {
        format!(
            "Armed ({}) · {} hits ({} unique)",
            snap.sensitivity.as_str(),
            snap.incident_count,
            snap.unique_culprits
        )
    }
}

fn print_startup_summary(ini_path: &Path, slots: &[SettingSlot]) {
    let configured: Vec<String> = slots
        .iter()
        .filter(|s| s.saved.is_some())
        .map(|s| format!("{}={}", s.spec.key, s.log_label(s.saved)))
        .collect();
    let overrides: Vec<String> = slots
        .iter()
        .filter_map(|s| {
            s.env_override.as_ref().map(|(raw, _)| {
                format!("{}={raw} ({})", s.spec.key, s.spec.env.unwrap_or_default())
            })
        })
        .collect();

    let cfg_desc = if configured.is_empty() {
        String::from("all options at default")
    } else {
        format!(
            "{}/{} configured: {}",
            configured.len(),
            slots.len(),
            configured.join(", ")
        )
    };
    let env_desc = if overrides.is_empty() {
        String::new()
    } else {
        format!("; env overrides: {}", overrides.join(", "))
    };
    println!(
        "settings       {}: {cfg_desc}{env_desc}",
        ini_path.display()
    );

    for slot in slots
        .iter()
        .filter(|s| matches!(s.spec.target, SettingTarget::OutputSize { .. }))
    {
        if slot.env_title_default {
            println!(
                "resolution     output target for this session: title saved default via {}",
                slot.spec.env.unwrap_or_default()
            );
            continue;
        }
        match (
            &slot.env_override,
            slot.active,
            slot.auto_default,
            slot.auto_monitor_dims,
        ) {
            (Some((_, val)), _, _, _) => println!(
                "resolution     output target for this session: {} via {}",
                slot.format_numeric(*val),
                slot.spec.env.unwrap_or_default()
            ),
            (None, Some(idx), _, _) => println!(
                "resolution     output target for this session: {} via {}",
                slot.spec.choices[idx].text,
                ini_path.display()
            ),
            (None, None, Some(val), Some((mw, mh))) => println!(
                "resolution     auto (match monitor): {} (monitor {mw}x{mh})",
                slot.format_numeric(val)
            ),
            (None, None, _, _) => {
                let origin = if slot.explicit_title_default {
                    "title saved default (explicit)"
                } else {
                    "title saved default"
                };
                println!("resolution     output target for this session: {origin}");
            }
        }
    }
}

/// Loads `settings.ini` from `ini_path` (creating a commented template if absent),
/// merges startup `PEGASUS_*` overrides, applies host-layer settings, and arms the `F1` menu.
pub fn load(ini_path: PathBuf) {
    let raw_text = read_or_seed_ini(&ini_path);
    let doc = file::IniDoc::from_str(&raw_text);
    let mut slots: Vec<SettingSlot> = SETTING_DEFS
        .iter()
        .map(|spec| {
            let (env_override, env_title) = read_env_override_full(spec);
            let mut slot = SettingSlot::new_empty(spec, env_override);
            slot.env_title_default = env_title;
            slot
        })
        .collect();

    let (explicit_fg_toggle, legacy_fg_implied) =
        populate_slots_from_ini(&ini_path, &doc, &mut slots);
    reconcile_frame_gen_overrides(&mut slots, explicit_fg_toggle, legacy_fg_implied);
    let monitor_dims = probe_primary_monitor_dims();
    activate_initial_slots_with_monitor(&mut slots, crate::console::current(), monitor_dims);
    print_startup_summary(&ini_path, &slots);

    let mut runtime = SettingsRuntime {
        path: ini_path,
        doc,
        slots,
        menu: menu::MenuState::default(),
        mgr_hooks: None,
        live_hooks: false,
        sharpen_mirror_addr: None,
        first_apply_seen: false,
    };
    menu::maybe_auto_open(&mut runtime);
    {
        let mut guard = lock_runtime();
        if let Some(old) = guard.as_ref().filter(|old| old.path == runtime.path) {
            runtime.mgr_hooks = old.mgr_hooks;
            runtime.live_hooks = old.live_hooks;
            runtime.sharpen_mirror_addr = old.sharpen_mirror_addr;
            for (slot, prior) in runtime.slots.iter_mut().zip(&old.slots) {
                slot.inherit_snapshot(prior);
            }
        }
        PENDING_PUSH.store(false, Ordering::Release);
        *guard = Some(runtime);
    }
    pegasus_gpu::set_preferred_output_size(requested_resolution());

    #[cfg(windows)]
    {
        let msg_handler = crate::modules::gameinput::mouse::handle_window_message;
        pegasus_gpu::on_presenter_message(Some(msg_handler));
    }
    pegasus_gpu::diag_snapshot::register_hle_provider(capture_hle_diag_state);
    pegasus_gpu::sentinel::register_env_provider(capture_sentinel_env);
}

fn capture_sentinel_env() -> (Vec<(String, f32)>, Vec<(String, String)>) {
    let mut tc = Vec::new();
    for dial in pegasus_game::timecycle::TimecycleDial::ALL {
        if let Some(v) = crate::timecycle::get_dial(dial) {
            tc.push((dial.key().to_owned(), v));
        }
    }
    let overrides = RUNTIME_STATE
        .try_lock()
        .ok()
        .and_then(|guard| {
            guard.as_ref().map(|rt| {
                rt.slots
                    .iter()
                    .filter(|s| s.saved.is_some() || s.env_override.is_some())
                    .map(|s| {
                        let val = if let Some((raw, _)) = &s.env_override {
                            format!("{raw} (env)")
                        } else {
                            s.log_label(s.saved)
                        };
                        (s.spec.key.to_owned(), val)
                    })
                    .collect()
            })
        })
        .unwrap_or_default();
    (tc, overrides)
}

/// Captures a sanitized HLE state snapshot (active `settings.ini` + `controls.ini`
/// values and live Scaleform prompt telemetry, zero personal paths) for `F10` diagnostics.
fn capture_hle_diag_state() -> pegasus_gpu::diag_snapshot::HleStateSnapshot {
    let settings = lock_runtime()
        .as_ref()
        .map(|rt| {
            rt.slots
                .iter()
                .map(|slot| {
                    let val = if let Some(forced) = full_rt_forced_dial(slot.spec.key) {
                        format!("{} (Full RT)", slot.format_numeric(forced))
                    } else if let Some((raw_env, _)) = &slot.env_override {
                        format!("{raw_env} (env)")
                    } else {
                        slot.log_label(slot.active)
                    };
                    (slot.spec.key.to_owned(), val)
                })
                .collect()
        })
        .unwrap_or_default();

    let controls = crate::modules::gameinput::mouse::controls_snapshot();
    let mut timecycle_overrides = Vec::new();
    for dial in pegasus_game::timecycle::TimecycleDial::ALL {
        if let Some(v) = crate::timecycle::get_dial(dial) {
            timecycle_overrides.push((dial.key().to_owned(), v));
        }
    }

    #[cfg(windows)]
    let (
        prompt_preference,
        prompt_context,
        prompt_active_style,
        prompt_active_device,
        prompt_live_refresh,
        prompt_live_swaps,
    ) = {
        use pegasus_game::prompts::{Style, hook};
        let style_label = match hook::active_style() {
            Some(Style::KeyCaps) => "pc_keycaps",
            Some(Style::PlayStation) => "playstation",
            None => "xbox",
        };
        (
            hook::preference().as_str().to_owned(),
            hook::prompt_context().as_str().to_owned(),
            style_label.to_owned(),
            hook::active_device_label().to_owned(),
            hook::live_refresh_active(),
            hook::live_swap_count(),
        )
    };
    #[cfg(not(windows))]
    let (
        prompt_preference,
        prompt_context,
        prompt_active_style,
        prompt_active_device,
        prompt_live_refresh,
        prompt_live_swaps,
    ) = (
        String::from("auto"),
        String::from("on_foot"),
        String::from("xbox"),
        String::from("keyboard_mouse"),
        false,
        0,
    );

    pegasus_gpu::diag_snapshot::HleStateSnapshot {
        settings,
        controls,
        timecycle_overrides,
        prompt_preference,
        prompt_context,
        prompt_active_style,
        prompt_active_device,
        prompt_live_refresh,
        prompt_live_swaps,
    }
}

/// Registers the hooked title settings-manager metadata once patches are placed.
pub fn hooked(mgr: &'static TitleSettingsMgr, live_update: bool) {
    if let Some(rt) = lock_runtime().as_mut() {
        rt.mgr_hooks = Some(mgr);
        rt.live_hooks = live_update;
        menu::refresh_if_open(rt);
    }
    #[cfg(feature = "diagnostics")]
    if live_update {
        diag::install(mgr);
    }
}

/// Registers the verified retail `g_SharpenStrength` (`0x14AB46804`) address so
/// `sharpen_intensity` (`CSettings + 0x2C8`) updates live without a restart.
pub fn set_sharpen_mirror(addr: Option<usize>) {
    if let Some(rt) = lock_runtime().as_mut() {
        rt.sharpen_mirror_addr = addr;
        menu::refresh_if_open(rt);
    }
}

/// Re-renders an already-open `F1` menu after late subsystem initialization.
pub fn refresh_menu() {
    if let Some(rt) = lock_runtime().as_ref() {
        menu::refresh_if_open(rt);
    }
}

/// Low-level title settings-block scalar codec and atomic mirror helpers.
mod block_io {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::{FieldKind, SettingTarget, is_extended_output_size, pack_dims, unpack_dims};

    pub(super) unsafe fn read_scalar(block_ptr: *const u8, offset: usize, kind: FieldKind) -> f64 {
        // SAFETY: Caller guarantees `offset` lies within the `SETTINGS_BLOCK_BYTES` block.
        unsafe {
            let ptr = block_ptr.add(offset);
            match kind {
                FieldKind::Bool => f64::from(ptr.read()),
                FieldKind::U32 => f64::from(ptr.cast::<u32>().read_unaligned()),
                FieldKind::I32 => f64::from(ptr.cast::<i32>().read_unaligned()),
                FieldKind::F32 => f64::from(ptr.cast::<f32>().read_unaligned()),
            }
        }
    }

    pub(super) unsafe fn write_scalar(
        block_ptr: *mut u8,
        offset: usize,
        kind: FieldKind,
        val: f64,
    ) {
        // SAFETY: Caller guarantees `offset` lies within the mutable `SETTINGS_BLOCK_BYTES` block.
        unsafe {
            let ptr = block_ptr.add(offset);
            match kind {
                FieldKind::Bool => ptr.write(u8::from(val != 0.0)),
                FieldKind::U32 => ptr.cast::<u32>().write_unaligned(val as u32),
                FieldKind::I32 => ptr.cast::<i32>().write_unaligned(val as i32),
                FieldKind::F32 => ptr.cast::<f32>().write_unaligned(val as f32),
            }
        }
    }

    pub(super) unsafe fn read_target(block_ptr: *const u8, dest: SettingTarget) -> Option<f64> {
        // SAFETY: Field offsets are validated against the retail title build table.
        unsafe {
            match dest {
                SettingTarget::Field { at, kind } => Some(read_scalar(block_ptr, at, kind)),
                SettingTarget::OutputSize {
                    width_at,
                    height_at,
                } => {
                    let w = read_scalar(block_ptr, width_at, FieldKind::U32) as u32;
                    let h = read_scalar(block_ptr, height_at, FieldKind::U32) as u32;
                    Some(pack_dims(w, h))
                }
                _ => None,
            }
        }
    }

    pub(super) unsafe fn write_target(block_ptr: *mut u8, dest: SettingTarget, val: f64) {
        // SAFETY: Field offsets are validated against the retail title build table.
        unsafe {
            match dest {
                SettingTarget::Field { at, kind } => write_scalar(block_ptr, at, kind, val),
                SettingTarget::OutputSize {
                    width_at,
                    height_at,
                } => {
                    let (w, h) = unpack_dims(val);
                    write_scalar(block_ptr, width_at, FieldKind::U32, f64::from(w));
                    write_scalar(block_ptr, height_at, FieldKind::U32, f64::from(h));
                    let (separate, ui_w, ui_h) = if is_extended_output_size(w, h) {
                        (0.0, w, h)
                    } else if (w, h) != (3840, 2160) {
                        (1.0, 3840, 2160)
                    } else {
                        return;
                    };
                    write_scalar(block_ptr, 0x638, FieldKind::Bool, separate);
                    write_scalar(block_ptr, 0x63C, FieldKind::U32, f64::from(ui_w));
                    write_scalar(block_ptr, 0x640, FieldKind::U32, f64::from(ui_h));
                }
                _ => {}
            }
        }
    }

    /// Atomically mirrors `sharpen_intensity` into the verified retail `g_SharpenStrength` global.
    pub(super) unsafe fn write_sharpen_mirror(addr: usize, val: f64) {
        let bits = (val as f32).to_bits();
        // SAFETY: Caller supplies verified 4-byte-aligned BSS address (`0x14AB46804`).
        let cell = unsafe { AtomicU32::from_ptr(addr as *mut u32) };
        cell.store(bits, Ordering::Release);
    }
}

/// Synchronizes CSM far-cascade stagger and invalidates cached cascades when any
/// shadow dial changes after initial boot apply.
fn sync_shadow_stagger(slots: &[SettingSlot], block_ptr: *const u8, is_boot_apply: bool) {
    use std::sync::atomic::AtomicU64;
    static LAST_SHADOW_SIG: AtomicU64 = AtomicU64::new(0);

    let mut rt_dir_on = false;
    let mut sig = 0x517c_c1b7_2722_0a95_u64;
    for slot in slots {
        if matches!(
            slot.spec.key,
            "rt_directional_shadows"
                | "directional_shadow_quality"
                | "shadow_alpha_shadow_quality"
                | "shadow_grass_shadows"
                | "directional_screen_space_shadow_quality"
                | "world_height_shadow_quality"
        ) {
            // SAFETY: `block_ptr` is a valid live settings block inside `applying`.
            if let Some(val) = unsafe { block_io::read_target(block_ptr, slot.spec.target) } {
                if slot.spec.key == "rt_directional_shadows" {
                    rt_dir_on = val >= 0.5;
                }
                sig = sig.rotate_left(13) ^ val.to_bits();
            }
        }
    }
    pegasus_gpu::csm_stagger::set_rt_directional_shadows(rt_dir_on);
    let prev_sig = LAST_SHADOW_SIG.swap(sig, Ordering::AcqRel);
    if !is_boot_apply && prev_sig != 0 && prev_sig != sig {
        pegasus_gpu::csm_stagger::invalidate();
    }
}

#[cfg(feature = "diagnostics")]
mod diag {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    use pegasus_game::hooks::SettingsManager as TitleSettingsMgr;

    struct LiveUpdateCounters {
        updates: AtomicU64,
        polls: AtomicU64,
        busy_pending: AtomicU64,
        busy_restart: AtomicU64,
        edits_waiting: AtomicU64,
        deferred: AtomicU64,
        pushes: AtomicU64,
        push_noops: AtomicU64,
    }

    impl LiveUpdateCounters {
        const fn new() -> Self {
            Self {
                updates: AtomicU64::new(0),
                polls: AtomicU64::new(0),
                busy_pending: AtomicU64::new(0),
                busy_restart: AtomicU64::new(0),
                edits_waiting: AtomicU64::new(0),
                deferred: AtomicU64::new(0),
                pushes: AtomicU64::new(0),
                push_noops: AtomicU64::new(0),
            }
        }
    }

    static MGR_META: OnceLock<&'static TitleSettingsMgr> = OnceLock::new();
    static COUNTERS: LiveUpdateCounters = LiveUpdateCounters::new();

    pub(super) fn install(mgr: &'static TitleSettingsMgr) {
        let _ = MGR_META.set(mgr);
        pegasus_gpu::on_report(emit_report);
    }

    /// Records title settings-manager `Update` entry and busy flag occupancy.
    ///
    /// # Safety
    /// `mgr_ptr` must point to a live title settings manager instance.
    pub(super) unsafe fn on_update_entry(mgr_ptr: usize) {
        COUNTERS.updates.fetch_add(1, Ordering::Relaxed);
        let Some(meta) = MGR_META.get() else {
            return;
        };
        // SAFETY: Verified manager flag offsets supplied by `meta`.
        let (has_pending, has_restart) = unsafe {
            (
                (mgr_ptr.wrapping_add(meta.pending_flag_at) as *const u8).read() != 0,
                (mgr_ptr.wrapping_add(meta.restart_flag_at) as *const u8).read() != 0,
            )
        };
        if has_pending {
            COUNTERS.busy_pending.fetch_add(1, Ordering::Relaxed);
        }
        if has_restart {
            COUNTERS.busy_restart.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn note_poll() {
        COUNTERS.polls.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn note_edit_waiting() {
        COUNTERS.edits_waiting.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn note_deferred() {
        COUNTERS.deferred.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn note_push(accepted: bool) {
        COUNTERS.pushes.fetch_add(1, Ordering::Relaxed);
        if !accepted {
            COUNTERS.push_noops.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn emit_report() {
        let updates = COUNTERS.updates.swap(0, Ordering::Relaxed);
        let polls = COUNTERS.polls.swap(0, Ordering::Relaxed);
        let pending = COUNTERS.busy_pending.swap(0, Ordering::Relaxed);
        let restart = COUNTERS.busy_restart.swap(0, Ordering::Relaxed);
        let waiting = COUNTERS.edits_waiting.swap(0, Ordering::Relaxed);
        let deferred = COUNTERS.deferred.swap(0, Ordering::Relaxed);
        let pushed = COUNTERS.pushes.swap(0, Ordering::Relaxed);
        let noops = COUNTERS.push_noops.swap(0, Ordering::Relaxed);
        let still_queued = super::PENDING_PUSH.load(Ordering::Relaxed);
        if updates == 0 && pushed == 0 && !still_queued {
            return;
        }
        tracing::debug!(
            updates,
            polls,
            pending,
            restart,
            waiting,
            deferred,
            pushed,
            noops,
            still_queued,
            "settings manager live-update telemetry"
        );
    }
}

/// Hook entry for `frame_settings_mgr_apply`: captures baseline engine values on first
/// call and stamps active PegasusVI overrides into `block_ptr`.
///
/// # Safety
/// `block_ptr` must point to an exclusively accessible `SETTINGS_BLOCK_BYTES` block.
pub unsafe fn applying(block_ptr: *mut u8) {
    let mut guard = lock_runtime();
    let Some(rt) = guard.as_mut() else {
        return;
    };
    let is_boot_apply = !rt.first_apply_seen;
    rt.first_apply_seen = true;

    let mut applied_log = Vec::new();
    let mut custom_sync_interval = false;
    let sharpen_mirror = rt.sharpen_mirror_addr;

    for slot in &mut rt.slots {
        if slot.spec.key == "sync_interval" && slot.effective_value().is_some() {
            custom_sync_interval = true;
        }
        // SAFETY: `block_ptr` is a valid live settings block inside the apply hook.
        let Some(orig_val) = (unsafe { block_io::read_target(block_ptr, slot.spec.target) }) else {
            continue;
        };
        let rt_dial = full_rt_forced_dial(slot.spec.key);
        let Some(new_val) = slot.apply_value(orig_val, rt_dial) else {
            continue;
        };
        // SAFETY: `block_ptr` is exclusively writable inside `applying`.
        unsafe { block_io::write_target(block_ptr, slot.spec.target, new_val) };
        if slot.spec.key == "sharpen_intensity"
            && let Some(addr) = sharpen_mirror
        {
            // SAFETY: Verified retail `g_SharpenStrength` address registered by `title_hooks`.
            unsafe { block_io::write_sharpen_mirror(addr, new_val) };
        }
        if is_boot_apply {
            let suffix = if rt_dial.is_some() {
                " [Full RT]"
            } else if slot.effective_value().is_none() && slot.profile_base.is_some() {
                if high_end_pc_enabled()
                    && PC_ULTRA_BASE_DIALS
                        .iter()
                        .any(|&(key, _)| key == slot.spec.key)
                {
                    " [PC Ultra]"
                } else {
                    " [PS5 Pro]"
                }
            } else if slot.effective_value().is_none() && slot.auto_default.is_some() {
                " [Auto Monitor]"
            } else {
                ""
            };
            applied_log.push(format!(
                "{} -> {}{} (was {})",
                slot.spec.key,
                slot.format_numeric(new_val),
                suffix,
                slot.format_numeric(orig_val),
            ));
        }
        if slot.spec.env == Some("PEGASUS_FRAME_RATE")
            && slot.env_override.is_some()
            && orig_val != new_val
        {
            println!(
                "frame rate     overrode title cap {orig_val} -> {new_val} FPS (PEGASUS_FRAME_RATE)"
            );
        }
    }

    // Keep frame pacer & sync_interval aligned with effective frame_rate (+0x660 / +0x664).
    // SAFETY: +0x660 is `frame_rate` inside the live settings block.
    if let Some(fps_val) = unsafe {
        block_io::read_target(
            block_ptr,
            SettingTarget::Field {
                at: 0x660,
                kind: FieldKind::U32,
            },
        )
    } {
        let is_uncapped = fps_val == 0.0;
        pegasus_gpu::frame::set_uncapped(is_uncapped);
        pegasus_gpu::frame::set_target_fps(fps_val as u32);
        if (is_uncapped || fps_val > 60.0) && !custom_sync_interval {
            // SAFETY: +0x664 is `sync_interval` inside the live settings block.
            unsafe { block_io::write_scalar(block_ptr, 0x664, FieldKind::U32, 0.0) };
        }
    }

    sync_shadow_stagger(&rt.slots, block_ptr, is_boot_apply);

    if is_boot_apply {
        menu::refresh_if_open(rt);
        let summary = if applied_log.is_empty() {
            String::from("no overrides applied")
        } else {
            format!("applied {}", applied_log.join(", "))
        };
        println!("settings       boot apply complete: {summary}");
    }
}

/// Diagnostics hook at `frame_settings_mgr_update(mgr_ptr)` entry.
///
/// # Safety
/// `mgr_ptr` must be the live title settings manager pointer.
#[cfg(feature = "diagnostics")]
pub unsafe fn updating(mgr_ptr: usize) {
    // SAFETY: Forwarded directly from the title settings-manager hook.
    unsafe { diag::on_update_entry(mgr_ptr) };
}

/// Hook entry for `frame_settings_mgr_needs_update(mgr_ptr)`: submits queued live
/// menu edits via the manager's `set` vtable entry whenever pending/restart flags are clear.
///
/// # Safety
/// `mgr_ptr` must be the live title settings manager pointer at the start of its update predicate.
pub unsafe fn asking(mgr_ptr: usize) {
    #[cfg(feature = "diagnostics")]
    diag::note_poll();

    if !PENDING_PUSH.load(Ordering::Acquire) {
        return;
    }

    #[cfg(feature = "diagnostics")]
    diag::note_edit_waiting();

    let mut guard = lock_runtime();
    let Some(rt) = guard.as_mut() else {
        return;
    };
    let Some(meta) = rt.mgr_hooks else {
        return;
    };

    // SAFETY: Manager pending/restart byte flags at build-verified offsets.
    let mgr_busy = unsafe {
        let pend = (mgr_ptr.wrapping_add(meta.pending_flag_at) as *const u8).read() != 0;
        let rst = (mgr_ptr.wrapping_add(meta.restart_flag_at) as *const u8).read() != 0;
        pend || rst
    };
    if mgr_busy {
        #[cfg(feature = "diagnostics")]
        diag::note_deferred();
        return;
    }

    let mut staged_words = vec![0u128; SETTINGS_BLOCK_BYTES.div_ceil(16)];
    let staged_ptr = staged_words.as_mut_ptr().cast::<u8>();
    // SAFETY: `mgr_ptr + meta.current_at` holds the active `SETTINGS_BLOCK_BYTES` block.
    unsafe {
        std::ptr::copy_nonoverlapping(
            mgr_ptr.wrapping_add(meta.current_at) as *const u8,
            staged_ptr,
            SETTINGS_BLOCK_BYTES,
        );
    }

    let custom_sync = rt
        .slots
        .iter()
        .find(|s| s.spec.key == "sync_interval")
        .is_some_and(|s| s.saved.is_some() || s.env_override.is_some() || s.pending_edit.is_some());
    let native_sync = rt
        .slots
        .iter()
        .find(|s| s.spec.key == "sync_interval")
        .and_then(|s| s.baseline)
        .unwrap_or(1.0_f64);

    let sharpen_mirror = rt.sharpen_mirror_addr;
    let mut pushed_items = Vec::new();
    prepare_live_edits(&mut rt.slots, crate::console::current());
    for slot in &mut rt.slots {
        if slot.pending_edit.take().is_none() || full_rt_forced_dial(slot.spec.key).is_some() {
            continue;
        }
        // SAFETY: The aligned staged block holds a complete copy of the manager block.
        let Some(current) = (unsafe { block_io::read_target(staged_ptr, slot.spec.target) }) else {
            continue;
        };
        let val = slot.stage_value(current);
        // SAFETY: Writing into our 16-byte-aligned staged block buffer.
        unsafe { block_io::write_target(staged_ptr, slot.spec.target, val) };
        if slot.spec.key == "sharpen_intensity"
            && let Some(addr) = sharpen_mirror
        {
            // SAFETY: Verified retail `g_SharpenStrength` address registered by `title_hooks`.
            unsafe { block_io::write_sharpen_mirror(addr, val) };
        }
        if slot.spec.key == "frame_rate" {
            let uncapped = val == 0.0;
            pegasus_gpu::frame::set_uncapped(uncapped);
            pegasus_gpu::frame::set_target_fps(val as u32);
            if !custom_sync {
                let target_sync = if uncapped || val > 60.0 {
                    0.0
                } else {
                    native_sync
                };
                // SAFETY: +0x664 is `sync_interval` in our staged block copy.
                unsafe { block_io::write_scalar(staged_ptr, 0x664, FieldKind::U32, target_sync) };
            }
        }
        pushed_items.push(format!("{}={}", slot.spec.key, slot.format_numeric(val)));
    }

    PENDING_PUSH.store(false, Ordering::Release);
    drop(guard);

    if pushed_items.is_empty() {
        return;
    }

    // SAFETY: Invokes `ISettingsManager::Set(mgr, staged_block)` through the verified vtable slot.
    let accepted = unsafe {
        let vtbl = (mgr_ptr as *const usize).read();
        let fn_addr = (vtbl.wrapping_add(meta.set_slot) as *const usize).read();
        let set_fn: extern "system" fn(usize, usize) -> u8 = std::mem::transmute(fn_addr);
        (set_fn(mgr_ptr, staged_ptr as usize) & 1) != 0
    };

    #[cfg(feature = "diagnostics")]
    diag::note_push(accepted);

    let tid = current_thread_label();
    let note = if accepted { "" } else { " (unchanged)" };
    println!(
        "settings       live-pushed on {tid}: {}{note}",
        pushed_items.join(", ")
    );
    drop(staged_words);
}

fn current_thread_label() -> String {
    // SAFETY: Win32 `GetCurrentThreadId` has no memory-safety preconditions.
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    format!("tid {tid}")
}

// Unit tests covering settings parsing, Pass 8 aliases, PS5 Pro profile, HDR10,
// DLSS NR, FG RT plugins, timecycle dials, live sharpen mirror, and restart flow.
#[cfg(test)]
mod settings_unit_tests {
    use super::{
        Console, SETTING_DEFS, SettingSlot, parse_setting_value, prepare_live_edits,
        update_profile_defaults,
    };

    fn test_slot(key: &str) -> SettingSlot {
        let spec = SETTING_DEFS.iter().find(|s| s.key == key).unwrap();
        SettingSlot::new_empty(spec, None)
    }

    fn ensure_test_dir(dir: &std::path::Path) {
        std::fs::create_dir_all(dir).expect("create test temp directory");
    }

    #[test]
    fn view_and_hud_only_accept_exact_startup_presets() {
        let width = test_slot("gameplay_view_width").spec;
        let hud = test_slot("hud_safeframe").spec;
        for spec in [width, hud] {
            assert!(matches!(spec.when, super::SettingWhen::Start(_)));
            assert!(!spec.target.writes_title_block());
            assert_eq!(spec.env, None);
            assert_eq!(parse_setting_value(spec, "default"), Some(None));
            assert_eq!(spec.target.layer_default(), Some(spec.choices[0].text));
        }
        for (idx, percent) in [100, 105, 110, 115, 120].into_iter().enumerate() {
            let pick = parse_setting_value(width, &percent.to_string());
            assert_eq!(pick, Some(Some(idx)));
            assert_eq!(width.choices[idx].value, f64::from(percent));
        }
        for (idx, tokens) in [
            ["auto", "0", "AutoAspect"],
            ["centered", "1", "Centered16x9"],
            ["full_width", "2", "FullWidth"],
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(hud.choices[idx].text, tokens[0]);
            assert_eq!(hud.choices[idx].value, idx as f64);
            for token in tokens {
                assert_eq!(parse_setting_value(hud, token), Some(Some(idx)));
            }
        }
        for bad in ["95", "125", "110%", "110.0", "105.00001", "1.2e2", "NaN"] {
            assert_eq!(parse_setting_value(width, bad), None);
        }
        for bad in ["3", "1.00001", "2.0", "full", "on", "NaN"] {
            assert_eq!(parse_setting_value(hud, bad), None);
        }
    }

    #[test]
    fn output_ini_and_environment_use_the_catalog_independently_of_render_size() {
        let output = test_slot("resolution");
        let render = test_slot("render_resolution");
        let template = super::file::generate_default_ini();
        assert!(template.lines().any(|line| line == "resolution = default"));
        assert!(template.contains(&super::file::describe_choices(output.spec)));
        assert_eq!(parse_setting_value(output.spec, "default"), Some(None));
        assert_eq!(parse_setting_value(render.spec, "auto"), Some(Some(0)));
        for (idx, choice) in output.spec.choices.iter().enumerate() {
            let token = choice.text.to_ascii_uppercase();
            let id = choice.value.to_string();
            assert_eq!(parse_setting_value(output.spec, &token), Some(Some(idx)));
            assert_eq!(parse_setting_value(output.spec, &id), Some(Some(idx)));
            assert_eq!(
                super::find_choice_by_text(output.spec, &token),
                Some(choice.value)
            );
            assert_eq!(output.format_numeric(choice.value), choice.text);
            let (w, h) = super::unpack_dims(choice.value);
            if pegasus_game::settings::is_extended_output_size(w, h) {
                assert_eq!(parse_setting_value(render.spec, &token), None);
            }
        }
        for bad in ["auto", "0", "1712x960", "3440x1441", "5120x1440p", "NaN"] {
            assert_eq!(parse_setting_value(output.spec, bad), None);
            assert_eq!(super::find_choice_by_text(output.spec, bad), None);
        }
        let near = super::pack_dims(3440, 1440) + 0.00001;
        assert_eq!(parse_setting_value(output.spec, &near.to_string()), None);
    }

    #[test]
    fn auto_render_quality_scales_both_output_axes_on_the_existing_tile_grid() {
        let output = test_slot("resolution");
        let scale = test_slot("upscaler_mode");
        assert_eq!(scale.spec.target.layer_default(), Some("quality"));
        let quality = super::find_choice_by_text(scale.spec, "quality").unwrap();
        assert!(
            (quality - f64::from(pegasus_gpu::dlss::DEFAULT_SCALE)).abs() < 1e-6,
            "quality choice must match console default 2/3 scale"
        );
        // Explicit user picks continue to resolve identically.
        for (token, expected) in [
            ("native", 1.0),
            ("quality", 2.0 / 3.0),
            ("balanced", 0.58),
            ("performance", 0.5),
            ("ultra_performance", 1.0 / 3.0),
        ] {
            let pick = parse_setting_value(scale.spec, token)
                .flatten()
                .expect("explicit upscaler_mode token must parse");
            assert!((scale.spec.choices[pick].value - expected).abs() < 1e-6);
        }
        // Console default targets: Series S 1080p -> 720p, Series X 4K -> 1440p.
        assert_eq!(
            pegasus_gpu::dlss::resolve_render_size(
                None,
                f64::from(pegasus_gpu::dlss::DEFAULT_SCALE),
                1920,
                1080
            ),
            (1280, 720)
        );
        assert_eq!(
            pegasus_gpu::dlss::resolve_render_size(
                None,
                f64::from(pegasus_gpu::dlss::DEFAULT_SCALE),
                3840,
                2160
            ),
            (2560, 1440)
        );
        for (preset, expected) in [
            ("1920x1200", (1280, 800)),
            ("2560x1600", (1712, 1072)),
            ("3840x2400", (2560, 1600)),
            ("2560x1080", (1712, 720)),
            ("3440x1440", (2288, 960)),
            ("3840x1600", (2560, 1072)),
            ("5120x1440", (3408, 960)),
        ] {
            let packed = super::find_choice_by_text(output.spec, preset).unwrap();
            let (w, h) = super::unpack_dims(packed);
            let input = pegasus_gpu::dlss::resolve_render_size(None, quality, w as i32, h as i32);
            assert_eq!(input, expected, "{preset}");
        }
    }

    #[test]
    fn output_writes_only_the_verified_extent_and_ui_fields() {
        let mut slot = test_slot("resolution");
        assert_eq!(slot.apply_value(super::pack_dims(3840, 2160), None), None);
        for choice in slot.spec.choices {
            let (w, h) = super::unpack_dims(choice.value);
            let mut block = [0xA5; super::SETTINGS_BLOCK_BYTES];
            let mut expected = block;
            expected[0x654..0x658].copy_from_slice(&w.to_le_bytes());
            expected[0x658..0x65C].copy_from_slice(&h.to_le_bytes());
            if w != 3840 || h != 2160 {
                let legacy = w * 9 == h * 16;
                let (ui_w, ui_h) = if legacy { (3840, 2160) } else { (w, h) };
                expected[0x638] = u8::from(legacy);
                expected[0x63C..0x640].copy_from_slice(&ui_w.to_le_bytes());
                expected[0x640..0x644].copy_from_slice(&ui_h.to_le_bytes());
            }
            // SAFETY: Local, exclusive, full-size synthetic settings block.
            unsafe {
                super::block_io::write_target(block.as_mut_ptr(), slot.spec.target, choice.value);
            }
            assert_eq!(block, expected, "{}", choice.text);
        }
    }

    #[test]
    fn provider_ids_and_tokens_match_for_ini_and_startup_overrides() {
        for (key, env) in [
            ("upscaler", "PEGASUS_UPSCALER"),
            ("frame_generator", "PEGASUS_FRAME_GENERATOR"),
        ] {
            let mut slot = test_slot(key);
            let spec = slot.spec;
            assert_eq!(spec.env, Some(env));
            assert_eq!(parse_setting_value(spec, "default"), Some(None));
            assert_eq!(slot.effective_value(), None);
            for (raw, id) in [
                ("1", 1.0),
                ("DLSS", 1.0),
                ("2", 2.0),
                ("fsr", 2.0),
                ("3", 3.0),
                ("  XeSs  ", 3.0),
            ] {
                let pick = parse_setting_value(spec, raw).unwrap().unwrap();
                assert_eq!(spec.choices[pick].value, id);
                assert_eq!(super::provider_override(spec, raw), Some(id));
            }
            for invalid in ["xell", "xess_fg", "4", "3.00001", "NaN"] {
                assert_eq!(parse_setting_value(spec, invalid), None);
                assert_eq!(super::provider_override(spec, invalid), None);
            }
            let off = (key == "upscaler").then_some(0.0);
            assert_eq!(super::provider_override(spec, "0"), off);
            assert_eq!(super::provider_override(spec, "off"), off);

            slot.saved = parse_setting_value(spec, "xess").unwrap();
            assert_eq!(slot.pending_upscaler(), key == "upscaler");
            slot.active = slot.saved;
            assert!(slot.requests_xess());
            assert!(!slot.pending_upscaler());
            slot.env_override = Some(("fsr".to_owned(), 2.0));
            assert!(!slot.requests_xess());
            assert_eq!(slot.effective_value(), Some(2.0));
            assert_eq!(spec.choices[slot.saved.unwrap()].text, "xess");
        }
        let fg_xess = parse_setting_value(test_slot("frame_generation").spec, "xess");
        assert!(fg_xess.is_none());
    }

    #[test]
    fn console_profile_numeric_ids_are_independent_of_menu_order() {
        let profile = test_slot("console_profile");
        for (idx, console, token) in [
            (0, Console::SeriesX, "0"),
            (1, Console::Ps5Pro, "2"),
            (2, Console::SeriesS, "1"),
        ] {
            assert_eq!(profile.choice_for_value(console.numeric_value()), Some(idx));
            assert_eq!(profile.spec.choices[idx].text, console.profile_id());
            assert_eq!(parse_setting_value(profile.spec, token), Some(Some(idx)));
        }
        assert_eq!(parse_setting_value(profile.spec, "default"), Some(None));
        assert_eq!(parse_setting_value(profile.spec, "ps5"), None);
    }

    #[test]
    fn ps5_pro_defaults_yield_to_user_and_full_rt_and_restore_on_reset() {
        let mut slots: Vec<_> = SETTING_DEFS
            .iter()
            .map(|s| SettingSlot::new_empty(s, None))
            .collect();
        update_profile_defaults(&mut slots, Console::Ps5Pro);
        assert_eq!(
            slots.iter().filter(|s| s.profile_base.is_some()).count(),
            11
        );
        assert!(
            slots
                .iter()
                .all(|s| s.saved.is_none() && s.active.is_none())
        );
        let sun = slots
            .iter_mut()
            .find(|s| s.spec.key == "directional_shadow_quality")
            .unwrap();
        assert_eq!(sun.apply_value(1.0, None), Some(2.0));
        assert_eq!(sun.log_label(None), "PS5 Pro (2048)");
        sun.active = parse_setting_value(sun.spec, "ultra").unwrap();
        assert_eq!(sun.apply_value(3.0, None), Some(3.0));
        sun.pending_edit = Some(None);
        prepare_live_edits(&mut slots, Console::Ps5Pro);
        let sun = slots
            .iter_mut()
            .find(|s| s.spec.key == "directional_shadow_quality")
            .unwrap();
        assert_eq!(sun.apply_value(3.0, None), Some(2.0));
        assert_eq!(sun.baseline, Some(1.0));

        let bvh = slots
            .iter_mut()
            .find(|s| s.spec.key == "bvh_quality")
            .unwrap();
        bvh.active = parse_setting_value(bvh.spec, "extreme").unwrap();
        assert_eq!(bvh.override_value(None), Some(4.0));
        bvh.env_override = Some(("low".into(), 0.0));
        assert_eq!(bvh.override_value(None), Some(0.0));
        assert_eq!(bvh.override_value(Some(3.0)), Some(3.0));
        for console in [Console::SeriesX, Console::SeriesS] {
            update_profile_defaults(&mut slots, console);
            assert!(slots.iter().all(|s| s.profile_base.is_none()));
        }
    }

    #[test]
    fn series_x_and_s_live_edits_reset_to_original_native_value() {
        for (console, boot_applied) in [
            (Console::SeriesX, true),
            (Console::SeriesX, false),
            (Console::SeriesS, true),
            (Console::SeriesS, false),
        ] {
            let mut slots = [test_slot("directional_shadow_quality")];
            update_profile_defaults(&mut slots, console);
            let mut current = 2.0;
            if boot_applied {
                assert_eq!(slots[0].apply_value(current, None), None);
            }
            for (pick, expected) in [
                ("ultra", 3.0),
                ("medium", 1.0),
                ("low", 0.0),
                ("default", 2.0),
            ] {
                slots[0].pending_edit = parse_setting_value(slots[0].spec, pick);
                prepare_live_edits(&mut slots, console);
                let staged = slots[0].stage_value(current);
                assert_eq!(staged, expected);
                current = slots[0].apply_value(staged, None).unwrap_or(staged);
                assert_eq!(current, expected);
                assert_eq!(slots[0].baseline, Some(2.0));
            }
            assert_eq!(slots[0].last_written, None);
            assert_eq!(slots[0].apply_value(0.0, None), None);
            assert_eq!(slots[0].baseline, Some(0.0));
        }
    }

    #[test]
    fn ps5_pro_blur_edits_restore_native_scale_then_reinstate_profile() {
        let mut slots = [test_slot("motion_blur_scale"), test_slot("motion_blur")];
        update_profile_defaults(&mut slots, Console::Ps5Pro);
        assert_eq!(slots[0].apply_value(0.75, None), Some(1.0));
        assert_eq!(slots[1].apply_value(1.0, None), None);
        for toggle in ["off", "on"] {
            slots[1].pending_edit = parse_setting_value(slots[1].spec, toggle);
            prepare_live_edits(&mut slots, Console::Ps5Pro);
            assert_eq!(slots[0].pending_edit.take(), Some(None));
            assert_eq!(slots[0].default_value(), Some(0.75));
            assert_eq!(slots[0].stage_value(1.0), 0.75);
            assert_eq!(slots[0].apply_value(0.75, None), None);
            slots[1].pending_edit = Some(None);
            prepare_live_edits(&mut slots, Console::Ps5Pro);
            assert_eq!(slots[0].pending_edit.take(), Some(None));
            assert_eq!(slots[0].default_value(), Some(1.0));
            assert_eq!(slots[0].stage_value(0.75), 1.0);
            assert_eq!(slots[0].apply_value(1.0, None), Some(1.0));
        }
        slots[0].pending_edit = parse_setting_value(slots[0].spec, "2");
        slots[1].pending_edit = parse_setting_value(slots[1].spec, "off");
        prepare_live_edits(&mut slots, Console::Ps5Pro);
        assert_eq!(slots[0].apply_value(2.0, None), Some(2.0));
        slots[0].pending_edit = Some(None);
        prepare_live_edits(&mut slots, Console::Ps5Pro);
        assert_eq!(slots[0].default_value(), Some(0.75));
        slots[1].pending_edit = Some(None);
        prepare_live_edits(&mut slots, Console::Ps5Pro);
        assert_eq!(slots[0].default_value(), Some(1.0));
    }

    #[test]
    fn fractional_sharpen_releases_the_exact_staged_or_applied_f32() {
        let native = f64::from(0.7_f32);
        let stamped = f64::from(0.3_f32);
        assert_ne!(stamped, 0.3_f64);
        for staged in [false, true] {
            let mut slot = test_slot("sharpen_intensity");
            slot.active = parse_setting_value(slot.spec, "0.3").unwrap();
            let value = if staged {
                slot.stage_value(native)
            } else {
                slot.apply_value(native, None).unwrap()
            };
            let mut block = [0_u8; super::SETTINGS_BLOCK_BYTES];
            // SAFETY: The full-size local block is exclusive and field access is unaligned.
            let readback = unsafe {
                super::block_io::write_target(block.as_mut_ptr(), slot.spec.target, value);
                super::block_io::read_target(block.as_ptr(), slot.spec.target).unwrap()
            };
            assert_eq!(readback, stamped);
            assert_eq!(slot.last_written, Some(readback));
            let mut fresh = test_slot("sharpen_intensity");
            fresh.inherit_snapshot(&slot);
            assert_eq!(fresh.apply_value(readback, None), Some(native));
            assert_eq!(fresh.apply_value(native, None), None);
            let adjacent = f64::from(f32::from_bits(0.3_f32.to_bits() + 1));
            fresh.inherit_snapshot(&slot);
            assert_eq!(fresh.apply_value(adjacent, None), None);
            assert_eq!(fresh.baseline, Some(adjacent));
            slot.active = None;
            assert_eq!(slot.stage_value(readback), native);
            assert_eq!(slot.apply_value(native, None), None);
        }
    }

    #[test]
    fn reload_restores_only_our_previous_write_and_drops_stale_edits() {
        let mut old = [test_slot("motion_blur_scale")];
        update_profile_defaults(&mut old, Console::Ps5Pro);
        assert_eq!(old[0].apply_value(0.75, None), Some(1.0));
        old[0].pending_edit = Some(Some(0));
        let mut fresh = [test_slot("motion_blur_scale"), test_slot("motion_blur")];
        fresh[1].active = parse_setting_value(fresh[1].spec, "off").unwrap();
        update_profile_defaults(&mut fresh, Console::Ps5Pro);
        fresh[0].inherit_snapshot(&old[0]);
        assert_eq!(fresh[0].pending_edit, None);
        assert_eq!(fresh[0].apply_value(1.0, None), Some(0.75));
        assert_eq!(fresh[0].apply_value(0.75, None), None);
        fresh[0].inherit_snapshot(&old[0]);
        assert_eq!(fresh[0].apply_value(1.5, None), None);
        assert_eq!(fresh[0].baseline, Some(1.5));
    }

    #[test]
    fn retired_footguns_ignored_and_water_gi_legacy_aliases_map_safely() {
        // Retired footguns must not appear in SETTING_DEFS and must be silently ignored on load.
        for retired in ["disable_local_exposure", "tree_tessellation_enabled"] {
            assert!(!SETTING_DEFS.iter().any(|s| s.key == retired), "{retired}");
            assert!(
                pegasus_game::settings::is_legacy_ignored_key(retired),
                "{retired} must be silently skipped on INI load"
            );
        }

        // water_lighting_quality (+0x5EC): 3-tier off=0, medium=1, high=2; legacy `on` maps to 2!
        let water = SETTING_DEFS
            .iter()
            .find(|s| s.key == "water_lighting_quality")
            .unwrap();
        for (tok, expected) in [
            ("off", 0.0),
            ("0", 0.0),
            ("low", 0.0),
            ("medium", 1.0),
            ("1", 1.0),
            ("high", 2.0),
            ("2", 2.0),
            ("on", 2.0),
            ("ultra", 2.0),
            ("3", 2.0),
        ] {
            let val = parse_setting_value(water, tok)
                .flatten()
                .map(|i| water.choices[i].value);
            assert_eq!(val, Some(expected), "water_lighting_quality={tok}");
        }

        // global_illumination_quality (+0x4A8): Low/Med/High/Ultra (4-part clean-room GI Ultra unlocked).
        let gi = SETTING_DEFS
            .iter()
            .find(|s| s.key == "global_illumination_quality")
            .unwrap();
        for (tok, expected) in [
            ("low", 0.0),
            ("0", 0.0),
            ("medium", 1.0),
            ("1", 1.0),
            ("high", 2.0),
            ("2", 2.0),
            ("ultra", 3.0),
            ("3", 3.0),
        ] {
            let val = parse_setting_value(gi, tok)
                .flatten()
                .map(|i| gi.choices[i].value);
            assert_eq!(val, Some(expected), "global_illumination_quality={tok}");
        }

        // Clean-room High-Res CSM, PSSM lambda, and Beer RR Raw Reflections settings.
        let csm_res = SETTING_DEFS
            .iter()
            .find(|s| s.key == "csm_resolution")
            .unwrap();
        for (tok, expected) in [
            ("stock", 0.0),
            ("0", 0.0),
            ("2048", 2048.0),
            ("3072", 3072.0),
            ("4096", 4096.0),
        ] {
            let val = parse_setting_value(csm_res, tok)
                .flatten()
                .map(|i| csm_res.choices[i].value);
            assert_eq!(val, Some(expected), "csm_resolution={tok}");
        }
        assert_eq!(
            super::parse_env_value(csm_res, "PEGASUS_CSM_RESOLUTION", "3072x12288"),
            Some(3072.0)
        );
        assert_eq!(
            super::parse_env_value(csm_res, "PEGASUS_CSM_RESOLUTION", "stock"),
            Some(0.0)
        );

        let csm_lam = SETTING_DEFS
            .iter()
            .find(|s| s.key == "csm_cascade_lambda")
            .unwrap();
        for (tok, expected) in [("stock", 0.0), ("0.78", 0.78), ("0.85", 0.85)] {
            let val = parse_setting_value(csm_lam, tok)
                .flatten()
                .map(|i| csm_lam.choices[i].value);
            assert_eq!(val, Some(expected), "csm_cascade_lambda={tok}");
        }
        assert_eq!(
            super::parse_env_value(csm_lam, "PEGASUS_CSM_CASCADE_LAMBDA", "0.78"),
            Some(0.78)
        );

        let raw_refl = SETTING_DEFS
            .iter()
            .find(|s| s.key == "raw_reflections")
            .unwrap();
        assert_eq!(
            parse_setting_value(raw_refl, "on")
                .flatten()
                .map(|i| raw_refl.choices[i].value),
            Some(1.0)
        );
        assert_eq!(
            parse_setting_value(raw_refl, "off")
                .flatten()
                .map(|i| raw_refl.choices[i].value),
            Some(0.0)
        );
        assert_eq!(
            super::parse_env_value(raw_refl, "PEGASUS_RAW_REFL", "0"),
            Some(0.0)
        );
        assert_eq!(
            super::parse_env_value(raw_refl, "PEGASUS_RAW_REFL", "1"),
            Some(1.0)
        );
    }

    #[test]
    fn frame_rate_accepts_30_40_60_120_and_uncapped_aliases() {
        let spec = SETTING_DEFS
            .iter()
            .find(|s| s.key == "frame_rate")
            .expect("frame_rate setting");
        for (tok, expected) in [
            ("30", 30.0),
            ("60", 60.0),
            ("120", 120.0),
            ("0", 0.0),
            ("uncapped", 0.0),
            ("0 (Uncapped)", 0.0),
            ("unlocked", 0.0),
            ("90", 90.0),
        ] {
            let parsed = parse_setting_value(spec, tok)
                .flatten()
                .map(|i| spec.choices[i].value);
            assert_eq!(parsed, Some(expected), "{tok}");
        }
    }

    #[test]
    fn restart_filter_strips_console_and_lang_only_before_double_dash() {
        use std::ffi::OsString;
        let budget_opt = "--stream-budget";
        let args: Vec<OsString> = [
            "run",
            "game.exe",
            "--execute",
            "--console",
            "series-x",
            "--lang=fr",
            budget_opt,
            "4096",
            "--",
            "-skipToIIS",
            "--console",
            "keep-me",
        ]
        .into_iter()
        .map(OsString::from)
        .collect();
        let filtered: Vec<String> = super::filter_restart_args(args)
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let expected_args = [
            "run",
            "game.exe",
            "--execute",
            budget_opt,
            "4096",
            "--",
            "-skipToIIS",
            "--console",
            "keep-me",
        ];
        assert_eq!(filtered, expected_args);
    }

    #[test]
    fn restart_stripped_env_list_clears_overrides_and_keeps_structural_paths() {
        let stripped = super::RESTART_STRIPPED_ENV_VARS;
        for override_key in [
            "PEGASUS_RESOLUTION",
            "PEGASUS_SCENE_RESOLUTION",
            "PEGASUS_RENDER_RESOLUTION",
            "PEGASUS_FRAME_RATE",
            "PEGASUS_DESIRED_FPS",
            "PEGASUS_UPSCALER",
            "PEGASUS_UPSCALER_MODEL",
            "PEGASUS_UPSCALER_SCALE",
            "PEGASUS_RAY_RECONSTRUCTION",
            "PEGASUS_RAW_REFL",
            "PEGASUS_CSM_RESOLUTION",
            "PEGASUS_CSM_CASCADE_LAMBDA",
            "PEGASUS_FRAME_GENERATION",
            "PEGASUS_FRAME_GENERATOR",
            "PEGASUS_CONSOLE_PROFILE",
            "PEGASUS_SERIES_S",
            "PEGASUS_CONSOLE",
        ] {
            assert!(stripped.contains(&override_key), "missing {override_key}");
        }
        const STRUCTURAL_KEEP: &[&str] = &[
            "PEGASUS_DATA_DIR",
            "PEGASUS_CACHE_DIR",
            "PEGASUS_GAME_DIR",
            "PEGASUS_SHADER_REPLACE",
            "PEGASUS_DLSS_PATH",
            "PEGASUS_FSR_PATH",
            "PEGASUS_LOG",
        ];
        for structural_key in STRUCTURAL_KEEP {
            let kept = !stripped.contains(structural_key);
            assert!(kept, "must preserve {structural_key}");
        }
    }

    #[test]
    fn console_profile_from_file_parses_series_s_x_and_default() {
        let dir = std::env::temp_dir().join(format!("pegasus_console_test_{}", std::process::id()));
        ensure_test_dir(&dir);
        let ini = dir.join("settings.ini");

        std::fs::write(&ini, "[graphics]\nconsole_profile = default\n").unwrap();
        assert!(super::console_profile_from_file(&ini).is_none());

        for token in [
            "ps5-pro",
            "PS5 Pro",
            "PlayStation5 Pro",
            "ps5_pro",
            "2",
            "1",
        ] {
            std::fs::write(&ini, format!("[graphics]\nconsole_profile = {token}\n")).unwrap();
            let expected = if token == "1" {
                Console::SeriesS
            } else {
                Console::Ps5Pro
            };
            assert_eq!(super::console_profile_from_file(&ini), Some(expected));
        }

        std::fs::write(&ini, "[graphics]\nconsole_profile = series-s\n").unwrap();
        assert_eq!(
            super::console_profile_from_file(&ini),
            Some(Console::SeriesS)
        );

        std::fs::write(&ini, "[graphics]\nconsole_profile = Xbox Series X\n").unwrap();
        assert_eq!(
            super::console_profile_from_file(&ini),
            Some(Console::SeriesX)
        );

        let _ = std::fs::remove_file(&ini);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn legacy_frame_generation_ini_maps_cleanly_to_enabled_and_multiplier() {
        let _serial = super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("pegasus_fg_compat_{}", std::process::id()));
        ensure_test_dir(&dir);
        let ini = dir.join("settings.ini");

        std::fs::write(&ini, "[display]\nframe_generation = 4x\n").unwrap();
        super::load(ini.clone());
        assert_eq!(pegasus_gpu::dlssfg::ask(3), 0);
        {
            let guard = super::lock_runtime();
            let rt = guard.as_ref().unwrap();
            let en = rt
                .slots
                .iter()
                .find(|s| s.spec.key == "frame_generation_enabled")
                .unwrap();
            let mult = rt
                .slots
                .iter()
                .find(|s| s.spec.key == "frame_generation")
                .unwrap();
            assert_eq!(en.saved, Some(1));
            assert_eq!(mult.saved, Some(2));
        }

        std::fs::write(
            &ini,
            "[display]\nframe_generation_enabled = off\nframe_generation = 6x\n",
        )
        .unwrap();
        super::load(ini.clone());
        {
            let guard = super::lock_runtime();
            let rt = guard.as_ref().unwrap();
            let en = rt
                .slots
                .iter()
                .find(|s| s.spec.key == "frame_generation_enabled")
                .unwrap();
            let mult = rt
                .slots
                .iter()
                .find(|s| s.spec.key == "frame_generation")
                .unwrap();
            assert_eq!(en.saved, Some(0));
            assert_eq!(mult.saved, Some(4));
        }

        std::fs::write(&ini, "[display]\nframe_generation = off\n").unwrap();
        super::load(ini.clone());
        {
            let guard = super::lock_runtime();
            let rt = guard.as_ref().unwrap();
            let en = rt
                .slots
                .iter()
                .find(|s| s.spec.key == "frame_generation_enabled")
                .unwrap();
            assert_eq!(en.saved, None);
        }

        *super::lock_runtime() = None;
        let _ = std::fs::remove_file(&ini);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn save_and_restart_flushes_unlocked_and_strips_override_envs() {
        let _serial = super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("pegasus_restart_ext_{}", std::process::id()));
        ensure_test_dir(&dir);
        let ini = dir.join("settings.ini");
        std::fs::write(&ini, "[display]\nframe_rate = 120\n").unwrap();

        super::load(ini.clone());
        *super::LAST_RESTART_CAPTURE
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        super::save_and_restart().expect("save_and_restart should succeed without deadlock");
        let captured = super::LAST_RESTART_CAPTURE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .expect("restart handoff captured");
        assert_eq!(captured.0, std::env::current_exe().unwrap());

        let cmd = super::build_restart_command(&captured.0, &captured.1);
        let removed: Vec<String> = cmd
            .get_envs()
            .filter(|(_, v)| v.is_none())
            .map(|(k, _)| k.to_string_lossy().into_owned())
            .collect();
        for req in super::RESTART_STRIPPED_ENV_VARS {
            assert!(
                removed.iter().any(|k| k == req),
                "missing env_remove for {req}"
            );
        }

        *super::lock_runtime() = None;
        let _ = std::fs::remove_file(&ini);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn high_vram_resident_defaults_off_and_parses_bool_aliases() {
        let spec = SETTING_DEFS
            .iter()
            .find(|s| s.key == "high_vram_resident")
            .expect("high_vram_resident setting");
        assert_eq!(spec.target.layer_default(), Some("off"));
        assert_eq!(spec.env, Some("PEGASUS_HIGH_VRAM_RESIDENT"));
        assert!(super::RESTART_STRIPPED_ENV_VARS.contains(&"PEGASUS_HIGH_VRAM_RESIDENT"));

        for off_tok in ["off", "OFF", "false", "FALSE", "0", "no"] {
            assert_eq!(
                parse_setting_value(spec, off_tok)
                    .flatten()
                    .map(|i| spec.choices[i].value),
                Some(0.0),
                "{off_tok:?}"
            );
        }
        for on_tok in ["on", "ON", "true", "TRUE", "1", "yes"] {
            assert_eq!(
                parse_setting_value(spec, on_tok)
                    .flatten()
                    .map(|i| spec.choices[i].value),
                Some(1.0),
                "{on_tok:?}"
            );
        }
        assert_eq!(parse_setting_value(spec, "default"), Some(None));
        assert_eq!(parse_setting_value(spec, "invalid"), None);
    }

    #[test]
    fn ray_tracing_defaults_on_honors_both_env_overrides_and_reads_from_file() {
        let spec = SETTING_DEFS
            .iter()
            .find(|s| s.key == "ray_tracing")
            .expect("ray_tracing setting");
        assert_eq!(spec.target, super::SettingTarget::RayTracing);
        assert_eq!(spec.target.layer_default(), Some("on"));
        assert_eq!(spec.env, Some("PEGASUS_RAY_TRACING"));
        assert!(super::RESTART_STRIPPED_ENV_VARS.contains(&"PEGASUS_RAY_TRACING"));
        assert!(super::RESTART_STRIPPED_ENV_VARS.contains(&"PEGASUS_DISABLE_RT"));

        assert_eq!(
            super::parse_env_value(spec, "PEGASUS_RAY_TRACING", "off"),
            Some(0.0)
        );
        assert_eq!(
            super::parse_env_value(spec, "PEGASUS_RAY_TRACING", "on"),
            Some(1.0)
        );
        assert_eq!(
            super::parse_env_value(spec, "PEGASUS_DISABLE_RT", "1"),
            Some(0.0)
        );
        assert_eq!(
            super::parse_env_value(spec, "PEGASUS_DISABLE_RT", "0"),
            Some(1.0)
        );

        let dir = std::env::temp_dir().join(format!("pegasus_rt_ini_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let ini = dir.join("settings.ini");

        std::fs::write(&ini, "[graphics]\n").unwrap();
        assert!(!super::ray_tracing_disabled_from_file(&ini));

        std::fs::write(&ini, "[graphics]\nray_tracing = off\n").unwrap();
        assert!(super::ray_tracing_disabled_from_file(&ini));

        std::fs::write(&ini, "[graphics]\nray_tracing = on\n").unwrap();
        assert!(!super::ray_tracing_disabled_from_file(&ini));

        std::fs::write(&ini, "[graphics]\nray_tracing = default\n").unwrap();
        assert!(!super::ray_tracing_disabled_from_file(&ini));

        let _ = std::fs::remove_file(&ini);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn legacy_placebo_keys_and_remapped_enum_aliases_load_cleanly_and_round_trip() {
        let _serial = super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("pegasus_pass8_compat_{}", std::process::id()));
        ensure_test_dir(&dir);
        let ini = dir.join("settings.ini");

        let mut legacy_ini = String::from("[display]\n");
        for retired in pegasus_game::settings::LEGACY_IGNORED_KEYS {
            legacy_ini.push_str(&format!("{retired} = high\n"));
        }
        legacy_ini.push_str(
            "\n[display]\n\
             internal_sharpen = on\n\
             sharpen_intensity = 0.75\n\
             [graphics]\n\
             directional_shadow_quality = low\n\
             ambient_lighting_quality = ultra\n\
             volumetrics_raymarch_quality = high\n\
             particle_lighting_quality = medium\n\
             hair_display_quality = ultra\n\
             terrain_virtual_texture_quality = high\n\
             reflection_quality = ultra\n\
             subsurface_scatter_quality = medium\n\
             [advanced]\n\
             shadow_alpha_shadow_quality = ultra\n\
             world_height_shadow_quality = 3\n\
             directional_screen_space_shadow_quality = 50%\n\
             imposter_quality = medium\n\
             bvh_quality = extreme\n",
        );
        std::fs::write(&ini, &legacy_ini).unwrap();
        super::load(ini.clone());

        {
            let guard = super::lock_runtime();
            let rt = guard.as_ref().unwrap();
            let val_of = |key: &str| {
                let slot = rt
                    .slots
                    .iter()
                    .find(|s| s.spec.key == key)
                    .unwrap_or_else(|| panic!("missing slot {key}"));
                slot.saved.map(|idx| {
                    let c = slot.spec.choices[idx];
                    (c.text, c.value)
                })
            };
            assert_eq!(val_of("internal_sharpen"), Some(("on", 1.0)));
            assert_eq!(val_of("sharpen_intensity"), Some(("0.7", 0.7)));
            assert_eq!(val_of("directional_shadow_quality"), Some(("1536", 0.0)));
            assert_eq!(val_of("ambient_lighting_quality"), Some(("ultra", 3.0)));
            assert_eq!(val_of("volumetrics_raymarch_quality"), Some(("high", 2.0)));
            assert_eq!(val_of("particle_lighting_quality"), Some(("medium", 1.0)));
            assert_eq!(val_of("hair_display_quality"), Some(("ultra", 3.0)));
            assert_eq!(
                val_of("terrain_virtual_texture_quality"),
                Some(("high", 2.0))
            );
            assert_eq!(val_of("reflection_quality"), Some(("high", 1.0)));
            assert_eq!(val_of("subsurface_scatter_quality"), Some(("medium", 1.0)));
            assert_eq!(val_of("shadow_alpha_shadow_quality"), Some(("full", 2.0)));
            assert_eq!(val_of("world_height_shadow_quality"), Some(("100%", 1.0)));
            assert_eq!(
                val_of("directional_screen_space_shadow_quality"),
                Some(("50%", 0.5))
            );
            assert_eq!(val_of("imposter_quality"), Some(("medium", 1.0)));
            assert_eq!(val_of("bvh_quality"), Some(("extreme", 4.0)));
        }

        let sun = SETTING_DEFS
            .iter()
            .find(|s| s.key == "directional_shadow_quality")
            .unwrap();
        for (tok, expected_raw) in [
            ("1280", 1.0),
            ("1536", 0.0),
            ("2048", 2.0),
            ("4096", 3.0),
            ("low", 0.0),
            ("medium", 1.0),
            ("high", 2.0),
            ("ultra", 3.0),
        ] {
            let pick = parse_setting_value(sun, tok).flatten().unwrap();
            assert_eq!(sun.choices[pick].value, expected_raw, "{tok}");
        }

        *super::lock_runtime() = None;
        let _ = std::fs::remove_file(&ini);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn series_s_and_series_x_five_console_parity_settings_hold_exact_retail_values() {
        // Verify all 5 retail dials (sun shadows, subsurface, fur, alpha transmission,
        // water lighting) hold exact 1:1 console enum values for both Xbox Series S and
        // Xbox Series X when left at default AND when explicitly specified by token/raw id.
        let series_s_native: [(&str, &str, f64); 5] = [
            ("directional_shadow_quality", "medium", 1.0), // 1280 (raw 1)
            ("subsurface_scatter_quality", "medium", 1.0), // Medium (raw 1)
            ("fur_display_quality", "medium", 1.0),        // Medium (raw 1)
            ("alpha_transmission", "high", 2.0),           // High (raw 2)
            ("water_lighting_quality", "high", 2.0),       // High (raw 2)
        ];
        let series_x_native: [(&str, &str, f64); 5] = [
            ("directional_shadow_quality", "high", 2.0), // 2048 (raw 2)
            ("subsurface_scatter_quality", "medium", 1.0), // Medium (raw 1)
            ("fur_display_quality", "medium", 1.0),      // Medium (raw 1)
            ("alpha_transmission", "high", 2.0),         // High (raw 2)
            ("water_lighting_quality", "high", 2.0),     // High (raw 2)
        ];

        for (console, profile_dials) in [
            (Console::SeriesS, &series_s_native[..]),
            (Console::SeriesX, &series_x_native[..]),
        ] {
            let mut slots: Vec<SettingSlot> = profile_dials
                .iter()
                .map(|&(key, _, _)| test_slot(key))
                .collect();
            update_profile_defaults(&mut slots, console);

            for (slot, &(key, tok, expected_raw)) in slots.iter_mut().zip(profile_dials) {
                // 1. Default (`saved = None`): must stamp ZERO overrides onto the title block.
                assert_eq!(
                    slot.apply_value(expected_raw, None),
                    None,
                    "{console:?} default {key} must leave retail value {expected_raw} untouched"
                );
                assert_eq!(slot.baseline, Some(expected_raw));

                // 2. Explicit token (`medium` / `high`) AND explicit raw integer (`1` / `2`)
                //    must resolve to the exact 1:1 console raw value.
                let tok_idx = parse_setting_value(slot.spec, tok)
                    .flatten()
                    .unwrap_or_else(|| panic!("{key}={tok} must parse"));
                assert_eq!(
                    slot.spec.choices[tok_idx].value, expected_raw,
                    "{console:?} {key}={tok} raw value drift"
                );
                let raw_tok = format!("{}", expected_raw as i32);
                let num_idx = parse_setting_value(slot.spec, &raw_tok)
                    .flatten()
                    .unwrap_or_else(|| panic!("{key}={raw_tok} must parse"));
                assert_eq!(
                    slot.spec.choices[num_idx].value, expected_raw,
                    "{console:?} {key}={raw_tok} raw value drift"
                );
            }
        }
    }

    #[test]
    fn sharpen_intensity_live_mirror_requires_verified_global_and_updates_atomically() {
        let spec = SETTING_DEFS
            .iter()
            .find(|s| s.key == "sharpen_intensity")
            .expect("sharpen_intensity");
        let slot = SettingSlot::new_empty(spec, None);
        let no_mirror = slot.effective_when(true, false);
        assert!(matches!(no_mirror, super::SettingWhen::Start(_)));
        assert_eq!(slot.effective_when(true, true), super::SettingWhen::Now);
        let no_hooks = slot.effective_when(false, true);
        assert!(matches!(no_hooks, super::SettingWhen::Start(_)));

        let mut target_bits: u32 = 0;
        let addr = (&raw mut target_bits) as usize;
        // SAFETY: `target_bits` is a local 4-byte-aligned `u32`.
        unsafe { super::block_io::write_sharpen_mirror(addr, 0.7) };
        assert!((f32::from_bits(target_bits) - 0.7f32).abs() < 1e-6);
    }

    #[test]
    fn lod_scale_supports_up_to_4x_and_clamps_values_above_ceiling() {
        let spec = SETTING_DEFS
            .iter()
            .find(|s| s.key == "lod_scale")
            .expect("lod_scale");
        assert!(
            spec.choices.iter().all(|c| c.value <= 4.0),
            "lod_scale choices must cap at 4.0x"
        );
        for raw in ["5", "6.0", "8.5"] {
            let pick = parse_setting_value(spec, raw)
                .flatten()
                .unwrap_or_else(|| panic!("expected clamped choice for {raw}"));
            assert_eq!(spec.choices[pick].text, "4", "raw={raw}");
            assert!((spec.choices[pick].value - 4.0).abs() < 1e-6);
        }
        for (raw, expected) in [
            ("0.5", 0.5),
            ("1", 1.0),
            ("1.25", 1.25),
            ("2", 2.0),
            ("2.5", 2.5),
            ("3", 3.0),
            ("3.5", 3.5),
            ("4", 4.0),
        ] {
            let pick = parse_setting_value(spec, raw).flatten().unwrap();
            assert!((spec.choices[pick].value - expected).abs() < 1e-6, "{raw}");
        }
        assert_eq!(parse_setting_value(spec, "default"), Some(None));
    }

    #[test]
    fn timecycle_dials_round_trip_through_settings_ini_and_restart_strip_list() {
        use pegasus_game::timecycle::TimecycleDial;

        let _serial = super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        crate::timecycle::reset_all();

        for dial in TimecycleDial::ALL {
            assert!(
                super::RESTART_STRIPPED_ENV_VARS.contains(&dial.env_var()),
                "missing restart strip entry for {}",
                dial.env_var()
            );
        }

        let dir = std::env::temp_dir().join(format!("pegasus_tc_ini_{}", std::process::id()));
        ensure_test_dir(&dir);
        let ini = dir.join("settings.ini");

        let sample = "\
[display]\n\
tc_film_grain = off\n\
tc_chromatic_aberration = 25%\n\
tc_vignette = 0.5\n\
[graphics]\n\
tc_rt_reflection_roughness = ultra\n\
tc_gi_probe_bounce = high\n\
tc_crystal_water = ultra\n\
[advanced]\n\
tc_smooth_slod_fade = smooth\n\
tc_rt_bvh_distance = high\n";
        std::fs::write(&ini, sample).unwrap();
        super::load(ini.clone());

        let snap = crate::timecycle::snapshot();
        assert_eq!(snap.get(TimecycleDial::FilmGrain), Some(0.0));
        assert_eq!(snap.get(TimecycleDial::ChromaticAberration), Some(0.25));
        assert_eq!(snap.get(TimecycleDial::Vignette), Some(0.5));
        assert_eq!(snap.get(TimecycleDial::RtReflectionRoughness), Some(2.0));
        assert_eq!(snap.get(TimecycleDial::GiProbeBounce), Some(1.0));
        assert_eq!(snap.get(TimecycleDial::CrystalWater), Some(2.0));
        assert_eq!(snap.get(TimecycleDial::SmoothSlodFade), Some(1.0));
        assert_eq!(snap.get(TimecycleDial::RtBvhDistance), Some(1.0));

        let reset_ini = "\
[display]\n\
tc_film_grain = default\n\
tc_chromatic_aberration = console_default\n\
tc_vignette = default\n\
[graphics]\n\
tc_rt_reflection_roughness = default\n\
tc_gi_probe_bounce = default\n\
tc_crystal_water = default\n\
[advanced]\n\
tc_smooth_slod_fade = default\n\
tc_rt_bvh_distance = default\n";
        std::fs::write(&ini, reset_ini).unwrap();
        super::load(ini.clone());
        assert!(!crate::timecycle::has_active_overrides());
        assert!(crate::timecycle::snapshot().is_all_default());

        let grain = SETTING_DEFS
            .iter()
            .find(|s| s.key == "tc_film_grain")
            .unwrap();
        assert_eq!(parse_setting_value(grain, "0%"), Some(Some(0)));
        assert_eq!(parse_setting_value(grain, "100%"), Some(Some(4)));
        assert_eq!(parse_setting_value(grain, "2.0"), Some(Some(6)));
        assert_eq!(parse_setting_value(grain, "console_default"), Some(None));
        assert_eq!(parse_setting_value(grain, "invalid"), None);

        let slod = SETTING_DEFS
            .iter()
            .find(|s| s.key == "tc_smooth_slod_fade")
            .unwrap();
        assert_eq!(parse_setting_value(slod, "smooth"), Some(Some(0)));
        assert_eq!(parse_setting_value(slod, "extended"), Some(Some(1)));
        assert_eq!(parse_setting_value(slod, "0"), Some(None));
        assert_eq!(parse_setting_value(slod, "off"), Some(None));
        assert_eq!(parse_setting_value(slod, "ultra"), None);

        *super::lock_runtime() = None;
        crate::timecycle::reset_all();
        let _ = std::fs::remove_file(&ini);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn hdr10_settings_default_off_and_round_trip_in_settings_ini() {
        let _serial = super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let find = |key: &str| {
            SETTING_DEFS
                .iter()
                .find(|s| s.key == key)
                .unwrap_or_else(|| panic!("missing setting {key}"))
        };

        let hdr = find("hdr_enabled");
        let pw = find("hdr_paper_white");
        let peak = find("hdr_peak_nits");
        let tm = find("hdr_tonemapper");

        assert_eq!(hdr.target.layer_default(), Some("off"));
        assert_eq!(pw.target.layer_default(), Some("203"));
        assert_eq!(peak.target.layer_default(), Some("auto"));
        assert_eq!(tm.target.layer_default(), Some("game"));
        assert!(matches!(hdr.when, super::SettingWhen::Start(_)));
        assert_eq!(pw.when, super::SettingWhen::Now);
        assert!(matches!(peak.when, super::SettingWhen::Start(_)));
        assert_eq!(tm.when, super::SettingWhen::Now);
        assert_eq!(hdr.env, Some("PEGASUS_HDR"));
        assert_eq!(pw.env, Some("PEGASUS_HDR_PAPER_WHITE"));
        assert_eq!(peak.env, Some("PEGASUS_HDR_MAX_NITS"));
        assert_eq!(tm.env, Some("PEGASUS_HDR_TONEMAPPER"));
        for var in [
            "PEGASUS_HDR",
            "PEGASUS_HDR_PAPER_WHITE",
            "PEGASUS_HDR_MAX_NITS",
            "PEGASUS_HDR_TONEMAPPER",
        ] {
            assert!(
                super::RESTART_STRIPPED_ENV_VARS.contains(&var),
                "missing {var}"
            );
        }

        assert_eq!(
            parse_setting_value(hdr, "on")
                .flatten()
                .map(|i| hdr.choices[i].value),
            Some(1.0)
        );
        assert_eq!(
            parse_setting_value(hdr, "off")
                .flatten()
                .map(|i| hdr.choices[i].value),
            Some(0.0)
        );
        assert_eq!(
            parse_setting_value(pw, "250")
                .flatten()
                .map(|i| pw.choices[i].value),
            Some(250.0)
        );
        assert_eq!(
            parse_setting_value(peak, "auto")
                .flatten()
                .map(|i| peak.choices[i].value),
            Some(0.0)
        );
        assert_eq!(
            parse_setting_value(peak, "1000")
                .flatten()
                .map(|i| peak.choices[i].value),
            Some(1000.0)
        );

        let dir = std::env::temp_dir().join(format!("pegasus_hdr10_ini_{}", std::process::id()));
        ensure_test_dir(&dir);
        let ini = dir.join("settings.ini");
        std::fs::write(
            &ini,
            "[display]\nhdr_enabled = on\nhdr_paper_white = 300\nhdr_peak_nits = 1400\n",
        )
        .unwrap();
        super::load(ini.clone());
        {
            let guard = super::lock_runtime();
            let rt = guard.as_ref().unwrap();
            let pick = |key: &str| {
                let s = rt.slots.iter().find(|s| s.spec.key == key).unwrap();
                s.saved
                    .map(|i| (s.spec.choices[i].text, s.spec.choices[i].value))
            };
            assert_eq!(pick("hdr_enabled"), Some(("on", 1.0)));
            assert_eq!(pick("hdr_paper_white"), Some(("300", 300.0)));
            assert_eq!(pick("hdr_peak_nits"), Some(("1400", 1400.0)));
            assert!(pegasus_gpu::hdr::hdr_enabled());
            assert_eq!(pegasus_gpu::hdr::paper_white(), 300.0);
        }

        pegasus_gpu::hdr::ask_enabled(false);
        pegasus_gpu::hdr::ask_paper_white(f64::from(pegasus_gpu::hdr::DEFAULT_PAPER_WHITE_NITS));
        pegasus_gpu::hdr::ask_peak_nits(None);
        *super::lock_runtime() = None;
        let _ = std::fs::remove_file(&ini);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn retired_full_rt_is_hidden_and_stale_ini_auto_heals_without_locking_rt_dials() {
        let _serial = super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        assert!(
            !SETTING_DEFS.iter().any(|s| s.key == "full_rt"),
            "full_rt must be absent from SETTING_DEFS and the F1 menu"
        );
        assert!(pegasus_game::settings::is_legacy_ignored_key("full_rt"));

        let dir = std::env::temp_dir().join(format!("pegasus_fullrt_heal_{}", std::process::id()));
        ensure_test_dir(&dir);
        let ini = dir.join("settings.ini");
        std::fs::write(
            &ini,
            "[graphics]\n\
             full_rt = on\n\
             reflection_quality = low\n\
             [advanced]\n\
             rt_directional_shadows = off\n\
             rt_local_shadows = off\n\
             rt_dynamic_shadows = off\n\
             mirror_quality = medium\n\
             bvh_quality = high\n",
        )
        .unwrap();

        assert!(!super::full_rt_asked(&ini));
        assert!(!super::fix_full_rt(&ini));
        super::load(ini.clone());
        assert!(!pegasus_gpu::fullrt::on());
        assert!(!pegasus_gpu::fullrt::dials());

        {
            let guard = super::lock_runtime();
            let rt = guard.as_ref().unwrap();
            for (key, expected) in [
                ("rt_directional_shadows", 0.0),
                ("rt_local_shadows", 0.0),
                ("rt_dynamic_shadows", 0.0),
                ("reflection_quality", 0.0),
                ("mirror_quality", 1.0),
                ("bvh_quality", 2.0),
            ] {
                assert_eq!(super::full_rt_forced_dial(key), None, "{key} unlocked");
                let slot = rt
                    .slots
                    .iter()
                    .find(|s| s.spec.key == key)
                    .unwrap_or_else(|| panic!("missing slot {key}"));
                let saved_val = slot
                    .saved
                    .map(|idx| slot.spec.choices[idx].value)
                    .unwrap_or_else(|| panic!("{key} should retain user choice"));
                assert_eq!(saved_val, expected, "{key} value");
                let forced = super::full_rt_forced_dial(key);
                assert_eq!(slot.override_value(forced), Some(expected));
            }
        }

        *super::lock_runtime() = None;
        let _ = std::fs::remove_file(&ini);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn dlss_nr_settings_default_off_and_round_trip_in_settings_ini() {
        let _serial = super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let find = |key: &str| {
            SETTING_DEFS
                .iter()
                .find(|s| s.key == key)
                .unwrap_or_else(|| panic!("missing setting {key}"))
        };

        let enabled = find("dlss_nr");
        let preset = find("dlss_nr_preset");
        let scale = find("dlss_nr_scale");
        let style = find("dlss_nr_style");
        let intensity = find("dlss_nr_intensity");

        assert_eq!(enabled.target.layer_default(), Some("off"));
        assert_eq!(preset.target.layer_default(), Some("fast"));
        assert_eq!(scale.target.layer_default(), Some("67%"));
        assert_eq!(style.target.layer_default(), Some("natural"));
        assert_eq!(intensity.target.layer_default(), Some("100%"));
        for spec in [enabled, preset, scale, style, intensity] {
            assert_eq!(spec.when, super::SettingWhen::Now, "{}", spec.key);
        }
        for var in [
            "PEGASUS_DLSS_NR",
            "PEGASUS_DLSS_NR_PRESET",
            "PEGASUS_DLSS_NR_SCALE",
            "PEGASUS_DLSS_NR_STYLE",
            "PEGASUS_DLSS_NR_INTENSITY",
            "PEGASUS_DLSS_NR_LOCAL_TONE",
            "PEGASUS_DLSS_NR_LOCAL_STRUCTURE",
            "PEGASUS_DLSS_NR_SKIN_STRUCTURE",
            "PEGASUS_DLSS_NR_AUTO_MASK",
            "PEGASUS_DLSS_NR_MIN_DRAWS",
        ] {
            assert!(
                super::RESTART_STRIPPED_ENV_VARS.contains(&var),
                "missing {var} in RESTART_STRIPPED_ENV_VARS"
            );
        }

        assert_eq!(
            parse_setting_value(preset, "b")
                .flatten()
                .map(|i| preset.choices[i].value),
            Some(2.0)
        );
        assert_eq!(
            parse_setting_value(preset, "a")
                .flatten()
                .map(|i| preset.choices[i].value),
            Some(1.0)
        );
        assert_eq!(
            parse_setting_value(scale, "0.67")
                .flatten()
                .map(|i| scale.choices[i].text),
            Some("67%")
        );
        assert_eq!(
            parse_setting_value(scale, "native")
                .flatten()
                .map(|i| scale.choices[i].text),
            Some("100%")
        );
        assert_eq!(
            parse_setting_value(intensity, "75%")
                .flatten()
                .map(|i| intensity.choices[i].value),
            Some(0.75)
        );

        let dir = std::env::temp_dir().join(format!("pegasus_dlssnr_ini_{}", std::process::id()));
        ensure_test_dir(&dir);
        let ini = dir.join("settings.ini");
        std::fs::write(
            &ini,
            "[display]\n\
             dlss_nr = on\n\
             dlss_nr_preset = quality\n\
             dlss_nr_scale = 75%\n\
             dlss_nr_style = cinematic\n\
             dlss_nr_intensity = 50%\n",
        )
        .unwrap();
        super::load(ini.clone());
        {
            let guard = super::lock_runtime();
            let rt = guard.as_ref().unwrap();
            let pick = |key: &str| {
                let s = rt.slots.iter().find(|s| s.spec.key == key).unwrap();
                s.saved
                    .map(|i| (s.spec.choices[i].text, s.spec.choices[i].value))
            };
            assert_eq!(pick("dlss_nr"), Some(("on", 1.0)));
            assert_eq!(pick("dlss_nr_preset"), Some(("quality", 1.0)));
            assert_eq!(pick("dlss_nr_scale"), Some(("75%", 0.75)));
            assert_eq!(pick("dlss_nr_style"), Some(("cinematic", 1.0)));
            assert_eq!(pick("dlss_nr_intensity"), Some(("50%", 0.5)));
            assert!(pegasus_gpu::dlssnr::is_requested());
            assert_eq!(
                pegasus_gpu::dlssnr::preset(),
                pegasus_gpu::dlssnr::PRESET_QUALITY
            );
            assert!((pegasus_gpu::dlssnr::scale() - 0.75).abs() < 1e-6);
            assert_eq!(
                pegasus_gpu::dlssnr::style(),
                pegasus_gpu::dlssnr::STYLE_CINEMATIC
            );
            assert!((pegasus_gpu::dlssnr::intensity() - 0.5).abs() < 1e-6);
        }

        pegasus_gpu::dlssnr::ask_enabled(false);
        pegasus_gpu::dlssnr::ask_preset(None);
        pegasus_gpu::dlssnr::ask_scale(f64::from(pegasus_gpu::dlssnr::DEFAULT_SCALE));
        pegasus_gpu::dlssnr::ask_style(None);
        pegasus_gpu::dlssnr::ask_intensity(f64::from(pegasus_gpu::dlssnr::DEFAULT_INTENSITY));
        *super::lock_runtime() = None;
        let _ = std::fs::remove_file(&ini);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn fg_rt_plugins_settings_round_trip_and_live_toggle() {
        let _serial = super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let water_spec = SETTING_DEFS
            .iter()
            .find(|s| s.key == "fg_rt_water")
            .expect("fg_rt_water spec");
        let lights_spec = SETTING_DEFS
            .iter()
            .find(|s| s.key == "fg_rt_lights")
            .expect("fg_rt_lights spec");
        assert_eq!(water_spec.target, super::SettingTarget::FgRtWater);
        assert_eq!(lights_spec.target, super::SettingTarget::FgRtLights);
        assert_eq!(water_spec.when, super::SettingWhen::Now);
        assert_eq!(lights_spec.when, super::SettingWhen::Now);
        assert_eq!(water_spec.target.layer_default(), Some("off"));
        assert_eq!(lights_spec.target.layer_default(), Some("off"));
        assert!(super::RESTART_STRIPPED_ENV_VARS.contains(&"PEGASUS_FG_RT_WATER"));
        assert!(super::RESTART_STRIPPED_ENV_VARS.contains(&"PEGASUS_FG_RT_LIGHTS"));

        assert_eq!(
            parse_setting_value(water_spec, "on")
                .flatten()
                .map(|i| water_spec.choices[i].value),
            Some(1.0)
        );
        assert_eq!(
            parse_setting_value(lights_spec, "off")
                .flatten()
                .map(|i| lights_spec.choices[i].value),
            Some(0.0)
        );
        assert_eq!(parse_setting_value(water_spec, "default"), Some(None));

        let dir = std::env::temp_dir().join(format!("pegasus_fgrt_ini_{}", std::process::id()));
        ensure_test_dir(&dir);
        let ini = dir.join("settings.ini");
        std::fs::write(
            &ini,
            "[graphics]\n\
             fg_rt_water = on\n\
             fg_rt_lights = on\n",
        )
        .unwrap();
        super::load(ini.clone());
        {
            let guard = super::lock_runtime();
            let rt = guard.as_ref().unwrap();
            let pick = |key: &str| {
                let s = rt.slots.iter().find(|s| s.spec.key == key).unwrap();
                s.saved
                    .map(|i| (s.spec.choices[i].text, s.spec.choices[i].value))
            };
            assert_eq!(pick("fg_rt_water"), Some(("on", 1.0)));
            assert_eq!(pick("fg_rt_lights"), Some(("on", 1.0)));
            assert!(pegasus_gpu::omnissiah_rt_plugins::rt_water_active());
            assert!(pegasus_gpu::omnissiah_rt_plugins::rt_lights_active());
        }

        super::apply_layer_target(super::SettingTarget::FgRtWater, Some(0.0));
        super::apply_layer_target(super::SettingTarget::FgRtLights, Some(0.0));
        assert!(!pegasus_gpu::omnissiah_rt_plugins::rt_water_active());
        assert!(!pegasus_gpu::omnissiah_rt_plugins::rt_lights_active());
        *super::lock_runtime() = None;
        let _ = std::fs::remove_file(&ini);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn frame_warp_settings_round_trip_and_pure_series_x_defaults() {
        let _serial = super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let find = |key: &str| {
            SETTING_DEFS
                .iter()
                .find(|s| s.key == key)
                .unwrap_or_else(|| panic!("missing setting {key}"))
        };
        let fw = find("frame_warp");
        let be = find("warp_backend");
        let da = find("warp_draw_ahead");
        let id = find("warp_input_delay");
        let se = find("warp_sensitivity");

        // Pure Xbox Series X defaults: Frame Warp OFF by default, all controls live.
        assert_eq!(fw.target.layer_default(), Some("off"));
        assert_eq!(be.target.layer_default(), Some("auto"));
        assert_eq!(da.target.layer_default(), Some("0.50"));
        assert_eq!(id.target.layer_default(), Some("0.0 ms"));
        assert_eq!(se.target.layer_default(), Some("1.00"));
        for spec in [fw, be, da, id, se] {
            assert_eq!(spec.when, super::SettingWhen::Now, "{}", spec.key);
            assert!(
                super::RESTART_STRIPPED_ENV_VARS.contains(&spec.env.unwrap()),
                "restart strip missing {:?}",
                spec.env
            );
        }

        // Parse INI values including raw ms suffix and numeric float snapping.
        assert_eq!(
            parse_setting_value(id, "3.5")
                .flatten()
                .map(|i| id.choices[i].text),
            Some("3.5 ms")
        );
        assert_eq!(
            parse_setting_value(id, "8.0 ms")
                .flatten()
                .map(|i| id.choices[i].value),
            Some(8.0)
        );
        assert_eq!(
            parse_setting_value(be, "nvidia")
                .flatten()
                .map(|i| be.choices[i].value),
            Some(2.0)
        );
        assert_eq!(
            parse_setting_value(da, "0.65")
                .flatten()
                .map(|i| da.choices[i].text),
            Some("0.65")
        );
        assert_eq!(
            parse_setting_value(se, "1.25")
                .flatten()
                .map(|i| se.choices[i].text),
            Some("1.25")
        );

        let dir = std::env::temp_dir().join(format!("pegasus_warp_ini_{}", std::process::id()));
        ensure_test_dir(&dir);
        let ini = dir.join("settings.ini");

        // Empty INI must preserve pure Series X default (frame_warp = false).
        std::fs::write(&ini, "[display]\n").unwrap();
        super::load(ini.clone());
        assert!(!pegasus_gpu::latewarp::is_enabled());
        assert_eq!(
            pegasus_gpu::latewarp::backend(),
            pegasus_gpu::latewarp::WarpBackend::Auto
        );
        assert!(
            (pegasus_gpu::latewarp::draw_ahead() - pegasus_gpu::latewarp::DEFAULT_DRAW_AHEAD).abs()
                < 1e-6
        );
        assert!(
            (pegasus_gpu::latewarp::input_delay_ms()
                - pegasus_gpu::latewarp::DEFAULT_INPUT_DELAY_MS)
                .abs()
                < 1e-6
        );
        assert!(
            (pegasus_gpu::latewarp::sensitivity() - pegasus_gpu::latewarp::DEFAULT_SENSITIVITY)
                .abs()
                < 1e-6
        );

        // Full INI round-trip pushes exact configured values live into pegasus_gpu::latewarp.
        std::fs::write(
            &ini,
            "[display]\n\
             frame_warp = on\n\
             warp_backend = native\n\
             warp_draw_ahead = 0.75\n\
             warp_input_delay = 3.0 ms\n\
             warp_sensitivity = 1.35\n",
        )
        .unwrap();
        super::load(ini.clone());
        assert!(pegasus_gpu::latewarp::is_enabled());
        assert_eq!(
            pegasus_gpu::latewarp::backend(),
            pegasus_gpu::latewarp::WarpBackend::Native
        );
        assert!((pegasus_gpu::latewarp::draw_ahead() - 0.75).abs() < 1e-5);
        assert!((pegasus_gpu::latewarp::input_delay_ms() - 3.0).abs() < 1e-5);
        assert!((pegasus_gpu::latewarp::sensitivity() - 1.35).abs() < 1e-5);

        // Restore pure defaults cleanly.
        pegasus_gpu::latewarp::ask_enabled(false);
        pegasus_gpu::latewarp::ask_backend(None);
        pegasus_gpu::latewarp::ask_draw_ahead(f64::from(pegasus_gpu::latewarp::DEFAULT_DRAW_AHEAD));
        pegasus_gpu::latewarp::ask_input_delay_ms(f64::from(
            pegasus_gpu::latewarp::DEFAULT_INPUT_DELAY_MS,
        ));
        pegasus_gpu::latewarp::ask_sensitivity(f64::from(
            pegasus_gpu::latewarp::DEFAULT_SENSITIVITY,
        ));
        *super::lock_runtime() = None;
        let _ = std::fs::remove_file(&ini);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn inquisitor_settings_load_auto_arm_sentinel_and_restore_cleanly() {
        let _serial = super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let find = |key: &str| {
            SETTING_DEFS
                .iter()
                .find(|s| s.key == key)
                .unwrap_or_else(|| panic!("missing setting {key}"))
        };
        let mode = find("inquisitor_mode");
        let pause = find("inquisitor_pause");
        let sens = find("inquisitor_sensitivity");
        assert_eq!(mode.target.layer_default(), Some("off"));
        assert_eq!(pause.target.layer_default(), Some("off"));
        assert_eq!(sens.target.layer_default(), Some("standard"));
        for spec in [mode, pause, sens] {
            assert_eq!(spec.when, super::SettingWhen::Now, "{}", spec.key);
            assert!(
                super::RESTART_STRIPPED_ENV_VARS.contains(&spec.env.unwrap()),
                "restart strip missing {:?}",
                spec.env
            );
        }

        let dir =
            std::env::temp_dir().join(format!("pegasus_inquisitor_hle_ini_{}", std::process::id()));
        ensure_test_dir(&dir);
        let ini = dir.join("settings.ini");

        // 1. Default OFF leaves Inquisitor & Sentinel both OFF.
        std::fs::write(&ini, "[overlay]\nvisual_sentinel = off\n").unwrap();
        super::load(ini.clone());
        assert!(!pegasus_core::inquisitor::is_enabled());
        assert!(!pegasus_core::inquisitor::is_pause_enabled());
        assert!(!pegasus_gpu::sentinel::is_enabled());

        // 2. Enabling inquisitor_mode = on auto-arms Sentinel, applies pause + strict sensitivity.
        std::fs::write(
            &ini,
            "[overlay]\n\
             visual_sentinel = off\n\
             inquisitor_mode = on\n\
             inquisitor_pause = on\n\
             inquisitor_sensitivity = strict\n",
        )
        .unwrap();
        super::load(ini.clone());
        assert!(pegasus_core::inquisitor::is_enabled());
        assert!(pegasus_core::inquisitor::is_pause_enabled());
        assert_eq!(
            pegasus_core::inquisitor::sensitivity(),
            pegasus_core::inquisitor::InquisitorSensitivity::Strict
        );
        assert!(
            pegasus_gpu::sentinel::is_enabled(),
            "Inquisitor Mode ON must auto-arm Visual Sentinel"
        );

        // 3. Turning Inquisitor Mode OFF restores user's Visual Sentinel = off cleanly!
        super::apply_layer_target(super::SettingTarget::InquisitorMode, Some(0.0));
        super::apply_layer_target(super::SettingTarget::InquisitorPause, Some(0.0));
        super::apply_layer_target(super::SettingTarget::InquisitorSensitivity, Some(1.0));
        assert!(!pegasus_core::inquisitor::is_enabled());
        assert!(!pegasus_core::inquisitor::is_pause_enabled());
        assert!(!pegasus_gpu::sentinel::is_enabled());

        // 4. Explicit visual_sentinel = on MUST stay ON when Inquisitor turns OFF.
        super::apply_layer_target(super::SettingTarget::VisualSentinel, Some(1.0));
        super::apply_layer_target(super::SettingTarget::InquisitorMode, Some(1.0));
        super::apply_layer_target(super::SettingTarget::InquisitorMode, Some(0.0));
        assert!(
            pegasus_gpu::sentinel::is_enabled(),
            "explicit Visual Sentinel ON must survive Inquisitor OFF"
        );
        super::apply_layer_target(super::SettingTarget::VisualSentinel, Some(0.0));
        assert!(!pegasus_gpu::sentinel::is_enabled());

        pegasus_core::inquisitor::shutdown();
        *super::lock_runtime() = None;
        let _ = std::fs::remove_file(&ini);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn crown_p3_pc_ultra_sampler_rt_and_hdr_tonemapper_round_trip_and_preserve_stock() {
        let _serial = super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let dir = std::env::temp_dir().join(format!("pegasus_crown_p3_ini_{}", std::process::id()));
        ensure_test_dir(&dir);
        let ini = dir.join("settings.ini");

        // 1. Empty INI preserves 100% pure Xbox Series X stock defaults.
        std::fs::write(&ini, "[graphics]\n").unwrap();
        super::load(ini.clone());
        assert!(!super::high_end_pc_enabled());
        assert!(!pegasus_gpu::sampler::aniso_16_enabled());
        assert_eq!(
            pegasus_gpu::sampler::texture_bias_mode(),
            pegasus_gpu::sampler::TextureBiasMode::Stock
        );
        assert!(!pegasus_gpu::rt_distant_shadows::is_requested());
        assert!(!super::gi_probe_latch_enabled());
        assert!(!pegasus_gpu::rt_rtao::is_enabled());
        assert_eq!(
            pegasus_gpu::hdr::tonemapper(),
            pegasus_gpu::hdr::HdrToneMapper::Game
        );
        {
            let guard = super::lock_runtime();
            let rt = guard.as_ref().unwrap();
            assert!(rt.slots.iter().all(|s| s.profile_base.is_none()));
        }

        // 2. Enabling high_end_pc activates PC Ultra profile defaults, 16x Aniso, and Auto Nyquist
        //    while explicit user overrides (e.g. lod_scale = 2, aniso_16 = off) always take precedence.
        std::fs::write(
            &ini,
            "[display]\n\
             hdr_tonemapper = filmic\n\
             [graphics]\n\
             high_end_pc = on\n\
             lod_scale = 2\n\
             rt_distant_full = on\n\
             rtao_enabled = on\n\
             rtao_quality = quality\n\
             [advanced]\n\
             gi_probe_latch = on\n\
             texture_bias = -1.5\n",
        )
        .unwrap();
        super::load(ini.clone());
        assert!(super::high_end_pc_enabled());
        assert!(pegasus_gpu::sampler::aniso_16_enabled());
        assert_eq!(
            pegasus_gpu::sampler::texture_bias_mode(),
            pegasus_gpu::sampler::TextureBiasMode::Manual(-1.5)
        );
        assert!(pegasus_gpu::rt_distant_shadows::is_requested());
        assert!(super::gi_probe_latch_enabled());
        assert!(pegasus_gpu::rt_rtao::is_enabled());
        assert_eq!(
            pegasus_gpu::rt_rtao::quality(),
            pegasus_gpu::rt_rtao::RtaoQuality::Quality
        );
        assert_eq!(
            pegasus_gpu::hdr::tonemapper(),
            pegasus_gpu::hdr::HdrToneMapper::Filmic
        );
        {
            let guard = super::lock_runtime();
            let rt = guard.as_ref().unwrap();
            let lod = rt.slots.iter().find(|s| s.spec.key == "lod_scale").unwrap();
            assert_eq!(lod.profile_base, Some(4.0));
            assert_eq!(lod.override_value(None), Some(2.0));
            let upg = rt
                .slots
                .iter()
                .find(|s| s.spec.key == "max_tex_upgrades_per_frame")
                .unwrap();
            assert_eq!(upg.profile_base, Some(40.0));
            assert_eq!(upg.override_value(None), Some(40.0));
            let veh = rt
                .slots
                .iter()
                .find(|s| s.spec.key == "vehicle_hd_count")
                .unwrap();
            assert_eq!(veh.profile_base, Some(8.0));
        }

        // 3. Reset cleanly back to stock defaults so global atomics remain pristine.
        std::fs::write(&ini, "[graphics]\n").unwrap();
        super::load(ini.clone());
        assert!(!super::high_end_pc_enabled());
        assert!(!pegasus_gpu::sampler::aniso_16_enabled());
        assert_eq!(
            pegasus_gpu::sampler::texture_bias_mode(),
            pegasus_gpu::sampler::TextureBiasMode::Stock
        );
        assert!(!pegasus_gpu::rt_distant_shadows::is_requested());
        assert!(!super::gi_probe_latch_enabled());
        assert!(!pegasus_gpu::rt_rtao::is_enabled());
        assert_eq!(
            pegasus_gpu::hdr::tonemapper(),
            pegasus_gpu::hdr::HdrToneMapper::Game
        );

        *super::lock_runtime() = None;
        let _ = std::fs::remove_file(&ini);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn native_monitor_auto_match_resolves_standard_ultrawide_headless_and_overrides() {
        use super::{ExplicitOutputSize, resolve_default_output_size, validate_monitor_dims};

        // 1. Standard 16:9, 16:10, 21:9, and 32:9 monitors match exact catalog presets at default.
        for dims in [
            (2560, 1440),
            (1920, 1080),
            (3840, 2160),
            (3440, 1440),
            (5120, 1440),
            (2560, 1600),
            (1920, 1200),
            (2560, 1080),
            (3840, 1600),
            (1280, 720),
        ] {
            assert_eq!(
                resolve_default_output_size(ExplicitOutputSize::Default, Some(dims)),
                Some(dims),
                "exact catalog monitor {dims:?}"
            );
        }

        // 2. Non-catalog monitors fit cleanly inside monitor bounds preferring matching aspect ratio.
        assert_eq!(
            resolve_default_output_size(ExplicitOutputSize::Default, Some((5120, 2880))),
            Some((3840, 2160))
        );
        assert_eq!(
            resolve_default_output_size(ExplicitOutputSize::Default, Some((2880, 1800))),
            Some((2560, 1600))
        );
        assert_eq!(
            resolve_default_output_size(ExplicitOutputSize::Default, Some((1600, 900))),
            Some((1280, 720))
        );

        // 3. Headless/RDP/out-of-bounds/odd monitor probes fall back cleanly to None (title default).
        for invalid in [
            (0, 0),
            (800, 600),
            (1024, 768),
            (1279, 720),
            (2561, 1440),
            (2560, 1441),
            (8192, 4320),
        ] {
            assert_eq!(validate_monitor_dims(invalid.0, invalid.1), None);
            assert_eq!(
                resolve_default_output_size(ExplicitOutputSize::Default, Some(invalid)),
                None
            );
        }
        assert_eq!(
            resolve_default_output_size(ExplicitOutputSize::Default, None),
            None
        );

        // 4. Explicit PEGASUS_RESOLUTION / settings.ini overrides ALWAYS win over monitor auto-match
        //    (e.g. 4K DSR supersampling or PEGASUS_HIDDEN_WINDOW=1 + PEGASUS_RESOLUTION=3840x2160).
        assert_eq!(
            resolve_default_output_size(ExplicitOutputSize::Fixed(3840, 2160), Some((2560, 1440))),
            Some((3840, 2160))
        );
        assert_eq!(
            resolve_default_output_size(ExplicitOutputSize::Fixed(1920, 1080), Some((3840, 2160))),
            Some((1920, 1080))
        );

        // 5. Explicit `resolution = title` / `PEGASUS_RESOLUTION=title` intentionally bypasses auto-match.
        assert_eq!(
            resolve_default_output_size(ExplicitOutputSize::TitleDefault, Some((2560, 1440))),
            None
        );

        // 6. End-to-end SettingSlot activation + F1 display text + boot apply with synthetic monitor.
        let mut slots: Vec<SettingSlot> = SETTING_DEFS
            .iter()
            .map(|spec| SettingSlot::new_empty(spec, None))
            .collect();
        super::activate_initial_slots_with_monitor(
            &mut slots,
            Console::SeriesX,
            Some((2560, 1440)),
        );
        let res_slot = slots
            .iter_mut()
            .find(|s| s.spec.key == "resolution")
            .unwrap();
        assert_eq!(res_slot.auto_default, Some(super::pack_dims(2560, 1440)));
        assert_eq!(res_slot.auto_monitor_dims, Some((2560, 1440)));
        assert_eq!(res_slot.profile_base, None);
        assert_eq!(
            res_slot.override_value(None),
            Some(super::pack_dims(2560, 1440))
        );
        pegasus_core::i18n::set_language(Some("en"));
        assert_eq!(res_slot.display_text(None), "Auto (2560x1440)");
        assert_eq!(res_slot.log_label(None), "auto (2560x1440)");
        // Boot apply overrides title's native 4K block to matched 2560x1440.
        assert_eq!(
            res_slot.apply_value(super::pack_dims(3840, 2160), None),
            Some(super::pack_dims(2560, 1440))
        );
        pegasus_core::i18n::set_language(None);

        // 7. Explicit `resolution = title` in INI bypasses monitor auto-match cleanly.
        let _serial = super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir =
            std::env::temp_dir().join(format!("pegasus_res_title_ini_{}", std::process::id()));
        ensure_test_dir(&dir);
        let ini = dir.join("settings.ini");
        std::fs::write(&ini, "[display]\nresolution = title\n").unwrap();
        super::load(ini.clone());
        assert_eq!(super::requested_resolution(), None);
        {
            let guard = super::lock_runtime();
            let rt = guard.as_ref().unwrap();
            let slot = rt
                .slots
                .iter()
                .find(|s| s.spec.key == "resolution")
                .unwrap();
            assert!(slot.explicit_title_default);
            assert_eq!(slot.auto_default, None);
            assert_eq!(slot.override_value(None), None);
        }

        // 8. Explicit `resolution = 3840x2160` in INI wins over any probed monitor.
        std::fs::write(&ini, "[display]\nresolution = 3840x2160\n").unwrap();
        super::load(ini.clone());
        assert_eq!(super::requested_resolution(), Some((3840, 2160)));

        *super::lock_runtime() = None;
        let _ = std::fs::remove_file(&ini);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn solarius_setting_defaults_off_and_roundtrips_ini() {
        use pegasus_gpu::rt_solarius::{self, SolariusMode};

        let _serial = super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let spec = SETTING_DEFS
            .iter()
            .find(|s| s.key == "solarius_gi")
            .expect("missing solarius_gi setting");

        assert_eq!(spec.target.layer_default(), Some("off"));
        assert_eq!(spec.when, super::SettingWhen::Now);
        assert_eq!(spec.env, Some("PEGASUS_SOLARIUS_GI"));
        assert!(
            super::RESTART_STRIPPED_ENV_VARS.contains(&"PEGASUS_SOLARIUS_GI"),
            "missing PEGASUS_SOLARIUS_GI in RESTART_STRIPPED_ENV_VARS"
        );
        assert_eq!(spec.choices.len(), 3);
        assert_eq!(spec.choices[0].value, 0.0);
        assert_eq!(spec.choices[1].value, 1.0);
        assert_eq!(spec.choices[2].value, 2.0);

        for (raw, expected_val) in [
            ("off", 0.0),
            ("OFF", 0.0),
            ("high", 1.0),
            ("HIGH", 1.0),
            ("2bounce", 1.0),
            ("2-bounce", 1.0),
            ("overdrive", 2.0),
            ("OverDrive", 2.0),
            ("4bounce", 2.0),
            ("4-bounce", 2.0),
        ] {
            let parsed = super::parse_setting_value(spec, raw)
                .flatten()
                .map(|i| spec.choices[i].value);
            assert_eq!(parsed, Some(expected_val), "setting raw={raw}");
            assert_eq!(
                super::parse_env_value(spec, "PEGASUS_SOLARIUS_GI", raw),
                Some(expected_val),
                "env raw={raw}"
            );
        }
        assert_eq!(super::parse_setting_value(spec, "invalid"), None);
        assert_eq!(
            super::parse_env_value(spec, "PEGASUS_SOLARIUS_GI", "invalid"),
            None
        );

        assert_eq!(super::display_choice(spec.target, "off"), "Off");
        assert_eq!(
            super::display_choice(spec.target, "high"),
            "High (2-Bounce)"
        );
        assert_eq!(
            super::display_choice(spec.target, "overdrive"),
            "Overdrive (4-Bounce)"
        );

        let dir = std::env::temp_dir().join(format!("pegasus_solarius_ini_{}", std::process::id()));
        ensure_test_dir(&dir);
        let ini = dir.join("settings.ini");

        // 1. Absent from INI -> defaults to Off and resets global atomic.
        rt_solarius::set_mode(SolariusMode::Overdrive);
        std::fs::write(&ini, "[graphics]\n").unwrap();
        super::load(ini.clone());
        assert_eq!(rt_solarius::mode(), SolariusMode::Off);
        assert!(!rt_solarius::is_active());

        // 2. INI roundtrip for high, overdrive, and off.
        for (token, expected) in [
            ("high", SolariusMode::High),
            ("overdrive", SolariusMode::Overdrive),
            ("off", SolariusMode::Off),
        ] {
            std::fs::write(&ini, format!("[graphics]\nsolarius_gi = {token}\n")).unwrap();
            super::load(ini.clone());
            assert_eq!(rt_solarius::mode(), expected, "load token={token}");
            let guard = super::lock_runtime();
            let rt = guard.as_ref().unwrap();
            let slot = rt
                .slots
                .iter()
                .find(|s| s.spec.key == "solarius_gi")
                .unwrap();
            assert_eq!(
                slot.override_value(None),
                Some(f64::from(expected.as_u8())),
                "slot value token={token}"
            );
            assert_eq!(
                slot.spec.choices[expected.as_u8() as usize].text,
                token,
                "canonical INI choice text"
            );
        }

        // 3. Reset runtime cleanly back to Off.
        std::fs::write(&ini, "[graphics]\n").unwrap();
        super::load(ini.clone());
        assert_eq!(rt_solarius::mode(), SolariusMode::Off);
        *super::lock_runtime() = None;
        let _ = std::fs::remove_file(&ini);
        let _ = std::fs::remove_dir(&dir);
    }
}
