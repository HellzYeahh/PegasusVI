//! PegasusVI settings controller for the title (`pegasus_game::settings`):
//! comment-preserving `settings.ini` persistence, live injection into the title's
//! graphics settings manager, host GPU/layer routing, and the interactive `F1`
//! Settings Menu.
//!
//! Runtime injection lifecycle:
//! 1. Before boot, [`load`] parses `settings.ini` (creating it with defaults if missing),
//!    applies any `PEGASUS_*` startup environment overrides, and configures host-side
//!    subsystems (DLSS/FSR, Frame Generation, Reflex, sharpening, exposure, overlay, i18n).
//! 2. At every `frame_settings_mgr_apply` entry ([`applying`]), active overrides are
//!    stamped directly into the incoming settings block before the engine commits it,
//!    recording the title's native baseline values on first apply.
//! 3. Live in-menu edits to engine-block settings queue an update flag (`PENDING_PUSH`);
//!    on the next frame's `frame_settings_mgr_needs_update` check ([`asking`]), a cloned
//!    block containing the edited fields is submitted through the manager's `set` vtable
//!    slot so the engine commits or triggers a clean frame reset on its own render thread.

mod file; // comment-preserving settings.ini parser/writer
mod menu; // interactive F1 settings menu controller

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard};

use pegasus_game::hooks::SettingsManager as TitleSettingsMgr;
use pegasus_game::settings::{
    BLOCK_SIZE as SETTINGS_BLOCK_BYTES, Kind as FieldKind, SETTINGS as SETTING_DEFS,
    Setting as SettingDef, Target as SettingTarget, When as SettingWhen, is_legacy_ignored_key,
    size as pack_dims, size_of as unpack_dims,
};

// Menu action bits.
pub use self::menu::{BACK, CONFIRM, DOWN, LEFT, NEXT_PAGE, PREV_PAGE, RESTART, RIGHT, TOGGLE, UP};
// Pad and keyboard entry points.
pub use self::menu::{cursor_is_hand, input, input_with_keys, input_with_state, is_open};
// Mouse entry points.
#[cfg(test)]
pub(crate) use self::menu::{CloseHold, SWALLOW_MAX};
pub use self::menu::{on_mouse_down, on_mouse_move, on_mouse_up, on_mouse_wheel, on_right_click};

/// Index into `SettingDef::choices`, or `None` for the title/layer default.
pub(super) type ChoicePick = Option<usize>;

/// Live runtime state of one configurable setting entry.
pub(super) struct SettingSlot {
    pub(super) spec: &'static SettingDef,
    /// Choice saved in `settings.ini`.
    pub(super) saved: ChoicePick,
    /// Choice active during the current run.
    pub(super) active: ChoicePick,
    /// Pending live edit awaiting the next title settings-manager frame poll.
    pub(super) pending_edit: Option<ChoicePick>,
    /// Native value captured from the title's first settings block apply.
    pub(super) baseline: Option<f64>,
    /// Startup environment override `(raw_text, numeric_value)` if present.
    pub(super) env_override: Option<(String, f64)>,
}

impl SettingSlot {
    fn new_empty(def: &'static SettingDef, env_override: Option<(String, f64)>) -> Self {
        Self {
            spec: def,
            saved: None,
            active: None,
            pending_edit: None,
            baseline: None,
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

    /// Effective activation timing considering whether live title hooks, verified global
    /// mirrors, and upscalers are wired.
    pub(super) fn effective_when(
        &self,
        live_hooks: bool,
        sharpen_mirror_live: bool,
    ) -> SettingWhen {
        if self.spec.key == "sharpen_intensity" && (!live_hooks || !sharpen_mirror_live) {
            return SettingWhen::Start("the title reads this setting once, at start");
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
                SettingWhen::Start(
                    "neither DLSS nor FSR is there, or no hook of the title's frame reset",
                )
            }
            other => other,
        }
    }

    /// Non-localized value label for logs and diagnostics.
    pub(super) fn log_label(&self, pick: ChoicePick) -> String {
        if let Some(idx) = pick {
            return self.spec.choices[idx].text.to_owned();
        }
        if let Some(layer_def) = self.spec.target.layer_default() {
            return format!("default ({layer_def})");
        }
        match self.baseline {
            Some(val) => format!("title ({})", self.format_numeric(val)),
            None => String::from("title"),
        }
    }

    /// Localized display label rendered inside the `F1` Settings Menu.
    pub(super) fn display_text(&self, pick: ChoicePick) -> String {
        if let Some(idx) = pick {
            return display_choice(self.spec.target, self.spec.choices[idx].text);
        }
        if let Some(layer_def) = self.spec.target.layer_default() {
            let default_word = pegasus_core::i18n::text("menu.value.default");
            let ours_label = match self.spec.target {
                SettingTarget::Upscaler | SettingTarget::FrameGenerator => {
                    pegasus_core::i18n::text("menu.default.dlss_or_fsr").to_owned()
                }
                _ => display_choice(self.spec.target, layer_def),
            };
            return format!("{default_word} ({ours_label})");
        }
        let title_word = pegasus_core::i18n::text("menu.value.title");
        match self.baseline {
            Some(val) => format!("{title_word} ({})", self.format_numeric(val)),
            None => title_word.to_owned(),
        }
    }

    /// Finds the choice index matching `val` within `1e-4`.
    pub(super) fn choice_for_value(&self, val: f64) -> Option<usize> {
        let choices = self.spec.choices;
        choices
            .iter()
            .position(|choice| (choice.value - val).abs() < 1e-4)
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
        let choices = self.spec.choices;
        if let Some(choice) = choices.iter().find(|c| (c.value - val).abs() < 1e-4) {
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

/// Process-wide settings store guarded by [`RUNTIME_STATE`].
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

/// Lock-free indicator polled on every title frame before acquiring [`RUNTIME_STATE`].
pub(super) static PENDING_PUSH: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
pub(super) static TEST_STATE_SERIAL: Mutex<()> = Mutex::new(());

fn lock_runtime() -> MutexGuard<'static, Option<SettingsRuntime>> {
    RUNTIME_STATE.lock().unwrap_or_else(|err| err.into_inner())
}

fn parse_dimensions(raw: &str) -> Option<(u32, u32)> {
    let trimmed = raw.trim();
    let (ws, hs) = trimmed.split_once(['x', 'X'])?;
    let w = ws.trim().parse::<u32>().ok()?.clamp(16, 16384);
    let h = hs.trim().parse::<u32>().ok()?.clamp(16, 16384);
    Some((w, h))
}

fn parse_console_profile(raw: &str) -> Option<f64> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "x" | "series-x" | "series x" | "seriesx" | "xbox series x" => Some(0.0),
        "1" | "s" | "series-s" | "series s" | "seriess" | "xbox series s" => Some(1.0),
        _ => None,
    }
}

fn parse_bool_word(raw: &str) -> Option<f64> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "no" | "off" => Some(0.0),
        "1" | "true" | "yes" | "on" => Some(1.0),
        _ => None,
    }
}

/// Checks whether Full RT (`pegasus_gpu::fullrt`) is requested via `PEGASUS_FULL_RT`
/// or `full_rt` in `settings.ini`. Runs before shader translation starts.
pub fn full_rt_asked(path: &Path) -> bool {
    if let Some(flag) = pegasus_core::env::var("PEGASUS_FULL_RT")
        .ok()
        .as_deref()
        .and_then(parse_bool_word)
    {
        return flag >= 0.5;
    }
    startup_toggle(path, "full_rt")
}

fn startup_toggle(path: &Path, name: &str) -> bool {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return false;
    };
    startup_toggle_in(&raw, name)
}

fn startup_toggle_in(raw: &str, name: &str) -> bool {
    let doc = file::IniDoc::from_str(raw);
    let mut enabled = false;
    for pair in doc.pairs() {
        if pair.name == name {
            enabled = parse_bool_word(pair.val).is_some_and(|v| v >= 0.5);
        }
    }
    enabled
}

/// Resolve the saved composite preference before the replacement catalog opens.
pub fn local_exposure_disabled(path: &Path) -> bool {
    startup_toggle(path, "disable_local_exposure")
}

/// Locks the Full RT enablement state prior to title startup and returns whether it is active.
pub fn fix_full_rt(path: &Path) -> bool {
    pegasus_gpu::fullrt::ask(full_rt_asked(path));
    pegasus_gpu::fullrt::on()
}

fn full_rt_forced_dial(setting_key: &str) -> Option<f64> {
    if !pegasus_gpu::fullrt::dials() {
        return None;
    }
    pegasus_gpu::fullrt::DIALS
        .iter()
        .find(|(k, _)| *k == setting_key)
        .map(|(_, val)| *val)
}

/// Resolves a textual INI value into a `ChoicePick` (`Some(None)` = explicit `default`,
/// `Some(Some(idx))` = matching choice index, `None` = unrecognized).
fn parse_setting_value(spec: &SettingDef, raw: &str) -> Option<ChoicePick> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("default") {
        let default_pick: ChoicePick = None;
        return Some(default_pick);
    }
    let choices = spec.choices;
    if spec.key == "frame_rate"
        && (trimmed.eq_ignore_ascii_case("uncapped")
            || trimmed.eq_ignore_ascii_case("unlocked")
            || trimmed.eq_ignore_ascii_case("0 (Uncapped)"))
    {
        return choices.iter().position(|c| c.value == 0.0).map(Some);
    }
    if spec.key == "directional_shadow_quality" {
        let alias = match trimmed.to_ascii_lowercase().as_str() {
            "low" => Some("1280"),
            "medium" => Some("1536"),
            "high" => Some("2048"),
            "ultra" => Some("4096"),
            _ => None,
        };
        if let Some(target_text) = alias {
            return choices.iter().position(|c| c.text == target_text).map(Some);
        }
    }
    if spec.key == "shadow_alpha_shadow_quality" {
        let alias = match trimmed.to_ascii_lowercase().as_str() {
            "low" | "1/4" => Some("quarter"),
            "medium" | "1/2" => Some("half"),
            "high" | "ultra" | "3" => Some("full"),
            _ => None,
        };
        if let Some(target_text) = alias {
            return choices.iter().position(|c| c.text == target_text).map(Some);
        }
    }
    if matches!(
        spec.key,
        "directional_screen_space_shadow_quality" | "world_height_shadow_quality"
    ) {
        let clamped_val = match trimmed.to_ascii_lowercase().as_str() {
            "off" | "0" | "0%" | "0.0" => Some(0.0),
            "25%" | "0.25" => Some(0.25),
            "50%" | "0.5" => Some(0.5),
            "75%" | "0.75" => Some(0.75),
            "100%" | "1" | "1.0" | "2" | "3" => Some(1.0),
            _ => None,
        };
        if let Some(v) = clamped_val {
            return choices
                .iter()
                .position(|c| (c.value - v).abs() < 1e-4)
                .map(Some);
        }
    }
    if matches!(spec.key, "reflection_quality" | "lighting_quality")
        && matches!(
            trimmed.to_ascii_lowercase().as_str(),
            "medium" | "ultra" | "2" | "3"
        )
    {
        return choices.iter().position(|c| c.text == "high").map(Some);
    }
    if matches!(
        spec.key,
        "subsurface_scatter_quality" | "decal_quality" | "fur_display_quality"
    ) {
        let alias = match trimmed.to_ascii_lowercase().as_str() {
            "medium" | "1" => Some("low"),
            "ultra" | "3" => Some("high"),
            _ => None,
        };
        if let Some(target_text) = alias {
            return choices.iter().position(|c| c.text == target_text).map(Some);
        }
    }
    if matches!(
        spec.key,
        "alpha_transmission"
            | "shadow_grass_shadows"
            | "water_lighting_quality"
            | "rt_directional_shadows"
            | "rt_local_shadows"
    ) {
        let alias = match trimmed.to_ascii_lowercase().as_str() {
            "low" => Some("off"),
            "medium" | "high" | "ultra" | "2" | "3" => Some("on"),
            _ => None,
        };
        if let Some(target_text) = alias {
            return choices.iter().position(|c| c.text == target_text).map(Some);
        }
    }
    if spec.key == "imposter_quality"
        && matches!(trimmed.to_ascii_lowercase().as_str(), "medium" | "1")
    {
        return choices.iter().position(|c| c.text == "low").map(Some);
    }
    if spec.key == "lod_scale"
        && let Ok(val) = trimmed.parse::<f64>()
        && val.is_finite()
        && val > 2.0
    {
        tracing::info!(
            requested = val,
            clamped = 2.0,
            "settings: clamping lod_scale > 2.0 to 2.0 to prevent out-of-bubble LOD/bridge pop-in"
        );
        return choices
            .iter()
            .position(|c| (c.value - 2.0).abs() < 1e-4)
            .map(Some);
    }
    if spec.key == "sharpen_intensity"
        && let Ok(val) = trimmed.parse::<f64>()
        && (0.0..=2.0).contains(&val)
    {
        let clamped = val.clamp(0.0, 1.0);
        return choices
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                (a.value - clamped)
                    .abs()
                    .total_cmp(&(b.value - clamped).abs())
            })
            .map(|(i, _)| Some(i));
    }
    if spec.key == "render_resolution" && trimmed.eq_ignore_ascii_case("auto (upscaler)") {
        return choices.iter().position(|c| c.value == 0.0).map(Some);
    }
    if spec.key == "upscaler_mode" {
        if trimmed.eq_ignore_ascii_case("dlaa") || trimmed.eq_ignore_ascii_case("native (dlaa)") {
            return choices
                .iter()
                .position(|c| (c.value - 1.0).abs() < 1e-4)
                .map(Some);
        }
        if trimmed.eq_ignore_ascii_case("ultra_performance") {
            return choices
                .iter()
                .position(|c| c.text.eq_ignore_ascii_case("ultra performance"))
                .map(Some);
        }
    }
    if spec.target == SettingTarget::ConsoleProfile
        && let Some(profile_val) = parse_console_profile(trimmed)
    {
        return choices
            .iter()
            .position(|c| (c.value - profile_val).abs() < 1e-4)
            .map(Some);
    }
    if choices.len() == 2
        && choices[0].text == "off"
        && choices[1].text == "on"
        && let Some(flag) = parse_bool_word(trimmed)
    {
        return choices
            .iter()
            .position(|c| (c.value - flag).abs() < 1e-4)
            .map(Some);
    }
    if let Some(exact_idx) = choices
        .iter()
        .position(|choice| choice.text.eq_ignore_ascii_case(trimmed))
    {
        return Some(Some(exact_idx));
    }
    let numeric = trimmed.parse::<f64>().ok()?;
    choices
        .iter()
        .position(|choice| (choice.value - numeric).abs() < 1e-4)
        .map(Some)
}

fn find_choice_by_text(spec: &SettingDef, needle: &str) -> Option<f64> {
    let choices = spec.choices;
    choices
        .iter()
        .find(|choice| choice.text.eq_ignore_ascii_case(needle))
        .map(|choice| choice.value)
}

/// Reads and validates a startup `PEGASUS_*` environment override for `spec`.
fn read_env_override(spec: &SettingDef) -> Option<(String, f64)> {
    let (var_name, raw_val) = if spec.target == SettingTarget::ConsoleProfile {
        if let Ok(v) = pegasus_core::env::var("PEGASUS_CONSOLE_PROFILE") {
            ("PEGASUS_CONSOLE_PROFILE", v)
        } else if let Ok(v) = pegasus_core::env::var("PEGASUS_CONSOLE") {
            ("PEGASUS_CONSOLE", v)
        } else if let Ok(v) = pegasus_core::env::var("PEGASUS_SERIES_S") {
            ("PEGASUS_SERIES_S", v)
        } else {
            return None;
        }
    } else {
        let name = spec.env?;
        (name, pegasus_core::env::var(name).ok()?)
    };

    let trimmed = raw_val.trim();
    let parsed = match spec.target {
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
        SettingTarget::UpscalerScale => {
            if trimmed.eq_ignore_ascii_case("native")
                || trimmed.eq_ignore_ascii_case("dlaa")
                || trimmed.eq_ignore_ascii_case("native (dlaa)")
            {
                Some(1.0)
            } else if trimmed.eq_ignore_ascii_case("quality") {
                Some(2.0 / 3.0)
            } else if trimmed.eq_ignore_ascii_case("balanced") {
                Some(0.58)
            } else if trimmed.eq_ignore_ascii_case("performance") {
                Some(0.5)
            } else if trimmed.eq_ignore_ascii_case("ultra performance")
                || trimmed.eq_ignore_ascii_case("ultra_performance")
            {
                Some(1.0 / 3.0)
            } else {
                str::parse::<f64>(trimmed)
                    .ok()
                    .filter(|val| (0.33..=1.0).contains(val))
            }
        }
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
                str::parse::<u32>(trimmed)
                    .ok()
                    .filter(|val| (min_bound..=1000).contains(val))
                    .map(f64::from)
            }
        }
        SettingTarget::Upscaler | SettingTarget::FrameGenerator => match trimmed {
            "0" if spec.target == SettingTarget::Upscaler => Some(0.0),
            "1" | "2" => str::parse::<f64>(trimmed).ok(),
            other => find_choice_by_text(spec, other),
        },
        SettingTarget::Sharpening => {
            if trimmed.eq_ignore_ascii_case("off") {
                Some(0.0)
            } else {
                str::parse::<f64>(trimmed)
                    .ok()
                    .filter(|val| (0.0..=1.0).contains(val))
            }
        }
        SettingTarget::Exposure => {
            if trimmed.eq_ignore_ascii_case("off") {
                Some(0.0)
            } else {
                str::parse::<f64>(trimmed)
                    .ok()
                    .filter(|val| (-2.0..=2.0).contains(val))
            }
        }
        SettingTarget::Reflex => find_choice_by_text(spec, trimmed),
        SettingTarget::FrameGenerationEnabled
        | SettingTarget::RayReconstruction
        | SettingTarget::FullRt
        | SettingTarget::DisableLocalExposure
        | SettingTarget::HighVramResident => parse_bool_word(trimmed),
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
                parse_bool_word(trimmed).or_else(|| parse_console_profile(trimmed))
            } else {
                parse_console_profile(trimmed)
            }
        }
        SettingTarget::OutputSize { .. } => find_choice_by_text(spec, trimmed),
        SettingTarget::TextureDetail => match trimmed {
            "0" | "1" | "2" => str::parse::<f64>(trimmed).ok(),
            other => find_choice_by_text(spec, other),
        },
        SettingTarget::Language => {
            if trimmed.eq_ignore_ascii_case("auto") || trimmed.eq_ignore_ascii_case("system") {
                Some(-1.0)
            } else {
                pegasus_core::i18n::language_tag(trimmed)
                    .and_then(|tag| find_choice_by_text(spec, tag))
            }
        }
        SettingTarget::PerfOverlay => {
            parse_bool_word(trimmed).or_else(|| find_choice_by_text(spec, trimmed))
        }
        SettingTarget::OverlayStyle => match trimmed {
            "0" | "1" | "2" => str::parse::<f64>(trimmed).ok(),
            other => find_choice_by_text(spec, other),
        },
    };

    match parsed {
        Some(numeric) => Some((trimmed.to_owned(), numeric)),
        None => {
            tracing::warn!(
                var = var_name,
                value = raw_val,
                "ignoring unrecognized startup environment setting override"
            );
            None
        }
    }
}

/// Applies a host-layer setting immediately to `pegasus-gpu` or `pegasus-core`.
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
        | SettingTarget::DisableLocalExposure
        | SettingTarget::ConsoleProfile => {}
        SettingTarget::Upscaler => pegasus_gpu::dlss::request_backend(value.map(|v| v as u32)),
        SettingTarget::UpscalerModel => pegasus_gpu::dlss::ask_model(value.map(|v| v as u32)),
        SettingTarget::RayReconstruction => {
            pegasus_gpu::dlss::ask_ray_reconstruction(value.is_some_and(|v| v >= 0.5));
        }
        SettingTarget::FullRt => {
            pegasus_gpu::fullrt::ask(value.is_some_and(|v| v >= 0.5));
        }
        SettingTarget::UpscalerScale => pegasus_gpu::dlss::ask_scale(value.unwrap_or(0.5)),
        SettingTarget::Sharpening => pegasus_gpu::sharpen::ask(value.unwrap_or(0.0)),
        SettingTarget::Exposure => pegasus_gpu::planes::ask_exposure(value.unwrap_or(0.0)),
        SettingTarget::FrameGenerator => {
            pegasus_gpu::dlssfg::ask_generator(value.map(|v| v as u32));
        }
        SettingTarget::TextureDetail => {
            pegasus_gpu::cardmem::ask_texture_drop(value.unwrap_or(0.0) as u32);
        }
        SettingTarget::HighVramResident => {
            pegasus_gpu::resident::set_requested(value.is_some_and(|v| v >= 0.5));
        }
        SettingTarget::Language => {
            const LANG_TAGS: [&str; 7] = ["en", "de", "fr", "pl", "tr", "zh-CN", "zh-TW"];
            let tag = match value {
                Some(v) if v >= 0.0 => LANG_TAGS.get(v as usize).copied(),
                _ => None,
            };
            pegasus_core::i18n::set_language(tag);
        }
        SettingTarget::PerfOverlay => {
            if let Some(v) = value {
                pegasus_gpu::overlay::perf::set_shown(v >= 0.5);
            }
        }
        SettingTarget::OverlayStyle => {
            if let Some(v) = value {
                let s = match v.round() as i32 {
                    0 => pegasus_gpu::overlay::perf::OverlayStyle::Simple,
                    1 => pegasus_gpu::overlay::perf::OverlayStyle::Medium,
                    _ => pegasus_gpu::overlay::perf::OverlayStyle::Extended,
                };
                pegasus_gpu::overlay::perf::set_style(s);
            }
        }
        SettingTarget::Field { .. } | SettingTarget::OutputSize { .. } => {}
    }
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

pub(super) fn display_choice(target: SettingTarget, text: &str) -> String {
    if target == SettingTarget::Language {
        return pegasus_core::i18n::language_name(text)
            .unwrap_or(text)
            .to_owned();
    }
    if target == SettingTarget::RenderResolution && text == "auto" {
        return pegasus_core::i18n::text("menu.choice.auto_upscaler").to_owned();
    }
    if target == SettingTarget::ConsoleProfile {
        return match text {
            "series-x" => pegasus_core::i18n::text("menu.choice.series_x").to_owned(),
            "series-s" => pegasus_core::i18n::text("menu.choice.series_s").to_owned(),
            _ => text.to_owned(),
        };
    }
    if text.eq_ignore_ascii_case("dlss") {
        return "DLSS".to_owned();
    }
    if text.eq_ignore_ascii_case("fsr") {
        return "FSR".to_owned();
    }
    let key = match text {
        "off" => Some("menu.choice.off"),
        "on" => Some("menu.choice.on"),
        "low" => Some("menu.choice.low"),
        "simple" => Some("menu.choice.simple"),
        "medium" => Some("menu.choice.medium"),
        "extended" => Some("menu.choice.extended"),
        "high" => Some("menu.choice.high"),
        "ultra" => Some("menu.choice.ultra"),
        "extreme" => Some("menu.choice.extreme"),
        "quarter" => Some("menu.choice.quarter"),
        "half" => Some("menu.choice.half"),
        "native" => Some("menu.choice.native_dlaa"),
        "quality" => Some("menu.choice.quality"),
        "balanced" => Some("menu.choice.balanced"),
        "performance" => Some("menu.choice.performance"),
        "ultra performance" => Some("menu.choice.ultra_performance"),
        "unlocked" => Some("menu.choice.unlocked"),
        "boost" => Some("menu.choice.boost"),
        "full" => Some("menu.choice.full"),
        "1 level down" => Some("menu.choice.1_level_down"),
        "2 levels down" => Some("menu.choice.2_levels_down"),
        "auto" => Some("menu.choice.auto"),
        "cnn" => Some("menu.choice.cnn"),
        "transformer" => Some("menu.choice.transformer"),
        _ => None,
    };
    key.map_or_else(
        || text.to_owned(),
        |k| pegasus_core::i18n::text(k).to_owned(),
    )
}

/// Returns the localized status line for `spec` in the `F1` Settings Menu footer.
pub(super) fn status_of(spec: &SettingDef) -> String {
    if let Some(forced) = full_rt_forced_dial(spec.key) {
        let choices = spec.choices;
        let label = choices
            .iter()
            .find(|c| (c.value - forced).abs() < 1e-4)
            .map_or_else(
                || forced.to_string(),
                |c| display_choice(spec.target, c.text),
            );
        return pegasus_core::i18n::format("status.full_rt_dial", &[&label]);
    }
    layer_status(spec.target)
}

fn layer_status(dest: SettingTarget) -> String {
    match dest {
        SettingTarget::Reflex => pegasus_gpu::reflex::status_text(),
        SettingTarget::FrameGenerationEnabled
        | SettingTarget::FrameGeneration
        | SettingTarget::FrameGenerator => pegasus_gpu::dlssfg::status_text(),
        SettingTarget::RenderResolution
        | SettingTarget::Upscaler
        | SettingTarget::UpscalerModel
        | SettingTarget::UpscalerScale => pegasus_gpu::dlss::status_text(),
        SettingTarget::RayReconstruction => pegasus_gpu::dlss::ray_reconstruction_status(),
        SettingTarget::FullRt => pegasus_gpu::fullrt::status_text(),
        SettingTarget::Sharpening => pegasus_gpu::sharpen::status_text(),
        SettingTarget::Exposure => pegasus_gpu::planes::exposure_status(),
        SettingTarget::TextureDetail => pegasus_gpu::cardmem::mip_drop_status(),
        SettingTarget::HighVramResident => pegasus_gpu::resident::status_text(),
        SettingTarget::ConsoleProfile
        | SettingTarget::DisableLocalExposure
        | SettingTarget::Language
        | SettingTarget::PerfOverlay
        | SettingTarget::OverlayStyle
        | SettingTarget::Field { .. }
        | SettingTarget::OutputSize { .. } => String::new(),
    }
}

/// Reads `console_profile` from `settings.ini` prior to full settings load.
pub fn console_profile_from_file(path: &Path) -> Option<crate::console::Console> {
    let raw = std::fs::read_to_string(path).ok()?;
    let doc = file::IniDoc::from_str(&raw);
    let mut picked = None;
    for pair in doc.pairs() {
        if pair.name == "console_profile" {
            let trimmed = pair.val.trim();
            if trimmed.eq_ignore_ascii_case("default") {
                picked = None;
            } else if let Some(val) = parse_console_profile(trimmed) {
                picked = Some(if val >= 0.5 {
                    crate::console::Console::SeriesS
                } else {
                    crate::console::Console::SeriesX
                });
            }
        }
    }
    picked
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
    "PEGASUS_FULL_RT",
    "PEGASUS_FRAME_GENERATION",
    "PEGASUS_FRAME_GENERATOR",
    "PEGASUS_CONSOLE_PROFILE",
    "PEGASUS_SERIES_S",
    "PEGASUS_CONSOLE",
    "PEGASUS_LANGUAGE",
    "PEGASUS_PERF_OVERLAY",
    "PEGASUS_OVERLAY_STYLE",
    "PEGASUS_TEXTURE_DETAIL",
    "PEGASUS_HIGH_VRAM_RESIDENT",
    "PEGASUS_SHARPENING",
    "PEGASUS_EXPOSURE",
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
];

/// Filters CLI arguments for [`save_and_restart`], stripping `--console` / `--lang` flags
/// (before `--`) so saved `console_profile` and `language` take effect cleanly.
pub fn filter_restart_args<I: IntoIterator<Item = std::ffi::OsString>>(
    args: I,
) -> Vec<std::ffi::OsString> {
    let mut filtered = Vec::new();
    let mut iter = args.into_iter();
    let mut after_double_dash = false;
    while let Some(arg) = iter.next() {
        if after_double_dash {
            filtered.push(arg);
            continue;
        }
        let text = arg.to_string_lossy();
        if text == "--" {
            after_double_dash = true;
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

fn build_restart_command(exe: &Path, args: &[std::ffi::OsString]) -> std::process::Command {
    let mut command = std::process::Command::new(exe);
    command.args(args);
    for var in RESTART_STRIPPED_ENV_VARS {
        command.env_remove(var);
    }
    command
}

#[cfg(not(test))]
fn trigger_restart_shutdown(exe: PathBuf, args: Vec<std::ffi::OsString>) {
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
            {
                use std::io::Write;
                let _ = std::io::stdout().flush();
                let _ = std::io::stderr().flush();
            }
        }),
    );
}

#[cfg(test)]
pub(super) static LAST_RESTART_CAPTURE: Mutex<Option<(PathBuf, Vec<std::ffi::OsString>)>> =
    Mutex::new(None);

#[cfg(test)]
fn trigger_restart_shutdown(exe: PathBuf, args: Vec<std::ffi::OsString>) {
    assert!(
        RUNTIME_STATE.try_lock().is_ok(),
        "RUNTIME_STATE mutex must not be locked during restart shutdown"
    );
    let _cmd = build_restart_command(&exe, &args);
    *LAST_RESTART_CAPTURE
        .lock()
        .unwrap_or_else(|err| err.into_inner()) = Some((exe, args));
}

/// Flushes `settings.ini` to disk, hides overlays / unlocks cursor, and hands off a clean
/// replacement launch + process termination to [`crate::modules::lifecycle::end_title`].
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

/// Flushes `settings.ini` to disk, spawns a clean replacement instance without user-setting
/// override env vars (preserving structural paths like `PEGASUS_DATA_DIR`), and exits cleanly
/// off the calling thread via [`crate::modules::lifecycle::end_title`].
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

/// Returns the explicitly requested output resolution `(width, height)` from
/// `PEGASUS_RESOLUTION` or `settings.ini`, or `None` when left at default.
pub fn requested_resolution() -> Option<(u32, u32)> {
    let guard = lock_runtime();
    let rt = guard.as_ref()?;
    for slot in &rt.slots {
        if matches!(slot.spec.target, SettingTarget::OutputSize { .. }) {
            if let Some(val) = slot.effective_value() {
                return Some(unpack_dims(val));
            }
        }
    }
    None
}

/// Loads `settings.ini` from `ini_path` (creating a commented template if absent),
/// merges startup `PEGASUS_*` overrides, applies host-layer settings, and arms the `F1` menu.
pub fn load(ini_path: PathBuf) {
    let raw_text = match std::fs::read_to_string(&ini_path) {
        Ok(content) => content,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let template = file::generate_default_ini();
            if let Err(write_err) = write_ini_atomic(&ini_path, &template) {
                tracing::warn!(
                    path = %ini_path.display(),
                    error = %write_err,
                    "unable to create default settings.ini; using in-memory defaults"
                );
            } else {
                println!("settings       created default {}", ini_path.display());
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
    };

    let doc = file::IniDoc::from_str(&raw_text);
    let mut slots: Vec<SettingSlot> = SETTING_DEFS
        .iter()
        .map(|spec| SettingSlot::new_empty(spec, read_env_override(spec)))
        .collect();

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
        match parse_setting_value(slot.spec, pair.val) {
            Some(pick) => {
                slot.saved = pick;
                if slot.spec.key == "frame_generation" && pick.is_some() {
                    legacy_fg_implied = Some(true);
                }
            }
            None => tracing::warn!(
                path = %ini_path.display(),
                line = pair.line_no,
                key = pair.name,
                value = pair.val,
                allowed = %file::describe_choices(slot.spec),
                "ignoring invalid settings.ini value"
            ),
        }
    }

    if !explicit_fg_toggle
        && legacy_fg_implied == Some(true)
        && let Some(toggle_slot) = slots
            .iter_mut()
            .find(|s| s.spec.target == SettingTarget::FrameGenerationEnabled)
    {
        toggle_slot.saved = Some(1);
    }

    let fg_env_info = slots
        .iter()
        .position(|s| s.spec.target == SettingTarget::FrameGeneration)
        .and_then(|idx| slots[idx].env_override.clone().map(|pair| (idx, pair)));
    if let Some((fg_idx, (raw_env, numeric))) = fg_env_info {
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

    for slot in &mut slots {
        slot.active = slot
            .env_override
            .as_ref()
            .and_then(|(_, val)| slot.choice_for_value(*val))
            .or(slot.saved);
        if slot.spec.target == SettingTarget::ConsoleProfile && slot.active.is_none() {
            let is_series_s = pegasus_gpu::console::current() == crate::console::Console::SeriesS;
            slot.active = Some(usize::from(is_series_s));
        }
        if slot.spec.key == "frame_rate" {
            let eff = slot.effective_value();
            pegasus_gpu::frame::set_uncapped(eff.is_some_and(|v| v == 0.0));
            if let Some(rate) = eff {
                pegasus_gpu::frame::set_target_fps(rate as u32);
            }
        }
        let env_locks_overlay = (slot.spec.target == SettingTarget::PerfOverlay
            && pegasus_core::env::is_set("PEGASUS_PERF_OVERLAY"))
            || (slot.spec.target == SettingTarget::OverlayStyle
                && pegasus_core::env::is_set("PEGASUS_OVERLAY_STYLE"));
        if !env_locks_overlay
            && (slot.spec.target != SettingTarget::Language || slot.effective_value().is_some())
        {
            apply_layer_target(slot.spec.target, slot.effective_value());
        }
    }
    sync_frame_generation(&slots);

    let configured_summary: Vec<String> = slots
        .iter()
        .filter(|s| s.saved.is_some())
        .map(|s| format!("{}={}", s.spec.key, s.log_label(s.saved)))
        .collect();
    let env_summary: Vec<String> = slots
        .iter()
        .filter_map(|s| {
            s.env_override.as_ref().map(|(raw, _)| {
                format!("{}={raw} ({})", s.spec.key, s.spec.env.unwrap_or_default())
            })
        })
        .collect();

    let total_slots = slots.len();
    let cfg_desc = if configured_summary.is_empty() {
        String::from("all options at default")
    } else {
        format!(
            "{}/{total_slots} active: {}",
            configured_summary.len(),
            configured_summary.join(", ")
        )
    };
    let env_desc = if env_summary.is_empty() {
        String::new()
    } else {
        format!("; env overrides: {}", env_summary.join(", "))
    };
    println!(
        "settings       {}: {cfg_desc}{env_desc}",
        ini_path.display()
    );

    for slot in slots
        .iter()
        .filter(|s| matches!(s.spec.target, SettingTarget::OutputSize { .. }))
    {
        let origin = match (&slot.env_override, slot.active) {
            (Some((_, val)), _) => {
                format!(
                    "{} via {}",
                    slot.format_numeric(*val),
                    slot.spec.env.unwrap_or_default()
                )
            }
            (None, Some(idx)) => {
                format!("{} via {}", slot.spec.choices[idx].text, ini_path.display())
            }
            (None, None) => String::from("title saved default"),
        };
        println!("resolution     output target for this session: {origin}");
    }

    let default_menu = menu::MenuState::default();
    let mut runtime = SettingsRuntime {
        path: ini_path,
        doc,
        slots,
        menu: default_menu,
        mgr_hooks: None,
        live_hooks: false,
        sharpen_mirror_addr: None,
        first_apply_seen: false,
    };
    menu::maybe_auto_open(&mut runtime);
    *lock_runtime() = Some(runtime);

    #[cfg(windows)]
    {
        let msg_handler = crate::modules::gameinput::mouse::handle_window_message;
        pegasus_gpu::on_presenter_message(Some(msg_handler));
    }
    pegasus_gpu::diag_snapshot::register_hle_provider(capture_hle_diag_state);
}

/// Captures a sanitized HLE state snapshot (active `settings.ini` + `controls.ini`
/// values and live Scaleform prompt telemetry, zero personal file paths) for `F10` diagnostics.
fn capture_hle_diag_state() -> pegasus_gpu::diag_snapshot::HleStateSnapshot {
    let settings = if let Some(rt) = lock_runtime().as_ref() {
        rt.slots
            .iter()
            .map(|slot| {
                let val = if let Some((raw_env, _)) = &slot.env_override {
                    format!("{raw_env} (env)")
                } else {
                    slot.log_label(slot.active)
                };
                (slot.spec.key.to_owned(), val)
            })
            .collect()
    } else {
        Vec::new()
    };

    let controls = crate::modules::gameinput::mouse::controls_snapshot();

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

/// Atomically mirrors `sharpen_intensity` into the verified retail `g_SharpenStrength` global.
///
/// # Safety
/// `addr` must point to a valid 4-byte-aligned `f32` global inside the mapped title image.
unsafe fn write_sharpen_mirror(addr: usize, val: f64) {
    let bits = (val as f32).to_bits();
    // SAFETY: Caller supplies verified 4-byte-aligned BSS address `0x14AB46804`.
    let slot = unsafe { AtomicU32::from_ptr(addr as *mut u32) };
    slot.store(bits, Ordering::Release);
}

/// Re-renders an already-open `F1` menu after late subsystem initialization
/// (for example `dlss::prepare()` / `render_phases()` when `PEGASUS_START_MENU` is set).
pub fn refresh_menu() {
    if let Some(rt) = lock_runtime().as_ref() {
        menu::refresh_if_open(rt);
    }
}

#[cfg(feature = "diagnostics")]
mod diag {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    use pegasus_game::hooks::SettingsManager as TitleSettingsMgr;

    static MGR_META: OnceLock<&'static TitleSettingsMgr> = OnceLock::new();
    static UPDATE_CALLS: AtomicU64 = AtomicU64::new(0);
    static CONDITION_POLLS: AtomicU64 = AtomicU64::new(0);
    static BUSY_PENDING: AtomicU64 = AtomicU64::new(0);
    static BUSY_RESTART: AtomicU64 = AtomicU64::new(0);
    static POLLS_WITH_EDIT: AtomicU64 = AtomicU64::new(0);
    static DEFERRED_BY_FLAG: AtomicU64 = AtomicU64::new(0);
    static PUSH_ATTEMPTS: AtomicU64 = AtomicU64::new(0);
    static PUSH_NOOPS: AtomicU64 = AtomicU64::new(0);

    pub(super) fn install(mgr: &'static TitleSettingsMgr) {
        let _ = MGR_META.set(mgr);
        pegasus_gpu::on_report(emit_report);
    }

    /// # Safety
    /// `mgr_ptr` must be a live title settings manager pointer.
    pub(super) unsafe fn on_update_entry(mgr_ptr: usize) {
        UPDATE_CALLS.fetch_add(1, Ordering::Relaxed);
        let Some(meta) = MGR_META.get() else {
            return;
        };
        // SAFETY: Caller supplies a valid manager instance; flag offsets come from `meta`.
        let (has_pending, has_restart) = unsafe {
            (
                (mgr_ptr.wrapping_add(meta.pending_flag_at) as *const u8).read() != 0,
                (mgr_ptr.wrapping_add(meta.restart_flag_at) as *const u8).read() != 0,
            )
        };
        if has_pending {
            BUSY_PENDING.fetch_add(1, Ordering::Relaxed);
        }
        if has_restart {
            BUSY_RESTART.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn note_poll() {
        CONDITION_POLLS.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn note_edit_waiting() {
        POLLS_WITH_EDIT.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn note_deferred() {
        DEFERRED_BY_FLAG.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn note_push(accepted: bool) {
        PUSH_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
        if !accepted {
            PUSH_NOOPS.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn emit_report() {
        let updates = UPDATE_CALLS.swap(0, Ordering::Relaxed);
        let polls = CONDITION_POLLS.swap(0, Ordering::Relaxed);
        let pending = BUSY_PENDING.swap(0, Ordering::Relaxed);
        let restart = BUSY_RESTART.swap(0, Ordering::Relaxed);
        let waiting = POLLS_WITH_EDIT.swap(0, Ordering::Relaxed);
        let deferred = DEFERRED_BY_FLAG.swap(0, Ordering::Relaxed);
        let pushed = PUSH_ATTEMPTS.swap(0, Ordering::Relaxed);
        let noops = PUSH_NOOPS.swap(0, Ordering::Relaxed);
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

/// Reads one scalar field from a `SETTINGS_BLOCK_BYTES` title settings block.
///
/// # Safety
/// `block_ptr` must be valid for reads across `SETTINGS_BLOCK_BYTES`.
unsafe fn read_block_field(block_ptr: *const u8, offset: usize, kind: FieldKind) -> f64 {
    // SAFETY: Caller guarantees `offset` lies within the live settings block.
    unsafe {
        let field_ptr = block_ptr.add(offset);
        match kind {
            FieldKind::Bool => f64::from(field_ptr.read()),
            FieldKind::U32 => f64::from(field_ptr.cast::<u32>().read_unaligned()),
            FieldKind::I32 => f64::from(field_ptr.cast::<i32>().read_unaligned()),
            FieldKind::F32 => f64::from(field_ptr.cast::<f32>().read_unaligned()),
        }
    }
}

/// Writes one scalar field into a mutable `SETTINGS_BLOCK_BYTES` title settings block.
///
/// # Safety
/// `block_ptr` must be valid for writes across `SETTINGS_BLOCK_BYTES`.
unsafe fn write_block_field(block_ptr: *mut u8, offset: usize, kind: FieldKind, val: f64) {
    // SAFETY: Caller guarantees `offset` lies within the mutable settings block.
    unsafe {
        let field_ptr = block_ptr.add(offset);
        match kind {
            FieldKind::Bool => field_ptr.write(u8::from(val != 0.0)),
            FieldKind::U32 => field_ptr.cast::<u32>().write_unaligned(val as u32),
            FieldKind::I32 => field_ptr.cast::<i32>().write_unaligned(val as i32),
            FieldKind::F32 => field_ptr.cast::<f32>().write_unaligned(val as f32),
        }
    }
}

/// Reads a title-backed setting from `block_ptr`, returning `None` for layer-only targets.
///
/// # Safety
/// Same requirements as [`read_block_field`].
unsafe fn read_target_from_block(block_ptr: *const u8, dest: SettingTarget) -> Option<f64> {
    // SAFETY: Field offsets are validated against the title build table.
    unsafe {
        match dest {
            SettingTarget::Field { at, kind } => Some(read_block_field(block_ptr, at, kind)),
            SettingTarget::OutputSize {
                width_at,
                height_at,
            } => {
                let w = read_block_field(block_ptr, width_at, FieldKind::U32) as u32;
                let h = read_block_field(block_ptr, height_at, FieldKind::U32) as u32;
                Some(pack_dims(w, h))
            }
            _ => None,
        }
    }
}

/// Writes a title-backed setting into `block_ptr` (no-op for layer-only targets).
///
/// # Safety
/// Same requirements as [`write_block_field`].
unsafe fn write_target_to_block(block_ptr: *mut u8, dest: SettingTarget, val: f64) {
    // SAFETY: Field offsets are validated against the title build table.
    unsafe {
        match dest {
            SettingTarget::Field { at, kind } => write_block_field(block_ptr, at, kind, val),
            SettingTarget::OutputSize {
                width_at,
                height_at,
            } => {
                let (w, h) = unpack_dims(val);
                write_block_field(block_ptr, width_at, FieldKind::U32, f64::from(w));
                write_block_field(block_ptr, height_at, FieldKind::U32, f64::from(h));
                // When rendering below 4K (e.g. 2560x1440 or 1920x1080 on Series X), enable
                // the title's legacy 4K UI layout flag (+0x638) and size (+0x63C/+0x640) so
                // HUD/menus scale properly and match the patched UI memory pool (Issues #7, #14).
                if (w, h) != (3840, 2160) {
                    write_block_field(block_ptr, 0x638, FieldKind::Bool, 1.0);
                    write_block_field(block_ptr, 0x63C, FieldKind::U32, 3840.0);
                    write_block_field(block_ptr, 0x640, FieldKind::U32, 2160.0);
                }
            }
            _ => {}
        }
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
        // SAFETY: `block_ptr` is a valid settings block for the duration of this hook.
        let Some(orig_val) = (unsafe { read_target_from_block(block_ptr, slot.spec.target) })
        else {
            continue;
        };
        let rt_dial = full_rt_forced_dial(slot.spec.key);
        let desired = rt_dial.or_else(|| slot.effective_value());
        match desired {
            None => slot.baseline = Some(orig_val),
            Some(new_val) => {
                if is_boot_apply {
                    slot.baseline = Some(orig_val);
                }
                // SAFETY: `block_ptr` is exclusively writable inside the apply hook.
                unsafe { write_target_to_block(block_ptr, slot.spec.target, new_val) };
                if slot.spec.key == "sharpen_intensity"
                    && let Some(addr) = sharpen_mirror
                {
                    // SAFETY: Verified retail `g_SharpenStrength` address registered by `title_hooks`.
                    unsafe { write_sharpen_mirror(addr, new_val) };
                }
                if is_boot_apply {
                    let suffix = if rt_dial.is_some() { " [Full RT]" } else { "" };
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
        }
    }

    // Keep frame pacer & sync_interval aligned with effective frame_rate (+0x660 / +0x664).
    if let Some(fps_val) = unsafe {
        read_target_from_block(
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
            // SAFETY: +0x664 is `sync_interval` inside the settings block.
            unsafe { write_block_field(block_ptr, 0x664, FieldKind::U32, 0.0) };
        }
    }

    // Keep CSM far-cascade stagger synchronized with effective `rt_directional_shadows`
    // and invalidate cached far cascades immediately on any shadow-setting change.
    {
        use std::sync::atomic::AtomicU64;
        static LAST_SHADOW_SIG: AtomicU64 = AtomicU64::new(0);
        let mut rt_dir_on = false;
        let mut sig = 0x517cc1b727220a95u64;
        for slot in &rt.slots {
            if matches!(
                slot.spec.key,
                "rt_directional_shadows"
                    | "directional_shadow_quality"
                    | "shadow_alpha_shadow_quality"
                    | "shadow_grass_shadows"
                    | "directional_screen_space_shadow_quality"
                    | "world_height_shadow_quality"
            ) {
                // SAFETY: `block_ptr` is valid for the duration of `applying`.
                if let Some(val) = unsafe { read_target_from_block(block_ptr, slot.spec.target) } {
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

/// Hook entry for `frame_settings_mgr_needs_update(mgr_ptr)`: submits any queued live
/// menu edits via the manager's `set` vtable entry whenever neither pending nor restart
/// flags are currently asserted.
///
/// # Safety
/// `mgr_ptr` must be the live title settings manager pointer at the start of its per-frame
/// update predicate.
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
        .unwrap_or(1.0);

    let sharpen_mirror = rt.sharpen_mirror_addr;
    let mut pushed_items = Vec::new();
    for slot in &mut rt.slots {
        let Some(new_pick) = slot.pending_edit.take() else {
            continue;
        };
        slot.active = new_pick;
        if full_rt_forced_dial(slot.spec.key).is_some() {
            continue;
        }
        if slot.spec.target.writes_title_block()
            && let Some(val) = new_pick
                .map(|idx| slot.spec.choices[idx].value)
                .or(slot.baseline)
        {
            // SAFETY: Writing into our 16-byte-aligned staged block buffer.
            unsafe { write_target_to_block(staged_ptr, slot.spec.target, val) };
            if slot.spec.key == "sharpen_intensity"
                && let Some(addr) = sharpen_mirror
            {
                // SAFETY: Verified retail `g_SharpenStrength` address registered by `title_hooks`.
                unsafe { write_sharpen_mirror(addr, val) };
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
                    unsafe { write_block_field(staged_ptr, 0x664, FieldKind::U32, target_sync) };
                }
            }
            pushed_items.push(format!("{}={}", slot.spec.key, slot.format_numeric(val)));
        }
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

#[cfg(test)]
mod tests {
    use super::{SETTING_DEFS, parse_setting_value};

    #[test]
    fn local_exposure_is_stock_unless_explicitly_disabled() {
        let name = "disable_local_exposure";
        let spec = SETTING_DEFS.iter().find(|s| s.key == name).unwrap();
        assert_eq!(spec.target.layer_default(), Some("off"));
        assert!(!super::startup_toggle_in("full_rt = on", name));
        for (word, disabled) in [("default", false), ("off", false), ("on", true)] {
            let ini = format!("[graphics]\n{name} = on\n{name} = {word}\nfull_rt = off");
            assert_eq!(super::startup_toggle_in(&ini, name), disabled);
            let menu = parse_setting_value(spec, word).unwrap();
            assert_eq!(menu.is_some_and(|i| spec.choices[i].value == 1.0), disabled);
        }
    }

    #[test]
    fn frame_rate_accepts_30_40_60_120_and_uncapped_aliases() {
        let spec = SETTING_DEFS
            .iter()
            .find(|s| s.key == "frame_rate")
            .expect("frame_rate setting");
        assert_eq!(
            parse_setting_value(spec, "30")
                .flatten()
                .map(|i| spec.choices[i].value),
            Some(30.0)
        );
        assert_eq!(
            parse_setting_value(spec, "60")
                .flatten()
                .map(|i| spec.choices[i].value),
            Some(60.0)
        );
        assert_eq!(
            parse_setting_value(spec, "120")
                .flatten()
                .map(|i| spec.choices[i].value),
            Some(120.0)
        );
        assert_eq!(
            parse_setting_value(spec, "0")
                .flatten()
                .map(|i| spec.choices[i].value),
            Some(0.0)
        );
        assert_eq!(
            parse_setting_value(spec, "uncapped")
                .flatten()
                .map(|i| spec.choices[i].value),
            Some(0.0)
        );
        assert_eq!(
            parse_setting_value(spec, "0 (Uncapped)")
                .flatten()
                .map(|i| spec.choices[i].value),
            Some(0.0)
        );
        assert_eq!(
            parse_setting_value(spec, "unlocked")
                .flatten()
                .map(|i| spec.choices[i].value),
            Some(0.0)
        );
        assert_eq!(
            parse_setting_value(spec, "90")
                .flatten()
                .map(|i| spec.choices[i].value),
            Some(90.0)
        );
    }

    #[test]
    fn restart_filter_strips_console_and_lang_only_before_double_dash() {
        use std::ffi::OsString;
        let args: Vec<OsString> = [
            "run",
            "game.exe",
            "--execute",
            "--console",
            "series-x",
            "--lang=fr",
            "--stream-budget",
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
        assert_eq!(
            filtered,
            [
                "run",
                "game.exe",
                "--execute",
                "--stream-budget",
                "4096",
                "--",
                "-skipToIIS",
                "--console",
                "keep-me"
            ]
        );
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
            assert!(
                !stripped.contains(&structural_key),
                "must preserve {structural_key}"
            );
        }
    }

    #[test]
    fn console_profile_from_file_parses_series_s_x_and_default() {
        let dir = std::env::temp_dir().join(format!("pegasus_console_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ini = dir.join("settings.ini");

        std::fs::write(&ini, "[graphics]\nconsole_profile = default\n").unwrap();
        assert!(super::console_profile_from_file(&ini).is_none());

        std::fs::write(&ini, "[graphics]\nconsole_profile = series-s\n").unwrap();
        assert_eq!(
            super::console_profile_from_file(&ini),
            Some(crate::console::Console::SeriesS)
        );

        std::fs::write(&ini, "[graphics]\nconsole_profile = Xbox Series X\n").unwrap();
        assert_eq!(
            super::console_profile_from_file(&ini),
            Some(crate::console::Console::SeriesX)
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
        std::fs::create_dir_all(&dir).unwrap();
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
        std::fs::create_dir_all(&dir).unwrap();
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
            .filter_map(|(k, v)| v.is_none().then(|| k.to_string_lossy().into_owned()))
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
    fn legacy_placebo_keys_and_remapped_enum_aliases_load_cleanly_and_round_trip() {
        let _serial = super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("pegasus_pass8_compat_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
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
                rt.slots
                    .iter()
                    .find(|s| s.spec.key == key)
                    .unwrap_or_else(|| panic!("missing slot {key}"))
                    .saved
                    .map(|idx| {
                        let c = rt
                            .slots
                            .iter()
                            .find(|s| s.spec.key == key)
                            .unwrap()
                            .spec
                            .choices[idx];
                        (c.text, c.value)
                    })
            };
            assert_eq!(val_of("internal_sharpen"), Some(("on", 1.0)));
            assert_eq!(val_of("sharpen_intensity"), Some(("0.7", 0.7)));
            assert_eq!(val_of("directional_shadow_quality"), Some(("1280", 1.0)));
            assert_eq!(val_of("ambient_lighting_quality"), Some(("ultra", 3.0)));
            assert_eq!(val_of("volumetrics_raymarch_quality"), Some(("high", 2.0)));
            assert_eq!(val_of("particle_lighting_quality"), Some(("medium", 1.0)));
            assert_eq!(val_of("hair_display_quality"), Some(("ultra", 3.0)));
            assert_eq!(
                val_of("terrain_virtual_texture_quality"),
                Some(("high", 2.0))
            );
            assert_eq!(val_of("reflection_quality"), Some(("high", 1.0)));
            assert_eq!(val_of("subsurface_scatter_quality"), Some(("low", 0.0)));
            assert_eq!(val_of("shadow_alpha_shadow_quality"), Some(("full", 2.0)));
            assert_eq!(val_of("world_height_shadow_quality"), Some(("100%", 1.0)));
            assert_eq!(
                val_of("directional_screen_space_shadow_quality"),
                Some(("50%", 0.5))
            );
            assert_eq!(val_of("imposter_quality"), Some(("low", 0.0)));
            assert_eq!(val_of("bvh_quality"), Some(("extreme", 4.0)));
        }

        // Verify direct ascending sun shadow strings also parse to exact raw engine indices.
        let sun = SETTING_DEFS
            .iter()
            .find(|s| s.key == "directional_shadow_quality")
            .unwrap();
        for (tok, expected_raw) in [
            ("1280", 1.0),
            ("1536", 0.0),
            ("2048", 2.0),
            ("4096", 3.0),
            ("low", 1.0),
            ("medium", 0.0),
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
    fn sharpen_intensity_live_mirror_requires_verified_global_and_updates_atomically() {
        let spec = SETTING_DEFS
            .iter()
            .find(|s| s.key == "sharpen_intensity")
            .expect("sharpen_intensity");
        let slot = super::SettingSlot::new_empty(spec, None);
        assert!(matches!(
            slot.effective_when(true, false),
            super::SettingWhen::Start(_)
        ));
        assert_eq!(slot.effective_when(true, true), super::SettingWhen::Now);
        assert!(matches!(
            slot.effective_when(false, true),
            super::SettingWhen::Start(_)
        ));

        let mut target_bits: u32 = 0;
        let addr = (&raw mut target_bits) as usize;
        // SAFETY: `target_bits` is a local 4-byte-aligned `u32`.
        unsafe { super::write_sharpen_mirror(addr, 0.7) };
        assert!((f32::from_bits(target_bits) - 0.7f32).abs() < 1e-6);
    }

    #[test]
    fn lod_scale_caps_unsafe_legacy_values_above_2x_cleanly() {
        let spec = SETTING_DEFS
            .iter()
            .find(|s| s.key == "lod_scale")
            .expect("lod_scale");
        assert!(
            spec.choices.iter().all(|c| c.value <= 2.0),
            "lod_scale choices must stay <= 2.0x to avoid out-of-bubble bridge pop-in"
        );
        // Legacy `lod_scale = 4` (or `3.5`) from older settings.ini clamps cleanly to `2` (`2.0`).
        for raw in ["4", "4.0", "3.5"] {
            let pick = parse_setting_value(spec, raw)
                .flatten()
                .unwrap_or_else(|| panic!("expected clamped choice for {raw}"));
            assert_eq!(spec.choices[pick].text, "2", "raw={raw}");
            assert!((spec.choices[pick].value - 2.0).abs() < 1e-6);
        }
        for (raw, expected) in [("0.5", 0.5), ("1", 1.0), ("1.25", 1.25), ("2", 2.0)] {
            let pick = parse_setting_value(spec, raw).flatten().unwrap();
            assert!((spec.choices[pick].value - expected).abs() < 1e-6, "{raw}");
        }
        assert_eq!(parse_setting_value(spec, "default"), Some(None));
    }
}
