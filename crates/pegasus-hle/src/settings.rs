//! PegasusVI settings controller for the title (`pegasus_game::settings`):
//! comment-preserving `settings.ini` persistence, live injection into the title's
//! graphics settings manager, host GPU/layer routing, and the interactive `F1`
//! Settings Menu.
//!
//! Runtime injection lifecycle:
//! 1. Before boot, [`load`] parses `settings.ini` (creating it with defaults if missing),
//!    applies any `PEGASUS_*` startup environment overrides, and configures host-side
//!    subsystems (DLSS/FSR/XeSS, Frame Generation, Reflex, sharpening, exposure, overlay, i18n).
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

use crate::console::Console;
use pegasus_game::hooks::SettingsManager as TitleSettingsMgr;
use pegasus_game::settings::{
    BLOCK_SIZE as SETTINGS_BLOCK_BYTES, Kind as FieldKind, SETTINGS as SETTING_DEFS,
    Setting as SettingDef, Target as SettingTarget, When as SettingWhen, is_extended_output_size,
    is_legacy_ignored_key, size as pack_dims, size_of as unpack_dims,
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
    /// Profile default, kept separate from native values and user picks.
    profile_base: Option<f64>,
    /// Last value stamped into a block that the title may reuse after reload.
    last_written: Option<f64>,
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
            profile_base: None,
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

    // Keep the F1 request distinct from the running provider across a restart.
    fn requests_xess(&self) -> bool {
        let id = match self.spec.target {
            SettingTarget::Upscaler => pegasus_gpu::dlss::XESS,
            SettingTarget::FrameGenerator => pegasus_gpu::dlssfg::XESS,
            _ => return false,
        };
        let value = match &self.env_override {
            Some((_, value)) => Some(*value),
            None => self.saved.map(|i| self.spec.choices[i].value),
        };
        value == Some(f64::from(id))
    }

    fn pending_upscaler(&self) -> bool {
        self.spec.target == SettingTarget::Upscaler
            && self.env_override.is_none()
            && self.saved != self.active
    }

    fn default_value(&self) -> Option<f64> {
        self.profile_base.or(self.baseline)
    }

    fn override_value(&self, forced: Option<f64>) -> Option<f64> {
        let value = forced
            .or_else(|| self.effective_value())
            .or(self.profile_base)?;
        // Both stage_value and apply_value must remember exactly what a block
        // read will return. Integer choices already fit exactly in f64.
        Some(match self.spec.target {
            SettingTarget::Field {
                kind: FieldKind::F32,
                ..
            } => f64::from(value as f32),
            _ => value,
        })
    }

    fn inherit_snapshot(&mut self, prior: &Self) {
        self.baseline = prior.baseline;
        self.last_written = prior.last_written;
    }

    /// Snapshot the manager's unedited value even if F1 precedes the first apply.
    /// The apply hook will receive this staged pick, not the original value.
    fn stage_value(&mut self, current: f64) -> f64 {
        let native = *self.baseline.get_or_insert(current);
        if let Some(value) = self.override_value(None) {
            self.last_written = Some(value);
            value
        } else {
            native
        }
    }

    fn apply_value(&mut self, incoming: f64, forced: Option<f64>) -> Option<f64> {
        let desired = self.override_value(forced);
        // Do not capture a previous override as the native default on reload.
        if self.baseline.is_none() || (desired.is_none() && self.last_written != Some(incoming)) {
            self.baseline = Some(incoming);
        }
        let previous = std::mem::replace(&mut self.last_written, desired);
        desired.or_else(|| self.baseline.filter(|_| previous == Some(incoming)))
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
        // Only startup can prepare XeSS SR. FG is independent and its
        // provider handles preparation at present after an explicit enable.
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

    /// Non-localized value label for logs and diagnostics.
    pub(super) fn log_label(&self, pick: ChoicePick) -> String {
        if let Some(idx) = pick {
            return self.spec.choices[idx].text.to_owned();
        }
        if let Some(layer_def) = self.spec.target.layer_default() {
            return format!("default ({layer_def})");
        }
        if let Some(val) = self.profile_base {
            return format!("PS5 Pro ({})", self.format_numeric(val));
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
            if matches!(self.spec.target, SettingTarget::Timecycle(_)) {
                return pegasus_core::i18n::text("menu.choice.console_default").to_owned();
            }
            let default_word = pegasus_core::i18n::text("menu.value.default");
            let ours_label = match self.spec.target {
                SettingTarget::Upscaler | SettingTarget::FrameGenerator => {
                    pegasus_core::i18n::text("menu.default.dlss_or_fsr").to_owned()
                }
                _ => display_choice(self.spec.target, layer_def),
            };
            return format!("{default_word} ({ours_label})");
        }
        if let Some(val) = self.profile_base {
            return format!(
                "{} ({})",
                display_choice(SettingTarget::ConsoleProfile, "ps5-pro"),
                self.display_number(val)
            );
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

fn parse_bool_word(raw: &str) -> Option<f64> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "no" | "off" => Some(0.0),
        "1" | "true" | "yes" | "on" => Some(1.0),
        _ => None,
    }
}

/// Retired Full RT query — always returns `false` so stale `full_rt = on` /
/// `PEGASUS_FULL_RT=1` configs auto-heal safely.
pub fn full_rt_asked(_path: &Path) -> bool {
    false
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

/// Retired Full RT startup latch — always returns `false`.
pub fn fix_full_rt(_path: &Path) -> bool {
    false
}

fn full_rt_forced_dial(_setting_key: &str) -> Option<f64> {
    None
}

/// Derive the base from the running console, never the restart-only saved profile.
fn update_profile_defaults(slots: &mut [SettingSlot], console: Console) {
    use pegasus_game::settings::{PS5_PRO_BASE_DIALS, PS5_PRO_MOTION_BLUR_SCALE};
    let blur_override = slots.iter().any(|slot| {
        matches!(slot.spec.key, "motion_blur" | "motion_blur_scale")
            && slot.effective_value().is_some()
    });
    for slot in slots {
        slot.profile_base = if console != Console::Ps5Pro {
            None
        } else if slot.spec.key == "motion_blur_scale" {
            (!blur_override).then_some(PS5_PRO_MOTION_BLUR_SCALE)
        } else {
            PS5_PRO_BASE_DIALS
                .iter()
                .find(|(key, _)| *key == slot.spec.key)
                .map(|(_, val)| *val)
        };
    }
}

/// Resolve the entire edit batch first so the result is independent of slot order.
fn prepare_live_edits(slots: &mut [SettingSlot], console: Console) {
    let mut blur_changed = false;
    for slot in slots.iter_mut() {
        if let Some(pick) = slot.pending_edit {
            slot.active = pick;
            blur_changed |= matches!(slot.spec.key, "motion_blur" | "motion_blur_scale");
        }
    }
    if console == Console::Ps5Pro && blur_changed {
        update_profile_defaults(slots, console);
        // The manager clones the current block. A toggle alone must also remove
        // or reinstate the implicit scale, without overriding an explicit scale.
        if let Some(scale) = slots.iter_mut().find(|s| s.spec.key == "motion_blur_scale")
            && scale.effective_value().is_none()
        {
            scale.pending_edit = Some(None);
        }
    }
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
    if spec.target == SettingTarget::ConsoleProfile {
        let profile_val = Console::from_profile_id(trimmed)?.numeric_value();
        return choices
            .iter()
            .position(|c| (c.value - profile_val).abs() < 1e-4)
            .map(Some);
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
                return choices.iter().position(|c| c.value == 0.0).map(Some);
            }
            if let Some(pct) = trimmed.strip_suffix('%')
                && let Ok(num) = pct.trim().parse::<f64>()
                && num.is_finite()
            {
                let ratio = num / 100.0;
                return choices
                    .iter()
                    .position(|c| (c.value - ratio).abs() < 1e-4)
                    .map(Some);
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
    // Only exact tokens may opt into gameplay or HUD changes, never a near numeric match.
    match spec.target {
        SettingTarget::GameplayViewWidth => return None,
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
            let id = match trimmed.to_ascii_lowercase().as_str() {
                "0" | "2" | "auto" | "b" | "preset_b" | "fast" => 2.0,
                "1" | "a" | "preset_a" | "quality" | "heavy" => 1.0,
                _ => return None,
            };
            return choices.iter().position(|c| c.value == id).map(Some);
        }
        SettingTarget::DlssNrScale => {
            if trimmed.eq_ignore_ascii_case("native") {
                return choices.iter().position(|c| c.value == 1.0).map(Some);
            }
            if let Some(pct) = trimmed.strip_suffix('%')
                && let Ok(v) = pct.trim().parse::<f64>()
                && v.is_finite()
                && (50.0..=100.0).contains(&v)
            {
                let target = nearest_choice_value(spec, v / 100.0);
                return choices
                    .iter()
                    .position(|c| (c.value - target).abs() < 1e-4)
                    .map(Some);
            }
            if let Ok(v) = trimmed.parse::<f64>()
                && v.is_finite()
                && (0.50..=1.00).contains(&v)
            {
                let target = nearest_choice_value(spec, v);
                return choices
                    .iter()
                    .position(|c| (c.value - target).abs() < 1e-4)
                    .map(Some);
            }
        }
        SettingTarget::DlssNrIntensity => {
            if let Some(pct) = trimmed.strip_suffix('%')
                && let Ok(v) = pct.trim().parse::<f64>()
                && v.is_finite()
                && (1.0..=100.0).contains(&v)
            {
                let target = nearest_choice_value(spec, v / 100.0);
                return choices
                    .iter()
                    .position(|c| (c.value - target).abs() < 1e-4)
                    .map(Some);
            }
        }
        _ => {}
    }
    let numeric = trimmed.parse::<f64>().ok()?;
    choices
        .iter()
        .position(|choice| {
            // Fractional scales can round. Packed output sizes and XeSS IDs must be exact.
            if choice.text == "xess" || matches!(spec.target, SettingTarget::OutputSize { .. }) {
                numeric == choice.value
            } else {
                (choice.value - numeric).abs() < 1e-4
            }
        })
        .map(Some)
}

fn find_choice_by_text(spec: &SettingDef, needle: &str) -> Option<f64> {
    let choices = spec.choices;
    choices
        .iter()
        .find(|choice| choice.text.eq_ignore_ascii_case(needle))
        .map(|choice| choice.value)
}

/// The catalog value of `spec` closest to `value` (an override between two steps snaps).
fn nearest_choice_value(spec: &SettingDef, value: f64) -> f64 {
    spec.choices
        .iter()
        .map(|choice| choice.value)
        .min_by(|a, b| (a - value).abs().total_cmp(&(b - value).abs()))
        .unwrap_or(value)
}

// Select by the catalog's provider ID, never its position. In particular, 3 is
// XeSS for both selectors, and 0 (native) exists only for the upscaler.
fn provider_override(spec: &SettingDef, raw: &str) -> Option<f64> {
    let token = raw.trim();
    if token.len() == 1
        && let Ok(id) = token.parse::<u8>()
    {
        let id = f64::from(id);
        return spec
            .choices
            .iter()
            .any(|choice| choice.value == id)
            .then_some(id);
    }
    find_choice_by_text(spec, token)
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
        SettingTarget::Upscaler | SettingTarget::FrameGenerator => provider_override(spec, trimmed),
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
        | SettingTarget::DlssNr
        | SettingTarget::DisableLocalExposure
        | SettingTarget::Hdr10
        | SettingTarget::HighVramResident
        | SettingTarget::FgRtWater
        | SettingTarget::FgRtLights => parse_bool_word(trimmed),
        SettingTarget::DlssNrPreset => match trimmed.to_ascii_lowercase().as_str() {
            "0" | "2" | "auto" | "b" | "preset_b" | "fast" => Some(2.0),
            "1" | "a" | "preset_a" | "quality" | "heavy" => Some(1.0),
            _ => None,
        },
        SettingTarget::DlssNrScale => {
            if trimmed.eq_ignore_ascii_case("native") {
                Some(1.0)
            } else if let Some(pct) = trimmed.strip_suffix('%') {
                pct.trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && (50.0..=100.0).contains(v))
                    .map(|v| nearest_choice_value(spec, v / 100.0))
            } else {
                trimmed
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && (0.50..=1.00).contains(v))
                    .map(|v| nearest_choice_value(spec, v))
            }
        }
        SettingTarget::DlssNrStyle => match trimmed.to_ascii_lowercase().as_str() {
            "0" | "natural" => Some(0.0),
            "1" | "cinematic" | "style1" | "style 1" => Some(1.0),
            "2" | "vivid" | "style2" | "style 2" => Some(2.0),
            _ => None,
        },
        SettingTarget::DlssNrIntensity => {
            if let Some(pct) = trimmed.strip_suffix('%') {
                pct.trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && (1.0..=100.0).contains(v))
                    .map(|v| nearest_choice_value(spec, v / 100.0))
            } else {
                trimmed
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && (0.01..=1.00).contains(v))
                    .map(|v| nearest_choice_value(spec, v))
            }
        }
        SettingTarget::HdrPaperWhite => str::parse::<f64>(trimmed)
            .ok()
            .filter(|nits| nits.is_finite())
            .map(|nits| nearest_choice_value(spec, nits.clamp(80.0, 400.0))),
        SettingTarget::HdrPeakNits => {
            if trimmed.eq_ignore_ascii_case("auto") || trimmed == "0" {
                Some(0.0)
            } else {
                str::parse::<f64>(trimmed)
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
        SettingTarget::GameplayViewWidth | SettingTarget::HudSafeframe => None,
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
        | SettingTarget::GameplayViewWidth
        | SettingTarget::HudSafeframe
        | SettingTarget::ConsoleProfile => {}
        SettingTarget::Upscaler => pegasus_gpu::dlss::request_backend(value.map(|v| v as u32)),
        SettingTarget::UpscalerModel => pegasus_gpu::dlss::ask_model(value.map(|v| v as u32)),
        SettingTarget::RayReconstruction => {
            pegasus_gpu::dlss::ask_ray_reconstruction(value.is_some_and(|v| v >= 0.5));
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
        SettingTarget::Timecycle(dial) => {
            crate::timecycle::set_dial(dial, value);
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
            "ps5-pro" => pegasus_core::i18n::text("menu.choice.ps5_pro").to_owned(),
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
        "xess" => Some("menu.choice.xess"),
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
        "fast" if target == SettingTarget::DlssNrPreset => Some("menu.choice.nr_fast"),
        "quality" if target == SettingTarget::DlssNrPreset => Some("menu.choice.nr_quality"),
        "natural" if target == SettingTarget::DlssNrStyle => Some("menu.choice.nr_natural"),
        "cinematic" if target == SettingTarget::DlssNrStyle => Some("menu.choice.nr_cinematic"),
        "vivid" if target == SettingTarget::DlssNrStyle => Some("menu.choice.nr_vivid"),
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
        "centered" if target == SettingTarget::HudSafeframe => Some("menu.choice.hud_centered"),
        "full_width" if target == SettingTarget::HudSafeframe => Some("menu.choice.hud_full_width"),
        "cnn" => Some("menu.choice.cnn"),
        "console_default" => Some("menu.choice.console_default"),
        "smooth" => Some("menu.choice.smooth"),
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
        SettingTarget::DlssNr
        | SettingTarget::DlssNrPreset
        | SettingTarget::DlssNrScale
        | SettingTarget::DlssNrStyle
        | SettingTarget::DlssNrIntensity => pegasus_gpu::dlssnr::status_text(),
        SettingTarget::Sharpening => pegasus_gpu::sharpen::status_text(),
        SettingTarget::Exposure => pegasus_gpu::planes::exposure_status(),
        SettingTarget::TextureDetail => pegasus_gpu::cardmem::mip_drop_status(),
        SettingTarget::HighVramResident => pegasus_gpu::resident::status_text(),
        SettingTarget::FgRtWater => pegasus_gpu::omnissiah_rt_plugins::water_status_text(),
        SettingTarget::FgRtLights => pegasus_gpu::omnissiah_rt_plugins::lights_status_text(),
        SettingTarget::Timecycle(dial) => crate::timecycle::status_text(dial),
        SettingTarget::Hdr10 | SettingTarget::HdrPaperWhite | SettingTarget::HdrPeakNits => {
            pegasus_gpu::hdr::status_text()
        }
        SettingTarget::ConsoleProfile
        | SettingTarget::GameplayViewWidth
        | SettingTarget::HudSafeframe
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
            } else if let Some(profile) = Console::from_profile_id(trimmed) {
                picked = Some(profile);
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

/// Active startup output from `PEGASUS_RESOLUTION` or `settings.ini`, in pixels.
/// `None` keeps the title default. Pending F1 edits and render sizes are excluded.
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

impl SettingsRuntime {
    fn startup_choice(&self, target: SettingTarget) -> Option<u32> {
        let slot = self.slots.iter().find(|slot| slot.spec.target == target)?;
        Some(slot.spec.choices.get(slot.active?)?.value as u32)
    }

    // A restart strips environment overrides, so the next run uses the saved output.
    fn extended_output_selected(&self, next_start: bool) -> bool {
        self.slots
            .iter()
            .find(|slot| matches!(slot.spec.target, SettingTarget::OutputSize { .. }))
            .and_then(|slot| {
                let pick = if next_start { slot.saved } else { slot.active };
                slot.spec.choices.get(pick?)
            })
            .is_some_and(|choice| {
                let (w, h) = unpack_dims(choice.value);
                is_extended_output_size(w, h)
            })
    }
}

/// Startup gameplay view width as a percentage of the authored width.
/// Read once during camera setup. Pending F1 picks apply only after a restart.
pub fn gameplay_view_width_percent() -> u32 {
    lock_runtime()
        .as_ref()
        .and_then(|rt| rt.startup_choice(SettingTarget::GameplayViewWidth))
        .unwrap_or(100)
}

/// Startup HUD placement: 0 native, 1 centered 16:9, 2 full width.
/// Preserve saved preferences on other outputs without activating a layout hook.
pub fn hud_safeframe() -> u32 {
    lock_runtime()
        .as_ref()
        .filter(|rt| rt.extended_output_selected(false))
        .and_then(|rt| rt.startup_choice(SettingTarget::HudSafeframe))
        .unwrap_or(0)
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
            None => {
                // An invalid last entry must not leave an earlier view override active.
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

    let console = crate::console::current();
    for slot in &mut slots {
        slot.active = slot
            .env_override
            .as_ref()
            .and_then(|(_, val)| slot.choice_for_value(*val))
            .or(slot.saved);
        if slot.spec.target == SettingTarget::ConsoleProfile {
            // The launcher's final selection includes CLI precedence.
            let current = console.numeric_value();
            slot.active = slot.choice_for_value(current);
            if slot
                .env_override
                .as_ref()
                .is_some_and(|(_, val)| *val != current)
            {
                slot.env_override = None;
            }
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
    update_profile_defaults(&mut slots, console);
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
            "{}/{total_slots} configured: {}",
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
    {
        let mut guard = lock_runtime();
        if let Some(old) = guard.as_ref().filter(|old| old.path == runtime.path) {
            runtime.mgr_hooks = old.mgr_hooks;
            runtime.live_hooks = old.live_hooks;
            runtime.sharpen_mirror_addr = old.sharpen_mirror_addr;
            // Both vectors follow SETTING_DEFS. Only carry native snapshots
            // and the previous writes, never old picks or queued edits.
            for (slot, prior) in runtime.slots.iter_mut().zip(&old.slots) {
                slot.inherit_snapshot(prior);
            }
        }
        PENDING_PUSH.store(false, Ordering::Release);
        *guard = Some(runtime);
    }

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
                // Retail +0x7B4EC1 selects the separate UI extent only when +0x638 is
                // set. Match the UI pool allocation and keep scene scaling independent.
                let (separate, ui_w, ui_h) = if is_extended_output_size(w, h) {
                    (0.0, w, h)
                } else if (w, h) != (3840, 2160) {
                    (1.0, 3840, 2160) // Original sub-4K UI layout (issues #7, #14).
                } else {
                    return; // Keep the title's stock 4K fields.
                };
                write_block_field(block_ptr, 0x638, FieldKind::Bool, separate);
                write_block_field(block_ptr, 0x63C, FieldKind::U32, f64::from(ui_w));
                write_block_field(block_ptr, 0x640, FieldKind::U32, f64::from(ui_h));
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
        let desired = slot.apply_value(orig_val, rt_dial);
        match desired {
            None => continue,
            Some(new_val) => {
                // SAFETY: `block_ptr` is exclusively writable inside the apply hook.
                unsafe { write_target_to_block(block_ptr, slot.spec.target, new_val) };
                if slot.spec.key == "sharpen_intensity"
                    && let Some(addr) = sharpen_mirror
                {
                    // SAFETY: Verified retail `g_SharpenStrength` address registered by `title_hooks`.
                    unsafe { write_sharpen_mirror(addr, new_val) };
                }
                if is_boot_apply {
                    let suffix = if rt_dial.is_some() {
                        " [Full RT]"
                    } else if slot.effective_value().is_none() && slot.profile_base.is_some() {
                        " [PS5 Pro]"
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
    prepare_live_edits(&mut rt.slots, crate::console::current());
    for slot in &mut rt.slots {
        if slot.pending_edit.take().is_none() {
            continue;
        }
        if full_rt_forced_dial(slot.spec.key).is_some() {
            continue;
        }
        // SAFETY: The aligned staged block holds a complete copy of the manager block.
        if let Some(current) = unsafe { read_target_from_block(staged_ptr, slot.spec.target) } {
            let val = slot.stage_value(current);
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
    use super::{
        Console, SETTING_DEFS, SettingSlot, parse_setting_value, prepare_live_edits,
        update_profile_defaults,
    };

    fn test_slot(key: &str) -> SettingSlot {
        let spec = SETTING_DEFS.iter().find(|s| s.key == key).unwrap();
        SettingSlot::new_empty(spec, None)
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
        let quality = super::find_choice_by_text(scale.spec, "quality").unwrap();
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
            if (w, h) != (3840, 2160) {
                let legacy = w * 9 == h * 16;
                let (ui_w, ui_h) = if legacy { (3840, 2160) } else { (w, h) };
                expected[0x638] = u8::from(legacy);
                expected[0x63C..0x640].copy_from_slice(&ui_w.to_le_bytes());
                expected[0x640..0x644].copy_from_slice(&ui_h.to_le_bytes());
            }
            // SAFETY: Local, exclusive, full-size synthetic settings block.
            unsafe {
                super::write_target_to_block(block.as_mut_ptr(), slot.spec.target, choice.value);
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
        assert_eq!(
            parse_setting_value(test_slot("frame_generation").spec, "xess"),
            None
        );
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
        assert_eq!(slots.iter().filter(|s| s.profile_base.is_some()).count(), 8);
        assert!(
            slots
                .iter()
                .all(|s| s.saved.is_none() && s.active.is_none())
        );
        let sun = slots
            .iter_mut()
            .find(|s| s.spec.key == "directional_shadow_quality")
            .unwrap();
        assert_eq!(sun.apply_value(2.0, None), Some(1.0));
        assert_eq!(sun.log_label(None), "PS5 Pro (1280)");
        sun.active = parse_setting_value(sun.spec, "ultra").unwrap();
        assert_eq!(sun.apply_value(3.0, None), Some(3.0));
        sun.pending_edit = Some(None);
        prepare_live_edits(&mut slots, Console::Ps5Pro);
        let sun = slots
            .iter_mut()
            .find(|s| s.spec.key == "directional_shadow_quality")
            .unwrap();
        assert_eq!(sun.apply_value(3.0, None), Some(1.0));
        assert_eq!(sun.baseline, Some(2.0));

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
        for console in [Console::SeriesX, Console::SeriesS] {
            for boot_applied in [true, false] {
                let mut slots = [test_slot("directional_shadow_quality")];
                update_profile_defaults(&mut slots, console);
                let mut current = 2.0;
                if boot_applied {
                    assert_eq!(slots[0].apply_value(current, None), None);
                }
                for (pick, expected) in [("ultra", 3.0), ("low", 1.0), ("default", 2.0)] {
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
    }

    #[test]
    fn ps5_pro_blur_edits_restore_native_scale_then_reinstate_profile() {
        // Scale first to exercise simultaneous edits independently of catalog order.
        let mut slots = [test_slot("motion_blur_scale"), test_slot("motion_blur")];
        update_profile_defaults(&mut slots, Console::Ps5Pro);
        assert_eq!(slots[0].apply_value(0.75, None), Some(1.5));
        assert_eq!(slots[1].apply_value(1.0, None), None);
        for toggle in ["off", "on"] {
            slots[1].pending_edit = parse_setting_value(slots[1].spec, toggle);
            prepare_live_edits(&mut slots, Console::Ps5Pro);
            assert_eq!(slots[0].pending_edit.take(), Some(None));
            assert_eq!(slots[0].default_value(), Some(0.75));
            assert_eq!(slots[0].stage_value(1.5), 0.75);
            assert_eq!(slots[0].apply_value(0.75, None), None);
            slots[1].pending_edit = Some(None);
            prepare_live_edits(&mut slots, Console::Ps5Pro);
            assert_eq!(slots[0].pending_edit.take(), Some(None));
            assert_eq!(slots[0].default_value(), Some(1.5));
            assert_eq!(slots[0].stage_value(0.75), 1.5);
            assert_eq!(slots[0].apply_value(1.5, None), Some(1.5));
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
        assert_eq!(slots[0].default_value(), Some(1.5));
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
                super::write_target_to_block(block.as_mut_ptr(), slot.spec.target, value);
                super::read_target_from_block(block.as_ptr(), slot.spec.target).unwrap()
            };
            assert_eq!(readback, stamped);
            assert_eq!(slot.last_written, Some(readback));
            let mut fresh = test_slot("sharpen_intensity");
            fresh.inherit_snapshot(&slot);
            assert_eq!(fresh.apply_value(readback, None), Some(native));
            assert_eq!(fresh.apply_value(native, None), None);
            // A distinct representable value belongs to the title, even one ULP away.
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
        assert_eq!(old[0].apply_value(0.75, None), Some(1.5));
        old[0].pending_edit = Some(Some(0));
        let mut fresh = [test_slot("motion_blur_scale"), test_slot("motion_blur")];
        fresh[1].active = parse_setting_value(fresh[1].spec, "off").unwrap();
        update_profile_defaults(&mut fresh, Console::Ps5Pro);
        fresh[0].inherit_snapshot(&old[0]);
        assert_eq!(fresh[0].pending_edit, None);
        assert_eq!(fresh[0].apply_value(1.5, None), Some(0.75));
        assert_eq!(fresh[0].apply_value(0.75, None), None);
        fresh[0].inherit_snapshot(&old[0]);
        assert_eq!(fresh[0].apply_value(1.0, None), None);
        assert_eq!(fresh[0].baseline, Some(1.0));
    }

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
        std::fs::create_dir_all(&dir).unwrap();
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

        // Resetting back to `default` restores pure Console Default (zero active overrides).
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

        // Verify friendly alias parsing & invalid value rejection across scale and tiered dials.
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

        // Pure SDR Xbox Series X default when untouched.
        assert_eq!(hdr.target.layer_default(), Some("off"));
        assert_eq!(pw.target.layer_default(), Some("200"));
        assert_eq!(peak.target.layer_default(), Some("auto"));
        assert!(matches!(hdr.when, super::SettingWhen::Start(_)));
        assert_eq!(pw.when, super::SettingWhen::Now);
        assert!(matches!(peak.when, super::SettingWhen::Start(_)));
        assert_eq!(hdr.env, Some("PEGASUS_HDR"));
        assert_eq!(pw.env, Some("PEGASUS_HDR_PAPER_WHITE"));
        assert_eq!(peak.env, Some("PEGASUS_HDR_MAX_NITS"));
        for var in [
            "PEGASUS_HDR",
            "PEGASUS_HDR_PAPER_WHITE",
            "PEGASUS_HDR_MAX_NITS",
        ] {
            assert!(
                super::RESTART_STRIPPED_ENV_VARS.contains(&var),
                "missing {var}"
            );
        }

        // Value parsing covers bool aliases, paper-white steps, and peak Auto/numeric steps.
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

        // Full settings.ini load & round-trip.
        let dir = std::env::temp_dir().join(format!("pegasus_hdr10_ini_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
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

        // Restore default SDR state so subsequent tests see clean HDR atomics.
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
        std::fs::create_dir_all(&dir).unwrap();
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
                assert_eq!(
                    slot.override_value(super::full_rt_forced_dial(key)),
                    Some(expected)
                );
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

        // Pure Xbox Series X / PS5 Pro default OFF; all live (ApplyTiming::Now).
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

        // Alias parsing for INI hand-edits.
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
        std::fs::create_dir_all(&dir).unwrap();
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

        // Restore clean default-OFF DLSSNR atomics so subsequent tests stay isolated.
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
        std::fs::create_dir_all(&dir).unwrap();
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

        // Live toggle off via apply_layer_target restores zero-hook idle state.
        super::apply_layer_target(super::SettingTarget::FgRtWater, Some(0.0));
        super::apply_layer_target(super::SettingTarget::FgRtLights, Some(0.0));
        assert!(!pegasus_gpu::omnissiah_rt_plugins::rt_water_active());
        assert!(!pegasus_gpu::omnissiah_rt_plugins::rt_lights_active());
        *super::lock_runtime() = None;
        let _ = std::fs::remove_file(&ini);
        let _ = std::fs::remove_dir(&dir);
    }
}
