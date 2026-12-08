//! PegasusVI settings for the title (`pegasus_game::settings`): `settings.ini` beside the
//! saves, live application into the title's settings blocks, and the interactive `F1`
//! Settings Menu ([`input`], [`on_mouse_down`]).
//!
//! How a value reaches the title: at the entry of every
//! `frame_settings_mgr_apply` ([`applying`]), the block the title is about
//! to make current gets every value of ours, so the boot apply has them
//! before anything reads them. What this run puts in is fixed at the start
//! for an option that takes effect at the next start. An option that takes
//! effect while the title runs is changed the way the title's menu pages
//! change a setting: at the entry of the condition of the settings
//! manager's update ([`asking`]), which the title asks every frame, a copy
//! of the current block with the new value goes to the manager's set. The set keeps it as
//! pending, which the update then commits through the apply, or, for a
//! field of the title's restart list, as restart-pending with a frame
//! reset asked for, which the render thread commits at its next frame
//! boundary before it makes the renderer's resources again
//! (`pegasus_game::settings::When::Reset`).

mod file;
mod menu;

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use pegasus_game::hooks::SettingsManager;
use pegasus_game::settings::{BLOCK_SIZE, Kind, SETTINGS, Setting, Target, When, size, size_of};

pub use menu::{
    BACK, CONFIRM, DOWN, LEFT, NEXT_PAGE, PREV_PAGE, RESTART, RIGHT, TOGGLE, UP, cursor_is_hand,
    input, input_with_keys, input_with_state, is_open, on_mouse_down, on_mouse_move, on_mouse_up,
    on_mouse_wheel, on_right_click,
};
#[cfg(test)]
pub(crate) use menu::{SWALLOW_MAX, Swallow};

/// An option's value: one of its choices, or `None`, the title's own (the
/// layer's, for one of the layer's options).
type Pick = Option<usize>;

pub(super) struct Opt {
    def: &'static Setting,
    /// The file's value.
    wanted: Pick,
    /// What this run puts into the title: the file's value at the start for
    /// an option that takes effect at the next start, the last one given to
    /// the title for one that takes effect at once.
    running: Pick,
    /// A change of an option that takes effect at once, waiting for the
    /// manager's next update.
    queued: Option<Pick>,
    /// The title's own value as its blocks carry it where ours is not in
    /// them (read at its first apply for every option).
    title: Option<f64>,
    /// The environment's value, when a variable fixes the option: its text
    /// and the number.
    env: Option<(String, f64)>,
}

impl Opt {
    /// The number this run writes, if any.
    fn written(&self) -> Option<f64> {
        self.env
            .as_ref()
            .map(|e| e.1)
            .or_else(|| self.running.map(|i| self.def.choices[i].value))
    }

    /// When a change takes effect in this run. One of the layer's own
    /// options does not go through the title's settings manager.
    fn when(&self, live: bool) -> When {
        match self.def.when {
            When::Now | When::Reset if !live && self.def.target.in_block() => {
                When::Start("no hook of the condition of the settings manager's update")
            }
            When::Reset
                if matches!(
                    self.def.target,
                    Target::Upscaler
                        | Target::UpscalerScale
                        | Target::RenderResolution
                        | Target::UpscalerModel
                        | Target::RayReconstruction
                ) && !pegasus_gpu::dlss::live() =>
            {
                When::Start("neither DLSS nor FSR is there, or no hook of the title's frame reset")
            }
            w => w,
        }
    }

    fn text(&self, pick: Pick) -> String {
        match pick {
            Some(i) => self.def.choices[i].text.to_owned(),
            None if let Some(ours) = self.def.target.layer_default() => format!("default ({ours})"),
            None => match self.title {
                Some(v) => format!("title ({})", self.number(v)),
                None => "title".to_owned(),
            },
        }
    }

    /// Display text for the F1 settings menu (localised, unlike [`Self::text`]).
    fn display_text(&self, pick: Pick) -> String {
        match pick {
            Some(i) => display_choice(self.def.target, self.def.choices[i].text),
            None if let Some(ours) = self.def.target.layer_default() => {
                let default_word = pegasus_core::i18n::text("menu.value.default");
                let ours_label = match self.def.target {
                    Target::Upscaler | Target::FrameGenerator => {
                        pegasus_core::i18n::text("menu.default.dlss_or_fsr").to_owned()
                    }
                    _ => display_choice(self.def.target, ours),
                };
                format!("{default_word} ({ours_label})")
            }
            None => {
                let title_word = pegasus_core::i18n::text("menu.value.title");
                match self.title {
                    Some(v) => format!("{title_word} ({})", self.number(v)),
                    None => title_word.to_owned(),
                }
            }
        }
    }

    /// Best matching choice index for a numeric setting value, if one matches within `1e-4`.
    fn choice_for_value(&self, v: f64) -> Option<usize> {
        self.def.choices.iter().position(|c| (c.value - v).abs() < 1e-4)
    }

    /// Display text for an arbitrary numeric value (matching a choice when possible).
    fn display_number(&self, v: f64) -> String {
        if let Some(i) = self.choice_for_value(v) {
            return display_choice(self.def.target, self.def.choices[i].text);
        }
        if matches!(self.def.target, Target::OutputSize { .. } | Target::RenderResolution) {
            if v == 0.0 && self.def.target == Target::RenderResolution {
                return display_choice(Target::RenderResolution, "auto");
            }
            let (w, h) = size_of(v);
            return format!("{w}x{h}");
        }
        self.number(v)
    }

    /// A number as its choice's text if one has it.
    fn number(&self, v: f64) -> String {
        if let Some(c) = self.def.choices.iter().find(|c| (c.value - v).abs() < 1e-4) {
            return c.text.to_owned();
        }
        if matches!(self.def.target, Target::OutputSize { .. } | Target::RenderResolution) {
            let (w, h) = size_of(v);
            return format!("{w}x{h}");
        }
        let t = format!("{v:.3}");
        t.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

struct State {
    path: PathBuf,
    file: file::File,
    opts: Vec<Opt>,
    menu: menu::Menu,
    /// The title's settings manager as the hooks found it, and whether its
    /// update is hooked (changes at once).
    manager: Option<&'static SettingsManager>,
    live: bool,
    /// The title's first apply was seen.
    applied: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// A change waits for the manager's update: the one thing the update's
/// hook reads while none does.
static QUEUED: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
pub(super) static TEST_STATE_SERIAL: Mutex<()> = Mutex::new(());

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn parse_dimensions(text: &str) -> Option<(u32, u32)> {
    let trimmed = text.trim();
    let (ws, hs) = trimmed.split_once(['x', 'X'])?;
    let w = ws.trim().parse::<u32>().ok()?.clamp(16, 16384);
    let h = hs.trim().parse::<u32>().ok()?.clamp(16, 16384);
    Some((w, h))
}

fn parse_console_profile(text: &str) -> Option<f64> {
    match text.trim().to_ascii_lowercase().as_str() {
        "0" | "x" | "series-x" | "series x" | "seriesx" | "xbox series x" => Some(0.0),
        "1" | "s" | "series-s" | "series s" | "seriess" | "xbox series s" => Some(1.0),
        _ => None,
    }
}

/// An on/off word of the environment or the settings file as 1.0 or 0.0.
fn switch_word(text: &str) -> Option<f64> {
    match text.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "no" | "off" => Some(0.0),
        "1" | "true" | "yes" | "on" => Some(1.0),
        _ => None,
    }
}

/// Whether Full RT (`pegasus_gpu::fullrt`) is asked for: `PEGASUS_FULL_RT`
/// where it is set to an on/off word, else `full_rt` of the settings file
/// at `path` (absent, `default` or unreadable: off). Read ahead of the full
/// settings load, because programs are translated from the start on.
pub fn full_rt_asked(path: &Path) -> bool {
    if let Some(v) = pegasus_core::env::var("PEGASUS_FULL_RT").ok().as_deref().and_then(switch_word) {
        return v >= 0.5;
    }
    let Ok(text) = std::fs::read_to_string(path) else {
        return false;
    };
    let file = file::File::parse(&text);
    let mut on = false;
    for e in file.entries() {
        if e.key == "full_rt" {
            on = switch_word(e.value).is_some_and(|v| v >= 0.5);
        }
    }
    on
}

/// Fixes Full RT for this run from [`full_rt_asked`], before the title
/// starts; whether it is on.
pub fn fix_full_rt(path: &Path) -> bool {
    pegasus_gpu::fullrt::ask(full_rt_asked(path));
    pegasus_gpu::fullrt::on()
}

/// Under Full RT, the value its dials give the title's setting `key`
/// (`pegasus_gpu::fullrt::DIALS`) in place of the settings file's.
fn full_rt_dial(key: &str) -> Option<f64> {
    if !pegasus_gpu::fullrt::dials() {
        return None;
    }
    pegasus_gpu::fullrt::DIALS.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

/// The choice of `s` whose text is `value` (any case) or whose number it
/// is; `Some(None)` for `default`, `None` if it is neither.
fn parse(s: &Setting, value: &str) -> Option<Pick> {
    let value = value.trim();
    if value.eq_ignore_ascii_case("default") {
        return Some(None);
    }
    if matches!(s.key, "frame_rate" | "desired_fps")
        && (value.eq_ignore_ascii_case("uncapped")
            || value.eq_ignore_ascii_case("unlocked")
            || value.eq_ignore_ascii_case("0 (Uncapped)"))
    {
        return s.choices.iter().position(|c| c.value == 0.0).map(Some);
    }
    if s.key == "render_resolution" && value.eq_ignore_ascii_case("auto (upscaler)") {
        return s.choices.iter().position(|c| c.value == 0.0).map(Some);
    }
    if s.key == "upscaler_mode" {
        if value.eq_ignore_ascii_case("dlaa") || value.eq_ignore_ascii_case("native (dlaa)") {
            return s.choices.iter().position(|c| (c.value - 1.0).abs() < 1e-4).map(Some);
        }
        if value.eq_ignore_ascii_case("ultra_performance") {
            return s
                .choices
                .iter()
                .position(|c| c.text.eq_ignore_ascii_case("ultra performance"))
                .map(Some);
        }
    }
    if s.target == Target::ConsoleProfile
        && let Some(v) = parse_console_profile(value)
    {
        return s.choices.iter().position(|c| (c.value - v).abs() < 1e-4).map(Some);
    }
    if let Some(i) = s
        .choices
        .iter()
        .position(|c| c.text.eq_ignore_ascii_case(value))
    {
        return Some(Some(i));
    }
    let n = value.parse::<f64>().ok()?;
    s.choices
        .iter()
        .position(|c| (c.value - n).abs() < 1e-4)
        .map(Some)
}

/// The environment's value for `s`, if a variable overrides it at startup.
fn env(s: &Setting) -> Option<(String, f64)> {
    let (var, text) = if s.target == Target::ConsoleProfile {
        if let Ok(t) = pegasus_core::env::var("PEGASUS_CONSOLE_PROFILE") {
            ("PEGASUS_CONSOLE_PROFILE", t)
        } else if let Ok(t) = pegasus_core::env::var("PEGASUS_CONSOLE") {
            ("PEGASUS_CONSOLE", t)
        } else if let Ok(t) = pegasus_core::env::var("PEGASUS_SERIES_S") {
            ("PEGASUS_SERIES_S", t)
        } else {
            return None;
        }
    } else {
        let var = s.env?;
        (var, pegasus_core::env::var(var).ok()?)
    };
    let value = match s.target {
        Target::RenderResolution => {
            let trimmed = text.trim();
            if trimmed.eq_ignore_ascii_case("auto")
                || trimmed.eq_ignore_ascii_case("auto (upscaler)")
                || trimmed == "0"
            {
                Some(0.0)
            } else {
                s.choices
                    .iter()
                    .find(|c| c.text.eq_ignore_ascii_case(trimmed))
                    .map(|c| c.value)
                    .or_else(|| parse_dimensions(trimmed).map(|(w, h)| size(w, h)))
            }
        }
        Target::UpscalerScale => {
            let trimmed = text.trim();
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
                trimmed
                    .parse::<f64>()
                    .ok()
                    .filter(|v| (0.33..=1.0).contains(v))
            }
        }
        Target::UpscalerModel => match text.trim().to_ascii_lowercase().as_str() {
            "0" | "auto" => Some(0.0),
            "1" | "cnn" | "e" => Some(1.0),
            "2" | "transformer" | "m" | "k" | "j" => Some(2.0),
            _ => None,
        },
        Target::Field { kind: Kind::Bool, .. } => match text.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "no" | "off" => Some(0.0),
            "1" | "true" | "yes" | "on" => Some(1.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        Target::Field { .. } => {
            let trimmed = text.trim();
            if matches!(s.key, "frame_rate" | "desired_fps")
                && (trimmed.eq_ignore_ascii_case("uncapped") || trimmed.eq_ignore_ascii_case("unlocked"))
            {
                Some(0.0)
            } else {
                let min = if matches!(s.key, "frame_rate" | "desired_fps") { 0 } else { 1 };
                trimmed
                    .parse::<u32>()
                    .ok()
                    .filter(|r| (min..=1000).contains(r))
                    .map(f64::from)
            }
        }
        Target::Upscaler | Target::FrameGenerator => match text.trim() {
            "0" if s.target == Target::Upscaler => Some(0.0),
            "1" => Some(1.0),
            "2" => Some(2.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        Target::Sharpening => match text.trim() {
            t if t.eq_ignore_ascii_case("off") => Some(0.0),
            t => t.parse::<f64>().ok().filter(|v| (0.0..=1.0).contains(v)),
        },
        Target::Exposure => match text.trim() {
            t if t.eq_ignore_ascii_case("off") => Some(0.0),
            t => t.parse::<f64>().ok().filter(|v| (-2.0..=2.0).contains(v)),
        },
        Target::Reflex => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(text.trim())).map(|c| c.value),
        Target::FrameGenerationEnabled | Target::RayReconstruction | Target::FullRt => {
            switch_word(&text)
        }
        Target::FrameGeneration => match text.trim().to_ascii_lowercase().as_str() {
            "0" | "off" => Some(0.0),
            "1" | "2" | "2x" => Some(1.0),
            "3" | "3x" => Some(2.0),
            "4" | "4x" => Some(3.0),
            "5" | "5x" => Some(4.0),
            "6" | "6x" => Some(5.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        Target::ConsoleProfile => {
            let trimmed = text.trim();
            if var == "PEGASUS_SERIES_S" {
                match trimmed.to_ascii_lowercase().as_str() {
                    "1" | "true" | "yes" | "on" => Some(1.0),
                    "0" | "false" | "no" | "off" => Some(0.0),
                    _ => parse_console_profile(trimmed),
                }
            } else {
                parse_console_profile(trimmed)
            }
        }
        Target::OutputSize { .. } => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(text.trim())).map(|c| c.value),
        Target::TextureDetail => match text.trim() {
            "0" => Some(0.0),
            "1" => Some(1.0),
            "2" => Some(2.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        Target::Language => {
            let trimmed = text.trim();
            if trimmed.eq_ignore_ascii_case("auto") || trimmed.eq_ignore_ascii_case("system") {
                Some(-1.0)
            } else {
                pegasus_core::i18n::language_tag(trimmed)
                    .and_then(|tag| s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(tag)))
                    .map(|c| c.value)
            }
        }
        Target::PerfOverlay => match text.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "no" | "off" => Some(0.0),
            "1" | "true" | "yes" | "on" => Some(1.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        Target::OverlayStyle => match text.trim() {
            "0" => Some(0.0),
            "1" => Some(1.0),
            "2" => Some(2.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
    };
    match value {
        Some(v) => Some((text.trim().to_owned(), v)),
        None => {
            tracing::warn!("settings: {var}={text} is not a value this option takes, not used");
            None
        }
    }
}

/// Gives the layer the value of one of its own options that takes effect
/// while the title runs (`None`: its default); nothing for the others.
fn ours(target: Target, value: Option<f64>) {
    use pegasus_gpu::reflex::{self, Mode};
    match target {
        Target::RenderResolution => {
            let explicit = value.filter(|&v| v > 0.0).map(size_of);
            pegasus_gpu::dlss::ask_render_size(explicit);
        }
        Target::Reflex => reflex::set(match value {
            Some(0.0) => Mode::Off,
            Some(2.0) => Mode::Boost,
            _ => Mode::On,
        }),
        Target::FrameGenerationEnabled | Target::FrameGeneration | Target::ConsoleProfile => {}
        Target::Upscaler => pegasus_gpu::dlss::ask_upscaler(value.map(|v| v as u32)),
        Target::UpscalerModel => pegasus_gpu::dlss::ask_model(value.map(|v| v as u32)),
        Target::RayReconstruction => pegasus_gpu::dlss::ask_ray_reconstruction(value.is_some_and(|v| v >= 0.5)),
        // What this run has was fixed before the title started (`full_rt_asked`); a change
        // is for the next start, and the menu's line says so.
        Target::FullRt => pegasus_gpu::fullrt::ask(value.is_some_and(|v| v >= 0.5)),
        Target::UpscalerScale => pegasus_gpu::dlss::ask_scale(value.unwrap_or(0.5)),
        Target::Sharpening => pegasus_gpu::sharpen::ask(value.unwrap_or(0.0)),
        Target::Exposure => pegasus_gpu::planes::ask_exposure(value.unwrap_or(0.0)),
        Target::FrameGenerator => pegasus_gpu::dlssfg::ask_generator(value.map(|v| v as u32)),
        Target::TextureDetail => pegasus_gpu::cardmem::ask_texture_drop(value.unwrap_or(0.0) as u32),
        Target::Language => {
            const LANG_TAGS: [&str; 7] = ["en", "de", "fr", "pl", "tr", "zh-CN", "zh-TW"];
            let tag = match value {
                Some(v) if v >= 0.0 => LANG_TAGS.get(v as usize).copied(),
                _ => None,
            };
            pegasus_core::i18n::set_language(tag);
        }
        Target::PerfOverlay => {
            if let Some(v) = value {
                pegasus_gpu::overlay::perf::set_shown(v >= 0.5);
            }
        }
        Target::OverlayStyle => {
            if let Some(v) = value {
                let s = match v.round() as i32 {
                    0 => pegasus_gpu::overlay::perf::OverlayStyle::Simple,
                    1 => pegasus_gpu::overlay::perf::OverlayStyle::Medium,
                    _ => pegasus_gpu::overlay::perf::OverlayStyle::Extended,
                };
                pegasus_gpu::overlay::perf::set_style(s);
            }
        }
        Target::Field { .. } | Target::OutputSize { .. } => {}
    }
}

/// Synchronizes frame generation (`dlssfg::ask`) from `frame_generation_enabled` and `frame_generation`.
pub(super) fn sync_frame_generation(opts: &[Opt]) {
    let enabled = opts
        .iter()
        .find(|o| o.def.target == Target::FrameGenerationEnabled)
        .and_then(Opt::written)
        .is_some_and(|v| v >= 0.5);
    if !enabled {
        pegasus_gpu::dlssfg::ask(0);
        return;
    }
    let mult = opts
        .iter()
        .find(|o| o.def.target == Target::FrameGeneration)
        .and_then(Opt::written)
        .unwrap_or(1.0)
        .round()
        .clamp(1.0, 5.0) as u32;
    pegasus_gpu::dlssfg::ask(mult);
}

fn display_choice(target: Target, text: &str) -> String {
    if target == Target::Language {
        return pegasus_core::i18n::language_name(text).unwrap_or(text).to_owned();
    }
    if target == Target::RenderResolution && text == "auto" {
        return pegasus_core::i18n::text("menu.choice.auto_upscaler").to_owned();
    }
    if target == Target::ConsoleProfile {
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
    key.map_or_else(|| text.to_owned(), |k| pegasus_core::i18n::text(k).to_owned())
}

/// The menu's line for an option: for one of the title's that Full RT holds
/// in this run, the value it is held at; else [`ours_status`].
fn status_of(def: &Setting) -> String {
    if let Some(v) = full_rt_dial(def.key) {
        let held = def
            .choices
            .iter()
            .find(|c| (c.value - v).abs() < 1e-4)
            .map_or_else(|| v.to_string(), |c| display_choice(def.target, c.text));
        return pegasus_core::i18n::format("status.full_rt_dial", &[&held]);
    }
    ours_status(def.target)
}

/// How one of the layer's own options stands, where it can say: a line
/// for the menu, empty with nothing to say.
fn ours_status(target: Target) -> String {
    match target {
        Target::Reflex => pegasus_gpu::reflex::status(),
        Target::FrameGenerationEnabled | Target::FrameGeneration | Target::FrameGenerator => {
            pegasus_gpu::dlssfg::status()
        }
        Target::RenderResolution | Target::Upscaler | Target::UpscalerModel | Target::UpscalerScale => {
            pegasus_gpu::dlss::status()
        }
        Target::RayReconstruction => pegasus_gpu::dlss::ray_reconstruction_status(),
        Target::FullRt => pegasus_gpu::fullrt::status(),
        Target::Sharpening => pegasus_gpu::sharpen::status(),
        Target::Exposure => pegasus_gpu::planes::exposure_status(),
        Target::TextureDetail => pegasus_gpu::cardmem::texture_drop_status(),
        Target::ConsoleProfile
        | Target::Language
        | Target::PerfOverlay
        | Target::OverlayStyle
        | Target::Field { .. }
        | Target::OutputSize { .. } => String::new(),
    }
}

/// Reads `console_profile` from `settings.ini` before full settings load, returning
/// `None` if absent or set to `default`.
pub fn console_profile_from_file(path: &Path) -> Option<crate::console::Console> {
    let text = std::fs::read_to_string(path).ok()?;
    let file = file::File::parse(&text);
    let mut picked = None;
    for e in file.entries() {
        if e.key == "console_profile" {
            let v = e.value.trim();
            if v.eq_ignore_ascii_case("default") {
                picked = None;
            } else if let Some(n) = parse_console_profile(v) {
                picked = Some(if n >= 0.5 {
                    crate::console::Console::SeriesS
                } else {
                    crate::console::Console::SeriesX
                });
            }
        }
    }
    picked
}

/// Env vars overriding saved user settings that [`save_and_restart`] strips so the relaunched
/// instance honors the freshly written `settings.ini` while keeping structural paths (`PEGASUS_DATA_DIR`, etc.).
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
    "LARP_RESOLUTION",
    "LARP_SCENE_RESOLUTION",
    "LARP_RENDER_RESOLUTION",
    "LARP_FRAME_RATE",
    "LARP_DESIRED_FPS",
    "LARP_UPSCALER",
    "LARP_UPSCALER_MODEL",
    "LARP_UPSCALER_SCALE",
    "LARP_FRAME_GENERATION",
    "LARP_FRAME_GENERATOR",
    "LARP_CONSOLE_PROFILE",
    "LARP_SERIES_S",
    "LARP_CONSOLE",
    "LARP_LANGUAGE",
    "LARP_PERF_OVERLAY",
    "LARP_OVERLAY_STYLE",
    "LARP_TEXTURE_DETAIL",
    "LARP_SHARPENING",
    "LARP_EXPOSURE",
    "LARP_REFLEX",
    "LARP_ASYNC_COMPUTE",
    "LARP_DLSS_PRESET",
    "LARP_START_MENU",
    "LARP_CONTROLS",
    "LARP_MOUSE_CAMERA",
    "LARP_MAP_MOUSE",
    "LARP_PROMPTS",
    "LARP_MOUSE_SENS",
    "LARP_ADS_SENS",
    "LARP_MOUSE_INVERT_Y",
    "LARP_WHEEL_SCROLL_INVERT",
    "LARP_KEYBOARD_DRIVING",
    "LARP_VEHICLE_AUTO_CENTER",
    "LARP_LMB_MELEE",
    "LARP_WALK_KEY",
];

/// Filters CLI arguments for [`save_and_restart`], stripping `--console` / `--lang` flags
/// (before `--`) so saved `console_profile` and `language` take effect cleanly.
pub fn filter_restart_args<I>(args: I) -> Vec<std::ffi::OsString>
where
    I: IntoIterator<Item = std::ffi::OsString>,
{
    let mut out = Vec::new();
    let mut iter = args.into_iter();
    let mut after_double_dash = false;
    while let Some(arg) = iter.next() {
        if after_double_dash {
            out.push(arg);
            continue;
        }
        let s = arg.to_string_lossy();
        if s == "--" {
            after_double_dash = true;
            out.push(arg);
            continue;
        }
        if s == "--console" || s == "--lang" {
            let _ = iter.next();
            continue;
        }
        if s.starts_with("--console=") || s.starts_with("--lang=") {
            continue;
        }
        out.push(arg);
    }
    out
}

fn restart_snapshot(s: &State) -> (PathBuf, String) {
    (s.path.clone(), s.file.text())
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
                Err(e) => {
                    eprintln!(
                        "settings       Save & Restart: failed to spawn {}: {e}",
                        exe.display()
                    );
                    tracing::warn!(%e, "settings: Save & Restart failed to spawn replacement");
                }
            }
            // Note: `lifecycle::end()` already saves the pipeline cache before `TerminateProcess`.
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
        STATE.try_lock().is_ok(),
        "STATE mutex must not be locked during restart shutdown"
    );
    let _cmd = build_restart_command(&exe, &args);
    *LAST_RESTART_CAPTURE.lock().unwrap_or_else(|e| e.into_inner()) = Some((exe, args));
}

/// Flushes `settings.ini` to disk, hides overlays / unlocks cursor, and hands off a clean
/// replacement launch + process termination to [`crate::modules::lifecycle::end_title`].
///
/// Must never be called while `STATE` is locked.
pub(super) fn save_and_restart_unlocked(snapshot: Option<(PathBuf, String)>) -> Result<(), String> {
    #[cfg(test)]
    assert!(
        STATE.try_lock().is_ok(),
        "STATE mutex must not be locked when save_and_restart_unlocked runs"
    );

    if let Some((path, text)) = snapshot {
        save(&path, &text).map_err(|e| format!("failed to write {}: {e}", path.display()))?;
        println!("settings       Save & Restart: flushed {}", path.display());
    }

    let exe = std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    let args = filter_restart_args(std::env::args_os().skip(1));

    crate::modules::gameinput::mouse::release_cursor();
    pegasus_gpu::overlay::hide();
    menu::clear_overlay_flags();

    trigger_restart_shutdown(exe, args);
    Ok(())
}

/// Flushes `settings.ini` to disk, spawns a clean replacement instance without user-setting
/// override env vars (preserving structural paths like `PEGASUS_DATA_DIR`), and exits cleanly
/// off the calling thread via [`crate::modules::lifecycle::end_title`].
pub fn save_and_restart() -> Result<(), String> {
    let snapshot = {
        let guard = state();
        guard.as_ref().map(restart_snapshot)
    };
    save_and_restart_unlocked(snapshot)
}

/// Writes the file's text, through a new file put in its place.
fn save(path: &Path, text: &str) -> std::io::Result<()> {
    let new = path.with_extension("ini.new");
    std::fs::write(&new, text)?;
    std::fs::rename(&new, path)
}

/// Reads the settings file at `path`, writing it with its defaults first
/// if there is none, and says in the log what it changes. Call before the
/// title runs.
/// Returns the explicitly requested output resolution `(width, height)` from
/// `PEGASUS_RESOLUTION` or `settings.ini`, or `None` when left at default.
pub fn requested_resolution() -> Option<(u32, u32)> {
    let guard = state();
    let s = guard.as_ref()?;
    for o in &s.opts {
        if matches!(o.def.target, Target::OutputSize { .. }) {
            let val = o
                .env
                .as_ref()
                .map(|(_, v)| *v)
                .or_else(|| o.running.map(|i| o.def.choices[i].value));
            if let Some(v) = val {
                return Some(size_of(v));
            }
        }
    }
    None
}

pub fn load(path: PathBuf) {
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let text = file::default_text();
            match save(&path, &text) {
                Ok(()) => println!(
                    "settings       {} written with its defaults",
                    path.display()
                ),
                Err(e) => tracing::warn!(
                    "settings: {} not written ({e}), the defaults are used",
                    path.display()
                ),
            }
            text
        }
        Err(e) => {
            tracing::warn!(
                "settings: {} not read ({e}), the defaults are used",
                path.display()
            );
            String::new()
        }
    };
    let file = file::File::parse(&text);
    let mut opts: Vec<Opt> = SETTINGS
        .iter()
        .map(|def| Opt {
            def,
            wanted: None,
            running: None,
            queued: None,
            title: None,
            env: env(def),
        })
        .collect();
    for line in file.strays() {
        tracing::warn!(
            "settings: {} line {line}: not a `key = value` line, ignored",
            path.display()
        );
    }
    let mut has_fg_enabled_entry = false;
    let mut legacy_fg_from_mult: Option<bool> = None;
    for e in file.entries() {
        if e.key == "frame_generation_enabled" {
            has_fg_enabled_entry = true;
        }
        let Some(o) = opts.iter_mut().find(|o| o.def.key == e.key) else {
            tracing::warn!(
                "settings: {} line {}: unknown key `{}`, ignored",
                path.display(),
                e.line,
                e.key
            );
            continue;
        };
        if o.def.key == "frame_generation"
            && (e.value.trim() == "0" || e.value.trim().eq_ignore_ascii_case("off"))
        {
            o.wanted = None;
            legacy_fg_from_mult = Some(false);
            continue;
        }
        match parse(o.def, e.value) {
            Some(pick) => {
                o.wanted = pick;
                if o.def.key == "frame_generation" && pick.is_some() {
                    legacy_fg_from_mult = Some(true);
                }
            }
            None => tracing::warn!(
                "settings: {} line {}: `{}` is not a value of {} ({}), ignored",
                path.display(),
                e.line,
                e.value,
                e.key,
                file::values(o.def)
            ),
        }
    }
    if !has_fg_enabled_entry
        && legacy_fg_from_mult == Some(true)
        && let Some(o) = opts.iter_mut().find(|o| o.def.target == Target::FrameGenerationEnabled)
    {
        o.wanted = Some(1);
    }
    let fg_env = opts
        .iter()
        .position(|o| o.def.target == Target::FrameGeneration)
        .and_then(|idx| opts[idx].env.clone().map(|pair| (idx, pair)));
    if let Some((fg_idx, (env_text, v))) = fg_env {
        if v < 0.5 {
            opts[fg_idx].env = None;
            if let Some(en) = opts.iter_mut().find(|o| o.def.target == Target::FrameGenerationEnabled) {
                en.env = Some((env_text, 0.0));
            }
        } else if let Some(en) = opts.iter_mut().find(|o| o.def.target == Target::FrameGenerationEnabled) {
            en.env = Some(("on".to_owned(), 1.0));
        }
    }
    for o in &mut opts {
        o.running = o
            .env
            .as_ref()
            .and_then(|(_, v)| o.choice_for_value(*v))
            .or(o.wanted);
        if o.def.target == Target::ConsoleProfile && o.running.is_none() {
            o.running = Some(usize::from(pegasus_gpu::console::current() == crate::console::Console::SeriesS));
        }
        if o.def.key == "frame_rate" {
            pegasus_gpu::frame::set_uncapped(o.written().is_some_and(|v| v == 0.0));
            if let Some(v) = o.written() {
                pegasus_gpu::frame::set_target_fps(v as u32);
            }
        }
        let env_locks_overlay = (o.def.target == Target::PerfOverlay
            && pegasus_core::env::is_set("PEGASUS_PERF_OVERLAY"))
            || (o.def.target == Target::OverlayStyle
                && pegasus_core::env::is_set("PEGASUS_OVERLAY_STYLE"));
        if !env_locks_overlay && (o.def.target != Target::Language || o.written().is_some()) {
            ours(o.def.target, o.written());
        }
    }
    sync_frame_generation(&opts);
    let set: Vec<String> = opts
        .iter()
        .filter(|o| o.wanted.is_some())
        .map(|o| format!("{}={}", o.def.key, o.text(o.wanted)))
        .collect();
    let fixed: Vec<String> = opts
        .iter()
        .filter_map(|o| {
            o.env
                .as_ref()
                .map(|(t, _)| format!("{}={t} ({})", o.def.key, o.def.env.unwrap_or_default()))
        })
        .collect();
    println!(
        "settings       {}: {}{}",
        path.display(),
        if set.is_empty() {
            "every option at default (the title's own values)".to_owned()
        } else {
            format!(
                "{} of {} options set: {}",
                set.len(),
                opts.len(),
                set.join(", ")
            )
        },
        if fixed.is_empty() {
            String::new()
        } else {
            format!("; fixed by the environment: {}", fixed.join(", "))
        }
    );
    for o in opts.iter().filter(|o| matches!(o.def.target, Target::OutputSize { .. })) {
        let given = match (&o.env, o.running) {
            (Some((_, v)), _) => format!("{} from {}", o.number(*v), o.def.env.unwrap_or_default()),
            (None, Some(i)) => format!("{} from {}", o.def.choices[i].text, path.display()),
            (None, None) => "the title's own, its saved setting".to_owned(),
        };
        println!("resolution     the title's output size this run: {given}");
    }
    let mut st = State {
        path,
        file,
        opts,
        menu: menu::Menu::default(),
        manager: None,
        live: false,
        applied: false,
    };
    menu::maybe_auto_open(&mut st);
    *state() = Some(st);
    #[cfg(windows)]
    {
        pegasus_gpu::on_presenter_message(Some(
            crate::modules::gameinput::mouse::handle_window_message,
        ));
    }
}

/// The title's settings manager is hooked: its apply always, its update's
/// condition if `live` (else every change waits for the next start).
pub fn hooked(manager: &'static SettingsManager, live: bool) {
    if let Some(s) = state().as_mut() {
        s.manager = Some(manager);
        s.live = live;
        menu::refresh_if_open(s);
    }
    #[cfg(feature = "diagnostics")]
    if live {
        let _ = count::TABLE.set(manager);
        pegasus_gpu::on_report(count::report);
    }
}

/// Re-renders an already-open `F1` menu after late subsystem initialization
/// (for example `dlss::prepare()` / `render_phases()` when `PEGASUS_START_MENU` is set).
pub fn refresh_menu() {
    if let Some(s) = state().as_ref() {
        menu::refresh_if_open(s);
    }
}

/// Diagnostics: what the hooks of the manager's update and of its condition
/// saw since the last report, so a run's log says whether a change made in
/// the menu was given, held by a flag of the manager ([`asking`] gives
/// nothing while either is set), and committed by an update.
#[cfg(feature = "diagnostics")]
mod count {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use pegasus_game::hooks::SettingsManager;

    /// The manager's offsets, read at every entry without the state's lock.
    pub(super) static TABLE: OnceLock<&'static SettingsManager> = OnceLock::new();
    /// Updates entered, and times the update's condition was asked.
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static ASKED: AtomicU64 = AtomicU64::new(0);
    /// Of them, with the pending flag set and with the restart flag set at
    /// entry, whether or not a change of ours waited.
    static PENDING: AtomicU64 = AtomicU64::new(0);
    static RESTART: AtomicU64 = AtomicU64::new(0);
    /// Of them, with a change of ours waiting, and of those held by a flag.
    static WAITING: AtomicU64 = AtomicU64::new(0);
    static HELD: AtomicU64 = AtomicU64::new(0);
    /// Sets of ours given, and of those the title took as no change.
    static GIVEN: AtomicU64 = AtomicU64::new(0);
    static UNCHANGED: AtomicU64 = AtomicU64::new(0);

    /// At the update's entry.
    ///
    /// # Safety
    /// As [`super::updating`].
    pub(super) unsafe fn entered(manager: usize) {
        CALLS.fetch_add(1, Relaxed);
        let Some(m) = TABLE.get() else { return };
        // SAFETY: the manager's flag bytes (the caller; offsets of the table).
        let (pending, restart) = unsafe {
            (
                ((manager + m.pending_flag_at) as *const u8).read() != 0,
                ((manager + m.restart_flag_at) as *const u8).read() != 0,
            )
        };
        PENDING.fetch_add(u64::from(pending), Relaxed);
        RESTART.fetch_add(u64::from(restart), Relaxed);
    }

    pub(super) fn asked() {
        ASKED.fetch_add(1, Relaxed);
    }

    pub(super) fn waiting() {
        WAITING.fetch_add(1, Relaxed);
    }

    pub(super) fn held() {
        HELD.fetch_add(1, Relaxed);
    }

    pub(super) fn given(changed: bool) {
        GIVEN.fetch_add(1, Relaxed);
        UNCHANGED.fetch_add(u64::from(!changed), Relaxed);
    }

    /// The report's line: when the update ran or a change of ours waits.
    pub(super) fn report() {
        let take = |c: &AtomicU64| c.swap(0, Relaxed);
        let (calls, asked) = (take(&CALLS), take(&ASKED));
        let (pending, restart) = (take(&PENDING), take(&RESTART));
        let (waiting, held) = (take(&WAITING), take(&HELD));
        let (given, unchanged) = (take(&GIVEN), take(&UNCHANGED));
        let queued = super::QUEUED.load(Relaxed);
        if calls == 0 && given == 0 && !queued {
            return;
        }
        tracing::debug!(
            "settings manager's update since the last report: {calls} calls, at entry the pending flag set in \
             {pending} and the restart flag in {restart}; its condition asked {asked} times, {waiting} with a \
             change of ours waiting, {held} of them held by a flag; {given} sets given ({unchanged} taken as no \
             change); a change of ours waiting now: {}",
            if queued { "yes" } else { "no" }
        );
    }
}

/// Reads a field of a settings block.
///
/// # Safety
/// `block` must be a settings block of [`BLOCK_SIZE`] bytes.
unsafe fn read(block: *const u8, at: usize, kind: Kind) -> f64 {
    // SAFETY: inside the block, by the caller and the table.
    unsafe {
        let p = block.add(at);
        match kind {
            Kind::Bool => f64::from(p.read()),
            Kind::U32 => f64::from(p.cast::<u32>().read_unaligned()),
            Kind::I32 => f64::from(p.cast::<i32>().read_unaligned()),
            Kind::F32 => f64::from(p.cast::<f32>().read_unaligned()),
        }
    }
}

/// Writes a field of a settings block.
///
/// # Safety
/// As [`read`], and the block writable.
unsafe fn write(block: *mut u8, at: usize, kind: Kind, v: f64) {
    // SAFETY: inside the block, by the caller and the table.
    unsafe {
        let p = block.add(at);
        match kind {
            Kind::Bool => p.write(u8::from(v != 0.0)),
            Kind::U32 => p.cast::<u32>().write_unaligned(v as u32),
            Kind::I32 => p.cast::<i32>().write_unaligned(v as i32),
            Kind::F32 => p.cast::<f32>().write_unaligned(v as f32),
        }
    }
}

/// The value an option has in a settings block; `None` for one of the
/// layer's own options.
///
/// # Safety
/// As [`read`].
unsafe fn get(block: *const u8, target: Target) -> Option<f64> {
    // SAFETY: the caller's block; the offsets lie inside it (the table).
    unsafe {
        match target {
            Target::Field { at, kind } => Some(read(block, at, kind)),
            Target::OutputSize { width_at, height_at } => Some(size(
                read(block, width_at, Kind::U32) as u32,
                read(block, height_at, Kind::U32) as u32,
            )),
            Target::RenderResolution
            | Target::UpscalerScale
            | Target::Reflex
            | Target::Upscaler
            | Target::UpscalerModel
            | Target::RayReconstruction
            | Target::FullRt
            | Target::Sharpening
            | Target::Exposure
            | Target::FrameGenerationEnabled
            | Target::FrameGeneration
            | Target::FrameGenerator
            | Target::ConsoleProfile
            | Target::TextureDetail
            | Target::Language
            | Target::PerfOverlay
            | Target::OverlayStyle => None,
        }
    }
}

/// Puts an option's value into a settings block; nothing for one of the
/// layer's own options.
///
/// # Safety
/// As [`write`].
unsafe fn put(block: *mut u8, target: Target, v: f64) {
    // SAFETY: the caller's block; the offsets lie inside it (the table).
    unsafe {
        match target {
            Target::Field { at, kind } => write(block, at, kind, v),
            Target::OutputSize { width_at, height_at } => {
                let (w, h) = size_of(v);
                write(block, width_at, Kind::U32, f64::from(w));
                write(block, height_at, Kind::U32, f64::from(h));
                // When rendering below 4K (e.g. 2560x1440 or 1920x1080 on Series X), enable
                // the title's legacy 4K UI layout flag (+0x638) and size (+0x63C/+0x640) so
                // HUD/menus scale properly and match the patched UI memory pool (Issues #7, #14).
                if (w, h) != (3840, 2160) {
                    write(block, 0x638, Kind::Bool, 1.0);
                    write(block, 0x63C, Kind::U32, 3840.0);
                    write(block, 0x640, Kind::U32, 2160.0);
                }
            }
            Target::RenderResolution
            | Target::UpscalerScale
            | Target::Reflex
            | Target::Upscaler
            | Target::UpscalerModel
            | Target::RayReconstruction
            | Target::FullRt
            | Target::Sharpening
            | Target::Exposure
            | Target::FrameGenerationEnabled
            | Target::FrameGeneration
            | Target::FrameGenerator
            | Target::ConsoleProfile
            | Target::TextureDetail
            | Target::Language
            | Target::PerfOverlay
            | Target::OverlayStyle => {}
        }
    }
}

/// At the entry of `frame_settings_mgr_apply(manager, block, flag)`: our
/// values into `block`, which the title is about to make current; the
/// title's own values read from it first where ours are not in it.
///
/// # Safety
/// `block` must be the title's settings block, [`BLOCK_SIZE`] bytes,
/// writable, and not read by another thread meanwhile.
pub unsafe fn applying(block: *mut u8) {
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    let first = !s.applied;
    s.applied = true;
    let mut ours = Vec::new();
    let mut sync_overridden = false;
    for o in &mut s.opts {
        if o.def.key == "sync_interval" && o.written().is_some() {
            sync_overridden = true;
        }
        // SAFETY: the caller's block.
        let Some(was) = (unsafe { get(block, o.def.target) }) else {
            continue;
        };
        // Under Full RT its dials stand over the file's and the environment's values
        // (`pegasus_gpu::fullrt::DIALS`); the option keeps what the file says.
        let dial = full_rt_dial(o.def.key);
        match dial.or(o.written()) {
            None => o.title = Some(was),
            Some(v) => {
                if first {
                    o.title = Some(was);
                }
                // SAFETY: as above, and writable (the caller).
                unsafe { put(block, o.def.target, v) };
                if first {
                    ours.push(format!(
                        "{} {}{} (the title's {})",
                        o.def.key,
                        o.number(v),
                        if dial.is_some() { " by full ray tracing" } else { "" },
                        o.number(was)
                    ));
                }
                if o.def.env == Some("PEGASUS_FRAME_RATE") && o.env.is_some() && was != v {
                    println!(
                        "frame rate     the title's settings held a cap of {was} frames a second: made {v} (PEGASUS_FRAME_RATE)"
                    );
                }
            }
        }
    }
    if let Some(rate) = unsafe { get(block, Target::Field { at: 0x660, kind: Kind::U32 }) } {
        let uncapped = rate == 0.0;
        pegasus_gpu::frame::set_uncapped(uncapped);
        pegasus_gpu::frame::set_target_fps(rate as u32);
        if (uncapped || rate > 60.0) && !sync_overridden {
            // SAFETY: inside the settings block (+0x664 is sync_interval).
            unsafe { write(block, 0x664, Kind::U32, 0.0) };
        }
    }
    if first {
        menu::refresh_if_open(s);
        println!(
            "settings       the title's first settings apply: {}",
            if ours.is_empty() {
                "nothing of ours in it".to_owned()
            } else {
                format!("ours put in: {}", ours.join(", "))
            }
        );
    }
}

/// At the entry of `frame_settings_mgr_update(manager)`, in a diagnostics
/// build: counted.
///
/// # Safety
/// `manager` must be the title's settings manager.
#[cfg(feature = "diagnostics")]
pub unsafe fn updating(manager: usize) {
    // SAFETY: the caller's.
    unsafe { count::entered(manager) };
}

/// At the entry of `frame_settings_mgr_needs_update(manager)`: a change
/// waiting to take effect in this run goes to the manager's set in a copy
/// of its current block, unless the manager holds a pending or a
/// restart-pending block of its own (then at a later frame).
///
/// The place is the title's: the manager's update is a node of a job
/// graph the title begins every frame, and this function is the node's
/// condition. With the settings file idle and nothing pending it answers
/// no and the update is not entered, which is every frame of the world;
/// the update itself is no place to hand a change over. The condition is
/// asked every frame, after the frame before's run of the graph was waited
/// for and before this one's update can be queued, so the set races with
/// no update, and its answer then has the pending flag the set raised:
/// the update commits the change in the same frame. A change of the
/// restart list needs no update (`pegasus_game::settings::When::Reset`).
///
/// # Safety
/// `manager` must be the title's settings manager, at the entry of its
/// update's condition.
pub unsafe fn asking(manager: usize) {
    #[cfg(feature = "diagnostics")]
    count::asked();
    if !QUEUED.load(Ordering::Acquire) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    count::waiting();
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    let Some(m) = s.manager else { return };
    // SAFETY: the manager's flag bytes (the caller; offsets of the table).
    let busy = unsafe {
        ((manager + m.pending_flag_at) as *const u8).read() != 0
            || ((manager + m.restart_flag_at) as *const u8).read() != 0
    };
    if busy {
        #[cfg(feature = "diagnostics")]
        count::held();
        return;
    }
    // Aligned as the title's own blocks; a copy the title only reads.
    let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
    let block = copy.as_mut_ptr().cast::<u8>();
    // SAFETY: the manager's current block, BLOCK_SIZE bytes; written only
    // on this thread (by the apply).
    unsafe {
        std::ptr::copy_nonoverlapping((manager + m.current_at) as *const u8, block, BLOCK_SIZE)
    };
    let sync_custom = s.opts.iter().find(|o| o.def.key == "sync_interval").is_some_and(|o| {
        o.wanted.is_some() || o.env.is_some() || o.queued.is_some()
    });
    let sync_title = s
        .opts
        .iter()
        .find(|o| o.def.key == "sync_interval")
        .and_then(|o| o.title)
        .unwrap_or(1.0);
    let mut given = Vec::new();
    for o in &mut s.opts {
        let Some(pick) = o.queued.take() else {
            continue;
        };
        o.running = pick;
        // A dial Full RT holds stays as it holds it: the change is kept for the file and
        // for a run without Full RT.
        if full_rt_dial(o.def.key).is_some() {
            continue;
        }
        if o.def.target.in_block()
            && let Some(v) = pick.map(|i| o.def.choices[i].value).or(o.title)
        {
            // SAFETY: our copy, BLOCK_SIZE bytes.
            unsafe { put(block, o.def.target, v) };
            if o.def.key == "frame_rate" {
                let uncapped = v == 0.0;
                pegasus_gpu::frame::set_uncapped(uncapped);
                pegasus_gpu::frame::set_target_fps(v as u32);
                if !sync_custom {
                    let sync = if uncapped || v > 60.0 { 0.0 } else { sync_title };
                    // SAFETY: inside the settings block (+0x664 is sync_interval).
                    unsafe { write(block, 0x664, Kind::U32, sync) };
                }
            }
            given.push(format!("{}={}", o.def.key, o.number(v)));
        }
    }
    QUEUED.store(false, Ordering::Release);
    drop(guard);
    if given.is_empty() {
        return;
    }
    // SAFETY: the manager's vtable and its set slot (the table); the set
    // reads the copy (frame_settings_copy into its pending block) and does
    // not keep it.
    let changed = unsafe {
        let vtable = *(manager as *const usize);
        let set: extern "system" fn(usize, usize) -> u8 =
            std::mem::transmute(*((vtable + m.set_slot) as *const usize));
        set(manager, block as usize)
    };
    #[cfg(feature = "diagnostics")]
    count::given(changed & 1 != 0);
    println!(
        "settings       given at once to the title's settings manager ({}): {}{}",
        thread(),
        given.join(", "),
        if changed & 1 != 0 {
            ""
        } else {
            "; it took no change"
        }
    );
    drop(copy);
}

/// The calling thread, for the log.
fn thread() -> String {
    // SAFETY: a plain query.
    let id = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    format!("thread {id}")
}

#[cfg(test)]
mod tests {
    use super::{SETTINGS, parse};

    #[test]
    fn frame_rate_accepts_30_40_60_120_and_uncapped_aliases() {
        let s = SETTINGS
            .iter()
            .find(|s| s.key == "frame_rate")
            .expect("frame_rate setting");
        assert_eq!(parse(s, "30").flatten().map(|i| s.choices[i].value), Some(30.0));
        assert_eq!(parse(s, "60").flatten().map(|i| s.choices[i].value), Some(60.0));
        assert_eq!(parse(s, "120").flatten().map(|i| s.choices[i].value), Some(120.0));
        assert_eq!(parse(s, "0").flatten().map(|i| s.choices[i].value), Some(0.0));
        assert_eq!(parse(s, "uncapped").flatten().map(|i| s.choices[i].value), Some(0.0));
        assert_eq!(parse(s, "0 (Uncapped)").flatten().map(|i| s.choices[i].value), Some(0.0));
        assert_eq!(parse(s, "unlocked").flatten().map(|i| s.choices[i].value), Some(0.0));
        assert_eq!(parse(s, "90").flatten().map(|i| s.choices[i].value), Some(90.0));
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
            ["run", "game.exe", "--execute", "--stream-budget", "4096", "--", "-skipToIIS", "--console", "keep-me"]
        );
    }

    #[test]
    fn restart_stripped_env_list_clears_overrides_and_keeps_structural_paths() {
        let list = super::RESTART_STRIPPED_ENV_VARS;
        for req in [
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
            "LARP_RESOLUTION",
            "LARP_FRAME_RATE",
            "LARP_CONSOLE",
        ] {
            assert!(list.contains(&req), "missing {req}");
        }
        for keep in [
            "PEGASUS_DATA_DIR",
            "PEGASUS_CACHE_DIR",
            "PEGASUS_GAME_DIR",
            "PEGASUS_SHADER_REPLACE",
            "PEGASUS_DLSS_PATH",
            "PEGASUS_FSR_PATH",
            "PEGASUS_LOG",
        ] {
            assert!(!list.contains(&keep), "must preserve {keep}");
        }
    }

    #[test]
    fn console_profile_from_file_parses_series_s_x_and_default() {
        let dir = std::env::temp_dir().join(format!("pegasus_console_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("settings.ini");

        std::fs::write(&p, "[graphics]\nconsole_profile = default\n").unwrap();
        assert!(super::console_profile_from_file(&p).is_none());

        std::fs::write(&p, "[graphics]\nconsole_profile = series-s\n").unwrap();
        assert_eq!(super::console_profile_from_file(&p), Some(crate::console::Console::SeriesS));

        std::fs::write(&p, "[graphics]\nconsole_profile = Xbox Series X\n").unwrap();
        assert_eq!(super::console_profile_from_file(&p), Some(crate::console::Console::SeriesX));

        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn legacy_frame_generation_ini_maps_cleanly_to_enabled_and_multiplier() {
        let _serial = super::TEST_STATE_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("pegasus_fg_compat_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("settings.ini");

        // Legacy `frame_generation = 4x` without `frame_generation_enabled` enables FG + keeps 4x.
        std::fs::write(&p, "[display]\nframe_generation = 4x\n").unwrap();
        super::load(p.clone());
        assert_eq!(pegasus_gpu::dlssfg::ask(3), 0); // asked=3 stored cleanly (offered=0 in headless test)
        {
            let guard = super::state();
            let s = guard.as_ref().unwrap();
            let en = s.opts.iter().find(|o| o.def.key == "frame_generation_enabled").unwrap();
            let mult = s.opts.iter().find(|o| o.def.key == "frame_generation").unwrap();
            assert_eq!(en.wanted, Some(1));
            assert_eq!(mult.wanted, Some(2));
        }

        // Explicit `frame_generation_enabled = off` + `frame_generation = 6x` keeps 6x saved while FG disabled.
        std::fs::write(&p, "[display]\nframe_generation_enabled = off\nframe_generation = 6x\n").unwrap();
        super::load(p.clone());
        {
            let guard = super::state();
            let s = guard.as_ref().unwrap();
            let en = s.opts.iter().find(|o| o.def.key == "frame_generation_enabled").unwrap();
            let mult = s.opts.iter().find(|o| o.def.key == "frame_generation").unwrap();
            assert_eq!(en.wanted, Some(0));
            assert_eq!(mult.wanted, Some(4));
        }

        // Legacy `frame_generation = off` leaves enabled off cleanly.
        std::fs::write(&p, "[display]\nframe_generation = off\n").unwrap();
        super::load(p.clone());
        {
            let guard = super::state();
            let s = guard.as_ref().unwrap();
            let en = s.opts.iter().find(|o| o.def.key == "frame_generation_enabled").unwrap();
            assert_eq!(en.wanted, None);
        }

        *super::state() = None;
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn save_and_restart_flushes_unlocked_and_strips_override_envs() {
        let _serial = super::TEST_STATE_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("pegasus_restart_ext_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("settings.ini");
        std::fs::write(&p, "[display]\nframe_rate = 120\n").unwrap();

        super::load(p.clone());
        *super::LAST_RESTART_CAPTURE.lock().unwrap_or_else(|e| e.into_inner()) = None;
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
            assert!(removed.iter().any(|k| k == req), "missing env_remove for {req}");
        }

        *super::state() = None;
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_dir(&dir);
    }
}
