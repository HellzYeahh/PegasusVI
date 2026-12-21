//! Lossless comment-preserving `settings.ini` editor for `data\7952987A\settings.ini`.
//!
//! Reads and updates launcher quick-control keys in place while preserving every
//! user comment, blank line, section ordering, and all Pass 8 graphics/advanced dials.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsoleProfile {
    SeriesX,
    SeriesS,
    Ps5Pro,
}

impl ConsoleProfile {
    // Display order is independent of the legacy numeric settings.
    pub const ALL: [Self; 3] = [Self::SeriesX, Self::Ps5Pro, Self::SeriesS];

    pub fn as_ini(self) -> &'static str {
        match self {
            Self::SeriesX => "series-x",
            Self::SeriesS => "series-s",
            Self::Ps5Pro => "ps5-pro",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SeriesX => "Series X",
            Self::SeriesS => "Series S",
            Self::Ps5Pro => "PS5 Pro",
        }
    }

    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "s" | "series-s" | "series_s" | "series s" | "seriess" | "xbox series s" => {
                Self::SeriesS
            }
            "2" | "pro" | "ps5-pro" | "ps5_pro" | "ps5 pro" | "ps5pro" | "playstation5 pro"
            | "playstation 5 pro" => Self::Ps5Pro,
            _ => Self::SeriesX,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    Auto,
    Dlss,
    Fsr,
    Xess,
    Off,
    Custom,
}

impl Provider {
    fn from_ini(value: Option<&str>) -> Self {
        match value
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "default" | "auto" | "" => Self::Auto,
            "dlss" => Self::Dlss,
            "fsr" => Self::Fsr,
            "xess" => Self::Xess,
            "off" | "none" => Self::Off,
            _ => Self::Custom,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Dlss => "DLSS",
            Self::Fsr => "FSR",
            Self::Xess => "XeSS",
            Self::Off => "Off",
            Self::Custom => "Custom",
        }
    }

    fn token(self) -> Option<&'static str> {
        match self {
            Self::Auto => Some("default"),
            Self::Dlss => Some("dlss"),
            Self::Fsr => Some("fsr"),
            Self::Xess => Some("xess"),
            Self::Off => Some("off"),
            Self::Custom => None,
        }
    }
}

/// INI token and compact label. "native" is DLAA only with DLSS.
pub const SCALE_PRESETS: [(&str, &str); 6] = [
    ("default", "Default"),
    ("native", "Native"),
    ("quality", "Quality"),
    ("balanced", "Balanced"),
    ("performance", "Perf."),
    ("ultra performance", "Ultra Perf."),
];

fn scale_token(value: Option<&str>) -> Option<&'static str> {
    let value = value.unwrap_or("default").trim();
    if value.eq_ignore_ascii_case("dlaa") {
        return Some("native");
    }
    SCALE_PRESETS
        .iter()
        .map(|&(token, _)| token)
        .find(|t| t.eq_ignore_ascii_case(value))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameGenPreset {
    Off,
    X2,
    X3,
    X4,
    X5,
    X6,
}

impl FrameGenPreset {
    pub const ALL: [Self; 6] = [Self::Off, Self::X2, Self::X3, Self::X4, Self::X5, Self::X6];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::X2 => "2x",
            Self::X3 => "3x",
            Self::X4 => "4x",
            Self::X5 => "5x",
            Self::X6 => "6x",
        }
    }

    pub fn from_ini(enabled: Option<&str>, mult: Option<&str>) -> Self {
        let en = enabled.unwrap_or("off").trim().to_ascii_lowercase();
        let m = mult.unwrap_or("default").trim().to_ascii_lowercase();
        if matches!(en.as_str(), "off" | "0" | "false" | "no") {
            return Self::Off;
        }
        match m.as_str() {
            "off" | "0" => Self::Off,
            "3x" | "3" => Self::X3,
            "4x" | "4" => Self::X4,
            "5x" | "5" => Self::X5,
            "6x" | "6" => Self::X6,
            "2x" | "2" => Self::X2,
            _ if matches!(en.as_str(), "on" | "1" | "true" | "yes") => Self::X2,
            _ => Self::Off,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudMode {
    Off,
    Minimal,
    Medium,
    Extended,
}

impl HudMode {
    pub const ALL: [Self; 4] = [Self::Off, Self::Minimal, Self::Medium, Self::Extended];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Minimal => "Minimal",
            Self::Medium => "Medium",
            Self::Extended => "Extended",
        }
    }

    pub fn from_ini(perf_overlay: Option<&str>, style: Option<&str>) -> Self {
        let en = perf_overlay.unwrap_or("off").trim().to_ascii_lowercase();
        if matches!(en.as_str(), "off" | "0" | "false" | "no" | "default" | "") {
            return Self::Off;
        }
        match style
            .unwrap_or("extended")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "simple" | "minimal" => Self::Minimal,
            "medium" | "med" => Self::Medium,
            _ => Self::Extended,
        }
    }
}

/// Launcher pre-launch settings synchronized bidirectionally with `data\7952987A\settings.ini`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuickSettings {
    pub high_vram_resident: bool,
    pub console_profile: ConsoleProfile,
    pub upscaler: Provider,
    pub upscaler_mode: Option<&'static str>,
    pub frame_generator: Provider,
    pub frame_gen: FrameGenPreset,
    pub hud_mode: HudMode,
    pub menu_transparency: u8,
    pub hud_transparency: u8,
}

impl Default for QuickSettings {
    fn default() -> Self {
        Self {
            high_vram_resident: false,
            console_profile: ConsoleProfile::SeriesX,
            // Legacy launcher presets only. They are never written by unrelated edits.
            upscaler: Provider::Dlss,
            upscaler_mode: Some("quality"),
            frame_generator: Provider::Auto,
            frame_gen: FrameGenPreset::Off,
            hud_mode: HudMode::Off,
            menu_transparency: 0,
            hud_transparency: 0,
        }
    }
}

pub const MENU_TRANSPARENCIES: [u8; 8] = [0, 10, 20, 30, 40, 50, 60, 70];

/// Carry only the user's edit. The INI may have changed since the UI last read it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuickEdit {
    Console(ConsoleProfile),
    Upscaler(Provider),
    Scale(&'static str),
    Generator(Provider),
    FrameGen(FrameGenPreset),
    Resident(bool),
    Hud(HudMode),
    MenuTransparency(u8),
    HudTransparency(u8),
}

/// Comment-preserving line document for `settings.ini`.
#[derive(Debug, Clone, Default)]
pub struct LosslessIni {
    lines: Vec<String>,
    crlf: bool,
}

fn parse_assignment(line: &str) -> Option<(&str, &str)> {
    let trimmed = line.trim();
    if trimmed.is_empty() || matches!(trimmed.as_bytes()[0], b';' | b'#' | b'[') {
        return None;
    }
    let (lhs, rhs) = trimmed.split_once('=')?;
    let value = rhs.split([';', '#']).next().unwrap_or_default().trim();
    Some((lhs.trim(), value))
}

impl LosslessIni {
    pub fn parse(src: &str) -> Self {
        let crlf = src.contains("\r\n");
        let lines = src.lines().map(ToOwned::to_owned).collect();
        Self { lines, crlf }
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.lines
            .iter()
            .rev()
            .filter_map(|line| parse_assignment(line))
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v)
    }

    /// Updates `key` in place (preserving trailing inline comments if present), or inserts
    /// at the end of `[section]` without disturbing other sections or comments.
    pub fn set(&mut self, section: &str, key: &str, value: &str) {
        let mut replacement = format!("{key} = {value}");
        if let Some(idx) = self.lines.iter().rposition(|line| {
            parse_assignment(line).is_some_and(|(k, _)| k.eq_ignore_ascii_case(key))
        }) {
            let line = &self.lines[idx];
            if let Some(pos) = line.find([';', '#']) {
                replacement.push_str(&line[line[..pos].trim_end().len()..]);
            }
            self.lines[idx] = replacement;
            return;
        }

        let target_header = format!("[{section}]");
        if let Some(hdr_idx) = self
            .lines
            .iter()
            .position(|line| line.trim().eq_ignore_ascii_case(&target_header))
        {
            let next_hdr = self.lines[hdr_idx + 1..]
                .iter()
                .position(|line| line.trim().starts_with('['))
                .map_or(self.lines.len(), |rel| hdr_idx + 1 + rel);
            let insert_after = (hdr_idx + 1..next_hdr)
                .rev()
                .find(|&i| parse_assignment(&self.lines[i]).is_some())
                .unwrap_or(hdr_idx);
            self.lines.insert(insert_after + 1, replacement);
        } else {
            if !self.lines.is_empty() && !self.lines.last().is_some_and(|l| l.is_empty()) {
                self.lines.push(String::new());
            }
            self.lines.push(target_header);
            self.lines.push(replacement);
        }
    }

    pub fn serialize(&self) -> String {
        let sep = if self.crlf { "\r\n" } else { "\n" };
        let mut out = self.lines.join(sep);
        if !out.is_empty() {
            out.push_str(sep);
        }
        out
    }

    pub fn to_quick_settings(&self) -> QuickSettings {
        let high_vram_resident = self.get("high_vram_resident").is_some_and(|v| {
            matches!(v.to_ascii_lowercase().as_str(), "on" | "1" | "true" | "yes")
        });
        let console_profile = self
            .get("console_profile")
            .map(ConsoleProfile::parse)
            .unwrap_or(ConsoleProfile::SeriesX);
        let (upscaler, upscaler_mode) = match (self.get("upscaler"), self.get("upscaler_mode")) {
            (None, None) => {
                let defaults = QuickSettings::default();
                (defaults.upscaler, defaults.upscaler_mode)
            }
            (provider, mode) => (Provider::from_ini(provider), scale_token(mode)),
        };
        let frame_generator = Provider::from_ini(self.get("frame_generator"));
        let frame_gen = FrameGenPreset::from_ini(
            self.get("frame_generation_enabled"),
            self.get("frame_generation"),
        );
        let hud_mode = HudMode::from_ini(self.get("perf_overlay"), self.get("overlay_style"));

        QuickSettings {
            high_vram_resident,
            console_profile,
            upscaler,
            upscaler_mode,
            frame_generator,
            frame_gen,
            hud_mode,
            menu_transparency: self
                .get("menu_transparency")
                .and_then(|value| value.parse().ok())
                .filter(|value| MENU_TRANSPARENCIES.contains(value))
                .unwrap_or(0),
            hud_transparency: self
                .get("hud_transparency")
                .and_then(|value| value.parse().ok())
                .filter(|value| MENU_TRANSPARENCIES.contains(value))
                .unwrap_or(0),
        }
    }

    fn apply_edit(&mut self, edit: QuickEdit) {
        match edit {
            QuickEdit::Console(profile) => {
                self.set("graphics", "console_profile", profile.as_ini())
            }
            QuickEdit::Upscaler(provider) | QuickEdit::Generator(provider) => {
                if let Some(value) = provider.token() {
                    let key = if matches!(edit, QuickEdit::Upscaler(_)) {
                        "upscaler"
                    } else {
                        "frame_generator"
                    };
                    self.set("display", key, value);
                }
            }
            QuickEdit::Scale(value) => self.set("display", "upscaler_mode", value),
            QuickEdit::FrameGen(FrameGenPreset::Off) => {
                // Preserve the generator and its multiplier for later use.
                self.set("display", "frame_generation_enabled", "off");
            }
            QuickEdit::FrameGen(mult) => {
                self.set("display", "frame_generation_enabled", "on");
                self.set("display", "frame_generation", mult.label());
            }
            QuickEdit::Resident(on) => self.set(
                "graphics",
                "high_vram_resident",
                if on { "on" } else { "off" },
            ),
            QuickEdit::MenuTransparency(value) => {
                if MENU_TRANSPARENCIES.contains(&value) {
                    self.set("overlay", "menu_transparency", &value.to_string());
                }
            }
            QuickEdit::HudTransparency(value) => {
                if MENU_TRANSPARENCIES.contains(&value) {
                    self.set("overlay", "hud_transparency", &value.to_string());
                }
            }
            QuickEdit::Hud(mode) => match mode {
                HudMode::Off => {
                    self.set("overlay", "perf_overlay", "off");
                }
                HudMode::Minimal => {
                    self.set("overlay", "perf_overlay", "on");
                    self.set("overlay", "overlay_style", "simple");
                }
                HudMode::Medium => {
                    self.set("overlay", "perf_overlay", "on");
                    self.set("overlay", "overlay_style", "medium");
                }
                HudMode::Extended => {
                    self.set("overlay", "perf_overlay", "on");
                    self.set("overlay", "overlay_style", "extended");
                }
            },
        }
    }
}

pub fn load_quick_settings(ini_path: &Path) -> QuickSettings {
    match fs::read_to_string(ini_path) {
        Ok(src) => LosslessIni::parse(&src).to_quick_settings(),
        Err(_) => QuickSettings::default(),
    }
}

/// Atomically updates `settings.ini` while preserving every comment and untouched key.
pub fn save_quick_setting(ini_path: &Path, edit: QuickEdit) -> Result<QuickSettings> {
    let mut doc = if ini_path.is_file() {
        let src = fs::read_to_string(ini_path)
            .with_context(|| format!("reading {}", ini_path.display()))?;
        LosslessIni::parse(&src)
    } else {
        LosslessIni::parse(
            "; PegasusVI settings file (managed losslessly by PegasusVI Launcher)\n\
             [display]\n\n\
             [overlay]\n\n\
             [graphics]\n\n\
             [advanced]\n",
        )
    };
    doc.apply_edit(edit);
    if let Some(parent) = ini_path.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let tmp = ini_path.with_extension("ini.tmp");
    fs::write(&tmp, doc.serialize()).with_context(|| format!("writing {}", tmp.display()))?;
    fs::rename(&tmp, ini_path)
        .or_else(|_| {
            fs::copy(&tmp, ini_path)?;
            fs::remove_file(&tmp)
        })
        .with_context(|| format!("committing {}", ini_path.display()))?;
    Ok(doc.to_quick_settings())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transparency_edits_only_its_numeric_overlay_value() {
        let mut doc = LosslessIni::parse(
            "[overlay]\r\nmenu_transparency = custom ; retain\r\nfuture = x\r\n",
        );
        assert_eq!(doc.to_quick_settings().menu_transparency, 0);
        doc.apply_edit(QuickEdit::Resident(true));
        assert_eq!(doc.get("menu_transparency"), Some("custom"));
        for value in MENU_TRANSPARENCIES {
            doc.apply_edit(QuickEdit::MenuTransparency(value));
            let text = doc.serialize();
            assert!(text.contains(&format!(
                "menu_transparency = {value} ; retain\r\nfuture = x"
            )));
            assert_eq!(
                LosslessIni::parse(&text)
                    .to_quick_settings()
                    .menu_transparency,
                value
            );
        }
        let mut empty = LosslessIni::default();
        empty.apply_edit(QuickEdit::MenuTransparency(75));
        assert_eq!(empty.serialize(), "");
        empty.apply_edit(QuickEdit::MenuTransparency(20));
        assert_eq!(empty.serialize(), "[overlay]\nmenu_transparency = 20\n");
    }

    #[test]
    fn hud_transparency_edits_only_its_numeric_overlay_value() {
        let mut doc = LosslessIni::parse(
            "[overlay]\r\nmenu_transparency = 30\r\nhud_transparency = custom ; keep\r\nfuture = x\r\n",
        );
        assert_eq!(doc.to_quick_settings().menu_transparency, 30);
        assert_eq!(doc.to_quick_settings().hud_transparency, 0);
        doc.apply_edit(QuickEdit::Resident(true));
        assert_eq!(doc.get("hud_transparency"), Some("custom"));
        for value in MENU_TRANSPARENCIES {
            doc.apply_edit(QuickEdit::HudTransparency(value));
            let text = doc.serialize();
            assert!(text.contains(&format!(
                "menu_transparency = 30\r\nhud_transparency = {value} ; keep\r\nfuture = x"
            )));
            let qs = LosslessIni::parse(&text).to_quick_settings();
            assert_eq!(qs.menu_transparency, 30);
            assert_eq!(qs.hud_transparency, value);
        }
        let mut empty = LosslessIni::default();
        empty.apply_edit(QuickEdit::HudTransparency(75));
        assert_eq!(empty.serialize(), "");
        empty.apply_edit(QuickEdit::HudTransparency(40));
        assert_eq!(empty.serialize(), "[overlay]\nhud_transparency = 40\n");
    }

    #[test]
    fn console_profile_aliases_keep_legacy_values_and_safe_defaults() {
        use ConsoleProfile::*;
        assert_eq!(QuickSettings::default().console_profile, SeriesX);
        for raw in [
            "",
            "default",
            "0",
            "series-x",
            "3",
            "ps5",
            "2 --other",
            "pro\ns",
        ] {
            assert_eq!(ConsoleProfile::parse(raw), SeriesX, "{raw:?}");
        }
        for raw in [
            "1",
            "s",
            "series-s",
            "series_s",
            "series s",
            "SeriesS",
            "Xbox Series S",
        ] {
            assert_eq!(ConsoleProfile::parse(raw), SeriesS, "{raw:?}");
        }
        for raw in [
            "2",
            "pro",
            "ps5-pro",
            "ps5_pro",
            " PS5 Pro ",
            "PS5Pro",
            "PlayStation5 Pro",
            "PlayStation 5 Pro",
        ] {
            assert_eq!(ConsoleProfile::parse(raw), Ps5Pro, "{raw:?}");
        }
    }

    #[test]
    fn console_profiles_roundtrip_as_canonical_launch_arguments() {
        use ConsoleProfile::*;
        let mut doc = LosslessIni::parse(
            "[graphics]\r\n; user note\r\nconsole_profile = 1  # profile\r\nbvh_quality = high\r\n",
        );
        assert_eq!(doc.to_quick_settings().console_profile, SeriesS);
        for (profile, token) in [
            (Ps5Pro, "ps5-pro"),
            (SeriesX, "series-x"),
            (SeriesS, "series-s"),
        ] {
            doc.apply_edit(QuickEdit::Console(profile));
            let out = doc.serialize();
            assert_eq!(profile.as_ini(), token);
            assert!(out.contains(&format!(
                "; user note\r\nconsole_profile = {token}  # profile\r\n"
            )));
            assert!(out.contains("bvh_quality = high\r\n"));
            assert_eq!(
                LosslessIni::parse(&out).to_quick_settings().console_profile,
                profile
            );
        }
    }

    #[test]
    fn launcher_fallback_and_explicit_auto_never_materialize_as_forced_dlss() {
        let mut empty = LosslessIni::parse("");
        let qs = empty.to_quick_settings();
        assert_eq!(qs.upscaler, Provider::Dlss);
        assert_eq!(qs.upscaler_mode, Some("quality"));
        assert_eq!(qs.frame_generator, Provider::Auto);
        empty.apply_edit(QuickEdit::Resident(true));
        assert_eq!(empty.get("upscaler"), None);
        assert_eq!(empty.get("upscaler_mode"), None);
        assert_eq!(empty.get("frame_generator"), None);
        let mut auto =
            LosslessIni::parse("[display]\nupscaler = default\nupscaler_mode = default\n");
        auto.apply_edit(QuickEdit::Resident(true));
        assert_eq!(auto.to_quick_settings().upscaler, Provider::Auto);
        assert_eq!(auto.get("upscaler"), Some("default"));
        assert_eq!(auto.get("upscaler_mode"), Some("default"));
    }

    #[test]
    fn provider_selection_never_enables_or_rewrites_other_controls() {
        let mut doc = LosslessIni::parse("[display]\n");
        assert_eq!(doc.to_quick_settings(), QuickSettings::default());
        doc.apply_edit(QuickEdit::Generator(Provider::Xess));
        assert_eq!(doc.serialize(), "[display]\nframe_generator = xess\n");
        doc.apply_edit(QuickEdit::Upscaler(Provider::Xess));
        let qs = doc.to_quick_settings();
        assert_eq!(qs.upscaler, Provider::Xess);
        assert_eq!(qs.frame_generator, Provider::Xess);
        assert_eq!(qs.frame_gen, FrameGenPreset::Off);
        assert_eq!(doc.get("upscaler_mode"), None);
        assert_eq!(doc.get("frame_generation_enabled"), None);
        doc.apply_edit(QuickEdit::FrameGen(FrameGenPreset::X3));
        doc.apply_edit(QuickEdit::Upscaler(Provider::Dlss));
        assert_eq!(doc.get("frame_generator"), Some("xess"));
        assert_eq!(doc.get("frame_generation_enabled"), Some("on"));
        doc.apply_edit(QuickEdit::FrameGen(FrameGenPreset::Off));
        assert_eq!(doc.get("frame_generator"), Some("xess"));
        assert_eq!(doc.get("frame_generation"), Some("3x"));
        assert_eq!(doc.to_quick_settings().frame_gen, FrameGenPreset::Off);
        doc.apply_edit(QuickEdit::Generator(Provider::Auto));
        assert_eq!(doc.get("frame_generator"), Some("default"));
        assert_eq!(doc.get("upscaler"), Some("dlss"));
    }

    #[test]
    fn unrelated_edits_preserve_raw_requests_and_all_quality_modes() {
        for (name, provider) in [
            ("default", Provider::Auto),
            ("dlss", Provider::Dlss),
            ("fsr", Provider::Fsr),
            ("XeSs", Provider::Xess),
            ("future", Provider::Custom),
        ] {
            for (token, _) in SCALE_PRESETS {
                let display = format!(
                    "[display]\r\nupscaler = off\r\nUPSCALER = {name} ; keep\r\nupscaler_mode = {token}\r\n\
                     ray_reconstruction = on\r\nframe_generator = {name} # keep\r\n\
                     frame_generation_enabled = on\r\nframe_generation = 4x\r\n"
                );
                let mut doc = LosslessIni::parse(&display);
                doc.apply_edit(QuickEdit::Hud(HudMode::Minimal));
                assert!(doc.serialize().starts_with(&display));
                let qs = doc.to_quick_settings();
                assert_eq!((qs.upscaler, qs.frame_generator), (provider, provider));
                assert_eq!(qs.upscaler_mode, Some(token));
                assert_eq!(qs.frame_gen, FrameGenPreset::X4);
                doc.apply_edit(QuickEdit::Scale("native"));
                assert_eq!(doc.get("upscaler"), Some(name));
                assert_eq!(doc.get("frame_generator"), Some(name));
                assert_eq!(doc.get("ray_reconstruction"), Some("on"));
            }
        }
    }

    #[test]
    fn lossless_roundtrip_preserves_comments_and_pass8_dials() {
        let sample = "\
; Header comment stays verbatim
[display]
; Upscaler comment
upscaler = dlss
upscaler_model = transformer
upscaler_mode = quality
frame_generation_enabled = on
frame_generation = default
reflex = boost

[overlay]
perf_overlay = default
overlay_style = default

[graphics]
console_profile = default
high_vram_resident = on
global_illumination_quality = high
full_rt = on

[advanced]
; Keep Pass 8 hidden dials intact
bvh_quality = high
rt_directional_shadows = high
tree_tessellation_enabled = on
sharpen_intensity = 0.5
";
        let mut doc = LosslessIni::parse(sample);
        let mut qs = doc.to_quick_settings();
        assert!(qs.high_vram_resident);
        assert_eq!(qs.console_profile, ConsoleProfile::SeriesX);
        assert_eq!(qs.upscaler, Provider::Dlss);
        assert_eq!(qs.upscaler_mode, Some("quality"));
        assert_eq!(qs.frame_gen, FrameGenPreset::X2);
        assert_eq!(qs.hud_mode, HudMode::Off);

        qs.frame_gen = FrameGenPreset::X4;
        qs.hud_mode = HudMode::Extended;
        doc.apply_edit(QuickEdit::FrameGen(qs.frame_gen));
        doc.apply_edit(QuickEdit::Hud(qs.hud_mode));
        let serialized = doc.serialize();

        assert!(serialized.contains("; Header comment stays verbatim"));
        assert!(serialized.contains("; Keep Pass 8 hidden dials intact"));
        assert!(serialized.contains("upscaler_model = transformer"));
        assert!(serialized.contains("reflex = boost"));
        assert!(serialized.contains("bvh_quality = high"));
        assert!(serialized.contains("tree_tessellation_enabled = on"));
        assert!(serialized.contains("sharpen_intensity = 0.5"));
        assert!(serialized.contains("frame_generation = 4x"));
        assert!(serialized.contains("perf_overlay = on"));
        assert!(serialized.contains("overlay_style = extended"));
        // Retired full_rt line is tolerated cleanly without crashing or corrupting the INI.
        assert!(serialized.contains("full_rt = on"));

        // Parse back and verify exact round-trip.
        let parsed = LosslessIni::parse(&serialized).to_quick_settings();
        assert_eq!(parsed, qs);
    }
}
