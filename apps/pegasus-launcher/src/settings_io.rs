//! Lossless comment-preserving `settings.ini` editor for `data\7952987A\settings.ini`.
//!
//! Reads and updates launcher quick-control keys in place while preserving every
//! user comment, blank line, section ordering, and all Pass 8 graphics/advanced dials.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use pegasus_game::settings::{OptionSpec, SETTINGS as TITLE_SETTINGS, SettingTarget};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsoleProfile {
    SeriesS,
    SeriesX,
    Ps5Pro,
}

impl ConsoleProfile {
    // Ascending hardware tier order for the launcher Console Preset switcher.
    pub const ALL: [Self; 3] = [Self::SeriesS, Self::SeriesX, Self::Ps5Pro];

    pub fn as_ini(self) -> &'static str {
        match self {
            Self::SeriesS => "series-s",
            Self::SeriesX => "series-x",
            Self::Ps5Pro => "ps5-pro",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SeriesS => "Xbox Series S",
            Self::SeriesX => "Xbox Series X",
            Self::Ps5Pro => "PS5 Pro",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::SeriesS => "Series S",
            Self::SeriesX => "Series X",
            Self::Ps5Pro => "PS5 Pro",
        }
    }

    pub fn preset_hash(self) -> &'static str {
        match self {
            Self::SeriesS => "0xDEADBEEF",
            Self::SeriesX => "0xBEEFBABE",
            Self::Ps5Pro => "0xCAFEBABE",
        }
    }

    pub fn spec_summary(self) -> &'static str {
        match self {
            Self::SeriesS => {
                "1080p out · 720p internal (2/3) · Low BVH/Trees/Shadows · Med GI/Pop · 7.6 GiB pool"
            }
            Self::SeriesX => {
                "4K out · 1440p internal (2/3) · High BVH/Shadows/Pop · Med GI/Trees · 13.5 GiB pool"
            }
            Self::Ps5Pro => {
                "4K out · 1440p internal (2/3) · Ultra BVH · High GI · 2048 Sun / High Local / Hair Shadows · 256px Refl · Full Volumetrics"
            }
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

/// Live 1:1 console parity audit derived directly from `settings.ini` against
/// `pegasus_game::settings::SETTINGS`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConsoleParityStatus {
    pub override_keys: Vec<String>,
}

impl ConsoleParityStatus {
    pub fn override_count(&self) -> usize {
        self.override_keys.len()
    }

    pub fn is_one_to_one(&self) -> bool {
        self.override_keys.is_empty()
    }

    pub fn overrides_summary(&self, max_listed: usize) -> String {
        if self.override_keys.is_empty() {
            return String::new();
        }
        let shown = self.override_keys.len().min(max_listed.max(1));
        let listed = self.override_keys[..shown].join(", ");
        let remaining = self.override_keys.len() - shown;
        if remaining > 0 {
            format!("{listed} (+{remaining} more)")
        } else {
            listed
        }
    }
}

/// Returns `true` when `spec` alters console visual/fidelity parity and must be reset to
/// `default` when switching console presets or restoring 1:1 console parity.
///
/// Exhaustively matches [`SettingTarget`] so any newly added title/layer setting in
/// `pegasus-game` requires an explicit parity classification at compile time.
pub fn is_console_fidelity_setting(spec: &OptionSpec) -> bool {
    match spec.target {
        // Native title graphics/advanced/display visual fields (preserve frame cap & VSync).
        SettingTarget::Field { .. } => !matches!(spec.key, "frame_rate" | "sync_interval"),
        // Output/internal resolution and visual fidelity layer overrides.
        SettingTarget::OutputSize { .. }
        | SettingTarget::RenderResolution
        | SettingTarget::UpscalerScale
        | SettingTarget::RayReconstruction
        | SettingTarget::RawReflections
        | SettingTarget::CsmResolution
        | SettingTarget::CsmCascadeLambda
        | SettingTarget::DlssNr
        | SettingTarget::DlssNrPreset
        | SettingTarget::DlssNrScale
        | SettingTarget::DlssNrStyle
        | SettingTarget::DlssNrIntensity
        | SettingTarget::Sharpening
        | SettingTarget::Exposure
        | SettingTarget::TextureDetail
        | SettingTarget::RayTracing
        | SettingTarget::FgRtWater
        | SettingTarget::FgRtLights
        | SettingTarget::Timecycle(_)
        | SettingTarget::UpscalerMipScale
        | SettingTarget::FastDriveMipPopIn
        | SettingTarget::PostFxVignette
        | SettingTarget::PostFxDarkEdges
        | SettingTarget::PostFxLensFlare
        | SettingTarget::PostFxHeatHaze
        | SettingTarget::CutsceneBlackBars
        | SettingTarget::HighEndPcPreset
        | SettingTarget::Aniso16
        | SettingTarget::TextureBias
        | SettingTarget::RtDistantFull
        | SettingTarget::GiProbeLatch
        | SettingTarget::RtaoEnabled
        | SettingTarget::RtaoQuality
        | SettingTarget::SolariusGi => true,
        // Preserved PC UX, upscaler/FG provider, display/HDR, overlay, and profile preferences.
        SettingTarget::ConsoleProfile
        | SettingTarget::Upscaler
        | SettingTarget::UpscalerModel
        | SettingTarget::FrameGenerator
        | SettingTarget::FrameGenerationEnabled
        | SettingTarget::FrameGeneration
        | SettingTarget::Reflex
        | SettingTarget::FrameWarp
        | SettingTarget::WarpBackend
        | SettingTarget::WarpDrawAhead
        | SettingTarget::WarpInputDelay
        | SettingTarget::WarpSensitivity
        | SettingTarget::HighVramResident
        | SettingTarget::Hdr10
        | SettingTarget::HdrPaperWhite
        | SettingTarget::HdrPeakNits
        | SettingTarget::HdrToneMapper
        | SettingTarget::PerfOverlay
        | SettingTarget::OverlayStyle
        | SettingTarget::VisualSentinel
        | SettingTarget::InquisitorMode
        | SettingTarget::InquisitorPause
        | SettingTarget::InquisitorSensitivity
        | SettingTarget::MenuTransparency
        | SettingTarget::HudTransparency
        | SettingTarget::Language
        | SettingTarget::GameplayViewWidth
        | SettingTarget::HudSafeframe => false,
    }
}

fn is_bool_off(lower: &str) -> bool {
    matches!(lower, "off" | "0" | "false" | "no")
}

fn is_bool_on(lower: &str) -> bool {
    matches!(lower, "on" | "1" | "true" | "yes")
}

fn is_zero_number(trimmed: &str) -> bool {
    trimmed
        .parse::<f64>()
        .ok()
        .is_some_and(|v| v.is_finite() && v.abs() < 1e-6)
}

fn is_fidelity_value_untouched(spec: &OptionSpec, raw: &str, dlss_nr_active: bool) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("default") {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    match spec.target {
        // Title block fields, output size, and upscaler scale vary per console SKU or override
        // Rockstar's 2/3 console internal scale; only `default` keeps 1:1 console parity.
        SettingTarget::Field { .. }
        | SettingTarget::OutputSize { .. }
        | SettingTarget::UpscalerScale => false,
        SettingTarget::RenderResolution => {
            matches!(lower.as_str(), "auto" | "auto (upscaler)" | "0")
        }
        SettingTarget::RayTracing
        | SettingTarget::PostFxVignette
        | SettingTarget::PostFxDarkEdges
        | SettingTarget::PostFxLensFlare
        | SettingTarget::PostFxHeatHaze
        | SettingTarget::CutsceneBlackBars => is_bool_on(&lower),
        SettingTarget::RayReconstruction
        | SettingTarget::DlssNr
        | SettingTarget::FgRtWater
        | SettingTarget::FgRtLights
        | SettingTarget::UpscalerMipScale
        | SettingTarget::FastDriveMipPopIn
        | SettingTarget::HighEndPcPreset
        | SettingTarget::Aniso16
        | SettingTarget::RtDistantFull
        | SettingTarget::GiProbeLatch
        | SettingTarget::RtaoEnabled => is_bool_off(&lower),
        SettingTarget::SolariusGi => matches!(lower.as_str(), "off" | "0" | "false" | "disabled"),
        SettingTarget::TextureBias => lower == "stock",
        SettingTarget::RtaoQuality => matches!(lower.as_str(), "balanced" | "1"),
        SettingTarget::RawReflections => is_bool_on(&lower),
        SettingTarget::CsmResolution | SettingTarget::CsmCascadeLambda => {
            lower == "stock" || is_zero_number(trimmed)
        }
        SettingTarget::DlssNrPreset => {
            !dlss_nr_active
                || matches!(
                    lower.as_str(),
                    "0" | "2" | "auto" | "b" | "preset_b" | "fast"
                )
        }
        SettingTarget::DlssNrScale => !dlss_nr_active || lower == "67%",
        SettingTarget::DlssNrStyle => !dlss_nr_active || matches!(lower.as_str(), "0" | "natural"),
        SettingTarget::DlssNrIntensity => {
            !dlss_nr_active || matches!(lower.as_str(), "100%" | "1" | "1.0")
        }
        SettingTarget::Sharpening | SettingTarget::Exposure => {
            is_bool_off(&lower) || is_zero_number(trimmed)
        }
        SettingTarget::TextureDetail => matches!(lower.as_str(), "full" | "0"),
        SettingTarget::Timecycle(dial) => {
            if matches!(
                lower.as_str(),
                "console_default" | "console default" | "console"
            ) {
                true
            } else if dial.is_scale_dial() {
                false
            } else {
                is_bool_off(&lower)
            }
        }
        _ => true,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InquisitorSensitivity {
    Strict,
    #[default]
    Standard,
    Relaxed,
}

impl InquisitorSensitivity {
    pub const ALL: [Self; 3] = [Self::Strict, Self::Standard, Self::Relaxed];

    pub fn as_ini(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Standard => "standard",
            Self::Relaxed => "relaxed",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Strict => "Strict (25ms/2.0x)",
            Self::Standard => "Standard (35ms/2.5x)",
            Self::Relaxed => "Relaxed (60ms/3.0x)",
        }
    }

    pub fn compact_label(self) -> &'static str {
        match self {
            Self::Strict => "Strict · 25ms",
            Self::Standard => "Standard · 35ms",
            Self::Relaxed => "Relaxed · 60ms",
        }
    }

    pub fn threshold_hint(self) -> &'static str {
        match self {
            Self::Strict => ">25 ms / 2.0x baseline",
            Self::Standard => ">35 ms / 2.5x baseline",
            Self::Relaxed => ">60 ms / 3.0x baseline",
        }
    }

    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "strict" => Self::Strict,
            "relaxed" => Self::Relaxed,
            _ => Self::Standard,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SolariusGiMode {
    #[default]
    Off,
    High,
    Overdrive,
}

impl SolariusGiMode {
    pub const ALL: [Self; 3] = [Self::Off, Self::High, Self::Overdrive];

    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "high" | "1" | "2bounce" | "2-bounce" => Self::High,
            "overdrive" | "2" | "4bounce" | "4-bounce" => Self::Overdrive,
            _ => Self::Off,
        }
    }

    pub const fn as_ini(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::High => "high",
            Self::Overdrive => "overdrive",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::High => "High (2-Bounce)",
            Self::Overdrive => "Overdrive (4-Bounce)",
        }
    }
}

/// Launcher pre-launch settings synchronized bidirectionally with `data\7952987A\settings.ini`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuickSettings {
    pub high_vram_resident: bool,
    pub solarius_gi: SolariusGiMode,
    pub console_profile: ConsoleProfile,
    pub parity: ConsoleParityStatus,
    pub upscaler: Provider,
    pub upscaler_mode: Option<&'static str>,
    pub frame_generator: Provider,
    pub frame_gen: FrameGenPreset,
    pub hud_mode: HudMode,
    pub visual_sentinel: bool,
    pub inquisitor_mode: bool,
    pub inquisitor_pause: bool,
    pub inquisitor_sensitivity: InquisitorSensitivity,
    pub menu_transparency: u8,
    pub hud_transparency: u8,
}

impl QuickSettings {
    pub fn fidelity_override_count(&self) -> usize {
        self.parity.override_count()
    }

    pub fn is_console_parity(&self) -> bool {
        self.parity.is_one_to_one()
    }
}

impl Default for QuickSettings {
    fn default() -> Self {
        Self {
            high_vram_resident: false,
            solarius_gi: SolariusGiMode::Off,
            console_profile: ConsoleProfile::SeriesX,
            parity: ConsoleParityStatus::default(),
            // Legacy launcher presets only. They are never written by unrelated edits.
            upscaler: Provider::Dlss,
            upscaler_mode: Some("quality"),
            frame_generator: Provider::Auto,
            frame_gen: FrameGenPreset::Off,
            hud_mode: HudMode::Off,
            visual_sentinel: false,
            inquisitor_mode: false,
            inquisitor_pause: false,
            inquisitor_sensitivity: InquisitorSensitivity::Standard,
            menu_transparency: DEFAULT_TRANSPARENCY,
            hud_transparency: DEFAULT_TRANSPARENCY,
        }
    }
}

pub const DEFAULT_TRANSPARENCY: u8 = 50;
pub const MENU_TRANSPARENCIES: [u8; 8] = [0, 10, 20, 30, 40, 50, 60, 70];

/// Carry only the user's edit. The INI may have changed since the UI last read it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuickEdit {
    Console(ConsoleProfile),
    RestoreConsoleParity,
    Upscaler(Provider),
    Scale(&'static str),
    Generator(Provider),
    FrameGen(FrameGenPreset),
    Resident(bool),
    SolariusGi(SolariusGiMode),
    VisualSentinel(bool),
    InquisitorMode(bool),
    InquisitorPause(bool),
    InquisitorSensitivity(InquisitorSensitivity),
    ResetAllDiagnostics,
    Hud(HudMode),
    MenuTransparency(u8),
    HudTransparency(u8),
}

/// Result of committing a [`QuickEdit`] to `settings.ini`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuickEditResult {
    pub settings: QuickSettings,
    pub cleared_overrides: usize,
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

    /// Audits every `pegasus_game::settings::SETTINGS` visual/fidelity entry present in this
    /// INI document and lists keys currently overriding 1:1 console parity.
    pub fn compute_parity_status(&self) -> ConsoleParityStatus {
        let dlss_nr_active = self
            .get("dlss_nr")
            .is_some_and(|v| is_bool_on(&v.trim().to_ascii_lowercase()));
        let mut override_keys = Vec::new();
        for spec in TITLE_SETTINGS {
            if !is_console_fidelity_setting(spec) {
                continue;
            }
            if let Some(raw) = self.get(spec.key)
                && !is_fidelity_value_untouched(spec, raw, dlss_nr_active)
            {
                override_keys.push(spec.key.to_owned());
            }
        }
        ConsoleParityStatus { override_keys }
    }

    /// Resets every active visual/fidelity override already present in this INI document back
    /// to `default` in place (preserving inline comments, sections, and all non-fidelity PC UX
    /// preferences). Never inserts new lines for absent keys.
    pub fn reset_fidelity_overrides(&mut self) -> usize {
        let overrides = self.compute_parity_status().override_keys;
        if overrides.is_empty() {
            return 0;
        }
        for key in &overrides {
            for line in &mut self.lines {
                if parse_assignment(line).is_some_and(|(k, _)| k.eq_ignore_ascii_case(key)) {
                    let mut replacement = format!("{key} = default");
                    if let Some(pos) = line.find([';', '#']) {
                        replacement.push_str(&line[line[..pos].trim_end().len()..]);
                    }
                    *line = replacement;
                }
            }
        }
        overrides.len()
    }

    pub fn to_quick_settings(&self) -> QuickSettings {
        let high_vram_resident = self.get("high_vram_resident").is_some_and(|v| {
            matches!(v.to_ascii_lowercase().as_str(), "on" | "1" | "true" | "yes")
        });
        let solarius_gi = self
            .get("solarius_gi")
            .map(SolariusGiMode::parse)
            .unwrap_or(SolariusGiMode::Off);
        let console_profile = self
            .get("console_profile")
            .map(ConsoleProfile::parse)
            .unwrap_or(ConsoleProfile::SeriesX);
        let parity = self.compute_parity_status();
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
        let visual_sentinel = self
            .get("visual_sentinel")
            .is_some_and(|v| is_bool_on(&v.trim().to_ascii_lowercase()));
        let inquisitor_mode = self
            .get("inquisitor_mode")
            .is_some_and(|v| is_bool_on(&v.trim().to_ascii_lowercase()));
        let inquisitor_pause = self
            .get("inquisitor_pause")
            .is_some_and(|v| is_bool_on(&v.trim().to_ascii_lowercase()));
        let inquisitor_sensitivity = self
            .get("inquisitor_sensitivity")
            .map(InquisitorSensitivity::parse)
            .unwrap_or(InquisitorSensitivity::Standard);

        QuickSettings {
            high_vram_resident,
            solarius_gi,
            console_profile,
            parity,
            upscaler,
            upscaler_mode,
            frame_generator,
            frame_gen,
            hud_mode,
            visual_sentinel,
            inquisitor_mode,
            inquisitor_pause,
            inquisitor_sensitivity,
            menu_transparency: self
                .get("menu_transparency")
                .and_then(|value| value.parse().ok())
                .filter(|value| MENU_TRANSPARENCIES.contains(value))
                .unwrap_or(DEFAULT_TRANSPARENCY),
            hud_transparency: self
                .get("hud_transparency")
                .and_then(|value| value.parse().ok())
                .filter(|value| MENU_TRANSPARENCIES.contains(value))
                .unwrap_or(DEFAULT_TRANSPARENCY),
        }
    }

    fn apply_edit(&mut self, edit: QuickEdit) -> usize {
        match edit {
            QuickEdit::Console(profile) => {
                self.set("graphics", "console_profile", profile.as_ini());
                self.reset_fidelity_overrides()
            }
            QuickEdit::RestoreConsoleParity => self.reset_fidelity_overrides(),
            QuickEdit::Upscaler(provider) | QuickEdit::Generator(provider) => {
                if let Some(value) = provider.token() {
                    let key = if matches!(edit, QuickEdit::Upscaler(_)) {
                        "upscaler"
                    } else {
                        "frame_generator"
                    };
                    self.set("display", key, value);
                }
                0
            }
            QuickEdit::Scale(value) => {
                self.set("display", "upscaler_mode", value);
                0
            }
            QuickEdit::FrameGen(FrameGenPreset::Off) => {
                // Preserve the generator and its multiplier for later use.
                self.set("display", "frame_generation_enabled", "off");
                0
            }
            QuickEdit::FrameGen(mult) => {
                self.set("display", "frame_generation_enabled", "on");
                self.set("display", "frame_generation", mult.label());
                0
            }
            QuickEdit::Resident(on) => {
                self.set(
                    "graphics",
                    "high_vram_resident",
                    if on { "on" } else { "off" },
                );
                0
            }
            QuickEdit::SolariusGi(mode) => {
                self.set("graphics", "solarius_gi", mode.as_ini());
                0
            }
            QuickEdit::VisualSentinel(on) => {
                self.set("overlay", "visual_sentinel", if on { "on" } else { "off" });
                0
            }
            QuickEdit::InquisitorMode(on) => {
                self.set("overlay", "inquisitor_mode", if on { "on" } else { "off" });
                0
            }
            QuickEdit::InquisitorPause(on) => {
                self.set("overlay", "inquisitor_pause", if on { "on" } else { "off" });
                0
            }
            QuickEdit::InquisitorSensitivity(sens) => {
                self.set("overlay", "inquisitor_sensitivity", sens.as_ini());
                0
            }
            QuickEdit::ResetAllDiagnostics => {
                self.set("overlay", "inquisitor_mode", "off");
                self.set("overlay", "inquisitor_pause", "off");
                self.set("overlay", "visual_sentinel", "off");
                self.set("overlay", "perf_overlay", "off");
                0
            }
            QuickEdit::MenuTransparency(value) => {
                if MENU_TRANSPARENCIES.contains(&value) {
                    self.set("overlay", "menu_transparency", &value.to_string());
                }
                0
            }
            QuickEdit::HudTransparency(value) => {
                if MENU_TRANSPARENCIES.contains(&value) {
                    self.set("overlay", "hud_transparency", &value.to_string());
                }
                0
            }
            QuickEdit::Hud(mode) => {
                match mode {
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
                }
                0
            }
        }
    }
}

pub fn load_quick_settings(ini_path: &Path) -> QuickSettings {
    match fs::read_to_string(ini_path) {
        Ok(src) => LosslessIni::parse(&src).to_quick_settings(),
        Err(_) => QuickSettings::default(),
    }
}

/// Atomically updates `settings.ini` while preserving every comment and untouched key,
/// returning both the refreshed [`QuickSettings`] and the count of visual overrides cleared.
pub fn save_quick_setting(ini_path: &Path, edit: QuickEdit) -> Result<QuickEditResult> {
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
    let cleared_overrides = doc.apply_edit(edit);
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
    Ok(QuickEditResult {
        settings: doc.to_quick_settings(),
        cleared_overrides,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visual_sentinel_defaults_off_and_round_trips_losslessly() {
        assert!(!QuickSettings::default().visual_sentinel);

        let mut doc = LosslessIni::parse("[overlay]\r\nperf_overlay = off ; user note\r\n");
        assert!(!doc.to_quick_settings().visual_sentinel);
        assert!(doc.to_quick_settings().is_console_parity());

        doc.apply_edit(QuickEdit::VisualSentinel(true));
        let serialized_on = doc.serialize();
        assert!(serialized_on.contains("visual_sentinel = on"));
        assert!(serialized_on.contains("; user note"));
        let qs_on = LosslessIni::parse(&serialized_on).to_quick_settings();
        assert!(qs_on.visual_sentinel);
        assert!(
            qs_on.is_console_parity(),
            "Visual Sentinel is a diagnostic overlay setting and must not break 1:1 console parity"
        );

        doc.apply_edit(QuickEdit::VisualSentinel(false));
        let serialized_off = doc.serialize();
        assert!(serialized_off.contains("visual_sentinel = off"));
        assert!(
            !LosslessIni::parse(&serialized_off)
                .to_quick_settings()
                .visual_sentinel
        );

        // Full disk round-trip via `save_quick_setting` / `load_quick_settings`.
        let dir = std::env::temp_dir().join(format!(
            "pegasus-launcher-sentinel-ini-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let ini = dir.join("settings.ini");
        assert!(!load_quick_settings(&ini).visual_sentinel);
        let res = save_quick_setting(&ini, QuickEdit::VisualSentinel(true)).unwrap();
        assert!(res.settings.visual_sentinel);
        assert!(load_quick_settings(&ini).visual_sentinel);
        let res = save_quick_setting(&ini, QuickEdit::VisualSentinel(false)).unwrap();
        assert!(!res.settings.visual_sentinel);
        assert!(!load_quick_settings(&ini).visual_sentinel);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inquisitor_settings_default_off_and_round_trip_losslessly() {
        let def = QuickSettings::default();
        assert!(!def.inquisitor_mode);
        assert!(!def.inquisitor_pause);
        assert_eq!(def.inquisitor_sensitivity, InquisitorSensitivity::Standard);
        for (key, target) in [
            ("inquisitor_mode", SettingTarget::InquisitorMode),
            ("inquisitor_pause", SettingTarget::InquisitorPause),
            (
                "inquisitor_sensitivity",
                SettingTarget::InquisitorSensitivity,
            ),
        ] {
            let spec = pegasus_game::settings::SETTINGS
                .iter()
                .find(|s| s.key == key)
                .unwrap_or_else(|| panic!("missing {key} in pegasus-game SETTINGS"));
            assert_eq!(spec.target, target);
            assert!(
                !is_console_fidelity_setting(spec),
                "{key} ({target:?}) must never be classified as a console-fidelity divergence"
            );
        }

        let src = "\
; User settings header
[graphics]
console_profile = ps5-pro ; keep profile comment
[overlay]
perf_overlay = off ; keep hud comment
menu_transparency = 30
";
        let mut doc = LosslessIni::parse(src);
        let initial = doc.to_quick_settings();
        assert!(!initial.inquisitor_mode);
        assert!(!initial.inquisitor_pause);
        assert_eq!(
            initial.inquisitor_sensitivity,
            InquisitorSensitivity::Standard
        );
        assert!(initial.is_console_parity());

        doc.apply_edit(QuickEdit::InquisitorMode(true));
        doc.apply_edit(QuickEdit::InquisitorPause(true));
        for sens in InquisitorSensitivity::ALL {
            doc.apply_edit(QuickEdit::InquisitorSensitivity(sens));
            let serialized = doc.serialize();
            assert!(serialized.contains("; User settings header"));
            assert!(serialized.contains("console_profile = ps5-pro ; keep profile comment"));
            assert!(serialized.contains("perf_overlay = off ; keep hud comment"));
            assert!(serialized.contains("menu_transparency = 30"));
            assert!(serialized.contains("inquisitor_mode = on"));
            assert!(serialized.contains("inquisitor_pause = on"));
            assert!(serialized.contains(&format!("inquisitor_sensitivity = {}", sens.as_ini())));

            let parsed = LosslessIni::parse(&serialized).to_quick_settings();
            assert!(parsed.inquisitor_mode);
            assert!(parsed.inquisitor_pause);
            assert_eq!(parsed.inquisitor_sensitivity, sens);
            assert!(
                parsed.is_console_parity(),
                "Inquisitor diagnostic keys must never break 1:1 console parity"
            );
        }

        // ResetAllDiagnostics turns off all overlay diagnostics while keeping comments and sensitivity.
        doc.apply_edit(QuickEdit::VisualSentinel(true));
        doc.apply_edit(QuickEdit::Hud(HudMode::Extended));
        doc.apply_edit(QuickEdit::ResetAllDiagnostics);
        let reset_text = doc.serialize();
        let reset_qs = LosslessIni::parse(&reset_text).to_quick_settings();
        assert!(!reset_qs.inquisitor_mode);
        assert!(!reset_qs.inquisitor_pause);
        assert!(!reset_qs.visual_sentinel);
        assert_eq!(reset_qs.hud_mode, HudMode::Off);
        assert!(reset_text.contains("; keep hud comment"));
        assert!(reset_text.contains("menu_transparency = 30"));

        // Full disk round-trip via `save_quick_setting` / `load_quick_settings`.
        let dir = std::env::temp_dir().join(format!(
            "pegasus-launcher-inquisitor-ini-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let ini = dir.join("settings.ini");
        let r1 = save_quick_setting(&ini, QuickEdit::InquisitorMode(true)).unwrap();
        assert!(r1.settings.inquisitor_mode);
        assert!(r1.settings.is_console_parity());
        let r2 = save_quick_setting(&ini, QuickEdit::InquisitorPause(true)).unwrap();
        assert!(r2.settings.inquisitor_pause);
        let r3 = save_quick_setting(
            &ini,
            QuickEdit::InquisitorSensitivity(InquisitorSensitivity::Strict),
        )
        .unwrap();
        assert_eq!(
            r3.settings.inquisitor_sensitivity,
            InquisitorSensitivity::Strict
        );
        let reloaded = load_quick_settings(&ini);
        assert!(reloaded.inquisitor_mode);
        assert!(reloaded.inquisitor_pause);
        assert_eq!(
            reloaded.inquisitor_sensitivity,
            InquisitorSensitivity::Strict
        );
        assert!(reloaded.is_console_parity());

        let r4 = save_quick_setting(&ini, QuickEdit::ResetAllDiagnostics).unwrap();
        assert!(!r4.settings.inquisitor_mode);
        assert!(!r4.settings.inquisitor_pause);
        assert!(!r4.settings.visual_sentinel);
        assert_eq!(r4.settings.hud_mode, HudMode::Off);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn transparency_edits_only_its_numeric_overlay_value() {
        assert_eq!(QuickSettings::default().menu_transparency, 50);
        assert_eq!(QuickSettings::default().hud_transparency, 50);
        let mut doc = LosslessIni::parse(
            "[overlay]\r\nmenu_transparency = custom ; retain\r\nfuture = x\r\n",
        );
        assert_eq!(doc.to_quick_settings().menu_transparency, 50);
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
        assert_eq!(doc.to_quick_settings().hud_transparency, 50);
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
    fn console_profiles_roundtrip_and_enforce_one_to_one_parity() {
        use ConsoleProfile::*;
        assert_eq!(ConsoleProfile::ALL, [SeriesS, SeriesX, Ps5Pro]);
        let mut doc = LosslessIni::parse(
            "[graphics]\r\n; user note\r\nconsole_profile = 1  # profile\r\nbvh_quality = high ; keep note\r\nhigh_vram_resident = on\r\n",
        );
        let initial = doc.to_quick_settings();
        assert_eq!(initial.console_profile, SeriesS);
        assert_eq!(initial.fidelity_override_count(), 1);
        assert_eq!(initial.parity.override_keys, vec!["bvh_quality"]);

        // Switching to PS5 Pro clears stale visual overrides while keeping comments & PC UX.
        let cleared = doc.apply_edit(QuickEdit::Console(Ps5Pro));
        assert_eq!(cleared, 1);
        let out = doc.serialize();
        assert!(out.contains("; user note\r\nconsole_profile = ps5-pro  # profile\r\n"));
        assert!(out.contains("bvh_quality = default ; keep note\r\n"));
        assert!(out.contains("high_vram_resident = on\r\n"));

        for (profile, token) in [
            (Ps5Pro, "ps5-pro"),
            (SeriesX, "series-x"),
            (SeriesS, "series-s"),
        ] {
            let cleared_again = doc.apply_edit(QuickEdit::Console(profile));
            assert_eq!(cleared_again, 0);
            let out = doc.serialize();
            assert_eq!(profile.as_ini(), token);
            assert!(out.contains(&format!(
                "; user note\r\nconsole_profile = {token}  # profile\r\n"
            )));
            let parsed = LosslessIni::parse(&out).to_quick_settings();
            assert_eq!(parsed.console_profile, profile);
            assert_eq!(parsed.fidelity_override_count(), 0);
            assert!(parsed.is_console_parity());
        }
    }

    #[test]
    fn console_preset_switch_clears_all_visual_overrides_and_preserves_pc_ux() {
        let sample = "\
; User header comment
[display]
resolution = 2560x1440 ; output override
render_resolution = 1920x1080
upscaler = dlss
upscaler_model = transformer
upscaler_mode = performance
upscaler_sharpening = 0.6
internal_sharpen = off
sharpen_intensity = 0.8
exposure = +0.5
dlss_nr = on
dlss_nr_style = vivid
frame_generator = dlss
frame_generation_enabled = on
frame_generation = 4x
frame_rate = unlocked
sync_interval = 1
reflex = boost
hdr_enabled = on
hdr_paper_white = 250
hdr_peak_nits = 1000
gameplay_view_width = 110
hud_safeframe = centered
tc_film_grain = off

[overlay]
perf_overlay = on
overlay_style = extended
menu_transparency = 20
hud_transparency = 30
language = en

[graphics]
; Keep graphics comment
console_profile = series-x
texture_detail = 1 level down
high_vram_resident = on
fg_rt_water = on
fg_rt_lights = on
global_illumination_quality = high
tree_quality = high
lod_scale = 2
tc_crystal_water = ultra

[advanced]
bvh_quality = extreme
rt_directional_shadows = on
manual_mip_bias = -1
tc_rt_bvh_distance = high
";
        let mut doc = LosslessIni::parse(sample);
        let before = doc.to_quick_settings();
        assert_eq!(before.console_profile, ConsoleProfile::SeriesX);
        assert!(!before.is_console_parity());
        assert_eq!(before.fidelity_override_count(), 21);
        for expected_key in [
            "resolution",
            "render_resolution",
            "upscaler_mode",
            "upscaler_sharpening",
            "internal_sharpen",
            "sharpen_intensity",
            "exposure",
            "dlss_nr",
            "dlss_nr_style",
            "tc_film_grain",
            "texture_detail",
            "fg_rt_water",
            "fg_rt_lights",
            "global_illumination_quality",
            "tree_quality",
            "lod_scale",
            "tc_crystal_water",
            "bvh_quality",
            "rt_directional_shadows",
            "manual_mip_bias",
            "tc_rt_bvh_distance",
        ] {
            assert!(
                before
                    .parity
                    .override_keys
                    .iter()
                    .any(|k| k == expected_key),
                "missing expected override {expected_key} in {:?}",
                before.parity.override_keys
            );
        }

        let cleared = doc.apply_edit(QuickEdit::Console(ConsoleProfile::SeriesS));
        assert_eq!(cleared, before.fidelity_override_count());

        let after_str = doc.serialize();
        let after = LosslessIni::parse(&after_str).to_quick_settings();
        assert_eq!(after.console_profile, ConsoleProfile::SeriesS);
        assert_eq!(after.fidelity_override_count(), 0);
        assert!(after.is_console_parity());
        assert_eq!(after.upscaler_mode, Some("default"));

        // Comments and inline comments preserved.
        assert!(after_str.contains("; User header comment"));
        assert!(after_str.contains("; Keep graphics comment"));
        assert!(after_str.contains("resolution = default ; output override"));

        // All visual/fidelity keys reset to default.
        for reset_key in [
            "resolution",
            "render_resolution",
            "upscaler_mode",
            "upscaler_sharpening",
            "internal_sharpen",
            "sharpen_intensity",
            "exposure",
            "dlss_nr",
            "dlss_nr_style",
            "tc_film_grain",
            "texture_detail",
            "fg_rt_water",
            "fg_rt_lights",
            "global_illumination_quality",
            "tree_quality",
            "lod_scale",
            "tc_crystal_water",
            "bvh_quality",
            "rt_directional_shadows",
            "manual_mip_bias",
            "tc_rt_bvh_distance",
        ] {
            assert_eq!(doc.get(reset_key), Some("default"), "{reset_key}");
        }

        // All PC UX, provider, HDR, overlay, and residency preferences preserved verbatim.
        for (preserved_key, expected_val) in [
            ("upscaler", "dlss"),
            ("upscaler_model", "transformer"),
            ("frame_generator", "dlss"),
            ("frame_generation_enabled", "on"),
            ("frame_generation", "4x"),
            ("frame_rate", "unlocked"),
            ("sync_interval", "1"),
            ("reflex", "boost"),
            ("hdr_enabled", "on"),
            ("hdr_paper_white", "250"),
            ("hdr_peak_nits", "1000"),
            ("gameplay_view_width", "110"),
            ("hud_safeframe", "centered"),
            ("perf_overlay", "on"),
            ("overlay_style", "extended"),
            ("menu_transparency", "20"),
            ("hud_transparency", "30"),
            ("language", "en"),
            ("high_vram_resident", "on"),
        ] {
            assert_eq!(
                doc.get(preserved_key),
                Some(expected_val),
                "PC UX key {preserved_key} must be preserved"
            );
        }
    }

    #[test]
    fn clean_ini_never_bloats_on_console_switch_and_restore_parity_preserves_profile() {
        let mut minimal = LosslessIni::parse("[graphics]\nconsole_profile = series-x\n");
        assert_eq!(minimal.to_quick_settings().fidelity_override_count(), 0);
        let cleared = minimal.apply_edit(QuickEdit::Console(ConsoleProfile::Ps5Pro));
        assert_eq!(cleared, 0);
        assert_eq!(
            minimal.serialize(),
            "[graphics]\nconsole_profile = ps5-pro\n"
        );

        let mut custom = LosslessIni::parse(
            "[display]\nupscaler = fsr\nupscaler_mode = balanced\nframe_generation_enabled = on\nframe_generation = 2x\n\n\
             [graphics]\nconsole_profile = ps5-pro\nglobal_illumination_quality = high\n\n\
             [advanced]\nbvh_quality = low\n",
        );
        let qs_before = custom.to_quick_settings();
        assert_eq!(qs_before.console_profile, ConsoleProfile::Ps5Pro);
        assert_eq!(qs_before.fidelity_override_count(), 3);

        let restored = custom.apply_edit(QuickEdit::RestoreConsoleParity);
        assert_eq!(restored, 3);
        let qs_after = custom.to_quick_settings();
        assert_eq!(qs_after.console_profile, ConsoleProfile::Ps5Pro);
        assert_eq!(qs_after.fidelity_override_count(), 0);
        assert_eq!(qs_after.upscaler, Provider::Fsr);
        assert_eq!(qs_after.upscaler_mode, Some("default"));
        assert_eq!(qs_after.frame_gen, FrameGenPreset::X2);
        assert_eq!(custom.get("global_illumination_quality"), Some("default"));
        assert_eq!(custom.get("bvh_quality"), Some("default"));
        // Still zero extra keys injected.
        assert_eq!(custom.get("tree_quality"), None);
        assert_eq!(custom.get("resolution"), None);
    }

    #[test]
    fn parity_classification_matches_every_title_settings_catalog_entry() {
        // Every non-frame-pacing title block Field, OutputSize, and Timecycle dial must be
        // classified as a console fidelity setting; every PC UX control must be preserved.
        for spec in TITLE_SETTINGS {
            let expected = match spec.target {
                SettingTarget::Field { .. } => !matches!(spec.key, "frame_rate" | "sync_interval"),
                SettingTarget::OutputSize { .. }
                | SettingTarget::RenderResolution
                | SettingTarget::UpscalerScale
                | SettingTarget::RayReconstruction
                | SettingTarget::RawReflections
                | SettingTarget::CsmResolution
                | SettingTarget::CsmCascadeLambda
                | SettingTarget::DlssNr
                | SettingTarget::DlssNrPreset
                | SettingTarget::DlssNrScale
                | SettingTarget::DlssNrStyle
                | SettingTarget::DlssNrIntensity
                | SettingTarget::Sharpening
                | SettingTarget::Exposure
                | SettingTarget::TextureDetail
                | SettingTarget::RayTracing
                | SettingTarget::FgRtWater
                | SettingTarget::FgRtLights
                | SettingTarget::UpscalerMipScale
                | SettingTarget::FastDriveMipPopIn
                | SettingTarget::PostFxVignette
                | SettingTarget::PostFxDarkEdges
                | SettingTarget::PostFxLensFlare
                | SettingTarget::PostFxHeatHaze
                | SettingTarget::CutsceneBlackBars
                | SettingTarget::HighEndPcPreset
                | SettingTarget::Aniso16
                | SettingTarget::TextureBias
                | SettingTarget::RtDistantFull
                | SettingTarget::GiProbeLatch
                | SettingTarget::RtaoEnabled
                | SettingTarget::RtaoQuality
                | SettingTarget::SolariusGi
                | SettingTarget::Timecycle(_) => true,
                _ => false,
            };
            assert_eq!(
                is_console_fidelity_setting(spec),
                expected,
                "unexpected parity classification for {}",
                spec.key
            );
        }

        // Untouched layer defaults and default-valued fidelity keys report 0 overrides.
        let clean = LosslessIni::parse(
            "[display]\n\
             upscaler_mode = default\n\
             render_resolution = auto\n\
             upscaler_sharpening = off\n\
             exposure = 0.0\n\
             dlss_nr = off\n\
             dlss_nr_style = vivid\n\
             ray_reconstruction = off\n\
             raw_reflections = on\n\
             tc_film_grain = console_default\n\
             [graphics]\n\
             console_profile = series-s\n\
             texture_detail = full\n\
             ray_tracing = on\n\
             csm_resolution = stock\n\
             csm_cascade_lambda = stock\n\
             fg_rt_water = off\n\
             fg_rt_lights = off\n\
             upscaler_mip_scale = off\n\
             fast_drive_mip_popin = off\n\
             postfx_vignette = on\n\
             postfx_dark_edges = on\n\
             postfx_lens_flare = on\n\
             postfx_heat_haze = on\n\
             cutscene_black_bars = on\n\
             tc_crystal_water = off\n\
             bvh_quality = default\n",
        );
        assert_eq!(clean.to_quick_settings().fidelity_override_count(), 0);

        let mut rt_off = LosslessIni::parse("[graphics]\nray_tracing = off\n");
        assert_eq!(rt_off.to_quick_settings().fidelity_override_count(), 1);
        assert_eq!(rt_off.apply_edit(QuickEdit::RestoreConsoleParity), 1);
        assert_eq!(rt_off.get("ray_tracing"), Some("default"));
        assert_eq!(rt_off.to_quick_settings().fidelity_override_count(), 0);

        // Duplicate fidelity entries follow last-wins semantics and clear cleanly.
        let mut dup = LosslessIni::parse(
            "[advanced]\nbvh_quality = ultra ; old\nbvh_quality = high ; active\n",
        );
        assert_eq!(dup.to_quick_settings().fidelity_override_count(), 1);
        assert_eq!(dup.apply_edit(QuickEdit::RestoreConsoleParity), 1);
        let dup_out = dup.serialize();
        assert!(dup_out.contains("bvh_quality = default ; old\n"));
        assert!(dup_out.contains("bvh_quality = default ; active\n"));
        assert_eq!(dup.to_quick_settings().fidelity_override_count(), 0);
    }

    #[test]
    fn save_quick_setting_disk_roundtrip_enforces_console_parity_atomically() {
        let dir = std::env::temp_dir().join(format!(
            "pegasus-launcher-parity-disk-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let ini = dir.join("data").join("7952987A").join("settings.ini");
        fs::create_dir_all(ini.parent().unwrap()).unwrap();
        fs::write(
            &ini,
            "; Keep me\r\n\
             [display]\r\n\
             upscaler = dlss\r\n\
             upscaler_mode = performance\r\n\
             frame_generation_enabled = on\r\n\
             frame_generation = 4x\r\n\
             [graphics]\r\n\
             console_profile = series-x\r\n\
             lod_scale = 2\r\n\
             [advanced]\r\n\
             bvh_quality = ultra\r\n",
        )
        .unwrap();

        let initial = load_quick_settings(&ini);
        assert_eq!(initial.console_profile, ConsoleProfile::SeriesX);
        assert_eq!(initial.fidelity_override_count(), 3);

        let res = save_quick_setting(&ini, QuickEdit::Console(ConsoleProfile::SeriesS)).unwrap();
        assert_eq!(res.cleared_overrides, 3);
        assert_eq!(res.settings.console_profile, ConsoleProfile::SeriesS);
        assert!(res.settings.is_console_parity());
        assert_eq!(res.settings.upscaler, Provider::Dlss);
        assert_eq!(res.settings.upscaler_mode, Some("default"));
        assert_eq!(res.settings.frame_gen, FrameGenPreset::X4);

        let reloaded = load_quick_settings(&ini);
        assert_eq!(reloaded, res.settings);

        let saved_custom = save_quick_setting(&ini, QuickEdit::Scale("native")).unwrap();
        assert_eq!(saved_custom.cleared_overrides, 0);
        assert_eq!(saved_custom.settings.fidelity_override_count(), 1);
        assert_eq!(
            saved_custom.settings.parity.override_keys,
            vec!["upscaler_mode"]
        );

        let restored = save_quick_setting(&ini, QuickEdit::RestoreConsoleParity).unwrap();
        assert_eq!(restored.cleared_overrides, 1);
        assert_eq!(restored.settings.console_profile, ConsoleProfile::SeriesS);
        assert!(restored.settings.is_console_parity());
        let text = fs::read_to_string(&ini).unwrap();
        assert!(text.contains("; Keep me\r\n"));
        assert!(text.contains("console_profile = series-s\r\n"));
        assert!(text.contains("upscaler_mode = default\r\n"));
        assert!(text.contains("frame_generation = 4x\r\n"));

        let _ = fs::remove_dir_all(&dir);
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

    #[test]
    fn crown_p3_settings_preserve_one_to_one_console_parity_when_stock_and_flag_when_active() {
        let stock_ini = "\
[display]
hdr_tonemapper = filmic
[graphics]
high_end_pc = off
aniso_16 = off
rt_distant_full = off
rtao_enabled = off
rtao_quality = balanced
[advanced]
texture_bias = stock
gi_probe_latch = off
";
        let stock = LosslessIni::parse(stock_ini).to_quick_settings();
        assert!(
            stock.is_console_parity(),
            "stock Phase 3 values + display hdr_tonemapper must keep 1:1 console parity: {:?}",
            stock.parity.override_keys
        );

        let modified_ini = "\
[graphics]
high_end_pc = on
aniso_16 = on
rt_distant_full = on
rtao_enabled = on
[advanced]
texture_bias = auto
gi_probe_latch = on
";
        let modified = LosslessIni::parse(modified_ini).to_quick_settings();
        assert!(!modified.is_console_parity());
        for key in [
            "high_end_pc",
            "aniso_16",
            "rt_distant_full",
            "rtao_enabled",
            "texture_bias",
            "gi_probe_latch",
        ] {
            assert!(
                modified.parity.override_keys.iter().any(|k| k == key),
                "expected {key} to flag console fidelity override"
            );
        }
    }

    #[test]
    fn solarius_gi_parity_matches_mode_parse_untouched_tokens() {
        for raw in [
            "off", "OFF", "0", "false", "disabled", "DISABLED", "default",
        ] {
            let ini = format!("[graphics]\nsolarius_gi = {raw}\n");
            let qs = LosslessIni::parse(&ini).to_quick_settings();
            assert!(
                qs.is_console_parity(),
                "expected solarius_gi = {raw} to preserve console parity: {:?}",
                qs.parity.override_keys
            );
        }
        // "no" is not accepted by SolariusMode::parse, so it must not silently pass as untouched.
        for raw in ["no", "high", "overdrive", "1", "2"] {
            let ini = format!("[graphics]\nsolarius_gi = {raw}\n");
            let qs = LosslessIni::parse(&ini).to_quick_settings();
            assert!(
                qs.parity.override_keys.iter().any(|k| k == "solarius_gi"),
                "expected solarius_gi = {raw} to flag override"
            );
        }

        // QuickEdit roundtrip across off / high / overdrive + RestoreConsoleParity.
        let mut doc = LosslessIni::parse("[graphics]\nconsole_profile = series-x\n");
        for (mode, token) in [
            (SolariusGiMode::High, "high"),
            (SolariusGiMode::Overdrive, "overdrive"),
            (SolariusGiMode::Off, "off"),
        ] {
            doc.apply_edit(QuickEdit::SolariusGi(mode));
            let serialized = doc.serialize();
            assert!(
                serialized.contains(&format!("solarius_gi = {token}")),
                "missing token {token} in {serialized:?}"
            );
            let parsed = LosslessIni::parse(&serialized).to_quick_settings();
            assert_eq!(parsed.solarius_gi, mode);
            if mode == SolariusGiMode::Off {
                assert!(parsed.is_console_parity());
            } else {
                assert!(
                    parsed
                        .parity
                        .override_keys
                        .iter()
                        .any(|k| k == "solarius_gi")
                );
            }
        }
        doc.apply_edit(QuickEdit::SolariusGi(SolariusGiMode::Overdrive));
        assert_eq!(doc.apply_edit(QuickEdit::RestoreConsoleParity), 1);
        let restored = doc.to_quick_settings();
        assert_eq!(restored.solarius_gi, SolariusGiMode::Off);
        assert!(restored.is_console_parity());
    }
}
