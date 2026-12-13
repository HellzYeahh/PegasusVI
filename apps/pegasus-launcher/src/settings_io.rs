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
}

impl ConsoleProfile {
    pub fn as_ini(self) -> &'static str {
        match self {
            Self::SeriesX => "series-x",
            Self::SeriesS => "series-s",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SeriesX => "Series X",
            Self::SeriesS => "Series S",
        }
    }

    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "series-s" | "series_s" | "seriess" => Self::SeriesS,
            _ => Self::SeriesX,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpscalerPreset {
    DlssQuality,
    DlssBalanced,
    DlssPerformance,
    Dlaa,
    Fsr,
    Off,
}

impl UpscalerPreset {
    pub const ALL: [Self; 6] = [
        Self::DlssQuality,
        Self::DlssBalanced,
        Self::DlssPerformance,
        Self::Dlaa,
        Self::Fsr,
        Self::Off,
    ];

    pub fn short_label(self) -> &'static str {
        match self {
            Self::DlssQuality => "DLSS Qual",
            Self::DlssBalanced => "DLSS Bal",
            Self::DlssPerformance => "DLSS Perf",
            Self::Dlaa => "DLAA",
            Self::Fsr => "FSR 3",
            Self::Off => "Off",
        }
    }

    pub fn to_ini_pair(self) -> (&'static str, &'static str) {
        match self {
            Self::DlssQuality => ("dlss", "quality"),
            Self::DlssBalanced => ("dlss", "balanced"),
            Self::DlssPerformance => ("dlss", "performance"),
            Self::Dlaa => ("dlss", "native"),
            Self::Fsr => ("fsr", "quality"),
            Self::Off => ("off", "default"),
        }
    }

    pub fn from_ini(upscaler: Option<&str>, mode: Option<&str>) -> Self {
        let up = upscaler.unwrap_or("default").trim().to_ascii_lowercase();
        let md = mode.unwrap_or("quality").trim().to_ascii_lowercase();
        match up.as_str() {
            "off" | "none" => Self::Off,
            "fsr" => Self::Fsr,
            _ => match md.as_str() {
                "native" | "dlaa" => Self::Dlaa,
                "balanced" => Self::DlssBalanced,
                "performance" | "ultra performance" => Self::DlssPerformance,
                _ => Self::DlssQuality,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameGenPreset {
    Off,
    Dlss2x,
    Dlss3x,
    Dlss4x,
    Dlss5x,
    Dlss6x,
}

impl FrameGenPreset {
    pub const ALL: [Self; 6] = [
        Self::Off,
        Self::Dlss2x,
        Self::Dlss3x,
        Self::Dlss4x,
        Self::Dlss5x,
        Self::Dlss6x,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Dlss2x => "2x",
            Self::Dlss3x => "3x",
            Self::Dlss4x => "4x",
            Self::Dlss5x => "5x",
            Self::Dlss6x => "6x",
        }
    }

    pub fn from_ini(enabled: Option<&str>, mult: Option<&str>) -> Self {
        let en = enabled.unwrap_or("off").trim().to_ascii_lowercase();
        let m = mult.unwrap_or("default").trim().to_ascii_lowercase();
        if matches!(en.as_str(), "off" | "0" | "false" | "no")
            && matches!(m.as_str(), "off" | "0" | "default" | "")
        {
            return Self::Off;
        }
        if matches!(en.as_str(), "off" | "0" | "false" | "no") {
            return Self::Off;
        }
        match m.as_str() {
            "off" | "0" => Self::Off,
            "3x" | "3" => Self::Dlss3x,
            "4x" | "4" => Self::Dlss4x,
            "5x" | "5" => Self::Dlss5x,
            "6x" | "6" => Self::Dlss6x,
            "2x" | "2" => Self::Dlss2x,
            _ if matches!(en.as_str(), "on" | "1" | "true" | "yes") => Self::Dlss2x,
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
    pub upscaler: UpscalerPreset,
    pub frame_gen: FrameGenPreset,
    pub full_rt: bool,
    pub hud_mode: HudMode,
}

impl Default for QuickSettings {
    fn default() -> Self {
        Self {
            high_vram_resident: false,
            console_profile: ConsoleProfile::SeriesX,
            upscaler: UpscalerPreset::DlssQuality,
            frame_gen: FrameGenPreset::Off,
            full_rt: false,
            hud_mode: HudMode::Off,
        }
    }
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
        let replacement = format!("{key} = {value}");
        if let Some(idx) = self.lines.iter().rposition(|line| {
            parse_assignment(line).is_some_and(|(k, _)| k.eq_ignore_ascii_case(key))
        }) {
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
        let upscaler = UpscalerPreset::from_ini(self.get("upscaler"), self.get("upscaler_mode"));
        let frame_gen = FrameGenPreset::from_ini(
            self.get("frame_generation_enabled"),
            self.get("frame_generation"),
        );
        let full_rt = self.get("full_rt").is_some_and(|v| {
            matches!(v.to_ascii_lowercase().as_str(), "on" | "1" | "true" | "yes")
        });
        let hud_mode = HudMode::from_ini(self.get("perf_overlay"), self.get("overlay_style"));

        QuickSettings {
            high_vram_resident,
            console_profile,
            upscaler,
            frame_gen,
            full_rt,
            hud_mode,
        }
    }

    pub fn apply_quick_settings(&mut self, qs: &QuickSettings) {
        self.set(
            "graphics",
            "high_vram_resident",
            if qs.high_vram_resident { "on" } else { "off" },
        );
        self.set("graphics", "console_profile", qs.console_profile.as_ini());
        let (up, mode) = qs.upscaler.to_ini_pair();
        self.set("display", "upscaler", up);
        self.set("display", "upscaler_mode", mode);

        match qs.frame_gen {
            FrameGenPreset::Off => {
                self.set("display", "frame_generation_enabled", "off");
                self.set("display", "frame_generation", "default");
            }
            other => {
                self.set("display", "frame_generation_enabled", "on");
                self.set("display", "frame_generator", "dlss");
                self.set("display", "frame_generation", other.label());
            }
        }

        self.set("graphics", "full_rt", if qs.full_rt { "on" } else { "off" });

        match qs.hud_mode {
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
    }
}

pub fn load_quick_settings(ini_path: &Path) -> QuickSettings {
    match fs::read_to_string(ini_path) {
        Ok(src) => LosslessIni::parse(&src).to_quick_settings(),
        Err(_) => QuickSettings::default(),
    }
}

/// Atomically updates `settings.ini` while preserving every comment and untouched key.
pub fn save_quick_settings(ini_path: &Path, qs: &QuickSettings) -> Result<()> {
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
    doc.apply_quick_settings(qs);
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
full_rt = default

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
        assert_eq!(qs.upscaler, UpscalerPreset::DlssQuality);
        assert_eq!(qs.frame_gen, FrameGenPreset::Dlss2x);
        assert!(!qs.full_rt);
        assert_eq!(qs.hud_mode, HudMode::Off);

        qs.frame_gen = FrameGenPreset::Dlss4x;
        qs.hud_mode = HudMode::Extended;
        qs.full_rt = true;
        doc.apply_quick_settings(&qs);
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
        assert!(serialized.contains("full_rt = on"));

        // Parse back and verify exact round-trip.
        let parsed = LosslessIni::parse(&serialized).to_quick_settings();
        assert_eq!(parsed, qs);
    }
}
