//! Clean-room PegasusVI HDR10 display probing and swap-chain color-space control.
//!
//! Opt-in (default off: pure Xbox Series X SDR) via `hdr_enabled` in `settings.ini`
//! / F1 -> Display, or `PEGASUS_HDR=1`. Probes DXGI outputs via
//! `IDXGIOutput6::GetDesc1`, resolves sanitized tone-mapping luminance bounds for the
//! title's `XDisplayTryEnableHdrMode` (so Rockstar's own PQ grade targets the user's
//! peak), exposes the live UI paper-white calibration (`hdr_paper_white`) for the
//! two-plane compositor and the PegasusVI overlay, switches 10-bit swap chains
//! between BT.2020/PQ (HDR10) and BT.709/sRGB (SDR), and publishes HDR10 static
//! metadata (`SetHDRMetaData`). Displays without Windows HDR fall back to SDR
//! automatically: the title is told HDR is unavailable and renders its SDR grade.

use std::{
    ffi::OsStr,
    sync::{
        OnceLock,
        atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering},
    },
};

use windows::Win32::Graphics::Dxgi::{
    Common::{
        DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
        DXGI_COLOR_SPACE_TYPE, DXGI_FORMAT, DXGI_FORMAT_R10G10B10A2_UNORM,
    },
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_HDR_METADATA_HDR10,
    DXGI_HDR_METADATA_TYPE_HDR10, DXGI_HDR_METADATA_TYPE_NONE,
    DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT, IDXGIFactory1, IDXGIOutput6, IDXGISwapChain3,
    IDXGISwapChain4,
};
use windows::core::Interface;

/// Coined telemetry identity for the PegasusVI two-plane HDR10 presentation pipeline.
pub const HDR_IDENTITY: &str = "VesperHDR";

/// Default UI / HUD paper white over an HDR10 world plane, in nits
/// (ITU-R BT.2408 HDR reference white).
pub const DEFAULT_PAPER_WHITE_NITS: f32 = 203.0;

/// Selectable HDR-to-SDR tone-mapping operator used by capture / SDR fallback paths
/// (`hdr_tonemapper`, `PEGASUS_HDR_TONEMAPPER`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum HdrToneMapper {
    /// Rockstar/PegasusVI hue-preserving highlight knee (stock default).
    #[default]
    Game = 0,
    /// PBR Neutral luminance-preserving highlight shoulder (clean neutral rolloff).
    Neutral = 1,
    /// ACES-inspired filmic S-curve with gentle shadow toe and soft peak rolloff.
    Filmic = 2,
}

impl HdrToneMapper {
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Neutral,
            2 => Self::Filmic,
            _ => Self::Game,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Game => "game",
            Self::Neutral => "neutral",
            Self::Filmic => "filmic",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "game" | "stock" | "default" => Some(Self::Game),
            "1" | "neutral" | "pbr" => Some(Self::Neutral),
            "2" | "filmic" | "aces" => Some(Self::Filmic),
            _ => None,
        }
    }
}
const MIN_PAPER_WHITE_NITS: f32 = 80.0;
const MAX_PAPER_WHITE_NITS: f32 = 400.0;
const FALLBACK_MIN_LUMINANCE_NITS: f32 = 0.001;
const FALLBACK_MAX_LUMINANCE_NITS: f32 = 1_000.0;
const MIN_VALID_PEAK_LUMINANCE_NITS: f32 = 100.0;

const MIN_PEAK_OVERRIDE_NITS: f32 = 200.0;
const MAX_PEAK_OVERRIDE_NITS: f32 = 10_000.0;

/// BT.2020 primaries and D65 white in HDR10 metadata units (0.00002 CIE xy).
const BT2020_RED_XY: [u16; 2] = [35_400, 14_600];
const BT2020_GREEN_XY: [u16; 2] = [8_500, 39_850];
const BT2020_BLUE_XY: [u16; 2] = [6_550, 2_300];
const D65_WHITE_XY: [u16; 2] = [15_635, 16_450];

const REQUEST_UNSET: u8 = 0;
const REQUEST_OFF: u8 = 1;
const REQUEST_ON: u8 = 2;

static SWAP_CHAIN_HDR_ACTIVE: AtomicBool = AtomicBool::new(false);
/// HDR10 request from the settings layer (`REQUEST_*`); unset falls back to `PEGASUS_HDR`.
static HDR_REQUEST: AtomicU8 = AtomicU8::new(REQUEST_UNSET);
/// Live UI paper white (`f32` bits); `0` falls back to `PEGASUS_HDR_PAPER_WHITE`.
static PAPER_WHITE_BITS: AtomicU32 = AtomicU32::new(0);
/// Peak override from the settings layer (`f32` bits, `0` = Auto from EDID).
static PEAK_REQUEST_BITS: AtomicU32 = AtomicU32::new(0);
static PEAK_ASKED: AtomicBool = AtomicBool::new(false);
/// Tone-mapper selection (`0` unset -> env fallback, `1` Game, `2` Neutral, `3` Filmic).
static TONEMAPPER_REQUEST: AtomicU8 = AtomicU8::new(0);
/// Whether HDR10 was requested when the display decision was latched for this session.
static LATCHED_REQUEST: AtomicBool = AtomicBool::new(false);
static CACHED_BOUNDS: OnceLock<Option<[f32; 3]>> = OnceLock::new();

/// Raw luminance and color-space telemetry reported by a DXGI display output.
#[derive(Debug, Clone, Copy, PartialEq)]
struct OutputCapabilities {
    color_space: DXGI_COLOR_SPACE_TYPE,
    min_luminance: f32,
    max_luminance: f32,
    max_full_frame_luminance: f32,
}
/// Sanitized HDR10 tone-mapping bounds `[min, max, max_full_frame]` in nits.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ToneMapLuminance {
    min_nits: f32,
    max_nits: f32,
    max_full_frame_nits: f32,
}
impl ToneMapLuminance {
    #[inline]
    const fn to_array(self) -> [f32; 3] {
        [self.min_nits, self.max_nits, self.max_full_frame_nits]
    }

    #[inline]
    const fn from_array(bounds: [f32; 3]) -> Self {
        Self {
            min_nits: bounds[0],
            max_nits: bounds[1],
            max_full_frame_nits: bounds[2],
        }
    }
}

fn parse_enable_switch(raw: Option<&OsStr>) -> bool {
    let Some(token) = raw.and_then(OsStr::to_str).map(str::trim) else {
        return false;
    };
    token == "1" || token.eq_ignore_ascii_case("true") || token.eq_ignore_ascii_case("on")
}

fn clamp_paper_white(nits: f32) -> f32 {
    if nits.is_finite() {
        nits.clamp(MIN_PAPER_WHITE_NITS, MAX_PAPER_WHITE_NITS)
    } else {
        DEFAULT_PAPER_WHITE_NITS
    }
}

fn parse_paper_white_nits(raw: Option<&str>) -> f32 {
    raw.and_then(|text| text.trim().parse::<f32>().ok())
        .filter(|val| val.is_finite())
        .map_or(DEFAULT_PAPER_WHITE_NITS, clamp_paper_white)
}

fn clamp_peak_override(nits: f32) -> Option<f32> {
    (nits.is_finite() && nits > 0.0)
        .then(|| nits.clamp(MIN_PEAK_OVERRIDE_NITS, MAX_PEAK_OVERRIDE_NITS))
}

fn parse_peak_override_nits(raw: Option<&str>) -> Option<f32> {
    raw.and_then(|text| text.trim().parse::<f32>().ok())
        .and_then(clamp_peak_override)
}

fn resolve_tone_map_luminance(
    caps: OutputCapabilities,
    peak_override: Option<f32>,
) -> Option<ToneMapLuminance> {
    if caps.color_space != DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 {
        return None;
    }

    let mut max_nits =
        if caps.max_luminance.is_finite() && caps.max_luminance > MIN_VALID_PEAK_LUMINANCE_NITS {
            caps.max_luminance
        } else {
            FALLBACK_MAX_LUMINANCE_NITS
        };

    let mut max_full_frame_nits = if caps.max_full_frame_luminance.is_finite()
        && caps.max_full_frame_luminance > MIN_VALID_PEAK_LUMINANCE_NITS
    {
        caps.max_full_frame_luminance
    } else {
        max_nits
    };

    if let Some(override_nits) = peak_override {
        max_nits = override_nits;
    }
    max_full_frame_nits = max_full_frame_nits.min(max_nits);

    let min_nits = if caps.min_luminance.is_finite()
        && caps.min_luminance > 0.0
        && caps.min_luminance < max_nits
    {
        caps.min_luminance
    } else {
        FALLBACK_MIN_LUMINANCE_NITS
    };

    Some(ToneMapLuminance {
        min_nits,
        max_nits,
        max_full_frame_nits,
    })
}
fn select_swap_chain_color_space(
    hdr_ready: bool,
    back_buffer_format: DXGI_FORMAT,
) -> (DXGI_COLOR_SPACE_TYPE, bool) {
    if hdr_ready && back_buffer_format == DXGI_FORMAT_R10G10B10A2_UNORM {
        (DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020, true)
    } else {
        (DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709, false)
    }
}

/// HDR10 static metadata (ST 2086 mastering display + CTA-861.3 light levels)
/// describing BT.2020 primaries and the resolved luminance bounds.
fn hdr10_metadata(bounds: ToneMapLuminance) -> DXGI_HDR_METADATA_HDR10 {
    let nits_u16 = |nits: f32| nits.round().clamp(0.0, f32::from(u16::MAX)) as u16;
    DXGI_HDR_METADATA_HDR10 {
        RedPrimary: BT2020_RED_XY,
        GreenPrimary: BT2020_GREEN_XY,
        BluePrimary: BT2020_BLUE_XY,
        WhitePoint: D65_WHITE_XY,
        MaxMasteringLuminance: bounds.max_nits.round().max(0.0) as u32,
        // Minimum mastering luminance is in 0.0001-nit units.
        MinMasteringLuminance: (bounds.min_nits * 10_000.0).round().max(0.0) as u32,
        MaxContentLightLevel: nits_u16(bounds.max_nits),
        MaxFrameAverageLightLevel: nits_u16(bounds.max_full_frame_nits),
    }
}

/// Scans hardware DXGI outputs, preferring the first active HDR10 (PQ/BT.2020)
/// monitor and otherwise returning the primary output's descriptor for diagnostics.
fn probe_dxgi_output() -> Option<OutputCapabilities> {
    // SAFETY: Standard read-only DXGI factory/adapter/output enumeration COM calls.
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.ok()?;
    let mut first_seen: Option<OutputCapabilities> = None;

    for adapter_idx in 0u32.. {
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(adapter_idx) }) else {
            break;
        };
        if let Ok(adapter_desc) = unsafe { adapter.GetDesc1() }
            && (adapter_desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0
        {
            continue;
        }
        for output_idx in 0u32.. {
            let Ok(output) = (unsafe { adapter.EnumOutputs(output_idx) }) else {
                break;
            };
            let Ok(output6) = output.cast::<IDXGIOutput6>() else {
                continue;
            };
            let Ok(desc) = (unsafe { output6.GetDesc1() }) else {
                continue;
            };
            let caps = OutputCapabilities {
                color_space: desc.ColorSpace,
                min_luminance: desc.MinLuminance,
                max_luminance: desc.MaxLuminance,
                max_full_frame_luminance: desc.MaxFullFrameLuminance,
            };
            if caps.color_space == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 {
                return Some(caps);
            }
            if first_seen.is_none() {
                first_seen = Some(caps);
            }
        }
    }
    first_seen
}

/// Requests HDR10 output (`settings.ini` `hdr_enabled`). Read when the title first asks
/// for HDR mode, so a change applies on the next launch.
pub fn ask_enabled(on: bool) {
    HDR_REQUEST.store(if on { REQUEST_ON } else { REQUEST_OFF }, Ordering::Relaxed);
}

/// Sets the live UI / HUD paper white in nits (clamped to `80.0..=400.0`).
pub fn ask_paper_white(nits: f64) {
    PAPER_WHITE_BITS.store(clamp_paper_white(nits as f32).to_bits(), Ordering::Relaxed);
}

/// Sets the peak luminance handed to the title's tone mapper (`None` or `0` = Auto from
/// the display's EDID). Read when the title first asks for HDR mode.
pub fn ask_peak_nits(nits: Option<f64>) {
    let bits = nits
        .and_then(|v| clamp_peak_override(v as f32))
        .map_or(0, f32::to_bits);
    PEAK_REQUEST_BITS.store(bits, Ordering::Relaxed);
    PEAK_ASKED.store(true, Ordering::Relaxed);
}

/// Sets the live HDR tone-mapper curve (`game`, `neutral`, or `filmic`).
pub fn ask_tonemapper(mapper: HdrToneMapper) {
    TONEMAPPER_REQUEST.store((mapper as u8) + 1, Ordering::Relaxed);
}

/// Returns the active [`HdrToneMapper`] (`hdr_tonemapper`, else `PEGASUS_HDR_TONEMAPPER`,
/// default [`HdrToneMapper::Game`]).
pub fn tonemapper() -> HdrToneMapper {
    static ENV_MAPPER: OnceLock<HdrToneMapper> = OnceLock::new();
    match TONEMAPPER_REQUEST.load(Ordering::Relaxed) {
        1 => HdrToneMapper::Game,
        2 => HdrToneMapper::Neutral,
        3 => HdrToneMapper::Filmic,
        _ => *ENV_MAPPER.get_or_init(|| {
            pegasus_core::env::var("PEGASUS_HDR_TONEMAPPER")
                .ok()
                .and_then(|v| HdrToneMapper::parse(&v))
                .unwrap_or(HdrToneMapper::Game)
        }),
    }
}

/// Returns whether HDR10 presentation is requested (settings layer, else `PEGASUS_HDR=1`).
pub fn hdr_enabled() -> bool {
    static ENV_ENABLED: OnceLock<bool> = OnceLock::new();
    match HDR_REQUEST.load(Ordering::Relaxed) {
        REQUEST_ON => true,
        REQUEST_OFF => false,
        _ => *ENV_ENABLED.get_or_init(|| {
            parse_enable_switch(pegasus_core::env::var_os("PEGASUS_HDR").as_deref())
        }),
    }
}

/// Returns whether the latched display-mode decision granted HDR10 output to the title
/// (`XDisplayTryEnableHdrMode` -> `HDR_MODE_ENABLED`). Does not trigger a DXGI probe.
#[inline]
pub(crate) fn title_hdr_enabled() -> bool {
    CACHED_BOUNDS.get().is_some_and(Option::is_some)
}

/// Returns whether the active swap chain is currently presenting in HDR10 (PQ/BT.2020).
#[inline]
pub fn hdr_active() -> bool {
    SWAP_CHAIN_HDR_ACTIVE.load(Ordering::Relaxed)
}

/// Returns the calibrated UI paper-white brightness in nits (`hdr_paper_white`, else
/// `PEGASUS_HDR_PAPER_WHITE`; clamped to `80.0..=400.0`, default `200.0`).
pub fn paper_white() -> f32 {
    static ENV_PAPER_WHITE: OnceLock<f32> = OnceLock::new();
    let bits = PAPER_WHITE_BITS.load(Ordering::Relaxed);
    if bits != 0 {
        return f32::from_bits(bits);
    }
    *ENV_PAPER_WHITE.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_HDR_PAPER_WHITE").ok();
        parse_paper_white_nits(raw.as_deref())
    })
}

fn peak_override() -> Option<f32> {
    if PEAK_ASKED.load(Ordering::Relaxed) {
        let bits = PEAK_REQUEST_BITS.load(Ordering::Relaxed);
        return (bits != 0).then(|| f32::from_bits(bits));
    }
    let raw = pegasus_core::env::var("PEGASUS_HDR_MAX_NITS").ok();
    parse_peak_override_nits(raw.as_deref())
}

fn probe_and_resolve_bounds() -> Option<[f32; 3]> {
    let requested = hdr_enabled();
    LATCHED_REQUEST.store(requested, Ordering::Relaxed);
    if !requested {
        return None;
    }
    let Some(caps) = probe_dxgi_output() else {
        tracing::warn!(
            subsystem = HDR_IDENTITY,
            "HDR: DXGI output probe returned no display; using SDR"
        );
        return None;
    };
    tracing::info!(
        subsystem = HDR_IDENTITY,
        color_space = caps.color_space.0,
        min_nits = caps.min_luminance,
        max_nits = caps.max_luminance,
        max_full_nits = caps.max_full_frame_luminance,
        "HDR: probed DXGI display output"
    );
    match resolve_tone_map_luminance(caps, peak_override()) {
        Some(bounds) => Some(bounds.to_array()),
        None => {
            tracing::warn!(
                subsystem = HDR_IDENTITY,
                color_space = caps.color_space.0,
                "HDR: Windows HDR mode is inactive on display output; using SDR"
            );
            None
        }
    }
}

/// Queries and caches host HDR10 luminance bounds `[min, max, max_full_frame]` in nits
/// when HDR10 is requested and a hardware display is currently in Windows HDR mode.
pub fn display_info() -> Option<[f32; 3]> {
    *CACHED_BOUNDS.get_or_init(probe_and_resolve_bounds)
}

/// The resolved peak luminance in nits while HDR10 is active.
pub fn peak_nits() -> f32 {
    display_info().map_or(FALLBACK_MAX_LUMINANCE_NITS, |bounds| bounds[1])
}

/// Localized F1 status line for the HDR10 settings.
pub fn status_text() -> String {
    if hdr_active() {
        let peak = format!("{:.0}", peak_nits());
        let paper = format!("{:.0}", paper_white());
        return pegasus_core::i18n::format("status.hdr10_active", &[&peak, &paper]);
    }
    let latched_without_display =
        CACHED_BOUNDS.get().is_some_and(Option::is_none) && LATCHED_REQUEST.load(Ordering::Relaxed);
    if latched_without_display && hdr_enabled() {
        return pegasus_core::i18n::text("status.hdr10_unavailable").to_owned();
    }
    String::new()
}

fn set_metadata(swap_chain: &IDXGISwapChain3, bounds: Option<ToneMapLuminance>) {
    let Ok(chain4) = swap_chain.cast::<IDXGISwapChain4>() else {
        tracing::debug!("swap chain: IDXGISwapChain4 unavailable; HDR10 metadata skipped");
        return;
    };
    // SAFETY: live swap chain; the metadata block outlives the call.
    let result = unsafe {
        match bounds {
            Some(lum) => {
                let meta = hdr10_metadata(lum);
                // The metadata block viewed as the bytes DXGI copies.
                let bytes = std::slice::from_raw_parts(
                    std::ptr::from_ref(&meta).cast::<u8>(),
                    size_of::<DXGI_HDR_METADATA_HDR10>(),
                );
                chain4.SetHDRMetaData(DXGI_HDR_METADATA_TYPE_HDR10, Some(bytes))
            }
            None => chain4.SetHDRMetaData(DXGI_HDR_METADATA_TYPE_NONE, None),
        }
    };
    if let Err(error) = result {
        tracing::debug!(%error, "swap chain: SetHDRMetaData rejected");
    }
}

fn color_space_present_supported(support_flags: u32) -> bool {
    (support_flags & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT.0 as u32) != 0
}

/// Applies the appropriate DXGI color space to `swap_chain` (HDR10 PQ/BT.2020 when
/// HDR is enabled, the display is in HDR mode, and `format` is 10-bit; sRGB/BT.709
/// otherwise) and publishes or clears the HDR10 static metadata to match.
pub(crate) fn apply_swap_chain(swap_chain: &IDXGISwapChain3, format: DXGI_FORMAT) {
    let bounds = display_info();
    let (target_space, requesting_hdr) = select_swap_chain_color_space(bounds.is_some(), format);
    let supported = if requesting_hdr {
        // SAFETY: Caller supplies a live swap chain with valid back buffers.
        unsafe { swap_chain.CheckColorSpaceSupport(target_space) }
            .is_ok_and(color_space_present_supported)
    } else {
        true
    };
    // SAFETY: Caller supplies a live swap chain with valid back buffers.
    let applied = supported && unsafe { swap_chain.SetColorSpace1(target_space) }.is_ok();
    let active = requesting_hdr && applied;
    if requesting_hdr && !active {
        // SAFETY: Explicit SDR fallback if the adapter/display rejected HDR10 presentation.
        let _ = unsafe { swap_chain.SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709) };
    }
    let was_active = SWAP_CHAIN_HDR_ACTIVE.swap(active, Ordering::Relaxed);
    if active {
        set_metadata(swap_chain, bounds.map(ToneMapLuminance::from_array));
    } else if requesting_hdr || was_active {
        // Never leave HDR10 metadata on a chain that now presents SDR.
        set_metadata(swap_chain, None);
    }
    if requesting_hdr && applied {
        tracing::info!(
            paper_white = paper_white(),
            peak = peak_nits(),
            "swap chain: HDR10 color space active (G2084/P2020)"
        );
    } else if requesting_hdr {
        tracing::warn!(
            supported,
            "swap chain: HDR10 color space (G2084/P2020) unsupported or rejected; the PQ world plane is tone-mapped to SDR"
        );
    }
}

// Unit tests for VesperHDR switches, luminance clamping, and HDR10 metadata packing.
#[cfg(test)]
mod vesper_hdr_tests {
    use super::*;
    use std::ffi::OsString;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

    #[test]
    fn hdr_enable_switch_accepts_truthy_tokens_and_rejects_others() {
        assert!(!parse_enable_switch(None));
        assert!(!parse_enable_switch(Some(OsStr::new(""))));
        assert!(!parse_enable_switch(Some(OsStr::new("0"))));
        assert!(!parse_enable_switch(Some(OsStr::new("off"))));
        assert!(!parse_enable_switch(Some(OsStr::new("false"))));
        assert!(parse_enable_switch(Some(OsStr::new("1"))));
        assert!(parse_enable_switch(Some(OsStr::new(" 1 "))));
        assert!(parse_enable_switch(Some(OsStr::new("true"))));
        assert!(parse_enable_switch(Some(OsStr::new("ON"))));
        let non_ascii = OsString::from("2");
        assert!(!parse_enable_switch(Some(non_ascii.as_os_str())));
    }

    #[test]
    fn paper_white_clamps_range_and_ignores_invalid_values() {
        assert_eq!(parse_paper_white_nits(None), 203.0);
        assert_eq!(parse_paper_white_nits(Some("")), 203.0);
        assert_eq!(parse_paper_white_nits(Some("NaN")), 203.0);
        assert_eq!(parse_paper_white_nits(Some("inf")), 203.0);
        assert_eq!(parse_paper_white_nits(Some("20")), 80.0);
        assert_eq!(parse_paper_white_nits(Some(" 240.5 ")), 240.5);
        assert_eq!(parse_paper_white_nits(Some("999")), 400.0);
        assert_eq!(clamp_paper_white(f32::NAN), DEFAULT_PAPER_WHITE_NITS);
    }

    #[test]
    fn tonemapper_parses_and_roundtrips_cleanly() {
        assert_eq!(HdrToneMapper::parse("game"), Some(HdrToneMapper::Game));
        assert_eq!(
            HdrToneMapper::parse("neutral"),
            Some(HdrToneMapper::Neutral)
        );
        assert_eq!(HdrToneMapper::parse("filmic"), Some(HdrToneMapper::Filmic));
        assert_eq!(HdrToneMapper::parse("aces"), Some(HdrToneMapper::Filmic));
        assert_eq!(HdrToneMapper::parse("invalid"), None);
        let prev = TONEMAPPER_REQUEST.load(Ordering::Relaxed);
        ask_tonemapper(HdrToneMapper::Neutral);
        assert_eq!(tonemapper(), HdrToneMapper::Neutral);
        ask_tonemapper(HdrToneMapper::Filmic);
        assert_eq!(tonemapper(), HdrToneMapper::Filmic);
        ask_tonemapper(HdrToneMapper::Game);
        assert_eq!(tonemapper(), HdrToneMapper::Game);
        TONEMAPPER_REQUEST.store(prev, Ordering::Relaxed);
    }

    #[test]
    fn peak_override_clamps_range_and_rejects_non_finite() {
        assert_eq!(parse_peak_override_nits(None), None);
        assert_eq!(parse_peak_override_nits(Some("abc")), None);
        assert_eq!(parse_peak_override_nits(Some("NaN")), None);
        assert_eq!(parse_peak_override_nits(Some("-inf")), None);
        assert_eq!(parse_peak_override_nits(Some("0")), None, "0 means Auto");
        assert_eq!(parse_peak_override_nits(Some("50")), Some(200.0));
        assert_eq!(parse_peak_override_nits(Some(" 1400 ")), Some(1400.0));
        assert_eq!(parse_peak_override_nits(Some("25000")), Some(10_000.0));
    }

    #[test]
    fn resolve_tone_map_rejects_sdr_color_space() {
        let sdr = OutputCapabilities {
            color_space: DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
            min_luminance: 0.01,
            max_luminance: 1000.0,
            max_full_frame_luminance: 600.0,
        };
        assert_eq!(resolve_tone_map_luminance(sdr, None), None);
        // A peak override never forces HDR onto an SDR desktop: safe SDR fallback.
        assert_eq!(resolve_tone_map_luminance(sdr, Some(1000.0)), None);
    }

    #[test]
    fn resolve_tone_map_sanitizes_edid_and_applies_peak_override() {
        let valid = OutputCapabilities {
            color_space: DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
            min_luminance: 0.0005,
            max_luminance: 1050.0,
            max_full_frame_luminance: 450.0,
        };
        assert_eq!(
            resolve_tone_map_luminance(valid, None).map(ToneMapLuminance::to_array),
            Some([0.0005, 1050.0, 450.0])
        );
        // Peak override lower than EDID max_full caps both max and max_full_frame.
        assert_eq!(
            resolve_tone_map_luminance(valid, Some(400.0)).map(ToneMapLuminance::to_array),
            Some([0.0005, 400.0, 400.0])
        );
        // Broken/zero/NaN EDID values fall back cleanly to HDR10 defaults.
        let malformed = OutputCapabilities {
            color_space: DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
            min_luminance: 0.0,
            max_luminance: f32::NAN,
            max_full_frame_luminance: 50.0,
        };
        assert_eq!(
            resolve_tone_map_luminance(malformed, None).map(ToneMapLuminance::to_array),
            Some([0.001, 1000.0, 1000.0])
        );
    }

    #[test]
    fn swap_chain_color_space_requires_both_hdr_and_10bit_surface() {
        assert_eq!(
            select_swap_chain_color_space(true, DXGI_FORMAT_R10G10B10A2_UNORM),
            (DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020, true)
        );
        assert_eq!(
            select_swap_chain_color_space(true, DXGI_FORMAT_R8G8B8A8_UNORM),
            (DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709, false)
        );
        assert_eq!(
            select_swap_chain_color_space(false, DXGI_FORMAT_R10G10B10A2_UNORM),
            (DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709, false)
        );
        assert!(!color_space_present_supported(0));
        assert!(!color_space_present_supported(2));
        assert!(color_space_present_supported(
            DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT.0 as u32
        ));
        assert!(color_space_present_supported(
            (DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT.0 as u32) | 0x2
        ));
    }

    #[test]
    fn hdr10_metadata_describes_bt2020_and_resolved_luminance() {
        let meta = hdr10_metadata(ToneMapLuminance {
            min_nits: 0.0005,
            max_nits: 1050.4,
            max_full_frame_nits: 450.0,
        });
        assert_eq!(meta.RedPrimary, [35_400, 14_600]);
        assert_eq!(meta.GreenPrimary, [8_500, 39_850]);
        assert_eq!(meta.BluePrimary, [6_550, 2_300]);
        assert_eq!(meta.WhitePoint, [15_635, 16_450]);
        assert_eq!(meta.MaxMasteringLuminance, 1050);
        assert_eq!(meta.MinMasteringLuminance, 5);
        assert_eq!(meta.MaxContentLightLevel, 1050);
        assert_eq!(meta.MaxFrameAverageLightLevel, 450);
        let huge = hdr10_metadata(ToneMapLuminance {
            min_nits: 0.001,
            max_nits: 100_000.0,
            max_full_frame_nits: f32::NAN,
        });
        assert_eq!(huge.MaxContentLightLevel, u16::MAX);
        assert_eq!(huge.MaxFrameAverageLightLevel, 0);
    }

    #[test]
    fn settings_requests_override_environment_fallbacks() {
        // The only test that writes the HDR request atomics; restored before exit.
        let before = (
            HDR_REQUEST.load(Ordering::Relaxed),
            PAPER_WHITE_BITS.load(Ordering::Relaxed),
            PEAK_REQUEST_BITS.load(Ordering::Relaxed),
            PEAK_ASKED.load(Ordering::Relaxed),
        );
        ask_enabled(true);
        assert!(hdr_enabled());
        ask_enabled(false);
        assert!(!hdr_enabled());
        ask_paper_white(300.0);
        assert_eq!(paper_white(), 300.0);
        ask_paper_white(10_000.0);
        assert_eq!(paper_white(), 400.0);
        ask_paper_white(f64::NAN);
        assert_eq!(paper_white(), DEFAULT_PAPER_WHITE_NITS);
        ask_peak_nits(Some(1400.0));
        assert_eq!(peak_override(), Some(1400.0));
        ask_peak_nits(Some(0.0));
        assert_eq!(peak_override(), None, "0 = Auto from EDID");
        ask_peak_nits(None);
        assert_eq!(peak_override(), None);
        HDR_REQUEST.store(before.0, Ordering::Relaxed);
        PAPER_WHITE_BITS.store(before.1, Ordering::Relaxed);
        PEAK_REQUEST_BITS.store(before.2, Ordering::Relaxed);
        PEAK_ASKED.store(before.3, Ordering::Relaxed);
    }
}
