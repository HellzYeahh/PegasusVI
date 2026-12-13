//! Clean-room PegasusVI HDR10 display probing and swap-chain color-space control.
//!
//! Opt-in via `PEGASUS_HDR=1`. Probes DXGI outputs via `IDXGIOutput6::GetDesc1`,
//! resolves sanitized tone-mapping luminance bounds for `XDisplayTryEnableHdrMode`,
//! exposes SDR UI paper-white calibration (`PEGASUS_HDR_PAPER_WHITE`) for the
//! plane compositor, and switches 10-bit swap chains between BT.2020/PQ (HDR10)
//! and BT.709/sRGB (SDR).

use std::ffi::OsStr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
    DXGI_COLOR_SPACE_TYPE, DXGI_FORMAT, DXGI_FORMAT_R10G10B10A2_UNORM,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1, IDXGIOutput6, IDXGISwapChain3,
};
use windows::core::Interface;

const DEFAULT_PAPER_WHITE_NITS: f32 = 150.0;
const MIN_PAPER_WHITE_NITS: f32 = 80.0;
const MAX_PAPER_WHITE_NITS: f32 = 500.0;

const FALLBACK_MIN_LUMINANCE_NITS: f32 = 0.001;
const FALLBACK_MAX_LUMINANCE_NITS: f32 = 1_000.0;
const MIN_VALID_PEAK_LUMINANCE_NITS: f32 = 100.0;

const MIN_PEAK_OVERRIDE_NITS: f32 = 200.0;
const MAX_PEAK_OVERRIDE_NITS: f32 = 10_000.0;

static SWAP_CHAIN_HDR_ACTIVE: AtomicBool = AtomicBool::new(false);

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
}

fn parse_enable_switch(raw: Option<&OsStr>) -> bool {
    let Some(token) = raw.and_then(OsStr::to_str).map(str::trim) else {
        return false;
    };
    token == "1" || token.eq_ignore_ascii_case("true") || token.eq_ignore_ascii_case("on")
}

fn parse_paper_white_nits(raw: Option<&str>) -> f32 {
    raw.and_then(|text| text.trim().parse::<f32>().ok())
        .filter(|val| val.is_finite())
        .unwrap_or(DEFAULT_PAPER_WHITE_NITS)
        .clamp(MIN_PAPER_WHITE_NITS, MAX_PAPER_WHITE_NITS)
}

fn parse_peak_override_nits(raw: Option<&str>) -> Option<f32> {
    raw.and_then(|text| text.trim().parse::<f32>().ok())
        .filter(|val| val.is_finite())
        .map(|val| val.clamp(MIN_PEAK_OVERRIDE_NITS, MAX_PEAK_OVERRIDE_NITS))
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

/// Scans hardware DXGI outputs, preferring the first active HDR10 (PQ/BT.2020)
/// monitor and otherwise returning the primary output's descriptor for diagnostics.
fn probe_dxgi_output() -> Option<OutputCapabilities> {
    // SAFETY: Standard read-only DXGI factory/adapter/output enumeration COM calls.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let mut first_seen: Option<OutputCapabilities> = None;

        for adapter_idx in 0u32.. {
            let Ok(adapter) = factory.EnumAdapters1(adapter_idx) else {
                break;
            };
            if let Ok(adapter_desc) = adapter.GetDesc1()
                && (adapter_desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0
            {
                continue;
            }
            for output_idx in 0u32.. {
                let Ok(output) = adapter.EnumOutputs(output_idx) else {
                    break;
                };
                let Ok(output6) = output.cast::<IDXGIOutput6>() else {
                    continue;
                };
                let Ok(desc) = output6.GetDesc1() else {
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
}

/// Returns whether HDR10 presentation was explicitly requested via `PEGASUS_HDR=1`.
pub fn hdr_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| parse_enable_switch(pegasus_core::env::var_os("PEGASUS_HDR").as_deref()))
}

/// Returns whether the active swap chain is currently presenting in HDR10 (PQ/BT.2020).
#[inline]
pub fn hdr_active() -> bool {
    SWAP_CHAIN_HDR_ACTIVE.load(Ordering::Relaxed)
}

/// Returns the calibrated SDR UI paper-white brightness in nits (`PEGASUS_HDR_PAPER_WHITE`,
/// clamped to `80.0..=500.0`, default `150.0`).
pub fn paper_white() -> f32 {
    static PAPER_WHITE: OnceLock<f32> = OnceLock::new();
    *PAPER_WHITE.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_HDR_PAPER_WHITE").ok();
        parse_paper_white_nits(raw.as_deref())
    })
}

/// Queries and caches host HDR10 luminance bounds `[min, max, max_full_frame]` in nits
/// when `PEGASUS_HDR=1` is enabled and a hardware display is currently in Windows HDR mode.
pub fn display_info() -> Option<[f32; 3]> {
    static CACHED_BOUNDS: OnceLock<Option<[f32; 3]>> = OnceLock::new();
    *CACHED_BOUNDS.get_or_init(|| {
        if !hdr_enabled() {
            return None;
        }
        let Some(caps) = probe_dxgi_output() else {
            tracing::warn!("HDR: DXGI output probe returned no display; using SDR");
            return None;
        };
        tracing::info!(
            color_space = caps.color_space.0,
            min_nits = caps.min_luminance,
            max_nits = caps.max_luminance,
            max_full_nits = caps.max_full_frame_luminance,
            "HDR: probed DXGI display output"
        );
        let peak_raw = pegasus_core::env::var("PEGASUS_HDR_MAX_NITS").ok();
        let peak_override = parse_peak_override_nits(peak_raw.as_deref());
        let Some(bounds) = resolve_tone_map_luminance(caps, peak_override) else {
            tracing::warn!(
                color_space = caps.color_space.0,
                "HDR: Windows HDR mode is inactive on display output; using SDR"
            );
            return None;
        };
        Some(bounds.to_array())
    })
}

/// Applies the appropriate DXGI color space to `swap_chain` (HDR10 PQ/BT.2020 when
/// HDR is enabled, the display is in HDR mode, and `format` is 10-bit; sRGB/BT.709 otherwise).
pub(crate) fn apply_swap_chain(swap_chain: &IDXGISwapChain3, format: DXGI_FORMAT) {
    let (target_space, requesting_hdr) =
        select_swap_chain_color_space(display_info().is_some(), format);
    // SAFETY: Caller supplies a live swap chain with valid back buffers.
    let applied = unsafe { swap_chain.SetColorSpace1(target_space) }.is_ok();
    SWAP_CHAIN_HDR_ACTIVE.store(requesting_hdr && applied, Ordering::Relaxed);
    if requesting_hdr {
        if applied {
            tracing::info!("swap chain: HDR10 color space active (G2084/P2020)");
        } else {
            tracing::warn!("swap chain: SetColorSpace1(G2084/P2020) rejected; using SDR");
        }
    }
}

#[cfg(test)]
mod tests {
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
        assert_eq!(parse_paper_white_nits(None), 150.0);
        assert_eq!(parse_paper_white_nits(Some("")), 150.0);
        assert_eq!(parse_paper_white_nits(Some("NaN")), 150.0);
        assert_eq!(parse_paper_white_nits(Some("inf")), 150.0);
        assert_eq!(parse_paper_white_nits(Some("20")), 80.0);
        assert_eq!(parse_paper_white_nits(Some(" 240.5 ")), 240.5);
        assert_eq!(parse_paper_white_nits(Some("999")), 500.0);
    }

    #[test]
    fn peak_override_clamps_range_and_rejects_non_finite() {
        assert_eq!(parse_peak_override_nits(None), None);
        assert_eq!(parse_peak_override_nits(Some("abc")), None);
        assert_eq!(parse_peak_override_nits(Some("NaN")), None);
        assert_eq!(parse_peak_override_nits(Some("-inf")), None);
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
    }
}
