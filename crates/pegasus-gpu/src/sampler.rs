//! Translates Xbox Series (`CreateSamplerX`) 27-dword hardware sampler descriptors
//! into host `D3D12_SAMPLER_DESC` structures, with optional clean-room `16x`
//! anisotropic filtering override (`aniso_16`) and live mip bias (`texture_bias` /
//! Nyquist upscaler auto curve) composing cleanly with `MipLODBiasSecondary` (`raw[12]`).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPARISON_FUNC, D3D12_FILTER, D3D12_SAMPLER_DESC, D3D12_TEXTURE_ADDRESS_MODE,
};

/// Minimum allowed manual mip LOD bias (`-3.0`, sharpest).
pub const MIN_MANUAL_MIP_BIAS: f32 = -3.0;
/// Maximum allowed manual mip LOD bias (`+2.0`, softest).
pub const MAX_MANUAL_MIP_BIAS: f32 = 2.0;

/// Live texture mip LOD bias policy applied in [`console`] sampler translation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TextureBiasMode {
    /// Pure Xbox Series X stock behavior: pass through `raw[11] + raw[12]` untouched.
    Stock,
    /// Nyquist upscaler mip bias curve `log2(render_w / output_w)` clamped to `[-3.0, 0.0]`,
    /// applied on mipmapped color samplers when RAGE left `MipLODBiasSecondary` (`raw[12]`)
    /// at `0.0` (avoids double-biasing if RAGE already populated `raw[12]`).
    AutoNyquist,
    /// Explicit user delta in `[-3.0, +2.0]` composed additively onto `raw[11] + raw[12]`
    /// for mipmapped non-comparison, non-minmax color samplers.
    Manual(f32),
}

const BIAS_TAG_STOCK: u32 = 0;
const BIAS_TAG_AUTO: u32 = 1;
const BIAS_TAG_MANUAL: u32 = 2;

static ANISO_16_ENABLED: AtomicBool = AtomicBool::new(false);
static BIAS_MODE_TAG: AtomicU32 = AtomicU32::new(BIAS_TAG_STOCK);
static BIAS_MANUAL_BITS: AtomicU32 = AtomicU32::new(0);
static UPSCALER_RENDER_W: AtomicU32 = AtomicU32::new(0);
static UPSCALER_OUTPUT_W: AtomicU32 = AtomicU32::new(0);
/// Monotonic counter incremented whenever `aniso_16`, `texture_bias`, or active
/// Nyquist dimensions change so the render thread triggers RAGE's live sampler
/// rebuild (`0x142475F80`) with zero writes while at stock defaults.
static SAMPLER_GENERATION: AtomicU64 = AtomicU64::new(0);

/// Returns whether forced `16x` anisotropic filtering (`aniso_16`) is enabled.
#[inline]
pub fn aniso_16_enabled() -> bool {
    ANISO_16_ENABLED.load(Ordering::Relaxed)
}

/// Enables or disables forced `16x` anisotropic filtering on mipmapped linear/aniso
/// samplers, advancing [`generation`] when changed so live samplers rebuild.
pub fn set_aniso_16(enabled: bool) {
    if ANISO_16_ENABLED.swap(enabled, Ordering::AcqRel) != enabled {
        SAMPLER_GENERATION.fetch_add(1, Ordering::Release);
    }
}

/// Returns the active [`TextureBiasMode`].
#[inline]
pub fn texture_bias_mode() -> TextureBiasMode {
    match BIAS_MODE_TAG.load(Ordering::Acquire) {
        BIAS_TAG_AUTO => TextureBiasMode::AutoNyquist,
        BIAS_TAG_MANUAL => {
            let v = f32::from_bits(BIAS_MANUAL_BITS.load(Ordering::Relaxed));
            TextureBiasMode::Manual(clamp_manual_bias(v))
        }
        _ => TextureBiasMode::Stock,
    }
}

/// Sets the live [`TextureBiasMode`], advancing [`generation`] when changed.
pub fn set_texture_bias(mode: TextureBiasMode) {
    let (new_tag, new_bits) = match mode {
        TextureBiasMode::Stock => (BIAS_TAG_STOCK, 0.0_f32.to_bits()),
        TextureBiasMode::AutoNyquist => (BIAS_TAG_AUTO, 0.0_f32.to_bits()),
        TextureBiasMode::Manual(delta) => (BIAS_TAG_MANUAL, clamp_manual_bias(delta).to_bits()),
    };
    let old_tag = BIAS_MODE_TAG.load(Ordering::Acquire);
    let old_bits = BIAS_MANUAL_BITS.load(Ordering::Relaxed);
    BIAS_MANUAL_BITS.store(new_bits, Ordering::Relaxed);
    BIAS_MODE_TAG.store(new_tag, Ordering::Release);
    if old_tag != new_tag || (new_tag == BIAS_TAG_MANUAL && old_bits != new_bits) {
        SAMPLER_GENERATION.fetch_add(1, Ordering::Release);
    }
}

/// Records the active `(render_w, output_w)` upscaler dimensions for
/// [`TextureBiasMode::AutoNyquist`]. Advances [`generation`] only when dimensions
/// change while `AutoNyquist` is active.
pub fn set_upscaler_dims(render_w: u32, output_w: u32) {
    let prev_r = UPSCALER_RENDER_W.swap(render_w, Ordering::Relaxed);
    let prev_o = UPSCALER_OUTPUT_W.swap(output_w, Ordering::Relaxed);
    if (prev_r != render_w || prev_o != output_w)
        && BIAS_MODE_TAG.load(Ordering::Acquire) == BIAS_TAG_AUTO
    {
        SAMPLER_GENERATION.fetch_add(1, Ordering::Release);
    }
}

/// Monotonic sampler configuration generation read by the render-thread live
/// sampler rebuild hook (`0x142475F80`).
#[inline]
pub fn generation() -> u64 {
    SAMPLER_GENERATION.load(Ordering::Acquire)
}

/// Synchronizes cached upscaler `(render_w, output_w)` dimensions directly from
/// `crate::dlss::last_sizes()`, advancing [`generation`] only when dimensions
/// change while [`TextureBiasMode::AutoNyquist`] is active.
pub fn sync_upscaler_dims_from_dlss() {
    let [render_w, _, output_w, _] = crate::dlss::last_sizes();
    if render_w > 0 && output_w > 0 {
        set_upscaler_dims(render_w, output_w);
    }
}

/// Returns the active live mip bias delta (in EV) for UI status reporting and
/// Nyquist sampling (`0.0` at Stock).
pub fn effective_mip_bias() -> f32 {
    match texture_bias_mode() {
        TextureBiasMode::Stock => 0.0,
        TextureBiasMode::Manual(delta) => delta,
        TextureBiasMode::AutoNyquist => {
            let rw = UPSCALER_RENDER_W.load(Ordering::Relaxed);
            let ow = UPSCALER_OUTPUT_W.load(Ordering::Relaxed);
            if rw > 0 && ow > 0 {
                return nyquist_mip_bias(rw, ow);
            }
            let [dlss_rw, _, dlss_ow, _] = crate::dlss::last_sizes();
            if dlss_rw > 0 && dlss_ow > 0 {
                return nyquist_mip_bias(dlss_rw, dlss_ow);
            }
            if crate::dlss::on() {
                let scale = crate::dlss::active_scale();
                if scale.is_finite() && scale > 0.0 && scale < 1.0 {
                    return scale.log2().clamp(MIN_MANUAL_MIP_BIAS, 0.0);
                }
            }
            0.0
        }
    }
}

/// Clamps a user manual mip LOD bias to `[-3.0, +2.0]`, sanitizing non-finite inputs to `0.0`.
#[inline]
pub fn clamp_manual_bias(delta: f32) -> f32 {
    if delta.is_finite() {
        delta.clamp(MIN_MANUAL_MIP_BIAS, MAX_MANUAL_MIP_BIAS)
    } else {
        0.0
    }
}

/// Computes the Nyquist upscaler mip LOD bias `log2(render_w / output_w)` clamped to
/// `[-3.0, 0.0]`. Returns `0.0` at native resolution (`render_w >= output_w`) or when
/// either dimension is zero.
#[inline]
pub fn nyquist_mip_bias(render_w: u32, output_w: u32) -> f32 {
    if render_w == 0 || output_w == 0 || render_w >= output_w {
        return 0.0;
    }
    let ratio = f64::from(render_w) / f64::from(output_w);
    (ratio.log2() as f32).clamp(MIN_MANUAL_MIP_BIAS, 0.0)
}

/// Unpacked fields from a console 27-word `CreateSamplerX` descriptor block
/// (`D3D12XBOX_SAMPLER_DESC`).
#[derive(Debug, Clone, Copy, PartialEq)]
struct ConsoleSampler {
    mag_filter: u32,
    min_filter: u32,
    mip_filter: u32,
    filter_mode: u32,
    address_uvw: [u32; 3],
    max_aniso: u32,
    comparison: u32,
    lod_min: f32,
    lod_max: f32,
    lod_bias: f32,
    /// `D3D12XBOX_SAMPLER_DESC::MipLODBiasSecondary` (`+0x30`, `raw[12]`).
    /// RAGE writes its upscaler/global texture mip bias (`0x1475B3120`, computed by
    /// `0x1428F19D0` as `log2(render_w / display_w) - 1.0`, e.g. `-1.585` at DLSS Quality)
    /// exclusively into this secondary bias slot at `0x1412B979F` while leaving `raw[11]`
    /// (`MipLODBias`) at `0.0`.
    lod_bias_secondary: f32,
    border_rgba: [f32; 4],
}

impl ConsoleSampler {
    fn from_words(raw: &[u32; 27]) -> Self {
        let as_f32 = |idx: usize| f32::from_bits(raw[idx]);
        Self {
            mag_filter: raw[1],
            min_filter: raw[2],
            mip_filter: raw[3],
            filter_mode: raw[5],
            address_uvw: [raw[6], raw[7], raw[8]],
            lod_min: as_f32(9),
            lod_max: as_f32(10),
            lod_bias: as_f32(11),
            lod_bias_secondary: as_f32(12),
            max_aniso: raw[13],
            comparison: raw[16],
            border_rgba: [as_f32(17), as_f32(18), as_f32(19), as_f32(20)],
        }
    }

    #[inline]
    fn active_compare(&self) -> bool {
        // Comparison functions 2..=7 map to LESS through GREATER_EQUAL in D3D12;
        // 0 (none), 1 (never), and 8 (always) behave as standard filtering.
        (2u32..=7u32).contains(&self.comparison)
    }

    /// Eligible for PC color-texture overrides (`aniso_16` / `texture_bias`):
    /// standard reduction (`filter_mode == 0`), non-comparison, mipmapped (`mip_filter != 0`),
    /// and non-point (`mag_filter != 0 || min_filter != 0`). Preserves point, shadow
    /// comparison, min/max Hi-Z, and single-mip LUT/UI samplers untouched.
    #[inline]
    fn eligible_for_color_mip_override(&self) -> bool {
        self.filter_mode == 0
            && !self.active_compare()
            && self.mip_filter != 0
            && (self.mag_filter != 0 || self.min_filter != 0)
    }

    fn effective_lod_bias(&self, bias_mode: TextureBiasMode, render_w: u32, output_w: u32) -> f32 {
        let primary = if self.lod_bias.is_finite() {
            self.lod_bias
        } else {
            0.0
        };
        let secondary = if self.lod_bias_secondary.is_finite() {
            self.lod_bias_secondary
        } else {
            0.0
        };
        let stock = primary + secondary;
        if !self.eligible_for_color_mip_override() {
            return stock.clamp(-16.0, 15.99);
        }
        let adjusted = match bias_mode {
            TextureBiasMode::Stock => stock,
            TextureBiasMode::AutoNyquist => {
                // Avoid double-biasing when RAGE already populated `MipLODBiasSecondary`;
                // supply the exact Nyquist curve when `raw[12]` is 0.0 (e.g. external upscaler).
                if secondary.abs() > 1e-4 {
                    stock
                } else {
                    primary + nyquist_mip_bias(render_w, output_w)
                }
            }
            TextureBiasMode::Manual(delta) => stock + clamp_manual_bias(delta),
        };
        adjusted.clamp(-16.0, 15.99)
    }

    fn uses_anisotropy(&self, force_aniso_16: bool) -> bool {
        self.mag_filter >= 2
            || self.min_filter >= 2
            || (force_aniso_16 && self.eligible_for_color_mip_override())
    }

    fn encoded_filter(&self, force_aniso_16: bool) -> D3D12_FILTER {
        let reduction_bits = match self.filter_mode {
            1 => 2u32,
            2 => 3u32,
            _ => u32::from(self.active_compare()),
        };
        let filter_bits = if self.uses_anisotropy(force_aniso_16) {
            0x55u32
        } else {
            let min_lin = u32::from(matches!(self.min_filter, 1 | 3));
            let mag_lin = u32::from(matches!(self.mag_filter, 1 | 3));
            let mip_lin = u32::from(self.mip_filter == 2);
            (min_lin << 4) | (mag_lin << 2) | mip_lin
        };
        D3D12_FILTER(((reduction_bits << 7) | filter_bits) as i32)
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_d3d12_with(
        &self,
        force_aniso_16: bool,
        bias_mode: TextureBiasMode,
        render_w: u32,
        output_w: u32,
    ) -> D3D12_SAMPLER_DESC {
        let promote_aniso = force_aniso_16 && self.eligible_for_color_mip_override();
        let aniso_clamped = if promote_aniso {
            16
        } else if self.uses_anisotropy(false) {
            self.max_aniso.clamp(1, 16)
        } else {
            1
        };
        // Console disables mip sampling when mip_filter == 0 by clamping max LOD to min LOD.
        let effective_max_lod = if self.mip_filter == 0 {
            self.lod_min
        } else {
            self.lod_max
        };
        D3D12_SAMPLER_DESC {
            Filter: self.encoded_filter(force_aniso_16),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(self.address_uvw[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(self.address_uvw[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(self.address_uvw[2] as i32),
            MipLODBias: self.effective_lod_bias(bias_mode, render_w, output_w),
            MaxAnisotropy: aniso_clamped,
            ComparisonFunc: D3D12_COMPARISON_FUNC(self.comparison.max(1) as i32),
            BorderColor: self.border_rgba,
            MinLOD: self.lod_min,
            MaxLOD: effective_max_lod,
        }
    }
}

/// Converts a 27-dword Xbox Series `CreateSamplerX` descriptor into a host `D3D12_SAMPLER_DESC`,
/// applying active opt-in `aniso_16` and `texture_bias` policies while keeping stock defaults 1:1.
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    let mut rw = UPSCALER_RENDER_W.load(Ordering::Relaxed);
    let mut ow = UPSCALER_OUTPUT_W.load(Ordering::Relaxed);
    if rw == 0 || ow == 0 {
        let [dlss_rw, _, dlss_ow, _] = crate::dlss::last_sizes();
        if dlss_rw > 0 && dlss_ow > 0 {
            rw = dlss_rw;
            ow = dlss_ow;
        }
    }
    ConsoleSampler::from_words(words).to_d3d12_with(
        aniso_16_enabled(),
        texture_bias_mode(),
        rw,
        ow,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn translate(
        words: &[u32; 27],
        aniso_16: bool,
        bias: TextureBiasMode,
        rw: u32,
        ow: u32,
    ) -> D3D12_SAMPLER_DESC {
        ConsoleSampler::from_words(words).to_d3d12_with(aniso_16, bias, rw, ow)
    }

    #[test]
    fn decodes_anisotropic_comparison_and_no_mip_clamping() {
        let mut words = [0u32; 27];
        words[1] = 3; // aniso bilinear mag
        words[2] = 3; // aniso bilinear min
        words[3] = 0; // no mip -> clamp MaxLOD to MinLOD
        words[6] = 3; // clamp
        words[7] = 1; // wrap
        words[8] = 4; // border
        words[9] = 1.5f32.to_bits();
        words[10] = 12.0f32.to_bits();
        words[11] = (-0.5f32).to_bits();
        words[13] = 32; // clamped to 16
        words[16] = 4; // LESS_EQUAL -> comparison reduction
        words[17] = 1.0f32.to_bits();

        let d = translate(&words, false, TextureBiasMode::Stock, 0, 0);
        assert_eq!(d.Filter.0, ((1 << 7) | 0x55));
        assert_eq!(d.MaxAnisotropy, 16);
        assert_eq!(d.MinLOD, 1.5);
        assert_eq!(d.MaxLOD, 1.5);
        assert_eq!(d.MipLODBias, -0.5);
        assert_eq!(d.ComparisonFunc.0, 4);
        assert_eq!(d.BorderColor, [1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn combines_secondary_mip_lod_bias_from_word_12() {
        let mut words = [0u32; 27];
        words[1] = 3;
        words[2] = 3;
        words[3] = 2; // linear mip
        words[10] = 15.0f32.to_bits();
        words[11] = 0.0f32.to_bits();
        words[12] = (-1.585f32).to_bits();
        words[13] = 16;

        let d = translate(&words, false, TextureBiasMode::Stock, 0, 0);
        assert!((d.MipLODBias - (-1.585)).abs() < 1e-6);

        words[11] = (-0.5f32).to_bits();
        words[12] = (-1.0f32).to_bits();
        assert!(
            (translate(&words, false, TextureBiasMode::Stock, 0, 0).MipLODBias - (-1.5)).abs()
                < 1e-6
        );

        words[11] = (-12.0f32).to_bits();
        words[12] = (-8.0f32).to_bits();
        assert_eq!(
            translate(&words, false, TextureBiasMode::Stock, 0, 0).MipLODBias,
            -16.0
        );

        words[11] = 12.0f32.to_bits();
        words[12] = 8.0f32.to_bits();
        assert_eq!(
            translate(&words, false, TextureBiasMode::Stock, 0, 0).MipLODBias,
            15.99
        );

        words[11] = f32::NAN.to_bits();
        words[12] = (-0.75f32).to_bits();
        assert!(
            (translate(&words, false, TextureBiasMode::Stock, 0, 0).MipLODBias - (-0.75)).abs()
                < 1e-6
        );
        words[11] = 0.0f32.to_bits();
        words[12] = f32::INFINITY.to_bits();
        assert_eq!(
            translate(&words, false, TextureBiasMode::Stock, 0, 0).MipLODBias,
            0.0
        );
    }

    #[test]
    fn aniso_16_promotes_linear_and_low_aniso_but_preserves_point_compare_minmax_and_nomip() {
        // 1) Mipmapped trilinear sampler -> promoted to ANISOTROPIC 16x.
        let mut trilinear = [0u32; 27];
        trilinear[1] = 1; // linear mag
        trilinear[2] = 1; // linear min
        trilinear[3] = 2; // linear mip
        trilinear[10] = 14.0f32.to_bits();
        trilinear[13] = 1;
        let d_stock = translate(&trilinear, false, TextureBiasMode::Stock, 0, 0);
        assert_eq!(d_stock.Filter.0, 0x15);
        assert_eq!(d_stock.MaxAnisotropy, 1);
        let d_a16 = translate(&trilinear, true, TextureBiasMode::Stock, 0, 0);
        assert_eq!(d_a16.Filter.0, 0x55);
        assert_eq!(d_a16.MaxAnisotropy, 16);

        // 2) Mipmapped 4x anisotropic sampler -> upgraded to 16x.
        let mut aniso4 = trilinear;
        aniso4[1] = 3;
        aniso4[2] = 3;
        aniso4[13] = 4;
        assert_eq!(
            translate(&aniso4, true, TextureBiasMode::Stock, 0, 0).MaxAnisotropy,
            16
        );

        // 3) Point sampler (mag=0, min=0) -> NEVER promoted!
        let mut point = [0u32; 27];
        point[3] = 1; // point mip
        let d_pt = translate(&point, true, TextureBiasMode::Manual(-1.5), 1706, 2560);
        assert_eq!(d_pt.Filter.0, 0x00);
        assert_eq!(d_pt.MaxAnisotropy, 1);
        assert_eq!(d_pt.MipLODBias, 0.0);

        // 4) Comparison shadow sampler (comparison=4 LESS_EQUAL) -> NEVER promoted or biased!
        let mut cmp = trilinear;
        cmp[16] = 4;
        let d_cmp = translate(&cmp, true, TextureBiasMode::Manual(-2.0), 1706, 2560);
        assert_eq!(d_cmp.Filter.0, (1 << 7) | 0x15);
        assert_eq!(d_cmp.MaxAnisotropy, 1);
        assert_eq!(d_cmp.MipLODBias, 0.0);

        // 5) Min/Max reduction sampler (filter_mode=1 MIN) -> NEVER promoted or biased!
        let mut minmax = trilinear;
        minmax[5] = 1;
        let d_mm = translate(&minmax, true, TextureBiasMode::Manual(-2.0), 1706, 2560);
        assert_eq!(d_mm.Filter.0, (2 << 7) | 0x15);
        assert_eq!(d_mm.MaxAnisotropy, 1);
        assert_eq!(d_mm.MipLODBias, 0.0);

        // 6) Non-mipmapped sampler (mip_filter=0) -> NEVER promoted or biased!
        let mut nomip = trilinear;
        nomip[3] = 0;
        let d_nm = translate(&nomip, true, TextureBiasMode::Manual(-1.0), 1706, 2560);
        assert_eq!(d_nm.Filter.0, 0x14);
        assert_eq!(d_nm.MaxAnisotropy, 1);
        assert_eq!(d_nm.MipLODBias, 0.0);
    }

    #[test]
    fn nyquist_and_manual_mip_bias_compose_cleanly_with_secondary_bias() {
        assert_eq!(nyquist_mip_bias(2560, 2560), 0.0);
        assert_eq!(nyquist_mip_bias(0, 2560), 0.0);
        // DLSS Quality 66.7%: log2(1707/2560) ~= -0.5846
        let q = nyquist_mip_bias(1707, 2560);
        assert!((q - (-0.584_6)).abs() < 0.002, "q={q}");
        // Performance 50%: log2(1280/2560) = -1.0
        assert!((nyquist_mip_bias(1280, 2560) - (-1.0)).abs() < 1e-6);
        // Extreme ratio clamps at -3.0
        assert_eq!(nyquist_mip_bias(160, 2560), -3.0);

        let mut color = [0u32; 27];
        color[1] = 3;
        color[2] = 3;
        color[3] = 2;
        color[10] = 15.0f32.to_bits();
        color[13] = 8;

        // AutoNyquist supplies Nyquist bias when raw[12] (MipLODBiasSecondary) == 0.0.
        let d_auto = translate(&color, false, TextureBiasMode::AutoNyquist, 1280, 2560);
        assert!((d_auto.MipLODBias - (-1.0)).abs() < 1e-6);

        // AutoNyquist avoids double-biasing when RAGE already wrote raw[12].
        color[12] = (-1.585f32).to_bits();
        let d_auto_sec = translate(&color, false, TextureBiasMode::AutoNyquist, 1707, 2560);
        assert!((d_auto_sec.MipLODBias - (-1.585)).abs() < 1e-6);

        // Manual delta composes cleanly with raw[12] and clamps delta to [-3.0, +2.0].
        let d_man = translate(&color, false, TextureBiasMode::Manual(-0.5), 1707, 2560);
        assert!((d_man.MipLODBias - (-2.085)).abs() < 1e-5);
        let d_clamped = translate(&color, false, TextureBiasMode::Manual(-9.0), 1707, 2560);
        assert!((d_clamped.MipLODBias - (-4.585)).abs() < 1e-5);
    }
}
