//! Vendor-agnostic Ray Reconstruction 2.0 guide abstraction, translucency
//! (glass & water) hit-distance capture, and pre-denoiser energy/firefly policy.
//!
//! Designed around [`DenoiserGuideSet`] so NVIDIA DLSS Ray Reconstruction
//! (`nvngx_dlssd.dll`) and future AMD FSR Ray Regeneration
//! (`amd_fidelityfx_denoiser_dx12.dll`) consume the exact same extracted G-buffer,
//! specular hit-distance, 4-TLAS object-space specular MV, translucency, and
//! firefly-suppression guide textures.
//!
//! Pure Xbox Series X Default & Non-RR Invariant:
//! - Strictly a **NO-OP** when Ray Reconstruction is off (`rr::following() == false`).
//! - Defaults to active when both Ray Reconstruction and Raw Reflections are active,
//!   with instant `PEGASUS_RR2_GUIDES=0` kill switch for A/B comparison against v3.4.2.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Dxgi::Common as dxgi;

use crate::resource;

/// Vendor-agnostic denoiser backend target consuming [`DenoiserGuideSet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenoiserBackendKind {
    /// NVIDIA NGX DLSS Ray Reconstruction (`nvngx_dlssd.dll`).
    NgxDlssRr,
    /// AMD FidelityFX FSR Ray Regeneration (`amd_fidelityfx_denoiser_dx12.dll`).
    FidelityFxRayRegen,
}

/// Bitmask describing which optional guide channels are populated on a frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DenoiserGuideFlags(u32);

impl DenoiserGuideFlags {
    pub const NONE: Self = Self(0);
    pub const SPECULAR_HIT_DISTANCE: Self = Self(1 << 0);
    pub const SPECULAR_MOTION_VECTORS: Self = Self(1 << 1);
    pub const OBJECT_SPACE_SPECULAR_MVS: Self = Self(1 << 2);
    pub const TRANSLUCENCY_GLASS_WATER: Self = Self(1 << 3);
    pub const ENERGY_NORM_FIREFLY_MASK: Self = Self(1 << 4);
    pub const RAW_PRE_DENOISER_RADIANCE: Self = Self(1 << 5);

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Vendor-agnostic denoiser guide texture bundle produced once per frame by
/// `crate::rr::record_guide_pass`.
///
/// Consumed directly by NVIDIA DLSS-RR (`crate::dlss`) today and architected
/// so AMD FSR Ray Regeneration (`amd_fidelityfx_denoiser_dx12.dll`) binds the
/// exact same resources via [`DenoiserGuideSet::to_ffx_ray_regen_descriptor`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct DenoiserGuideSet {
    pub(crate) diffuse: *mut c_void,
    pub(crate) specular: *mut c_void,
    pub(crate) normals: *mut c_void,
    pub(crate) specular_hit_distance: Option<*mut c_void>,
    pub(crate) specular_motion_vectors: Option<*mut c_void>,
    pub(crate) raw_specular_radiance: Option<*mut c_void>,
    pub(crate) translucency_guide: Option<*mut c_void>,
    pub(crate) firefly_mask: Option<*mut c_void>,
    pub(crate) world_to_view: [f32; 16],
    pub(crate) view_to_clip: [f32; 16],
    pub(crate) aspect: f32,
    pub(crate) render_dims: [u32; 2],
    pub(crate) flags: DenoiserGuideFlags,
}

/// Future-proof resource binding layout for AMD FSR Ray Regeneration
/// (`amd_fidelityfx_denoiser_dx12.dll`).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FidelityFxRayRegenDescriptor {
    pub(crate) diffuse_albedo: *mut c_void,
    pub(crate) specular_albedo: *mut c_void,
    pub(crate) normals_and_roughness: *mut c_void,
    pub(crate) specular_hit_distance: *mut c_void,
    pub(crate) specular_motion_vectors: *mut c_void,
    pub(crate) raw_specular_radiance: *mut c_void,
    pub(crate) translucency_surface_guide: *mut c_void,
    pub(crate) firefly_attenuation_mask: *mut c_void,
    pub(crate) render_dims: [u32; 2],
    pub(crate) world_to_view: [f32; 16],
    pub(crate) view_to_clip: [f32; 16],
    pub(crate) flags: DenoiserGuideFlags,
}

impl DenoiserGuideSet {
    /// Returns the vendor-neutral AMD FidelityFX Ray Regeneration binding view
    /// over this frame's extracted guide textures.
    #[allow(dead_code)]
    pub(crate) fn to_ffx_ray_regen_descriptor(self) -> FidelityFxRayRegenDescriptor {
        FidelityFxRayRegenDescriptor {
            diffuse_albedo: self.diffuse,
            specular_albedo: self.specular,
            normals_and_roughness: self.normals,
            specular_hit_distance: self.specular_hit_distance.unwrap_or(std::ptr::null_mut()),
            specular_motion_vectors: self.specular_motion_vectors.unwrap_or(std::ptr::null_mut()),
            raw_specular_radiance: self.raw_specular_radiance.unwrap_or(std::ptr::null_mut()),
            translucency_surface_guide: self.translucency_guide.unwrap_or(std::ptr::null_mut()),
            firefly_attenuation_mask: self.firefly_mask.unwrap_or(std::ptr::null_mut()),
            render_dims: self.render_dims,
            world_to_view: self.world_to_view,
            view_to_clip: self.view_to_clip,
            flags: self.flags,
        }
    }

    /// Returns which optional guide features are populated for `backend`.
    #[allow(dead_code)]
    pub(crate) const fn supports_backend(&self, backend: DenoiserBackendKind) -> bool {
        match backend {
            DenoiserBackendKind::NgxDlssRr | DenoiserBackendKind::FidelityFxRayRegen => {
                !self.diffuse.is_null() && !self.specular.is_null() && !self.normals.is_null()
            }
        }
    }
}

/// Environment switch for the clean-room RR 2.0 Guide Suite (`PEGASUS_RR2_GUIDES`).
pub const RR2_GUIDES_ENV: &str = "PEGASUS_RR2_GUIDES";

/// Tuned pre-denoiser firefly suppression and specular energy normalization parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Rr2GuideTuning {
    /// Center luminance must exceed `max_neighbor * firefly_ratio` to be treated
    /// as an isolated 1-SPP spark (preserving multi-pixel specular highlights).
    pub(crate) firefly_ratio: f32,
    /// Minimum center luminance floor before spark suppression engages.
    pub(crate) firefly_floor: f32,
    /// Lower clamp on pre-denoiser specular energy normalization gain.
    pub(crate) energy_min_gain: f32,
    /// Upper clamp on pre-denoiser specular energy normalization gain.
    pub(crate) energy_max_gain: f32,
}

impl Default for Rr2GuideTuning {
    fn default() -> Self {
        Self {
            firefly_ratio: 4.5,
            firefly_floor: 1.5,
            energy_min_gain: 0.78,
            energy_max_gain: 1.30,
        }
    }
}

/// Offline-compiled Windows Kits DXC (`-T cs_6_6 -E cs_main -HV 2021 -O3`) dual-heap DXIL blobs.
pub(crate) const RR2_GUIDES_CS66_1M: &[u8] = include_bytes!("rr2_guides_cs66_1m.dxil");
pub(crate) const RR2_GUIDES_CS66_2M: &[u8] = include_bytes!("rr2_guides_cs66_2m.dxil");

static RR2_GUIDES_REQUESTED: AtomicBool = AtomicBool::new(true);
static RR2_PASS_COUNT: AtomicU64 = AtomicU64::new(0);
static RR2_TRANSLUCENCY_HIT_COUNT: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rr2EnvOverride {
    /// Follow default policy: active when RR + Raw Reflections are active.
    Auto,
    /// Explicit kill switch (`PEGASUS_RR2_GUIDES=0|off|false|no`).
    ForceOff,
    /// Force active whenever RR is tracking (`PEGASUS_RR2_GUIDES=force`).
    ForceOnWithRr,
}

pub(crate) fn parse_rr2_guides_env(raw: &str) -> Rr2EnvOverride {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Rr2EnvOverride::ForceOff,
        "force" => Rr2EnvOverride::ForceOnWithRr,
        _ => Rr2EnvOverride::Auto,
    }
}

fn env_override() -> Rr2EnvOverride {
    static OVERRIDE: OnceLock<Rr2EnvOverride> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        pegasus_core::env::var(RR2_GUIDES_ENV)
            .ok()
            .map_or(Rr2EnvOverride::Auto, |raw| parse_rr2_guides_env(&raw))
    })
}

/// Pure policy resolver so unit tests deterministically verify Series X default,
/// non-RR no-op, Raw Reflections coupling, and `PEGASUS_RR2_GUIDES=0` kill switch.
#[inline]
pub(crate) const fn resolve_rr2_guides_active(
    rr_following: bool,
    raw_refl_active: bool,
    user_requested: bool,
    env: Rr2EnvOverride,
) -> bool {
    if !rr_following {
        return false;
    }
    match env {
        Rr2EnvOverride::ForceOff => false,
        Rr2EnvOverride::ForceOnWithRr => true,
        Rr2EnvOverride::Auto => raw_refl_active && user_requested,
    }
}

/// Enables or disables the RR 2.0 Guide Suite at runtime when RR + Raw Reflections are active.
pub fn set_rr2_guides(enabled: bool) {
    RR2_GUIDES_REQUESTED.store(enabled, Ordering::Release);
    if !enabled {
        forget_translucency_caches();
        super::object_mvs::reset();
    }
}

/// Returns whether the RR 2.0 Guide Suite is requested by settings / env.
#[inline]
pub fn rr2_guides_requested() -> bool {
    match env_override() {
        Rr2EnvOverride::ForceOff => false,
        Rr2EnvOverride::ForceOnWithRr => true,
        Rr2EnvOverride::Auto => RR2_GUIDES_REQUESTED.load(Ordering::Acquire),
    }
}

/// Returns `true` ONLY when DLSS Ray Reconstruction is actively tracking AND
/// RR 2.0 guides are enabled (defaulting ON with Raw Reflections; instant `=0` kill switch).
#[inline]
pub fn rr2_guides_active() -> bool {
    resolve_rr2_guides_active(
        super::following(),
        super::raw_refl::raw_reflections_active(),
        RR2_GUIDES_REQUESTED.load(Ordering::Acquire),
        env_override(),
    )
}

/// Human-readable status text for settings/diagnostics inspection.
pub fn rr2_guides_status() -> String {
    if env_override() == Rr2EnvOverride::ForceOff {
        return String::from("Disabled by PEGASUS_RR2_GUIDES=0");
    }
    if !RR2_GUIDES_REQUESTED.load(Ordering::Acquire)
        && env_override() != Rr2EnvOverride::ForceOnWithRr
    {
        return String::from("Off (v3.4.2 baseline guides)");
    }
    if !super::following() {
        return String::from("Armed (inactive while Ray Reconstruction is Off)");
    }
    if !rr2_guides_active() {
        return String::from("Armed (waiting for Raw Reflections)");
    }
    let passes = RR2_PASS_COUNT.load(Ordering::Relaxed);
    let moving = super::object_mvs::last_moving_count();
    let trans = RR2_TRANSLUCENCY_HIT_COUNT.load(Ordering::Relaxed);
    format!("Active (RR 2.0 guides: {passes} passes, {moving} moving objs, {trans} glass/water)")
}

pub(crate) fn note_rr2_pass_recorded(used_translucency: bool) {
    RR2_PASS_COUNT.fetch_add(1, Ordering::Relaxed);
    if used_translucency {
        RR2_TRANSLUCENCY_HIT_COUNT.fetch_add(1, Ordering::Relaxed);
    }
}

pub fn rr2_guide_passes() -> u64 {
    RR2_PASS_COUNT.load(Ordering::Relaxed)
}

/// Secondary translucency reflection class observed from `RaytraceVBuffer_*` user-data `u6`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TranslucencyKind {
    /// `u6 == 1`: Alpha / windshield / skyscraper glazing.
    AlphaGlass = 1,
    /// `u6 == 2`: Ocean / pool / puddle water surface.
    Water = 2,
}

impl TranslucencyKind {
    #[inline]
    pub(crate) const fn from_raytrace_kind(kind: Option<u32>) -> Option<Self> {
        match kind {
            Some(1) => Some(Self::AlphaGlass),
            Some(2) => Some(Self::Water),
            _ => None,
        }
    }

    #[inline]
    pub(crate) const fn rr2_flag_bit(self) -> u32 {
        match self {
            Self::AlphaGlass => 1 << 1,
            Self::Water => 1 << 2,
        }
    }
}

#[derive(Clone)]
pub(crate) struct CapturedTranslucencyHit {
    pub(crate) kind: TranslucencyKind,
    pub(crate) guest_ptr: usize,
    pub(crate) surface: Arc<resource::HostTexture>,
    pub(crate) dims: [u32; 2],
    pub(crate) srv_format: dxgi::DXGI_FORMAT,
    pub(crate) seen_frame: u64,
}

#[derive(Default)]
struct TranslucencyCache {
    alpha_glass: Option<CapturedTranslucencyHit>,
    water: Option<CapturedTranslucencyHit>,
}

static TRANSLUCENCY_CACHE: Mutex<TranslucencyCache> = Mutex::new(TranslucencyCache {
    alpha_glass: None,
    water: None,
});

/// Clears cached Alpha/Glass and Water hit-distance surfaces.
pub(crate) fn forget_translucency_caches() {
    let mut cache = TRANSLUCENCY_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    *cache = TranslucencyCache::default();
}

/// Records an Alpha/Glass (`u6 == 1`) or Water (`u6 == 2`) `RaytraceVBuffer_*`
/// hit-distance texture into its dedicated secondary slot without ever touching
/// the Opaque hit-distance slot.
pub(crate) fn note_translucency_hit_distance(
    kind: TranslucencyKind,
    guest_ptr: usize,
    surface: Arc<resource::HostTexture>,
    dims: [u32; 2],
    srv_format: dxgi::DXGI_FORMAT,
    cur_frame: u64,
) {
    if !rr2_guides_active() {
        return;
    }
    let entry = CapturedTranslucencyHit {
        kind,
        guest_ptr,
        surface,
        dims,
        srv_format,
        seen_frame: cur_frame,
    };
    let mut cache = TRANSLUCENCY_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    match kind {
        TranslucencyKind::AlphaGlass => cache.alpha_glass = Some(entry),
        TranslucencyKind::Water => cache.water = Some(entry),
    }
}

/// Returns the freshest Alpha/Glass or Water hit-distance surface (preferring
/// Alpha/Glass windshields/glazing when both are captured on the same frame).
/// Returns `None` when shared alias pools are active to avoid aliased resource hazards.
pub(crate) fn find_fresh_translucency_hit(cur_frame: u64) -> Option<CapturedTranslucencyHit> {
    if !rr2_guides_active() || crate::cardmem::pool_is_shared() {
        return None;
    }
    let cache = TRANSLUCENCY_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    let alpha = cache
        .alpha_glass
        .as_ref()
        .filter(|e| super::is_hit_distance_fresh(e.seen_frame, cur_frame));
    let water = cache
        .water
        .as_ref()
        .filter(|e| super::is_hit_distance_fresh(e.seen_frame, cur_frame));
    match (alpha, water) {
        (Some(a), Some(w)) => {
            if a.seen_frame >= w.seen_frame {
                Some(a.clone())
            } else {
                Some(w.clone())
            }
        }
        (Some(a), None) => Some(a.clone()),
        (None, Some(w)) => Some(w.clone()),
        (None, None) => None,
    }
}

/// Pure CPU reference of the 3x3 single-pixel firefly/spark suppressor used in
/// `rr2_guides_cs66.hlsl`, verified by unit tests against multi-pixel highlights
/// and isolated 1-SPP firefly spikes.
#[cfg(test)]
pub(crate) fn suppress_firefly_reference(
    center: [f32; 3],
    neighbors: &[[f32; 3]; 8],
    tuning: Rr2GuideTuning,
) -> ([f32; 3], f32) {
    let luma = |rgb: [f32; 3]| (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).max(0.0);
    let yc = luma(center);
    if !yc.is_finite() || yc <= tuning.firefly_floor {
        return (center, 0.0);
    }
    let mut max1 = 0.0f32;
    let mut max2 = 0.0f32;
    let mut sum = 0.0f32;
    for &n in neighbors {
        let yn = luma(n);
        sum += yn;
        if yn >= max1 {
            max2 = max1;
            max1 = yn;
        } else if yn > max2 {
            max2 = yn;
        }
    }
    let mean = sum * 0.125;
    let isolated_peak = yc > (max1 * tuning.firefly_ratio).max(tuning.firefly_floor)
        && yc > max2 * (tuning.firefly_ratio * 1.25);
    if !isolated_peak {
        return (center, 0.0);
    }
    let soft_cap = (max1 * 1.5).max(mean * 3.0 + 0.25).min(yc);
    let scale = (soft_cap / yc.max(1e-6)).clamp(0.0, 1.0);
    let spark_weight = (1.0 - scale).clamp(0.0, 1.0);
    (
        [center[0] * scale, center[1] * scale, center[2] * scale],
        spark_weight,
    )
}

/// Pure CPU reference of the pre-denoiser specular energy normalizer in
/// `rr2_guides_cs66.hlsl`: gently compensates grazing/rough 1-SPP energy drop
/// while bounding gain strictly inside `[energy_min_gain, energy_max_gain]`.
#[cfg(test)]
pub(crate) fn compute_energy_gain_reference(
    rough: f32,
    ndotv: f32,
    valid_neighbor_ratio: f32,
    tuning: Rr2GuideTuning,
) -> f32 {
    let rough_c = rough.clamp(0.0, 1.0);
    let ndotv_c = ndotv.clamp(0.0, 1.0);
    let grazing = (1.0 - ndotv_c).powi(2);
    // Rough grazing surfaces lose disproportionate 1-SPP lobe energy when spatial
    // pre-filtering is bypassed; mirror surfaces stay at unity (1.0).
    let lobe_comp = 1.0 + 0.22 * rough_c * (0.4 + 0.6 * grazing);
    let coverage_comp = 1.0 + 0.12 * (1.0 - valid_neighbor_ratio.clamp(0.0, 1.0)) * rough_c;
    (lobe_comp * coverage_comp).clamp(tuning.energy_min_gain, tuning.energy_max_gain)
}

/// Convenience helper for D3D12 resource format checking across RR2 extra surfaces.
pub(crate) const RR2_EXTRA_TARGET_FORMATS: [dxgi::DXGI_FORMAT; 2] = [
    dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT, // u6: translucency guide (oct normal, rough, signed hit_d)
    dxgi::DXGI_FORMAT_R16G16_FLOAT,       // u7: firefly suppression weight + energy gain
];

/// Validates that all RR2 guide surface descriptors use standard UAV-capable formats.
pub(crate) fn all_rr2_formats_supported(device: &d3d12::ID3D12Device) -> bool {
    RR2_EXTRA_TARGET_FORMATS
        .into_iter()
        .all(|fmt| super::supports_typed_uav_store(device, fmt))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rr2_guides_policy_preserves_series_x_default_and_kill_switch() {
        // Pure Xbox Series X default (RR off): strictly NO-OP regardless of env/user flags.
        assert!(!resolve_rr2_guides_active(
            false,
            true,
            true,
            Rr2EnvOverride::Auto
        ));
        assert!(!resolve_rr2_guides_active(
            false,
            true,
            true,
            Rr2EnvOverride::ForceOnWithRr
        ));
        assert!(!resolve_rr2_guides_active(
            false,
            false,
            false,
            Rr2EnvOverride::ForceOff
        ));

        // RR ON + Raw Reflections ON + default user request -> ACTIVE.
        assert!(resolve_rr2_guides_active(
            true,
            true,
            true,
            Rr2EnvOverride::Auto
        ));
        // RR ON + Raw Reflections OFF -> INACTIVE under Auto (zero impact on baseline RR).
        assert!(!resolve_rr2_guides_active(
            true,
            false,
            true,
            Rr2EnvOverride::Auto
        ));
        // Instant kill switch `PEGASUS_RR2_GUIDES=0` disables even with RR + Raw Refl ON.
        assert!(!resolve_rr2_guides_active(
            true,
            true,
            true,
            Rr2EnvOverride::ForceOff
        ));
        // `PEGASUS_RR2_GUIDES=force` forces active whenever RR is tracking.
        assert!(resolve_rr2_guides_active(
            true,
            false,
            false,
            Rr2EnvOverride::ForceOnWithRr
        ));

        assert_eq!(parse_rr2_guides_env("0"), Rr2EnvOverride::ForceOff);
        assert_eq!(parse_rr2_guides_env("OFF"), Rr2EnvOverride::ForceOff);
        assert_eq!(parse_rr2_guides_env("false"), Rr2EnvOverride::ForceOff);
        assert_eq!(parse_rr2_guides_env("1"), Rr2EnvOverride::Auto);
        assert_eq!(parse_rr2_guides_env("force"), Rr2EnvOverride::ForceOnWithRr);
    }

    #[test]
    fn firefly_suppressor_tames_1spp_sparks_without_dulling_specular_highlights() {
        let tuning = Rr2GuideTuning::default();

        // 1. Single-pixel 1-SPP firefly spike (luma ~40 surrounded by ~0.5 pixels) is suppressed
        //    while preserving chromaticity ratio.
        let calm_neighbors = [[0.5, 0.5, 0.5]; 8];
        let spark = [60.0, 30.0, 15.0];
        let (clamped, weight) = suppress_firefly_reference(spark, &calm_neighbors, tuning);
        assert!(weight > 0.85, "expected strong spark suppression: {weight}");
        assert!(clamped[0] < 3.0 && clamped[0] > 0.5);
        // Chromaticity preserved: R:G == 2:1, G:B == 2:1.
        assert!((clamped[0] / clamped[1] - 2.0).abs() < 1e-4);
        assert!((clamped[1] / clamped[2] - 2.0).abs() < 1e-4);

        // 2. Real multi-pixel car headlight / sun glint (2+ bright neighbors) is UNTOUCHED!
        let mut highlight_neighbors = [[0.4, 0.4, 0.4]; 8];
        highlight_neighbors[0] = [22.0, 20.0, 18.0];
        highlight_neighbors[1] = [18.0, 16.0, 15.0];
        let center_glint = [28.0, 25.0, 22.0];
        let (untouched, glint_weight) =
            suppress_firefly_reference(center_glint, &highlight_neighbors, tuning);
        assert_eq!(untouched, center_glint);
        assert_eq!(glint_weight, 0.0);

        // 3. Normal low-intensity pixel below floor is never touched.
        let dim = [0.8, 0.6, 0.4];
        let (dim_out, dim_w) = suppress_firefly_reference(dim, &[[0.0; 3]; 8], tuning);
        assert_eq!(dim_out, dim);
        assert_eq!(dim_w, 0.0);
    }

    #[test]
    fn energy_normalization_stays_bounded_and_mirror_is_unity() {
        let tuning = Rr2GuideTuning::default();
        // Smooth mirror at normal incidence with full coverage -> exact unity (1.0).
        let mirror = compute_energy_gain_reference(0.0, 1.0, 1.0, tuning);
        assert!((mirror - 1.0).abs() < 1e-6);

        // Rough grazing surface with partial 1-SPP hit coverage -> gentle positive boost within cap.
        let rough_grazing = compute_energy_gain_reference(0.85, 0.1, 0.25, tuning);
        assert!(rough_grazing > 1.05 && rough_grazing <= tuning.energy_max_gain);
        assert!(rough_grazing >= tuning.energy_min_gain);
    }

    #[test]
    fn denoiser_guide_set_maps_cleanly_to_ffx_ray_regeneration() {
        let dummy_a = 0x1000 as *mut c_void;
        let dummy_b = 0x2000 as *mut c_void;
        let dummy_c = 0x3000 as *mut c_void;
        let dummy_hd = 0x4000 as *mut c_void;
        let dummy_mv = 0x5000 as *mut c_void;
        let dummy_tr = 0x6000 as *mut c_void;
        let dummy_ff = 0x7000 as *mut c_void;

        let flags = DenoiserGuideFlags::SPECULAR_HIT_DISTANCE
            .union(DenoiserGuideFlags::SPECULAR_MOTION_VECTORS)
            .union(DenoiserGuideFlags::OBJECT_SPACE_SPECULAR_MVS)
            .union(DenoiserGuideFlags::TRANSLUCENCY_GLASS_WATER)
            .union(DenoiserGuideFlags::ENERGY_NORM_FIREFLY_MASK);

        let set = DenoiserGuideSet {
            diffuse: dummy_a,
            specular: dummy_b,
            normals: dummy_c,
            specular_hit_distance: Some(dummy_hd),
            specular_motion_vectors: Some(dummy_mv),
            raw_specular_radiance: None,
            translucency_guide: Some(dummy_tr),
            firefly_mask: Some(dummy_ff),
            world_to_view: [0.0; 16],
            view_to_clip: [0.0; 16],
            aspect: 16.0 / 9.0,
            render_dims: [1706, 960],
            flags,
        };

        assert!(set.supports_backend(DenoiserBackendKind::NgxDlssRr));
        assert!(set.supports_backend(DenoiserBackendKind::FidelityFxRayRegen));
        let ffx = set.to_ffx_ray_regen_descriptor();
        assert_eq!(ffx.diffuse_albedo, dummy_a);
        assert_eq!(ffx.specular_albedo, dummy_b);
        assert_eq!(ffx.normals_and_roughness, dummy_c);
        assert_eq!(ffx.specular_hit_distance, dummy_hd);
        assert_eq!(ffx.specular_motion_vectors, dummy_mv);
        assert_eq!(ffx.translucency_surface_guide, dummy_tr);
        assert_eq!(ffx.firefly_attenuation_mask, dummy_ff);
        assert_eq!(ffx.render_dims, [1706, 960]);
        assert!(
            ffx.flags
                .contains(DenoiserGuideFlags::OBJECT_SPACE_SPECULAR_MVS)
        );
        assert!(
            ffx.flags
                .contains(DenoiserGuideFlags::TRANSLUCENCY_GLASS_WATER)
        );
    }

    #[test]
    fn translucency_kind_classifies_alpha_and_water_without_touching_opaque() {
        assert_eq!(TranslucencyKind::from_raytrace_kind(Some(0)), None);
        assert_eq!(
            TranslucencyKind::from_raytrace_kind(Some(1)),
            Some(TranslucencyKind::AlphaGlass)
        );
        assert_eq!(
            TranslucencyKind::from_raytrace_kind(Some(2)),
            Some(TranslucencyKind::Water)
        );
        assert_eq!(TranslucencyKind::from_raytrace_kind(None), None);
    }

    #[test]
    fn embedded_rr2_guides_sm66_dual_heap_dxil_blobs_are_valid() {
        for (name, bytes) in [
            ("rr2_guides_1m", RR2_GUIDES_CS66_1M),
            ("rr2_guides_2m", RR2_GUIDES_CS66_2M),
        ] {
            assert!(bytes.len() > 256, "{name} too small");
            assert_eq!(&bytes[0..4], b"DXBC", "{name} missing DXBC magic");
            let parsed = pegasus_shader::Container::parse(bytes)
                .unwrap_or_else(|e| panic!("{name} invalid DXBC: {e}"));
            assert!(
                parsed.part(pegasus_shader::FourCC::DXIL).is_some(),
                "{name} missing DXIL chunk"
            );
            assert!(
                parsed.part(pegasus_shader::FourCC::RTS0).is_none(),
                "{name} must not embed RTS0"
            );
        }
        assert_ne!(
            RR2_GUIDES_CS66_1M, RR2_GUIDES_CS66_2M,
            "1M and 2M dual-heap DXIL blobs must differ on view heap constant"
        );
    }
}
