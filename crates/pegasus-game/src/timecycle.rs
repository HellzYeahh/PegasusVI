//! Clean-room live `CTimecycle` PC visual dial definitions and override math
//! for retail `game_scarlett_master.exe` (Xbox Series 1.0.2.1).
//!
//! Every slot index (`0..1407`), `joaat32` hash, stock default, and override
//! direction is verified directly against retail `game_scarlett_master.exe`'s
//! `.rdata` `tcVarInfo` table (`0x1465D9A20`, 24-byte stride) and live machine
//! code readers. Zero-reader and absent variables (`water_reflection_far_clip`,
//! `reflection_render_hd`, `indirect_light_second_spec_screen_probes_num_taps`,
//! `lodlight_range_mult`) are deliberately excluded so zero placebo controls
//! exist.
//!
//! Pure Xbox Series X Default Invariant:
//! - Every dial defaults to `None` (`Console Default`). When all dials are at
//!   default, [`apply_frame_overrides`] returns `0` immediately without writing
//!   to title memory.

/// Total `f32` slots in retail `1.0.2.1` `tcKeyframeUncompressed` (`0..=1406`).
pub const TIMECYCLE_VAR_COUNT: usize = 1407;

/// Byte length copied by `TC_CopyUpdateToRender` (`0x140229B00`) from `[U]`
/// (`0x14AB48D40`) to `[R]` (`0x14AB4A400`).
pub const TIMECYCLE_FRAME_BYTES: usize = 0x16C0;

/// Byte stride of one `tcVarInfo` entry in `.rdata` (`0x1465D9A20`):
/// `{ u32 id, u32 joaat32_hash, f32 default_value, u32 f3, u32 f4, u32 f5 }`.
pub const TC_VAR_INFO_STRIDE: usize = 24;

/// Standard RAGE lowercase ASCII Jenkins One-At-A-Time 32-bit hash (`atStringHash`).
pub const fn joaat32(name: &str) -> u32 {
    let bytes = name.as_bytes();
    let mut hash: u32 = 0;
    let mut idx = 0;
    while idx < bytes.len() {
        let mut ch = bytes[idx];
        if ch >= b'A' && ch <= b'Z' {
            ch += 32;
        }
        hash = hash.wrapping_add(ch as u32);
        hash = hash.wrapping_add(hash << 10);
        hash ^= hash >> 6;
        idx += 1;
    }
    hash = hash.wrapping_add(hash << 3);
    hash ^= hash >> 11;
    hash = hash.wrapping_add(hash << 15);
    hash
}

/// Logical live `CTimecycle` PC visual dials exposed in `settings.ini` and F1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TimecycleDial {
    FilmGrain = 0,
    ChromaticAberration = 1,
    Vignette = 2,
    RtReflectionRoughness = 3,
    GiProbeBounce = 4,
    CrystalWater = 5,
    SmoothSlodFade = 6,
    RtBvhDistance = 7,
}

impl TimecycleDial {
    pub const COUNT: usize = 8;

    pub const ALL: [Self; Self::COUNT] = [
        Self::FilmGrain,
        Self::ChromaticAberration,
        Self::Vignette,
        Self::RtReflectionRoughness,
        Self::GiProbeBounce,
        Self::CrystalWater,
        Self::SmoothSlodFade,
        Self::RtBvhDistance,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn bit(self) -> u32 {
        1u32 << (self as u32)
    }

    pub const fn key(self) -> &'static str {
        match self {
            Self::FilmGrain => "tc_film_grain",
            Self::ChromaticAberration => "tc_chromatic_aberration",
            Self::Vignette => "tc_vignette",
            Self::RtReflectionRoughness => "tc_rt_reflection_roughness",
            Self::GiProbeBounce => "tc_gi_probe_bounce",
            Self::CrystalWater => "tc_crystal_water",
            Self::SmoothSlodFade => "tc_smooth_slod_fade",
            Self::RtBvhDistance => "tc_rt_bvh_distance",
        }
    }

    pub const fn env_var(self) -> &'static str {
        match self {
            Self::FilmGrain => "PEGASUS_TC_FILM_GRAIN",
            Self::ChromaticAberration => "PEGASUS_TC_CHROMATIC_ABERRATION",
            Self::Vignette => "PEGASUS_TC_VIGNETTE",
            Self::RtReflectionRoughness => "PEGASUS_TC_RT_REFLECTION_ROUGHNESS",
            Self::GiProbeBounce => "PEGASUS_TC_GI_PROBE_BOUNCE",
            Self::CrystalWater => "PEGASUS_TC_CRYSTAL_WATER",
            Self::SmoothSlodFade => "PEGASUS_TC_SMOOTH_SLOD_FADE",
            Self::RtBvhDistance => "PEGASUS_TC_RT_BVH_DISTANCE",
        }
    }

    /// Returns `true` for continuous multiplicative scale dials (`0.0` = Off, `1.0` = 100%)
    /// and `false` for discrete preset tiers (`1.0` = tier 1, `2.0` = tier 2).
    #[inline]
    pub const fn is_scale_dial(self) -> bool {
        matches!(
            self,
            Self::FilmGrain | Self::ChromaticAberration | Self::Vignette
        )
    }

    /// Maximum allowed scale value for continuous scale dials (`None` for tiered dials).
    #[inline]
    pub const fn max_scale(self) -> Option<f64> {
        match self {
            Self::FilmGrain => Some(2.0),
            Self::ChromaticAberration => Some(1.0),
            Self::Vignette => Some(1.5),
            _ => None,
        }
    }

    /// Desired `(min_roughness, max_roughness)` cap written to retail `.data`
    /// `g_refl_rough_cap` (`0x146B4DF60`, stock Series X `(0.30, 0.40)`) when
    /// `RtReflectionRoughness` is set to High (`1`) or Ultra (`2`), or `None`
    /// for Console Default (`0`).
    #[inline]
    pub const fn refl_rough_cap_override(tier: u8) -> Option<(f32, f32)> {
        match tier {
            1 => Some((0.55, 0.70)),
            2 => Some((0.85, 1.00)),
            _ => None,
        }
    }
}

/// How an active dial transforms one live interpolated `CTimecycle` `f32` slot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OverrideOp {
    /// Multiply `live_val` by the resolved factor, skipping values above
    /// `skip_above` (e.g. scripted fade-to-black vignette modifiers) and
    /// clamping the product into `[min_clamp, max_clamp]` when configured.
    Scale {
        skip_above: Option<f32>,
        min_clamp: Option<f32>,
        max_clamp: Option<f32>,
    },
    /// Leave the variable untouched unless a scale dial is explicitly set to
    /// `0.0` (Off), in which case force `0.0` (used for `postfx_noise_size`).
    ZeroWhenOff,
    /// Raise `live_val` to at least the tier target, optionally preserving
    /// negative (`< 0.0`) disabled/unset sentinels such as `-1.0`.
    Floor { skip_negative: bool },
    /// Replace `live_val` with the tier target, optionally preserving negative
    /// (`< 0.0`) disabled/unset sentinels.
    Replace { skip_negative: bool },
}

/// Verified metadata and override rule for one live `CTimecycle` variable in
/// retail `game_scarlett_master.exe` (`1.0.2.1`).
#[derive(Debug, Clone, Copy)]
pub struct TimecycleVarSpec {
    pub dial: TimecycleDial,
    pub id: u16,
    pub name: &'static str,
    pub hash: u32,
    pub stock_default: f32,
    pub op: OverrideOp,
    /// Tier parameters `[ConsoleDefault, High/Smooth, Ultra/Extended]` for
    /// tiered dials (`f32::NAN` = passthrough). Unused by continuous scale dials.
    pub tier_values: [f32; 3],
}

#[allow(clippy::too_many_arguments)]
const fn scale_var(
    dial: TimecycleDial,
    id: u16,
    name: &'static str,
    stock_default: f32,
    skip_above: Option<f32>,
    min_clamp: Option<f32>,
    max_clamp: Option<f32>,
    tier_values: [f32; 3],
) -> TimecycleVarSpec {
    TimecycleVarSpec {
        dial,
        id,
        name,
        hash: joaat32(name),
        stock_default,
        op: OverrideOp::Scale {
            skip_above,
            min_clamp,
            max_clamp,
        },
        tier_values,
    }
}

const fn floor_var(
    dial: TimecycleDial,
    id: u16,
    name: &'static str,
    stock_default: f32,
    skip_negative: bool,
    tier_values: [f32; 3],
) -> TimecycleVarSpec {
    TimecycleVarSpec {
        dial,
        id,
        name,
        hash: joaat32(name),
        stock_default,
        op: OverrideOp::Floor { skip_negative },
        tier_values,
    }
}

const fn replace_var(
    dial: TimecycleDial,
    id: u16,
    name: &'static str,
    stock_default: f32,
    skip_negative: bool,
    tier_values: [f32; 3],
) -> TimecycleVarSpec {
    TimecycleVarSpec {
        dial,
        id,
        name,
        hash: joaat32(name),
        stock_default,
        op: OverrideOp::Replace { skip_negative },
        tier_values,
    }
}

/// All 40 byte-verified live `CTimecycle` variables controlled across the 8
/// exposed PC visual dials in retail `game_scarlett_master.exe` (`1.0.2.1`).
///
/// Every entry's `(id, hash)` is checked against the live mapped `.rdata`
/// `tcVarInfo` table at `0x1465D9A20` before the `TC_ApplyAllModifiers` detour
/// is installed.
pub const TIMECYCLE_VARS: &[TimecycleVarSpec] = &[
    // --- 1. Film Grain (Display) — reader: 0x14162F11A [U] vmovsd ---
    scale_var(
        TimecycleDial::FilmGrain,
        655,
        "postfx_noise",
        0.0,
        None,
        Some(0.0),
        Some(16.0),
        [1.0, 0.5, 0.0],
    ),
    TimecycleVarSpec {
        dial: TimecycleDial::FilmGrain,
        id: 656,
        name: "postfx_noise_size",
        hash: joaat32("postfx_noise_size"),
        stock_default: 1.0,
        op: OverrideOp::ZeroWhenOff,
        tier_values: [1.0, 1.0, 0.0],
    },
    // --- 2. Chromatic Aberration (Display) — reader: 0x14162FBEC [U] vmovups ---
    scale_var(
        TimecycleDial::ChromaticAberration,
        822,
        "chrom_aberration_coeff",
        0.0,
        None,
        Some(-2.0),
        Some(2.0),
        [1.0, 0.5, 0.0],
    ),
    scale_var(
        TimecycleDial::ChromaticAberration,
        823,
        "chrom_aberration_coeff2",
        0.0,
        None,
        Some(-2.0),
        Some(2.0),
        [1.0, 0.5, 0.0],
    ),
    // --- 3. Screen-Edge Vignette (Display) — readers: 0x14162F0ED & 0x14162F070 [U] ---
    // Blackout guard (`skip_above: Some(5.0)`) preserves scripted fade-to-black
    // modifiers (up to 3809.03 in shipped timecycles).
    scale_var(
        TimecycleDial::Vignette,
        741,
        "postfx_vignette_intensity",
        1.0,
        Some(5.0),
        Some(0.0),
        Some(5.0),
        [1.0, 0.5, 0.0],
    ),
    scale_var(
        TimecycleDial::Vignette,
        649,
        "postfx_vignette_bloom_intensity",
        0.0,
        Some(5.0),
        Some(0.0),
        Some(5.0),
        [1.0, 0.5, 0.0],
    ),
    // --- 4. Extended RT Reflection Roughness & Ray Budget (Graphics) ---
    // Paired with atomic `.data` `g_refl_rough_cap` (`0x146B4DF60`) so the
    // `vminps` clamp at `0x14358E6E3..E7` opens from (0.30, 0.40) to
    // (0.55, 0.70) High / (0.85, 1.00) Ultra. Alpha cutoffs are hard-clamped by
    // `.rdata:0x1461720B0` to (0.20, 0.30) and floored there to prevent dips.
    floor_var(
        TimecycleDial::RtReflectionRoughness,
        96,
        "indirect_light_opt_reflection_ray_budget",
        1.0,
        true,
        [f32::NAN, 1.0, 1.0],
    ),
    floor_var(
        TimecycleDial::RtReflectionRoughness,
        97,
        "indirect_light_opt_reflection_ray_budget_alpha",
        1.0,
        true,
        [f32::NAN, 1.0, 1.0],
    ),
    floor_var(
        TimecycleDial::RtReflectionRoughness,
        98,
        "indirect_light_opt_reflection_ray_budget_water",
        1.0,
        true,
        [f32::NAN, 1.0, 1.0],
    ),
    floor_var(
        TimecycleDial::RtReflectionRoughness,
        99,
        "indirect_light_opt_reflection_roughness_cutoff_int_min",
        0.9,
        true,
        [f32::NAN, 0.55, 0.85],
    ),
    floor_var(
        TimecycleDial::RtReflectionRoughness,
        100,
        "indirect_light_opt_reflection_roughness_cutoff_int_max",
        1.0,
        true,
        [f32::NAN, 0.70, 1.00],
    ),
    floor_var(
        TimecycleDial::RtReflectionRoughness,
        101,
        "indirect_light_opt_reflection_roughness_cutoff_ext_min",
        0.9,
        true,
        [f32::NAN, 0.55, 0.85],
    ),
    floor_var(
        TimecycleDial::RtReflectionRoughness,
        102,
        "indirect_light_opt_reflection_roughness_cutoff_ext_max",
        1.0,
        true,
        [f32::NAN, 0.70, 1.00],
    ),
    floor_var(
        TimecycleDial::RtReflectionRoughness,
        103,
        "indirect_light_opt_reflection_roughness_cutoff_alpha_int_min",
        0.9,
        true,
        [f32::NAN, 0.20, 0.20],
    ),
    floor_var(
        TimecycleDial::RtReflectionRoughness,
        104,
        "indirect_light_opt_reflection_roughness_cutoff_alpha_int_max",
        1.0,
        true,
        [f32::NAN, 0.30, 0.30],
    ),
    floor_var(
        TimecycleDial::RtReflectionRoughness,
        105,
        "indirect_light_opt_reflection_roughness_cutoff_alpha_ext_min",
        0.9,
        true,
        [f32::NAN, 0.20, 0.20],
    ),
    floor_var(
        TimecycleDial::RtReflectionRoughness,
        106,
        "indirect_light_opt_reflection_roughness_cutoff_alpha_ext_max",
        1.0,
        true,
        [f32::NAN, 0.30, 0.30],
    ),
    floor_var(
        TimecycleDial::RtReflectionRoughness,
        1311,
        "reflection_slod_range_end",
        3000.0,
        true,
        [f32::NAN, 2000.0, 3000.0],
    ),
    // --- 5. GI Probe & Multi-Bounce Quality (Graphics) ---
    // Readers: 0x14357704E/5B, 0x14358A966/73 [R] (DispatchIndirect root constant
    // budget caps), 0x14356714C/53 [U/R], and 0x14525CE6E [R].
    scale_var(
        TimecycleDial::GiProbeBounce,
        119,
        "indirect_light_opt_probe_gather_rate",
        1.0,
        None,
        Some(0.0),
        Some(4.0),
        [1.0, 1.5, 2.0],
    ),
    scale_var(
        TimecycleDial::GiProbeBounce,
        120,
        "indirect_light_opt_probe_shading_rate",
        1.0,
        None,
        Some(0.0),
        Some(4.0),
        [1.0, 1.5, 2.0],
    ),
    scale_var(
        TimecycleDial::GiProbeBounce,
        121,
        "indirect_light_opt_screen_probe_ray_length_scale",
        1.0,
        None,
        Some(0.0),
        Some(4.0),
        [1.0, 1.25, 1.5],
    ),
    #[allow(clippy::approx_constant)]
    scale_var(
        TimecycleDial::GiProbeBounce,
        41,
        "indirect_light_multibounce_multiplier",
        1.0,
        None,
        Some(0.0),
        Some(3.142),
        [1.0, 1.15, 1.25],
    ),
    // --- 6. Crystal Water (Graphics) ---
    // Readers: 1307 (5 sites incl. 0x140F6B248/0x142622F42), 1252 (0x140F6B03B [U]),
    // 1271 (0x142914C1A [U]). `water_reflection_far_clip` (1295) has 0 readers and is omitted.
    replace_var(
        TimecycleDial::CrystalWater,
        1307,
        "water_rendering_low_quality",
        0.0,
        false,
        [f32::NAN, 0.0, 0.0],
    ),
    replace_var(
        TimecycleDial::CrystalWater,
        1252,
        "water_enable_second_refraction_pass",
        0.0,
        false,
        [f32::NAN, f32::NAN, 1.0],
    ),
    scale_var(
        TimecycleDial::CrystalWater,
        1271,
        "water_clip_caustic_strength",
        1.0,
        None,
        Some(0.0),
        Some(2.0),
        [1.0, 1.0, 1.15],
    ),
    // --- 7. Smooth Super-LOD Fade (Advanced) ---
    // Readers: 1392/1393 at 0x140FFA00E/16 [R] (default power 6.0 from 0x146173120),
    // 1335/1336 at 0x143E575CC [U] (avoids stacking with HD `lod_scale` streaming bubble).
    replace_var(
        TimecycleDial::SmoothSlodFade,
        1392,
        "slod_fade_range",
        -1.0,
        false,
        [f32::NAN, 0.5, 1.0],
    ),
    replace_var(
        TimecycleDial::SmoothSlodFade,
        1393,
        "slod_fade_power",
        -1.0,
        false,
        [f32::NAN, 4.0, 2.5],
    ),
    scale_var(
        TimecycleDial::SmoothSlodFade,
        1335,
        "lod_mult_slod1",
        1.0,
        None,
        Some(0.0),
        Some(2.0),
        [1.0, 1.15, 1.30],
    ),
    scale_var(
        TimecycleDial::SmoothSlodFade,
        1336,
        "lod_mult_slod2",
        1.0,
        None,
        Some(0.0),
        Some(2.0),
        [1.0, 1.15, 1.30],
    ),
    // --- 8. RT BVH Distance & Angular Falloff (Advanced) ---
    // Verified against Rockstar's 5-tier `bvh_quality` switch (`0x145C137B0`):
    // LOWER angular falloff extends BVH cull distance (Tier 0 = 1.5-2.0, Tier 4 = 1.0),
    // while HIGHER radius/LOD multipliers extend ped & vehicle BVH reach.
    // All 7 falloff vars read in `0x140A1EEE2..0x140A1F030` [U] (including 124 dummy_object).
    scale_var(
        TimecycleDial::RtBvhDistance,
        123,
        "indirect_light_opt_object_bvh_angular_falloff_mult",
        1.0,
        None,
        Some(0.0),
        Some(4.0),
        [1.0, 0.75, 0.50],
    ),
    scale_var(
        TimecycleDial::RtBvhDistance,
        124,
        "indirect_light_opt_dummy_object_bvh_angular_falloff_mult",
        1.0,
        None,
        Some(0.0),
        Some(4.0),
        [1.0, 0.75, 0.50],
    ),
    scale_var(
        TimecycleDial::RtBvhDistance,
        125,
        "indirect_light_opt_instance_list_bvh_angular_falloff_mult",
        1.0,
        None,
        Some(0.0),
        Some(4.0),
        [1.0, 0.75, 0.50],
    ),
    scale_var(
        TimecycleDial::RtBvhDistance,
        126,
        "indirect_light_opt_tree_bvh_angular_falloff_mult",
        1.0,
        None,
        Some(0.0),
        Some(4.0),
        [1.0, 0.75, 0.50],
    ),
    scale_var(
        TimecycleDial::RtBvhDistance,
        127,
        "indirect_light_opt_batch_lod_bvh_angular_falloff_mult",
        1.0,
        None,
        Some(0.0),
        Some(4.0),
        [1.0, 0.75, 0.50],
    ),
    scale_var(
        TimecycleDial::RtBvhDistance,
        128,
        "indirect_light_opt_vehicle_bvh_angular_falloff_mult",
        1.0,
        None,
        Some(0.0),
        Some(4.0),
        [1.0, 0.75, 0.50],
    ),
    scale_var(
        TimecycleDial::RtBvhDistance,
        129,
        "indirect_light_opt_ped_bvh_angular_falloff_mult",
        1.0,
        None,
        Some(0.0),
        Some(4.0),
        [1.0, 0.75, 0.50],
    ),
    scale_var(
        TimecycleDial::RtBvhDistance,
        130,
        "indirect_light_opt_vehicle_bvh_radius_mult",
        1.0,
        None,
        Some(0.0),
        Some(4.0),
        [1.0, 1.5, 2.0],
    ),
    scale_var(
        TimecycleDial::RtBvhDistance,
        131,
        "indirect_light_opt_ped_bvh_radius_mult",
        1.0,
        None,
        Some(0.0),
        Some(4.0),
        [1.0, 1.5, 2.0],
    ),
    scale_var(
        TimecycleDial::RtBvhDistance,
        132,
        "indirect_light_opt_vehicle_bvh_lod_mult",
        1.0,
        None,
        Some(0.0),
        Some(4.0),
        [1.0, 1.5, 2.0],
    ),
    scale_var(
        TimecycleDial::RtBvhDistance,
        133,
        "indirect_light_opt_ped_bvh_lod_mult",
        1.0,
        None,
        Some(0.0),
        Some(4.0),
        [1.0, 1.5, 2.0],
    ),
];

/// Snapshot of active dial overrides (`None` = Console Default / zero writes).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TimecycleConfig {
    pub values: [Option<f32>; TimecycleDial::COUNT],
}

impl TimecycleConfig {
    #[inline]
    pub fn get(&self, dial: TimecycleDial) -> Option<f32> {
        self.values[dial.index()]
    }

    #[inline]
    pub fn set(&mut self, dial: TimecycleDial, value: Option<f32>) {
        self.values[dial.index()] = value.filter(|v| v.is_finite());
    }

    #[inline]
    pub fn is_all_default(&self) -> bool {
        self.values.iter().all(Option::is_none)
    }

    /// Resolves `RtReflectionRoughness` to tier `0` (Console Default), `1` (High), or `2` (Ultra).
    #[inline]
    pub fn refl_rough_tier(&self) -> u8 {
        tier_from_dial_value(self.get(TimecycleDial::RtReflectionRoughness))
    }
}

#[inline]
fn tier_from_dial_value(val: Option<f32>) -> u8 {
    match val {
        Some(v) if v.is_finite() => {
            let rounded = v.round();
            if rounded <= 0.0 {
                0
            } else if rounded >= 2.0 {
                2
            } else {
                1
            }
        }
        _ => 0,
    }
}

/// Computes the overridden `CTimecycle` value for one variable, or returns `None`
/// when the slot must be left untouched (Console Default, no-op, NaN/Inf, or
/// sentinel/blackout guard triggered).
#[inline]
pub fn apply_var_override(
    spec: &TimecycleVarSpec,
    live_val: f32,
    dial_val: Option<f32>,
) -> Option<f32> {
    let raw_dial = dial_val?;
    if !live_val.is_finite() || !raw_dial.is_finite() {
        return None;
    }

    let candidate = if spec.dial.is_scale_dial() {
        let max_scale = spec.dial.max_scale().unwrap_or(2.0) as f32;
        let factor = raw_dial.clamp(0.0, max_scale);
        match spec.op {
            OverrideOp::ZeroWhenOff => {
                if factor == 0.0 {
                    0.0
                } else {
                    return None;
                }
            }
            OverrideOp::Scale {
                skip_above,
                min_clamp,
                max_clamp,
            } => {
                if (factor - 1.0).abs() <= f32::EPSILON {
                    return None;
                }
                if skip_above.is_some_and(|cap| live_val > cap) {
                    return None;
                }
                let mut scaled = live_val * factor;
                if let Some(lo) = min_clamp {
                    scaled = scaled.max(lo);
                }
                if let Some(hi) = max_clamp {
                    scaled = scaled.min(hi);
                }
                scaled
            }
            OverrideOp::Floor { .. } | OverrideOp::Replace { .. } => return None,
        }
    } else {
        let tier = tier_from_dial_value(Some(raw_dial)) as usize;
        if tier == 0 {
            return None;
        }
        let param = spec.tier_values[tier.min(2)];
        if !param.is_finite() {
            return None;
        }
        match spec.op {
            OverrideOp::Scale {
                skip_above,
                min_clamp,
                max_clamp,
            } => {
                if (param - 1.0).abs() <= f32::EPSILON {
                    return None;
                }
                if skip_above.is_some_and(|cap| live_val > cap) {
                    return None;
                }
                let mut scaled = live_val * param;
                if let Some(lo) = min_clamp {
                    scaled = scaled.max(lo);
                }
                if let Some(hi) = max_clamp {
                    scaled = scaled.min(hi);
                }
                scaled
            }
            OverrideOp::ZeroWhenOff => return None,
            OverrideOp::Floor { skip_negative } => {
                if skip_negative && live_val < 0.0 {
                    return None;
                }
                live_val.max(param)
            }
            OverrideOp::Replace { skip_negative } => {
                if skip_negative && live_val < 0.0 {
                    return None;
                }
                param
            }
        }
    };

    if !candidate.is_finite() || candidate.to_bits() == live_val.to_bits() {
        return None;
    }
    Some(candidate)
}

/// Applies all active dial overrides in-place to a `tcKeyframeUncompressed`
/// `f32` frame slice, returning the number of modified slots.
///
/// Guaranteed to perform **zero writes** and return `0` when `cfg.is_all_default()`.
pub fn apply_frame_overrides(frame: &mut [f32], cfg: &TimecycleConfig) -> usize {
    if cfg.is_all_default() {
        return 0;
    }
    let mut written = 0usize;
    for spec in TIMECYCLE_VARS {
        let idx = usize::from(spec.id);
        let Some(slot) = frame.get_mut(idx) else {
            continue;
        };
        if let Some(next) = apply_var_override(spec, *slot, cfg.get(spec.dial)) {
            *slot = next;
            written += 1;
        }
    }
    written
}

/// Verified directional-shadow `CTimecycle` variable metadata in retail `.rdata`
/// `tcVarInfo` (`0x1465D9A20`), used to block `OPTI_cascades_low_resolution`
/// downgrade boxes and tune near-cascade sharpness when High-Res CSM is enabled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CsmTimecycleVar {
    pub id: u16,
    pub name: &'static str,
    pub hash: u32,
    pub stock_default: f32,
}

const fn csm_tc_var(id: u16, name: &'static str, stock_default: f32) -> CsmTimecycleVar {
    CsmTimecycleVar {
        id,
        name,
        hash: joaat32(name),
        stock_default,
    }
}

/// Verified retail `dir_shadow_*` `CTimecycle` slots (`0x1465D9A20`):
/// - `198`: `dir_shadow_use_low_resolution` (`0x32EAC1C2`, `OPTI_cascades_low_resolution` sets `1.0`)
/// - `196`: `dir_shadow_quality_override` (`0x86A3B43E`, modifier quality drop override)
/// - `179`: `dir_shadow_cascade0_scale` (`0x4F157E8D`, C0 distance scale)
/// - `180`: `dir_shadow_cascade2_scale` (`0x35BAC6B0`, C2 distance scale)
pub const CSM_TIMECYCLE_VARS: &[CsmTimecycleVar] = &[
    csm_tc_var(198, "dir_shadow_use_low_resolution", 0.0),
    csm_tc_var(196, "dir_shadow_quality_override", 0.0),
    csm_tc_var(179, "dir_shadow_cascade0_scale", 1.0),
    csm_tc_var(180, "dir_shadow_cascade2_scale", 1.0),
];

pub const TC_DIR_SHADOW_CASCADE0_SCALE_ID: usize = 179;
pub const TC_DIR_SHADOW_CASCADE2_SCALE_ID: usize = 180;
pub const TC_DIR_SHADOW_QUALITY_OVERRIDE_ID: usize = 196;
pub const TC_DIR_SHADOW_USE_LOW_RES_ID: usize = 198;

/// Applies High-Res CSM `CTimecycle` protections in-place on `tcKeyframeUncompressed`:
/// - Strict NO-OP returning `0` when `csm_res == 0` (Xbox Series X stock default).
/// - When `csm_res >= 2048`:
///   - Forces `dir_shadow_use_low_resolution = 0.0` so hidden city
///     `OPTI_cascades_low_resolution` modifier boxes cannot silently halve CSM resolution.
///   - Forces `dir_shadow_quality_override = 0.0` so modifier boxes cannot downgrade CSM tier.
///   - Scales `dir_shadow_cascade0_scale` slightly tighter on `3072` (`0.90x`) and `4096`
///     (`0.85x`) to maximize crisp near-camera texel density without breaking negative sentinels.
pub fn apply_csm_timecycle_overrides(frame: &mut [f32], csm_res: u32) -> usize {
    if csm_res < 2048 {
        return 0;
    }
    let mut written = 0usize;
    for id in [
        TC_DIR_SHADOW_USE_LOW_RES_ID,
        TC_DIR_SHADOW_QUALITY_OVERRIDE_ID,
    ] {
        if let Some(slot) = frame.get_mut(id)
            && slot.is_finite()
            && slot.to_bits() != 0.0f32.to_bits()
        {
            *slot = 0.0;
            written += 1;
        }
    }
    let c0_scale = match csm_res {
        3072 => 0.90_f32,
        4096.. => 0.85_f32,
        _ => 1.0_f32,
    };
    if (c0_scale - 1.0).abs() > f32::EPSILON
        && let Some(slot) = frame.get_mut(TC_DIR_SHADOW_CASCADE0_SCALE_ID)
        && slot.is_finite()
        && *slot > 0.0
    {
        let next = (*slot * c0_scale).clamp(0.50, 2.0);
        if next.to_bits() != slot.to_bits() {
            *slot = next;
            written += 1;
        }
    }
    written
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    fn find_var(name: &str) -> &'static TimecycleVarSpec {
        TIMECYCLE_VARS
            .iter()
            .find(|v| v.name == name)
            .unwrap_or_else(|| panic!("missing timecycle var {name}"))
    }

    #[test]
    fn all_40_vars_have_unique_ids_bounds_and_verified_joaat32_hashes() {
        assert_eq!(TIMECYCLE_VARS.len(), 40);
        assert!(TIMECYCLE_VAR_COUNT * size_of::<f32>() <= TIMECYCLE_FRAME_BYTES);

        let mut seen_ids = HashSet::new();
        let mut seen_hashes = HashSet::new();
        let mut covered_dials = HashSet::new();

        for spec in TIMECYCLE_VARS {
            assert!(
                usize::from(spec.id) < TIMECYCLE_VAR_COUNT,
                "{} id {} out of bounds",
                spec.name,
                spec.id
            );
            assert!(seen_ids.insert(spec.id), "duplicate id {}", spec.id);
            assert_eq!(joaat32(spec.name), spec.hash, "hash mismatch {}", spec.name);
            assert!(
                seen_hashes.insert(spec.hash),
                "duplicate hash {:#010X}",
                spec.hash
            );
            covered_dials.insert(spec.dial);
        }
        assert_eq!(covered_dials.len(), TimecycleDial::COUNT);

        // Confirm omitted dead/absent variables never re-enter the catalog.
        for omitted in [
            "water_reflection_far_clip",
            "reflection_render_hd",
            "indirect_light_second_spec_screen_probes_num_taps",
            "lodlight_range_mult",
        ] {
            assert!(
                !TIMECYCLE_VARS.iter().any(|v| v.name == omitted),
                "zero-reader/absent var {omitted} must remain omitted"
            );
        }
    }

    #[test]
    fn console_default_performs_zero_writes_across_entire_frame() {
        let mut frame = vec![0.42_f32; TIMECYCLE_VAR_COUNT];
        frame[655] = 0.75;
        frame[741] = 0.5;
        frame[1252] = 0.0;
        frame[1392] = -1.0;
        let snapshot = frame.clone();

        let cfg = TimecycleConfig::default();
        assert!(cfg.is_all_default());
        assert_eq!(apply_frame_overrides(&mut frame, &cfg), 0);
        for (a, b) in frame.iter().zip(&snapshot) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn scale_dials_respect_off_100pct_clamping_and_blackout_guards() {
        let noise = find_var("postfx_noise");
        let noise_size = find_var("postfx_noise_size");
        assert_eq!(apply_var_override(noise, 0.8, Some(0.0)), Some(0.0));
        assert_eq!(apply_var_override(noise_size, 1.0, Some(0.0)), Some(0.0));
        assert_eq!(apply_var_override(noise_size, 1.0, Some(0.5)), None);
        assert_eq!(apply_var_override(noise, 0.8, Some(1.0)), None);
        assert_eq!(apply_var_override(noise, 0.8, Some(2.0)), Some(1.6));
        assert_eq!(apply_var_override(noise, 12.0, Some(2.0)), Some(16.0));

        let ca1 = find_var("chrom_aberration_coeff");
        let ca2 = find_var("chrom_aberration_coeff2");
        assert_eq!(apply_var_override(ca1, 0.4, Some(0.0)), Some(0.0));
        assert_eq!(apply_var_override(ca1, -0.4, Some(0.5)), Some(-0.2));
        assert_eq!(apply_var_override(ca2, -0.8, Some(0.25)), Some(-0.2));
        assert_eq!(apply_var_override(ca1, 0.4, Some(1.0)), None);

        // Vignette blackout guard: gameplay values scale; scripted blackouts (> 5.0) pass through untouched!
        let vig = find_var("postfx_vignette_intensity");
        let vig_bloom = find_var("postfx_vignette_bloom_intensity");
        assert_eq!(apply_var_override(vig, 0.30, Some(0.0)), Some(0.0));
        assert_eq!(apply_var_override(vig, 0.40, Some(1.5)), Some(0.60));
        assert_eq!(apply_var_override(vig, 4.5, Some(1.5)), Some(5.0));
        assert_eq!(apply_var_override(vig, 5.01, Some(0.0)), None);
        assert_eq!(apply_var_override(vig, 3809.03, Some(0.0)), None);
        assert_eq!(apply_var_override(vig_bloom, 1.0, Some(0.5)), Some(0.5));
        assert_eq!(apply_var_override(vig_bloom, 10.0, Some(0.0)), None);
    }

    #[test]
    fn sentinel_and_non_finite_guards_never_corrupt_cutscenes_or_interiors() {
        let int_min = find_var("indirect_light_opt_reflection_roughness_cutoff_int_min");
        let slod_end = find_var("reflection_slod_range_end");
        let noise = find_var("postfx_noise");

        // Negative `-1.0` sentinels must remain untouched in High and Ultra.
        assert_eq!(apply_var_override(int_min, -1.0, Some(1.0)), None);
        assert_eq!(apply_var_override(int_min, -1.0, Some(2.0)), None);
        assert_eq!(apply_var_override(slod_end, -1.0, Some(2.0)), None);

        // Positive values below the tier floor are raised; values already above stay untouched.
        assert_eq!(apply_var_override(int_min, 0.30, Some(1.0)), Some(0.55));
        assert_eq!(apply_var_override(int_min, 0.30, Some(2.0)), Some(0.85));
        assert_eq!(apply_var_override(int_min, 0.90, Some(2.0)), None);
        assert_eq!(
            apply_var_override(slod_end, 1000.0, Some(1.0)),
            Some(2000.0)
        );
        assert_eq!(
            apply_var_override(slod_end, 1000.0, Some(2.0)),
            Some(3000.0)
        );

        // NaN / Inf inputs in either the frame slot or dial never write garbage.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(apply_var_override(noise, bad, Some(0.5)), None);
            assert_eq!(apply_var_override(noise, 0.5, Some(bad)), None);
            assert_eq!(apply_var_override(int_min, bad, Some(2.0)), None);
            assert_eq!(apply_var_override(int_min, 0.3, Some(bad)), None);
        }
    }

    #[test]
    fn bvh_falloff_scales_down_while_radius_and_lod_scale_up() {
        let mut frame = vec![1.0_f32; TIMECYCLE_VAR_COUNT];
        frame[123] = 1.0; // object angular falloff
        frame[124] = 1.0; // dummy_object angular falloff
        frame[125] = 0.0; // zero live value must remain 0.0
        frame[130] = 1.0; // vehicle radius
        frame[131] = 1.0; // ped radius
        frame[132] = 1.0; // vehicle lod
        frame[133] = 1.0; // ped lod

        let mut cfg = TimecycleConfig::default();
        cfg.set(TimecycleDial::RtBvhDistance, Some(1.0)); // High
        let n = apply_frame_overrides(&mut frame, &cfg);
        assert_eq!(n, 10); // 6 non-zero falloffs + 4 radius/lod
        assert!((frame[123] - 0.75).abs() < 1e-6);
        assert!((frame[124] - 0.75).abs() < 1e-6);
        assert_eq!(frame[125], 0.0);
        assert!((frame[130] - 1.5).abs() < 1e-6);
        assert!((frame[133] - 1.5).abs() < 1e-6);

        let mut frame_ultra = vec![1.0_f32; TIMECYCLE_VAR_COUNT];
        cfg.set(TimecycleDial::RtBvhDistance, Some(2.0)); // Ultra
        assert_eq!(apply_frame_overrides(&mut frame_ultra, &cfg), 11);
        for id in 123..=129 {
            assert!((frame_ultra[id] - 0.50).abs() < 1e-6, "id={id}");
        }
        for id in 130..=133 {
            assert!((frame_ultra[id] - 2.0).abs() < 1e-6, "id={id}");
        }
    }

    #[test]
    #[allow(clippy::approx_constant)]
    fn gi_water_and_slod_tiers_match_verified_contracts() {
        let mut frame = vec![1.0_f32; TIMECYCLE_VAR_COUNT];
        frame[41] = 3.0; // multibounce clamps at 3.142
        frame[1307] = 1.0; // cheap water forced off
        frame[1252] = 0.0; // 2nd refraction enabled only on Ultra
        frame[1271] = 1.0; // caustics scaled only on Ultra
        frame[1392] = -1.0; // slod_fade_range
        frame[1393] = -1.0; // slod_fade_power

        let mut cfg = TimecycleConfig::default();
        cfg.set(TimecycleDial::GiProbeBounce, Some(2.0));
        cfg.set(TimecycleDial::CrystalWater, Some(1.0)); // High
        cfg.set(TimecycleDial::SmoothSlodFade, Some(1.0)); // Smooth
        apply_frame_overrides(&mut frame, &cfg);

        assert!((frame[119] - 2.0).abs() < 1e-6);
        assert!((frame[120] - 2.0).abs() < 1e-6);
        assert!((frame[121] - 1.5).abs() < 1e-6);

        assert!((frame[41] - 3.142).abs() < 1e-6);
        assert_eq!(frame[1307], 0.0);
        assert_eq!(frame[1252], 0.0); // untouched on High
        assert_eq!(frame[1271], 1.0); // untouched on High
        assert_eq!(frame[1392], 0.5);
        assert_eq!(frame[1393], 4.0);
        assert!((frame[1335] - 1.15).abs() < 1e-6);
        assert!((frame[1336] - 1.15).abs() < 1e-6);

        // Upgrade Water to Ultra and SLOD to Extended.
        frame[1271] = 1.0;
        frame[1335] = 1.0;
        frame[1336] = 1.0;
        cfg.set(TimecycleDial::CrystalWater, Some(2.0));
        cfg.set(TimecycleDial::SmoothSlodFade, Some(2.0));
        apply_frame_overrides(&mut frame, &cfg);
        assert_eq!(frame[1252], 1.0);
        assert!((frame[1271] - 1.15).abs() < 1e-6);
        assert_eq!(frame[1392], 1.0);
        assert_eq!(frame[1393], 2.5);
        assert!((frame[1335] - 1.30).abs() < 1e-6);
        assert!((frame[1336] - 1.30).abs() < 1e-6);
    }

    #[test]
    fn refl_rough_cap_tiers_open_above_stock_series_x() {
        assert_eq!(TimecycleDial::refl_rough_cap_override(0), None);
        assert_eq!(
            TimecycleDial::refl_rough_cap_override(1),
            Some((0.55, 0.70))
        );
        assert_eq!(
            TimecycleDial::refl_rough_cap_override(2),
            Some((0.85, 1.00))
        );
        assert_eq!(TimecycleDial::refl_rough_cap_override(99), None);
    }

    #[test]
    fn csm_timecycle_vars_match_verified_retail_hashes_and_block_opti_downgrade() {
        assert_eq!(CSM_TIMECYCLE_VARS.len(), 4);
        assert_eq!(joaat32("dir_shadow_use_low_resolution"), 0x32EA_C1C2);
        assert_eq!(joaat32("dir_shadow_quality_override"), 0x86A3_B43E);
        assert_eq!(joaat32("dir_shadow_cascade0_scale"), 0x4F15_7E8D);
        assert_eq!(joaat32("dir_shadow_cascade2_scale"), 0x35BA_C6B0);
        for v in CSM_TIMECYCLE_VARS {
            assert!(usize::from(v.id) < TIMECYCLE_VAR_COUNT);
            assert_eq!(joaat32(v.name), v.hash);
        }

        // Stock (csm_res == 0): strict NO-OP with zero writes.
        let mut frame = vec![1.0_f32; TIMECYCLE_VAR_COUNT];
        frame[TC_DIR_SHADOW_USE_LOW_RES_ID] = 1.0;
        frame[TC_DIR_SHADOW_QUALITY_OVERRIDE_ID] = 2.0;
        frame[TC_DIR_SHADOW_CASCADE0_SCALE_ID] = 1.0;
        assert_eq!(apply_csm_timecycle_overrides(&mut frame, 0), 0);
        assert_eq!(frame[TC_DIR_SHADOW_USE_LOW_RES_ID], 1.0);
        assert_eq!(frame[TC_DIR_SHADOW_QUALITY_OVERRIDE_ID], 2.0);
        assert_eq!(frame[TC_DIR_SHADOW_CASCADE0_SCALE_ID], 1.0);

        // 2048: blocks OPTI_cascades_low_resolution & quality override, leaves C0 scale at 1.0.
        assert_eq!(apply_csm_timecycle_overrides(&mut frame, 2048), 2);
        assert_eq!(frame[TC_DIR_SHADOW_USE_LOW_RES_ID], 0.0);
        assert_eq!(frame[TC_DIR_SHADOW_QUALITY_OVERRIDE_ID], 0.0);
        assert_eq!(frame[TC_DIR_SHADOW_CASCADE0_SCALE_ID], 1.0);

        // 3072: also tightens C0 scale to 0.90x.
        frame[TC_DIR_SHADOW_USE_LOW_RES_ID] = 1.0;
        assert_eq!(apply_csm_timecycle_overrides(&mut frame, 3072), 2);
        assert_eq!(frame[TC_DIR_SHADOW_USE_LOW_RES_ID], 0.0);
        assert!((frame[TC_DIR_SHADOW_CASCADE0_SCALE_ID] - 0.90).abs() < 1e-6);

        // 4096: tightens C0 scale to 0.85x; negative sentinels stay untouched.
        frame[TC_DIR_SHADOW_CASCADE0_SCALE_ID] = -1.0;
        assert_eq!(apply_csm_timecycle_overrides(&mut frame, 4096), 0);
        assert_eq!(frame[TC_DIR_SHADOW_CASCADE0_SCALE_ID], -1.0);
        frame[TC_DIR_SHADOW_CASCADE0_SCALE_ID] = 1.0;
        assert_eq!(apply_csm_timecycle_overrides(&mut frame, 4096), 1);
        assert!((frame[TC_DIR_SHADOW_CASCADE0_SCALE_ID] - 0.85).abs() < 1e-6);
    }
}
