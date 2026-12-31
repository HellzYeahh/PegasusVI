//! Clean-room PegasusVI DXR 1.2 Opacity Micromap (`OC1_4_STATE` OMM) & Tier-0 `FORCE_OPAQUE` engine.
//!
//! Architecture:
//! 1. **Material Linkage:**
//!    - Primary: lockstep paired detours (`0x04EE_0570` `hit_record` + `0x04EE_0430` `bvh_geometry`)
//!      record compact [`HitGeomMeta`] keyed by `(ib_gpu, vb_gpu)`.
//!    - Secondary: TLAS observer scans `(blas_addr, contrib, instance_mask)` against the live
//!      116-byte `grcRtHitRecord` table (`*qword [0x1484063D8]`, `u16 [0x14840D918]`), catching
//!      static rehydrated `0x14` BLASes, tracking `(instance_mask & 0xA0) != 0`, and flagging
//!      `multi_material = true` whenever two instances bind differing materials to the same BLAS.
//! 2. **Iron Zero-Regression Safety Gates:**
//!    - Never OMM / never `FORCE_OPAQUE` when `(flags0 & 0x3DA00) != 0` (glass/water/decals/emissive),
//!      `multi_material == true`, or `(flags1 & 0x20) != 0` (projected shadow cards).
//!    - Class-3 shadow parity guard: never emit `TRANSPARENT (0)` when `(flags0 & 7) == 3`;
//!      emit `UNKNOWN_TRANSPARENT (2)` instead so `RTShadowTrace32*` stays bit-exact.
//!    - Non-class-3 shadow-masked guard: when `(instance_mask & 0xA0) != 0` and `(flags0 & 7) != 3`,
//!      never emit `OPAQUE (1)` or `FORCE_OPAQUE` (emit `UNKNOWN_OPAQUE (3)` instead).
//!    - Streamed mip readiness guard: only bake when `min(width, height) >= 64`; retry once a
//!      stub mip promotes to full resolution.
//! 3. **Two-Tier Rollout & Multi-Hardware Scaling:**
//!    - Priority #1: Dynamic wind-animated foliage (`0x0b` initial build -> cached `Arc<OmmEntry>`
//!      reused across ALL `0x2b` `PERFORM_UPDATE` refits with zero per-frame OMM rebaking).
//!    - Priority #2: Static rehydrated `BlasVault` BLASes (`0x14`), upgraded once TLAS confirms
//!      unique material + resident mip `>= 64`, and parked atomically in `BlasVault`.
//!    - Zero-stall GPU summary polling promotes 100%-opaque alpha-tested geometries to Tier-0
//!      `D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE` (0 VRAM; works on DXR 1.1 GPUs too) and
//!      self-prunes high-unknown geometries so VRAM is spent strictly where RT cores benefit.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;
use windows::core::Interface;

use super::compute::MOST_GROUPS;
use super::device::{Setup, buffer};
use super::memory::SlabLease;
use super::omm_abi::*;
use super::tallies::TIER;
use crate::descriptor::{OmmViewAccess, OmmViewProbe};
use crate::host::{HostList, transition};
use crate::resident::Pressure;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// Precompiled wave-size-agnostic SM 6.6 OMM baker for 1M portable descriptor heaps (`1_000_000`).
pub(super) const OMM_BAKE_1M_DXIL: &[u8] = include_bytes!("omm_bake_1m_cs66.dxil");
/// Precompiled wave-size-agnostic SM 6.6 OMM baker for 2M uncapped descriptor heaps (`2_097_152`).
pub(super) const OMM_BAKE_2M_DXIL: &[u8] = include_bytes!("omm_bake_2m_cs66.dxil");

/// Special surface mask in `grcRtHitRecord::flags0` (`+0x00`): glass, water, decals, emissive.
pub(crate) const SPECIAL_SURFACE_MASK: u32 = 0x3DA00;
/// World-space projected shadow card bit in `grcRtHitRecord::flags1` (`+0x04`).
pub(crate) const SHADOW_CARD_FLAG: u32 = 0x20;
/// Low 3-bit material class mask in `flags0`.
pub(crate) const CLASS_MASK: u32 = 0x7;
/// Material class `3` commits unconditionally in `RTShadowTrace32*` when `(flags1 & 0x20) == 0`.
pub(crate) const CLASS_SHADOW_UNCONDITIONAL: u32 = 3;
/// Shadow-trace instance mask used by `RTShadowTrace32*`.
pub(crate) const SHADOW_INSTANCE_MASK: u8 = 0xA0;

/// `grcRtHitRecord` byte stride in RAGE's live hit-record table.
pub(crate) const HIT_RECORD_STRIDE: usize = 116;

/// Maximum triangles in a single geometry eligible for OMM baking (bounds worst-case OMM array).
const MAX_OMM_TRIS_PER_GEOM: u32 = 262_144;
/// Minimum triangles in a geometry before allocating an OMM array (tiny 1–3 tri quads still run
/// lightweight Tier-0 `FORCE_OPAQUE` classification when eligible, or OMM if >= 4 tris).
const MIN_OMM_TRIS_PER_GEOM: u32 = 4;

/// Maximum new GPU OMM bakes permitted across an entire rendered frame (all `built()` and
/// `rehydrated()` calls combined) so city driving never slams `>4 ms` of inline RT rebuilds onto
/// one frame.
pub(super) const MAX_OMM_BAKES_PER_FRAME: u32 = 4;
/// Maximum newly baked OMM triangles per frame (the first bake of a frame is always allowed even
/// if a single tree exceeds this threshold, preventing starvation while capping batch spikes).
pub(super) const MAX_OMM_BAKE_TRIS_PER_FRAME: u32 = 16_384;
/// Maximum deferred static `0x14` BLAS OMM upgrades per frame across all `built()` calls.
pub(super) const MAX_STATIC_UPGRADES_PER_FRAME: u32 = 2;
/// Maximum dynamic `0x2b` wind-foliage BLAS OMM upgrades per frame across all `built()` calls.
pub(super) const MAX_DYNAMIC_UPGRADES_PER_FRAME: u32 = 2;
/// Minimum `0x2b` refits a dynamic BLAS must survive before qualifying for a new GPU OMM bake,
/// filtering out transient/churning LOD meshes while reusing existing cache hits immediately.
pub(super) const DYNAMIC_MATURITY_REFITS: u32 = 8;
/// Frames an evicted `OmmCacheKey` remains on cooldown before a new GPU OMM bake is permitted,
/// eliminating evict-and-immediately-rebuild thrashing loops.
const EVICTION_COOLDOWN_FRAMES: u64 = 300;
/// Hysteresis low-water percentage (85%) evicted down to when VRAM cap is exceeded.
const EVICTION_LOW_WATER_PCT: u64 = 85;
/// Maximum 0-VRAM `DECISION_PLAIN` / `DECISION_FORCE_OPAQUE` negative/positive cache entries.
const MAX_DECISION_CACHE_ENTRIES: usize = 32_768;
/// Maximum eviction cooldown entries tracked before pruning expired entries.
const MAX_COOLDOWN_ENTRIES: usize = 16_384;

// =================================================================================================
// 1. Telemetry Counters
// =================================================================================================

static OMM_ARRAYS_BUILT: AtomicU64 = AtomicU64::new(0);
static OMM_TRIS_BAKED: AtomicU64 = AtomicU64::new(0);
static OMM_REUSED_REFITS: AtomicU64 = AtomicU64::new(0);
static OMM_SPECIAL_OPAQUE: AtomicU64 = AtomicU64::new(0);
static OMM_SPECIAL_TRANSPARENT: AtomicU64 = AtomicU64::new(0);
static OMM_UNKNOWN_FALLBACK: AtomicU64 = AtomicU64::new(0);
static OMM_SKIPPED_NONALPHA: AtomicU64 = AtomicU64::new(0);
static OMM_SKIPPED_SHADOWCARD: AtomicU64 = AtomicU64::new(0);
static OMM_SKIPPED_MULTIMAT: AtomicU64 = AtomicU64::new(0);
static OMM_SKIPPED_LOWMIP: AtomicU64 = AtomicU64::new(0);
static OMM_FORCE_OPAQUE_PROMOTED: AtomicU64 = AtomicU64::new(0);
static OMM_VRAM_BYTES: AtomicU64 = AtomicU64::new(0);
static OMM_STATIC_UPGRADES: AtomicU64 = AtomicU64::new(0);
static OMM_DYNAMIC_UPGRADES: AtomicU64 = AtomicU64::new(0);
static OMM_PLAIN_REVERTS: AtomicU64 = AtomicU64::new(0);
static OMM_EVICTIONS: AtomicU64 = AtomicU64::new(0);
static OMM_INVALID_TRIS: AtomicU64 = AtomicU64::new(0);
static OMM_BAKED_CLASS3: AtomicU64 = AtomicU64::new(0);
static OMM_BAKED_FORBID_OPAQUE: AtomicU64 = AtomicU64::new(0);

/// Telemetry snapshot for `rt/report.rs` and `resident::per_second_report()`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OmmTelemetry {
    pub(crate) omm_arrays_built: u64,
    pub(crate) omm_tris_baked: u64,
    pub(crate) omm_reused_refits: u64,
    pub(crate) omm_special_opaque: u64,
    pub(crate) omm_special_transparent: u64,
    pub(crate) omm_unknown_fallback: u64,
    pub(crate) omm_skipped_nonalpha: u64,
    pub(crate) omm_skipped_shadowcard: u64,
    pub(crate) omm_skipped_multimat: u64,
    pub(crate) omm_skipped_lowmip: u64,
    pub(crate) force_opaque_promoted: u64,
    pub(crate) omm_vram_bytes: u64,
    pub(crate) static_upgrades: u64,
    pub(crate) dynamic_upgrades: u64,
    pub(crate) plain_reverts: u64,
    pub(crate) evictions: u64,
    pub(crate) invalid_tris: u64,
    pub(crate) baked_class3: u64,
    pub(crate) baked_forbid_opaque: u64,
}

pub(crate) fn telemetry() -> OmmTelemetry {
    OmmTelemetry {
        omm_arrays_built: OMM_ARRAYS_BUILT.load(Ordering::Relaxed),
        omm_tris_baked: OMM_TRIS_BAKED.load(Ordering::Relaxed),
        omm_reused_refits: OMM_REUSED_REFITS.load(Ordering::Relaxed),
        omm_special_opaque: OMM_SPECIAL_OPAQUE.load(Ordering::Relaxed),
        omm_special_transparent: OMM_SPECIAL_TRANSPARENT.load(Ordering::Relaxed),
        omm_unknown_fallback: OMM_UNKNOWN_FALLBACK.load(Ordering::Relaxed),
        omm_skipped_nonalpha: OMM_SKIPPED_NONALPHA.load(Ordering::Relaxed),
        omm_skipped_shadowcard: OMM_SKIPPED_SHADOWCARD.load(Ordering::Relaxed),
        omm_skipped_multimat: OMM_SKIPPED_MULTIMAT.load(Ordering::Relaxed),
        omm_skipped_lowmip: OMM_SKIPPED_LOWMIP.load(Ordering::Relaxed),
        force_opaque_promoted: OMM_FORCE_OPAQUE_PROMOTED.load(Ordering::Relaxed),
        omm_vram_bytes: OMM_VRAM_BYTES.load(Ordering::Relaxed),
        static_upgrades: OMM_STATIC_UPGRADES.load(Ordering::Relaxed),
        dynamic_upgrades: OMM_DYNAMIC_UPGRADES.load(Ordering::Relaxed),
        plain_reverts: OMM_PLAIN_REVERTS.load(Ordering::Relaxed),
        evictions: OMM_EVICTIONS.load(Ordering::Relaxed),
        invalid_tris: OMM_INVALID_TRIS.load(Ordering::Relaxed),
        baked_class3: OMM_BAKED_CLASS3.load(Ordering::Relaxed),
        baked_forbid_opaque: OMM_BAKED_FORBID_OPAQUE.load(Ordering::Relaxed),
    }
}

#[inline]
pub(super) fn note_dynamic_upgrade() {
    OMM_DYNAMIC_UPGRADES.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(super) fn note_reused_refit(count: u64) {
    if count > 0 {
        OMM_REUSED_REFITS.fetch_add(count, Ordering::Relaxed);
    }
}

// =================================================================================================
// 2. Multi-Hardware Runtime Policy (NVIDIA / AMD / Intel, Tier 1.1 & 1.2)
// =================================================================================================

/// Runtime OMM + Tier-0 `FORCE_OPAQUE` configuration derived from live hardware probes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OmmPolicy {
    /// True when hardware `OPACITY_MICROMAP_ARRAY` + `OMM_TRIANGLES` baking is enabled.
    pub(crate) omm_enabled: bool,
    /// True when new GPU OMM array bakes are allowed (paused cleanly under `SoftCapped`+ local
    /// VRAM pressure so existing OMMs stay resident without eviction thrash).
    pub(crate) allow_new_omm_bakes: bool,
    /// True when Tier-0 `FORCE_OPAQUE` classification & promotion is enabled (DXR 1.1+!).
    pub(crate) force_opaque_enabled: bool,
    /// Subdivision level (`2` = 16, `3` = 64, `4` = 256 micro-tris/triangle).
    pub(crate) subdiv_level: u32,
    /// Maximum VRAM budget for cached OMM arrays + index buffers (bytes).
    pub(crate) budget_bytes: u64,
}

/// Pure multi-hardware OMM policy calculation (unit-tested across all GPU tiers and VRAM/commit
/// pressure states).
#[allow(clippy::too_many_arguments)]
pub(crate) fn omm_policy_for(
    rt_tier: u64,
    max_shader_model: u32,
    is_nvidia: bool,
    dedicated_vram: u64,
    low_vram_active: bool,
    pressure: Pressure,
    omm_toggle: bool,
    omm_explicit: Option<bool>,
    force_opaque_toggle: bool,
    subdiv_override: Option<u32>,
    budget_mb_override: Option<u64>,
) -> OmmPolicy {
    let can_run_baker = rt_tier >= 11 && max_shader_model >= 0x66;
    let force_opaque_enabled = can_run_baker && force_opaque_toggle;

    // DXR 1.2 OMM traversal via existing `cs_6_6` shaders is hardware-verified on NVIDIA Tier 1.2.
    // On non-NVIDIA Tier 1.2 GPUs (e.g. RDNA 4), stay conservative (Tier-0 FORCE_OPAQUE only)
    // unless the user explicitly opts in via `PEGASUS_RT_OMM=1`.
    let vendor_allowed = is_nvidia || omm_explicit == Some(true);
    let hw_omm_capable =
        rt_tier >= D3D12_RAYTRACING_TIER_1_2 as u64 && max_shader_model >= 0x66 && vendor_allowed;

    if !hw_omm_capable || !omm_toggle {
        return OmmPolicy {
            omm_enabled: false,
            allow_new_omm_bakes: false,
            force_opaque_enabled,
            subdiv_level: subdiv_override.unwrap_or(2).clamp(2, 4),
            budget_bytes: 0,
        };
    }

    // Scale OMM budget across GPU tiers instead of a single fixed 256 MiB cap so 24-32 GB cards
    // avoid long-session LRU thrashing while 8-16 GB cards stay compact.
    let (base_budget_mb, default_subdiv) = if low_vram_active || dedicated_vram < 10 * GIB {
        (0u64, 2u32)
    } else if dedicated_vram < 14 * GIB {
        (96u64, 2u32)
    } else if dedicated_vram < 20 * GIB {
        (160u64, 2u32)
    } else if dedicated_vram < 28 * GIB {
        (384u64, 3u32)
    } else {
        (512u64, 3u32)
    };

    let raw_budget_mb = budget_mb_override.unwrap_or(base_budget_mb);
    let (scaled_budget_bytes, allow_new_omm_bakes) = match pressure {
        Pressure::Normal => (raw_budget_mb * MIB, raw_budget_mb > 0),
        Pressure::SoftCapped => ((raw_budget_mb / 2) * MIB, false),
        Pressure::PriorityDowngrade | Pressure::EmergencyEvict => (0, false),
    };

    OmmPolicy {
        omm_enabled: scaled_budget_bytes > 0,
        allow_new_omm_bakes,
        force_opaque_enabled,
        subdiv_level: subdiv_override.unwrap_or(default_subdiv).clamp(2, 4),
        budget_bytes: scaled_budget_bytes,
    }
}

/// Disables mid-RT OMM / Tier-0 `FORCE_OPAQUE` compute baking strictly under conservative RT-safe
/// mode (AMD RDNA 2 or Intel Arc) so neither driver dispatches L0-`shared_scratch` UAV atomics
/// or switches descriptor heaps mid-RT-build. Leaves NVIDIA, RDNA 3, and RDNA 4 untouched.
#[inline]
pub(crate) const fn apply_rt_safe_omm_policy(policy: OmmPolicy, rt_safe: bool) -> OmmPolicy {
    if rt_safe {
        OmmPolicy {
            omm_enabled: false,
            allow_new_omm_bakes: false,
            force_opaque_enabled: false,
            subdiv_level: policy.subdiv_level,
            budget_bytes: 0,
        }
    } else {
        policy
    }
}

/// Compatibility alias for RDNA 2 RT-safe OMM policy tests.
#[cfg(test)]
#[inline]
pub(crate) const fn apply_rdna2_rt_safe_omm_policy(
    policy: OmmPolicy,
    rdna2_rt_safe: bool,
) -> OmmPolicy {
    apply_rt_safe_omm_policy(policy, rdna2_rt_safe)
}

/// Live hardware policy respecting DXR tier, SM 6.6 support, VRAM tier, pressure, and env toggles.
pub(crate) fn active_policy() -> OmmPolicy {
    let rt_tier = TIER.load(Ordering::Relaxed);
    let max_sm = crate::agility12::max_shader_model();
    let (is_nvidia, dedicated) =
        crate::host::host_if_made().map_or((false, 0), |h| (h.is_nvidia(), h.card_memory_bytes()));
    let policy = omm_policy_for(
        rt_tier,
        max_sm,
        is_nvidia,
        dedicated,
        crate::low_vram::is_active(),
        crate::resident::vram_pressure(),
        crate::perf_flags::opt_rt_omm(),
        crate::perf_flags::rt_omm_explicit(),
        crate::perf_flags::opt_rt_force_opaque(),
        crate::perf_flags::rt_omm_subdiv_override(),
        crate::perf_flags::rt_omm_budget_mb_override(),
    );
    apply_rt_safe_omm_policy(policy, crate::host::Host::rt_safe_enabled())
}

// =================================================================================================
// 3. Verified `grcRtHitRecord` Material Metadata & Iron Safety Gates
// =================================================================================================

/// Compact material metadata extracted from a 116-byte `grcRtHitRecord`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HitGeomMeta {
    pub(crate) flags0: u32,
    pub(crate) flags1: u32,
    pub(crate) uv_vb_srv: u32,
    pub(crate) alpha_tex_srv: u32,
    pub(crate) uv_xform: [f32; 4],
    pub(crate) alpha_cutoff: f32,
    pub(crate) multi_material: bool,
    pub(crate) shadow_masked: bool,
}

impl HitGeomMeta {
    /// Decodes a raw 116-byte `grcRtHitRecord` verified against `game_scarlett_master.exe`
    /// (`0x04EE_0570` and `6d7fe7745ab9c6d8.compute.hlsl`).
    pub(crate) fn from_raw_record(raw: &[u8; HIT_RECORD_STRIDE]) -> Self {
        let u32_at = |off: usize| u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
        let f32_at = |off: usize| f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
        Self {
            flags0: u32_at(0x00),
            flags1: u32_at(0x04),
            uv_vb_srv: u32_at(0x10) & 0x07FF_FFFF,
            alpha_tex_srv: u32_at(0x34) & 0x07FF_FFFF,
            uv_xform: [f32_at(0x44), f32_at(0x48), f32_at(0x4C), f32_at(0x50)],
            alpha_cutoff: f32_at(0x54),
            multi_material: false,
            shadow_masked: false,
        }
    }

    /// True if two records describe identical alpha-test / UV-sampling material parameters.
    pub(crate) fn material_eq(&self, other: &Self) -> bool {
        self.flags0 == other.flags0
            && self.flags1 == other.flags1
            && self.uv_vb_srv == other.uv_vb_srv
            && self.alpha_tex_srv == other.alpha_tex_srv
            && self.uv_xform[0].to_bits() == other.uv_xform[0].to_bits()
            && self.uv_xform[1].to_bits() == other.uv_xform[1].to_bits()
            && self.uv_xform[2].to_bits() == other.uv_xform[2].to_bits()
            && self.uv_xform[3].to_bits() == other.uv_xform[3].to_bits()
            && self.alpha_cutoff.to_bits() == other.alpha_cutoff.to_bits()
    }

    /// Deterministic 64-bit FNV-1a signature over the alpha-testing material state.
    pub(crate) fn material_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u32| {
            h ^= u64::from(v);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(self.flags0);
        mix(self.flags1);
        mix(self.uv_vb_srv);
        mix(self.alpha_tex_srv);
        for f in self.uv_xform {
            mix(f.to_bits());
        }
        mix(self.alpha_cutoff.to_bits());
        mix(u32::from(self.shadow_masked));
        h
    }
}

/// Computes conservative `(t_lo, t_hi)` thresholds covering both `0.1f` and `alpha_cutoff`,
/// widened with a soft-alpha safety floor (`t_hi >= 0.55`) so semi-transparent hair/fur/soft
/// cards never falsely fold to `OPAQUE (1)` while solid cutout leaves (`alpha ~ 0.95..1.0`)
/// and open sky gaps (`alpha ~ 0.0..0.02`) still hard-resolve in RT cores.
pub(crate) fn conservative_thresholds(alpha_cutoff: f32) -> (f32, f32) {
    let base = 0.1f32;
    let (raw_lo, raw_hi) = if alpha_cutoff.is_finite() && alpha_cutoff > 0.0 && alpha_cutoff < 1.0 {
        (base.min(alpha_cutoff), base.max(alpha_cutoff))
    } else {
        (base, base)
    };
    let t_lo = (raw_lo - 0.02).max(0.01);
    let t_hi = (raw_hi + 0.05).max(0.55).min(0.99);
    (t_lo, t_hi)
}

/// Outcome of applying all iron zero-regression safety gates to a geometry's material metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Eligibility {
    SkipAlreadyOpaque,
    SkipMultiMat,
    SkipSpecialSurface,
    SkipShadowCard,
    SkipNonAlpha,
    Eligible {
        is_class3: bool,
        forbid_opaque: bool,
        t_lo: f32,
        t_hi: f32,
    },
}

/// Pure iron-guard eligibility check (unit-tested against every forbidden flag combination).
pub(crate) fn check_eligibility(meta: &HitGeomMeta, geom_already_opaque: bool) -> Eligibility {
    if geom_already_opaque {
        return Eligibility::SkipAlreadyOpaque;
    }
    if meta.multi_material {
        return Eligibility::SkipMultiMat;
    }
    if (meta.flags0 & SPECIAL_SURFACE_MASK) != 0 {
        return Eligibility::SkipSpecialSurface;
    }
    if (meta.flags1 & SHADOW_CARD_FLAG) != 0 {
        return Eligibility::SkipShadowCard;
    }
    if meta.alpha_tex_srv == 0 || meta.uv_vb_srv == 0 {
        return Eligibility::SkipNonAlpha;
    }
    if !meta.uv_xform.iter().all(|f| f.is_finite()) {
        return Eligibility::SkipNonAlpha;
    }
    let is_class3 = (meta.flags0 & CLASS_MASK) == CLASS_SHADOW_UNCONDITIONAL;
    let forbid_opaque = meta.shadow_masked && !is_class3;
    let (t_lo, t_hi) = conservative_thresholds(meta.alpha_cutoff);
    Eligibility::Eligible {
        is_class3,
        forbid_opaque,
        t_lo,
        t_hi,
    }
}

// =================================================================================================
// 4. Primary Paired Hooks & Secondary TLAS Observer
// =================================================================================================

const MAX_GEOM_META_ENTRIES: usize = 65_536;

thread_local! {
    /// Lockstep thread-local handoff from `0x04EE_0570` (`hit_record`) to `0x04EE_0430` (`bvh_geometry`).
    static PENDING_HIT_META: Cell<Option<(usize, HitGeomMeta)>> = const { Cell::new(None) };
}

/// Primary geometry material map keyed by `(ib_gpu, vb_gpu)`.
static GEOM_META: RwLock<Option<HashMap<(u64, u64), HitGeomMeta>>> = RwLock::new(None);

/// Registered title virtual addresses of the global `grcRtHitRecord` table pointer (`0x1484063D8`)
/// and `u16` entry count (`0x14840D918`). Zero until registered on verified builds.
static HIT_TABLE_PTR_ADDR: AtomicUsize = AtomicUsize::new(0);
static HIT_TABLE_COUNT_ADDR: AtomicUsize = AtomicUsize::new(0);

/// Registers the verified retail addresses of `*qword [0x1484063D8]` and `u16 [0x14840D918]`.
pub fn register_hit_record_table(table_ptr_addr: usize, count_addr: usize) {
    HIT_TABLE_PTR_ADDR.store(table_ptr_addr, Ordering::Release);
    HIT_TABLE_COUNT_ADDR.store(count_addr, Ordering::Release);
    tracing::info!(
        table_ptr = format_args!("{table_ptr_addr:#x}"),
        count_ptr = format_args!("{count_addr:#x}"),
        "rt omm: registered verified grcRtHitRecord table globals"
    );
}

/// Called from `apps/pegasus/src/heap_feed_bridge.rs` (`hook_hit_record_build`, `0x04EE_0570`)
/// right after the original populates the 116-byte `grcRtHitRecord` at `raw`.
#[inline]
pub fn record_hit_record_tls(drawable_geom: usize, raw: &[u8; HIT_RECORD_STRIDE]) {
    if drawable_geom == 0 {
        return;
    }
    let meta = HitGeomMeta::from_raw_record(raw);
    PENDING_HIT_META.with(|cell| cell.set(Some((drawable_geom, meta))));
}

/// Called from `apps/pegasus/src/stream_buffers.rs` (`hook_bvh_drawable_geometry`, `0x04EE_0430`)
/// right after `ib_gpu` and `vb_gpu` are written into `out_desc`.
#[inline]
pub fn pair_bvh_geometry(drawable_geom: usize, ib_gpu: u64, vb_gpu: u64) {
    let Some((pending_geom, meta)) = PENDING_HIT_META.with(|cell| cell.take()) else {
        return;
    };
    if pending_geom != drawable_geom || vb_gpu == 0 {
        return;
    }
    record_geom_meta(ib_gpu, vb_gpu, meta);
}

/// Inserts or merges `HitGeomMeta` for `(ib_gpu, vb_gpu)` into the primary map.
/// If two calls bind differing materials to the same `(ib_gpu, vb_gpu)`, sets `multi_material = true`.
/// Uses a read-lock fast path so steady-state repeated geometries never contend on the write lock.
pub(crate) fn record_geom_meta(ib_gpu: u64, vb_gpu: u64, meta: HitGeomMeta) {
    {
        let rguard = GEOM_META.read().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = rguard.as_ref().and_then(|m| m.get(&(ib_gpu, vb_gpu)))
            && (existing.multi_material || existing.material_eq(&meta))
        {
            return;
        }
    }
    let mut guard = GEOM_META.write().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(|| HashMap::with_capacity(4096));
    if map.len() >= MAX_GEOM_META_ENTRIES && !map.contains_key(&(ib_gpu, vb_gpu)) {
        // Bound memory cleanly without dropping active multi-material flags.
        map.retain(|_, v| v.multi_material);
    }
    match map.get_mut(&(ib_gpu, vb_gpu)) {
        Some(existing) => {
            if !existing.material_eq(&meta) {
                existing.multi_material = true;
            }
        }
        None => {
            map.insert((ib_gpu, vb_gpu), meta);
        }
    }
}

/// Looks up primary paired `HitGeomMeta` by `(ib_gpu, vb_gpu)`.
pub(crate) fn lookup_geom_meta(ib_gpu: u64, vb_gpu: u64) -> Option<HitGeomMeta> {
    let guard = GEOM_META.read().unwrap_or_else(|e| e.into_inner());
    guard.as_ref()?.get(&(ib_gpu, vb_gpu)).copied()
}

/// Per-BLAS TLAS-observed material state (catches static `0x14` & dynamic `0x2b` BLASes and detects `multi_material`).
#[derive(Clone, Debug)]
pub(crate) struct ObservedBlasMeta {
    pub(crate) geoms: Vec<HitGeomMeta>,
    pub(crate) multi_material: bool,
    pub(crate) shadow_masked: bool,
    pub(crate) needs_plain_revert: bool,
    pub(crate) static_upgrade_queued: bool,
    pub(crate) dynamic_upgrade_tried: bool,
    pub(crate) skips_counted: bool,
    /// Number of `0x2b` refits observed on this BLAS (lock-free atomic under read lock).
    pub(crate) refit_count: Arc<AtomicU32>,
}

/// Geometry count + non-opaque bitmask registered for each live BLAS so the TLAS observer knows
/// how many consecutive `grcRtHitRecord`s belong to `blas_name` and which geometries were
/// originally non-opaque (matching `plan_blas_omm`'s exact material signature!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BlasShape {
    pub(super) geom_count: u16,
    pub(super) has_non_opaque: bool,
    /// Bit `g` (for `g < 64`) is 1 iff geometry `g` was originally non-opaque before `FORCE_OPAQUE`.
    pub(super) non_opaque_mask: u64,
    pub(super) is_static: bool,
    pub(super) omm_or_forced: bool,
    pub(super) material_sig: u64,
}

/// Computes the exact eligible-geometry material signature matching `plan_blas_omm`.
fn eligible_material_sig(geoms: &[HitGeomMeta], non_opaque_mask: u64) -> u64 {
    let mut sig = 0u64;
    for (g_idx, m) in geoms.iter().enumerate() {
        let was_non_opaque = if g_idx < 64 {
            (non_opaque_mask & (1u64 << g_idx)) != 0
        } else {
            true
        };
        if !was_non_opaque {
            continue;
        }
        if matches!(check_eligibility(m, false), Eligibility::Eligible { .. }) {
            sig ^= m.material_hash().rotate_left((g_idx as u32) & 31);
        }
    }
    sig
}

/// Increments the refit maturity counter for dynamic BLAS `blas_name` under the read lock only
/// (zero write-lock contention on hot `0x2b` refits).
pub(super) fn note_dynamic_refit(blas_name: u64) -> u32 {
    let guard = BLAS_OBSERVED.read().unwrap_or_else(|e| e.into_inner());
    let Some(obs) = guard.as_ref().and_then(|m| m.get(&blas_name)) else {
        return 0;
    };
    obs.refit_count
        .fetch_add(1, Ordering::Relaxed)
        .saturating_add(1)
}

/// True if dynamic BLAS `blas_name` has survived [`DYNAMIC_MATURITY_REFITS`], has TLAS-observed
/// eligible non-opaque material metadata, and has not yet attempted its one-time OMM upgrade.
pub(super) fn has_pending_dynamic_upgrade(blas_name: u64) -> bool {
    let guard = BLAS_OBSERVED.read().unwrap_or_else(|e| e.into_inner());
    let Some(obs) = guard.as_ref().and_then(|m| m.get(&blas_name)) else {
        return false;
    };
    !obs.dynamic_upgrade_tried
        && !obs.multi_material
        && !obs.needs_plain_revert
        && obs.refit_count.load(Ordering::Relaxed) >= DYNAMIC_MATURITY_REFITS
        && obs
            .geoms
            .iter()
            .any(|m| matches!(check_eligibility(m, false), Eligibility::Eligible { .. }))
}

/// Global per-frame OMM bake & upgrade rate limiter (amortizes work across frames so driving
/// never piles `>4 ms` of inline RT builds onto a single frame).
#[derive(Debug, Default)]
pub(super) struct FrameOmmBudget {
    frame: u64,
    bakes: u32,
    bake_tris: u32,
    static_upgrades: u32,
    dynamic_upgrades: u32,
}

impl FrameOmmBudget {
    fn sync_frame(&mut self, frame: u64) {
        if self.frame != frame {
            self.frame = frame;
            self.bakes = 0;
            self.bake_tris = 0;
            self.static_upgrades = 0;
            self.dynamic_upgrades = 0;
        }
    }

    pub(super) fn has_bake_room(&mut self, frame: u64) -> bool {
        self.sync_frame(frame);
        self.bakes < MAX_OMM_BAKES_PER_FRAME
            && (self.bakes == 0 || self.bake_tris < MAX_OMM_BAKE_TRIS_PER_FRAME)
    }

    pub(super) fn try_take_bake(&mut self, frame: u64, tri_count: u32) -> bool {
        self.sync_frame(frame);
        if self.bakes >= MAX_OMM_BAKES_PER_FRAME {
            return false;
        }
        if self.bakes > 0 && self.bake_tris.saturating_add(tri_count) > MAX_OMM_BAKE_TRIS_PER_FRAME
        {
            return false;
        }
        self.bakes += 1;
        self.bake_tris = self.bake_tris.saturating_add(tri_count);
        true
    }

    pub(super) fn remaining_static_upgrades(&mut self, frame: u64) -> usize {
        self.sync_frame(frame);
        MAX_STATIC_UPGRADES_PER_FRAME.saturating_sub(self.static_upgrades) as usize
    }

    pub(super) fn consume_static_upgrade(&mut self, frame: u64) {
        self.sync_frame(frame);
        self.static_upgrades = self.static_upgrades.saturating_add(1);
    }

    pub(super) fn can_take_dynamic_upgrade(&mut self, frame: u64) -> bool {
        self.sync_frame(frame);
        self.dynamic_upgrades < MAX_DYNAMIC_UPGRADES_PER_FRAME
    }

    pub(super) fn consume_dynamic_upgrade(&mut self, frame: u64) {
        self.sync_frame(frame);
        self.dynamic_upgrades = self.dynamic_upgrades.saturating_add(1);
    }
}

static FRAME_OMM_BUDGET: Mutex<FrameOmmBudget> = Mutex::new(FrameOmmBudget {
    frame: u64::MAX,
    bakes: 0,
    bake_tris: 0,
    static_upgrades: 0,
    dynamic_upgrades: 0,
});

pub(super) fn has_frame_bake_room() -> bool {
    let frame = crate::frame::frame_index();
    FRAME_OMM_BUDGET
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .has_bake_room(frame)
}

fn try_take_frame_bake(tri_count: u32) -> bool {
    let frame = crate::frame::frame_index();
    FRAME_OMM_BUDGET
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .try_take_bake(frame, tri_count)
}

pub(super) fn remaining_static_upgrades_this_frame() -> usize {
    let frame = crate::frame::frame_index();
    FRAME_OMM_BUDGET
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remaining_static_upgrades(frame)
}

pub(super) fn consume_static_upgrade_this_frame() {
    let frame = crate::frame::frame_index();
    FRAME_OMM_BUDGET
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .consume_static_upgrade(frame);
}

pub(super) fn can_take_dynamic_upgrade_this_frame() -> bool {
    let frame = crate::frame::frame_index();
    FRAME_OMM_BUDGET
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .can_take_dynamic_upgrade(frame)
}

pub(super) fn consume_dynamic_upgrade_this_frame() {
    let frame = crate::frame::frame_index();
    FRAME_OMM_BUDGET
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .consume_dynamic_upgrade(frame);
}

/// Re-queues a static `0x14` BLAS upgrade at the back of `PENDING_STATIC_UPGRADE` when deferred by
/// the per-frame bake budget so it upgrades smoothly on a subsequent frame.
pub(super) fn requeue_static_upgrade(blas_name: u64) {
    const MAX_UPGRADE_QUEUE: usize = 512;
    let mut q = PENDING_STATIC_UPGRADE
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if q.len() < MAX_UPGRADE_QUEUE {
        q.push_back(blas_name);
    }
}

/// Marks dynamic BLAS `blas_name` as having attempted its one-time OMM upgrade (or leaves false
/// if a retry is desired later after mip promotion).
pub(super) fn mark_dynamic_upgrade_tried(blas_name: u64) {
    if let Some(obs) = BLAS_OBSERVED
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|m| m.get_mut(&blas_name))
    {
        obs.dynamic_upgrade_tried = true;
    }
}

static BLAS_SHAPES: RwLock<Option<HashMap<u64, BlasShape>>> = RwLock::new(None);
static BLAS_OBSERVED: RwLock<Option<HashMap<u64, ObservedBlasMeta>>> = RwLock::new(None);
static PENDING_STATIC_UPGRADE: Mutex<VecDeque<u64>> = Mutex::new(VecDeque::new());
static PENDING_PLAIN_REVERT: Mutex<VecDeque<u64>> = Mutex::new(VecDeque::new());

static TLAS_OBS_TICK: AtomicU64 = AtomicU64::new(0);
static TLAS_OBS_MAX: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Registers a batch of BLAS geometry shapes under at most one read lock and (only if any
/// entry is new or changed) one write lock.
pub(super) fn register_blas_shapes_batch(entries: &[(u64, BlasShape)]) {
    if entries.is_empty() {
        return;
    }
    let mut dirty: Vec<(u64, BlasShape)> = Vec::new();
    {
        let rguard = BLAS_SHAPES.read().unwrap_or_else(|e| e.into_inner());
        match rguard.as_ref() {
            Some(map) => {
                for &(name, shape) in entries {
                    if map.get(&name) != Some(&shape) {
                        dirty.push((name, shape));
                    }
                }
            }
            None => dirty.extend_from_slice(entries),
        }
    }
    if dirty.is_empty() {
        return;
    }
    let mut guard = BLAS_SHAPES.write().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(|| HashMap::with_capacity(4096));
    for (name, shape) in dirty {
        map.insert(name, shape);
    }
}

/// Cleans up per-BLAS observation records when a BLAS is destroyed (`rt::records::ended`).
pub(super) fn forget_blas(blas_name: u64) {
    if let Some(map) = BLAS_SHAPES
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
    {
        map.remove(&blas_name);
    }
    if let Some(map) = BLAS_OBSERVED
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
    {
        map.remove(&blas_name);
    }
}

/// Reads TLAS-observed material metadata for `blas_name`, if available.
pub(super) fn observed_blas_meta(blas_name: u64) -> Option<ObservedBlasMeta> {
    let guard = BLAS_OBSERVED.read().unwrap_or_else(|e| e.into_inner());
    guard.as_ref()?.get(&blas_name).cloned()
}

/// Zero-allocation read check for whether `blas_name` requires a plain non-OMM revert.
pub(super) fn needs_plain_revert(blas_name: u64) -> bool {
    let guard = BLAS_OBSERVED.read().unwrap_or_else(|e| e.into_inner());
    guard
        .as_ref()
        .and_then(|m| m.get(&blas_name))
        .is_some_and(|o| o.needs_plain_revert)
}

/// Pops up to `limit` static `0x14` BLAS names confirmed ready for deferred OMM / `FORCE_OPAQUE` upgrade.
pub(super) fn pop_static_upgrade_batch(limit: usize) -> Vec<u64> {
    let mut q = PENDING_STATIC_UPGRADE
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let n = q.len().min(limit);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        if let Some(name) = q.pop_front() {
            out.push(name);
        }
    }
    out
}

/// Pops up to `limit` BLAS names that became `multi_material` or `shadow_masked`-incompatible and
/// must cleanly revert to plain non-OMM builds.
pub(super) fn pop_plain_revert_batch(limit: usize) -> Vec<u64> {
    let mut q = PENDING_PLAIN_REVERT
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let n = q.len().min(limit);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        if let Some(name) = q.pop_front() {
            out.push(name);
        }
    }
    out
}

/// Safely reads one 116-byte `grcRtHitRecord` from the live RAGE hit-record table via `safecopy`.
fn read_hit_record_safe(table_ptr: u64, count: u16, idx: u32) -> Option<HitGeomMeta> {
    if idx >= u32::from(count) || table_ptr < 0x10000 {
        return None;
    }
    let addr = table_ptr.checked_add(u64::from(idx) * HIT_RECORD_STRIDE as u64)?;
    let mut raw = [0u8; HIT_RECORD_STRIDE];
    if !crate::safecopy::copy_known(addr as *const u8, raw.as_mut_ptr(), raw.len()) {
        return None;
    }
    Some(HitGeomMeta::from_raw_record(&raw))
}

/// Pure TLAS observation merger over raw 64-byte `D3D12_RAYTRACING_INSTANCE_DESC` records
/// (factored out for deterministic unit testing).
#[cfg(test)]
pub(super) fn merge_tlas_observations<F>(
    raw_instances: &[u8],
    shapes: &HashMap<u64, BlasShape>,
    observed: &mut HashMap<u64, ObservedBlasMeta>,
    mut read_rec: F,
) -> (Vec<u64>, Vec<u64>)
where
    F: FnMut(u32) -> Option<HitGeomMeta>,
{
    let mut to_upgrade = Vec::new();
    let mut to_revert = Vec::new();
    let mut seen_this_tlas: HashMap<u64, (u32, u8)> = HashMap::new();

    for chunk in raw_instances.chunks_exact(64) {
        let blas = u64::from_le_bytes(chunk[56..64].try_into().unwrap());
        if blas == 0 {
            continue;
        }
        let Some(&shape) = shapes.get(&blas) else {
            continue;
        };
        if shape.geom_count == 0 || !shape.has_non_opaque {
            continue;
        }
        let mask = chunk[51];
        let contrib = u32::from_le_bytes(chunk[52..56].try_into().unwrap()) & 0x3FFF;
        let shadow_here = (mask & SHADOW_INSTANCE_MASK) != 0;

        // Deduplicate repeated identical `(blas, contrib)` instances within the same TLAS scan.
        if let Some((prev_contrib, prev_mask)) = seen_this_tlas.get_mut(&blas) {
            let new_mask = *prev_mask | mask;
            if *prev_contrib == contrib
                && (new_mask & SHADOW_INSTANCE_MASK) == (*prev_mask & SHADOW_INSTANCE_MASK)
            {
                continue;
            }
            *prev_mask = new_mask;
        } else {
            seen_this_tlas.insert(blas, (contrib, mask));
        }

        let gc = usize::from(shape.geom_count);
        let mut geoms = Vec::with_capacity(gc);
        let mut all_ok = true;
        for g in 0..gc {
            let Some(mut m) = read_rec(contrib + g as u32) else {
                all_ok = false;
                break;
            };
            m.shadow_masked = shadow_here;
            geoms.push(m);
        }
        if !all_ok {
            continue;
        }
        merge_one_observed_blas(
            blas,
            shape,
            shadow_here,
            geoms,
            observed,
            &mut to_upgrade,
            &mut to_revert,
        );
    }

    (to_upgrade, to_revert)
}

fn merge_one_observed_blas(
    blas: u64,
    shape: BlasShape,
    shadow_here: bool,
    geoms: Vec<HitGeomMeta>,
    observed: &mut HashMap<u64, ObservedBlasMeta>,
    to_upgrade: &mut Vec<u64>,
    to_revert: &mut Vec<u64>,
) {
    let entry = observed.entry(blas).or_insert_with(|| ObservedBlasMeta {
        geoms: geoms.clone(),
        multi_material: false,
        shadow_masked: shadow_here,
        needs_plain_revert: false,
        static_upgrade_queued: false,
        dynamic_upgrade_tried: false,
        skips_counted: false,
        refit_count: Arc::new(AtomicU32::new(0)),
    });

    let prev_multi = entry.multi_material;
    let prev_shadow = entry.shadow_masked;
    entry.shadow_masked |= shadow_here;
    if entry.geoms.len() != geoms.len() {
        entry.multi_material = true;
    } else {
        for (old_m, new_m) in entry.geoms.iter_mut().zip(geoms.iter()) {
            old_m.shadow_masked |= shadow_here;
            if !old_m.material_eq(new_m) {
                old_m.multi_material = true;
                entry.multi_material = true;
            }
        }
    }
    if entry.multi_material {
        for m in &mut entry.geoms {
            m.multi_material = true;
        }
        if !prev_multi {
            OMM_SKIPPED_MULTIMAT.fetch_add(1, Ordering::Relaxed);
        }
    }
    // Count skipped non-opaque geometries once per newly observed BLAS so telemetry captures
    // all glass/water/decal/shadow-card surfaces filtered out before upgrade queueing.
    if !entry.skips_counted {
        entry.skips_counted = true;
        for (g_idx, m) in entry.geoms.iter().enumerate() {
            let was_non_opaque = if g_idx < 64 {
                (shape.non_opaque_mask & (1u64 << g_idx)) != 0
            } else {
                true
            };
            if !was_non_opaque {
                continue;
            }
            match check_eligibility(m, false) {
                Eligibility::SkipSpecialSurface | Eligibility::SkipNonAlpha => {
                    OMM_SKIPPED_NONALPHA.fetch_add(1, Ordering::Relaxed);
                }
                Eligibility::SkipShadowCard => {
                    OMM_SKIPPED_SHADOWCARD.fetch_add(1, Ordering::Relaxed);
                }
                _ => {}
            }
        }
    }

    // If an already OMM/ForceOpaque BLAS becomes multi-material, changes eligible material
    // after `BlasVault` checkout, OR becomes shadow-masked with a non-class-3 non-opaque
    // geometry (whose shadow parity requires `forbid_opaque`), trigger a clean revert!
    let obs_sig = eligible_material_sig(&entry.geoms, shape.non_opaque_mask);
    let parked_mat_mismatch = shape.material_sig != 0 && obs_sig != shape.material_sig;
    let shadow_conflict = !prev_shadow
        && entry.shadow_masked
        && entry.geoms.iter().enumerate().any(|(g_idx, m)| {
            let non_opaq = g_idx >= 64 || (shape.non_opaque_mask & (1u64 << g_idx)) != 0;
            non_opaq && (m.flags0 & CLASS_MASK) != CLASS_SHADOW_UNCONDITIONAL
        });
    if shape.omm_or_forced
        && ((entry.multi_material && !prev_multi) || shadow_conflict || parked_mat_mismatch)
    {
        if !entry.needs_plain_revert {
            entry.needs_plain_revert = true;
            to_revert.push(blas);
        }
    } else if shape.is_static
        && !shape.omm_or_forced
        && !entry.multi_material
        && !entry.static_upgrade_queued
        && entry.geoms.iter().enumerate().any(|(g_idx, m)| {
            let non_opaq = g_idx >= 64 || (shape.non_opaque_mask & (1u64 << g_idx)) != 0;
            non_opaq && matches!(check_eligibility(m, false), Eligibility::Eligible { .. })
        })
    {
        entry.static_upgrade_queued = true;
        to_upgrade.push(blas);
    }
}

/// Secondary TLAS-observed material verification & static BLAS upgrade discovery.
/// Called during `rt/build.rs::job_from` on main world TLAS builds.
pub(super) fn observe_tlas(title_descs_addr: u64, count: u32) {
    if count < 256 {
        return;
    }
    let policy = active_policy();
    if !policy.omm_enabled && !policy.force_opaque_enabled {
        return;
    }
    let ptr_addr = HIT_TABLE_PTR_ADDR.load(Ordering::Acquire);
    let cnt_addr = HIT_TABLE_COUNT_ADDR.load(Ordering::Acquire);
    if ptr_addr == 0 || cnt_addr == 0 {
        return;
    }
    let prev_max = TLAS_OBS_MAX.fetch_max(count, Ordering::Relaxed);
    let max_seen = prev_max.max(count);
    if count < max_seen / 2 {
        return;
    }
    let tick = TLAS_OBS_TICK.fetch_add(1, Ordering::Relaxed);
    // Scan every 8th TLAS during initial world streaming warm-up (first 256 TLASes), then throttle
    // to every 64th TLAS in steady state so recording threads pay ~0.005 ms/frame average CPU.
    let stride = if tick < 256 { 8 } else { 64 };
    if !tick.is_multiple_of(stride) {
        return;
    }

    let mut table_ptr_bytes = [0u8; 8];
    let mut rec_count_bytes = [0u8; 2];
    if !crate::safecopy::copy_known(ptr_addr as *const u8, table_ptr_bytes.as_mut_ptr(), 8)
        || !crate::safecopy::copy_known(cnt_addr as *const u8, rec_count_bytes.as_mut_ptr(), 2)
    {
        return;
    }
    let table_ptr = u64::from_le_bytes(table_ptr_bytes);
    let rec_count = u16::from_le_bytes(rec_count_bytes);
    if table_ptr < 0x10000 || rec_count == 0 {
        return;
    }

    thread_local! {
        static OBS_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let n = count.min(24_576) as usize;
    let byte_len = n * 64;
    let copied = OBS_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < byte_len {
            buf.resize(byte_len, 0);
        }
        if !crate::safecopy::copy_known(title_descs_addr as *const u8, buf.as_mut_ptr(), byte_len) {
            return None;
        }
        // Perform all title-memory SEH reads (`read_hit_record_safe`) outside `BLAS_OBSERVED.write()`
        // so concurrent RT workers calling `lookup_observed_geoms` never stall behind a TLAS scan.
        let mut batch: Vec<(u64, BlasShape, bool, Vec<HitGeomMeta>)> = Vec::new();
        {
            let shapes_guard = BLAS_SHAPES.read().unwrap_or_else(|e| e.into_inner());
            let shapes = shapes_guard.as_ref()?;
            let mut seen_this_tlas: HashMap<u64, (u32, u8)> = HashMap::new();
            for chunk in buf[..byte_len].chunks_exact(64) {
                let blas = u64::from_le_bytes(chunk[56..64].try_into().unwrap());
                if blas == 0 {
                    continue;
                }
                let Some(&shape) = shapes.get(&blas) else {
                    continue;
                };
                if shape.geom_count == 0 || !shape.has_non_opaque {
                    continue;
                }
                let mask = chunk[51];
                let contrib = u32::from_le_bytes(chunk[52..56].try_into().unwrap()) & 0x3FFF;
                let shadow_here = (mask & SHADOW_INSTANCE_MASK) != 0;
                if let Some((prev_contrib, prev_mask)) = seen_this_tlas.get_mut(&blas) {
                    let new_mask = *prev_mask | mask;
                    if *prev_contrib == contrib
                        && (new_mask & SHADOW_INSTANCE_MASK) == (*prev_mask & SHADOW_INSTANCE_MASK)
                    {
                        continue;
                    }
                    *prev_mask = new_mask;
                } else {
                    seen_this_tlas.insert(blas, (contrib, mask));
                }
                let gc = usize::from(shape.geom_count);
                let mut geoms = Vec::with_capacity(gc);
                let mut all_ok = true;
                for g in 0..gc {
                    let Some(mut m) =
                        read_hit_record_safe(table_ptr, rec_count, contrib + g as u32)
                    else {
                        all_ok = false;
                        break;
                    };
                    m.shadow_masked = shadow_here;
                    geoms.push(m);
                }
                if all_ok {
                    batch.push((blas, shape, shadow_here, geoms));
                }
            }
        }
        if batch.is_empty() {
            return Some((Vec::new(), Vec::new()));
        }
        let mut obs_guard = BLAS_OBSERVED.write().unwrap_or_else(|e| e.into_inner());
        let observed = obs_guard.get_or_insert_with(|| HashMap::with_capacity(4096));
        let mut to_upgrade = Vec::new();
        let mut to_revert = Vec::new();
        for (blas, shape, shadow_here, geoms) in batch {
            merge_one_observed_blas(
                blas,
                shape,
                shadow_here,
                geoms,
                observed,
                &mut to_upgrade,
                &mut to_revert,
            );
        }
        Some((to_upgrade, to_revert))
    });

    if let Some((to_upgrade, to_revert)) = copied {
        if !to_upgrade.is_empty() {
            const MAX_UPGRADE_QUEUE: usize = 512;
            let mut q = PENDING_STATIC_UPGRADE
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for blas in to_upgrade {
                if q.len() < MAX_UPGRADE_QUEUE {
                    q.push_back(blas);
                }
            }
        }
        if !to_revert.is_empty() {
            let mut q = PENDING_PLAIN_REVERT
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for blas in to_revert {
                if q.len() < 512 {
                    q.push_back(blas);
                }
            }
        }
    }
}

// =================================================================================================
// 5. GPU OMM Summary Readback & Self-Pruning Decision State
// =================================================================================================

/// Zero-stall shared write-back summary buffer for one batch of OMM bakes (32 bytes / slot).
pub(super) struct OmmSummaryBatch {
    pub(super) resource: ID3D12Resource,
    pub(super) data: *mut u8,
    pub(super) slots: u32,
}

// SAFETY: D3D12 COM objects are free-threaded; CPU only performs volatile reads on mapped memory.
unsafe impl Send for OmmSummaryBatch {}
unsafe impl Sync for OmmSummaryBatch {}

impl OmmSummaryBatch {
    fn allocate(slots: u32) -> Option<Arc<Self>> {
        let bytes = (u64::from(slots.max(1)) * 32).next_multiple_of(256);
        let (resource, data) =
            crate::host::host()?.shared_scratch(crate::hostmem::HostPool::RayTracing, bytes)?;
        crate::host::name(&resource, || "host ray tracing: OMM bake summary".into());
        // SAFETY: `data` maps at least `bytes` of memory.
        unsafe { data.write_bytes(0, bytes as usize) };
        Some(Arc::new(Self {
            resource,
            data,
            slots,
        }))
    }

    fn read_slot(&self, slot: u32) -> [u32; 8] {
        debug_assert!(slot < self.slots);
        let mut out = [0u32; 8];
        // SAFETY: slot * 8 dwords lies within the mapped buffer; volatile read observes GPU stores.
        unsafe {
            let base = self.data.cast::<u32>().add(slot as usize * 8);
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = base.add(i).read_volatile();
            }
        }
        out
    }
}

/// Lifecycle decision for a cached OMM geometry entry.
pub(super) const DECISION_PENDING_OMM: u8 = 0;
pub(super) const DECISION_KEEP_OMM: u8 = 1;
pub(super) const DECISION_FORCE_OPAQUE: u8 = 2;
pub(super) const DECISION_PLAIN: u8 = 3;
pub(super) const DECISION_PENDING_CLASSIFY: u8 = 4;

/// Bounded ring of newly baked OMM entries awaiting non-blocking summary poll on `Present`
/// so unique static `0x14` BLASes never leak `OmmSummaryBatch` readback buffers.
static PENDING_OMM_POLL: Mutex<VecDeque<std::sync::Weak<OmmEntry>>> = Mutex::new(VecDeque::new());

/// Drains up to 16 pending OMM bake summaries once per frame at `Present`, releasing
/// completed `OmmSummaryBatch` readback buffers for static BLASes without stalling GPU work.
pub(crate) fn poll_summaries_on_present() {
    const MAX_POLLS_PER_FRAME: usize = 16;
    let mut to_requeue = Vec::new();
    let mut polled = 0usize;
    loop {
        if polled >= MAX_POLLS_PER_FRAME {
            break;
        }
        let next = {
            let mut q = PENDING_OMM_POLL.lock().unwrap_or_else(|e| e.into_inner());
            q.pop_front()
        };
        let Some(weak) = next else {
            break;
        };
        let Some(entry) = weak.upgrade() else {
            continue;
        };
        polled += 1;
        let dec = entry.poll_decision();
        if dec == DECISION_PENDING_OMM || dec == DECISION_PENDING_CLASSIFY {
            to_requeue.push(weak);
        }
    }
    if !to_requeue.is_empty() {
        let mut q = PENDING_OMM_POLL.lock().unwrap_or_else(|e| e.into_inner());
        for w in to_requeue {
            if q.len() < 4096 {
                q.push_back(w);
            }
        }
    }
}

/// One baked (or classified) geometry's OMM artifacts + zero-stall summary decision.
///
/// `array_lease` and `index_buf` are strictly IMMUTABLE for the lifetime of `OmmEntry` so
/// any live static BLAS, `BlasVault`-parked BLAS, or in-flight TLAS referencing `array_gpu`
/// keeps its VRAM slab pinned until the last referencing `Arc<OmmEntry>` drops (zero GPU UAF).
pub(super) struct OmmEntry {
    pub(super) cache_key: OmmCacheKey,
    /// Built `OPACITY_MICROMAP_ARRAY` living in a 256 B-aligned `SlabLease` (`None` if classify-only).
    pub(super) array_lease: Option<Arc<SlabLease>>,
    /// Persistent `i32` per-triangle `OpacityMicromapIndexBuffer` (permanently in `NON_PIXEL_SHADER_RESOURCE`).
    pub(super) index_buf: Option<(ID3D12Resource, u64)>,
    pub(super) array_gpu: u64,
    pub(super) index_gpu: u64,
    pub(super) subdiv_level: u32,
    pub(super) tri_count: u32,
    pub(super) vram_bytes: AtomicU64,
    pub(super) summary: Mutex<Option<(Arc<OmmSummaryBatch>, u32)>>,
    pub(super) decision: AtomicU8,
    pub(super) summary_polled: AtomicBool,
    pub(super) forbid_opaque: bool,
}

// SAFETY: D3D12 resources and `Arc<SlabLease>` are thread-safe.
unsafe impl Send for OmmEntry {}
unsafe impl Sync for OmmEntry {}

impl OmmEntry {
    /// Non-blocking poll of the GPU bake summary. Promotes 100%-opaque geometries to Tier-0
    /// `FORCE_OPAQUE` (freeing OMM VRAM) and prunes high-unknown geometries to plain `TRIANGLES`.
    pub(super) fn poll_decision(&self) -> u8 {
        let cur = self.decision.load(Ordering::Acquire);
        if cur != DECISION_PENDING_OMM && cur != DECISION_PENDING_CLASSIFY {
            return cur;
        }
        let slot_opt = self
            .summary
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let Some((batch, slot)) = slot_opt else {
            return cur;
        };
        let s = batch.read_slot(slot);
        let accounted = s[1]
            .saturating_add(s[2])
            .saturating_add(s[3])
            .saturating_add(s[4])
            .saturating_add(s[5]);
        if accounted < self.tri_count || s[0] < self.tri_count {
            return cur;
        }
        if self.summary_polled.swap(true, Ordering::AcqRel) {
            return self.decision.load(Ordering::Acquire);
        }
        let sp_opaque = u64::from(s[1]);
        let sp_trans = u64::from(s[2]);
        let unk_micro = u64::from(s[6]);
        let invalid_tris = u64::from(s[7]);
        let total_micro = u64::from(self.tri_count) << (self.subdiv_level * 2);

        OMM_SPECIAL_OPAQUE.fetch_add(sp_opaque, Ordering::Relaxed);
        OMM_SPECIAL_TRANSPARENT.fetch_add(sp_trans, Ordering::Relaxed);
        OMM_UNKNOWN_FALLBACK.fetch_add(unk_micro, Ordering::Relaxed);
        if invalid_tris > 0 {
            OMM_INVALID_TRIS.fetch_add(invalid_tris, Ordering::Relaxed);
        }

        let next = if !self.forbid_opaque
            && s[1] == self.tri_count
            && self.tri_count > 0
            && crate::perf_flags::opt_rt_force_opaque()
        {
            OMM_FORCE_OPAQUE_PROMOTED.fetch_add(1, Ordering::Relaxed);
            DECISION_FORCE_OPAQUE
        } else if cur == DECISION_PENDING_CLASSIFY {
            DECISION_PLAIN
        } else if total_micro > 0 && unk_micro.saturating_mul(100) >= total_micro.saturating_mul(92)
        {
            // >= 92% unknown fallback: OMM gives no traversal win; record 0-VRAM decision so
            // future BLASes skip OMM while any live/vaulted BLAS keeps `array_lease` pinned
            // safely until its last `Arc<OmmEntry>` drops.
            DECISION_PLAIN
        } else {
            DECISION_KEEP_OMM
        };

        self.decision.store(next, Ordering::Release);
        *self.summary.lock().unwrap_or_else(|e| e.into_inner()) = None;

        // Move the 0-VRAM decision into `OMM_DECISION_CACHE` and evict this key from `OMM_CACHE`
        // so new BLAS builds bypass OMM, WITHOUT dropping `array_lease`/`index_buf` while any
        // live static BLAS, `BlasVault` entry, or in-flight TLAS still references `array_gpu`!
        if next == DECISION_FORCE_OPAQUE || next == DECISION_PLAIN {
            record_zero_vram_decision(self.cache_key, next);
        }
        next
    }

    /// True if this entry still holds a live `OPACITY_MICROMAP_ARRAY` and index buffer for `OMM_TRIANGLES`.
    pub(super) fn has_live_omm(&self) -> bool {
        let d = self.decision.load(Ordering::Acquire);
        (d == DECISION_PENDING_OMM || d == DECISION_KEEP_OMM)
            && self.array_gpu != 0
            && self.index_gpu != 0
            && self.array_lease.is_some()
    }

    /// Keeps the entry's GPU resources alive on `hl` until command-list execution finishes.
    pub(super) fn keep_on(&self, hl: &HostList) {
        if let Some(lease) = self.array_lease.as_ref() {
            hl.keep(&lease.resource);
            hl.hold(Box::new(Arc::clone(lease)));
        }
        if let Some((buf, _)) = self.index_buf.as_ref() {
            hl.keep(buf);
        }
    }

    /// Builds the DXR 1.2 `D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC` referencing this entry.
    pub(super) fn linkage_desc(&self) -> D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC {
        D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC {
            OpacityMicromapIndexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                StartAddress: self.index_gpu,
                StrideInBytes: 4,
            },
            OpacityMicromapIndexFormat: DXGI_FORMAT_R32_UINT,
            OpacityMicromapBaseLocation: 0,
            OpacityMicromapArray: self.array_gpu,
        }
    }
}

impl Drop for OmmEntry {
    fn drop(&mut self) {
        let bytes = *self.vram_bytes.get_mut();
        if bytes > 0 {
            OMM_VRAM_BYTES.fetch_sub(bytes, Ordering::Relaxed);
        }
    }
}

/// Per-BLAS OMM attachment held by `HostStructure`, `BottomKeep`, and `ParkedBlas`.
pub(super) struct OmmBundle {
    pub(super) entries: Vec<Option<Arc<OmmEntry>>>,
    pub(super) force_opaque: Vec<bool>,
    pub(super) uses_omm_triangles: bool,
    pub(super) material_sig: u64,
    /// Cached prebuild sizes from the initial OMM build so steady-state `0x2b` refits make ZERO
    /// `GetRaytracingAccelerationStructurePrebuildInfo` driver calls on the recording thread!
    pub(super) cached_result_bytes: u64,
    pub(super) cached_scratch_bytes: u64,
    pub(super) cached_update_scratch: u64,
}

/// Persistent lock-free bump-ring UAV buffer for OMM and super-batched RT BLAS scratch.
/// Eliminates per-frame `CreatePlacedResource` calls on steady-state `0x2b` OMM refits and
/// fused BLAS super-batches across GPUs (`32 MiB` ring / `16 MiB` max slice on `>= 16 GiB`
/// VRAM GPUs; `16 MiB` ring / `8 MiB` max slice on `< 16 GiB` GPUs).
pub(super) struct ScratchRing {
    pub(super) resource: ID3D12Resource,
    pub(super) gpu: u64,
    pub(super) size: u64,
    pub(super) max_single_alloc: u64,
    cursor: AtomicU64,
}

// SAFETY: `ID3D12Resource` is free-threaded and `cursor` is atomic.
unsafe impl Send for ScratchRing {}
unsafe impl Sync for ScratchRing {}

impl ScratchRing {
    const HIGH_VRAM_THRESHOLD: u64 = 16 * 1024 * MIB;
    const RING_BYTES_HIGH: u64 = 32 * MIB;
    const MAX_ALLOC_HIGH: u64 = 16 * MIB;
    const RING_BYTES_STD: u64 = 16 * MIB;
    const MAX_ALLOC_STD: u64 = 8 * MIB;

    /// Returns `(ring_bytes, max_single_alloc)` scaled cleanly to dedicated adapter VRAM.
    pub(super) const fn sizing_for_vram(dedicated_vram_bytes: u64) -> (u64, u64) {
        if dedicated_vram_bytes >= Self::HIGH_VRAM_THRESHOLD {
            (Self::RING_BYTES_HIGH, Self::MAX_ALLOC_HIGH)
        } else {
            (Self::RING_BYTES_STD, Self::MAX_ALLOC_STD)
        }
    }

    pub(super) fn new_for_vram(dedicated_vram_bytes: u64) -> Option<Self> {
        let (ring_bytes, max_single_alloc) = Self::sizing_for_vram(dedicated_vram_bytes);
        let resource = buffer(
            ring_bytes,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            "ray tracing scratch ring",
        )?;
        // SAFETY: live D3D12 buffer.
        let gpu = unsafe { resource.GetGPUVirtualAddress() };
        crate::host::name(&resource, || {
            format!("host ray tracing: scratch ring ({} MiB)", ring_bytes >> 20)
        });
        Some(Self {
            resource,
            gpu,
            size: ring_bytes,
            max_single_alloc,
            cursor: AtomicU64::new(0),
        })
    }

    /// Sub-allocates a 256-byte aligned slice of `bytes` from the ring without locking or creating
    /// any D3D12 resource. Returns `None` if `bytes > max_single_alloc` (caller falls back).
    pub(super) fn alloc(&self, bytes: u64) -> Option<u64> {
        let need = bytes.max(256).next_multiple_of(256);
        if need > self.max_single_alloc {
            return None;
        }
        loop {
            let cur = self.cursor.load(Ordering::Relaxed);
            let (start, next) = if cur + need <= self.size {
                (cur, cur + need)
            } else {
                (0, need)
            };
            if self
                .cursor
                .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return Some(self.gpu + start);
            }
        }
    }
}

impl OmmBundle {
    pub(super) fn keep_on(&self, hl: &HostList) {
        for entry in self.entries.iter().flatten() {
            entry.keep_on(hl);
        }
    }

    /// True if any entry's async summary decision just changed such that a 1-time full rebuild
    /// will upgrade to Tier-0 `FORCE_OPAQUE` or prune a useless OMM array.
    pub(super) fn check_decision_transition(&self) -> bool {
        let mut changed = false;
        for (i, slot) in self.entries.iter().enumerate() {
            let Some(entry) = slot else { continue };
            let d = entry.poll_decision();
            let was_forced = self.force_opaque.get(i).copied().unwrap_or(false);
            if (d == DECISION_FORCE_OPAQUE && !was_forced)
                || (d == DECISION_PLAIN && self.uses_omm_triangles)
            {
                changed = true;
            }
        }
        changed
    }
}

// =================================================================================================
// 6. VRAM-Budgeted LRU OMM Cache (Zero-Stall Reuse Across `0x2b` Refits)
// =================================================================================================

/// Cache key uniquely identifying a baked geometry's topology, material, and subdivision level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct OmmCacheKey {
    pub(super) ib_gpu: u64,
    pub(super) vb_gpu: u64,
    pub(super) tri_count: u32,
    pub(super) material_sig: u64,
    pub(super) subdiv_level: u32,
}

struct LruOmmCache<T> {
    entries: HashMap<OmmCacheKey, (u64, u64, T)>,
    lru: BTreeMap<u64, OmmCacheKey>,
    /// Evicted keys kept on cooldown for [`EVICTION_COOLDOWN_FRAMES`] to prevent evict-rebuild thrash.
    cooldown: HashMap<OmmCacheKey, u64>,
    next_stamp: u64,
    bytes: u64,
}

impl<T> LruOmmCache<T> {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            lru: BTreeMap::new(),
            cooldown: HashMap::new(),
            next_stamp: 1,
            bytes: 0,
        }
    }

    fn get_touch(&mut self, key: &OmmCacheKey) -> Option<&T> {
        let (stamp, _, _) = self.entries.get_mut(key)?;
        let old = *stamp;
        self.lru.remove(&old);
        let next = self.next_stamp;
        self.next_stamp = self.next_stamp.wrapping_add(1);
        *stamp = next;
        self.lru.insert(next, *key);
        self.entries.get(key).map(|(_, _, v)| v)
    }

    fn remove_key(&mut self, key: &OmmCacheKey) -> Option<T> {
        let (old_stamp, old_bytes, old_val) = self.entries.remove(key)?;
        self.lru.remove(&old_stamp);
        self.bytes = self.bytes.saturating_sub(old_bytes);
        Some(old_val)
    }

    /// Reconciles tracked `self.bytes` against each live entry's current VRAM footprint (for
    /// example after async `poll_decision` freed an entry's OMM array).
    fn reconcile_bytes(&mut self, mut live_bytes: impl FnMut(&T) -> u64) {
        let mut total = 0u64;
        for (_, tracked, val) in self.entries.values_mut() {
            let now = live_bytes(val);
            *tracked = now;
            total = total.saturating_add(now);
        }
        self.bytes = total;
    }

    fn is_in_cooldown(&self, key: &OmmCacheKey, now_frame: u64) -> bool {
        self.cooldown.get(key).is_some_and(|&evicted_at| {
            now_frame.saturating_sub(evicted_at) < EVICTION_COOLDOWN_FRAMES
        })
    }

    fn note_cooldown(&mut self, key: OmmCacheKey, now_frame: u64) {
        if self.cooldown.len() >= MAX_COOLDOWN_ENTRIES && !self.cooldown.contains_key(&key) {
            self.cooldown.retain(|_, &mut evicted_at| {
                now_frame.saturating_sub(evicted_at) < EVICTION_COOLDOWN_FRAMES
            });
            if self.cooldown.len() >= MAX_COOLDOWN_ENTRIES {
                self.cooldown.clear();
            }
        }
        self.cooldown.insert(key, now_frame);
    }

    fn insert(
        &mut self,
        key: OmmCacheKey,
        entry_bytes: u64,
        value: T,
        cap_bytes: u64,
        now_frame: u64,
    ) -> Vec<T> {
        let mut evicted = Vec::new();
        if let Some((old_stamp, old_bytes, old_val)) = self.entries.remove(&key) {
            self.lru.remove(&old_stamp);
            self.bytes = self.bytes.saturating_sub(old_bytes);
            evicted.push(old_val);
        }
        self.cooldown.remove(&key);
        let stamp = self.next_stamp;
        self.next_stamp = self.next_stamp.wrapping_add(1);
        self.entries.insert(key, (stamp, entry_bytes, value));
        self.lru.insert(stamp, key);
        self.bytes = self.bytes.saturating_add(entry_bytes);
        evicted.extend(self.evict_to(cap_bytes, now_frame));
        evicted
    }

    /// Evicts oldest entries with 15% hysteresis (`EVICTION_LOW_WATER_PCT`) whenever `cap_bytes`
    /// is exceeded, recording each evicted key in the cooldown map so churning geometries never
    /// immediately re-bake in a loop.
    fn evict_to(&mut self, cap_bytes: u64, now_frame: u64) -> Vec<T> {
        let mut evicted = Vec::new();
        const MAX_CACHED_ENTRIES: usize = 16_384;
        let over_bytes = self.bytes > cap_bytes;
        let over_count = self.entries.len() > MAX_CACHED_ENTRIES;
        if !over_bytes && !over_count {
            return evicted;
        }
        let target_bytes = if cap_bytes == 0 {
            0
        } else if over_bytes {
            (cap_bytes.saturating_mul(EVICTION_LOW_WATER_PCT)) / 100
        } else {
            cap_bytes
        };
        let target_entries = if over_count {
            (MAX_CACHED_ENTRIES * EVICTION_LOW_WATER_PCT as usize) / 100
        } else {
            MAX_CACHED_ENTRIES
        };
        while self.bytes > target_bytes || self.entries.len() > target_entries {
            let Some((&oldest_stamp, &oldest_key)) = self.lru.iter().next() else {
                break;
            };
            self.lru.remove(&oldest_stamp);
            if let Some((_, b, val)) = self.entries.remove(&oldest_key) {
                self.bytes = self.bytes.saturating_sub(b);
                if cap_bytes > 0 {
                    self.note_cooldown(oldest_key, now_frame);
                }
                evicted.push(val);
            }
        }
        evicted
    }
}

/// Bounded 0-VRAM cache storing finalized `DECISION_PLAIN` and `DECISION_FORCE_OPAQUE` outcomes
/// so already-classified geometries are never evicted by VRAM pressure or re-baked in a loop.
struct DecisionCache {
    map: HashMap<OmmCacheKey, u8>,
    order: VecDeque<OmmCacheKey>,
}

impl DecisionCache {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&self, key: &OmmCacheKey) -> Option<u8> {
        self.map.get(key).copied()
    }

    fn insert(&mut self, key: OmmCacheKey, decision: u8) {
        if let Some(slot) = self.map.get_mut(&key) {
            *slot = decision;
            return;
        }
        while self.map.len() >= MAX_DECISION_CACHE_ENTRIES {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.map.remove(&oldest);
        }
        self.map.insert(key, decision);
        self.order.push_back(key);
    }
}

static OMM_CACHE: Mutex<Option<LruOmmCache<Arc<OmmEntry>>>> = Mutex::new(None);
static OMM_DECISION_CACHE: Mutex<Option<DecisionCache>> = Mutex::new(None);

/// Memoized `(tri_count, subdiv_level) -> (result_bytes, scratch_bytes)` table for DXR 1.2
/// 1-entry `OC1_4_STATE` OMM array prebuilds, avoiding redundant synchronous driver queries.
static OMM_PREBUILD_CACHE: Mutex<Option<HashMap<(u32, u32), (u64, u64)>>> = Mutex::new(None);

fn lookup_or_query_omm_prebuild(
    setup: &Setup,
    tri_count: u32,
    subdiv_level: u32,
    histogram: &D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY,
) -> (u64, u64) {
    {
        let guard = OMM_PREBUILD_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&cached) = guard
            .as_ref()
            .and_then(|m| m.get(&(tri_count, subdiv_level)))
        {
            return cached;
        }
    }
    let array_desc = D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC {
        NumOmmHistogramEntries: 1,
        _pad0: 0,
        pOmmHistogram: histogram,
        InputBuffer: setup.empty.gpu,
        PerOmmDescs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
            StartAddress: setup.empty.gpu,
            StrideInBytes: size_of::<D3D12_RAYTRACING_OPACITY_MICROMAP_DESC>() as u64,
        },
    };
    let omm_inputs = omm_array_inputs(
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
        &array_desc,
    );
    let mut pre = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: `omm_inputs` & `array_desc` match Windows SDK 10.0.26100.0 ABI (verified on RTX 5090).
    unsafe {
        setup
            .device
            .GetRaytracingAccelerationStructurePrebuildInfo(&omm_inputs, &mut pre);
    }
    let sizes = (pre.ResultDataMaxSizeInBytes, pre.ScratchDataSizeInBytes);
    if sizes.0 > 0 {
        const MAX_PREBUILD_CACHE: usize = 4096;
        let mut guard = OMM_PREBUILD_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(|| HashMap::with_capacity(512));
        if map.len() >= MAX_PREBUILD_CACHE && !map.contains_key(&(tri_count, subdiv_level)) {
            map.clear();
        }
        map.insert((tri_count, subdiv_level), sizes);
    }
    sizes
}

fn decision_cache_get(key: &OmmCacheKey) -> Option<u8> {
    let guard = OMM_DECISION_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref()?.get(key)
}

fn record_zero_vram_decision(key: OmmCacheKey, decision: u8) {
    {
        let mut guard = OMM_DECISION_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .get_or_insert_with(DecisionCache::new)
            .insert(key, decision);
    }
    let dropped = {
        let mut guard = OMM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_mut().and_then(|c| c.remove_key(&key))
    };
    drop(dropped);
}

fn cache_in_cooldown(key: &OmmCacheKey, now_frame: u64) -> bool {
    let guard = OMM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .as_ref()
        .is_some_and(|c| c.is_in_cooldown(key, now_frame))
}

/// Looks up a cached `Arc<OmmEntry>` by `key` (touching LRU timestamp).
pub(super) fn cache_get(key: &OmmCacheKey) -> Option<Arc<OmmEntry>> {
    let mut guard = OMM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_mut()?.get_touch(key).cloned()
}

/// Inserts `entry` into the VRAM-budgeted LRU OMM cache, reconciling live VRAM bytes before
/// evicting and dropping evicted entries outside lock.
pub(super) fn cache_put(key: OmmCacheKey, entry: Arc<OmmEntry>, budget_bytes: u64) {
    let entry_bytes = entry.vram_bytes.load(Ordering::Relaxed);
    let now_frame = crate::frame::frame_index();
    let evicted = {
        let mut guard = OMM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let cache = guard.get_or_insert_with(LruOmmCache::new);
        if cache.bytes.saturating_add(entry_bytes) > budget_bytes {
            cache.reconcile_bytes(|e| e.vram_bytes.load(Ordering::Relaxed));
        }
        cache.insert(key, entry_bytes, entry, budget_bytes, now_frame)
    };
    if !evicted.is_empty() {
        OMM_EVICTIONS.fetch_add(evicted.len() as u64, Ordering::Relaxed);
        drop(evicted);
    }
}

/// Trims cached OMM entries immediately on local VRAM pressure transitions (`resident::apply_state`).
pub(crate) fn trim_to_pressure() {
    let budget = active_policy().budget_bytes;
    let now_frame = crate::frame::frame_index();
    let evicted = {
        let mut guard = OMM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(cache) = guard.as_mut() else {
            return;
        };
        cache.reconcile_bytes(|e| e.vram_bytes.load(Ordering::Relaxed));
        cache.evict_to(budget, now_frame)
    };
    if !evicted.is_empty() {
        OMM_EVICTIONS.fetch_add(evicted.len() as u64, Ordering::Relaxed);
        drop(evicted);
    }
}

// =================================================================================================
// 7. Dual-Heap SM 6.6 GPU OMM Baker Pipeline (`omm_bake_1m_cs66` + `omm_bake_2m_cs66`)
// =================================================================================================

/// Compiled SM 6.6 OMM baker root signature + active-heap PSO created once during `rt/device.rs` setup.
pub(super) struct OmmBaker {
    signature: ID3D12RootSignature,
    pso_1m: Option<ID3D12PipelineState>,
    pso_2m: Option<ID3D12PipelineState>,
}

// SAFETY: D3D12 root signatures and PSOs are immutable and free-threaded.
unsafe impl Send for OmmBaker {}
unsafe impl Sync for OmmBaker {}

impl OmmBaker {
    /// Builds the `ResourceDescriptorHeap` compute root signature and ONLY the active heap size's
    /// SM 6.6 PSO (`1M` or `2M`), wrapped in `seh_guard` so driver compiler AVs degrade cleanly.
    pub(super) fn create(device: &ID3D12Device) -> Option<Self> {
        if crate::agility12::max_shader_model() < 0x66 {
            return None;
        }
        crate::descriptor::host::probe_view_limit();
        let active_is_2m =
            pegasus_shader::emit::view_heap_limit() >= crate::descriptor::host::PORTABLE_VIEWS;
        let seh_on = crate::pipeline::seh_guard::is_guard_enabled_for(
            crate::host::host().is_some_and(|h| h.is_nvidia()),
        );
        let params = [
            crate::host::root_constants(0, 16),
            crate::host::root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
            crate::host::root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            crate::host::root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
            crate::host::root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 2),
            crate::host::root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 3),
        ];
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            MipLODBias: 0.0,
            MaxAnisotropy: 1,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            BorderColor: D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
            MinLOD: 0.0,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
        };
        let mut blob = None;
        let mut err = None;
        // SAFETY: `params` and `sampler` live through `D3D12SerializeRootSignature`.
        if let Err(e) = unsafe {
            D3D12SerializeRootSignature(
                &desc,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut blob,
                Some(&mut err),
            )
        } {
            tracing::warn!(%e, "rt omm: failed to serialize OMM baker root signature");
            return None;
        }
        let blob = blob?;
        // SAFETY: serialized blob pointer/length are valid for `CreateRootSignature`.
        let bytes = unsafe {
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
        };
        let signature: ID3D12RootSignature =
            crate::pipeline::seh_guard::create_root_signature_guarded(
                "CreateRootSignature(omm_bake)",
                seh_on,
                || unsafe { device.CreateRootSignature(0, bytes) },
            )
            .ok()?;

        let make_pso = |bytecode: &[u8], label: &str| -> Option<ID3D12PipelineState> {
            let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: unsafe { std::mem::transmute_copy(&signature) },
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytecode.as_ptr().cast(),
                    BytecodeLength: bytecode.len(),
                },
                ..Default::default()
            };
            match crate::pipeline::seh_guard::create_pso_guarded(
                label,
                "compute-omm",
                seh_on,
                || {
                    // SAFETY: root signature and static bytecode slice outlive the call.
                    unsafe { device.CreateComputePipelineState::<ID3D12PipelineState>(&pso_desc) }
                },
            ) {
                Ok(pso) => Some(pso),
                Err(error) => {
                    tracing::warn!(pass = label, %error, "rt omm: failed to create OMM bake PSO");
                    None
                }
            }
        };

        let (pso_1m, pso_2m) = if active_is_2m {
            (None, Some(make_pso(OMM_BAKE_2M_DXIL, "omm_bake_2m_cs66")?))
        } else {
            (Some(make_pso(OMM_BAKE_1M_DXIL, "omm_bake_1m_cs66")?), None)
        };
        Some(Self {
            signature,
            pso_1m,
            pso_2m,
        })
    }
}

/// One geometry queued for GPU OMM baking (or Tier-0 `FORCE_OPAQUE` classification) inside a build batch.
pub(super) struct BakeRequest {
    pub(super) task_index: usize,
    pub(super) geom_index: usize,
    pub(super) cache_key: OmmCacheKey,
    pub(super) meta: HitGeomMeta,
    pub(super) access: OmmViewAccess,
    pub(super) is_class3: bool,
    pub(super) forbid_opaque: bool,
    pub(super) classify_only: bool,
    pub(super) t_lo: f32,
    pub(super) t_hi: f32,
    pub(super) subdiv_level: u32,
    pub(super) tri_count: u32,
    pub(super) vertex_count: u32,
    pub(super) index_width: u32,
    pub(super) index_gpu: u64,
}

/// Records all `BakeRequest`s in one batched GPU compute + `BuildRaytracingAccelerationStructure`
/// (`OPACITY_MICROMAP_ARRAY`) pass on `cmd` / `l4`.
///
/// Returns `(baked_entries, ran_omm_heaps)` where `baked_entries` maps `(task_index, geom_index)`
/// to its freshly created `Arc<OmmEntry>`, and `ran_omm_heaps` is true whenever `SetDescriptorHeaps`
/// was invoked (caller MUST call `state.compute_heaps_taken()`).
pub(super) fn execute_bake_batch(
    setup: &Setup,
    baker: &OmmBaker,
    hl: &HostList,
    cmd: &ID3D12GraphicsCommandList,
    l4: &ID3D12GraphicsCommandList4,
    requests: Vec<BakeRequest>,
    budget_bytes: u64,
) -> (Vec<(usize, usize, Arc<OmmEntry>)>, bool) {
    if requests.is_empty() {
        return (Vec::new(), false);
    }
    let _inq_omm_timer = crate::inquisitor_bridge::OmmBakeTimer::start();
    let _inq_omm_span = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::OmmBake,
        "rt::omm::execute_bake_batch",
        requests.len() as u64,
    );

    // Step 1: Query DXR 1.2 OMM array prebuild sizes for every non-classify-only request.
    struct PlannedBake {
        req: BakeRequest,
        omm_stride_bytes: u32,
        data_offset: u64,
        desc_offset: u64,
        scratch_offset: u64,
        result_bytes: u64,
        histogram: D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY,
    }

    let mut planned = Vec::with_capacity(requests.len());
    // Reserve first 256 B of `bake_inputs` as a harmless dummy UAV for `classify_only` dispatches.
    let mut inputs_cursor = 256u64;
    let mut scratch_cursor = 0u64;

    for req in requests {
        let stride = omm_bytes_per_tri_4state(req.subdiv_level);
        let histogram = D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY {
            Count: req.tri_count,
            SubdivisionLevel: req.subdiv_level,
            Format: D3D12_RAYTRACING_OMM_FORMAT_OC1_4_STATE,
        };
        if req.classify_only {
            planned.push(PlannedBake {
                req,
                omm_stride_bytes: stride,
                data_offset: 0,
                desc_offset: 0,
                scratch_offset: 0,
                result_bytes: 0,
                histogram,
            });
            continue;
        }
        let (result_bytes, scratch_bytes) =
            lookup_or_query_omm_prebuild(setup, req.tri_count, req.subdiv_level, &histogram);
        if result_bytes == 0 {
            continue;
        }
        let data_bytes = (u64::from(req.tri_count) * u64::from(stride)).next_multiple_of(256);
        let desc_bytes = (u64::from(req.tri_count) * 8).next_multiple_of(256);
        let data_offset = inputs_cursor;
        inputs_cursor += data_bytes;
        let desc_offset = inputs_cursor;
        inputs_cursor += desc_bytes;
        let scratch_offset = scratch_cursor;
        scratch_cursor += scratch_bytes.max(256).next_multiple_of(256);

        planned.push(PlannedBake {
            req,
            omm_stride_bytes: stride,
            data_offset,
            desc_offset,
            scratch_offset,
            result_bytes,
            histogram,
        });
    }

    if planned.is_empty() {
        return (Vec::new(), false);
    }

    // Step 2: Allocate temporary batch buffers + shared zero-stall summary readback buffer.
    let Some(bake_inputs) = buffer(
        inputs_cursor,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        "ray tracing OMM bake inputs",
    ) else {
        return (Vec::new(), false);
    };
    let omm_scratch = if scratch_cursor > 0 {
        let Some(buf) = buffer(
            scratch_cursor,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            "ray tracing OMM array scratch",
        ) else {
            return (Vec::new(), false);
        };
        Some(buf)
    } else {
        None
    };
    let Some(summary_batch) = OmmSummaryBatch::allocate(planned.len() as u32) else {
        return (Vec::new(), false);
    };

    // SAFETY: live D3D12 buffers.
    let inputs_base = unsafe { bake_inputs.GetGPUVirtualAddress() };
    let scratch_base = omm_scratch
        .as_ref()
        .map_or(0, |b| unsafe { b.GetGPUVirtualAddress() });
    let summary_base = unsafe { summary_batch.resource.GetGPUVirtualAddress() };

    hl.keep(&bake_inputs);
    if let Some(ref s) = omm_scratch {
        hl.keep(s);
    }
    hl.keep(&summary_batch.resource);

    // Transition summary buffer COMMON -> UNORDERED_ACCESS once for the batch.
    // SAFETY: newly allocated `shared_scratch` begins in `COMMON`.
    unsafe {
        cmd.ResourceBarrier(&[transition(
            &summary_batch.resource,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }

    // Step 3: Allocate persistent OMM index buffer + `SlabLease` per non-classify-only geometry,
    // and dispatch `omm_bake` compute passes.
    let mut results = Vec::with_capacity(planned.len());
    let mut to_transition_srv: Vec<ID3D12Resource> = Vec::with_capacity(planned.len() + 1);
    to_transition_srv.push(bake_inputs.clone());
    let mut omm_array_builds: Vec<(
        usize,
        u64,
        u64,
        u64,
        u64,
        D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY,
    )> = Vec::new();

    let mut bound_heap_raw: usize = 0;
    let mut bound_2m: Option<bool> = None;
    let mut ran_heaps = false;

    for (slot_idx, item) in planned.into_iter().enumerate() {
        let req = item.req;
        let is_2m = req.access.heap_size > 1_000_000;
        let Some(pso) = (if is_2m {
            baker.pso_2m.as_ref()
        } else {
            baker.pso_1m.as_ref()
        }) else {
            continue;
        };
        let heap_raw = req.access.view_heap.as_raw() as usize;

        // Allocate persistent buffers if full OMM mode.
        let (array_lease, index_pair) = if req.classify_only {
            (None, None)
        } else {
            let Some(lease) = SlabLease::for_structure(item.result_bytes) else {
                continue;
            };
            let idx_bytes = (u64::from(req.tri_count) * 4).next_multiple_of(256);
            let Some(idx_buf) = buffer(
                idx_bytes,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                "ray tracing OMM index buffer",
            ) else {
                continue;
            };
            // SAFETY: live buffer.
            let idx_gpu = unsafe { idx_buf.GetGPUVirtualAddress() };
            to_transition_srv.push(idx_buf.clone());
            (Some(Arc::new(lease)), Some((idx_buf, idx_gpu)))
        };

        // Keep view heap, shift table, UV VB, and alpha texture alive on `hl`.
        hl.keep(&req.access.view_heap);
        hl.keep(&req.access.shift_buf);
        hl.keep(&req.access.uv_res);
        hl.keep(&req.access.alpha_res);

        if bound_heap_raw != heap_raw {
            // SAFETY: open compute-capable list and live shader-visible view heap.
            unsafe {
                cmd.SetDescriptorHeaps(&[Some(req.access.view_heap.clone())]);
                cmd.SetComputeRootSignature(&baker.signature);
            }
            bound_heap_raw = heap_raw;
            bound_2m = None;
            ran_heaps = true;
        }
        if bound_2m != Some(is_2m) {
            // SAFETY: matching root signature already bound above.
            unsafe { cmd.SetPipelineState(pso) };
            bound_2m = Some(is_2m);
        }

        let (idx_src_gpu, idx_bias) = if req.index_width != 0 && req.index_gpu != 0 {
            (req.index_gpu & !15, (req.index_gpu & 15) as u32)
        } else {
            // Safe GENERIC_READ dummy SRV when geometry is non-indexed.
            (req.access.shift_gpu, 0u32)
        };
        let groups = MOST_GROUPS.min(req.tri_count.div_ceil(64).max(1));
        let max_mip_cfg = req.access.alpha_mips.saturating_sub(1).min(3);
        let flags_packed = u32::from(req.is_class3)
            | (u32::from(req.forbid_opaque) << 1)
            | (u32::from(req.classify_only) << 2)
            | (max_mip_cfg << 8);
        let constants: [u32; 16] = [
            req.tri_count,
            req.index_width,
            idx_bias,
            req.meta.uv_vb_srv,
            req.meta.alpha_tex_srv,
            req.subdiv_level,
            flags_packed,
            req.vertex_count,
            req.meta.uv_xform[0].to_bits(),
            req.meta.uv_xform[1].to_bits(),
            req.meta.uv_xform[2].to_bits(),
            req.meta.uv_xform[3].to_bits(),
            req.t_lo.to_bits(),
            req.t_hi.to_bits(),
            item.omm_stride_bytes,
            groups * 64,
        ];
        let u0_gpu = inputs_base + item.data_offset;
        let u1_gpu = inputs_base + item.desc_offset;
        let u2_gpu = index_pair.as_ref().map_or(inputs_base, |(_, gpu)| *gpu);
        let u3_gpu = summary_base + (slot_idx as u64) * 32;

        // SAFETY: all GPU addresses point to live buffers in valid states held by `hl`.
        unsafe {
            cmd.SetComputeRoot32BitConstants(0, 16, constants.as_ptr().cast(), 0);
            cmd.SetComputeRootShaderResourceView(1, idx_src_gpu);
            cmd.SetComputeRootShaderResourceView(2, req.access.shift_gpu);
            cmd.SetComputeRootUnorderedAccessView(3, u0_gpu);
            cmd.SetComputeRootUnorderedAccessView(4, u1_gpu);
            cmd.SetComputeRootUnorderedAccessView(5, u2_gpu);
            cmd.SetComputeRootUnorderedAccessView(6, u3_gpu);
            cmd.Dispatch(groups, 1, 1);
        }

        let (array_gpu, vram_bytes) = if let Some(ref lease) = array_lease {
            let idx_bytes = (u64::from(req.tri_count) * 4).next_multiple_of(256);
            (lease.gpu, lease.len + idx_bytes)
        } else {
            (0, 0)
        };
        let index_gpu = index_pair.as_ref().map_or(0, |(_, g)| *g);

        if let Some(ref lease) = array_lease {
            hl.keep(&lease.resource);
            hl.hold(Box::new(Arc::clone(lease)));
            omm_array_builds.push((
                results.len(),
                lease.gpu,
                scratch_base + item.scratch_offset,
                u0_gpu,
                u1_gpu,
                item.histogram,
            ));
        }
        if let Some((ref buf, _)) = index_pair {
            hl.keep(buf);
        }

        if vram_bytes > 0 {
            OMM_VRAM_BYTES.fetch_add(vram_bytes, Ordering::Relaxed);
            OMM_ARRAYS_BUILT.fetch_add(1, Ordering::Relaxed);
        }
        if req.is_class3 {
            OMM_BAKED_CLASS3.fetch_add(1, Ordering::Relaxed);
        }
        if req.forbid_opaque {
            OMM_BAKED_FORBID_OPAQUE.fetch_add(1, Ordering::Relaxed);
        }
        OMM_TRIS_BAKED.fetch_add(u64::from(req.tri_count), Ordering::Relaxed);

        let entry = Arc::new(OmmEntry {
            cache_key: req.cache_key,
            array_lease,
            index_buf: index_pair,
            array_gpu,
            index_gpu,
            subdiv_level: req.subdiv_level,
            tri_count: req.tri_count,
            vram_bytes: AtomicU64::new(vram_bytes),
            summary: Mutex::new(Some((Arc::clone(&summary_batch), slot_idx as u32))),
            decision: AtomicU8::new(if req.classify_only {
                DECISION_PENDING_CLASSIFY
            } else {
                DECISION_PENDING_OMM
            }),
            summary_polled: AtomicBool::new(false),
            forbid_opaque: req.forbid_opaque,
        });
        cache_put(req.cache_key, Arc::clone(&entry), budget_bytes);
        {
            let mut q = PENDING_OMM_POLL.lock().unwrap_or_else(|e| e.into_inner());
            if q.len() < 4096 {
                q.push_back(Arc::downgrade(&entry));
            }
        }
        results.push((req.task_index, req.geom_index, entry));
    }

    // Step 4: Single batched transition UAV -> NON_PIXEL_SHADER_RESOURCE for bake inputs & OMM indices.
    if !to_transition_srv.is_empty() && ran_heaps {
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = to_transition_srv
            .iter()
            .map(|r| {
                transition(
                    r,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )
            })
            .collect();
        // SAFETY: all listed buffers were created in `UNORDERED_ACCESS` and written above.
        unsafe { l4.ResourceBarrier(&barriers) };
    }

    // Step 5: Build DXR 1.2 `OPACITY_MICROMAP_ARRAY` acceleration structures.
    for &(_, dest_gpu, scratch_gpu, data_gpu, desc_gpu, histogram) in &omm_array_builds {
        let array_desc = D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC {
            NumOmmHistogramEntries: 1,
            _pad0: 0,
            pOmmHistogram: &histogram,
            InputBuffer: data_gpu,
            PerOmmDescs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                StartAddress: desc_gpu,
                StrideInBytes: size_of::<D3D12_RAYTRACING_OPACITY_MICROMAP_DESC>() as u64,
            },
        };
        let build_desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: dest_gpu,
            Inputs: omm_array_inputs(
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
                &array_desc,
            ),
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch_gpu,
        };
        // SAFETY: `build_desc` + `array_desc` match Windows SDK 10.0.26100.0 ABI (verified on RTX 5090).
        unsafe {
            l4.BuildRaytracingAccelerationStructure(&build_desc, None);
        }
    }

    (results, ran_heaps)
}

// =================================================================================================
// 8. Pinned DXR 1.2 BLAS Geometry Input Builder (`OmmBuildBacking`)
// =================================================================================================

/// Pinned heap storage keeping `pTriangles` and `pOmmLinkage` pointers valid throughout
/// `GetRaytracingAccelerationStructurePrebuildInfo` and `BuildRaytracingAccelerationStructure`.
pub(super) struct OmmBuildBacking {
    _triangles: Box<[D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC]>,
    _linkages: Box<[D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC]>,
    pub(super) descs: Box<[D3D12_RAYTRACING_GEOMETRY_DESC_DXR12]>,
}

impl OmmBuildBacking {
    /// Constructs pinned DXR 1.2 geometry descriptors (`OMM_TRIANGLES` for OMM-linked geometries,
    /// standard `TRIANGLES` for the rest, applying `force_opaque` where promoted).
    pub(super) fn from_geometries(
        geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC],
        entries: &[Option<Arc<OmmEntry>>],
        force_opaque: &[bool],
    ) -> Self {
        let n = geoms.len();
        let mut triangles_vec = Vec::with_capacity(n);
        let mut linkages_vec = Vec::with_capacity(n);
        let mut has_omm = vec![false; n];

        for (i, g) in geoms.iter().enumerate() {
            // SAFETY: all prepared host geometries are triangle descriptors.
            triangles_vec.push(unsafe { g.Anonymous.Triangles });
            if let Some(Some(entry)) = entries.get(i)
                && !force_opaque.get(i).copied().unwrap_or(false)
                && entry.has_live_omm()
            {
                linkages_vec.push(entry.linkage_desc());
                has_omm[i] = true;
            } else {
                linkages_vec.push(D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC::default());
            }
        }

        let triangles = triangles_vec.into_boxed_slice();
        let linkages = linkages_vec.into_boxed_slice();
        let mut descs_vec = Vec::with_capacity(n);

        for (i, g) in geoms.iter().enumerate() {
            let forced = force_opaque.get(i).copied().unwrap_or(false);
            let mut flags = g.Flags.0;
            if forced {
                flags |= D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0;
            }
            if has_omm[i] {
                descs_vec.push(D3D12_RAYTRACING_GEOMETRY_DESC_DXR12::omm_triangles(
                    D3D12_RAYTRACING_GEOMETRY_FLAGS(
                        flags & !D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0,
                    ),
                    &raw const triangles[i],
                    &raw const linkages[i],
                ));
            } else {
                let mut plain = *g;
                plain.Flags = D3D12_RAYTRACING_GEOMETRY_FLAGS(flags);
                descs_vec.push(D3D12_RAYTRACING_GEOMETRY_DESC_DXR12::from_plain(plain));
            }
        }

        Self {
            _triangles: triangles,
            _linkages: linkages,
            descs: descs_vec.into_boxed_slice(),
        }
    }

    /// Returns a `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` borrowing `self.descs`.
    /// Callers MUST keep `self` alive until the D3D12 prebuild/build call returns.
    pub(super) fn build_inputs(
        &self,
        flags: u32,
    ) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        let d3d_slice = D3D12_RAYTRACING_GEOMETRY_DESC_DXR12::as_d3d12_slice(&self.descs);
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags as i32),
            NumDescs: d3d_slice.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: d3d_slice.as_ptr(),
            },
        }
    }
}

/// Evaluates per-geometry OMM / Tier-0 `FORCE_OPAQUE` eligibility for a bottom-level BLAS,
/// returning `(entries, force_opaque_mask, bake_requests, material_sig, uses_omm_triangles)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_blas_omm(
    task_index: usize,
    blas_name: u64,
    host_geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    title_ib_vb: &[(u64, u64)],
    allow_new_bakes: bool,
    policy: OmmPolicy,
) -> (
    Vec<Option<Arc<OmmEntry>>>,
    Vec<bool>,
    Vec<BakeRequest>,
    u64,
    bool,
) {
    let n = host_geometries.len();
    let mut entries: Vec<Option<Arc<OmmEntry>>> = vec![None; n];
    let mut force_opaque = vec![false; n];
    let mut requests = Vec::new();
    let mut mat_sig = 0u64;
    let mut uses_omm = false;

    if (!policy.omm_enabled && !policy.force_opaque_enabled) || n == 0 || title_ib_vb.len() != n {
        return (entries, force_opaque, requests, 0, false);
    }

    let observed = observed_blas_meta(blas_name);
    if observed.as_ref().is_some_and(|o| o.multi_material) {
        OMM_SKIPPED_MULTIMAT.fetch_add(1, Ordering::Relaxed);
        return (entries, force_opaque, requests, 0, false);
    }

    for (g_idx, (geom, &(ib_gpu, vb_gpu))) in
        host_geometries.iter().zip(title_ib_vb.iter()).enumerate()
    {
        let already_opaque = (geom.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0) != 0;
        if already_opaque {
            continue;
        }
        // Prefer TLAS-observed per-geometry metadata (includes `shadow_masked` & `multi_material`),
        // falling back to primary paired `(ib_gpu, vb_gpu)` metadata from `0x04EE_0570`/`0x04EE_0430`.
        let mut meta = match observed.as_ref().and_then(|o| o.geoms.get(g_idx).copied()) {
            Some(obs_m) => obs_m,
            None => match lookup_geom_meta(ib_gpu, vb_gpu) {
                Some(prim_m) => prim_m,
                None => continue,
            },
        };
        if let Some(obs) = &observed {
            meta.multi_material |= obs.multi_material;
            meta.shadow_masked |= obs.shadow_masked;
        }

        let (is_class3, forbid_opaque, t_lo, t_hi) = match check_eligibility(&meta, already_opaque)
        {
            Eligibility::SkipAlreadyOpaque => continue,
            Eligibility::SkipMultiMat => {
                OMM_SKIPPED_MULTIMAT.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            Eligibility::SkipSpecialSurface | Eligibility::SkipNonAlpha => {
                OMM_SKIPPED_NONALPHA.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            Eligibility::SkipShadowCard => {
                OMM_SKIPPED_SHADOWCARD.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            Eligibility::Eligible {
                is_class3,
                forbid_opaque,
                t_lo,
                t_hi,
            } => (is_class3, forbid_opaque, t_lo, t_hi),
        };

        // SAFETY: prepared geometry is a triangle geometry.
        let tri = unsafe { geom.Anonymous.Triangles };
        let tri_count = if tri.IndexCount != 0 {
            tri.IndexCount / 3
        } else {
            tri.VertexCount / 3
        };
        if tri_count == 0 || tri_count > MAX_OMM_TRIS_PER_GEOM {
            continue;
        }

        let m_hash = meta.material_hash();
        mat_sig ^= m_hash.rotate_left((g_idx as u32) & 31);
        let key = OmmCacheKey {
            ib_gpu,
            vb_gpu,
            tri_count,
            material_sig: m_hash,
            subdiv_level: policy.subdiv_level,
        };

        // Check 0-VRAM finalized decision cache first (never evicted by VRAM pressure, preventing
        // infinite re-bakes of `DECISION_PLAIN` or `DECISION_FORCE_OPAQUE` geometries).
        if let Some(dec) = decision_cache_get(&key) {
            match dec {
                DECISION_FORCE_OPAQUE if !forbid_opaque && policy.force_opaque_enabled => {
                    force_opaque[g_idx] = true;
                    continue;
                }
                DECISION_PLAIN => {
                    continue;
                }
                _ => {}
            }
        }

        // Check LRU OMM cache next (0 GPU work on `0x2b` refits!).
        if let Some(cached) = cache_get(&key) {
            let decision = cached.poll_decision();
            match decision {
                DECISION_FORCE_OPAQUE if !forbid_opaque && policy.force_opaque_enabled => {
                    force_opaque[g_idx] = true;
                    entries[g_idx] = Some(cached);
                    continue;
                }
                DECISION_PENDING_OMM | DECISION_KEEP_OMM
                    if policy.omm_enabled && cached.has_live_omm() =>
                {
                    uses_omm = true;
                    entries[g_idx] = Some(cached);
                    continue;
                }
                DECISION_PLAIN | DECISION_PENDING_CLASSIFY => {
                    entries[g_idx] = Some(cached);
                    continue;
                }
                _ => {
                    // Stale decision (e.g. OMM evicted or disabled); fall through cleanly.
                }
            }
        }

        if !allow_new_bakes {
            continue;
        }
        let classify_only =
            !policy.omm_enabled || !policy.allow_new_omm_bakes || tri_count < MIN_OMM_TRIS_PER_GEOM;
        if classify_only
            && (forbid_opaque
                || !policy.force_opaque_enabled
                || (!policy.allow_new_omm_bakes && policy.omm_enabled))
        {
            continue;
        }
        if !classify_only && cache_in_cooldown(&key, crate::frame::frame_index()) {
            continue;
        }
        if !has_frame_bake_room() {
            continue;
        }

        match crate::descriptor::inspect_omm_views(meta.uv_vb_srv, meta.alpha_tex_srv) {
            OmmViewProbe::Ready(access) => {
                if !try_take_frame_bake(tri_count) {
                    continue;
                }
                let index_width = if tri.IndexFormat
                    == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_UINT
                {
                    2
                } else if tri.IndexFormat == DXGI_FORMAT_R32_UINT {
                    4
                } else {
                    0
                };
                requests.push(BakeRequest {
                    task_index,
                    geom_index: g_idx,
                    cache_key: key,
                    meta,
                    access,
                    is_class3,
                    forbid_opaque,
                    classify_only,
                    t_lo,
                    t_hi,
                    subdiv_level: policy.subdiv_level,
                    tri_count,
                    vertex_count: tri.VertexCount,
                    index_width,
                    index_gpu: tri.IndexBuffer,
                });
            }
            OmmViewProbe::LowMip => {
                OMM_SKIPPED_LOWMIP.fetch_add(1, Ordering::Relaxed);
            }
            OmmViewProbe::Unavailable => {}
        }
    }

    (entries, force_opaque, requests, mat_sig, uses_omm)
}

#[inline]
pub(super) fn note_static_upgrade() {
    OMM_STATIC_UPGRADES.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(super) fn note_plain_revert() {
    OMM_PLAIN_REVERTS.fetch_add(1, Ordering::Relaxed);
}

// =================================================================================================
// 9. Unit Tests (Zero-Regression Guards, Multi-Hardware Policy, LRU Cache, TLAS Observation, DXIL)
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_meta() -> HitGeomMeta {
        HitGeomMeta {
            flags0: 3, // class-3 foliage
            flags1: 0,
            uv_vb_srv: 1200,
            alpha_tex_srv: 5400,
            uv_xform: [1.0, 1.0, 0.0, 0.0],
            alpha_cutoff: 0.5,
            multi_material: false,
            shadow_masked: false,
        }
    }

    #[test]
    fn raw_hit_record_decoding_matches_verified_offsets() {
        let mut raw = [0u8; HIT_RECORD_STRIDE];
        raw[0x00..0x04].copy_from_slice(&0x0000_0003u32.to_le_bytes());
        raw[0x04..0x08].copy_from_slice(&0x0000_0040u32.to_le_bytes());
        // Upper 5 bits carry metadata flags that must be masked off (`& 0x07FF_FFFF`).
        raw[0x10..0x14].copy_from_slice(&(0xA000_0000u32 | 12345u32).to_le_bytes());
        raw[0x34..0x38].copy_from_slice(&(0xF800_0000u32 | 67890u32).to_le_bytes());
        raw[0x44..0x48].copy_from_slice(&2.0f32.to_le_bytes());
        raw[0x48..0x4C].copy_from_slice(&3.0f32.to_le_bytes());
        raw[0x4C..0x50].copy_from_slice(&0.25f32.to_le_bytes());
        raw[0x50..0x54].copy_from_slice(&(-0.5f32).to_le_bytes());
        raw[0x54..0x58].copy_from_slice(&0.45f32.to_le_bytes());

        let m = HitGeomMeta::from_raw_record(&raw);
        assert_eq!(m.flags0, 3);
        assert_eq!(m.flags1, 0x40);
        assert_eq!(m.uv_vb_srv, 12345);
        assert_eq!(m.alpha_tex_srv, 67890);
        assert_eq!(m.uv_xform, [2.0, 3.0, 0.25, -0.5]);
        assert!((m.alpha_cutoff - 0.45).abs() < 1e-6);
    }

    #[test]
    fn iron_safety_guards_reject_every_forbidden_surface() {
        // Glass / water / decals / emissive bits in `0x3DA00`:
        for bit in [0x0200u32, 0x0800, 0x1000, 0x4000, 0x8000, 0x10000, 0x20000] {
            let mut m = sample_meta();
            m.flags0 |= bit;
            assert_eq!(
                check_eligibility(&m, false),
                Eligibility::SkipSpecialSurface,
                "flag bit {bit:#x} must never use OMM or FORCE_OPAQUE"
            );
        }

        // World-space projected shadow card (`flags1 & 0x20`):
        let mut shadow_card = sample_meta();
        shadow_card.flags1 |= SHADOW_CARD_FLAG;
        assert_eq!(
            check_eligibility(&shadow_card, false),
            Eligibility::SkipShadowCard
        );

        // Multi-material shared BLAS:
        let mut mm = sample_meta();
        mm.multi_material = true;
        assert_eq!(check_eligibility(&mm, false), Eligibility::SkipMultiMat);

        // Already opaque geometry:
        assert_eq!(
            check_eligibility(&sample_meta(), true),
            Eligibility::SkipAlreadyOpaque
        );

        // Missing alpha texture or UV VB:
        let mut no_alpha = sample_meta();
        no_alpha.alpha_tex_srv = 0;
        assert_eq!(
            check_eligibility(&no_alpha, false),
            Eligibility::SkipNonAlpha
        );

        // Class-3 shadow parity: `is_class3 == true`, `forbid_opaque == false` even when shadow_masked!
        let mut c3 = sample_meta();
        c3.shadow_masked = true;
        match check_eligibility(&c3, false) {
            Eligibility::Eligible {
                is_class3,
                forbid_opaque,
                t_lo,
                t_hi,
            } => {
                assert!(is_class3);
                assert!(!forbid_opaque);
                assert!((t_lo - 0.08).abs() < 1e-5);
                assert!((t_hi - 0.55).abs() < 1e-5);
            }
            other => panic!("expected Eligible for class-3 foliage, got {other:?}"),
        }

        // Non-class-3 shadow-masked: MUST set `forbid_opaque = true` so RTShadowTrace32* stays bit-exact!
        let mut non_c3 = sample_meta();
        non_c3.flags0 = 1;
        non_c3.shadow_masked = true;
        match check_eligibility(&non_c3, false) {
            Eligibility::Eligible {
                is_class3,
                forbid_opaque,
                ..
            } => {
                assert!(!is_class3);
                assert!(forbid_opaque);
            }
            other => panic!(
                "expected Eligible(forbid_opaque) for non-class-3 shadow-masked, got {other:?}"
            ),
        }
    }

    #[test]
    fn multi_hardware_policy_scales_across_dxr11_and_dxr12_gpus() {
        // RTX 5090 (32 GiB, DXR 1.2, NVIDIA): 512 MB, L=3, OMM + new bakes + FORCE_OPAQUE ON
        let p5090 = omm_policy_for(
            12,
            0x69,
            true,
            32 * GIB,
            false,
            Pressure::Normal,
            true,
            None,
            true,
            None,
            None,
        );
        assert!(p5090.omm_enabled);
        assert!(p5090.allow_new_omm_bakes);
        assert!(p5090.force_opaque_enabled);
        assert_eq!(p5090.subdiv_level, 3);
        assert_eq!(p5090.budget_bytes, 512 * MIB);

        // RTX 4090 (24 GiB, DXR 1.2, NVIDIA): 384 MB, L=3
        let p4090 = omm_policy_for(
            12,
            0x69,
            true,
            24 * GIB,
            false,
            Pressure::Normal,
            true,
            None,
            true,
            None,
            None,
        );
        assert!(p4090.omm_enabled);
        assert!(p4090.allow_new_omm_bakes);
        assert_eq!(p4090.subdiv_level, 3);
        assert_eq!(p4090.budget_bytes, 384 * MIB);

        // RTX 5080 / 5070 Ti (16 GiB, DXR 1.2, NVIDIA): 160 MB, L=2
        let p5080 = omm_policy_for(
            12,
            0x69,
            true,
            16 * GIB,
            false,
            Pressure::Normal,
            true,
            None,
            true,
            None,
            None,
        );
        assert!(p5080.omm_enabled);
        assert_eq!(p5080.subdiv_level, 2);
        assert_eq!(p5080.budget_bytes, 160 * MIB);

        // RTX 4070 / 5070 (12 GiB, DXR 1.2, NVIDIA): 96 MB, L=2
        let p4070 = omm_policy_for(
            12,
            0x69,
            true,
            12 * GIB,
            false,
            Pressure::Normal,
            true,
            None,
            true,
            None,
            None,
        );
        assert!(p4070.omm_enabled);
        assert_eq!(p4070.subdiv_level, 2);
        assert_eq!(p4070.budget_bytes, 96 * MIB);

        // SoftCapped (VRAM or commit pressure): halves budget and pauses new OMM bakes
        let psoft = omm_policy_for(
            12,
            0x69,
            true,
            32 * GIB,
            false,
            Pressure::SoftCapped,
            true,
            None,
            true,
            None,
            None,
        );
        assert!(psoft.omm_enabled);
        assert!(!psoft.allow_new_omm_bakes);
        assert_eq!(psoft.budget_bytes, 256 * MIB);

        // 8 GiB DXR 1.2 GPU: 0 MB OMM, Tier-0 FORCE_OPAQUE ON
        let p8g = omm_policy_for(
            12,
            0x69,
            true,
            8 * GIB,
            false,
            Pressure::Normal,
            true,
            None,
            true,
            None,
            None,
        );
        assert!(!p8g.omm_enabled);
        assert!(!p8g.allow_new_omm_bakes);
        assert!(p8g.force_opaque_enabled);
        assert_eq!(p8g.budget_bytes, 0);

        // RTX 3080 / RDNA 3 / Intel Arc (DXR 1.1): OMM cleanly OFF, Tier-0 FORCE_OPAQUE ON
        let pdxr11 = omm_policy_for(
            11,
            0x66,
            false,
            16 * GIB,
            false,
            Pressure::Normal,
            true,
            None,
            true,
            None,
            None,
        );
        assert!(!pdxr11.omm_enabled);
        assert!(pdxr11.force_opaque_enabled);
        assert_eq!(pdxr11.budget_bytes, 0);

        // Non-NVIDIA Tier 1.2 (RDNA 4): auto conservative (FORCE_OPAQUE only), opt-in via explicit=Some(true)
        let prdna4_auto = omm_policy_for(
            12,
            0x69,
            false,
            16 * GIB,
            false,
            Pressure::Normal,
            true,
            None,
            true,
            None,
            None,
        );
        assert!(!prdna4_auto.omm_enabled);
        assert!(prdna4_auto.force_opaque_enabled);
        let prdna4_opt = omm_policy_for(
            12,
            0x69,
            false,
            16 * GIB,
            false,
            Pressure::Normal,
            true,
            Some(true),
            true,
            None,
            None,
        );
        assert!(prdna4_opt.omm_enabled);
        assert_eq!(prdna4_opt.budget_bytes, 160 * MIB);

        // Pressure downgrade drops OMM budget to 0 cleanly
        let ppress = omm_policy_for(
            12,
            0x69,
            true,
            32 * GIB,
            false,
            Pressure::PriorityDowngrade,
            true,
            None,
            true,
            None,
            None,
        );
        assert!(!ppress.omm_enabled);
        assert!(!ppress.allow_new_omm_bakes);
        assert_eq!(ppress.budget_bytes, 0);

        // AMD RDNA 2 RT safe mode disables Tier-0 FORCE_OPAQUE / L0 summary UAV baking cleanly
        // while leaving non-RDNA 2 (e.g. RDNA 3/4 & NVIDIA) policies completely untouched.
        let rdna2_raw = omm_policy_for(
            11,
            0x66,
            false,
            16 * GIB,
            false,
            Pressure::Normal,
            true,
            None,
            true,
            None,
            None,
        );
        assert!(rdna2_raw.force_opaque_enabled);
        let rdna2_safe = apply_rdna2_rt_safe_omm_policy(rdna2_raw, true);
        assert!(!rdna2_safe.omm_enabled);
        assert!(!rdna2_safe.allow_new_omm_bakes);
        assert!(!rdna2_safe.force_opaque_enabled);
        assert_eq!(rdna2_safe.budget_bytes, 0);
        assert_eq!(apply_rdna2_rt_safe_omm_policy(rdna2_raw, false), rdna2_raw);
    }

    #[test]
    fn tlas_observer_detects_multi_material_and_queues_static_upgrades() {
        let mut shapes = HashMap::new();
        shapes.insert(
            0x1000,
            BlasShape {
                geom_count: 1,
                has_non_opaque: true,
                non_opaque_mask: 1,
                is_static: true,
                omm_or_forced: false,
                material_sig: 0,
            },
        );
        shapes.insert(
            0x2000,
            BlasShape {
                geom_count: 1,
                has_non_opaque: true,
                non_opaque_mask: 1,
                is_static: false,
                omm_or_forced: true,
                material_sig: 0,
            },
        );

        let make_inst = |blas: u64, contrib: u32, mask: u8| -> [u8; 64] {
            let mut b = [0u8; 64];
            b[51] = mask;
            b[52..56].copy_from_slice(&contrib.to_le_bytes());
            b[56..64].copy_from_slice(&blas.to_le_bytes());
            b
        };

        let mut raw = Vec::new();
        // Static BLAS 0x1000 instantiated twice with IDENTICAL material (contrib 10)
        raw.extend_from_slice(&make_inst(0x1000, 10, 0xFF));
        raw.extend_from_slice(&make_inst(0x1000, 10, 0xFF));
        // Already-OMM BLAS 0x2000 instantiated with TWO DIFFERING materials (contrib 20 & 21) -> MUST REVERT!
        raw.extend_from_slice(&make_inst(0x2000, 20, 0xFF));
        raw.extend_from_slice(&make_inst(0x2000, 21, 0xFF));

        let m_a = sample_meta();
        let mut m_b = sample_meta();
        m_b.alpha_tex_srv = 9999;

        let mut observed = HashMap::new();
        let (upgrades, reverts) =
            merge_tlas_observations(&raw, &shapes, &mut observed, |idx| match idx {
                10 | 20 => Some(m_a),
                21 => Some(m_b),
                _ => None,
            });

        assert_eq!(upgrades, vec![0x1000]);
        assert_eq!(reverts, vec![0x2000]);
        assert!(!observed[&0x1000].multi_material);
        assert!(observed[&0x2000].multi_material);
    }

    #[test]
    fn lru_omm_cache_enforces_vram_cap_hysteresis_cooldown_and_reconciliation() {
        let mut cache = LruOmmCache::<u32>::new();
        let k = |id: u64| OmmCacheKey {
            ib_gpu: id,
            vb_gpu: id,
            tri_count: 100,
            material_sig: id,
            subdiv_level: 3,
        };
        assert!(cache.insert(k(1), 40, 1, 100, 10).is_empty());
        assert!(cache.insert(k(2), 40, 2, 100, 10).is_empty());
        // Touch key 1 so key 2 becomes LRU.
        assert_eq!(cache.get_touch(&k(1)), Some(&1));
        // Inserting 40 B takes total to 120 > 100 -> evicts down to <= 85% (85 B), dropping key 2.
        let evicted = cache.insert(k(3), 40, 3, 100, 10);
        assert_eq!(evicted, vec![2]);
        assert_eq!(cache.bytes, 80);
        // Evicted key 2 enters cooldown for EVICTION_COOLDOWN_FRAMES.
        assert!(cache.is_in_cooldown(&k(2), 10));
        assert!(cache.is_in_cooldown(&k(2), 10 + EVICTION_COOLDOWN_FRAMES - 1));
        assert!(!cache.is_in_cooldown(&k(2), 10 + EVICTION_COOLDOWN_FRAMES));

        // Reconciling live bytes reclaims phantom bytes when an entry frees its VRAM.
        cache.reconcile_bytes(|&v| if v == 1 { 0 } else { 40 });
        assert_eq!(cache.bytes, 40);
        // Now inserting 40 B fits without triggering spurious eviction!
        assert!(cache.insert(k(4), 40, 4, 100, 11).is_empty());
        assert_eq!(cache.bytes, 80);
    }

    #[test]
    fn frame_omm_budget_caps_bakes_tris_and_upgrades_per_frame() {
        let mut b = FrameOmmBudget::default();
        assert_eq!(
            b.remaining_static_upgrades(1),
            MAX_STATIC_UPGRADES_PER_FRAME as usize
        );
        b.consume_static_upgrade(1);
        b.consume_static_upgrade(1);
        assert_eq!(b.remaining_static_upgrades(1), 0);

        assert!(b.can_take_dynamic_upgrade(1));
        b.consume_dynamic_upgrade(1);
        b.consume_dynamic_upgrade(1);
        assert!(!b.can_take_dynamic_upgrade(1));

        // First bake allowed even if large; subsequent bakes enforce tri + count caps.
        assert!(b.try_take_bake(1, 10_000));
        assert!(b.try_take_bake(1, 6_000));
        assert!(!b.try_take_bake(1, 1_000)); // 17,000 > MAX_OMM_BAKE_TRIS_PER_FRAME
        assert!(b.try_take_bake(1, 384)); // fits exact cap
        assert!(b.try_take_bake(1, 0));
        assert!(!b.try_take_bake(1, 1)); // hit MAX_OMM_BAKES_PER_FRAME

        // Advancing to frame 2 resets all per-frame budgets cleanly.
        assert_eq!(
            b.remaining_static_upgrades(2),
            MAX_STATIC_UPGRADES_PER_FRAME as usize
        );
        assert!(b.can_take_dynamic_upgrade(2));
        assert!(b.try_take_bake(2, 50_000)); // single large mesh allowed as 1st bake
        assert!(!b.try_take_bake(2, 100)); // 2nd bake blocked by tri budget
    }

    #[test]
    fn decision_cache_retains_zero_vram_outcomes_without_vram_eviction() {
        let mut dc = DecisionCache::new();
        let k = OmmCacheKey {
            ib_gpu: 0x100,
            vb_gpu: 0x200,
            tri_count: 64,
            material_sig: 0xABCD,
            subdiv_level: 3,
        };
        assert_eq!(dc.get(&k), None);
        dc.insert(k, DECISION_PLAIN);
        assert_eq!(dc.get(&k), Some(DECISION_PLAIN));
        dc.insert(k, DECISION_FORCE_OPAQUE);
        assert_eq!(dc.get(&k), Some(DECISION_FORCE_OPAQUE));
    }

    #[test]
    fn embedded_omm_bake_dxil_containers_are_valid_dxbc() {
        assert!(OMM_BAKE_1M_DXIL.len() > 1024);
        assert!(OMM_BAKE_2M_DXIL.len() > 1024);
        assert_eq!(&OMM_BAKE_1M_DXIL[0..4], b"DXBC");
        assert_eq!(&OMM_BAKE_2M_DXIL[0..4], b"DXBC");
    }
}
