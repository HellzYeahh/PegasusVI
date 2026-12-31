//! Clean-room PegasusVI 8 GB VRAM Survival Kit (`PEGASUS_LOW_VRAM_SURVIVAL`).
//!
//! Automatically engages ONLY on GPUs with `< 10 GiB` physical dedicated VRAM
//! (e.g., 8 GB RTX 3060 Ti / 3070 / 4060 / RX 6600 / 7600 / Intel Arc A750),
//! or when explicitly forced via `PEGASUS_LOW_VRAM_SURVIVAL=1` for verification.
//! Strictly mutually exclusive with [`crate::resident`] (`HighVramResident`, `>= 20 GiB`)
//! and incurs zero overhead on `>= 12 GiB` GPUs (single relaxed atomic check).
//!
//! When active, coordinates:
//! 1. Elevating critical frame/G-buffer/depth/shadow/UAV render targets (`0x1 | 0x2 | 0x4`)
//!    to `D3D12_RESIDENCY_PRIORITY_HIGH` while keeping streamed textures at `NORMAL`.
//! 2. Tightening the working VRAM ceiling to `Budget - 1.0 GiB`, shrinking kept-mip and
//!    idle staging/heap ceilings, and clamping the first-filled mip bias floor gracefully
//!    under VRAM pressure without thrashing.
//! 3. Treating NGX `OutOfGPUMemory` (`0xBAD0_000D`) and Streamline `eWarnOutOfVRAM` (`4`)
//!    as clean non-fatal warnings with graceful native fallback.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// Environment switch controlling 8 GB VRAM Survival Mode (`auto` | `1`/`on` | `0`/`off`).
pub const LOW_VRAM_SURVIVAL_ENV: &str = "PEGASUS_LOW_VRAM_SURVIVAL";

/// Dedicated VRAM upper bound for automatic activation (`< 10 GiB`).
pub const LOW_VRAM_THRESHOLD_BYTES: u64 = 10 * GIB;
/// Headroom preserved below DXGI local budget (`Budget - 1.0 GiB`).
pub const SURVIVAL_HEADROOM_BYTES: u64 = GIB;
/// Near-OOM headroom below DXGI local budget triggering emergency level-1 mip drop
/// and zeroing the kept-mip floor (`Budget - 384 MiB`, ~94.4% of a 6.85 GiB budget).
/// Leaves normal and soft-capped 8 GB gameplay at `auto_mip_drop = 0` so explicit
/// console `texture_detail = full` parity is preserved.
pub const SURVIVAL_EMERGENCY_HEADROOM_BYTES: u64 = 384 * MIB;
/// Tighter legacy alias kept for callers inspecting severe pressure headroom (`384 MiB`).
pub const SURVIVAL_SEVERE_HEADROOM_BYTES: u64 = SURVIVAL_EMERGENCY_HEADROOM_BYTES;
/// Asymmetric recovery hysteresis for automatic emergency mip-drop transitions (`384 MiB`),
/// preventing boundary ping-pong and texture re-stream storms.
pub const SURVIVAL_MIP_DROP_HYSTERESIS_BYTES: u64 = 384 * MIB;
/// Maximum kept-mip cache size while below ceiling on `< 10 GiB` GPUs (`128 MiB`).
pub const SURVIVAL_KEPT_MIP_MAX_BYTES: u64 = 128 * MIB;
/// Minimum kept-mip cache size while comfortably below ceiling (`64 MiB`).
const SURVIVAL_KEPT_MIP_MIN_BYTES: u64 = 64 * MIB;
/// Non-zero hot kept-mip working floor (`32 MiB`) maintained under soft pressure or
/// shared-spill back-off so hot textures do not enter a `0 MB` re-stream eviction storm.
/// Drops to `0` only under genuine near-OOM emergency (`in_use >= Budget - 384 MiB`).
pub const SURVIVAL_KEPT_MIP_FLOOR_BYTES: u64 = 32 * MIB;
/// Accelerated idle staging arena release window (`1.5 s` vs `5.0 s` default).
pub const SURVIVAL_STAGING_IDLE_MS: u64 = 1_500;
/// WDDM PCIe shared-memory spill entry watermark (`1,152 MiB`) for `< 10 GiB` GPUs.
pub const SHARED_SPILL_WATERMARK_MIB: u64 = 1_152;
/// Hysteresis debounce band (`288 MiB`): shared-spill latch clears only below `864 MiB`.
pub const BUDGET_DEBOUNCE_MIB: u64 = 288;
/// Maximum automatic mip-drop level under genuine near-OOM VRAM exhaustion (`2`).
pub const MAX_AUTO_MIP_DROP: u32 = 2;
/// NGX `NVSDK_NGX_Result_FAIL_OutOfGPUMemory`.
pub const NGX_OUT_OF_GPU_MEMORY: u32 = 0xBAD0_000D;
/// NVIDIA Streamline `sl::Result::eWarnOutOfVRAM` (`4`).
pub const SL_WARN_OUT_OF_VRAM: u32 = 4;

/// Resolved activation policy from `PEGASUS_LOW_VRAM_SURVIVAL`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Automatic on `< 10 GiB` dedicated VRAM GPUs; completely inactive on `>= 10 GiB`.
    Auto,
    /// Force active (for testing) unless `HighVramResident` is active.
    ForceOn,
    /// Force disabled on all GPUs.
    ForceOff,
}

/// Parses `PEGASUS_LOW_VRAM_SURVIVAL` (`auto` default; `1|on|true|yes|force` -> `ForceOn`;
/// `0|off|false|no|disabled` -> `ForceOff`).
pub fn parse_policy(raw: Option<&str>) -> Policy {
    match raw.map(|v| v.trim().to_ascii_lowercase()) {
        None => Policy::Auto,
        Some(v) if v.is_empty() || v == "auto" => Policy::Auto,
        Some(v) if matches!(v.as_str(), "1" | "on" | "true" | "yes" | "force") => Policy::ForceOn,
        Some(v) if matches!(v.as_str(), "0" | "off" | "false" | "no" | "disabled") => {
            Policy::ForceOff
        }
        Some(_) => Policy::Auto,
    }
}

pub(crate) fn env_policy() -> Policy {
    static POLICY: OnceLock<Policy> = OnceLock::new();
    *POLICY.get_or_init(|| {
        let raw = pegasus_core::env::var(LOW_VRAM_SURVIVAL_ENV).ok();
        parse_policy(raw.as_deref())
    })
}

/// Pure eligibility evaluation enforcing strict mutual exclusion with `HighVramResident`.
#[inline]
pub const fn evaluate_active(policy: Policy, dedicated_bytes: u64, resident_active: bool) -> bool {
    if resident_active {
        return false;
    }
    match policy {
        Policy::Auto => dedicated_bytes > 0 && dedicated_bytes < LOW_VRAM_THRESHOLD_BYTES,
        Policy::ForceOn => true,
        Policy::ForceOff => false,
    }
}

/// Working VRAM ceiling (`Budget - 1.0 GiB`, floored at `Budget / 2` for tiny synthetic budgets).
#[inline]
pub const fn working_ceiling(budget_bytes: u64) -> u64 {
    let sub = budget_bytes.saturating_sub(SURVIVAL_HEADROOM_BYTES);
    let half = budget_bytes / 2;
    if sub > half { sub } else { half }
}

/// Tighter placeable GPU allocation limit (`75%` of DXGI budget vs `80%` default),
/// preserving `25%` headroom while keeping hot shadow card buffers out of L0 `SHARED`.
#[inline]
pub const fn placeable_limit(budget_bytes: u64) -> u64 {
    (budget_bytes / 4) * 3
}

/// Pure hysteresis state machine for 8 GB WDDM shared-memory PCIe spill protection.
///
/// Engages when `low_vram` is active and DXGI `shared_in_use_bytes` reaches
/// [`SHARED_SPILL_WATERMARK_MIB`] (`1,152 MiB`), and stays latched until `shared_in_use_bytes`
/// falls strictly below `SHARED_SPILL_WATERMARK_MIB - BUDGET_DEBOUNCE_MIB` (`864 MiB`).
#[inline]
pub const fn evaluate_shared_spill_latch(
    survival_active: bool,
    prev_latched: bool,
    shared_in_use_bytes: u64,
) -> bool {
    if !survival_active {
        return false;
    }
    let enter_bytes = SHARED_SPILL_WATERMARK_MIB * MIB;
    let clear_bytes = (SHARED_SPILL_WATERMARK_MIB - BUDGET_DEBOUNCE_MIB) * MIB;
    if prev_latched {
        shared_in_use_bytes >= clear_bytes
    } else {
        shared_in_use_bytes >= enter_bytes
    }
}

/// Pure kept-mip cache ceiling under `< 10 GiB` survival mode:
/// - Comfortably below `working_ceiling`: `64..=128 MiB` (`budget / 64`).
/// - Above `working_ceiling` or while WDDM shared-spill protection is latched: holds a
///   `32 MiB` hot working floor (`SURVIVAL_KEPT_MIP_FLOOR_BYTES`) so repeated textures do
///   not thrash in a `0 MB` re-stream eviction storm.
/// - Genuine near-OOM emergency (`in_use >= Budget - 384 MiB`): drops to `0` immediately
///   (unless an explicit `PEGASUS_KEPT_MIPS_MB` override is set).
#[inline]
pub const fn kept_mip_ceiling_with_spill(
    budget_bytes: u64,
    in_use_bytes: u64,
    explicit_cap: Option<u64>,
    shared_spill_latched: bool,
) -> u64 {
    if let Some(cap) = explicit_cap {
        return cap;
    }
    if budget_bytes == 0 {
        return 0;
    }
    let emergency = budget_bytes.saturating_sub(SURVIVAL_EMERGENCY_HEADROOM_BYTES);
    if in_use_bytes >= emergency {
        return 0;
    }
    if shared_spill_latched || in_use_bytes >= working_ceiling(budget_bytes) {
        return SURVIVAL_KEPT_MIP_FLOOR_BYTES;
    }
    let slice = budget_bytes / 64;
    if slice < SURVIVAL_KEPT_MIP_MIN_BYTES {
        SURVIVAL_KEPT_MIP_MIN_BYTES
    } else if slice > SURVIVAL_KEPT_MIP_MAX_BYTES {
        SURVIVAL_KEPT_MIP_MAX_BYTES
    } else {
        slice
    }
}

/// Tight kept-mip cache ceiling on `< 10 GiB` GPUs: `64..=128 MiB` comfortably below ceiling,
/// `32 MiB` hot working floor over ceiling or during shared-spill back-off, and `0` only at
/// near-OOM emergency (`Budget - 384 MiB`), still honoring `PEGASUS_KEPT_MIPS_MB`.
#[inline]
pub fn kept_mip_ceiling(budget_bytes: u64, in_use_bytes: u64, explicit_cap: Option<u64>) -> u64 {
    kept_mip_ceiling_with_spill(
        budget_bytes,
        in_use_bytes,
        explicit_cap,
        is_shared_spill_latched(),
    )
}

/// Stateless automatic first-filled mip-drop floor (`0`, `1`, or `2`) under genuine near-OOM
/// VRAM pressure only (`0` across normal and soft-capped gameplay to preserve console
/// `texture_detail = full` parity; `1` at `>= Budget - 384 MiB`; `2` at `>= Budget`).
#[inline]
pub const fn auto_mip_drop_floor(budget_bytes: u64, in_use_bytes: u64) -> u32 {
    if budget_bytes == 0 {
        return 0;
    }
    let drop1_enter = budget_bytes.saturating_sub(SURVIVAL_EMERGENCY_HEADROOM_BYTES);
    if in_use_bytes >= budget_bytes {
        2
    } else if in_use_bytes >= drop1_enter {
        1
    } else {
        0
    }
}

/// Hysteresis-damped automatic mip-drop floor (`0`, `1`, or `2`) for `< 10 GiB` GPUs.
///
/// Enters `1` only at genuine near-OOM (`>= Budget - 384 MiB`, clearing below `Budget - 768 MiB`)
/// and enters `2` only at/over hard DXGI budget (`>= Budget`, clearing below `Budget - 384 MiB`).
/// Never degrades explicit `texture_detail = full` during normal `5.5–6.3 GiB` gameplay and
/// never ping-pongs across single-frame DXGI jitter.
#[inline]
pub const fn auto_mip_drop_floor_with_hysteresis(
    budget_bytes: u64,
    in_use_bytes: u64,
    prev_drop: u32,
) -> u32 {
    if budget_bytes == 0 {
        return 0;
    }
    let drop2_enter = budget_bytes;
    let drop1_enter = budget_bytes.saturating_sub(SURVIVAL_EMERGENCY_HEADROOM_BYTES);
    let drop2_clear = drop2_enter.saturating_sub(SURVIVAL_MIP_DROP_HYSTERESIS_BYTES);
    let drop1_clear = drop1_enter.saturating_sub(SURVIVAL_MIP_DROP_HYSTERESIS_BYTES);

    if in_use_bytes >= drop2_enter || (prev_drop >= 2 && in_use_bytes >= drop2_clear) {
        2
    } else if in_use_bytes >= drop1_enter || (prev_drop >= 1 && in_use_bytes >= drop1_clear) {
        1
    } else {
        0
    }
}

/// Staging arena idle eviction timeout under low-VRAM survival (`1.5 s`).
#[inline]
pub const fn staging_spare_idle_ms() -> u64 {
    SURVIVAL_STAGING_IDLE_MS
}

/// Empty `CardMemory` spare backing heaps retained under low-VRAM survival for a given
/// local VRAM pressure tier: retains `1` warm `64 MiB` slab during `Normal`/`SoftCapped`
/// gameplay to eliminate per-frame `CreateHeap`/`Release` churn, dropping to `0` under
/// `PriorityDowngrade` or `EmergencyEvict`.
#[inline]
pub const fn card_spare_heaps_for(vram_pressure: crate::resident::Pressure) -> usize {
    if (vram_pressure as u8) >= (crate::resident::Pressure::PriorityDowngrade as u8) {
        0
    } else {
        1
    }
}

/// Empty `CardMemory` spare backing heaps retained under low-VRAM survival (`1` warm slab
/// below `PriorityDowngrade`, `0` under tight/emergency VRAM pressure).
#[inline]
pub fn card_spare_heaps() -> usize {
    card_spare_heaps_for(crate::resident::vram_pressure())
}

/// Returns `true` for NGX `OutOfGPUMemory` (`0xBAD0_000D`).
#[inline]
pub const fn is_out_of_vram_ngx(code: u32) -> bool {
    code == NGX_OUT_OF_GPU_MEMORY
}

/// Returns `true` for NVIDIA Streamline `sl::Result::eWarnOutOfVRAM` (`4`).
#[inline]
pub const fn is_out_of_vram_streamline(sl_result: u32) -> bool {
    sl_result == SL_WARN_OUT_OF_VRAM
}

/// Returns `true` if a DLSS / Streamline status code indicates non-fatal VRAM exhaustion.
#[inline]
pub const fn is_out_of_vram_result(code: u32) -> bool {
    is_out_of_vram_ngx(code) || is_out_of_vram_streamline(code)
}

static ACTIVE: AtomicBool = AtomicBool::new(false);
static AUTO_MIP_DROP: AtomicU32 = AtomicU32::new(0);
static SHARED_SPILL_LATCHED: AtomicBool = AtomicBool::new(false);
static LAST_SHARED_IN_USE: AtomicU64 = AtomicU64::new(0);

/// Returns whether the 8 GB VRAM Survival Kit is currently active (`false` on `>= 12 GiB` GPUs).
#[inline]
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Returns whether WDDM shared-memory PCIe spill protection is currently latched.
#[inline]
pub fn is_shared_spill_latched() -> bool {
    is_active() && SHARED_SPILL_LATCHED.load(Ordering::Relaxed)
}

/// Last DXGI non-local (`shared_in_use`) sample in bytes observed by `cardmem`.
#[inline]
pub(crate) fn last_shared_in_use() -> u64 {
    LAST_SHARED_IN_USE.load(Ordering::Relaxed)
}

/// Current automatic mip-drop floor (`0..=3`), always `0` when survival mode is inactive.
#[inline]
pub fn auto_mip_drop() -> u32 {
    if is_active() {
        AUTO_MIP_DROP.load(Ordering::Relaxed)
    } else {
        0
    }
}

/// Updates live survival state from DXGI budget samples (called by `cardmem` and `resident`).
pub(crate) fn update_from_sample(
    dedicated_bytes: u64,
    budget_bytes: u64,
    in_use_bytes: u64,
    shared_in_use_bytes: u64,
    resident_active: bool,
) {
    LAST_SHARED_IN_USE.store(shared_in_use_bytes, Ordering::Relaxed);
    let now_active = evaluate_active(env_policy(), dedicated_bytes, resident_active);
    let prev_active = ACTIVE.swap(now_active, Ordering::Relaxed);
    let prev_spill = SHARED_SPILL_LATCHED.load(Ordering::Relaxed);
    let now_spill = evaluate_shared_spill_latch(now_active, prev_spill, shared_in_use_bytes);
    SHARED_SPILL_LATCHED.store(now_spill, Ordering::Relaxed);

    let prev_floor = AUTO_MIP_DROP.load(Ordering::Relaxed);
    let floor = if now_active {
        auto_mip_drop_floor_with_hysteresis(budget_bytes, in_use_bytes, prev_floor)
    } else {
        0
    };
    AUTO_MIP_DROP.store(floor, Ordering::Relaxed);

    if now_active != prev_active {
        if now_active {
            tracing::info!(
                dedicated_mb = dedicated_bytes >> 20,
                budget_mb = budget_bytes >> 20,
                ceiling_mb = working_ceiling(budget_bytes) >> 20,
                kept_mip_max_mb = SURVIVAL_KEPT_MIP_MAX_BYTES >> 20,
                staging_idle_ms = SURVIVAL_STAGING_IDLE_MS,
                shared_spill_watermark_mb = SHARED_SPILL_WATERMARK_MIB,
                budget_debounce_mb = BUDGET_DEBOUNCE_MIB,
                "low_vram: 8 GB VRAM Survival Kit ENGAGED"
            );
            crate::heaps::trim_card_spares(card_spare_heaps());
        } else {
            tracing::info!(
                dedicated_mb = dedicated_bytes >> 20,
                resident_active,
                "low_vram: 8 GB VRAM Survival Kit DISENGAGED"
            );
        }
    } else if now_active && now_spill != prev_spill {
        tracing::info!(
            shared_in_use_mb = shared_in_use_bytes >> 20,
            watermark_mb = SHARED_SPILL_WATERMARK_MIB,
            clear_mb = SHARED_SPILL_WATERMARK_MIB - BUDGET_DEBOUNCE_MIB,
            shared_spill_latched = now_spill,
            auto_mip_drop = floor,
            "low_vram: WDDM shared-memory spill protection toggled"
        );
    } else if now_active && floor != prev_floor {
        tracing::info!(
            in_use_mb = in_use_bytes >> 20,
            budget_mb = budget_bytes >> 20,
            ceiling_mb = working_ceiling(budget_bytes) >> 20,
            shared_spill_latched = now_spill,
            auto_mip_drop = floor,
            "low_vram: automatic mip-drop floor adjusted"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_matrix_8g_12g_24g_32g_enforces_mutual_exclusion_and_zero_high_end_overhead() {
        let g8 = 8 * GIB;
        let g12 = 12 * GIB;
        let g24 = 24 * GIB;
        let g32 = 32 * GIB;

        // Auto mode: ONLY active below 10 GiB, strictly inactive on 12 / 24 / 32 GiB GPUs.
        assert!(evaluate_active(Policy::Auto, g8, false));
        assert!(!evaluate_active(Policy::Auto, g12, false));
        assert!(!evaluate_active(Policy::Auto, g24, false));
        assert!(!evaluate_active(Policy::Auto, g32, false));

        // Strict mutual exclusion: High-VRAM Resident active ALWAYS disables LowVramSurvival,
        // even under ForceOn override.
        assert!(!evaluate_active(Policy::Auto, g8, true));
        assert!(!evaluate_active(Policy::ForceOn, g24, true));
        assert!(!evaluate_active(Policy::ForceOn, g32, true));

        // ForceOn works when Resident is inactive; ForceOff disables even on 8 GiB.
        assert!(evaluate_active(Policy::ForceOn, g32, false));
        assert!(!evaluate_active(Policy::ForceOff, g8, false));

        // Unknown / zero dedicated size does not trigger false positive in Auto.
        assert!(!evaluate_active(Policy::Auto, 0, false));
    }

    #[test]
    fn ceiling_kept_mip_and_auto_mip_drop_tighten_gracefully_on_8gb_gpu() {
        use crate::resident::Pressure;
        let budget = 7_400 * MIB; // typical Windows DXGI local budget on an 8 GB card
        let ceil = working_ceiling(budget);
        assert_eq!(ceil, budget - GIB);

        // Comfortably below ceiling: healthy 64..=128 MiB kept-mip cache, 0 auto mip drop.
        assert_eq!(
            kept_mip_ceiling(budget, 5_000 * MIB, None),
            (budget / 64).clamp(SURVIVAL_KEPT_MIP_MIN_BYTES, SURVIVAL_KEPT_MIP_MAX_BYTES)
        );
        assert!(kept_mip_ceiling(budget, 5_000 * MIB, None) <= SURVIVAL_KEPT_MIP_MAX_BYTES);
        assert!(kept_mip_ceiling(budget, 5_000 * MIB, None) >= SURVIVAL_KEPT_MIP_MIN_BYTES);
        assert_eq!(auto_mip_drop_floor(budget, 5_000 * MIB), 0);

        // Over Budget - 1.0 GiB working ceiling (e.g. 6.4 GiB on 7.4 GiB budget):
        // keeps 32 MiB hot working floor (no 0 MB eviction storm) and preserves
        // console texture_detail = full parity (auto_mip_drop = 0).
        assert_eq!(
            kept_mip_ceiling(budget, ceil + 64 * MIB, None),
            SURVIVAL_KEPT_MIP_FLOOR_BYTES
        );
        assert_eq!(auto_mip_drop_floor(budget, ceil + 64 * MIB), 0);

        // Near-OOM emergency (>= Budget - 384 MiB): drop kept mips to 0 and engage drop 1.
        let near_oom = budget - 256 * MIB;
        assert_eq!(kept_mip_ceiling(budget, near_oom, None), 0);
        assert_eq!(auto_mip_drop_floor(budget, near_oom), 1);

        // At/over hard DXGI budget: engage drop 2.
        assert_eq!(auto_mip_drop_floor(budget, budget), 2);
        assert_eq!(auto_mip_drop_floor(budget, budget + 128 * MIB), 2);

        // Explicit user kept-mip cap is still honored if explicitly set.
        assert_eq!(kept_mip_ceiling(budget, near_oom, Some(16 * MIB)), 16 * MIB);

        // Placeable cap = 75%, staging idle = 1500 ms, warm spare heap = 1 below PriorityDowngrade.
        assert_eq!(placeable_limit(budget), (budget / 4) * 3);
        assert_eq!(staging_spare_idle_ms(), 1_500);
        assert_eq!(card_spare_heaps_for(Pressure::Normal), 1);
        assert_eq!(card_spare_heaps_for(Pressure::SoftCapped), 1);
        assert_eq!(card_spare_heaps_for(Pressure::PriorityDowngrade), 0);
        assert_eq!(card_spare_heaps_for(Pressure::EmergencyEvict), 0);
    }

    #[test]
    fn out_of_vram_classifier_recognizes_ngx_and_streamline_codes() {
        assert!(is_out_of_vram_ngx(0xBAD0_000D));
        assert!(is_out_of_vram_result(0xBAD0_000D));
        assert!(is_out_of_vram_streamline(4)); // sl::Result::eWarnOutOfVRAM
        assert!(is_out_of_vram_result(4));
        assert!(!is_out_of_vram_result(1)); // NVSDK_NGX_Result_Success
        assert!(!is_out_of_vram_result(0)); // sl::Result::eOk
        assert!(!is_out_of_vram_result(0xBAD0_0005)); // InvalidParameter
    }

    #[test]
    fn parse_policy_handles_auto_on_off_tokens() {
        assert_eq!(parse_policy(None), Policy::Auto);
        assert_eq!(parse_policy(Some("")), Policy::Auto);
        assert_eq!(parse_policy(Some("auto")), Policy::Auto);
        assert_eq!(parse_policy(Some("1")), Policy::ForceOn);
        assert_eq!(parse_policy(Some("on")), Policy::ForceOn);
        assert_eq!(parse_policy(Some("force")), Policy::ForceOn);
        assert_eq!(parse_policy(Some("0")), Policy::ForceOff);
        assert_eq!(parse_policy(Some("off")), Policy::ForceOff);
        assert_eq!(parse_policy(Some("disabled")), Policy::ForceOff);
    }

    #[test]
    fn residency_promotes_rt_dsv_and_uav_targets_to_high_under_low_vram_keeping_streamed_normal() {
        use crate::residency::{Rank, for_committed_texture_with_modes};

        // Normal mode: RT/DSV Critical, UAV Elevated, read-only None (WDDM NORMAL).
        assert_eq!(
            for_committed_texture_with_modes(0x1, false, false),
            Some(Rank::Critical)
        );
        assert_eq!(
            for_committed_texture_with_modes(0x2, false, false),
            Some(Rank::Critical)
        );
        assert_eq!(
            for_committed_texture_with_modes(0x4, false, false),
            Some(Rank::Elevated)
        );
        assert_eq!(for_committed_texture_with_modes(0x0, false, false), None);

        // Low-VRAM Survival (< 10 GiB): RT, DSV, AND UAV G-buffer/shadow/RT targets get HIGH,
        // while read-only streamed textures stay at WDDM NORMAL so cold textures evict first.
        assert_eq!(
            for_committed_texture_with_modes(0x1, false, true),
            Some(Rank::Critical)
        );
        assert_eq!(
            for_committed_texture_with_modes(0x2, false, true),
            Some(Rank::Critical)
        );
        assert_eq!(
            for_committed_texture_with_modes(0x4, false, true),
            Some(Rank::Critical)
        );
        assert_eq!(for_committed_texture_with_modes(0x0, false, true), None);

        // High-VRAM Resident (>= 20 GiB): elevates read-only textures too (mutually exclusive).
        assert_eq!(
            for_committed_texture_with_modes(0x0, true, false),
            Some(Rank::Critical)
        );
    }

    #[test]
    fn shared_spill_protection_enforces_hysteresis_floor_and_no_mip_ping_pong() {
        assert_eq!(SHARED_SPILL_WATERMARK_MIB, 1_152);
        assert_eq!(BUDGET_DEBOUNCE_MIB, 288);
        let clear_mib = SHARED_SPILL_WATERMARK_MIB - BUDGET_DEBOUNCE_MIB;
        assert_eq!(clear_mib, 864);

        // Inactive survival mode never latches even at high shared memory usage.
        assert!(!evaluate_shared_spill_latch(false, false, 4_096 * MIB));
        assert!(!evaluate_shared_spill_latch(false, true, 4_096 * MIB));

        // Entry: strictly below 1,152 MiB does not latch; crossing 1,152 MiB latches.
        assert!(!evaluate_shared_spill_latch(true, false, 1_151 * MIB));
        assert!(evaluate_shared_spill_latch(true, false, 1_152 * MIB));
        assert!(evaluate_shared_spill_latch(true, false, 1_500 * MIB));

        // Hysteresis hold: remains latched anywhere in [864 MiB, 1,152 MiB).
        assert!(evaluate_shared_spill_latch(true, true, 1_100 * MIB));
        assert!(evaluate_shared_spill_latch(true, true, 900 * MIB));
        assert!(evaluate_shared_spill_latch(true, true, 864 * MIB));

        // Recovery: clears strictly below 864 MiB and stays cleared until crossing 1,152 MiB again.
        assert!(!evaluate_shared_spill_latch(true, true, 863 * MIB));
        assert!(!evaluate_shared_spill_latch(true, false, 1_000 * MIB));

        // Real 8 GB RTX 5060 Series S dump scenario (budget = 6,852 MiB, in_use oscillating
        // 5,780..6,110 MiB): auto_mip_drop stays 0 (preserves console texture_detail = full
        // parity) and kept_mip_ceiling holds the 32 MiB hot working floor instead of collapsing
        // to 0 MB and causing a 431,088-eviction storm!
        let budget = 6_852 * MIB;
        for sample_mb in [5_780u64, 5_845, 5_914, 6_043, 6_110, 5_800] {
            assert_eq!(
                auto_mip_drop_floor_with_hysteresis(budget, sample_mb * MIB, 0),
                0,
                "normal 8 GB gameplay at {sample_mb} MiB / 6852 MiB must not degrade mip parity"
            );
        }
        assert_eq!(
            kept_mip_ceiling_with_spill(budget, 5_000 * MIB, None, false),
            (budget / 64).clamp(SURVIVAL_KEPT_MIP_MIN_BYTES, SURVIVAL_KEPT_MIP_MAX_BYTES)
        );
        assert_eq!(
            kept_mip_ceiling_with_spill(budget, 5_850 * MIB, None, true),
            SURVIVAL_KEPT_MIP_FLOOR_BYTES
        );
        // True near-OOM emergency (>= budget - 384 MiB) still sheds kept mips to 0 and engages
        // hysteresis-damped mip drop without ping-ponging across 384 MiB jitter.
        let near_oom = budget - 384 * MIB;
        assert_eq!(kept_mip_ceiling_with_spill(budget, near_oom, None, true), 0);
        assert_eq!(auto_mip_drop_floor_with_hysteresis(budget, near_oom, 0), 1);
        // Dropping 200 MiB below near_oom holds drop 1 (no ping-pong!).
        assert_eq!(
            auto_mip_drop_floor_with_hysteresis(budget, near_oom - 200 * MIB, 1),
            1
        );
        // Clearing requires falling strictly below budget - 768 MiB.
        assert_eq!(
            auto_mip_drop_floor_with_hysteresis(budget, budget - 769 * MIB, 1),
            0
        );
        // Level 2 enters at >= budget and holds down to budget - 384 MiB.
        assert_eq!(auto_mip_drop_floor_with_hysteresis(budget, budget, 1), 2);
        assert_eq!(
            auto_mip_drop_floor_with_hysteresis(budget, budget - 200 * MIB, 2),
            2
        );
        assert_eq!(
            auto_mip_drop_floor_with_hysteresis(budget, budget - 385 * MIB, 2),
            1
        );
        assert_eq!(MAX_AUTO_MIP_DROP, 2);
    }
}
