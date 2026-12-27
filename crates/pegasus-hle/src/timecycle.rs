//! Lock-free runtime controller for Pass 15B-2 live `CTimecycle` PC visual dials.
//!
//! Stores all 8 dial selections in atomic slots so the `TC_ApplyAllModifiers`
//! detour reads active overrides with zero lock contention on the title update
//! thread and takes a single-load fast path when every dial is at Console
//! Default. Also provides [`ReflRoughCapSync`] for tear-free 64-bit atomic
//! updates and stock-baseline restoration of retail `g_refl_rough_cap`
//! (`0x146B4DF60`).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use pegasus_game::timecycle::{TimecycleConfig, TimecycleDial};

/// Coined telemetry identity for the PegasusVI live `CTimecycle` override subsystem.
pub const TIMECYCLE_IDENTITY: &str = "ChronosDial";

/// Sentinel bit pattern (`0xFFFF_FFFF`, quiet NaN) denoting `Console Default`
/// (`None` / untouched pass-through). Finite `f32` values never collide with it.
const DEFAULT_BITS: u32 = u32::MAX;

static DIAL_BITS: [AtomicU32; TimecycleDial::COUNT] = [
    AtomicU32::new(DEFAULT_BITS),
    AtomicU32::new(DEFAULT_BITS),
    AtomicU32::new(DEFAULT_BITS),
    AtomicU32::new(DEFAULT_BITS),
    AtomicU32::new(DEFAULT_BITS),
    AtomicU32::new(DEFAULT_BITS),
    AtomicU32::new(DEFAULT_BITS),
    AtomicU32::new(DEFAULT_BITS),
];

/// Bitmask of dials currently set to a non-default override (`0` = pure stock).
static ACTIVE_MASK: AtomicU32 = AtomicU32::new(0);

static HOOK_INSTALLED: AtomicBool = AtomicBool::new(false);
static HOOK_DISABLED_BY_ENV: AtomicBool = AtomicBool::new(false);

/// Updates one live `CTimecycle` dial (`None` or non-finite returns it to
/// Console Default with zero writes to title memory).
pub fn set_dial(dial: TimecycleDial, value: Option<f64>) {
    let idx = dial.index();
    let bit = dial.bit();
    match value.filter(|v| v.is_finite()) {
        Some(v) => {
            let f = v as f32;
            if f.is_finite() {
                DIAL_BITS[idx].store(f.to_bits(), Ordering::Release);
                ACTIVE_MASK.fetch_or(bit, Ordering::Release);
                return;
            }
            DIAL_BITS[idx].store(DEFAULT_BITS, Ordering::Release);
            ACTIVE_MASK.fetch_and(!bit, Ordering::Release);
        }
        None => {
            DIAL_BITS[idx].store(DEFAULT_BITS, Ordering::Release);
            ACTIVE_MASK.fetch_and(!bit, Ordering::Release);
        }
    }
}

/// Resets all 8 dials back to Console Default (`None`).
pub fn reset_all() {
    for dial in TimecycleDial::ALL {
        set_dial(dial, None);
    }
}

/// Reads the currently requested override for `dial`, or `None` for Console Default.
#[inline]
pub fn get_dial(dial: TimecycleDial) -> Option<f32> {
    let bits = DIAL_BITS[dial.index()].load(Ordering::Acquire);
    if bits == DEFAULT_BITS {
        None
    } else {
        let val = f32::from_bits(bits);
        val.is_finite().then_some(val)
    }
}

/// Fast single-load check used on every frame inside `TC_ApplyAllModifiers`:
/// returns `false` when all 8 dials are at Console Default.
#[inline]
pub fn has_active_overrides() -> bool {
    ACTIVE_MASK.load(Ordering::Acquire) != 0
}

/// Captures a lock-free snapshot of all 8 live `CTimecycle` dials.
pub fn snapshot() -> TimecycleConfig {
    let mut cfg = TimecycleConfig::default();
    let mask = ACTIVE_MASK.load(Ordering::Acquire);
    if mask == 0 {
        return cfg;
    }
    for dial in TimecycleDial::ALL {
        if (mask & dial.bit()) != 0 {
            cfg.set(dial, get_dial(dial));
        }
    }
    cfg
}

/// Records whether the retail `CTimecycle` hook installed cleanly or was skipped.
pub fn set_hook_state(installed: bool, disabled_by_env: bool) {
    HOOK_INSTALLED.store(installed, Ordering::Release);
    HOOK_DISABLED_BY_ENV.store(disabled_by_env, Ordering::Release);
}

/// Returns `true` when the verified `TC_ApplyAllModifiers` detour is active.
#[inline]
pub fn hook_installed() -> bool {
    HOOK_INSTALLED.load(Ordering::Acquire)
}

/// Returns `true` when `PEGASUS_RAGE_HOOKS=0` explicitly disabled the hook.
#[inline]
pub fn hook_disabled_by_env() -> bool {
    HOOK_DISABLED_BY_ENV.load(Ordering::Acquire)
}

/// Localized footer status string for one `CTimecycle` dial in the F1 menu.
pub fn status_text(dial: TimecycleDial) -> String {
    if !hook_installed() {
        return pegasus_core::i18n::text("status.timecycle_inactive").to_owned();
    }
    if get_dial(dial).is_some() {
        pegasus_core::i18n::text("status.timecycle_active").to_owned()
    } else {
        String::new()
    }
}

/// Packs `(min_rough, max_rough)` into the exact little-endian 64-bit layout
/// read by `vmovsd xmm0, qword ptr [0x146B4DF60]` at `0x14358E6DB`.
#[inline]
pub const fn pack_f32_pair(lo: f32, hi: f32) -> u64 {
    (lo.to_bits() as u64) | ((hi.to_bits() as u64) << 32)
}

/// Unpacks a 64-bit `(min_rough, max_rough)` word back into two `f32` lanes.
#[inline]
pub const fn unpack_f32_pair(packed: u64) -> (f32, f32) {
    (
        f32::from_bits(packed as u32),
        f32::from_bits((packed >> 32) as u32),
    )
}

#[inline]
fn is_valid_rough_pair(packed: u64) -> bool {
    if packed == 0 {
        return false;
    }
    let (lo, hi) = unpack_f32_pair(packed);
    lo.is_finite() && hi.is_finite() && (0.0..=1.0).contains(&lo) && (0.0..=1.0).contains(&hi)
}

/// Manages tear-free 64-bit atomic updates and stock-baseline restoration for
/// retail `g_refl_rough_cap` (`title + 0x06B4_DF60`, stock Series X `(0.30, 0.40)`).
///
/// Guarantees:
/// - **Zero reads/writes** when left at Console Default (`tier == 0`) and never
///   previously overridden.
/// - Captures the title's live baseline before the first override write, and
///   updates the captured baseline if the engine rewrites `g_refl_rough_cap`
///   (e.g. after a live `global_illumination_quality` tier change).
/// - Restores the captured stock baseline cleanly when returned to Console
///   Default without clobbering a fresher engine-written value.
pub struct ReflRoughCapSync {
    stock_bits: AtomicU64,
    written_bits: AtomicU64,
}

impl ReflRoughCapSync {
    pub const fn new() -> Self {
        Self {
            stock_bits: AtomicU64::new(0),
            written_bits: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn is_overriding(&self) -> bool {
        self.written_bits.load(Ordering::Acquire) != 0
    }

    /// Synchronizes `target` (`g_refl_rough_cap` lanes 0..=1) with `desired_tier`.
    /// Returns `true` iff a write was performed to `target`.
    pub fn sync(&self, target: &AtomicU64, desired_tier: u8) -> bool {
        let desired = TimecycleDial::refl_rough_cap_override(desired_tier);
        let prev_written = self.written_bits.load(Ordering::Acquire);

        if desired.is_none() && prev_written == 0 {
            return false;
        }

        let live = target.load(Ordering::Acquire);
        match desired {
            Some((min_r, max_r)) => {
                let want_bits = pack_f32_pair(min_r, max_r);
                let have_stock = self.stock_bits.load(Ordering::Acquire) != 0;
                if (!have_stock || (live != prev_written && live != want_bits))
                    && is_valid_rough_pair(live)
                {
                    self.stock_bits.store(live, Ordering::Release);
                }
                self.written_bits.store(want_bits, Ordering::Release);
                if live != want_bits {
                    target.store(want_bits, Ordering::Release);
                    true
                } else {
                    false
                }
            }
            None => {
                let stock = self.stock_bits.load(Ordering::Acquire);
                self.written_bits.store(0, Ordering::Release);
                if stock != 0 && live == prev_written {
                    target.store(stock, Ordering::Release);
                    true
                } else {
                    false
                }
            }
        }
    }
}

impl Default for ReflRoughCapSync {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_dial_state_tracks_overrides_and_returns_to_zero_mask_at_default() {
        let _serial = crate::settings::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        reset_all();
        assert!(!has_active_overrides());
        assert!(snapshot().is_all_default());

        set_dial(TimecycleDial::FilmGrain, Some(0.0));
        set_dial(TimecycleDial::RtReflectionRoughness, Some(2.0));
        assert!(has_active_overrides());
        let snap = snapshot();
        assert_eq!(snap.get(TimecycleDial::FilmGrain), Some(0.0));
        assert_eq!(snap.get(TimecycleDial::RtReflectionRoughness), Some(2.0));
        assert_eq!(snap.refl_rough_tier(), 2);
        assert_eq!(snap.get(TimecycleDial::Vignette), None);

        // NaN/Inf inputs sanitize cleanly back to Console Default.
        set_dial(TimecycleDial::FilmGrain, Some(f64::NAN));
        assert_eq!(get_dial(TimecycleDial::FilmGrain), None);
        set_dial(TimecycleDial::RtReflectionRoughness, Some(f64::INFINITY));
        assert_eq!(get_dial(TimecycleDial::RtReflectionRoughness), None);
        assert!(!has_active_overrides());
        assert!(snapshot().is_all_default());
    }

    #[test]
    fn refl_rough_cap_sync_is_noop_at_default_handles_engine_reset_and_restores_stock() {
        let sync = ReflRoughCapSync::new();
        let stock_series_x = pack_f32_pair(0.30, 0.40);
        let cell = AtomicU64::new(stock_series_x);

        // Console Default from boot: 0 writes, stock untouched.
        assert!(!sync.is_overriding());
        assert!(!sync.sync(&cell, 0));
        assert_eq!(cell.load(Ordering::Acquire), stock_series_x);

        // Switch to High -> writes (0.55, 0.70), second call is idempotent no-op.
        assert!(sync.sync(&cell, 1));
        assert!(sync.is_overriding());
        assert_eq!(unpack_f32_pair(cell.load(Ordering::Acquire)), (0.55, 0.70));
        assert!(!sync.sync(&cell, 1));

        // Switch to Ultra -> writes (0.85, 1.00).
        assert!(sync.sync(&cell, 2));
        assert_eq!(unpack_f32_pair(cell.load(Ordering::Acquire)), (0.85, 1.00));

        // Simulate engine changing GI preset to Tier 0 (0.20, 0.30) mid-run:
        // sync captures new baseline (0.20, 0.30) and re-applies Ultra (0.85, 1.00).
        let tier0 = pack_f32_pair(0.20, 0.30);
        cell.store(tier0, Ordering::Release);
        assert!(sync.sync(&cell, 2));
        assert_eq!(unpack_f32_pair(cell.load(Ordering::Acquire)), (0.85, 1.00));

        // Return to Console Default -> restores captured Tier 0 baseline (0.20, 0.30).
        assert!(sync.sync(&cell, 0));
        assert!(!sync.is_overriding());
        assert_eq!(cell.load(Ordering::Acquire), tier0);

        // Subsequent Console Default calls remain 0-write no-ops.
        assert!(!sync.sync(&cell, 0));
    }

    #[test]
    fn status_text_reflects_hook_and_override_state() {
        let _serial = crate::settings::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        pegasus_core::i18n::set_language(Some("en"));
        reset_all();
        set_hook_state(false, true);
        assert!(hook_disabled_by_env());
        assert!(!hook_installed());
        assert_eq!(
            status_text(TimecycleDial::FilmGrain),
            pegasus_core::i18n::text("status.timecycle_inactive")
        );

        set_hook_state(true, false);
        assert!(hook_installed());
        assert_eq!(status_text(TimecycleDial::FilmGrain), "");
        set_dial(TimecycleDial::FilmGrain, Some(0.0));
        assert_eq!(
            status_text(TimecycleDial::FilmGrain),
            pegasus_core::i18n::text("status.timecycle_active")
        );

        reset_all();
        set_hook_state(false, false);
        pegasus_core::i18n::set_language(None);
    }
}
