//! Clean-room Full-Rate Distant RT Shadows (`rt_distant_full`) policy & telemetry.
//!
//! Retail `game_scarlett_master.exe` (Xbox Series 1.0.2.1) runs Distant RT Shadows in
//! `2x1` half-rate checkerboard mode whenever `CSettings + 0x58C` (`rt_directional_shadows`)
//! is `0`:
//! - `0x140CD0DA0` (`rt_shadow_targets_create`) reads `r12d = [r14 + 0x13c]` at `0x140CD1F16`,
//!   skips full-rate auxiliary tile buffers (`0x148D42170`/`0x148D421B8`) at `0x140CD2045`,
//!   and sets `g_rt_shadow_half_rate` (`0x146B53208`) = `1` at `0x140CD2223`.
//! - `0x1435D7DA0` returns `(2, 1)` when `[0x146B53208] != 0` and `(1, 1)` when `0`.
//! - `0x1435D8D74` and `0x14142B8D6` select half-rate vs full-rate trace & resolve permutations.
//!
//! When `rt_distant_full = on` (opt-in; default `off` so Xbox Series X / Series S / PS5 Pro
//! remain 100% untouched), the verified title hook allocates RAGE's native full-rate distant
//! shadow targets during `0x140CD0DA0` without forcing full RT directional shadows elsewhere,
//! lifting Distant RT Shadows cleanly from `2x1` checkerboard to `1x1` full-rate.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static FULL_RATE_REQUESTED: AtomicBool = AtomicBool::new(false);
static FULL_RATE_BUFFERS_READY: AtomicBool = AtomicBool::new(false);
static FULL_RATE_ACTIVE: AtomicBool = AtomicBool::new(false);
static TARGET_CREATES_ELEVATED: AtomicU64 = AtomicU64::new(0);
static LIVE_TOGGLES: AtomicU64 = AtomicU64::new(0);

/// Trace pixel stride `(stride_x, stride_y)` matching retail `0x1435D7DA0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DistantShadowRate {
    pub stride_x: u32,
    pub stride_y: u32,
}

impl DistantShadowRate {
    pub const FULL_1X1: Self = Self {
        stride_x: 1,
        stride_y: 1,
    };
    pub const HALF_2X1: Self = Self {
        stride_x: 2,
        stride_y: 1,
    };

    #[inline]
    pub const fn from_half_rate_flag(half_rate: bool) -> Self {
        if half_rate {
            Self::HALF_2X1
        } else {
            Self::FULL_1X1
        }
    }

    #[inline]
    pub const fn is_full_rate(self) -> bool {
        self.stride_x == 1 && self.stride_y == 1
    }
}

/// Snapshot of Full-Rate Distant RT Shadows runtime status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DistantShadowStatus {
    pub requested: bool,
    pub buffers_ready: bool,
    pub active: bool,
    pub rate: DistantShadowRate,
    pub target_creates_elevated: u64,
    pub live_toggles: u64,
}

/// Sets whether Full-Rate Distant RT Shadows (`rt_distant_full`) is requested.
/// Strictly `false` by default (pure console parity NO-OP).
#[inline]
pub fn set_requested(enabled: bool) {
    FULL_RATE_REQUESTED.store(enabled, Ordering::Release);
}

/// Returns whether Full-Rate Distant RT Shadows (`rt_distant_full`) is requested.
#[inline]
pub fn is_requested() -> bool {
    FULL_RATE_REQUESTED.load(Ordering::Acquire)
}

/// Records whether `0x140CD0DA0` (`rt_shadow_targets_create`) allocated full-rate
/// distant shadow tile buffers (`0x148D42170`/`0x148D421B8`) for the active session.
pub fn note_targets_created(full_rate_allocated: bool, elevated_from_csm: bool) {
    FULL_RATE_BUFFERS_READY.store(full_rate_allocated, Ordering::Release);
    FULL_RATE_ACTIVE.store(full_rate_allocated && is_requested(), Ordering::Release);
    if elevated_from_csm {
        TARGET_CREATES_ELEVATED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Computes the safe value to write into retail `g_rt_shadow_half_rate` (`0x146B53208`)
/// for a live render-thread update, or `None` when no write should occur (strict NO-OP
/// when stock off or when full-rate buffers were not allocated at target creation).
#[inline]
pub fn desired_live_half_rate_flag(
    requested: bool,
    buffers_ready: bool,
    stock_rt_dir_enabled: bool,
) -> Option<u8> {
    if !buffers_ready {
        return None;
    }
    if requested || stock_rt_dir_enabled {
        Some(0)
    } else {
        Some(1)
    }
}

/// Records a live `0x146B53208` half-rate flag transition performed by the render thread.
pub fn note_live_state(full_rate_active: bool) {
    if FULL_RATE_ACTIVE.swap(full_rate_active, Ordering::AcqRel) != full_rate_active {
        LIVE_TOGGLES.fetch_add(1, Ordering::Relaxed);
    }
}

/// Returns the current runtime telemetry snapshot.
pub fn status() -> DistantShadowStatus {
    let requested = is_requested();
    let buffers_ready = FULL_RATE_BUFFERS_READY.load(Ordering::Acquire);
    let active = FULL_RATE_ACTIVE.load(Ordering::Acquire);
    DistantShadowStatus {
        requested,
        buffers_ready,
        active,
        rate: DistantShadowRate::from_half_rate_flag(!active),
        target_creates_elevated: TARGET_CREATES_ELEVATED.load(Ordering::Relaxed),
        live_toggles: LIVE_TOGGLES.load(Ordering::Relaxed),
    }
}

/// Concise status line for the F1 Advanced menu.
pub fn status_text() -> String {
    let s = status();
    if !s.requested {
        return String::new();
    }
    if s.active {
        "Active (1x1 full-rate distant RT shadows)".to_owned()
    } else if s.buffers_ready {
        "Armed (full-rate buffers ready)".to_owned()
    } else {
        "Pending restart / display reset for full-rate shadow targets".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_matches_retail_0x1435d7da0_contract() {
        assert_eq!(
            DistantShadowRate::from_half_rate_flag(true),
            DistantShadowRate::HALF_2X1
        );
        assert!(!DistantShadowRate::from_half_rate_flag(true).is_full_rate());
        assert_eq!(
            DistantShadowRate::from_half_rate_flag(false),
            DistantShadowRate::FULL_1X1
        );
        assert!(DistantShadowRate::from_half_rate_flag(false).is_full_rate());
    }

    #[test]
    fn live_half_rate_flag_never_overruns_unallocated_buffers() {
        // Without full-rate buffers allocated in 0x140CD0DA0, live toggle MUST return None.
        assert_eq!(desired_live_half_rate_flag(true, false, false), None);
        assert_eq!(desired_live_half_rate_flag(false, false, false), None);
        // Once buffers are allocated, toggling switches cleanly between 0 (1x1) and 1 (2x1).
        assert_eq!(desired_live_half_rate_flag(true, true, false), Some(0));
        assert_eq!(desired_live_half_rate_flag(false, true, false), Some(1));
        // If stock rt_directional_shadows is already on, never downgrade to half-rate.
        assert_eq!(desired_live_half_rate_flag(false, true, true), Some(0));
    }

    #[test]
    fn default_off_is_pure_noop_and_status_tracks_lifecycle() {
        let prev_req = FULL_RATE_REQUESTED.load(Ordering::Relaxed);
        let prev_buf = FULL_RATE_BUFFERS_READY.load(Ordering::Relaxed);
        let prev_act = FULL_RATE_ACTIVE.load(Ordering::Relaxed);

        set_requested(false);
        assert_eq!(status_text(), "");
        set_requested(true);
        note_targets_created(false, false);
        assert!(status_text().contains("Pending"));
        note_targets_created(true, true);
        assert!(status().active);
        assert!(status_text().contains("1x1"));
        note_live_state(false);
        assert!(!status().active);

        FULL_RATE_REQUESTED.store(prev_req, Ordering::Relaxed);
        FULL_RATE_BUFFERS_READY.store(prev_buf, Ordering::Relaxed);
        FULL_RATE_ACTIVE.store(prev_act, Ordering::Relaxed);
    }
}
