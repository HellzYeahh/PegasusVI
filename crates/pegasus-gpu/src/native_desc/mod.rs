//! Wave 2 Stage `43B`: Direct Native RAGE Descriptor-Creation Seams —
//! multi-vendor (`32 B` NV/AMD & `64 B` Intel Arc, `1M` & `2M` heaps) native
//! descriptor heap mapping, direct view/copy acceleration, and O(1) contiguous
//! native table resolution with 64-slot block-epoch invalidation.
//!
//! # Runtime Toggles
//! - `PEGASUS_NATIVE_DESC`: default ON (`true`); `0`/`off`/`false`/`no` cleanly
//!   bypasses Stage `43B` fast paths back to Stage `43A` behavior with zero overhead.
//! - Respects [`crate::native_book::strict_mode`] (`PEGASUS_SEAM_STRICT=1`) for
//!   strict invariant verification (stride misalignment, out-of-heap slot bounds,
//!   invalid host descriptor increments, epoch mismatch verification).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::ID3D12Device;

pub mod heap_map;
pub mod tables;
pub(crate) mod telemetry;
pub mod views;

pub use heap_map::{
    BLOCK_SLOTS, ContiguousTableSpan, DescriptorStrideProfile, NativeHeapDesc, NativeHeapKind,
    NativeHeapMap, NativeHeapMapping, ResolvedSlot, ViewClass,
};
pub use tables::{
    ContiguousTableResolver, HostTableHandle, NativeTableEpochStamp, PromotedTableRange,
};
pub(crate) use views::classify_view;
pub use views::{CopyRun, CopyRunKind, ViewClassification, plan_copy_runs};

/// Pure parser for `PEGASUS_NATIVE_DESC` (default ON; `0`/`off`/`false`/`no` disables).
#[inline]
#[must_use]
pub fn parse_native_desc_env(raw: Option<&str>) -> bool {
    let Some(word) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    !(word == "0"
        || word.eq_ignore_ascii_case("off")
        || word.eq_ignore_ascii_case("false")
        || word.eq_ignore_ascii_case("no"))
}

/// Returns `true` when Stage `43B` native descriptor heap tracking, direct copy
/// acceleration, and O(1) table epoch fast paths are active (`PEGASUS_NATIVE_DESC`,
/// default ON).
#[inline]
#[must_use]
pub fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_NATIVE_DESC").ok();
        parse_native_desc_env(raw.as_deref())
    })
}

/// Returns `true` when strict named-seam invariant checks are enabled
/// (`PEGASUS_SEAM_STRICT=1`), delegated directly to Stage `43A`.
#[inline]
#[must_use]
pub fn strict_mode() -> bool {
    crate::native_book::strict_mode()
}

/// Emits a single startup configuration log line once per process.
pub fn log_startup_config() {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if LOGGED.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::info!(
        native_desc = enabled(),
        seam_strict = strict_mode(),
        "native_desc: Stage 43B configuration initialized"
    );
}

static GLOBAL_MAP: OnceLock<NativeHeapMap> = OnceLock::new();
static DEVICE_PROFILE: OnceLock<DescriptorStrideProfile> = OnceLock::new();

/// Global invalidation epoch bumped whenever `descriptor::stage::changed` fires
/// (shadow buffer copy changes or placed texture changes).
static STAGE_CHANGE_EPOCH: AtomicU64 = AtomicU64::new(1);
/// Global invalidation epoch bumped whenever `descriptor::table::forget` ends
/// resource-owned table entries.
static VIEWS_ENDED_EPOCH: AtomicU64 = AtomicU64::new(1);

// Periodic telemetry counters (monotonic totals; 5-second deltas computed in `report_line`).
static DIRECT_COPIES: AtomicU64 = AtomicU64::new(0);
static DIRECT_COPY_BATCHES: AtomicU64 = AtomicU64::new(0);
static DIRECT_COPY_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static TABLE_COUNTS: telemetry::ShardedCounters<4> = telemetry::ShardedCounters::new();
const TABLE_EPOCH_HITS: usize = 0;
const TABLE_EPOCH_MISSES: usize = 1;
const RECHECKS_ELIDED: usize = 2;
const PROMOTED_RESOLUTIONS: usize = 3;
static GLOBAL_STRICT_VIOLATIONS: AtomicU64 = AtomicU64::new(0);

// 5-second telemetry delta baselines.
static PREV_DIRECT_COPIES: AtomicU64 = AtomicU64::new(0);
static PREV_EPOCH_HITS: AtomicU64 = AtomicU64::new(0);
static PREV_EPOCH_MISSES: AtomicU64 = AtomicU64::new(0);
static PREV_RECHECKS_ELIDED: AtomicU64 = AtomicU64::new(0);

/// Telemetry snapshot for Stage `43B` native descriptor seams.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NativeDescStats {
    pub view_inc: u32,
    pub sampler_inc: u32,
    pub rtv_inc: u32,
    pub dsv_inc: u32,
    pub heaps: usize,
    pub valid_slots: u64,
    pub direct_copies: u64,
    pub direct_copy_batches: u64,
    pub direct_copy_fallbacks: u64,
    pub table_epoch_hits: u64,
    pub table_epoch_misses: u64,
    pub rechecks_elided: u64,
    pub promoted_resolutions: u64,
    pub strict_violations: u64,
}

/// Returns the process-wide [`NativeHeapMap`].
#[inline]
#[must_use]
pub fn global_map() -> &'static NativeHeapMap {
    GLOBAL_MAP.get_or_init(|| {
        log_startup_config();
        NativeHeapMap::new(strict_mode())
    })
}

/// Captures and caches all 4 host D3D12 descriptor handle increments from `device`.
pub fn capture_device_profile(device: &ID3D12Device) -> DescriptorStrideProfile {
    *DEVICE_PROFILE.get_or_init(|| {
        let profile = DescriptorStrideProfile::from_device(device);
        if let Err(reason) = profile.validate() {
            report_strict_violation(
                strict_mode(),
                "native_desc::capture_device_profile",
                format!("invalid D3D12 descriptor increment profile ({reason}): {profile:?}"),
            );
        }
        tracing::info!(
            view_inc = profile.cbv_srv_uav_inc,
            sampler_inc = profile.sampler_inc,
            rtv_inc = profile.rtv_inc,
            dsv_inc = profile.dsv_inc,
            "native_desc: captured host D3D12 descriptor stride profile"
        );
        profile
    })
}

/// Returns the cached host [`DescriptorStrideProfile`], if captured on a live device.
#[inline]
#[must_use]
pub fn device_stride_profile() -> Option<DescriptorStrideProfile> {
    DEVICE_PROFILE.get().copied()
}

/// Registers a shader-visible title/host descriptor heap pair in the process-wide
/// [`NativeHeapMap`] and returns its shared [`NativeHeapMapping`] handle for
/// lock-free direct access on `HostHeap`.
pub fn register_heap(desc: NativeHeapDesc) -> Option<std::sync::Arc<NativeHeapMapping>> {
    if !enabled() {
        return None;
    }
    global_map().register_heap(desc)
}

/// Removes the shader-visible heap identified by `heap_id` from the process-wide
/// [`NativeHeapMap`]. Idempotent if absent or disabled.
pub fn unregister_heap(heap_id: usize) {
    if let Some(map) = GLOBAL_MAP.get() {
        map.unregister_heap(heap_id);
    }
}

/// Called from `descriptor::stage::changed(low, high)` whenever a shadow buffer
/// copy or placed-texture target changes. Bumps the global stage-change epoch and
/// invalidates buffer-view validity across registered shader-visible heaps so stale
/// descriptors can never be reused.
#[inline]
pub fn on_stage_changed(_low: u64, _high: u64) {
    STAGE_CHANGE_EPOCH.fetch_add(1, Ordering::Release);
    if !enabled() {
        return;
    }
    if let Some(map) = GLOBAL_MAP.get() {
        map.invalidate_buffer_views();
    }
}

/// Called from `descriptor::table::forget` whenever resource-owned table entries
/// end, bumping the global views-ended epoch so cached table stamps re-verify.
#[inline]
pub fn on_views_forgotten() {
    VIEWS_ENDED_EPOCH.fetch_add(1, Ordering::Release);
}

/// Returns the current global `stage::changed` invalidation epoch (`Acquire`).
#[inline]
#[must_use]
pub fn stage_change_epoch() -> u64 {
    STAGE_CHANGE_EPOCH.load(Ordering::Acquire)
}

/// Returns the current global `descriptor::table::forget` invalidation epoch (`Acquire`).
#[inline]
#[must_use]
pub fn views_ended_epoch() -> u64 {
    VIEWS_ENDED_EPOCH.load(Ordering::Acquire)
}

/// Reports a strict-mode invariant violation (panics when `strict == true`,
/// degrades safely with rate-limited warning when `strict == false`).
pub(crate) fn report_strict_violation(strict: bool, seam: &'static str, detail: String) {
    let count = GLOBAL_STRICT_VIOLATIONS.fetch_add(1, Ordering::Relaxed) + 1;
    if strict {
        tracing::error!(
            seam,
            violation_count = count,
            "{seam}: PEGASUS_SEAM_STRICT violation: {detail}"
        );
        panic!("{seam}: PEGASUS_SEAM_STRICT violation: {detail}");
    } else if count <= 8 || count.is_power_of_two() {
        tracing::warn!(
            seam,
            violation_count = count,
            "{seam}: invariant degraded safely (PEGASUS_SEAM_STRICT=0): {detail}"
        );
    }
}

#[inline]
pub(crate) fn note_direct_copy(slots: u32) {
    DIRECT_COPIES.fetch_add(u64::from(slots), Ordering::Relaxed);
    DIRECT_COPY_BATCHES.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_direct_copy_fallback(slots: u32) {
    DIRECT_COPY_FALLBACKS.fetch_add(u64::from(slots), Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_table_epoch_hit(rechecks_elided: u64) {
    TABLE_COUNTS.add(TABLE_EPOCH_HITS, 1);
    note_rechecks_elided(rechecks_elided);
}

#[inline]
pub(crate) fn note_table_epoch_miss() {
    TABLE_COUNTS.add(TABLE_EPOCH_MISSES, 1);
}

#[inline]
pub(crate) fn note_rechecks_elided(count: u64) {
    if count > 0 {
        TABLE_COUNTS.add(RECHECKS_ELIDED, count);
    }
}

#[inline]
pub(crate) fn note_promoted_resolution() {
    TABLE_COUNTS.add(PROMOTED_RESOLUTIONS, 1);
}

/// Captures an aggregate telemetry snapshot for Stage `43B`.
#[must_use]
pub fn stats() -> NativeDescStats {
    let profile = DEVICE_PROFILE.get().copied();
    let (heaps, valid_slots, map_violations) = GLOBAL_MAP
        .get()
        .map(NativeHeapMap::summary)
        .unwrap_or((0, 0, 0));
    let table = TABLE_COUNTS.snapshot();
    NativeDescStats {
        view_inc: profile.map_or(0, |p| p.cbv_srv_uav_inc),
        sampler_inc: profile.map_or(0, |p| p.sampler_inc),
        rtv_inc: profile.map_or(0, |p| p.rtv_inc),
        dsv_inc: profile.map_or(0, |p| p.dsv_inc),
        heaps,
        valid_slots,
        direct_copies: DIRECT_COPIES.load(Ordering::Relaxed),
        direct_copy_batches: DIRECT_COPY_BATCHES.load(Ordering::Relaxed),
        direct_copy_fallbacks: DIRECT_COPY_FALLBACKS.load(Ordering::Relaxed),
        table_epoch_hits: table[TABLE_EPOCH_HITS],
        table_epoch_misses: table[TABLE_EPOCH_MISSES],
        rechecks_elided: table[RECHECKS_ELIDED],
        promoted_resolutions: table[PROMOTED_RESOLUTIONS],
        strict_violations: GLOBAL_STRICT_VIOLATIONS
            .load(Ordering::Relaxed)
            .saturating_add(map_violations),
    }
}

/// Emits one clean periodic `INFO pegasus_gpu::native_desc:` telemetry line
/// every 5-second frame-meter window alongside `native_book`.
pub(crate) fn report_line(frames: f64) {
    if !enabled() {
        return;
    }
    let s = stats();
    let denom = frames.max(1.0);

    let dc_delta = s
        .direct_copies
        .saturating_sub(PREV_DIRECT_COPIES.swap(s.direct_copies, Ordering::Relaxed));
    let hit_delta = s
        .table_epoch_hits
        .saturating_sub(PREV_EPOCH_HITS.swap(s.table_epoch_hits, Ordering::Relaxed));
    let miss_delta = s
        .table_epoch_misses
        .saturating_sub(PREV_EPOCH_MISSES.swap(s.table_epoch_misses, Ordering::Relaxed));
    let elided_delta = s
        .rechecks_elided
        .saturating_sub(PREV_RECHECKS_ELIDED.swap(s.rechecks_elided, Ordering::Relaxed));

    if s.heaps == 0
        && s.direct_copies == 0
        && s.table_epoch_hits == 0
        && s.table_epoch_misses == 0
        && s.rechecks_elided == 0
    {
        return;
    }

    tracing::info!(
        target: "pegasus_gpu::native_desc",
        view_inc = s.view_inc,
        sampler_inc = s.sampler_inc,
        heaps = s.heaps,
        valid_slots = s.valid_slots,
        direct_copies = format_args!("{:.1}/f", dc_delta as f64 / denom),
        table_epoch_hits = format_args!("{:.1}/f", hit_delta as f64 / denom),
        table_epoch_misses = format_args!("{:.1}/f", miss_delta as f64 / denom),
        rechecks_elided = format_args!("{:.1}/f", elided_delta as f64 / denom),
        strict_violations = s.strict_violations,
        "native_desc: inc[view={}B sampler={}B] heaps={} valid_slots={} direct_copies={:.1}/f table_epoch[hits={:.1}/f misses={:.1}/f] rechecks_elided={:.1}/f strict_violations={}",
        s.view_inc,
        s.sampler_inc,
        s.heaps,
        s.valid_slots,
        dc_delta as f64 / denom,
        hit_delta as f64 / denom,
        miss_delta as f64 / denom,
        elided_delta as f64 / denom,
        s.strict_violations,
    );
}

#[cfg(test)]
pub(crate) static GLOBAL_EPOCH_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d47_shards_descriptor_events_are_visible_without_flushing() {
        let before = stats();
        note_table_epoch_hit(0);
        note_table_epoch_hit(5);
        note_table_epoch_miss();
        note_promoted_resolution();
        let after = stats();
        // Other tests can record against the process-wide totals too.
        assert!(after.table_epoch_hits >= before.table_epoch_hits + 2);
        assert!(after.table_epoch_misses > before.table_epoch_misses);
        assert!(after.rechecks_elided >= before.rechecks_elided + 5);
        assert!(after.promoted_resolutions > before.promoted_resolutions);
    }

    #[test]
    fn env_toggle_parser_matches_specification() {
        assert!(parse_native_desc_env(None));
        assert!(parse_native_desc_env(Some("")));
        assert!(parse_native_desc_env(Some("1")));
        assert!(parse_native_desc_env(Some("on")));
        assert!(parse_native_desc_env(Some("TRUE")));
        assert!(parse_native_desc_env(Some("yes")));
        assert!(!parse_native_desc_env(Some("0")));
        assert!(!parse_native_desc_env(Some("off")));
        assert!(!parse_native_desc_env(Some("FALSE")));
        assert!(!parse_native_desc_env(Some(" no ")));
    }

    #[test]
    fn stage_change_and_views_forgotten_bump_monotonic_epochs() {
        let _guard = GLOBAL_EPOCH_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let s0 = stage_change_epoch();
        on_stage_changed(0x1000, 0x2000);
        let s1 = stage_change_epoch();
        assert!(s1 > s0);

        let v0 = views_ended_epoch();
        on_views_forgotten();
        let v1 = views_ended_epoch();
        assert!(v1 > v0);
    }
}
