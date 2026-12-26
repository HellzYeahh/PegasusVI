//! Video memory budget and the rules that follow from it.
//!
//! Reads the DXGI local-memory budget at most once per frame (capped by the
//! optional `pegasus run --card-budget`), sorts each [`HostPool`] into a tier for
//! the reports, and decides whether placements, alias-pool sharing and
//! streamed-texture detail drops are allowed. Works on cards from 8 to 32 GiB.

use std::{
    sync::{
        LazyLock, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use crate::hostmem::{HostAccount, HostPool, MemoryPlace};

/// How a pool's bytes are shown in the budget line. The value indexes `TIERS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum Tier {
    /// Caches that can be rebuilt, and free heap room; given up first.
    Rebuildable,
    /// Lives in video memory while there is room, otherwise in system memory.
    SpillsToSystem,
    /// The title's streaming, bounded by the title's own streamer.
    TitleStreaming,
    /// What the frame needs; never refused.
    Needed,
}

/// Every tier in index order, with the word the budget line prints for it.
const TIERS: [(Tier, &str); 4] = [
    (Tier::Rebuildable, "cache"),
    (Tier::SpillsToSystem, "placeable"),
    (Tier::TitleStreaming, "streaming"),
    (Tier::Needed, "required"),
];

/// Only the title's own streaming and the two pools that can live in system
/// memory get a tier of their own; everything else the frame needs. Every
/// pool is named, so a new pool does not compile until it is given a tier.
fn tier_of(bucket: HostPool) -> Tier {
    match bucket {
        HostPool::Streamed | HostPool::Geometry => Tier::TitleStreaming,
        HostPool::Copies | HostPool::Bind => Tier::SpillsToSystem,
        HostPool::Textures
        | HostPool::FedHeap
        | HostPool::RayTracing
        | HostPool::FrameGen
        | HostPool::Sharpen
        | HostPool::Upload
        | HostPool::ReadBack
        | HostPool::Diagnostics
        | HostPool::AliasPool => Tier::Needed,
    }
}

/// Snapshot of local VRAM budget and utilization in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CardFigures {
    /// Effective budget (`min(system, cli_override)` when override is active).
    pub(crate) budget_bytes: u64,
    /// OS/DXGI-reported local VRAM budget.
    pub(crate) system_budget: u64,
    /// OS/DXGI-reported current local VRAM usage.
    pub(crate) in_use: u64,
    /// OS/DXGI-reported current non-local shared PC memory usage (WDDM spill).
    pub(crate) shared_in_use: u64,
}

const MIN_TARGET_MARGIN: u64 = 256 << 20;
const MIN_STREAM_RESERVE: u64 = 256 << 20;
const MAX_STREAM_RESERVE: u64 = 1 << 30;
const CACHE_TTL: Duration = Duration::from_millis(50);
const ALIAS_SHARE_THRESHOLD: u64 = 10 << 30;
const MAX_MIP_DROP_LEVELS: u32 = 2;

impl CardFigures {
    /// Working VRAM ceiling leaving at least 6.25% (minimum 256 MiB) safety headroom,
    /// `Budget - 2.5 GiB` when High-VRAM Resident Mode is engaged, or `Budget - 1.0 GiB`
    /// when the 8 GB VRAM Survival Kit is active.
    pub(crate) fn working_ceiling(&self) -> u64 {
        if crate::resident::is_active() {
            return crate::resident::soft_ceiling(self.budget_bytes);
        }
        if crate::low_vram::is_active() {
            return crate::low_vram::working_ceiling(self.budget_bytes);
        }
        let margin = (self.budget_bytes >> 4).max(MIN_TARGET_MARGIN);
        self.budget_bytes.saturating_sub(margin)
    }

    /// Target free headroom kept inside streamed-texture heaps during cache trimming.
    pub(crate) fn heap_headroom(&self) -> u64 {
        (self.budget_bytes >> 4).clamp(MIN_STREAM_RESERVE, MAX_STREAM_RESERVE)
    }
}

struct CachedSample {
    frame_id: u64,
    sampled_at: Option<Instant>,
    last: Option<CardFigures>,
    texheap_total: u64,
}

struct BudgetState {
    cli_budget_cap: AtomicU64,
    placed_since_sample: AtomicU64,
    mip_drop_levels: AtomicU64,
    mip_drop_hooked: AtomicBool,
    counters: [AtomicU64; COUNTER_SLOTS],
}

/// The counters reported once per `line`, in slot order.
#[derive(Clone, Copy)]
enum Counter {
    Samples,
    SamplesOverTarget,
    KeptDropped,
    KeptDroppedBytes,
    PastTarget,
    OwnHeap,
    Placed,
    PlacedSmall,
    PlacedSmallSaved,
    /// Not a counter: the number of slots.
    Slots,
}

const SAMPLE_COUNT: usize = Counter::Samples as usize;
const SAMPLE_OVER_TARGET: usize = Counter::SamplesOverTarget as usize;
/// Kept mip-texture evictions and reclaimed bytes.
pub(crate) const KEPT_DROPPED: usize = Counter::KeptDropped as usize;
pub(crate) const KEPT_DROPPED_BYTES: usize = Counter::KeptDroppedBytes as usize;
/// Streamed textures forced into over-target heaps or standalone heaps.
pub(crate) const PAST_TARGET: usize = Counter::PastTarget as usize;
pub(crate) const OWN_HEAP: usize = Counter::OwnHeap as usize;
/// Streamed texture placement totals and 4 KiB small-alignment savings.
pub(crate) const PLACED: usize = Counter::Placed as usize;
pub(crate) const PLACED_SMALL: usize = Counter::PlacedSmall as usize;
pub(crate) const PLACED_SMALL_SAVED: usize = Counter::PlacedSmallSaved as usize;
const COUNTER_SLOTS: usize = Counter::Slots as usize;

impl BudgetState {
    const fn initial() -> Self {
        Self {
            cli_budget_cap: AtomicU64::new(0),
            placed_since_sample: AtomicU64::new(0),
            mip_drop_levels: AtomicU64::new(0),
            mip_drop_hooked: AtomicBool::new(false),
            counters: [const { AtomicU64::new(0) }; COUNTER_SLOTS],
        }
    }
}

static STATE: BudgetState = BudgetState::initial();
static CACHE: Mutex<CachedSample> = Mutex::new(CachedSample {
    frame_id: 0,
    sampled_at: None,
    last: None,
    texheap_total: 0,
});

/// Configures an optional user-specified VRAM budget ceiling (`pegasus run --card-budget`).
pub fn ask(budget_bytes: Option<u64>) {
    STATE
        .cli_budget_cap
        .store(budget_bytes.unwrap_or(0), Ordering::Relaxed);
    if let Some(limit) = budget_bytes {
        tracing::info!(
            limit_mb = limit >> 20,
            "cardmem: applying --card-budget ceiling (effective = min(cli, dxgi))"
        );
    }
}

fn sample_budget() -> (Option<CardFigures>, u64) {
    let cur_frame = crate::frame::frame_index();
    let mut guard = CACHE.lock().unwrap_or_else(|p| p.into_inner());
    let still_fresh = guard
        .sampled_at
        .is_some_and(|ts| guard.frame_id == cur_frame && ts.elapsed() < CACHE_TTL);
    if still_fresh {
        return (guard.last, guard.texheap_total);
    }

    let cli_cap = STATE.cli_budget_cap.load(Ordering::Relaxed);
    let (fresh_figs, dedicated_bytes) = crate::host::host()
        .map(|h| {
            let dedicated = h.card_memory_bytes();
            let figs = h
                .video_memory()
                .map(|[dxgi_budget, dxgi_used, _, shared_used]| CardFigures {
                    budget_bytes: if cli_cap == 0 {
                        dxgi_budget
                    } else {
                        dxgi_budget.min(cli_cap)
                    },
                    system_budget: dxgi_budget,
                    in_use: dxgi_used,
                    shared_in_use: shared_used,
                });
            (figs, dedicated)
        })
        .unwrap_or((None, 0));
    let tex_bytes = crate::texheap::pool_bytes().map_or(0, |[total, _]| total);

    guard.frame_id = cur_frame;
    guard.sampled_at = Some(Instant::now());
    guard.last = fresh_figs;
    guard.texheap_total = tex_bytes;
    STATE.placed_since_sample.store(0, Ordering::Relaxed);
    drop(guard);

    if let Some(f) = fresh_figs {
        crate::resident::update_from_sample(dedicated_bytes, f.budget_bytes, f.in_use);
        crate::low_vram::update_from_sample(
            dedicated_bytes,
            f.budget_bytes,
            f.in_use,
            f.shared_in_use,
            crate::resident::is_active(),
        );
        let _ = crate::texheap::evaluate_compaction_under_pressure(
            cur_frame,
            f.in_use,
            f.working_ceiling(),
        );
    }

    add(SAMPLE_COUNT, 1);
    if fresh_figs.is_some_and(|f| f.in_use > f.working_ceiling()) {
        add(SAMPLE_OVER_TARGET, 1);
    }
    (fresh_figs, tex_bytes)
}

/// Returns the cached VRAM [`CardFigures`] for the current frame, or `None` if DXGI is unavailable.
pub(crate) fn figures() -> Option<CardFigures> {
    sample_budget().0
}

/// Returns the effective adapter dedicated VRAM in bytes (capped by `--card-budget` if set),
/// or `0` before the host D3D12 device is created.
pub fn effective_vram_bytes() -> u64 {
    let dedicated = crate::host::host_if_made()
        .map(|h| h.card_memory_bytes())
        .unwrap_or(0);
    if dedicated == 0 {
        return 0;
    }
    let cli_cap = STATE.cli_budget_cap.load(Ordering::Relaxed);
    if cli_cap == 0 {
        dedicated
    } else {
        dedicated.min(cli_cap)
    }
}

/// Sets the requested streamed-texture mip reduction (clamped to `0..=2`).
pub fn ask_texture_drop(wanted: u32) {
    let clamped = wanted.min(MAX_MIP_DROP_LEVELS);
    let prev = STATE
        .mip_drop_levels
        .swap(u64::from(clamped), Ordering::Relaxed);
    if prev != u64::from(clamped) {
        tracing::info!(
            levels = clamped,
            "cardmem: streamed texture detail drop updated"
        );
    }
}

/// Current streamed-texture mip reduction read by the title's stream-band hook.
pub fn mip_drop() -> u32 {
    let user = STATE.mip_drop_levels.load(Ordering::Relaxed) as u32;
    if crate::low_vram::is_active() {
        user.max(crate::low_vram::auto_mip_drop())
            .min(crate::low_vram::MAX_AUTO_MIP_DROP)
    } else {
        user
    }
}

/// Marks the title's stream-band hook as installed so [`ask_texture_drop`] takes effect.
pub fn mip_drop_hooked() {
    STATE.mip_drop_hooked.store(true, Ordering::Relaxed);
}

/// Returns a localized status string for the settings UI (empty when active).
pub fn mip_drop_status() -> String {
    if STATE.mip_drop_hooked.load(Ordering::Relaxed) {
        String::new()
    } else {
        pegasus_core::i18n::text("status.texture_drop_inactive").to_owned()
    }
}

/// Checks whether streamed-texture heaps can grow by `delta_bytes` without exceeding `target()`.
pub(crate) fn may_grow(delta_bytes: u64) -> bool {
    let (Some(figs), baseline_tex) = sample_budget() else {
        return true;
    };
    let grown_since =
        crate::texheap::pool_bytes().map_or(0, |[total, _]| total.saturating_sub(baseline_tex));
    figs.in_use + grown_since + delta_bytes <= figs.working_ceiling()
}

/// Checks whether a placeable GPU allocation of `bytes` fits within the effective VRAM placement limit
/// (80% normally, or `Budget - 2.5 GiB` under High-VRAM Resident Mode while pressure is normal).
///
/// Reserves `bytes` against `placed_since_sample` when granted so burst allocations during
/// world loads do not stampede past the threshold before the next DXGI query.
pub(crate) fn may_place(amount: u64) -> bool {
    let Some(figs) = figures() else {
        return true;
    };
    let placeable_limit = if crate::resident::is_active() {
        if crate::resident::vram_pressure() != crate::resident::Pressure::Normal {
            return false;
        }
        crate::resident::soft_ceiling(figs.budget_bytes)
    } else if crate::low_vram::is_active() {
        crate::low_vram::placeable_limit(figs.budget_bytes)
    } else {
        figs.budget_bytes / 10 * 8
    };
    let pending = STATE.placed_since_sample.load(Ordering::Relaxed);
    let allowed = figs.in_use + pending + amount <= placeable_limit;
    if allowed {
        STATE
            .placed_since_sample
            .fetch_add(amount, Ordering::Relaxed);
    }
    allowed
}

/// Determines whether alias-pool resources share placed heap memory (`crate::poolheap`).
///
/// Respects explicit `PEGASUS_ALIAS_SHARE=1|0`; otherwise enables automatically on adapters
/// with `< 10 GiB` effective VRAM budget and latches for the remainder of the session.
pub(crate) fn pool_is_shared() -> bool {
    static ENV_OVERRIDE: LazyLock<Option<bool>> = LazyLock::new(|| {
        // Only the exact values "1" and "0" count.
        let value = pegasus_core::env::var("PEGASUS_ALIAS_SHARE").ok()?;
        [("0", false), ("1", true)]
            .into_iter()
            .find(|(text, _)| *text == value)
            .map(|(_, on)| on)
    });
    static AUTO_DECISION: OnceLock<bool> = OnceLock::new();
    if let Some(forced) = *ENV_OVERRIDE {
        return forced;
    }
    if let Some(&latched) = AUTO_DECISION.get() {
        return latched;
    }
    figures().is_some_and(|f| *AUTO_DECISION.get_or_init(|| f.budget_bytes < ALIAS_SHARE_THRESHOLD))
}

/// Increments budget telemetry slot `slot` by `delta`.
pub(crate) fn add(slot: usize, delta: u64) {
    // A slot past the counters panics; callers pass the named ones.
    STATE.counters[slot].fetch_add(delta, Ordering::Relaxed);
}

/// Formats the VRAM budget section appended to `crate::hostmem`'s periodic diagnostic line.
pub(crate) fn line(acct: &HostAccount, kept_mips: u64) -> String {
    let snap: [u64; COUNTER_SLOTS] =
        std::array::from_fn(|idx| STATE.counters[idx].swap(0, Ordering::Relaxed));
    let to_mb = |b: u64| b >> 20;
    let Some(figs) = figures() else {
        return String::from("; cardmem: DXGI budget unavailable (unbounded)");
    };

    let mut tier_bytes = [0u64; TIERS.len()];
    for (bucket, amount) in acct.largest(MemoryPlace::Vram) {
        tier_bytes[tier_of(bucket) as usize] += amount;
    }
    let kept_clamped = kept_mips.min(tier_bytes[Tier::TitleStreaming as usize]);
    tier_bytes[Tier::TitleStreaming as usize] -= kept_clamped;
    tier_bytes[Tier::Rebuildable as usize] +=
        kept_clamped + acct.free_bytes[MemoryPlace::Vram as usize];
    let tracked_total: u64 = tier_bytes.iter().sum();
    tier_bytes[Tier::Needed as usize] += figs.in_use.saturating_sub(tracked_total);

    let mut tier_summary = String::new();
    for (tier, label) in TIERS {
        if !tier_summary.is_empty() {
            tier_summary.push_str(", ");
        }
        tier_summary.push_str(&format!("{label} {}MB", to_mb(tier_bytes[tier as usize])));
    }

    let texheap_summary =
        crate::texheap::pool_blocks().map_or_else(String::new, |[blk, pooled, all]| {
            let compact = crate::texheap::compaction_telemetry();
            let lend = crate::texheap::priority_lend_stats();
            let mut extra = String::new();
            if compact.heaps_planned > 0 {
                extra.push_str(&format!(
                    ", compact={} heaps/{}MB",
                    compact.heaps_planned,
                    to_mb(compact.projected_reclaimed_bytes),
                ));
            }
            if lend.queue_promotions > 0 {
                extra.push_str(&format!(", lend_promo={}", lend.queue_promotions));
            }
            format!(
                "; texheaps: {blk}x{}MB, standalone {}MB{extra}",
                to_mb(crate::texheap::BLOCK),
                to_mb(all.saturating_sub(pooled)),
            )
        });

    let tgt = figs.working_ceiling();
    let delta_word = if figs.in_use > tgt { "over" } else { "under" };
    let cli_tag = if figs.budget_bytes < figs.system_budget {
        " [cli-capped]"
    } else {
        ""
    };

    let resident_tag = if crate::resident::is_active() {
        crate::resident::vram_pressure().label()
    } else {
        "off"
    };

    format!(
        "; cardmem: target {}MB / budget {}MB{cli_tag} ({delta_word} by {}MB, resident={resident_tag}) | tiers [{tier_summary}]{texheap_summary} | interval: {}/{} samples over, dropped {} kept ({}MB), past_target {}, own_heap {}, placed {} ({} @4K, saved {}MB)",
        to_mb(tgt),
        to_mb(figs.budget_bytes),
        to_mb(figs.in_use.abs_diff(tgt)),
        snap[SAMPLE_OVER_TARGET],
        snap[SAMPLE_COUNT],
        snap[KEPT_DROPPED],
        to_mb(snap[KEPT_DROPPED_BYTES]),
        snap[PAST_TARGET],
        snap[OWN_HEAP],
        snap[PLACED],
        snap[PLACED_SMALL],
        to_mb(snap[PLACED_SMALL_SAVED]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    fn card(budget_gib: u64, used_gib: u64) -> CardFigures {
        CardFigures {
            budget_bytes: budget_gib * GIB,
            system_budget: budget_gib * GIB,
            in_use: used_gib * GIB,
            shared_in_use: 0,
        }
    }

    #[test]
    fn target_and_reserve_follow_the_card_size() {
        // 8 GiB: a sixteenth is 512 MiB, above the 256 MiB floor.
        let eight = card(8, 6);
        assert_eq!(eight.working_ceiling(), 8 * GIB - 512 * MIB);
        assert_eq!(eight.heap_headroom(), 512 * MIB);

        // 3 GiB: a sixteenth is 192 MiB, so the floor applies.
        let three = card(3, 1);
        assert_eq!(three.working_ceiling(), 3 * GIB - MIN_TARGET_MARGIN);
        assert_eq!(three.heap_headroom(), MIN_STREAM_RESERVE);

        // 32 GiB: a sixteenth is 2 GiB; the reserve stops at 1 GiB.
        let thirty_two = card(32, 10);
        assert_eq!(thirty_two.working_ceiling(), 32 * GIB - 2 * GIB);
        assert_eq!(thirty_two.heap_headroom(), MAX_STREAM_RESERVE);
    }

    #[test]
    fn pools_get_their_tier_and_detail_drop_is_clamped() {
        let tiers = [
            (HostPool::Streamed, Tier::TitleStreaming),
            (HostPool::Geometry, Tier::TitleStreaming),
            (HostPool::Copies, Tier::SpillsToSystem),
            (HostPool::Bind, Tier::SpillsToSystem),
            (HostPool::FedHeap, Tier::Needed),
            (HostPool::RayTracing, Tier::Needed),
        ];
        for (bucket, tier) in tiers {
            assert_eq!(tier_of(bucket), tier, "{bucket:?}");
        }

        ask_texture_drop(99);
        assert_eq!(mip_drop(), MAX_MIP_DROP_LEVELS);
        ask_texture_drop(0);
        assert_eq!(mip_drop(), 0);
    }
}

#[cfg(test)]
mod old_edges {
    use super::*;

    fn panics<R>(work: impl FnOnce() -> R) -> Result<R, ()> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).map_err(|_| ())
    }

    /// Whether this build checks integer overflow (debug and test builds
    /// do, `--release` does not).
    fn overflow_checked() -> bool {
        panics(|| std::hint::black_box(u64::MAX) + std::hint::black_box(1)).is_err()
    }

    /// As the old code (read): a slot past the nine counters indexes out of
    /// bounds and panics.
    #[test]
    fn a_counter_slot_past_the_last_panics() {
        assert!(panics(|| add(COUNTER_SLOTS - 1, 0)).is_ok());
        assert!(panics(|| add(COUNTER_SLOTS, 1)).is_err());
        assert_eq!(COUNTER_SLOTS, 9);
        let _ = overflow_checked;
    }
}
