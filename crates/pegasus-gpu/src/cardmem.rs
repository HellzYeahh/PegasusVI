//! Video memory budget and the rules that follow from it.
//!
//! Reads the DXGI local-memory budget at most once per frame (capped by the
//! optional `pegasus run --card-budget`), sorts each [`HostPool`] into a tier for
//! the reports, and decides whether placements, alias-pool sharing and
//! streamed-texture detail drops are allowed. Works on cards from 8 to 32 GiB.

use std::{
    sync::{
        LazyLock, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering},
        mpsc::{self, SyncSender, TrySendError},
    },
    time::{Duration, Instant},
};

use crate::hostmem::{HostAccount, HostPool, MemoryPlace};

// === Proactive Age-Tiered VRAM Trim (Multi-Vendor NVIDIA / AMD / Intel) ===

/// Utilization-tiered idle VRAM eviction window across all GPU tiers (8–32+ GiB):
/// - Calm (`< 70%`): `300s` (zero premature eviction churn)
/// - Warm (`>= 70%`): `60s`
/// - Elevated (`>= 80%`): `20s` (activates sparse-heap compaction)
/// - High (`>= 88%`): `5s` (proactively trims RT caches & spare heaps)
/// - Critical (`>= 100%`): `2s` (immediate back-off before WDDM spill)
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum VramTrimTier {
    Calm = 0,
    Warm = 1,
    Elevated = 2,
    High = 3,
    Critical = 4,
}

impl VramTrimTier {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            0 => Self::Calm,
            1 => Self::Warm,
            2 => Self::Elevated,
            3 => Self::High,
            _ => Self::Critical,
        }
    }

    /// Idle retention age in seconds for this VRAM utilization tier.
    #[inline]
    pub const fn age_secs(self) -> u64 {
        match self {
            Self::Calm => 300,
            Self::Warm => 60,
            Self::Elevated => 20,
            Self::High => 5,
            Self::Critical => 2,
        }
    }

    /// Idle retention age in milliseconds for this VRAM utilization tier.
    #[inline]
    pub const fn age_ms(self) -> u64 {
        self.age_secs() * 1_000
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Calm => "calm-300s",
            Self::Warm => "warm-60s",
            Self::Elevated => "elevated-20s",
            Self::High => "high-5s",
            Self::Critical => "critical-2s",
        }
    }
}

/// Free VRAM heap slack threshold (`512 MiB`) that escalates trim tier when host
/// RAM / Windows commit pressure is elevated (`host_pressure != Normal`).
pub(crate) const SLACK_ESCALATE_UNDER_HOST_PRESSURE_BYTES: u64 = 512 << 20;
/// Recovery hysteresis floor (`384 MiB`) for host-pressure slack escalation.
pub(crate) const SLACK_CLEAR_UNDER_HOST_PRESSURE_BYTES: u64 = 384 << 20;
/// Unconditional free VRAM heap slack threshold (`1024 MiB`) that escalates trim tier
/// even on high-VRAM GPUs with plentiful local VRAM headroom so idle WDDM-backed heaps
/// never accumulate multi-gigabyte commit bloat.
pub(crate) const SLACK_ESCALATE_UNCONDITIONAL_BYTES: u64 = 1024 << 20;
/// Recovery hysteresis floor (`768 MiB`) for unconditional slack escalation.
pub(crate) const SLACK_CLEAR_UNCONDITIONAL_BYTES: u64 = 768 << 20;
/// Hot working reserve kept for empty `CardMemory` slabs during proactive slack trimming
/// (`256 MiB` = 2 x 128 MiB slabs on normal GPUs) so zero allocation churn occurs.
pub(crate) const PROACTIVE_CARD_RESERVE_NORMAL_BYTES: u64 = 256 << 20;
/// Tight-pressure `CardMemory` reserve (`128 MiB` = 1 slab).
pub(crate) const PROACTIVE_CARD_RESERVE_TIGHT_BYTES: u64 = 128 << 20;
/// Low-VRAM `CardMemory` reserve (`64 MiB` = 1 half-sized slab).
pub(crate) const PROACTIVE_CARD_RESERVE_LOW_VRAM_BYTES: u64 = 64 << 20;
/// Warm working reserve kept for empty `BarUpload` slabs (`64 MiB` = 1 slab) under
/// normal / soft-capped pressure to avoid per-burst `CreateHeap` stalls.
pub(crate) const PROACTIVE_BAR_RESERVE_BYTES: u64 = 64 << 20;
/// Low-VRAM warm `BarUpload` reserve (`32 MiB` = 1 half-sized slab) below `High`/`PriorityDowngrade`.
pub(crate) const PROACTIVE_BAR_RESERVE_LOW_VRAM_BYTES: u64 = 32 << 20;

/// Classifies live local VRAM utilization into its proactive age-tiered trim band
/// using overflow-free integer arithmetic (`in_use * 100` vs `budget * pct`).
#[inline]
pub const fn classify_vram_trim_tier(budget_bytes: u64, in_use_bytes: u64) -> VramTrimTier {
    if budget_bytes == 0 {
        return VramTrimTier::Calm;
    }
    let used_100 = (in_use_bytes as u128) * 100;
    let budget = budget_bytes as u128;
    if used_100 >= budget * 100 {
        VramTrimTier::Critical
    } else if used_100 >= budget * 88 {
        VramTrimTier::High
    } else if used_100 >= budget * 80 {
        VramTrimTier::Elevated
    } else if used_100 >= budget * 70 {
        VramTrimTier::Warm
    } else {
        VramTrimTier::Calm
    }
}

/// Classifies the effective proactive VRAM trim tier combining local VRAM utilization,
/// live `free_slack_bytes`, and `host_pressure` (Windows commit / DDR5 headroom).
///
/// Escalates to at least [`VramTrimTier::Elevated`] (`20s` idle retention instead of `300s`)
/// whenever `free_slack_bytes >= 512 MiB` AND (`host_pressure != Normal` OR
/// `free_slack_bytes >= 1024 MiB`), reclaiming WDDM-backed idle heaps before commit tightens.
#[inline]
pub const fn classify_vram_trim_tier_with_slack(
    budget_bytes: u64,
    in_use_bytes: u64,
    free_slack_bytes: u64,
    host_pressure: crate::resident::Pressure,
) -> VramTrimTier {
    let base = classify_vram_trim_tier(budget_bytes, in_use_bytes);
    let slack_triggers = free_slack_bytes >= SLACK_ESCALATE_UNCONDITIONAL_BYTES
        || (free_slack_bytes >= SLACK_ESCALATE_UNDER_HOST_PRESSURE_BYTES
            && !matches!(host_pressure, crate::resident::Pressure::Normal));
    if slack_triggers && (base as u8) < (VramTrimTier::Elevated as u8) {
        VramTrimTier::Elevated
    } else {
        base
    }
}

/// Asymmetric hysteresis-damped VRAM trim tier classifier preventing boundary ping-pong.
///
/// - Enter VRAM% bands: `Warm >= 70%`, `Elevated >= 80%`, `High >= 88%`, `Critical >= 100%`.
/// - Exit VRAM% bands (`5%` debounce): `Warm < 65%`, `Elevated < 75%`, `High < 83%`, `Critical < 95%`.
/// - Slack escalation to `Elevated`: enter at `>= 1024 MiB` (`>= 512 MiB` under host pressure);
///   hold when `prev >= Elevated` until `< 768 MiB` (`< 384 MiB` under host pressure).
#[inline]
pub const fn classify_vram_trim_tier_with_hysteresis(
    budget_bytes: u64,
    in_use_bytes: u64,
    free_slack_bytes: u64,
    host_pressure: crate::resident::Pressure,
    prev: VramTrimTier,
) -> VramTrimTier {
    if budget_bytes == 0 {
        return VramTrimTier::Calm;
    }
    let used_100 = (in_use_bytes as u128) * 100;
    let budget = budget_bytes as u128;
    let prev_u8 = prev as u8;

    let vram_tier = if used_100 >= budget * 100
        || (prev_u8 >= VramTrimTier::Critical as u8 && used_100 >= budget * 95)
    {
        VramTrimTier::Critical
    } else if used_100 >= budget * 88
        || (prev_u8 >= VramTrimTier::High as u8 && used_100 >= budget * 83)
    {
        VramTrimTier::High
    } else if used_100 >= budget * 80
        || (prev_u8 >= VramTrimTier::Elevated as u8 && used_100 >= budget * 75)
    {
        VramTrimTier::Elevated
    } else if used_100 >= budget * 70
        || (prev_u8 >= VramTrimTier::Warm as u8 && used_100 >= budget * 65)
    {
        VramTrimTier::Warm
    } else {
        VramTrimTier::Calm
    };

    let host_pressured = !matches!(host_pressure, crate::resident::Pressure::Normal);
    let slack_enter = free_slack_bytes >= SLACK_ESCALATE_UNCONDITIONAL_BYTES
        || (host_pressured && free_slack_bytes >= SLACK_ESCALATE_UNDER_HOST_PRESSURE_BYTES);
    let slack_hold = prev_u8 >= VramTrimTier::Elevated as u8
        && (free_slack_bytes >= SLACK_CLEAR_UNCONDITIONAL_BYTES
            || (host_pressured && free_slack_bytes >= SLACK_CLEAR_UNDER_HOST_PRESSURE_BYTES));
    if (slack_enter || slack_hold) && (vram_tier as u8) < (VramTrimTier::Elevated as u8) {
        VramTrimTier::Elevated
    } else {
        vram_tier
    }
}

/// Returns `(card_reserve_bytes, bar_reserve_bytes)` retained as warm empty working
/// headroom during proactive slack trims so idle heaps are released back to WDDM
/// without triggering allocation churn on active frames.
#[inline]
pub const fn proactive_slack_reserves(
    trim_tier: VramTrimTier,
    host_pressure: crate::resident::Pressure,
    low_vram: bool,
) -> (u64, u64) {
    if matches!(trim_tier, VramTrimTier::Critical)
        || matches!(host_pressure, crate::resident::Pressure::EmergencyEvict)
    {
        return (0, 0);
    }
    if matches!(trim_tier, VramTrimTier::High)
        || matches!(host_pressure, crate::resident::Pressure::PriorityDowngrade)
    {
        let card = if low_vram {
            PROACTIVE_CARD_RESERVE_LOW_VRAM_BYTES
        } else {
            PROACTIVE_CARD_RESERVE_TIGHT_BYTES
        };
        return (card, 0);
    }
    if low_vram {
        (
            PROACTIVE_CARD_RESERVE_LOW_VRAM_BYTES,
            PROACTIVE_BAR_RESERVE_LOW_VRAM_BYTES,
        )
    } else {
        (
            PROACTIVE_CARD_RESERVE_NORMAL_BYTES,
            PROACTIVE_BAR_RESERVE_BYTES,
        )
    }
}

static CURRENT_TRIM_TIER: AtomicU8 = AtomicU8::new(VramTrimTier::Calm as u8);
static LAST_PROACTIVE_TRIM_MS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn current_trim_tier() -> VramTrimTier {
    VramTrimTier::from_u8(CURRENT_TRIM_TIER.load(Ordering::Relaxed))
}

#[inline]
pub(crate) fn current_trim_age_ms() -> u64 {
    current_trim_tier().age_ms()
}

fn elapsed_ms_since_boot() -> u64 {
    static BOOT: OnceLock<Instant> = OnceLock::new();
    BOOT.get_or_init(Instant::now).elapsed().as_millis() as u64
}

// === Non-Blocking Bounded COM Reaper (prevents `Release()` stalls on submit thread) ===

/// Bounded channel slot count and byte ceiling for deferred COM `Release()` offloading.
pub(crate) const COM_REAPER_MAX_SLOTS: usize = 128;
pub(crate) const COM_REAPER_MAX_BYTES: usize = 64 << 20;

/// Cumulative telemetry snapshot for [`BoundedComReaper`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ComReaperStats {
    pub(crate) enqueued_items: u64,
    pub(crate) enqueued_bytes: u64,
    pub(crate) reaped_items: u64,
    pub(crate) reaped_bytes: u64,
    pub(crate) inline_fallbacks: u64,
    pub(crate) queued_bytes: usize,
    pub(crate) peak_queued_bytes: usize,
}

enum ReaperMsg {
    DropItem {
        bytes: usize,
        payload: Box<dyn std::any::Any + Send>,
    },
    #[cfg(test)]
    Barrier(SyncSender<()>),
}

struct ReaperCounters {
    enqueued_items: AtomicU64,
    enqueued_bytes: AtomicU64,
    reaped_items: AtomicU64,
    reaped_bytes: AtomicU64,
    inline_fallbacks: AtomicU64,
    queued_bytes: AtomicUsize,
    peak_queued_bytes: AtomicUsize,
}

impl ReaperCounters {
    const fn zero() -> Self {
        Self {
            enqueued_items: AtomicU64::new(0),
            enqueued_bytes: AtomicU64::new(0),
            reaped_items: AtomicU64::new(0),
            reaped_bytes: AtomicU64::new(0),
            inline_fallbacks: AtomicU64::new(0),
            queued_bytes: AtomicUsize::new(0),
            peak_queued_bytes: AtomicUsize::new(0),
        }
    }

    fn snapshot(&self) -> ComReaperStats {
        ComReaperStats {
            enqueued_items: self.enqueued_items.load(Ordering::Relaxed),
            enqueued_bytes: self.enqueued_bytes.load(Ordering::Relaxed),
            reaped_items: self.reaped_items.load(Ordering::Relaxed),
            reaped_bytes: self.reaped_bytes.load(Ordering::Relaxed),
            inline_fallbacks: self.inline_fallbacks.load(Ordering::Relaxed),
            queued_bytes: self.queued_bytes.load(Ordering::Relaxed),
            peak_queued_bytes: self.peak_queued_bytes.load(Ordering::Relaxed),
        }
    }
}

/// Non-blocking bounded background thread offloading COM `ID3D12Resource` / heap
/// `Release()` calls off the submit thread so WDDM kernel teardowns never hitch frame pacing.
pub(crate) struct BoundedComReaper {
    tx: Option<SyncSender<ReaperMsg>>,
    byte_cap: usize,
    counters: std::sync::Arc<ReaperCounters>,
}

impl BoundedComReaper {
    pub(crate) fn spawn(thread_name: &str, max_slots: usize, byte_cap: usize) -> Self {
        let counters = std::sync::Arc::new(ReaperCounters::zero());
        let (tx, rx) = mpsc::sync_channel::<ReaperMsg>(max_slots.max(1));
        let worker_counters = std::sync::Arc::clone(&counters);
        let spawned = std::thread::Builder::new()
            .name(thread_name.to_owned())
            .spawn(move || {
                #[cfg(windows)]
                {
                    use windows::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                    };
                    // SAFETY: pseudo-handle for this reaper worker thread only.
                    let _ = unsafe {
                        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL)
                    };
                }
                for msg in rx {
                    match msg {
                        ReaperMsg::DropItem { bytes, payload } => {
                            drop(payload);
                            if bytes != 0 {
                                worker_counters
                                    .queued_bytes
                                    .fetch_sub(bytes, Ordering::AcqRel);
                            }
                            worker_counters.reaped_items.fetch_add(1, Ordering::Relaxed);
                            worker_counters
                                .reaped_bytes
                                .fetch_add(bytes as u64, Ordering::Relaxed);
                        }
                        #[cfg(test)]
                        ReaperMsg::Barrier(ack) => {
                            let _ = ack.send(());
                        }
                    }
                }
            });
        Self {
            tx: spawned.ok().map(|_| tx),
            byte_cap,
            counters,
        }
    }

    /// Non-blockingly submits `item` (accounting `bytes`) to the background COM reaper.
    ///
    /// Returns `true` if queued asynchronously, or `false` if dropped inline due to
    /// byte-budget or channel-capacity backpressure (never blocks the caller).
    pub(crate) fn try_reap<T: Send + 'static>(&self, bytes: usize, item: T) -> bool {
        let Some(tx) = &self.tx else {
            self.counters
                .inline_fallbacks
                .fetch_add(1, Ordering::Relaxed);
            drop(item);
            return false;
        };
        if bytes > self.byte_cap {
            self.counters
                .inline_fallbacks
                .fetch_add(1, Ordering::Relaxed);
            drop(item);
            return false;
        }
        let prev = self
            .counters
            .queued_bytes
            .fetch_add(bytes, Ordering::AcqRel);
        let next = prev.saturating_add(bytes);
        if next > self.byte_cap {
            self.counters
                .queued_bytes
                .fetch_sub(bytes, Ordering::AcqRel);
            self.counters
                .inline_fallbacks
                .fetch_add(1, Ordering::Relaxed);
            drop(item);
            return false;
        }
        self.counters
            .peak_queued_bytes
            .fetch_max(next, Ordering::Relaxed);
        let msg = ReaperMsg::DropItem {
            bytes,
            payload: Box::new(item),
        };
        match tx.try_send(msg) {
            Ok(()) => {
                self.counters.enqueued_items.fetch_add(1, Ordering::Relaxed);
                self.counters
                    .enqueued_bytes
                    .fetch_add(bytes as u64, Ordering::Relaxed);
                true
            }
            Err(TrySendError::Full(ReaperMsg::DropItem { bytes: b, payload }))
            | Err(TrySendError::Disconnected(ReaperMsg::DropItem { bytes: b, payload })) => {
                if b != 0 {
                    self.counters.queued_bytes.fetch_sub(b, Ordering::AcqRel);
                }
                self.counters
                    .inline_fallbacks
                    .fetch_add(1, Ordering::Relaxed);
                drop(payload);
                false
            }
            #[cfg(test)]
            Err(TrySendError::Full(ReaperMsg::Barrier(_)))
            | Err(TrySendError::Disconnected(ReaperMsg::Barrier(_))) => false,
        }
    }

    /// Waits for all previously queued items on this reaper to finish dropping.
    #[cfg(test)]
    pub(crate) fn flush(&self, timeout: Duration) -> bool {
        let Some(tx) = &self.tx else {
            return true;
        };
        let (ack_tx, ack_rx) = mpsc::sync_channel::<()>(1);
        if tx.send(ReaperMsg::Barrier(ack_tx)).is_err() {
            return false;
        }
        ack_rx.recv_timeout(timeout).is_ok()
    }

    pub(crate) fn stats(&self) -> ComReaperStats {
        self.counters.snapshot()
    }
}

static GLOBAL_COM_REAPER: OnceLock<BoundedComReaper> = OnceLock::new();

fn global_com_reaper() -> &'static BoundedComReaper {
    GLOBAL_COM_REAPER.get_or_init(|| {
        BoundedComReaper::spawn(
            "pegasus-com-reaper",
            COM_REAPER_MAX_SLOTS,
            COM_REAPER_MAX_BYTES,
        )
    })
}

/// Offloads dropping a fence-retired COM object (`ID3D12Resource`, `SlabLease`,
/// evacuated texture, or unused upload buffer) onto the bounded non-blocking COM reaper.
pub(crate) fn reap_com<T: Send + 'static>(bytes: usize, item: T) -> bool {
    if !crate::perf_flags::opt_release_held() {
        drop(item);
        return false;
    }
    global_com_reaper().try_reap(bytes, item)
}

/// Returns cumulative telemetry for the global non-blocking bounded COM reaper.
pub(crate) fn com_reaper_stats() -> ComReaperStats {
    GLOBAL_COM_REAPER
        .get()
        .map_or_else(ComReaperStats::default, BoundedComReaper::stats)
}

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

/// Side-effect-free cached budget snapshot for hot callers (`mips::Stock` holding `LAYER`,
/// `BlasVault::park`, `overlay`, `may_grow`, `may_place`). Never invokes system-wide trims
/// (`heaps::trim_idle_slabs`, `rt::trim_vault`, `rt::trim_omm`, `texheap` compaction) from
/// inside caller locks — proactive maintenance runs strictly once per frame at `Present` via
/// [`poll_on_present`].
fn read_cached_budget() -> (Option<CardFigures>, u64) {
    let cur_frame = crate::frame::frame_index();
    let mut guard = CACHE.lock().unwrap_or_else(|p| p.into_inner());
    // Once `poll_on_present` has populated the snapshot (or within TTL during boot before
    // the first `Present`), serve purely from cache with zero DXGI/trim side effects.
    let cache_usable = guard.sampled_at.is_some_and(|ts| {
        (cur_frame > 0 && guard.frame_id == cur_frame)
            || (cur_frame > 0 && ts.elapsed() < Duration::from_secs(1))
            || ts.elapsed() < CACHE_TTL
    });
    if cache_usable {
        return (guard.last, guard.texheap_total);
    }

    // Boot-only (or first-sample-before-Present) lightweight DXGI read without any trims.
    let cli_cap = STATE.cli_budget_cap.load(Ordering::Relaxed);
    let (fresh_figs, dedicated_bytes) = crate::host::host_if_made()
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
    let first_sample = guard.sampled_at.is_none();

    guard.frame_id = cur_frame;
    guard.sampled_at = Some(Instant::now());
    guard.last = fresh_figs;
    guard.texheap_total = tex_bytes;
    STATE.placed_since_sample.store(0, Ordering::Relaxed);
    drop(guard);

    if first_sample && let Some(f) = fresh_figs {
        crate::resident::update_from_sample(dedicated_bytes, f.budget_bytes, f.in_use);
        crate::low_vram::update_from_sample(
            dedicated_bytes,
            f.budget_bytes,
            f.in_use,
            f.shared_in_use,
            crate::resident::is_active(),
        );
    }
    add(SAMPLE_COUNT, 1);
    if fresh_figs.is_some_and(|f| f.in_use > f.working_ceiling()) {
        add(SAMPLE_OVER_TARGET, 1);
    }
    (fresh_figs, tex_bytes)
}

/// Runs the once-per-frame DXGI VRAM budget poll and pressure-transition trims strictly
/// at `Present` — outside `mips::LAYER`, `BlasVault`, and command-list recording locks.
pub(crate) fn poll_on_present() {
    let cur_frame = crate::frame::frame_index();
    {
        let guard = CACHE.lock().unwrap_or_else(|p| p.into_inner());
        if guard
            .sampled_at
            .is_some_and(|ts| guard.frame_id == cur_frame && ts.elapsed() < CACHE_TTL)
        {
            return;
        }
    }

    let cli_cap = STATE.cli_budget_cap.load(Ordering::Relaxed);
    let (fresh_figs, dedicated_bytes) = crate::host::host_if_made()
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

    {
        let mut guard = CACHE.lock().unwrap_or_else(|p| p.into_inner());
        guard.frame_id = cur_frame;
        guard.sampled_at = Some(Instant::now());
        guard.last = fresh_figs;
        guard.texheap_total = tex_bytes;
    }
    STATE.placed_since_sample.store(0, Ordering::Relaxed);

    if let Some(f) = fresh_figs {
        crate::resident::update_from_sample(dedicated_bytes, f.budget_bytes, f.in_use);
        crate::low_vram::update_from_sample(
            dedicated_bytes,
            f.budget_bytes,
            f.in_use,
            f.shared_in_use,
            crate::resident::is_active(),
        );
        let free_slack_bytes = crate::hostmem::read_ledger().free_bytes[MemoryPlace::Vram as usize];
        let host_pressure = crate::resident::host_memory_pressure();
        let prev_tier = current_trim_tier();
        let trim_tier = classify_vram_trim_tier_with_hysteresis(
            f.budget_bytes,
            f.in_use,
            free_slack_bytes,
            host_pressure,
            prev_tier,
        );
        CURRENT_TRIM_TIER.store(trim_tier as u8, Ordering::Relaxed);
        if trim_tier != prev_tier {
            tracing::info!(
                from = prev_tier.label(),
                to = trim_tier.label(),
                in_use_mb = f.in_use >> 20,
                budget_mb = f.budget_bytes >> 20,
                free_slack_mb = free_slack_bytes >> 20,
                host_pressure = host_pressure.label(),
                "cardmem: proactive VRAM trim tier transition"
            );
        }
        if trim_tier >= VramTrimTier::Elevated {
            let now_ms = elapsed_ms_since_boot();
            let last_ms = LAST_PROACTIVE_TRIM_MS.load(Ordering::Relaxed);
            let min_interval_ms = if trim_tier == VramTrimTier::Critical {
                2_000
            } else {
                5_000
            };
            if trim_tier > prev_tier
                || last_ms == 0
                || now_ms.saturating_sub(last_ms) >= min_interval_ms
            {
                LAST_PROACTIVE_TRIM_MS.store(now_ms, Ordering::Relaxed);
                let (card_reserve, bar_reserve) = proactive_slack_reserves(
                    trim_tier,
                    host_pressure,
                    crate::low_vram::is_active(),
                );
                let (freed_slabs, freed_bytes) = crate::heaps::trim_idle_slabs(
                    Duration::from_millis(trim_tier.age_ms()),
                    card_reserve,
                    bar_reserve,
                );
                if freed_slabs > 0 {
                    tracing::info!(
                        tier = trim_tier.label(),
                        freed_slabs,
                        freed_mb = freed_bytes >> 20,
                        card_reserve_mb = card_reserve >> 20,
                        bar_reserve_mb = bar_reserve >> 20,
                        "cardmem: proactive slack trim released idle backing heaps"
                    );
                }
                if trim_tier >= VramTrimTier::High {
                    crate::rt::trim_vault();
                    crate::rt::trim_omm();
                    let keep_spares = if crate::low_vram::is_active() {
                        crate::low_vram::card_spare_heaps()
                    } else {
                        usize::from(trim_tier != VramTrimTier::Critical)
                    };
                    crate::heaps::trim_card_spares(keep_spares);
                }
            }
        }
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
}

/// Returns the cached VRAM [`CardFigures`] for the current frame, or `None` if DXGI is unavailable.
pub(crate) fn figures() -> Option<CardFigures> {
    read_cached_budget().0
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
///
/// On `< 10 GiB` GPUs while WDDM shared-memory spilling is latched, returns `false` so
/// D3D12MA packs into existing blocks first (`ALLOCATION_FLAG_NEVER_ALLOCATE`) instead of
/// growing fresh blocks while WDDM is demoting `NORMAL`-priority heaps to `NON_LOCAL`.
pub(crate) fn may_grow(delta_bytes: u64) -> bool {
    let (Some(figs), baseline_tex) = read_cached_budget() else {
        return true;
    };
    if crate::low_vram::is_shared_spill_latched() {
        return false;
    }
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
                to_mb(crate::texheap::active_block_bytes()),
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
    let trim_tag = current_trim_tier().label();

    format!(
        "; cardmem: target {}MB / budget {}MB{cli_tag} ({delta_word} by {}MB, resident={resident_tag}, trim={trim_tag}) | tiers [{tier_summary}]{texheap_summary} | interval: {}/{} samples over, dropped {} kept ({}MB), past_target {}, own_heap {}, placed {} ({} @4K, saved {}MB)",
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

    #[test]
    fn proactive_age_tiered_vram_trim_thresholds_scale_across_8_to_32gb_gpus() {
        // Pre-probe (0 budget) defaults to Calm 300s.
        assert_eq!(classify_vram_trim_tier(0, 10 * GIB), VramTrimTier::Calm);
        assert_eq!(VramTrimTier::Calm.age_secs(), 300);
        assert_eq!(VramTrimTier::Warm.age_secs(), 60);
        assert_eq!(VramTrimTier::Elevated.age_secs(), 20);
        assert_eq!(VramTrimTier::High.age_secs(), 5);
        assert_eq!(VramTrimTier::Critical.age_secs(), 2);

        for budget_gib in [8u64, 12, 16, 24, 32] {
            let budget = budget_gib * GIB;
            // Below 70% -> Calm (300s)
            assert_eq!(
                classify_vram_trim_tier(budget, (budget * 69) / 100),
                VramTrimTier::Calm
            );
            // Exact 70% and 79% -> Warm (60s)
            assert_eq!(
                classify_vram_trim_tier(budget, (budget * 70).div_ceil(100)),
                VramTrimTier::Warm
            );
            assert_eq!(
                classify_vram_trim_tier(budget, (budget * 79) / 100),
                VramTrimTier::Warm
            );
            // Exact 80% and 87% -> Elevated (20s)
            assert_eq!(
                classify_vram_trim_tier(budget, (budget * 80).div_ceil(100)),
                VramTrimTier::Elevated
            );
            assert_eq!(
                classify_vram_trim_tier(budget, (budget * 87) / 100),
                VramTrimTier::Elevated
            );
            // Exact 88% and 99% -> High (5s)
            assert_eq!(
                classify_vram_trim_tier(budget, (budget * 88).div_ceil(100)),
                VramTrimTier::High
            );
            assert_eq!(
                classify_vram_trim_tier(budget, (budget * 99) / 100),
                VramTrimTier::High
            );
            // Exact 100% and over-budget -> Critical (2s)
            assert_eq!(
                classify_vram_trim_tier(budget, budget),
                VramTrimTier::Critical
            );
            assert_eq!(
                classify_vram_trim_tier(budget, budget + 256 * MIB),
                VramTrimTier::Critical
            );
        }
    }

    #[test]
    fn bounded_com_reaper_offloads_slow_drops_non_blockingly_and_enforces_byte_cap() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        struct SlowDrop {
            dropped: Arc<AtomicUsize>,
            drop_thread_differs: Arc<AtomicBool>,
            caller_tid: std::thread::ThreadId,
            delay: Duration,
        }
        impl Drop for SlowDrop {
            fn drop(&mut self) {
                if !self.delay.is_zero() {
                    std::thread::sleep(self.delay);
                }
                if std::thread::current().id() != self.caller_tid {
                    self.drop_thread_differs.store(true, Ordering::Release);
                }
                self.dropped.fetch_add(1, Ordering::AcqRel);
            }
        }

        let reaper = BoundedComReaper::spawn("test-com-reaper", 8, 4 * (MIB as usize));
        let dropped = Arc::new(AtomicUsize::new(0));
        let off_thread = Arc::new(AtomicBool::new(false));
        let caller_tid = std::thread::current().id();

        // Enqueue 3 items of 1 MiB each with a 25 ms Drop delay -> caller returns immediately!
        let t0 = Instant::now();
        for _ in 0..3 {
            assert!(reaper.try_reap(
                MIB as usize,
                SlowDrop {
                    dropped: Arc::clone(&dropped),
                    drop_thread_differs: Arc::clone(&off_thread),
                    caller_tid,
                    delay: Duration::from_millis(25),
                }
            ));
        }
        assert!(
            t0.elapsed() < Duration::from_millis(40),
            "submitter must never block on slow COM Release()"
        );

        // Oversized item (> 4 MiB byte cap) falls back cleanly inline without blocking or overflowing cap.
        let inline_ok = reaper.try_reap(
            5 * (MIB as usize),
            SlowDrop {
                dropped: Arc::clone(&dropped),
                drop_thread_differs: Arc::clone(&off_thread),
                caller_tid,
                delay: Duration::ZERO,
            },
        );
        assert!(!inline_ok);

        assert!(reaper.flush(Duration::from_secs(2)));
        assert_eq!(dropped.load(Ordering::Acquire), 4);
        assert!(off_thread.load(Ordering::Acquire));

        let st = reaper.stats();
        assert_eq!(st.enqueued_items, 3);
        assert_eq!(st.reaped_items, 3);
        assert_eq!(st.inline_fallbacks, 1);
        assert_eq!(st.queued_bytes, 0);
    }

    #[test]
    fn slack_aware_vram_trim_escalates_from_calm_under_host_pressure_or_1gib_slack() {
        use crate::resident::Pressure;
        let budget = 32 * GIB;
        let used_15g = 15 * GIB; // 47% VRAM (Calm by VRAM% alone)

        // 1. Live play.log scenario: 15 GB / 32 GB VRAM, 3.1 GB free slack, SoftCapped host -> Elevated (20s)!
        assert_eq!(
            classify_vram_trim_tier_with_slack(budget, used_15g, 3100 * MIB, Pressure::SoftCapped),
            VramTrimTier::Elevated
        );
        // 2. >= 512 MiB slack under host_pressure != Normal escalates Calm -> Elevated (20s).
        assert_eq!(
            classify_vram_trim_tier_with_slack(budget, used_15g, 512 * MIB, Pressure::SoftCapped),
            VramTrimTier::Elevated
        );
        assert_eq!(
            classify_vram_trim_tier_with_slack(
                budget,
                used_15g,
                512 * MIB,
                Pressure::PriorityDowngrade
            ),
            VramTrimTier::Elevated
        );
        // 3. Below 512 MiB slack stays Calm even under SoftCapped host pressure (no churn).
        assert_eq!(
            classify_vram_trim_tier_with_slack(budget, used_15g, 511 * MIB, Pressure::SoftCapped),
            VramTrimTier::Calm
        );
        // 4. >= 1024 MiB slack escalates Calm -> Elevated even when host_pressure == Normal.
        assert_eq!(
            classify_vram_trim_tier_with_slack(budget, used_15g, 1024 * MIB, Pressure::Normal),
            VramTrimTier::Elevated
        );
        assert_eq!(
            classify_vram_trim_tier_with_slack(budget, used_15g, 1023 * MIB, Pressure::Normal),
            VramTrimTier::Calm
        );
        // 5. Never downgrades High / Critical VRAM tiers back to Elevated.
        assert_eq!(
            classify_vram_trim_tier_with_slack(
                budget,
                (budget * 90) / 100,
                2 * GIB,
                Pressure::Normal
            ),
            VramTrimTier::High
        );
        assert_eq!(
            classify_vram_trim_tier_with_slack(budget, budget, 2 * GIB, Pressure::Normal),
            VramTrimTier::Critical
        );

        // 6. Hot working reserves preserve 256 MiB CardMemory + 64 MiB BarUpload under Elevated+SoftCapped,
        //    step down to 128 MiB / 0 under PriorityDowngrade/High, and 0 / 0 under Critical/Emergency.
        assert_eq!(
            proactive_slack_reserves(VramTrimTier::Elevated, Pressure::SoftCapped, false),
            (256 * MIB, 64 * MIB)
        );
        assert_eq!(
            proactive_slack_reserves(VramTrimTier::Elevated, Pressure::PriorityDowngrade, false),
            (128 * MIB, 0)
        );
        assert_eq!(
            proactive_slack_reserves(VramTrimTier::High, Pressure::Normal, false),
            (128 * MIB, 0)
        );
        assert_eq!(
            proactive_slack_reserves(VramTrimTier::Critical, Pressure::Normal, false),
            (0, 0)
        );
        assert_eq!(
            proactive_slack_reserves(VramTrimTier::Elevated, Pressure::EmergencyEvict, false),
            (0, 0)
        );
        assert_eq!(
            proactive_slack_reserves(VramTrimTier::Elevated, Pressure::Normal, true),
            (64 * MIB, 32 * MIB)
        );
        assert_eq!(
            proactive_slack_reserves(VramTrimTier::High, Pressure::Normal, true),
            (64 * MIB, 0)
        );
    }

    #[test]
    fn vram_trim_tier_hysteresis_eliminates_boundary_ping_pong() {
        use crate::resident::Pressure;
        let budget = 6_852 * MIB;

        // 1. Live 8 GB RTX 5060 oscillation around 88% (6,030 MiB):
        //    entering High at 6,035 MiB (>= 88%) holds High when dipping to 5,950 MiB (86.8% >= 83%),
        //    and only steps down below 83% (5,687 MiB).
        assert_eq!(
            classify_vram_trim_tier_with_hysteresis(
                budget,
                6_035 * MIB,
                400 * MIB,
                Pressure::Normal,
                VramTrimTier::Elevated
            ),
            VramTrimTier::High
        );
        assert_eq!(
            classify_vram_trim_tier_with_hysteresis(
                budget,
                5_950 * MIB,
                400 * MIB,
                Pressure::Normal,
                VramTrimTier::High
            ),
            VramTrimTier::High
        );
        assert_eq!(
            classify_vram_trim_tier_with_hysteresis(
                budget,
                5_680 * MIB,
                400 * MIB,
                Pressure::Normal,
                VramTrimTier::High
            ),
            VramTrimTier::Elevated
        );

        // 2. Live 8 GB oscillation around 1,024 MiB free_slack_mb (1,015 <-> 1,027 MiB):
        //    entering Elevated at 1,027 MiB holds Elevated across 900..1,023 MiB and only
        //    clears below 768 MiB.
        assert_eq!(
            classify_vram_trim_tier_with_hysteresis(
                budget,
                5_200 * MIB, // 75.9% -> Warm by VRAM%
                1_027 * MIB,
                Pressure::Normal,
                VramTrimTier::Warm
            ),
            VramTrimTier::Elevated
        );
        assert_eq!(
            classify_vram_trim_tier_with_hysteresis(
                budget,
                5_200 * MIB,
                1_015 * MIB,
                Pressure::Normal,
                VramTrimTier::Elevated
            ),
            VramTrimTier::Elevated
        );
        assert_eq!(
            classify_vram_trim_tier_with_hysteresis(
                budget,
                5_100 * MIB, // 74.4% (< 75% Elevated exit)
                760 * MIB,   // < 768 MiB slack exit
                Pressure::Normal,
                VramTrimTier::Elevated
            ),
            VramTrimTier::Warm
        );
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
