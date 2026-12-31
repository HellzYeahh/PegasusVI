//! Adaptive background PSO driver-cache + resident-LRU warmer.
//!
//! Feeds strictly low-priority background compile threads when demand queues are
//! idle and frame pacing is steady, prioritizing:
//! 0. Proactive `quad` fade-mask variants of drawn base mesh/graphics pipelines
//! 1. Live shader-family siblings of drawn mesh/vertex programs
//! 2. `used.log` most-recently-drawn pipelines across prior sessions
//! 3. `Smart`-deferred mesh & graphics pipelines from `created-pipelines.bin`
//!
//! Every speculative non-variant build lands in the commit-budgeted `RESIDENT_LRU`
//! (automatically scaled & evictable across 8 GB to 32+ GB rigs) while permanently
//! warming the active executable's `D3DSCache` / driver cache across restarts.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::{Pending, TALLY, lanes, progress, resident, settings};

/// Absolute minimum frame-time floor (`36.0 ms`) below which steady gameplay frames
/// (e.g. `16–28 ms` on PS5 Pro / High / 4K) never starve background PSO warming.
const SPIKE_FLOOR_MS: f32 = 36.0;
/// Relative spike multiplier (`1.45×` rolling EWMA frame time) that triggers a short yield.
const SPIKE_MULTIPLIER: f32 = 1.45;
/// EWMA smoothing factor for tracking steady gameplay frame time.
const EWMA_ALPHA: f32 = 0.08;
/// Initial rolling frame-time baseline (`16.7 ms` = 60 FPS).
const INITIAL_EWMA_MS: f32 = 16.7;
/// Automatic yield cooldown (`250 ms`) after a real frame spike, title PSO create, or demand build.
const YIELD_DURATION_MS: u64 = 250;

/// Adaptive frame-spike & title-create yield guard for background predictive PSO warming.
///
/// Unlike a hardcoded `14 ms` cap (which permanently disables background warming on any
/// `< 71 FPS` PS5 Pro / High / Ultra session), this tracks rolling gameplay frame time and
/// yields only on genuine frametime spikes, title PSO creations, or external demand compiles.
#[derive(Debug, Clone, Copy)]
struct YieldGuard {
    last_frame_seq: u64,
    ewma_frame_ms: f32,
    yield_until_ms: u64,
}

impl Default for YieldGuard {
    fn default() -> Self {
        Self {
            last_frame_seq: 0,
            ewma_frame_ms: INITIAL_EWMA_MS,
            yield_until_ms: 0,
        }
    }
}

impl YieldGuard {
    #[inline]
    fn spike_threshold_ms(&self) -> f32 {
        (self.ewma_frame_ms * SPIKE_MULTIPLIER).max(SPIKE_FLOOR_MS)
    }

    fn note_activity(
        &mut self,
        now_ms: u64,
        frame_ms: f32,
        frame_seq: u64,
        title_creating: bool,
        external_builds_running: u64,
    ) {
        let new_frame = frame_seq != self.last_frame_seq;
        let spike = new_frame && frame_ms.is_finite() && frame_ms > self.spike_threshold_ms();
        if new_frame && frame_ms.is_finite() && frame_ms > 0.5 && frame_ms <= SPIKE_FLOOR_MS {
            self.ewma_frame_ms =
                (self.ewma_frame_ms * (1.0 - EWMA_ALPHA) + frame_ms * EWMA_ALPHA).clamp(8.0, 33.3);
        }
        self.last_frame_seq = frame_seq;
        if spike || title_creating || external_builds_running > 0 {
            self.yield_until_ms = self
                .yield_until_ms
                .max(now_ms.saturating_add(YIELD_DURATION_MS));
        }
    }

    #[inline]
    fn is_yielding(&self, now_ms: u64) -> bool {
        now_ms < self.yield_until_ms
    }
}

static LAST_TITLE_CREATE_MS: AtomicU64 = AtomicU64::new(0);
static YIELD_GUARD: LazyLock<Mutex<YieldGuard>> = LazyLock::new(Mutex::default);

#[inline]
fn monotonic_ms() -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    let origin = *ORIGIN.get_or_init(Instant::now);
    (origin.elapsed().as_millis().min(u128::from(u64::MAX - 1)) as u64) + 1
}

/// Records that the title created or submitted a runtime pipeline so background predictive
/// warming yields briefly without contending with title compiles.
#[inline]
pub(super) fn note_title_create() {
    LAST_TITLE_CREATE_MS.store(monotonic_ms(), Ordering::Relaxed);
}

#[derive(Clone, Copy)]
struct Headroom {
    ram: u64,
    free: u64,
    commit: u64,
    budget: u64,
    usage: u64,
}

// A driver compile worker transiently occupies ~384–640 MiB working set while compiling.
const BUILD_RESERVE: u64 = 512 << 20;
const MIN_CHARGE: u64 = 512 << 10;

impl Headroom {
    fn read() -> Option<Self> {
        let [budget, usage, ..] = crate::host::host_if_made()?.video_memory()?;
        Some(Self {
            ram: crate::host::total_physical_ram()?,
            free: crate::host::available_physical_ram()?,
            commit: crate::host::commit_status()?.spare,
            budget: budget.min(crate::cardmem::effective_vram_bytes()),
            usage,
        })
    }

    fn allowance(self) -> u64 {
        // Reserve one active compiler's working set above the renderer's soft floors.
        let commit = self
            .commit
            .saturating_sub(crate::resident::commit_soft_floor(self.ram) + BUILD_RESERVE);
        let ram = self
            .free
            .saturating_sub(crate::resident::ram_soft_floor(self.ram) + BUILD_RESERVE);
        if self.budget.saturating_sub(self.usage) < (self.budget / 12).max(512 << 20) {
            return 0;
        }
        (self.budget.min(self.ram) / 64)
            .min(512 << 20)
            .min(commit / 4)
            .min(ram / 3)
    }

    /// Returns whether live OS commit, physical RAM, and VRAM headroom safely admit
    /// another background predictive build given the current live `RESIDENT_LRU` bytes.
    fn allows(self, live_resident_bytes: u64) -> bool {
        let cap = self.allowance();
        cap >= MIN_CHARGE && live_resident_bytes.saturating_add(MIN_CHARGE) <= cap
    }

    /// Returns whether live OS headroom safely allows background driver-cache warming even
    /// when `RESIDENT_LRU` is already full (new entries evict older LRU entries automatically
    /// so steady-state resident memory remains bounded).
    fn allows_driver_warm(self) -> bool {
        self.allowance() >= (32 << 20)
    }
}

fn charge(start: u64, end: u64, code: u64) -> u64 {
    end.saturating_sub(start).max(code).max(MIN_CHARGE)
}

#[derive(Default)]
struct Hints {
    /// Priority 0: proactive `quad` mask variants of drawn base mesh/graphics PSOs.
    quad_urgent: VecDeque<Arc<Pending>>,
    quad_queued_keys: HashSet<String>,
    /// Priority 1: live shader-family siblings of drawn mesh/vertex programs.
    families: HashMap<String, Vec<Arc<Pending>>>,
    next: VecDeque<Arc<Pending>>,
    /// Priority 2: `used.log` entries ordered most-recently-drawn first.
    mru_candidates: Vec<(usize, Arc<Pending>)>,
    mru_seen: HashSet<usize>,
    mru_sorted: bool,
    /// Priority 3: `Smart`-deferred catalog mesh & graphics entries to warm into
    /// `RESIDENT_LRU` and the native executable's `D3DSCache` on idle background threads.
    catalog_mesh: VecDeque<Arc<Pending>>,
    catalog_other: VecDeque<Arc<Pending>>,
}

fn used_mru_ranks() -> &'static HashMap<String, usize> {
    static RANKS: OnceLock<HashMap<String, usize>> = OnceLock::new();
    RANKS.get_or_init(|| {
        super::super::created::used_mru()
            .into_iter()
            .enumerate()
            .map(|(rank, key)| (key, rank))
            .collect()
    })
}

fn family(p: &Pending) -> Option<&str> {
    p.shaders
        .iter()
        .find(|sh| matches!(sh.stage, "mesh" | "vertex"))
        .map(|sh| sh.hash.as_str())
}

fn is_mesh_pipeline(p: &Pending) -> bool {
    p.shaders.iter().any(|sh| sh.stage == "mesh")
}

/// Returns whether `key` is known to the warm manifest (fast in-memory O(1) filter
/// for ingestion; returns `true` when no disk cache root is configured, e.g. unit tests).
#[inline]
fn manifest_knows_key(key: &str) -> bool {
    if super::super::blobs::cache_root().is_none() {
        return true;
    }
    super::super::manifest::expected(key).is_some()
}

/// Returns whether `p` has a verified cached driver blob on disk ready for fast
/// background warming without triggering a 1.5–3.5 s cold DXIL→SASS compile.
#[inline]
fn has_cached_blob(p: &Pending) -> bool {
    if super::super::blobs::cache_root().is_none() {
        return true;
    }
    super::super::manifest::expected(p.run_key())
        .as_deref()
        .is_some_and(super::super::blobs::on_disk)
}

fn candidate_still_needed(p: &Pending) -> bool {
    p.asked_in_frame().is_none()
        && p.built.get().is_none()
        && !p.is_driver_warmed()
        && !resident::lru_contains(p.run_key())
}

fn candidate_warmable(p: &Pending) -> bool {
    candidate_still_needed(p) && has_cached_blob(p)
}

impl Hints {
    fn remember(&mut self, p: &Arc<Pending>) {
        self.remember_with_rank(p, used_mru_ranks().get(p.run_key()).copied());
    }

    fn remember_with_rank(&mut self, p: &Arc<Pending>, mru_rank: Option<usize>) {
        if let Some(rank) = mru_rank
            && self.mru_candidates.len() < 16_384
            && self.mru_seen.insert(Arc::as_ptr(p) as usize)
        {
            self.mru_candidates.push((rank, Arc::clone(p)));
            self.mru_sorted = false;
        }
        if let Some(key) = family(p)
            && (self.families.len() < 16_384 || self.families.contains_key(key))
        {
            let group = self.families.entry(key.to_owned()).or_default();
            if group.len() < 64 && !group.iter().any(|q| Arc::ptr_eq(q, p)) {
                group.push(Arc::clone(p));
            }
        }
        // Keep a bounded catalog warming tail prioritizing mesh pipelines first
        // (85%+ of open-world driving draws) so idle workers continuously eliminate
        // cold-D3DSCache hitches ahead of exploration.
        if is_mesh_pipeline(p) {
            if self.catalog_mesh.len() < 16_384 {
                self.catalog_mesh.push_back(Arc::clone(p));
            }
        } else if self.catalog_other.len() < 8_192 {
            self.catalog_other.push_back(Arc::clone(p));
        }
    }

    fn push_quad(&mut self, quad: Arc<Pending>, urgent: bool) {
        if !candidate_still_needed(&quad) {
            return;
        }
        if !self.quad_queued_keys.insert(quad.run_key().to_owned()) {
            return;
        }
        if self.quad_urgent.len() >= 1_024 {
            if !urgent {
                return;
            }
            self.quad_urgent.pop_back();
        }
        if urgent {
            self.quad_urgent.push_front(quad);
        } else {
            self.quad_urgent.push_back(quad);
        }
    }

    fn activate(&mut self, p: &Arc<Pending>) -> Vec<Arc<Pending>> {
        let Some(group) = family(p).and_then(|key| self.families.remove(key)) else {
            return Vec::new();
        };
        let mut quad_bases = Vec::new();
        let check_manifest = super::super::blobs::cache_root().is_some();
        for q in group {
            if !Arc::ptr_eq(&q, p) && candidate_still_needed(&q) {
                if self.next.len() >= 1_024 {
                    self.next.pop_front();
                }
                if check_manifest
                    && is_mesh_pipeline(&q)
                    && q.state.is_some()
                    && !super::super::ui_prune::should_skip_ui_quad_variant(&q.shaders)
                {
                    let qk = super::variant_key(q.run_key());
                    if manifest_knows_key(&qk) {
                        quad_bases.push(Arc::clone(&q));
                    }
                }
                self.next.push_back(q);
            }
        }
        quad_bases
    }

    fn is_empty(&self) -> bool {
        self.quad_urgent.is_empty()
            && self.next.is_empty()
            && self.mru_candidates.is_empty()
            && self.catalog_mesh.is_empty()
            && self.catalog_other.is_empty()
    }

    /// Pops the next predictive candidate in strict stutter-prevention priority order:
    /// 0. Proactive `quad` fade-mask variants of drawn base pipelines
    /// 1. Live shader-family siblings activated by first draws
    /// 2. `used.log` most-recently-drawn pipelines (mesh first, then graphics)
    /// 3. Remaining `Smart`-deferred mesh then graphics catalog entries
    fn pop_next(&mut self) -> Option<Arc<Pending>> {
        self.pop_next_with(candidate_warmable)
    }

    fn pop_next_with(
        &mut self,
        mut eligible: impl FnMut(&Pending) -> bool,
    ) -> Option<Arc<Pending>> {
        while let Some(q) = self.quad_urgent.pop_front() {
            if eligible(&q) {
                return Some(q);
            }
        }
        while let Some(live) = self.next.pop_back() {
            if eligible(&live) {
                return Some(live);
            }
        }
        if !self.mru_sorted {
            // Sort so `pop()` yields `used.log` mesh pipelines first (most-recently-drawn
            // first), then non-mesh graphics pipelines — open-world driving stutters are
            // overwhelmingly mesh PSOs (`50–220 ms` first-touch driver creations).
            self.mru_candidates
                .sort_unstable_by_key(|(rank, p)| (is_mesh_pipeline(p), std::cmp::Reverse(*rank)));
            self.mru_sorted = true;
        }
        while let Some((_, p)) = self.mru_candidates.pop() {
            if eligible(&p) {
                return Some(p);
            }
        }
        while let Some(m) = self.catalog_mesh.pop_front() {
            if eligible(&m) {
                return Some(m);
            }
        }
        while let Some(g) = self.catalog_other.pop_front() {
            if eligible(&g) {
                return Some(g);
            }
        }
        None
    }
}

fn policy_allows(tier: settings::PrewarmTier, retain_drawn: bool, keep_all: bool) -> bool {
    matches!(
        tier,
        settings::PrewarmTier::Smart | settings::PrewarmTier::Full
    ) && retain_drawn
        && !keep_all
}

fn enabled() -> bool {
    !settings::preload_run()
        && !crate::inquisitor_bridge::is_offline_prepare()
        && policy_allows(
            settings::prewarm_tier(),
            resident::drawn_retention(),
            resident::keep_all_graphics(),
        )
}

static HINTS: LazyLock<Mutex<Hints>> = LazyLock::new(Mutex::default);

/// Returns the number of background predictive builds currently active.
#[inline]
pub(super) fn active_count() -> u64 {
    SESSION.try_lock().map_or(0, |s| s.active)
}

/// Returns whether predictive background warming currently has candidates waiting.
#[inline]
pub(super) fn has_pending_work() -> bool {
    enabled() && !resident::paused() && HINTS.try_lock().is_ok_and(|hints| !hints.is_empty())
}

pub(super) fn remember(p: &Arc<Pending>) {
    if enabled()
        && p.variant_of.is_none()
        && !p.is_driver_warmed()
        && p.asked_in_frame().is_none()
        && p.place.load(Ordering::Relaxed) == lanes::IDLE
        && p.prepare_exclusion().is_none()
        && manifest_knows_key(p.run_key())
    {
        HINTS.lock().unwrap_or_else(|e| e.into_inner()).remember(p);
    }
}

/// Seeds a drawn mesh/graphics pipeline's `quad` fade-mask variant into Priority 0
/// during startup catalog ingestion (non-urgent back of Priority 0 queue) strictly
/// when a cached blob already exists in the warm manifest.
pub(super) fn seed_drawn_quad(quad: Arc<Pending>) {
    if enabled()
        && quad.variant_of.is_some()
        && !quad.is_driver_warmed()
        && quad.prepare_exclusion().is_none()
        && manifest_knows_key(quad.run_key())
    {
        HINTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_quad(quad, false);
    }
}

/// Proactively enqueues the `quad` fade-mask variant of a base mesh/graphics pipeline
/// the instant that base pipeline is first drawn (strictly when cached in the warm
/// manifest), so fading/dithering objects hit an already-warm `quad` PSO instead of
/// blocking mid-frame.
pub(super) fn enqueue_quad_for_drawn(base: &Arc<Pending>) {
    if !enabled()
        || base.is_compute()
        || !is_mesh_pipeline(base)
        || base.variant_of.is_some()
        || base.state.is_none()
        || super::super::ui_prune::should_skip_ui_quad_variant(&base.shaders)
    {
        return;
    }
    let qk = super::variant_key(base.run_key());
    if !manifest_knows_key(&qk) {
        return;
    }
    let quad = super::shared(Pending::quad_of(base));
    if quad.built.get().is_some() || quad.is_driver_warmed() || quad.prepare_exclusion().is_some() {
        return;
    }
    if let Ok(mut hints) = HINTS.try_lock() {
        hints.push_quad(quad, true);
    }
}

pub(super) fn activate(p: &Arc<Pending>) {
    // Optional hint: never wait on a compiler or the catalog reader in a draw, and
    // never nest `BY_KEY` inside `HINTS`.
    if !enabled() {
        return;
    }
    let quad_bases = match HINTS.try_lock() {
        Ok(mut hints) => hints.activate(p),
        Err(_) => return,
    };
    if quad_bases.is_empty() {
        return;
    }
    let quads: Vec<Arc<Pending>> = quad_bases
        .iter()
        .map(|base| super::shared(Pending::quad_of(base)))
        .collect();
    if let Ok(mut hints) = HINTS.try_lock() {
        for quad in quads {
            hints.push_quad(quad, false);
        }
    }
}

#[derive(Default)]
struct Session {
    stopped: bool,
    active: u64,
    spent: u64,
    settled: u64,
}

static SESSION: LazyLock<Mutex<Session>> = LazyLock::new(Mutex::default);
static FINISHED: Condvar = Condvar::new();

#[inline]
fn max_predictive_slots(workers: u64) -> u64 {
    // Keep strictly 1 low-priority background warmer active during live 3D gameplay so
    // cached-blob driver warming (~18 ms each = 50+ PSOs/sec) adds zero CPU contention
    // on 6C/8C rigs while leaving every other worker ready for demand compiles.
    if workers >= 2 { 1 } else { 0 }
}

impl Session {
    fn available(&self, workers: u64, outstanding_external: u64) -> bool {
        let slots = max_predictive_slots(workers);
        !self.stopped && slots > 0 && self.active < slots && outstanding_external == 0
    }
}

/// Called periodically from the progress thread (every `50 ms` while work is pending)
/// and immediately on predictive ticket completion. Never waits on the driver, never
/// competes with demand compiles, and keeps all OS sampling outside locks.
pub(super) fn tick() {
    if !progress::can_predict() {
        return;
    }
    static LOG_POLICY: std::sync::Once = std::sync::Once::new();
    LOG_POLICY.call_once(|| {
        let workers = TALLY.threads.load(Ordering::Relaxed);
        tracing::info!(
            enabled = enabled(),
            tier = settings::prewarm_tier().as_str(),
            retain_drawn = resident::drawn_retention(),
            keep_all = resident::keep_all_graphics(),
            workers,
            predictive_slots = max_predictive_slots(workers),
            "pipelines: post-render predictive policy"
        );
    });
    if !enabled() || resident::paused() {
        return;
    }
    let active_pred = SESSION.lock().unwrap_or_else(|e| e.into_inner()).active;
    let external_waiting = super::waiting().saturating_sub(active_pred);
    if external_waiting != 0 {
        return;
    }
    let now_ms = monotonic_ms();
    let snap = crate::stall_prof::last_frame_snapshot();
    let last_create = LAST_TITLE_CREATE_MS.load(Ordering::Relaxed);
    let title_creating = last_create != 0 && now_ms.saturating_sub(last_create) < YIELD_DURATION_MS;
    let external_builds = super::builds_running().saturating_sub(active_pred);
    let yielding = {
        let mut guard = YIELD_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        guard.note_activity(
            now_ms,
            snap.frame_ms,
            snap.frame_seq,
            title_creating,
            external_builds,
        );
        guard.is_yielding(now_ms)
    };
    if yielding {
        return;
    }
    if HINTS.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
        return;
    }
    let Some(memory) = Headroom::read() else {
        return;
    };
    let before = crate::host::commit_bytes();
    if before == 0 {
        return;
    }
    let live_lru_bytes = resident::lru_resident_bytes();
    if !memory.allows(live_lru_bytes) && !memory.allows_driver_warm() {
        return;
    }

    let workers = TALLY.threads.load(Ordering::Relaxed);
    let slots = max_predictive_slots(workers);
    for _ in 0..slots {
        let can_admit = {
            let session = SESSION.lock().unwrap_or_else(|e| e.into_inner());
            let ext_wait = super::waiting().saturating_sub(session.active);
            session.available(workers, ext_wait)
        };
        if !can_admit {
            break;
        }
        let next = HINTS.lock().unwrap_or_else(|e| e.into_inner()).pop_next();
        let Some(p) = next else {
            break;
        };
        let mut session = SESSION.lock().unwrap_or_else(|e| e.into_inner());
        let ext_wait = super::waiting().saturating_sub(session.active);
        if !session.available(workers, ext_wait) {
            break;
        }
        if lanes::predict(&p, before, session.active) {
            session.active += 1;
            drop(session);
            tracing::debug!(
                pipeline = p.run_key(),
                kind = p.prepare_kind(),
                commit_spare_mib = memory.commit >> 20,
                ram_free_mib = memory.free >> 20,
                vram_spare_mib = memory.budget.saturating_sub(memory.usage) >> 20,
                lru_mib = live_lru_bytes >> 20,
                "pipelines: predictive admission"
            );
        } else {
            drop(session);
        }
    }
}

pub(super) struct Ticket {
    start: std::num::NonZeroU64,
    pub(super) code: u64,
}

impl Ticket {
    pub(super) fn claim(p: &Pending) -> Option<Self> {
        // Ordinary builds and duplicate claimants must never construct this
        // guard. Even dropping an unused temporary settles the active slot.
        let start = std::num::NonZeroU64::new(p.prediction.swap(0, Ordering::Relaxed))?;
        Some(Self { start, code: 0 })
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let cost = charge(self.start.get(), crate::host::commit_bytes(), self.code);
        let mut session = SESSION.lock().unwrap_or_else(|e| e.into_inner());
        session.spent = session.spent.saturating_add(cost);
        session.active = session.active.saturating_sub(1);
        session.settled += 1;
        let (spent, settled) = (session.spent, session.settled);
        drop(session);
        FINISHED.notify_all();
        // Default logging stops at INFO. Report the first and powers of two
        // so a hand test shows progress without logging every prediction.
        if settled.is_power_of_two() {
            let (lru_len, lru_bytes, lru_hits, lru_evicts) = resident::lru_stats();
            tracing::info!(
                settled,
                spent_bytes = spent,
                last_charge_bytes = cost,
                lru_len,
                lru_mib = lru_bytes >> 20,
                lru_promotions = lru_hits,
                lru_evictions = lru_evicts,
                "pipelines: predictive accounting"
            );
        }
        tracing::debug!(
            cost,
            spent,
            code_bytes = self.code,
            "pipelines: predictive build settled"
        );
    }
}

/// Waits up to `timeout` for the active predictive worker slot to finish settling a
/// pipeline, eliminating dead-time polling latency between consecutive cached-blob warms.
pub(super) fn wait_for_tick(timeout: Duration) {
    let session = SESSION.lock().unwrap_or_else(|e| e.into_inner());
    let start_settled = session.settled;
    if session.active == 0 {
        drop(session);
        std::thread::sleep(timeout);
        return;
    }
    let _ = FINISHED.wait_timeout_while(session, timeout, |s| {
        s.active > 0 && s.settled == start_settled && !s.stopped
    });
}

pub(in crate::pipeline) fn shutdown() {
    let mut session = SESSION.lock().unwrap_or_else(|e| e.into_inner());
    session.stopped = true;
    let (session, _) = FINISHED
        .wait_timeout_while(session, Duration::from_secs(2), |s| s.active > 0)
        .unwrap_or_else(|e| e.into_inner());
    let (active, settled, spent) = (session.active, session.settled, session.spent);
    drop(session);
    let (lru_len, lru_bytes, lru_hits, lru_evicts) = resident::lru_stats();
    tracing::info!(
        active,
        settled,
        spent_bytes = spent,
        lru_len,
        lru_mib = lru_bytes >> 20,
        lru_promotions = lru_hits,
        lru_evictions = lru_evicts,
        "pipelines: predictive shutdown"
    );
    if active > 0 {
        tracing::warn!(
            "pipelines: predictive build still outstanding at shutdown; cannot cancel driver work"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::one_shader;
    use super::*;

    fn rig(gib: u64) -> Headroom {
        Headroom {
            ram: gib << 30,
            free: 6 << 30,
            commit: 8 << 30,
            budget: gib << 30,
            usage: (gib - 4) << 30,
        }
    }

    static TEST_SESSION_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn ordinary_and_duplicate_claims_cannot_settle_another_workers_prediction() {
        let _guard = TEST_SESSION_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let predicted = one_shader("mesh", "predicted", 1);
        let ordinary = one_shader("compute", "unrelated", 1);
        predicted.prediction.store(u64::MAX, Ordering::Relaxed);
        let previous = std::mem::replace(
            &mut *SESSION.lock().unwrap(),
            Session {
                active: 1,
                spent: 3 << 20,
                ..Session::default()
            },
        );
        let mut owner = Ticket::claim(&predicted).unwrap();
        owner.code = 2 << 20;
        let (ordinary_missed, duplicate_missed) = std::thread::scope(|scope| {
            let other = scope.spawn(|| Ticket::claim(&ordinary).is_none());
            let same = scope.spawn(|| Ticket::claim(&predicted).is_none());
            (other.join().unwrap(), same.join().unwrap())
        });
        let snapshot = || {
            let s = SESSION.lock().unwrap();
            (s.active, s.spent, s.available(2, 0), s.settled)
        };
        let during = snapshot();
        drop(owner);
        let after = snapshot();
        let idle_missed = Ticket::claim(&ordinary).is_none();
        let idle = snapshot();
        *SESSION.lock().unwrap() = previous;

        assert!(ordinary_missed && duplicate_missed && idle_missed);
        assert_eq!(
            during,
            (1, 3 << 20, false, 0),
            "only the owner can release or charge"
        );
        assert_eq!(after, (0, 5 << 20, true, 1), "charge exactly once");
        assert_eq!(idle, after, "normal traffic cannot consume idle budget");
    }

    #[test]
    fn idle_slot_reserves_capacity_and_stops_cleanly() {
        let mut session = Session::default();
        assert!(session.available(2, 0));
        assert!(!session.available(1, 0));
        assert!(!session.available(8, 1));
        session.active = 1;
        assert!(!session.available(2, 0));
        assert!(
            !session.available(8, 0),
            "single predictive slot avoids CPU contention on 6C/8C rigs"
        );
        session.stopped = true;
        session.active = 0;
        assert!(!session.available(8, 0));
    }

    #[test]
    fn predictions_require_all_three_reserves_on_small_and_large_rigs() {
        for gib in [8, 12, 16, 24, 32] {
            let ok = rig(gib);
            assert!(ok.allows(0));
            assert!(
                !Headroom {
                    free: 1 << 30,
                    ..ok
                }
                .allows(0),
                "low physical RAM"
            );
            assert!(
                !Headroom {
                    commit: 1 << 30,
                    ..ok
                }
                .allows(0),
                "low commit"
            );
            assert!(
                !Headroom {
                    usage: (gib << 30) - (128 << 20),
                    ..ok
                }
                .allows(0)
            );
            assert!(!Headroom { budget: 0, ..ok }.allows(0));
            assert!(!Headroom { ram: 0, ..ok }.allows(0));
            assert!(!ok.allows(u64::MAX));
        }
        assert!(!rig(8).allows(140 << 20));
        assert!(rig(32).allows(140 << 20));
    }

    #[test]
    fn smart_defaults_leave_deferred_mesh_states_eligible_for_prediction() {
        use settings::PrewarmTier;
        let tier = settings::effective_prewarm_tier(
            PrewarmTier::parse(None),
            settings::preload_wanted(None),
        );
        let drawn = settings::drawn_retention_wanted(None);
        assert!(!settings::should_prewarm_listed(
            tier, false, false, false, false
        ));
        assert!(policy_allows(tier, drawn, false));
        assert!(!policy_allows(tier, false, false));
        assert!(!policy_allows(tier, drawn, true));
        assert!(!policy_allows(PrewarmTier::Fast, drawn, false));
        assert!(!policy_allows(PrewarmTier::Off, drawn, false));
    }

    #[test]
    fn first_use_selects_related_graphics_only_and_boundedly() {
        let mut hints = Hints::default();
        let mesh = one_shader("mesh", "first", 1);
        let sibling = Arc::new(Pending::from_description(
            mesh.shaders.clone(),
            None,
            "another state",
        ));
        let unrelated = one_shader("vertex", "other", 3);
        hints.remember(&mesh);
        hints.remember(&sibling);
        hints.remember(&unrelated);
        hints.activate(&mesh);
        assert!(Arc::ptr_eq(&hints.next.pop_front().unwrap(), &sibling));
        assert!(hints.next.is_empty());
        for i in 0..1000 {
            hints.remember(&Arc::new(Pending::from_description(
                unrelated.shaders.clone(),
                None,
                &format!("state{i}"),
            )));
        }
        hints.activate(&unrelated);
        assert!((1..=64).contains(&hints.next.len()));
    }

    #[test]
    fn adaptive_yield_allows_ps5_pro_frames_and_yields_on_real_spikes() {
        let mut g = YieldGuard::default();
        // Steady 18–24 ms PS5 Pro / High / Ultra frames MUST NOT starve predictive warming.
        for (seq, ms) in [(1, 18.5), (2, 20.2), (3, 22.8), (4, 19.4), (5, 24.0)] {
            g.note_activity(seq * 20, ms, seq, false, 0);
            assert!(
                !g.is_yielding(seq * 20),
                "steady {ms} ms frame must not disable background warming"
            );
        }

        // Genuine >36 ms frame spike triggers a bounded 250 ms yield window.
        g.note_activity(1_000, 48.0, 6, false, 0);
        assert!(g.is_yielding(1_000));
        assert!(g.is_yielding(1_249));
        // Same stale frame_seq does NOT extend the yield after 250 ms elapses.
        g.note_activity(1_250, 48.0, 6, false, 0);
        assert!(!g.is_yielding(1_250));

        // Active title PSO create triggers a 250 ms yield window.
        g.note_activity(2_000, 18.0, 7, true, 0);
        assert!(g.is_yielding(2_200));
        assert!(!g.is_yielding(2_250));

        // Active external compile worker running yields for 250 ms.
        g.note_activity(4_000, 18.0, 8, false, 1);
        assert!(g.is_yielding(4_249));
        assert!(!g.is_yielding(4_250));
    }

    #[test]
    fn hints_priority_order_serves_quad_then_family_then_mru_then_catalog_mesh() {
        let mut hints = Hints::default();
        let catalog_vs = one_shader("vertex", "cat_vs", 1);
        let catalog_ms = one_shader("mesh", "cat_ms", 1);
        let mru_old = one_shader("mesh", "mru_old", 1);
        let mru_new = one_shader("mesh", "mru_new", 1);
        let fam_base = one_shader("mesh", "fam", 1);
        let fam_sib = Arc::new(Pending::from_description(
            fam_base.shaders.clone(),
            None,
            "fam_sib",
        ));
        let quad = Arc::new(Pending::quad_of(&fam_base));

        hints.remember_with_rank(&catalog_vs, None);
        hints.remember_with_rank(&catalog_ms, None);
        hints.remember_with_rank(&mru_old, Some(10));
        hints.remember_with_rank(&mru_new, Some(0));
        hints.remember_with_rank(&fam_base, None);
        hints.remember_with_rank(&fam_sib, None);
        hints.activate(&fam_base);
        hints.push_quad(Arc::clone(&quad), true);

        // Priority 0: urgent quad variant
        assert!(Arc::ptr_eq(
            &hints.pop_next_with(candidate_still_needed).unwrap(),
            &quad
        ));
        // Priority 1: live family sibling
        assert!(Arc::ptr_eq(
            &hints.pop_next_with(candidate_still_needed).unwrap(),
            &fam_sib
        ));
        // Priority 2: used.log MRU newest -> oldest (mesh first)
        assert!(Arc::ptr_eq(
            &hints.pop_next_with(candidate_still_needed).unwrap(),
            &mru_new
        ));
        assert!(Arc::ptr_eq(
            &hints.pop_next_with(candidate_still_needed).unwrap(),
            &mru_old
        ));
        // Priority 3: catalog mesh ahead of non-mesh vertex pipelines
        let next1 = hints.pop_next_with(candidate_still_needed).unwrap();
        assert!(Arc::ptr_eq(&next1, &catalog_ms));
    }

    #[test]
    fn wait_for_tick_wakes_immediately_when_predictive_ticket_settles() {
        let _guard = TEST_SESSION_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let predicted = one_shader("mesh", "wake_tick", 1);
        predicted.prediction.store(1, Ordering::Relaxed);
        let previous = std::mem::replace(
            &mut *SESSION.lock().unwrap(),
            Session {
                active: 1,
                ..Session::default()
            },
        );
        let ticket = Ticket::claim(&predicted).unwrap();
        let started = Instant::now();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                std::thread::sleep(Duration::from_millis(15));
                drop(ticket);
            });
            wait_for_tick(Duration::from_secs(2));
        });
        let elapsed = started.elapsed();
        *SESSION.lock().unwrap() = previous;
        assert!(
            elapsed < Duration::from_millis(500),
            "wait_for_tick should wake on ticket drop instead of sleeping full timeout ({elapsed:?})"
        );
    }
}
