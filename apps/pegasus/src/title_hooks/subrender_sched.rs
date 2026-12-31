//! Deadlock-free Longest-Processing-Time-First (LPT) Subrender Phase Scheduler
//! (`PEGASUS_LPT_DISPATCH=1` default ON, `=0` kill-switch).
//!
//! ## Root Cause (`game_scarlett_master.exe` `0x1443c38a0` / `0x1443c4140`)
//! `rage-render-main` pushes all parallel drawlists of a `DL_BEGIN_DRAW..DL_END_DRAW`
//! batch (~50–84 phases) into the 128-entry worker ring (`0x149c3ba30`) in ~90 µs,
//! while `DL_END_DRAW` (`0x1443c3d3b..0x1443c3d75`) drains the parallel slot table
//! (`0x149c3be60[0..r12]`) in strict original submission order. Under stock FIFO
//! worker popping, heavy late phases (`phase_78` BVH #44 = 12–13 ms, `lighting` #77
//! = 10–11 ms, `scene, water` #78 = 8–9 ms) wait 3–8.5 ms in the ring behind short
//! early phases, inflating the 8-worker recording makespan by 5–7 ms/frame.
//!
//! ## Zero-GPU-Order-Change, Deadlock-Free Design
//! - **GPU submission order is 100% untouched:** `DL_END_DRAW` still drains slot
//!   table `0x149c3be60[0..r12]` sequentially.
//! - **Worker 0 = strict FIFO Head-of-Line Sweeper (`tls[+0x1294] == 0`):** Always
//!   pops the minimum slot address among live non-null items in the ring. By strong
//!   induction on the lowest unfinished slot `m`, Worker 0 can never hold a slot
//!   `j > m` while `m` remains unpopped in the ring, guaranteeing `DL_END_DRAW`
//!   reaches `m`, sets bit 25 (`0x0200_0000`) on `slot[m].budget_word`, and returns
//!   budget/borrow-pool chunks (`0x144deb5a0`) to wake any throttled LPT workers.
//! - **Workers `1..W-1` = Adaptive EWMA LPT Pickers:** Briefly wait (bounded <= 250 µs
//!   and released immediately when `ring_count >= 96` or `sentinel_lock` fires) for
//!   `rage-render-main` to finish pushing the batch (~90 µs), then pop the non-null
//!   slot with the highest live EWMA duration for its `type_id` (tie-breaking by
//!   minimum slot address and never popping `NULL` sentinels while real work remains).
//! - **Atomic byte-verified installation:** All four 5-byte `call rel32` sites are
//!   verified against expected retail bytes before any patch is written; any mismatch
//!   leaves the image untouched and falls back cleanly to stock FIFO.
//! - **Unlock-before-wake (`0x043C_461C -> 0x04DE_B5A0`):** Disassembly of `exec_slot`
//!   (`0x1443C4370`) and `budget_redistribute` (`0x144DEB5A0`) verified that retail RAGE
//!   acquires `budget_mutex` (`0x149C3D7B0` at `0x144DEB5B1`), wakes sleeping workers via
//!   `0x144DEB640 -> wake_worker (0x140019CE0)` while STILL holding `budget_mutex`, and
//!   only unlocks `0x149C3D7B0` at `0x144DEB63B` (`jmp 0x144D9DAB0`). Wrapping the
//!   `0x043C_461C` call site buffers semaphore wakes into a zero-alloc TLS queue inside
//!   `hook_wake_worker_atomic` and releases them strictly AFTER `budget_redistribute`
//!   unlocks `budget_mutex`, eliminating immediate wake-and-reblock thundering herds.
//!   (RAGE's ring push sites `0x1443C3B96`/`0x1443C3CC8` already unlock `ring_mutex`
//!   `0x149C3BE30` before `sem_post`.)
//! - **Byte-verified `lighting` (`type_id = 1`) split audit (`0x1415B4AA0 -> 0x1415B4AB0`):**
//!   Disassembly of `0x1415B4AA0..0x1415B5160` confirmed `lighting` is a stateful
//!   sequential deferred-lighting pipeline executing sub-stages `0x3E..0x46+` (`0x140369A50`)
//!   against a single TLS drawlist context (`tls[+0x12A8]`), interleaved with explicit GPU
//!   resource barriers (`0x144DBCE00` mutating `ctx+0x121A4 = 1`), RT rebinds (`0x144FA7AB0`,
//!   `0x1452D22E0`), shared globals (`0x148D422D8`, `0x1450CCAF0`), `tls[+0x973]`, and
//!   cross-stage register flags (`r14b`, `sil`, `dil`, `bpl` at `0x1415B4E75..0x1415B4ECC`).
//!   Because mid-function splitting across threads would corrupt TLS/RT/barrier ordering,
//!   Operation Crown keeps `lighting` atomic and maximizes parallel throughput via
//!   unlock-before-wake + LPT + lock-free GPU/CPU paths.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use pegasus_game::subrender::SubrenderSchedSpec;

use crate::title_mem::{TitleImage, rel32_call_target, title_tls_block, verify_call_site};

/// Maximum tracked RAGE drawlist `type_id` entries in the lock-free EWMA table.
const MAX_PHASE_TYPES: usize = 256;
/// High bit marking an EWMA entry as live-measured rather than a Frame-1 prior seed.
const MEASURED_BIT: u64 = 1u64 << 63;
/// Mask for the microsecond duration stored in the lower 63 bits of each EWMA word.
const DURATION_MASK: u64 = !MEASURED_BIT;
/// Safety ceiling on ring fill during the batch-push hold window so `rage-render-main`
/// can never stall waiting for ring space (ring capacity is 128).
const BATCH_HOLD_MAX_COUNT: u32 = 96;
/// Hard upper bound (in microseconds) an LPT worker will spin waiting for the ~90 µs
/// batch-push loop to reach `DL_END_DRAW` sentinel push.
const BATCH_HOLD_TIMEOUT_US: u64 = 250;
/// Lookahead window (µs) when comparing `batch_elapsed_us` against a phase's learned
/// visibility `ready_at` offset so critical phases launch right as visibility finishes.
const READY_AT_LOOKAHEAD_US: u64 = 250;
/// Maximum tracked `ready_at` offset (µs) from batch start (guards against pause/stall outliers).
const MAX_READY_AT_US: u64 = 12_000;
/// Minimum stall gap (`elapsed - min_active`, µs) indicating a phase waited on visibility.
const READY_WAIT_DETECT_US: u64 = 500;
/// Maximum single-frame EWMA sample (µs) for first-sample seeding so transient stalls
/// cannot inflate a short phase ahead of `lighting` / `phase_78`.
const MAX_EWMA_SAMPLE_US: u64 = 20_000;
/// Maximum valid execution sample (µs) fed into both `PHASE_EWMA` (once measured) and the
/// `ready_at` visibility model; outliers above 35 ms indicate external CPU/streaming/GPU
/// stalls rather than intrinsic recording cost and must not poison future scheduling.
const MAX_READINESS_SAMPLE_US: u64 = 35_000;
/// Retail `type_id` for the critical-path `lighting` subrender phase.
const LIGHTING_PHASE_TYPE_ID: u32 = 1;
/// Retail `type_id` for `phase_78` (`DL_BUILD_BVH` / RT TLAS+BLAS build phase).
/// Promoted to head-of-line on Frame 1 (and whenever immediately ready) so RT-build
/// starts at `t = 0 ms` without waiting for EWMA warmup or trailing batch slots.
const RT_BUILD_PHASE_TYPE_ID: u32 = 78;
/// EWMA duration threshold (µs) used when opt-in cooperative priority boost is enabled.
const CRITICAL_PHASE_BOOST_US: u64 = 8_000;
/// Retail RAGE subrender drawlist `type_id` range (`0x0C..=0x0F`, sitting immediately after
/// `0x0B "scene, water"` up through `0x0F "scene, post effects"` in `0x14355B800`).
/// These late scene-sink phases depend on upstream scene/lighting/water producers and
/// chunk budgets; LPT must never promote them ahead of earlier slots at `t = 0 ms`.
const LATE_SINK_TYPE_ID_LO: u32 = 0x0C;
const LATE_SINK_TYPE_ID_HI: u32 = 0x0F;
/// Maximum worker semaphore entries addressed by the 4-bit tag `[31:28]` in `slot->budget_word`
/// (`1..=15` -> semaphore index `0..=14`).
const MAX_WAKE_WORKER_TAG: usize = 15;

/// Returns `true` for late scene-sink phases (`0x0C..=0x0F`) that must stay in FIFO tail
/// order rather than being promoted to the front of the parallel worker ring at `t = 0 ms`.
#[inline]
pub(crate) const fn is_late_sink_phase(type_id: u32) -> bool {
    type_id >= LATE_SINK_TYPE_ID_LO && type_id <= LATE_SINK_TYPE_ID_HI
}

/// Atomically clears the 4-bit sleeping-worker tag (`[31:28]`) in `slot->budget_word`
/// without clobbering concurrent `lock xadd 0x0200_0000` (`DL_END_DRAW` bit 25 at
/// `0x1455ACF16`) or `lock cmpxchg` chunk-budget updates (`0x144DEB6BF`), returning the
/// 0-based worker semaphore index to wake (`None` if another thread already claimed it).
#[inline]
pub(crate) fn wake_worker_extract_index(budget_word: &AtomicU32) -> Option<usize> {
    let prev = budget_word.fetch_and(0x0FFF_FFFF, Ordering::AcqRel);
    let tag = (prev >> 28) as usize;
    if (1..=MAX_WAKE_WORKER_TAG).contains(&tag) {
        Some(tag - 1)
    } else {
        None
    }
}

/// Frame-1 initial priority priors (microseconds) derived from live Scene B + PS5 Pro
/// traces so heavy late phases are promoted on the very first frame before live EWMA
/// samples overwrite each `type_id` with exact scene-specific measurements.
const INITIAL_PHASE_PRIORS_US: &[(usize, u64)] = &[
    (78, 12_000), // phase_78 (DL_BUILD_BVH)
    (1, 10_500),  // lighting
    (69, 8_500),  // g-buffer depth
    (11, 8_000),  // scene, water
    (76, 7_500),  // cascade shadows 2
    (70, 7_000),  // g-buffer trees
    (25, 6_500),  // g-buffer batch
    (65, 5_500),  // paraboloid shadows
    (24, 3_500),  // g-buffer misc
    (74, 2_500),  // shadow/visibility pass
    (79, 2_000),  // secondary RT/scene pass
    (17, 2_000),  // early scene pass
];

struct LiveSched {
    ring_entries: usize,
    ring_read_idx: usize,
    ring_count: usize,
    slot_table_lo: usize,
    slot_table_hi: usize,
    ring_capacity: usize,
    slot_stride: usize,
    slot_type_id_offset: usize,
    tls_worker_index_offset: usize,
    borrow_pool_addr: Option<usize>,
    borrow_low_watermark: u32,
    rank_window_slots: usize,
    orig_slot_init: usize,
    orig_ring_lock: usize,
    orig_exec_slot: usize,
}

struct LiveWakeWorker {
    worker_sem_table: usize,
    release_sem_fn: usize,
}

/// Retail RVA of `mov ecx, dword ptr [rip + 0x9C38DF9]` loading `g_borrow_pool` (`0x149C3D7EC`).
const BORROW_LOAD_RVA: usize = 0x0000_49ED;
const BORROW_LOAD_BYTES: [u8; 6] = [0x8B, 0x0D, 0xF9, 0x8D, 0xC3, 0x09];
/// Retail RVA of `mov dword ptr [rip + 0x946C24C], ecx` storing `g_borrow_pool` (`0x149C3D7EC`).
const BORROW_STORE_RVA: usize = 0x007D_159A;
const BORROW_STORE_BYTES: [u8; 6] = [0x89, 0x0D, 0x4C, 0xC2, 0x46, 0x09];
/// Verified RVA of the global transient chunk borrow pool (`0x149C3D7EC`).
const BORROW_POOL_RVA: usize = 0x09C3_D7EC;
/// Retail RVA of `cmp rax, imm8` checking the rank-budget window inside `budget_redistribute`
/// (`0x144DEB657`: `48 83 F8 <max_rank>`, stock `0x04`, worker-scaled `0x0B`).
const RANK_BOUND_CHECK_RVA: usize = 0x04DE_B657;
const RANK_BOUND_PREFIX: [u8; 3] = [0x48, 0x83, 0xF8];

/// Computes the borrow-pool low-watermark (`max(4, workers / 2)`): when available
/// borrow chunks drop to or below this threshold, non-sweeper LPT workers switch to
/// Co-Sweeper mode to drain head-of-line slots before starving on `WaitForSingleObject`.
#[inline]
#[must_use]
pub(crate) const fn borrow_low_watermark(worker_count: usize) -> u32 {
    let half = worker_count / 2;
    if half > 4 { half as u32 } else { 4 }
}

/// Byte-verifies `0x1400049ED` (`mov ecx, [rip + disp32]`) and `0x1407D159A`
/// (`mov [rip + disp32], ecx`) against exact retail bytes and confirms both RIP-relative
/// operands resolve to `image_base + 0x09C3_D7EC`.
fn verify_and_resolve_borrow_pool<'a>(
    image_base: usize,
    mut read_site: impl FnMut(usize, usize) -> Option<&'a [u8]>,
) -> Option<usize> {
    let load_bytes = read_site(BORROW_LOAD_RVA, BORROW_LOAD_BYTES.len())?;
    let store_bytes = read_site(BORROW_STORE_RVA, BORROW_STORE_BYTES.len())?;
    if load_bytes != BORROW_LOAD_BYTES || store_bytes != BORROW_STORE_BYTES {
        return None;
    }
    let load_disp =
        i32::from_le_bytes([load_bytes[2], load_bytes[3], load_bytes[4], load_bytes[5]]) as isize;
    let store_disp = i32::from_le_bytes([
        store_bytes[2],
        store_bytes[3],
        store_bytes[4],
        store_bytes[5],
    ]) as isize;
    let from_load = (image_base + BORROW_LOAD_RVA + 6).wrapping_add_signed(load_disp);
    let from_store = (image_base + BORROW_STORE_RVA + 6).wrapping_add_signed(store_disp);
    let expected = image_base + BORROW_POOL_RVA;
    (from_load == expected && from_store == expected).then_some(expected)
}

/// Reads the live `cmp rax, imm8` rank-window upper bound at `0x04DE_B657` (`budget_redistribute`)
/// and intersects it with `active_workers` (because `0x1407D1550` populates `ranks[0..active_workers]`).
fn verify_live_rank_window<'a>(
    active_workers: usize,
    mut read_site: impl FnMut(usize, usize) -> Option<&'a [u8]>,
) -> Option<usize> {
    let bytes = read_site(RANK_BOUND_CHECK_RVA, 4)?;
    if bytes[..3] != RANK_BOUND_PREFIX {
        return None;
    }
    let max_rank = usize::from(bytes[3]);
    let patched_slots = max_rank.saturating_add(1);
    Some(active_workers.max(1).min(patched_slots))
}

/// Retail RVA of `call budget_redistribute` inside `exec_slot` (`0x1443C4370`).
const BUDGET_REDISTRIBUTE_CALL_RVA: usize = 0x043C_461C;
/// Expected retail 5-byte `call rel32` encoding (`call 0x144DEB5A0`).
const BUDGET_REDISTRIBUTE_CALL_BYTES: [u8; 5] = [0xE8, 0x7F, 0x6F, 0xA2, 0x00];
/// Expected retail 7-byte prologue of `budget_redistribute` (`0x144DEB5A0`).
const BUDGET_REDISTRIBUTE_TARGET_RVA: usize = 0x04DE_B5A0;
const BUDGET_REDISTRIBUTE_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30];
/// Expected retail `wake_worker` RVA gating the verified build for unlock-before-wake.
const RETAIL_WAKE_WORKER_RVA: usize = 0x0001_9CE0;
/// Capacity of the zero-alloc TLS deferred-wake queue (`MAX_WAKE_WORKER_TAG = 15`).
const DEFERRED_WAKE_CAP: usize = 16;

struct DeferredWakes {
    depth: u32,
    len: usize,
    sems: [usize; DEFERRED_WAKE_CAP],
}

impl DeferredWakes {
    const fn new() -> Self {
        Self {
            depth: 0,
            len: 0,
            sems: [0; DEFERRED_WAKE_CAP],
        }
    }
}

thread_local! {
    static DEFERRED_WAKES: RefCell<DeferredWakes> = const { RefCell::new(DeferredWakes::new()) };
}

/// Buffers `sem` when currently inside a `DeferredWakeGuard` (i.e. while RAGE holds
/// `budget_mutex`), returning `true` if deferred for post-unlock release or `false`
/// if the caller should release `sem` immediately.
#[inline]
fn defer_wake_if_active(sem: usize) -> bool {
    DEFERRED_WAKES.with_borrow_mut(|buf| {
        if buf.depth == 0 || buf.len >= DEFERRED_WAKE_CAP {
            return false;
        }
        buf.sems[buf.len] = sem;
        buf.len += 1;
        true
    })
}

/// Unwind-safe RAII scope that defers semaphore wakes issued inside a locked critical
/// section (`budget_redistribute`) and flushes them strictly after the lock is dropped.
struct DeferredWakeGuard<F: FnMut(usize)> {
    flush_fn: F,
}

impl<F: FnMut(usize)> DeferredWakeGuard<F> {
    #[inline]
    fn enter(flush_fn: F) -> Self {
        DEFERRED_WAKES.with_borrow_mut(|buf| {
            buf.depth = buf.depth.saturating_add(1);
        });
        Self { flush_fn }
    }
}

impl<F: FnMut(usize)> Drop for DeferredWakeGuard<F> {
    #[inline]
    fn drop(&mut self) {
        let mut to_flush = [0usize; DEFERRED_WAKE_CAP];
        let count = DEFERRED_WAKES.with_borrow_mut(|buf| {
            buf.depth = buf.depth.saturating_sub(1);
            if buf.depth != 0 || buf.len == 0 {
                return 0;
            }
            let n = buf.len;
            to_flush[..n].copy_from_slice(&buf.sems[..n]);
            buf.len = 0;
            n
        });
        if count > 0 {
            STAT_UNLOCK_BEFORE_WAKE.fetch_add(count as u64, Ordering::Relaxed);
            for &sem in &to_flush[..count] {
                (self.flush_fn)(sem);
            }
        }
    }
}

static SCHED: OnceLock<LiveSched> = OnceLock::new();
static WAKE_WORKER: OnceLock<LiveWakeWorker> = OnceLock::new();
static BUDGET_REDISTRIBUTE_ORIG: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_SUBRENDER_WORKERS: AtomicU32 = AtomicU32::new(0);
static CLOCK_EPOCH: OnceLock<Instant> = OnceLock::new();
static BATCH_PUSHING: AtomicBool = AtomicBool::new(false);
static BATCH_START_NS: AtomicU64 = AtomicU64::new(0);
/// Slot index of `phase_78` (`RT_BUILD_PHASE_TYPE_ID`) in the current batch (`u32::MAX` = not seen yet).
static RT_BUILD_SLOT_IDX: AtomicU32 = AtomicU32::new(u32::MAX);
/// Flips `true` as soon as `rage-render-main` advances past `RT_BUILD_SLOT_IDX`, proving
/// `phase_78` has already been pushed into the worker ring.
static RT_BUILD_IN_RING: AtomicBool = AtomicBool::new(false);
/// Ensures strictly ONE non-sweeper worker breaks out of the `BATCH_PUSHING` hold early
/// to start `phase_78` immediately while remaining workers wait ~40 µs for `lighting`/`water`.
static RT_BUILD_EARLY_CLAIMED: AtomicBool = AtomicBool::new(false);

/// Number of subrender workers currently executing drawlist phases inside `exec_slot`.
/// Queried lock-free by `cpu_turbo` for phase-aware `SysDependency` spin budgeting.
#[inline]
pub(crate) fn active_subrender_workers() -> u32 {
    ACTIVE_SUBRENDER_WORKERS.load(Ordering::Acquire)
}

struct ActiveWorkerGuard;

impl ActiveWorkerGuard {
    #[inline]
    fn enter() -> Self {
        ACTIVE_SUBRENDER_WORKERS.fetch_add(1, Ordering::Release);
        Self
    }
}

impl Drop for ActiveWorkerGuard {
    #[inline]
    fn drop(&mut self) {
        ACTIVE_SUBRENDER_WORKERS.fetch_sub(1, Ordering::Release);
    }
}

/// Per-`type_id` EWMA duration in microseconds (bit 63 = live measured).
static PHASE_EWMA: [AtomicU64; MAX_PHASE_TYPES] = [const { AtomicU64::new(0) }; MAX_PHASE_TYPES];
/// Per-`type_id` decaying minimum unblocked active duration (µs) used to infer visibility
/// readiness offset (`ready_at`) cleanly without dereferencing opaque node fields.
static PHASE_MIN_ACTIVE: [AtomicU64; MAX_PHASE_TYPES] =
    [const { AtomicU64::new(0) }; MAX_PHASE_TYPES];
/// Per-`type_id` learned visibility readiness offset (`ready_at`, µs since `BATCH_START_NS`).
static PHASE_READY_AT: [AtomicU64; MAX_PHASE_TYPES] =
    [const { AtomicU64::new(0) }; MAX_PHASE_TYPES];

/// Lock-free telemetry counters for diagnostics and A/B verification.
static STAT_SWEEPER_POPS: AtomicU64 = AtomicU64::new(0);
static STAT_LPT_POPS: AtomicU64 = AtomicU64::new(0);
static STAT_REORDERED_POPS: AtomicU64 = AtomicU64::new(0);
static STAT_BORROW_CO_SWEEPS: AtomicU64 = AtomicU64::new(0);
static STAT_READY_DEFERRED: AtomicU64 = AtomicU64::new(0);
static STAT_PRIORITY_BOOSTS: AtomicU64 = AtomicU64::new(0);
static STAT_BATCH_WAITS: AtomicU64 = AtomicU64::new(0);
static STAT_BATCH_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
static STAT_UNLOCK_BEFORE_WAKE: AtomicU64 = AtomicU64::new(0);
static STAT_RT_BUILD_HOL_PROMOTIONS: AtomicU64 = AtomicU64::new(0);
static STAT_RT_BUILD_EARLY_RELEASES: AtomicU64 = AtomicU64::new(0);
static ACTIVE_INSTALL_BASE: AtomicUsize = AtomicUsize::new(0);
/// Cooperative priority boost defaults OFF so subrender workers stay at `placement.rs`'s
/// `+1` tier and never invert priority against `sim (0)`, `rage-render-main (0)`,
/// `pegasus-submit (+1)`, or `pegasus-frame-pacer (+2)`.
static PRIORITY_BOOST_ENABLED: AtomicBool = AtomicBool::new(false);
static ACTIVE_BOOST_WORKERS: AtomicU32 = AtomicU32::new(0);

/// Parses `PEGASUS_LPT_DISPATCH` (`1`/unset = ON, `0`/`off`/`false` = OFF).
#[must_use]
pub(crate) fn lpt_dispatch_enabled() -> bool {
    parse_lpt_env(pegasus_core::env::var_os("PEGASUS_LPT_DISPATCH").as_deref())
}

fn parse_lpt_env(raw: Option<&std::ffi::OsStr>) -> bool {
    match raw {
        None => true,
        Some(v) => {
            let s = v.to_string_lossy();
            let t = s.trim();
            !(t == "0" || t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("false"))
        }
    }
}

/// Parses `PEGASUS_LPT_PRIORITY_BOOST` (default OFF; opt-in via `1`/`on`/`true`/`yes`).
fn parse_lpt_boost_env(raw: Option<&std::ffi::OsStr>) -> bool {
    let Some(v) = raw else {
        return false;
    };
    let s = v.to_string_lossy();
    let t = s.trim();
    t == "1"
        || t.eq_ignore_ascii_case("on")
        || t.eq_ignore_ascii_case("true")
        || t.eq_ignore_ascii_case("yes")
}

#[inline]
fn now_ns() -> u64 {
    let epoch = CLOCK_EPOCH.get_or_init(Instant::now);
    epoch.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

fn seed_initial_priors() {
    for &(type_id, prior_us) in INITIAL_PHASE_PRIORS_US {
        if type_id < MAX_PHASE_TYPES {
            let _ = PHASE_EWMA[type_id].compare_exchange(
                0,
                prior_us & DURATION_MASK,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
    }
}

/// Returns the current scheduling priority (predicted duration in µs) for `type_id`.
#[inline]
fn phase_priority_us(table: &[AtomicU64; MAX_PHASE_TYPES], type_id: u32) -> u64 {
    let idx = type_id as usize;
    if idx < MAX_PHASE_TYPES {
        table[idx].load(Ordering::Relaxed) & DURATION_MASK
    } else {
        0
    }
}

/// Updates the lock-free EWMA table (`3/4 old + 1/4 sample`, snapping on first live sample).
/// External stall outliers (`> MAX_READINESS_SAMPLE_US`, 35 ms) are rejected completely once a
/// phase has a measured baseline so a single transient 274–866 ms streaming or GPU stall can
/// never inflate a short phase's EWMA above critical producers on subsequent frames.
#[inline]
fn update_phase_ewma(table: &[AtomicU64; MAX_PHASE_TYPES], type_id: u32, sample_us: u64) {
    let idx = type_id as usize;
    if idx >= MAX_PHASE_TYPES {
        return;
    }
    let slot = &table[idx];
    let mut prev = slot.load(Ordering::Relaxed);
    if sample_us > MAX_READINESS_SAMPLE_US && (prev & MEASURED_BIT) != 0 {
        return;
    }
    let clamped = sample_us.min(MAX_EWMA_SAMPLE_US).min(DURATION_MASK);
    for _ in 0..4 {
        let next_us = if (prev & MEASURED_BIT) == 0 {
            clamped
        } else {
            let old_us = prev & DURATION_MASK;
            (old_us.saturating_mul(3).saturating_add(clamped)) >> 2
        };
        let next = (next_us & DURATION_MASK) | MEASURED_BIT;
        match slot.compare_exchange_weak(prev, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return,
            Err(observed) => {
                if sample_us > MAX_READINESS_SAMPLE_US && (observed & MEASURED_BIT) != 0 {
                    return;
                }
                prev = observed;
            }
        }
    }
}

/// Computes the exact ring array slot index `offset_from_head` entries past `read_idx`,
/// matching RAGE's `inc eax; cmp eax, cap; je 0` consumer wrap semantics bit-for-bit.
#[inline]
pub(crate) fn ring_slot_index(read_idx: u32, offset_from_head: usize, capacity: usize) -> usize {
    let next = read_idx.wrapping_add(1) as usize;
    let head = if next >= capacity { 0 } else { next };
    (head + offset_from_head) % capacity
}

/// Returns the learned visibility `ready_at` offset (µs since `BATCH_START_NS`) for `type_id`.
#[inline]
fn phase_ready_at_us(table: &[AtomicU64; MAX_PHASE_TYPES], type_id: u32) -> u64 {
    let idx = type_id as usize;
    if idx < MAX_PHASE_TYPES {
        table[idx].load(Ordering::Relaxed)
    } else {
        0
    }
}

/// Updates the adaptive `(min_active, ready_at)` visibility readiness model for `type_id`
/// from an observed execution window `[start_offset_us, end_offset_us]` relative to
/// `BATCH_START_NS`.
fn update_phase_readiness(
    min_active_tbl: &[AtomicU64; MAX_PHASE_TYPES],
    ready_at_tbl: &[AtomicU64; MAX_PHASE_TYPES],
    type_id: u32,
    start_offset_us: u64,
    elapsed_us: u64,
) {
    let idx = type_id as usize;
    if idx >= MAX_PHASE_TYPES
        || elapsed_us == 0
        || elapsed_us > MAX_READINESS_SAMPLE_US
        || start_offset_us > MAX_READINESS_SAMPLE_US
    {
        return;
    }
    let prev_min = min_active_tbl[idx].load(Ordering::Relaxed);
    let next_min = if prev_min == 0 || elapsed_us < prev_min {
        elapsed_us
    } else {
        // Slowly relax minimum upward (+1/64 per frame) so heavier scenes adapt smoothly.
        prev_min.saturating_add((elapsed_us - prev_min) >> 6)
    };
    min_active_tbl[idx].store(next_min, Ordering::Relaxed);

    let prev_ready = ready_at_tbl[idx].load(Ordering::Relaxed);
    let next_ready = if elapsed_us > next_min.saturating_add(READY_WAIT_DETECT_US) {
        // Phase waited on upstream visibility; estimate actual release time as `end - active`.
        let wait_us = elapsed_us - next_min;
        let implied_ready = start_offset_us.saturating_add(wait_us).min(MAX_READY_AT_US);
        if prev_ready == 0 {
            implied_ready
        } else {
            (prev_ready.saturating_mul(3).saturating_add(implied_ready)) >> 2
        }
    } else if start_offset_us < prev_ready {
        // Phase ran unblocked before `prev_ready`; decay `ready_at` downward toward `start_offset_us`.
        (prev_ready.saturating_mul(3).saturating_add(start_offset_us)) >> 2
    } else {
        prev_ready
    };
    ready_at_tbl[idx].store(next_ready, Ordering::Relaxed);
}

/// Returns `true` when `type_id` is the single critical-path `lighting` phase eligible for
/// optional cooperative `ABOVE_NORMAL` elevation (`PEGASUS_LPT_PRIORITY_BOOST=1`, default OFF).
#[inline]
pub(crate) const fn should_boost_phase_priority(type_id: u32, ewma_us: u64) -> bool {
    type_id == LIGHTING_PHASE_TYPE_ID && ewma_us >= CRITICAL_PHASE_BOOST_US
}

/// Returns `true` when `type_id` is `phase_78` (RT-build) and ready now, granting
/// explicit head-of-line promotion on Frame 1 (before EWMA warmup) and every ready frame
/// while still yielding to `ready_at` deferral, Worker 0 FIFO sweep, and Co-Sweeper mode.
#[inline]
pub(crate) const fn is_rt_build_hol_phase(type_id: u32, is_ready: bool) -> bool {
    type_id == RT_BUILD_PHASE_TYPE_ID && is_ready
}

/// Pure single-worker early-release gate during `BATCH_PUSHING`: once `phase_78` has been
/// pushed into the worker ring and is ready at batch start (`ready_at <= READY_AT_LOOKAHEAD_US`,
/// including Frame 1 where `ready_at == 0`), releases strictly ONE non-sweeper worker
/// immediately so RT-build starts without waiting for the remaining batch slots, while
/// other workers stay held until `sentinel_lock` so `lighting` and `water` enter the ring.
#[inline]
pub(crate) fn should_release_early_for_rt_build(
    rt_build_in_ring: bool,
    rt_build_ready_at_us: u64,
    early_claimed: &AtomicBool,
) -> bool {
    rt_build_in_ring
        && rt_build_ready_at_us <= READY_AT_LOOKAHEAD_US
        && early_claimed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
}

/// Unwind-safe RAII guard that (when `PEGASUS_LPT_PRIORITY_BOOST=1` is explicitly opted in)
/// ensures at most one `lighting` subrender worker runs at `THREAD_PRIORITY_ABOVE_NORMAL`
/// (+1), strictly never using `THREAD_PRIORITY_HIGHEST` (+2) so `pegasus-submit` (+1),
/// `pegasus-frame-pacer` (+2), and `sim` / `rage-render-main` (+1) are never starved.
struct ThreadPriorityBoostGuard {
    #[cfg(windows)]
    prev_priority: Option<i32>,
    #[cfg(windows)]
    claimed_slot: bool,
}

impl ThreadPriorityBoostGuard {
    #[inline]
    fn enter(boost: bool) -> Self {
        #[cfg(windows)]
        {
            if !boost || !PRIORITY_BOOST_ENABLED.load(Ordering::Relaxed) {
                return Self {
                    prev_priority: None,
                    claimed_slot: false,
                };
            }
            if ACTIVE_BOOST_WORKERS
                .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
            {
                return Self {
                    prev_priority: None,
                    claimed_slot: false,
                };
            }
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, GetThreadPriority, SetThreadPriority,
                THREAD_PRIORITY_ABOVE_NORMAL,
            };
            // Win32 `THREAD_PRIORITY_ERROR_RETURN == MAXLONG (0x7FFF_FFFF)`.
            const THREAD_PRIORITY_ERROR_RETURN: i32 = i32::MAX;
            // SAFETY: `GetCurrentThread()` returns a valid pseudo-handle for this thread.
            let prev = unsafe {
                let h = GetCurrentThread();
                let cur = GetThreadPriority(h);
                if cur != THREAD_PRIORITY_ERROR_RETURN
                    && cur < THREAD_PRIORITY_ABOVE_NORMAL
                    && SetThreadPriority(h, THREAD_PRIORITY_ABOVE_NORMAL) != 0
                {
                    STAT_PRIORITY_BOOSTS.fetch_add(1, Ordering::Relaxed);
                    Some(cur)
                } else {
                    None
                }
            };
            Self {
                prev_priority: prev,
                claimed_slot: true,
            }
        }
        #[cfg(not(windows))]
        {
            let _ = boost;
            Self {}
        }
    }
}

impl Drop for ThreadPriorityBoostGuard {
    #[inline]
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            if let Some(prev) = self.prev_priority {
                use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
                // SAFETY: Restores the exact thread priority recorded on `enter`.
                unsafe {
                    let _ = SetThreadPriority(GetCurrentThread(), prev);
                }
            }
            if self.claimed_slot {
                ACTIVE_BOOST_WORKERS.store(0, Ordering::Release);
            }
        }
    }
}

/// Decision returned by [`select_ring_entry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RingPick {
    ring_idx: usize,
    co_swept: bool,
}

/// Pure ring selection kernel shared by the live hook and offline unit tests.
///
/// Scans the `live` active items `[head .. head + live) mod cap` and returns the
/// ring index to swap into `head`:
/// - `is_sweeper == true` (Worker 0): strict FIFO head-of-line sweeper; unconditionally
///   chooses the non-null slot with the minimum slot address, guaranteeing deadlock freedom.
/// - `is_sweeper == false` and `borrow_avail <= borrow_low_watermark`: Co-Sweeper mode;
///   chooses the ready non-null slot with the minimum slot address inside the live
///   `rank_window_slots` head-of-line window so workers help Worker 0 drain early slots
///   and refill `g_borrow_pool` rather than blocking on far-off late slots.
/// - `is_sweeper == false` with plentiful borrow chunks: chooses the non-null slot
///   maximizing `(is_ready_now, priority_us(type_id), Reverse(slot_ptr))`.
/// - Never chooses a `NULL` sentinel (`0`) while any non-null slot remains in the ring.
#[allow(clippy::too_many_arguments)]
fn select_ring_entry<F>(
    ring: &[usize],
    read_idx: u32,
    live_count: usize,
    is_sweeper: bool,
    batch_elapsed_us: u64,
    borrow_avail: Option<u32>,
    borrow_low_watermark: u32,
    rank_window_slots: usize,
    slot_stride: usize,
    mut type_id_of: F,
    ewma: &[AtomicU64; MAX_PHASE_TYPES],
    ready_at: &[AtomicU64; MAX_PHASE_TYPES],
) -> RingPick
where
    F: FnMut(usize) -> Option<u32>,
{
    let cap = ring.len();
    let head = ring_slot_index(read_idx, 0, cap);
    let live = live_count.min(cap);
    if live <= 1 {
        return RingPick {
            ring_idx: head,
            co_swept: false,
        };
    }

    let co_sweep_mode =
        !is_sweeper && borrow_avail.is_some_and(|avail| avail <= borrow_low_watermark);
    let min_slot_ptr = if co_sweep_mode {
        let mut min_ptr = usize::MAX;
        for offset in 0..live {
            let ptr = ring[(head + offset) % cap];
            if ptr != 0 && ptr < min_ptr {
                min_ptr = ptr;
            }
        }
        min_ptr
    } else {
        usize::MAX
    };
    let rank_window_bytes = rank_window_slots.saturating_mul(slot_stride);

    let mut best_ring_idx: Option<usize> = None;
    let mut best_slot_ptr: usize = usize::MAX;
    let mut best_in_window = false;
    let mut best_ready = false;
    let mut best_rt_hol = false;
    let mut best_priority: u64 = 0;
    let ready_horizon_us = batch_elapsed_us.saturating_add(READY_AT_LOOKAHEAD_US);

    for offset in 0..live {
        let idx = (head + offset) % cap;
        let ptr = ring[idx];
        if ptr == 0 {
            continue;
        }
        if is_sweeper {
            if best_ring_idx.is_none() || ptr < best_slot_ptr {
                best_ring_idx = Some(idx);
                best_slot_ptr = ptr;
            }
        } else if co_sweep_mode {
            let in_window =
                rank_window_bytes > 0 && ptr.saturating_sub(min_slot_ptr) < rank_window_bytes;
            let ready = type_id_of(ptr).is_none_or(|tid| {
                !is_late_sink_phase(tid) && phase_ready_at_us(ready_at, tid) <= ready_horizon_us
            });
            let better = match best_ring_idx {
                None => true,
                Some(_) => {
                    (in_window && !best_in_window)
                        || (in_window == best_in_window
                            && ((ready && !best_ready)
                                || (ready == best_ready && ptr < best_slot_ptr)))
                }
            };
            if better {
                best_ring_idx = Some(idx);
                best_slot_ptr = ptr;
                best_in_window = in_window;
                best_ready = ready;
            }
        } else {
            let (ready, rt_hol, prio) = type_id_of(ptr).map_or((true, false, 0), |tid| {
                if is_late_sink_phase(tid) {
                    // Never promote late post-water/post-fx sink phases (`0x0C..=0x0F`) ahead
                    // of earlier slots; let them drain in natural FIFO tail order.
                    (false, false, 0)
                } else {
                    let is_ready = phase_ready_at_us(ready_at, tid) <= ready_horizon_us;
                    (
                        is_ready,
                        is_rt_build_hol_phase(tid, is_ready),
                        phase_priority_us(ewma, tid),
                    )
                }
            });
            let better = match best_ring_idx {
                None => true,
                Some(_) => {
                    (ready && !best_ready)
                        || (ready == best_ready
                            && ((rt_hol && !best_rt_hol)
                                || (rt_hol == best_rt_hol
                                    && (prio > best_priority
                                        || (prio == best_priority && ptr < best_slot_ptr)))))
                }
            };
            if better {
                best_ring_idx = Some(idx);
                best_slot_ptr = ptr;
                best_ready = ready;
                best_rt_hol = rt_hol;
                best_priority = prio;
            }
        }
    }

    RingPick {
        ring_idx: best_ring_idx.unwrap_or(head),
        co_swept: co_sweep_mode && best_ring_idx.is_some(),
    }
}

#[inline]
fn is_worker_zero(tls_worker_index_offset: usize) -> bool {
    let tls = title_tls_block();
    if tls == 0 {
        return true;
    }
    // SAFETY: `tls` is the current thread's mapped title static TLS block; `+0x1294` holds
    // the worker index byte written at worker thread startup (`0` for Worker 0).
    let worker_idx = unsafe { TitleImage::read::<u8>(tls + tls_worker_index_offset) };
    worker_idx == 0
}

extern "system" fn hook_slot_init(
    slot: usize,
    node: usize,
    batch_idx: u32,
    slot_idx: u32,
    rank: u32,
) -> u64 {
    let Some(sched) = SCHED.get() else {
        return 0;
    };
    if slot_idx == 0 {
        BATCH_START_NS.store(now_ns(), Ordering::Relaxed);
        RT_BUILD_SLOT_IDX.store(u32::MAX, Ordering::Relaxed);
        RT_BUILD_IN_RING.store(false, Ordering::Relaxed);
        RT_BUILD_EARLY_CLAIMED.store(false, Ordering::Relaxed);
        BATCH_PUSHING.store(true, Ordering::Release);
    } else if slot_idx >= BATCH_HOLD_MAX_COUNT {
        // Release LPT workers early if a batch ever approaches ring capacity.
        BATCH_PUSHING.store(false, Ordering::Release);
    }
    // SAFETY: Matches verified 5-arg `0x1455cc030` ABI.
    let orig: extern "system" fn(usize, usize, u32, u32, u32) -> u64 =
        unsafe { std::mem::transmute(sched.orig_slot_init) };
    let ret = orig(slot, node, batch_idx, slot_idx, rank);
    if slot >= sched.slot_table_lo && slot < sched.slot_table_hi {
        // SAFETY: `orig` initialized `slot` inside the mapped title slot table (`0x149c3be60`).
        let tid = unsafe { TitleImage::read::<u32>(slot + sched.slot_type_id_offset) };
        if tid == RT_BUILD_PHASE_TYPE_ID {
            RT_BUILD_SLOT_IDX.store(slot_idx, Ordering::Release);
        } else if slot_idx > RT_BUILD_SLOT_IDX.load(Ordering::Acquire) {
            // `rage-render-main` already pushed `phase_78` into `ring_entries` before advancing
            // to this subsequent slot; signal that one non-sweeper worker may claim it immediately.
            RT_BUILD_IN_RING.store(true, Ordering::Release);
        }
    }
    ret
}

extern "system" fn hook_sentinel_lock(mutex: usize) -> u64 {
    BATCH_PUSHING.store(false, Ordering::Release);
    let Some(sched) = SCHED.get() else {
        return 0;
    };
    let _inq_sched = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::SubrenderSched,
        "subrender_sched::sentinel_lock",
        mutex as u64,
    );
    let _lock_wait = pegasus_core::inquisitor::lock_wait_begin("RAGE_SUBRENDER_RING_LOCK");
    // SAFETY: Matches verified 1-arg `0x144e9b640` mutex lock ABI.
    let orig: extern "system" fn(usize) -> u64 =
        unsafe { std::mem::transmute(sched.orig_ring_lock) };
    orig(mutex)
}

extern "system" fn hook_worker_pop_lock(mutex: usize) -> u64 {
    let Some(sched) = SCHED.get() else {
        return 0;
    };
    let _inq_sched = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::SubrenderSched,
        "subrender_sched::worker_pop_lock",
        mutex as u64,
    );
    let sweeper = is_worker_zero(sched.tls_worker_index_offset);
    if !sweeper && BATCH_PUSHING.load(Ordering::Acquire) {
        STAT_BATCH_WAITS.fetch_add(1, Ordering::Relaxed);
        let timeout_ns = BATCH_HOLD_TIMEOUT_US * 1_000;
        let start_ns = BATCH_START_NS.load(Ordering::Relaxed);
        let wait_enter_ns = now_ns();
        while BATCH_PUSHING.load(Ordering::Acquire) {
            // Frame-1 / immediate-ready RT-build head-of-line fast release: let strictly ONE
            // non-sweeper worker grab `phase_78` the instant it enters the ring instead of
            // sitting behind the remaining 40+ batch slots.
            if should_release_early_for_rt_build(
                RT_BUILD_IN_RING.load(Ordering::Acquire),
                phase_ready_at_us(&PHASE_READY_AT, RT_BUILD_PHASE_TYPE_ID),
                &RT_BUILD_EARLY_CLAIMED,
            ) {
                STAT_RT_BUILD_EARLY_RELEASES.fetch_add(1, Ordering::Relaxed);
                break;
            }
            // SAFETY: `ring_count` is a mapped aligned u32 global in title `.bss`.
            let cur_count = unsafe { TitleImage::read_volatile::<u32>(sched.ring_count) };
            if cur_count >= BATCH_HOLD_MAX_COUNT {
                BATCH_PUSHING.store(false, Ordering::Release);
                break;
            }
            if now_ns().saturating_sub(start_ns) >= timeout_ns {
                BATCH_PUSHING.store(false, Ordering::Release);
                STAT_BATCH_TIMEOUTS.fetch_add(1, Ordering::Relaxed);
                break;
            }
            std::hint::spin_loop();
        }
        let waited_us = now_ns().saturating_sub(wait_enter_ns) / 1_000;
        if waited_us > 0 {
            pegasus_hle::stall_prof::record_us(
                pegasus_hle::stall_prof::StallBucket::SubrenderSchedHold,
                waited_us,
            );
        }
    }

    // SAFETY: Acquires RAGE's native ring mutex (`0x149c3be30`) before inspecting/reordering.
    let orig: extern "system" fn(usize) -> u64 =
        unsafe { std::mem::transmute(sched.orig_ring_lock) };
    let ret = {
        let _lock_wait = pegasus_core::inquisitor::lock_wait_begin("RAGE_SUBRENDER_RING_LOCK");
        orig(mutex)
    };

    // SAFETY: Holding RAGE's exclusive ring mutex; `ring_read_idx`, `ring_count`, and
    // `ring_entries[0..ring_capacity]` are exclusively owned by this critical section.
    unsafe {
        let count = TitleImage::read_volatile::<u32>(sched.ring_count) as usize;
        let read_idx = TitleImage::read_volatile::<u32>(sched.ring_read_idx);
        let ring =
            std::slice::from_raw_parts_mut(sched.ring_entries as *mut usize, sched.ring_capacity);
        let head = ring_slot_index(read_idx, 0, sched.ring_capacity);
        if sweeper {
            STAT_SWEEPER_POPS.fetch_add(1, Ordering::Relaxed);
        } else {
            STAT_LPT_POPS.fetch_add(1, Ordering::Relaxed);
        }
        if count > 1 {
            let batch_elapsed_us =
                now_ns().saturating_sub(BATCH_START_NS.load(Ordering::Relaxed)) / 1_000;
            let borrow_avail = sched
                .borrow_pool_addr
                .map(|addr| TitleImage::read_volatile::<u32>(addr));
            let pick = select_ring_entry(
                ring,
                read_idx,
                count,
                sweeper,
                batch_elapsed_us,
                borrow_avail,
                sched.borrow_low_watermark,
                sched.rank_window_slots,
                sched.slot_stride,
                |slot_ptr| {
                    if slot_ptr >= sched.slot_table_lo && slot_ptr < sched.slot_table_hi {
                        Some(TitleImage::read::<u32>(
                            slot_ptr + sched.slot_type_id_offset,
                        ))
                    } else {
                        None
                    }
                },
                &PHASE_EWMA,
                &PHASE_READY_AT,
            );
            if pick.co_swept {
                STAT_BORROW_CO_SWEEPS.fetch_add(1, Ordering::Relaxed);
            }
            if pick.ring_idx != head {
                if !sweeper
                    && !pick.co_swept
                    && ring[head] >= sched.slot_table_lo
                    && ring[head] < sched.slot_table_hi
                {
                    let head_tid = TitleImage::read::<u32>(ring[head] + sched.slot_type_id_offset);
                    if phase_ready_at_us(&PHASE_READY_AT, head_tid)
                        > batch_elapsed_us.saturating_add(READY_AT_LOOKAHEAD_US)
                    {
                        STAT_READY_DEFERRED.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if !sweeper
                    && !pick.co_swept
                    && ring[pick.ring_idx] >= sched.slot_table_lo
                    && ring[pick.ring_idx] < sched.slot_table_hi
                    && TitleImage::read::<u32>(ring[pick.ring_idx] + sched.slot_type_id_offset)
                        == RT_BUILD_PHASE_TYPE_ID
                {
                    STAT_RT_BUILD_HOL_PROMOTIONS.fetch_add(1, Ordering::Relaxed);
                }
                ring.swap(head, pick.ring_idx);
                STAT_REORDERED_POPS.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    ret
}

extern "system" fn hook_worker_exec_slot(slot: usize, worker_ctx: usize, async_ctx: usize) -> u64 {
    let Some(sched) = SCHED.get() else {
        return 0;
    };
    let _active_worker = ActiveWorkerGuard::enter();
    let type_id = if slot >= sched.slot_table_lo && slot < sched.slot_table_hi {
        // SAFETY: Validated slot pointer inside mapped title slot table (`0x149c3be60`).
        Some(unsafe { TitleImage::read::<u32>(slot + sched.slot_type_id_offset) })
    } else {
        None
    };
    let boost = type_id
        .is_some_and(|tid| should_boost_phase_priority(tid, phase_priority_us(&PHASE_EWMA, tid)));
    let _prio_guard = ThreadPriorityBoostGuard::enter(boost);
    let _inq_exec = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::SubrenderSched,
        "subrender_sched::worker_exec_slot",
        u64::from(type_id.unwrap_or(0)),
    );
    let t0 = now_ns();
    let start_offset_us = t0.saturating_sub(BATCH_START_NS.load(Ordering::Relaxed)) / 1_000;
    // SAFETY: Matches verified 3-arg `0x1443c4370` execution ABI.
    let orig: extern "system" fn(usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(sched.orig_exec_slot) };
    let ret = pegasus_gpu::direct_native::with_recording_phase(type_id, || {
        orig(slot, worker_ctx, async_ctx)
    });
    if let Some(tid) = type_id {
        let elapsed_us = now_ns().saturating_sub(t0) / 1_000;
        if elapsed_us >= 15_000 {
            pegasus_hle::stall_prof::record_us(
                pegasus_hle::stall_prof::StallBucket::SubrenderSchedExec,
                elapsed_us,
            );
        }
        update_phase_ewma(&PHASE_EWMA, tid, elapsed_us);
        update_phase_readiness(
            &PHASE_MIN_ACTIVE,
            &PHASE_READY_AT,
            tid,
            start_offset_us,
            elapsed_us,
        );
    }
    ret
}

/// Verifies all four call sites match expected retail bytes before any byte is patched.
fn verify_all_sites(
    spec: &SubrenderSchedSpec,
    img: TitleImage,
) -> Result<(), (&'static str, usize)> {
    let sites = [
        ("slot_init_call", &spec.slot_init_call),
        ("sentinel_lock_call", &spec.sentinel_lock_call),
        ("worker_pop_lock_call", &spec.worker_pop_lock_call),
        ("worker_exec_slot_call", &spec.worker_exec_slot_call),
    ];
    for (label, site) in sites {
        // SAFETY: `img` is mapped and readable across `.text` before title startup.
        if !unsafe { verify_call_site(img, site) } {
            return Err((label, site.rva));
        }
    }
    Ok(())
}

/// Atomic replacement for RAGE's `wake_worker` (`0x140019CE0`), fixing the retail
/// non-atomic `and dword ptr [rcx], 0x0fffffff` race against `DL_END_DRAW` `lock xadd`
/// (`0x1455ACF16`) and `budget_redistribute` `lock cmpxchg` (`0x144DEB6BF`), as well as the
/// concurrent double-wake underflow (`worker_tag == 0 -> dec eax = 0xFFFFFFFF`).
extern "system" fn hook_wake_worker_atomic(budget_word: *const AtomicU32) {
    if budget_word.is_null() {
        return;
    }
    let Some(wake) = WAKE_WORKER.get() else {
        return;
    };
    // SAFETY: `budget_word` is a 4-byte aligned `slot->budget_word` in the title's slot table.
    let Some(sem_idx) = (unsafe { wake_worker_extract_index(&*budget_word) }) else {
        return;
    };
    // SAFETY: `worker_sem_table` is the verified live semaphore pointer array (`0x1475DEFC0`
    // or its `worker_scaling` relocated copy) indexed by `0..=14`.
    let sem = unsafe { TitleImage::read::<usize>(wake.worker_sem_table + sem_idx * 8) };
    if sem != 0 {
        if defer_wake_if_active(sem) {
            return;
        }
        // SAFETY: Matches verified 2-arg `0x144DAA220(HANDLE sem, u32 count)` ABI.
        let release: extern "system" fn(usize, u32) =
            unsafe { std::mem::transmute(wake.release_sem_fn) };
        release(sem, 1);
    }
}

/// Unlock-before-wake wrapper around `budget_redistribute` (`0x144DEB5A0`).
/// Defers any `ReleaseSemaphore` calls made inside `0x144DEB5A0` while it holds
/// `budget_mutex` (`0x149C3D7B0`) and flushes them strictly after `0x144DEB5A0`
/// releases the mutex and returns.
extern "system" fn hook_budget_redistribute(slot: usize) -> u64 {
    let orig_addr = BUDGET_REDISTRIBUTE_ORIG.load(Ordering::Acquire);
    if orig_addr == 0 {
        return 0;
    }
    let release_fn = WAKE_WORKER.get().map_or(0, |w| w.release_sem_fn);
    let _defer_guard = DeferredWakeGuard::enter(|sem| {
        if release_fn != 0 && sem != 0 {
            // SAFETY: Matches verified 2-arg `0x144DAA220(HANDLE sem, u32 count)` ABI.
            let release: extern "system" fn(usize, u32) =
                unsafe { std::mem::transmute(release_fn) };
            release(sem, 1);
        }
    });
    // SAFETY: Matches verified 1-arg `0x144DEB5A0(slot)` ABI.
    let orig: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(orig_addr) };
    orig(slot)
}

/// Installs the byte-verified unlock-before-wake wrapper on `exec_slot`'s call to
/// `budget_redistribute` (`0x043C_461C -> 0x04DE_B5A0`) once `hook_wake_worker_atomic`
/// is installed.
fn install_unlock_before_wake(spec: &SubrenderSchedSpec, img: TitleImage) {
    if spec.wake_worker_rva != RETAIL_WAKE_WORKER_RVA || WAKE_WORKER.get().is_none() {
        return;
    }
    let site = pegasus_game::hooks::CallSite {
        rva: BUDGET_REDISTRIBUTE_CALL_RVA,
        bytes: BUDGET_REDISTRIBUTE_CALL_BYTES,
    };
    // SAFETY: `img` is mapped and readable across `.text` before title startup.
    let verified = unsafe {
        verify_call_site(img, &site)
            && img.code_slice(
                BUDGET_REDISTRIBUTE_TARGET_RVA,
                BUDGET_REDISTRIBUTE_PROLOGUE.len(),
            ) == BUDGET_REDISTRIBUTE_PROLOGUE
    };
    if !verified {
        tracing::warn!(
            call_rva = format_args!("{BUDGET_REDISTRIBUTE_CALL_RVA:#x}"),
            target_rva = format_args!("{BUDGET_REDISTRIBUTE_TARGET_RVA:#x}"),
            "subrender_sched: budget_redistribute signature mismatch; skipping unlock-before-wake hook"
        );
        return;
    }
    let orig_target = rel32_call_target(img.rva(site.rva), &site.bytes);
    BUDGET_REDISTRIBUTE_ORIG.store(orig_target, Ordering::Release);
    // SAFETY: Verified 5-byte `call rel32` site before title threads have started.
    if let Err(err) =
        unsafe { img.install_call_site(&site, hook_budget_redistribute as *const () as usize) }
    {
        BUDGET_REDISTRIBUTE_ORIG.store(0, Ordering::Release);
        tracing::warn!(
            rva = format_args!("{:#x}", site.rva),
            "subrender_sched: unlock-before-wake call-site patch failed ({err})"
        );
        return;
    }
    tracing::info!(
        call_rva = format_args!("{:#x}", site.rva),
        target_rva = format_args!("{BUDGET_REDISTRIBUTE_TARGET_RVA:#x}"),
        "subrender_sched: installed unlock-before-wake wrapper on budget_redistribute"
    );
}

/// Verifies `0x140019CE0` (`wake_worker`) head, `lea rcx, [rip + disp32]` semaphore-table load
/// (which `worker_scaling` may already have relocated), and tail bytes, then installs the
/// atomic replacement. Runs even when `PEGASUS_LPT_DISPATCH=0` because the non-atomic RMW race
/// exists in stock RAGE scheduling too.
fn install_atomic_wake_worker(spec: &SubrenderSchedSpec, img: TitleImage) {
    // SAFETY: `img` is mapped and readable across `.text` before title startup.
    let (head_ok, lea_ok, tail_ok, live_sem_table) = unsafe {
        let head = img.code_slice(spec.wake_worker_rva, spec.wake_worker_head.len());
        let lea = img.code_slice(spec.wake_worker_rva + 8, 7);
        let tail = img.code_slice(spec.wake_worker_rva + 15, spec.wake_worker_tail.len());
        let lea_matches = lea[0..3] == [0x48, 0x8D, 0x0D];
        let disp = i32::from_le_bytes([lea[3], lea[4], lea[5], lea[6]]) as isize;
        let target = img.rva(spec.wake_worker_rva + 15).wrapping_add_signed(disp);
        (
            head == spec.wake_worker_head,
            lea_matches,
            tail == spec.wake_worker_tail,
            target,
        )
    };
    if !(head_ok && lea_ok && tail_ok) {
        tracing::warn!(
            rva = format_args!("{:#x}", spec.wake_worker_rva),
            head_ok,
            lea_ok,
            tail_ok,
            "subrender_sched: wake_worker signature mismatch; skipping atomic wake replacement"
        );
        return;
    }
    let _ = WAKE_WORKER.set(LiveWakeWorker {
        worker_sem_table: live_sem_table,
        release_sem_fn: img.rva(spec.release_sem_rva),
    });
    // SAFETY: Verified 34-byte function entry with exact 8-byte prefix before title threads start.
    if let Err(err) = unsafe {
        pegasus_loader::replace(
            img.rva(spec.wake_worker_rva),
            &spec.wake_worker_head,
            hook_wake_worker_atomic as *const () as usize,
        )
    } {
        tracing::warn!(
            rva = format_args!("{:#x}", spec.wake_worker_rva),
            "subrender_sched: atomic wake_worker replace failed ({err})"
        );
        return;
    }
    tracing::info!(
        rva = format_args!("{:#x}", spec.wake_worker_rva),
        sem_table = format_args!("{live_sem_table:#x}"),
        "subrender_sched: installed atomic wake_worker replacement (fixes non-atomic budget_word RMW race)"
    );
}

/// Installs the deadlock-free LPT Subrender Phase Scheduler if `PEGASUS_LPT_DISPATCH` is
/// enabled and all four title call sites match their verified byte signatures.
pub fn install(build_hash: &str, img: TitleImage, active_workers: usize) {
    if let Some(spec) = pegasus_game::subrender::subrender_sched(build_hash) {
        install_atomic_wake_worker(spec, img);
        install_unlock_before_wake(spec, img);
    }
    if !lpt_dispatch_enabled() {
        tracing::info!(
            "subrender_sched: disabled via PEGASUS_LPT_DISPATCH=0; using stock FIFO ring order"
        );
        return;
    }
    if ACTIVE_INSTALL_BASE
        .compare_exchange(0, img.base(), Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let Some(spec) = pegasus_game::subrender::subrender_sched(build_hash) else {
        ACTIVE_INSTALL_BASE.store(0, Ordering::Release);
        tracing::warn!("subrender_sched: no verified LPT call-site table for this build");
        return;
    };
    if let Err((label, rva)) = verify_all_sites(spec, img) {
        ACTIVE_INSTALL_BASE.store(0, Ordering::Release);
        tracing::warn!(
            site = label,
            rva = format_args!("{rva:#x}"),
            "subrender_sched: byte mismatch at call site; keeping stock FIFO scheduling"
        );
        return;
    }

    let orig_slot_init =
        rel32_call_target(img.rva(spec.slot_init_call.rva), &spec.slot_init_call.bytes);
    let orig_sentinel_lock = rel32_call_target(
        img.rva(spec.sentinel_lock_call.rva),
        &spec.sentinel_lock_call.bytes,
    );
    let orig_pop_lock = rel32_call_target(
        img.rva(spec.worker_pop_lock_call.rva),
        &spec.worker_pop_lock_call.bytes,
    );
    let orig_exec_slot = rel32_call_target(
        img.rva(spec.worker_exec_slot_call.rva),
        &spec.worker_exec_slot_call.bytes,
    );
    if orig_sentinel_lock != orig_pop_lock {
        ACTIVE_INSTALL_BASE.store(0, Ordering::Release);
        tracing::warn!(
            sentinel_lock = format_args!("{orig_sentinel_lock:#x}"),
            pop_lock = format_args!("{orig_pop_lock:#x}"),
            "subrender_sched: ring mutex lock targets diverged; keeping stock FIFO scheduling"
        );
        return;
    }

    let _ = CLOCK_EPOCH.get_or_init(Instant::now);
    let boost_enabled =
        parse_lpt_boost_env(pegasus_core::env::var_os("PEGASUS_LPT_PRIORITY_BOOST").as_deref());
    PRIORITY_BOOST_ENABLED.store(boost_enabled, Ordering::Release);
    seed_initial_priors();
    let borrow_pool_addr = verify_and_resolve_borrow_pool(img.base(), |rva, len| {
        // SAFETY: `img` is mapped and readable across `.text` before title startup.
        Some(unsafe { img.code_slice(rva, len) })
    });
    let live_rank_window = verify_live_rank_window(active_workers, |rva, len| {
        // SAFETY: `img` is mapped and readable across `.text` before title startup.
        Some(unsafe { img.code_slice(rva, len) })
    })
    .unwrap_or(active_workers.max(1));
    let low_watermark = borrow_low_watermark(active_workers);
    if borrow_pool_addr.is_none() {
        tracing::warn!(
            load_rva = format_args!("{BORROW_LOAD_RVA:#x}"),
            store_rva = format_args!("{BORROW_STORE_RVA:#x}"),
            "subrender_sched: borrow-pool byte signature mismatch; Co-Sweeper throttling disabled"
        );
    }

    let slot_table_lo = img.rva(spec.slot_table_rva);
    let slot_table_hi = slot_table_lo + spec.ring_capacity * spec.slot_stride;
    let _ = SCHED.set(LiveSched {
        ring_entries: img.rva(spec.ring_entries_rva),
        ring_read_idx: img.rva(spec.ring_read_idx_rva),
        ring_count: img.rva(spec.ring_count_rva),
        slot_table_lo,
        slot_table_hi,
        ring_capacity: spec.ring_capacity,
        slot_stride: spec.slot_stride,
        slot_type_id_offset: spec.slot_type_id_offset,
        tls_worker_index_offset: spec.tls_worker_index_offset,
        borrow_pool_addr,
        borrow_low_watermark: low_watermark,
        rank_window_slots: live_rank_window,
        orig_slot_init,
        orig_ring_lock: orig_pop_lock,
        orig_exec_slot,
    });

    let patch_plan: [(&str, &pegasus_game::hooks::CallSite, usize); 4] = [
        (
            "slot_init_call",
            &spec.slot_init_call,
            hook_slot_init as *const () as usize,
        ),
        (
            "sentinel_lock_call",
            &spec.sentinel_lock_call,
            hook_sentinel_lock as *const () as usize,
        ),
        (
            "worker_pop_lock_call",
            &spec.worker_pop_lock_call,
            hook_worker_pop_lock as *const () as usize,
        ),
        (
            "worker_exec_slot_call",
            &spec.worker_exec_slot_call,
            hook_worker_exec_slot as *const () as usize,
        ),
    ];

    for (label, site, hook_addr) in patch_plan {
        // SAFETY: All four 5-byte call sites were verified against expected retail bytes above
        // before title threads have started.
        if let Err(err) = unsafe { img.install_call_site(site, hook_addr) } {
            tracing::warn!(
                site = label,
                rva = format_args!("{:#x}", site.rva),
                "subrender_sched: call-site patch failed ({err})"
            );
            return;
        }
    }

    tracing::info!(
        ring_cap = spec.ring_capacity,
        active_workers,
        rank_window_slots = live_rank_window,
        borrow_pool = format_args!("{:#x}", borrow_pool_addr.unwrap_or(0)),
        borrow_low_watermark = low_watermark,
        batch_hold_timeout_us = BATCH_HOLD_TIMEOUT_US,
        seeded_priors = INITIAL_PHASE_PRIORS_US.len(),
        priority_boost = boost_enabled,
        "subrender_sched: installed borrow-aware deadlock-free LPT scheduler (Worker 0 FIFO sweeper + Workers 1..N EWMA LPT / Co-Sweeper)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::ffi::OsStr;

    fn fresh_ewma() -> [AtomicU64; MAX_PHASE_TYPES] {
        let arr = [const { AtomicU64::new(0) }; MAX_PHASE_TYPES];
        for &(tid, us) in INITIAL_PHASE_PRIORS_US {
            arr[tid].store(us, Ordering::Relaxed);
        }
        arr
    }

    fn fresh_ready_at() -> [AtomicU64; MAX_PHASE_TYPES] {
        [const { AtomicU64::new(0) }; MAX_PHASE_TYPES]
    }

    #[test]
    fn env_kill_switch_defaults_on_and_disables_cleanly() {
        assert!(parse_lpt_env(None));
        assert!(parse_lpt_env(Some(OsStr::new("1"))));
        assert!(parse_lpt_env(Some(OsStr::new("true"))));
        assert!(!parse_lpt_env(Some(OsStr::new("0"))));
        assert!(!parse_lpt_env(Some(OsStr::new("off"))));
        assert!(!parse_lpt_env(Some(OsStr::new("FALSE"))));
    }

    #[test]
    fn ring_slot_index_matches_rage_wrap_semantics() {
        assert_eq!(ring_slot_index(u32::MAX, 0, 128), 0);
        assert_eq!(ring_slot_index(u32::MAX, 5, 128), 5);
        assert_eq!(ring_slot_index(127, 0, 128), 0);
        assert_eq!(ring_slot_index(126, 0, 128), 127);
        assert_eq!(ring_slot_index(126, 1, 128), 0);
        assert_eq!(ring_slot_index(126, 2, 128), 1);
    }

    const TEST_STRIDE: usize = 0x30;
    const TEST_RANK_WINDOW: usize = 8;
    const TEST_WATERMARK: u32 = 4;

    #[test]
    fn sweeper_always_picks_min_slot_while_lpt_picks_heaviest_and_defers_nulls() {
        let ewma = fresh_ewma();
        let ready = fresh_ready_at();
        let mut ring = [0usize; 128];
        // Wrap around the end of the 128-entry ring (`read_idx = 125` -> head = 126).
        // Slot pointers increase monotonically by 0x30: slot 0 = 0x1000, slot 44 = 0x1840, slot 77 = 0x1E70.
        let s0 = 0x1000usize;
        let s1 = 0x1030usize;
        let s44 = 0x1000 + 44 * 0x30;
        let s77 = 0x1000 + 77 * 0x30;
        let types: HashMap<usize, u32> = [(s0, 5), (s1, 6), (s44, 78), (s77, 1)].into();

        // Put a NULL sentinel at head (126) to prove both sweeper and LPT skip NULL while real work exists.
        ring[126] = 0;
        ring[127] = s77; // lighting (10.5 ms)
        ring[0] = s1; // slot 1 (0 ms)
        ring[1] = s44; // phase_78 (12.0 ms)
        ring[2] = s0; // slot 0 (0 ms)

        // Worker 0 (FIFO sweeper) must pick minimum slot address (s0 at index 2).
        let pick_w0 = select_ring_entry(
            &ring,
            125,
            5,
            true,
            0,
            Some(32),
            TEST_WATERMARK,
            TEST_RANK_WINDOW,
            TEST_STRIDE,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(pick_w0.ring_idx, 2);
        assert!(!pick_w0.co_swept);
        assert_eq!(ring[pick_w0.ring_idx], s0);

        // Worker 1 (LPT) with plentiful borrow must pick phase_78 (s44 at index 1, 12_000 µs > lighting 10_500 µs).
        let pick_w1 = select_ring_entry(
            &ring,
            125,
            5,
            false,
            0,
            Some(32),
            TEST_WATERMARK,
            TEST_RANK_WINDOW,
            TEST_STRIDE,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(pick_w1.ring_idx, 1);
        assert!(!pick_w1.co_swept);
        assert_eq!(ring[pick_w1.ring_idx], s44);

        // If only NULL sentinels remain, both pick head (126) without co-sweep.
        let nulls = [0usize; 128];
        assert_eq!(
            select_ring_entry(
                &nulls,
                125,
                4,
                true,
                0,
                Some(0),
                TEST_WATERMARK,
                TEST_RANK_WINDOW,
                TEST_STRIDE,
                |_| None,
                &ewma,
                &ready
            ),
            RingPick {
                ring_idx: 126,
                co_swept: false
            }
        );
        assert_eq!(
            select_ring_entry(
                &nulls,
                125,
                4,
                false,
                0,
                Some(0),
                TEST_WATERMARK,
                TEST_RANK_WINDOW,
                TEST_STRIDE,
                |_| None,
                &ewma,
                &ready
            ),
            RingPick {
                ring_idx: 126,
                co_swept: false
            }
        );
    }

    #[test]
    fn lpt_ready_at_defers_blocked_heavy_phase_until_visibility_window_arrives() {
        let ewma = fresh_ewma();
        let ready = fresh_ready_at();
        let min_active = fresh_ready_at();
        // Train phase_78 (tid 78): active work 6,000 µs, then ran early at t=200 µs and took 10,000 µs (waited 4,000 µs).
        update_phase_readiness(&min_active, &ready, 78, 4_200, 6_000);
        update_phase_readiness(&min_active, &ready, 78, 200, 10_000);
        let learned = phase_ready_at_us(&ready, 78);
        assert!((4_000..=4_300).contains(&learned), "learned={learned}");

        let mut ring = [0usize; 128];
        let s_bvh = 0x2000usize;
        let s_light = 0x2030usize;
        let types: HashMap<usize, u32> = [(s_bvh, 78), (s_light, 1)].into();
        ring[0] = s_bvh; // heaviest (12 ms), but not ready until ~4,200 µs!
        ring[1] = s_light; // lighting (10.5 ms), ready immediately!

        // At t = 500 µs, LPT picks ready lighting ahead of blocked phase_78.
        let pick_early = select_ring_entry(
            &ring,
            127,
            2,
            false,
            500,
            Some(32),
            TEST_WATERMARK,
            TEST_RANK_WINDOW,
            TEST_STRIDE,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(ring[pick_early.ring_idx], s_light);

        // At t = 4,050 µs (within 250 µs lookahead of 4,200 µs), phase_78 promotes immediately!
        let pick_ready = select_ring_entry(
            &ring,
            127,
            2,
            false,
            4_050,
            Some(32),
            TEST_WATERMARK,
            TEST_RANK_WINDOW,
            TEST_STRIDE,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(ring[pick_ready.ring_idx], s_bvh);

        // Worker 0 (FIFO sweeper) ignores ready_at and still strictly sweeps minimum slot address.
        let pick_sweeper = select_ring_entry(
            &ring,
            127,
            2,
            true,
            500,
            Some(32),
            TEST_WATERMARK,
            TEST_RANK_WINDOW,
            TEST_STRIDE,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(ring[pick_sweeper.ring_idx], s_bvh);
    }

    #[test]
    fn critical_path_priority_boost_defaults_off_and_targets_lighting_only() {
        assert!(!parse_lpt_boost_env(None));
        assert!(!parse_lpt_boost_env(Some(OsStr::new("0"))));
        assert!(!parse_lpt_boost_env(Some(OsStr::new("off"))));
        assert!(parse_lpt_boost_env(Some(OsStr::new("1"))));
        assert!(parse_lpt_boost_env(Some(OsStr::new("true"))));

        assert!(should_boost_phase_priority(
            LIGHTING_PHASE_TYPE_ID,
            CRITICAL_PHASE_BOOST_US
        ));
        assert!(!should_boost_phase_priority(LIGHTING_PHASE_TYPE_ID, 1_000));
        assert!(!should_boost_phase_priority(78, 12_000));
        assert!(!should_boost_phase_priority(69, CRITICAL_PHASE_BOOST_US));
        assert!(!should_boost_phase_priority(20, 1_500));
    }

    #[test]
    fn ewma_and_readiness_reject_stall_outliers() {
        let ewma = fresh_ewma();
        let ready = fresh_ready_at();
        let min_active = fresh_ready_at();
        // Establish healthy baseline for phase 78 (6 ms).
        update_phase_ewma(&ewma, 78, 6_000);
        update_phase_readiness(&min_active, &ready, 78, 500, 6_000);
        assert_eq!(phase_priority_us(&ewma, 78), 6_000);
        assert_eq!(phase_ready_at_us(&ready, 78), 0);

        // Inject an 850 ms streaming stall outlier: once measured, EWMA rejects samples > 35 ms
        // completely (so 6 ms baseline stays clean at 6 ms), and readiness also stays clean at 0.
        update_phase_ewma(&ewma, 78, 850_000);
        update_phase_readiness(&min_active, &ready, 78, 500, 850_000);
        assert_eq!(phase_priority_us(&ewma, 78), 6_000);
        assert_eq!(phase_ready_at_us(&ready, 78), 0);

        // First-ever sample on an unmeasured type_id clamps to MAX_EWMA_SAMPLE_US (20 ms).
        update_phase_ewma(&ewma, 99, 850_000);
        assert_eq!(phase_priority_us(&ewma, 99), MAX_EWMA_SAMPLE_US);
    }

    #[test]
    fn late_sink_phases_are_never_promoted_ahead_of_earlier_slots() {
        let ewma = fresh_ewma();
        let ready = fresh_ready_at();
        // Even if late sink phases (0xD, 0xE, 0xF) had huge EWMA values, LPT must NOT
        // promote them ahead of earlier normal slots at t = 0 ms.
        for tid in [0x0Cu32, 0x0D, 0x0E, 0x0F] {
            assert!(is_late_sink_phase(tid));
            ewma[tid as usize].store(25_000 | MEASURED_BIT, Ordering::Relaxed);
        }
        assert!(!is_late_sink_phase(0x0B));
        assert!(!is_late_sink_phase(0x10));

        let mut ring = [0usize; 128];
        let s_early = 0x3000usize;
        let s_d = 0x3030usize;
        let s_e = 0x3060usize;
        let s_f = 0x3090usize;
        let types: HashMap<usize, u32> =
            [(s_early, 20), (s_d, 0x0D), (s_e, 0x0E), (s_f, 0x0F)].into();
        ring[0] = s_d;
        ring[1] = s_e;
        ring[2] = s_f;
        ring[3] = s_early;

        let pick = select_ring_entry(
            &ring,
            127,
            4,
            false,
            0,
            Some(32),
            TEST_WATERMARK,
            TEST_RANK_WINDOW,
            TEST_STRIDE,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(ring[pick.ring_idx], s_early);

        // Once only late sink phases remain, LPT pops lowest slot address (strict FIFO tail order).
        let mut tail_ring = [0usize; 128];
        tail_ring[0] = s_f;
        tail_ring[1] = s_d;
        tail_ring[2] = s_e;
        let tail_pick = select_ring_entry(
            &tail_ring,
            127,
            3,
            false,
            0,
            Some(32),
            TEST_WATERMARK,
            TEST_RANK_WINDOW,
            TEST_STRIDE,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(tail_ring[tail_pick.ring_idx], s_d);
    }

    #[test]
    fn atomic_wake_worker_preserves_bit25_and_budget_and_handles_double_wake() {
        // Worker tag 3 in bits [31:28], DL_END_DRAW bit 25 (0x0200_0000), budget=12 used=4.
        let initial: u32 = (3u32 << 28) | 0x0200_0000 | (4u32 << 8) | 12u32;
        let word = AtomicU32::new(initial);

        assert_eq!(wake_worker_extract_index(&word), Some(2));
        // Lower 28 bits (bit 25 + budget/used) are completely preserved; tag [31:28] cleared.
        assert_eq!(word.load(Ordering::Acquire), initial & 0x0FFF_FFFF);
        // Concurrent second caller sees tag == 0 and returns None cleanly (no underflow!).
        assert_eq!(wake_worker_extract_index(&word), None);
        assert_eq!(word.load(Ordering::Acquire), initial & 0x0FFF_FFFF);
    }

    #[test]
    fn ewma_snaps_on_first_sample_then_smooths_3_to_1() {
        let ewma = fresh_ewma();
        // Type 76 seeded to 7_500 µs (unmeasured); PS5 Pro actual measurement 2_800 µs snaps immediately.
        assert_eq!(phase_priority_us(&ewma, 76), 7_500);
        update_phase_ewma(&ewma, 76, 2_800);
        assert_eq!(phase_priority_us(&ewma, 76), 2_800);
        // Next sample 3_200 -> (2800*3 + 3200)/4 = 2900.
        update_phase_ewma(&ewma, 76, 3_200);
        assert_eq!(phase_priority_us(&ewma, 76), 2_900);
    }

    #[test]
    fn equal_priority_tie_breaks_by_lowest_slot_address() {
        let ewma = [const { AtomicU64::new(0) }; MAX_PHASE_TYPES];
        let ready = fresh_ready_at();
        let mut ring = [0usize; 128];
        ring[0] = 0x2060;
        ring[1] = 0x2000;
        ring[2] = 0x2030;
        let pick = select_ring_entry(
            &ring,
            127,
            3,
            false,
            0,
            Some(32),
            TEST_WATERMARK,
            TEST_RANK_WINDOW,
            TEST_STRIDE,
            |_| Some(42),
            &ewma,
            &ready,
        );
        assert_eq!(pick.ring_idx, 1);
        assert_eq!(ring[pick.ring_idx], 0x2000);
    }

    #[test]
    fn borrow_low_watermark_switches_lpt_workers_into_co_sweeper_mode() {
        let ewma = fresh_ewma();
        let ready = fresh_ready_at();
        let mut ring = [0usize; 128];
        let base = 0x10_0000usize;
        let s2 = base + 2 * TEST_STRIDE;
        let s3 = base + 3 * TEST_STRIDE;
        let s44 = base + 44 * TEST_STRIDE; // phase_78 (12 ms, far outside 8-slot rank window)
        let s77 = base + 77 * TEST_STRIDE; // lighting (10.5 ms, far outside 8-slot rank window)
        let types: HashMap<usize, u32> = [(s2, 20), (s3, 21), (s44, 78), (s77, 1)].into();
        ring[0] = s77;
        ring[1] = s44;
        ring[2] = s3;
        ring[3] = s2;

        // Plentiful borrow (> watermark 4): Worker 1 runs full LPT and promotes phase_78 (s44).
        let plentiful = select_ring_entry(
            &ring,
            127,
            4,
            false,
            0,
            Some(TEST_WATERMARK + 1),
            TEST_WATERMARK,
            TEST_RANK_WINDOW,
            TEST_STRIDE,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(ring[plentiful.ring_idx], s44);
        assert!(!plentiful.co_swept);

        // Low borrow (== watermark 4 or 0): Worker 1 enters Co-Sweeper mode and helps drain s2.
        for low in [TEST_WATERMARK, 1, 0] {
            let co = select_ring_entry(
                &ring,
                127,
                4,
                false,
                0,
                Some(low),
                TEST_WATERMARK,
                TEST_RANK_WINDOW,
                TEST_STRIDE,
                |p| types.get(&p).copied(),
                &ewma,
                &ready,
            );
            assert_eq!(ring[co.ring_idx], s2);
            assert!(co.co_swept);
        }

        // If s2 is visibility-deferred while s3 (still inside rank window) and s77 (outside window)
        // are ready, Co-Sweeper picks s3 inside the rank window rather than stalling on s77!
        ready[20].store(5_000, Ordering::Relaxed);
        let co_window = select_ring_entry(
            &ring,
            127,
            4,
            false,
            100,
            Some(0),
            TEST_WATERMARK,
            TEST_RANK_WINDOW,
            TEST_STRIDE,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(ring[co_window.ring_idx], s3);
        assert!(co_window.co_swept);

        // Even if ALL in-window slots (s2, s3) are not ready yet, Co-Sweeper still picks s2
        // instead of promoting out-of-window s77 into a borrow-pool deadlock/sleep!
        ready[21].store(5_000, Ordering::Relaxed);
        let co_stay_in_window = select_ring_entry(
            &ring,
            127,
            4,
            false,
            100,
            Some(0),
            TEST_WATERMARK,
            TEST_RANK_WINDOW,
            TEST_STRIDE,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(ring[co_stay_in_window.ring_idx], s2);
        assert!(co_stay_in_window.co_swept);

        // Worker 0 always remains strict FIFO sweeper (`co_swept == false`) even when borrow == 0.
        let w0 = select_ring_entry(
            &ring,
            127,
            4,
            true,
            100,
            Some(0),
            TEST_WATERMARK,
            TEST_RANK_WINDOW,
            TEST_STRIDE,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(ring[w0.ring_idx], s2);
        assert!(!w0.co_swept);

        // Verify watermark scaling across host worker counts.
        assert_eq!(borrow_low_watermark(5), 4);
        assert_eq!(borrow_low_watermark(8), 4);
        assert_eq!(borrow_low_watermark(10), 5);
        assert_eq!(borrow_low_watermark(12), 6);
    }

    #[test]
    fn borrow_pool_and_rank_window_byte_verifiers_validate_retail_encodings() {
        let base = 0x1_4000_0000usize;
        let resolved = verify_and_resolve_borrow_pool(base, |rva, len| {
            assert_eq!(len, 6);
            match rva {
                BORROW_LOAD_RVA => Some(&BORROW_LOAD_BYTES),
                BORROW_STORE_RVA => Some(&BORROW_STORE_BYTES),
                _ => None,
            }
        });
        assert_eq!(resolved, Some(base + BORROW_POOL_RVA));

        // Corrupting either instruction causes clean verification rejection.
        let mut bad_load = BORROW_LOAD_BYTES;
        bad_load[2] ^= 0x01;
        let bad = verify_and_resolve_borrow_pool(base, |rva, _| match rva {
            BORROW_LOAD_RVA => Some(&bad_load),
            BORROW_STORE_RVA => Some(&BORROW_STORE_BYTES),
            _ => None,
        });
        assert_eq!(bad, None);

        // Live rank window verification matches stock (0x04 -> 5) and expanded (0x0B -> 8 on 8w, 12 on 12w).
        let stock_cmp = [0x48, 0x83, 0xF8, 0x04];
        let expanded_cmp = [0x48, 0x83, 0xF8, 0x0B];
        assert_eq!(verify_live_rank_window(5, |_, _| Some(&stock_cmp)), Some(5));
        assert_eq!(verify_live_rank_window(8, |_, _| Some(&stock_cmp)), Some(5));
        assert_eq!(
            verify_live_rank_window(8, |_, _| Some(&expanded_cmp)),
            Some(8)
        );
        assert_eq!(
            verify_live_rank_window(12, |_, _| Some(&expanded_cmp)),
            Some(12)
        );
        assert_eq!(
            verify_live_rank_window(8, |_, _| Some(&[0x90, 0x90, 0x90, 0x90])),
            None
        );
    }

    #[test]
    fn deadlock_freedom_invariant_sweeper_drains_all_slots_even_if_lpt_workers_stall() {
        let ewma = fresh_ewma();
        let ready = fresh_ready_at();
        let mut ring = [0usize; 128];
        let base = 0x10_0000usize;
        let n = 40usize;
        let mut types = HashMap::new();
        for i in 0..n {
            let ptr = base + i * 0x30;
            ring[i] = ptr;
            let tid = match i {
                12 => 69,
                25 => 78,
                38 => 1,
                39 => 11,
                _ => 20,
            };
            types.insert(ptr, tid);
        }
        // Append 4 NULL sentinels after the 40 real slots.
        let mut read_idx = 127u32;
        let mut count = n + 4;

        // Simulate 3 LPT workers grabbing the 3 heaviest late slots and immediately stalling on budget.
        let mut stalled_lpt_slots = Vec::new();
        for _ in 0..3 {
            let head = ring_slot_index(read_idx, 0, 128);
            let best = select_ring_entry(
                &ring,
                read_idx,
                count,
                false,
                0,
                Some(32),
                TEST_WATERMARK,
                TEST_RANK_WINDOW,
                TEST_STRIDE,
                |p| types.get(&p).copied(),
                &ewma,
                &ready,
            );
            ring.swap(head, best.ring_idx);
            stalled_lpt_slots.push((ring[head] - base) / 0x30);
            read_idx = head as u32;
            count -= 1;
        }
        assert_eq!(stalled_lpt_slots, vec![25, 38, 12]);

        // Worker 0 (FIFO sweeper) continues draining alone; verify it ALWAYS pops strictly increasing
        // slots covering every non-stalled slot 0..n before ever popping a NULL sentinel.
        let mut swept = Vec::new();
        while count > 0 {
            let head = ring_slot_index(read_idx, 0, 128);
            let best = select_ring_entry(
                &ring,
                read_idx,
                count,
                true,
                0,
                Some(0),
                TEST_WATERMARK,
                TEST_RANK_WINDOW,
                TEST_STRIDE,
                |p| types.get(&p).copied(),
                &ewma,
                &ready,
            );
            ring.swap(head, best.ring_idx);
            let popped = ring[head];
            read_idx = head as u32;
            count -= 1;
            if popped != 0 {
                swept.push((popped - base) / 0x30);
            } else {
                // NULL sentinel may only be popped once all remaining real slots are gone.
                assert_eq!(swept.len(), n - stalled_lpt_slots.len());
            }
        }
        assert!(swept.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(swept.len() + stalled_lpt_slots.len(), n);
    }

    #[test]
    fn byte_mismatch_aborts_install_cleanly_without_modifying_image() {
        use pegasus_game::hooks::CallSite;
        let mut backing = [0x90u8; 64];
        let spec = SubrenderSchedSpec {
            slot_init_call: CallSite {
                rva: 0,
                bytes: [0xE8, 0x10, 0x00, 0x00, 0x00],
            },
            sentinel_lock_call: CallSite {
                rva: 8,
                bytes: [0xE8, 0x20, 0x00, 0x00, 0x00],
            },
            worker_pop_lock_call: CallSite {
                rva: 16,
                bytes: [0xE8, 0x30, 0x00, 0x00, 0x00],
            },
            worker_exec_slot_call: CallSite {
                rva: 24,
                bytes: [0xE8, 0x40, 0x00, 0x00, 0x00],
            },
            ring_entries_rva: 0,
            ring_read_idx_rva: 0,
            ring_count_rva: 0,
            slot_table_rva: 0,
            ring_capacity: 128,
            slot_stride: 0x30,
            slot_type_id_offset: 0x08,
            tls_worker_index_offset: 0x1294,
            wake_worker_rva: 0,
            wake_worker_head: [0; 8],
            wake_worker_tail: [0; 19],
            release_sem_rva: 0,
        };
        let img = TitleImage::new(backing.as_ptr() as usize);
        assert_eq!(verify_all_sites(&spec, img), Err(("slot_init_call", 0)));

        // Write expected bytes at all 4 sites -> verification passes; corrupting site 3 fails cleanly.
        backing[0..5].copy_from_slice(&spec.slot_init_call.bytes);
        backing[8..13].copy_from_slice(&spec.sentinel_lock_call.bytes);
        backing[16..21].copy_from_slice(&spec.worker_pop_lock_call.bytes);
        backing[24..29].copy_from_slice(&spec.worker_exec_slot_call.bytes);
        let img = TitleImage::new(backing.as_ptr() as usize);
        assert_eq!(verify_all_sites(&spec, img), Ok(()));

        backing[18] ^= 0xFF;
        let img = TitleImage::new(backing.as_ptr() as usize);
        assert_eq!(
            verify_all_sites(&spec, img),
            Err(("worker_pop_lock_call", 16))
        );
    }

    #[test]
    fn unlock_before_wake_defers_semaphore_releases_until_after_mutex_unlock() {
        let log = std::sync::Mutex::new(Vec::<&'static str>::new());
        {
            let _guard = DeferredWakeGuard::enter(|sem| {
                log.lock().unwrap().push(match sem {
                    0x11 => "wake_1",
                    0x22 => "wake_2",
                    _ => "wake_other",
                });
            });
            log.lock().unwrap().push("lock_acquired");
            assert!(defer_wake_if_active(0x11));
            assert!(defer_wake_if_active(0x22));
            // Wakes must NOT have fired while the mutex critical section is still active.
            assert_eq!(*log.lock().unwrap(), vec!["lock_acquired"]);
            log.lock().unwrap().push("lock_released");
        }
        assert_eq!(
            *log.lock().unwrap(),
            vec!["lock_acquired", "lock_released", "wake_1", "wake_2"]
        );

        // Outside any guard, `defer_wake_if_active` returns false for immediate release.
        assert!(!defer_wake_if_active(0x33));

        // Overflow past DEFERRED_WAKE_CAP returns false so no wake is ever dropped.
        let mut flushed = Vec::new();
        {
            let _guard = DeferredWakeGuard::enter(|sem| flushed.push(sem));
            for i in 1..=DEFERRED_WAKE_CAP {
                assert!(defer_wake_if_active(i));
            }
            assert!(!defer_wake_if_active(999));
        }
        assert_eq!(flushed.len(), DEFERRED_WAKE_CAP);
    }

    #[test]
    fn frame1_rt_build_gets_head_of_line_promotion_while_preserving_deadlock_and_readiness_guards()
    {
        let ewma = fresh_ewma();
        let ready = fresh_ready_at();
        // Simulate a pathological skew where another phase temporarily recorded 25 ms EWMA
        // while phase_78 is still on its Frame-1 unmeasured prior (or shorter EWMA).
        ewma[1].store(25_000 | MEASURED_BIT, Ordering::Relaxed);
        ewma[69].store(18_000 | MEASURED_BIT, Ordering::Relaxed);
        ewma[78].store(12_000, Ordering::Relaxed);

        let s_early = 0x4000usize;
        let s_depth = 0x4030usize;
        let s_rt = 0x4000 + 44 * TEST_STRIDE;
        let s_light = 0x4000 + 77 * TEST_STRIDE;
        let types: HashMap<usize, u32> = [
            (s_early, 5),
            (s_depth, 69),
            (s_rt, RT_BUILD_PHASE_TYPE_ID),
            (s_light, 1),
        ]
        .into();

        let mut ring = [0usize; 128];
        ring[0] = s_early;
        ring[1] = s_light;
        ring[2] = s_depth;
        ring[3] = s_rt;

        // 1. Non-sweeper LPT worker on Frame 1 immediately promotes phase_78 head-of-line
        //    ahead of lighting (25 ms) and depth (18 ms).
        let pick_lpt = select_ring_entry(
            &ring,
            127,
            4,
            false,
            0,
            Some(32),
            TEST_WATERMARK,
            TEST_RANK_WINDOW,
            TEST_STRIDE,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(ring[pick_lpt.ring_idx], s_rt);
        assert!(!pick_lpt.co_swept);

        // 2. Worker 0 (strict FIFO sweeper) STILL picks s_early (deadlock-freedom preserved!).
        let pick_w0 = select_ring_entry(
            &ring,
            127,
            4,
            true,
            0,
            Some(32),
            TEST_WATERMARK,
            TEST_RANK_WINDOW,
            TEST_STRIDE,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(ring[pick_w0.ring_idx], s_early);

        // 3. Under low borrow pool (Co-Sweeper mode), non-sweeper yields to head-of-line s_early.
        let pick_cosweep = select_ring_entry(
            &ring,
            127,
            4,
            false,
            0,
            Some(TEST_WATERMARK),
            TEST_WATERMARK,
            TEST_RANK_WINDOW,
            TEST_STRIDE,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(ring[pick_cosweep.ring_idx], s_early);
        assert!(pick_cosweep.co_swept);

        // 4. If phase_78 later learns a visibility readiness offset > lookahead, lighting still
        //    runs ahead of blocked phase_78 until the readiness window arrives.
        ready[RT_BUILD_PHASE_TYPE_ID as usize].store(4_000, Ordering::Relaxed);
        let pick_deferred = select_ring_entry(
            &ring,
            127,
            4,
            false,
            200,
            Some(32),
            TEST_WATERMARK,
            TEST_RANK_WINDOW,
            TEST_STRIDE,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(ring[pick_deferred.ring_idx], s_light);

        // 5. Early single-worker release lets strictly ONE worker exit BATCH_PUSHING when
        //    phase_78 is in the ring and immediately ready (Frame 1 ready_at == 0).
        let claimed = AtomicBool::new(false);
        assert!(!should_release_early_for_rt_build(false, 0, &claimed));
        assert!(!should_release_early_for_rt_build(true, 4_000, &claimed));
        assert!(should_release_early_for_rt_build(true, 0, &claimed));
        assert!(
            !should_release_early_for_rt_build(true, 0, &claimed),
            "only one non-sweeper worker may break BATCH_PUSHING early"
        );
    }
}
