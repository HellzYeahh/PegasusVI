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

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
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
/// Retail `type_id` for the critical-path `lighting` subrender phase.
const LIGHTING_PHASE_TYPE_ID: u32 = 1;
/// EWMA duration threshold (µs) above which a critical-path subrender phase receives
/// a scoped `THREAD_PRIORITY_HIGHEST` boost to prevent preemption by background job workers.
const CRITICAL_PHASE_BOOST_US: u64 = 8_000;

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
    slot_type_id_offset: usize,
    tls_worker_index_offset: usize,
    orig_slot_init: usize,
    orig_ring_lock: usize,
    orig_exec_slot: usize,
}

static SCHED: OnceLock<LiveSched> = OnceLock::new();
static CLOCK_EPOCH: OnceLock<Instant> = OnceLock::new();
static BATCH_PUSHING: AtomicBool = AtomicBool::new(false);
static BATCH_START_NS: AtomicU64 = AtomicU64::new(0);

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
static STAT_READY_DEFERRED: AtomicU64 = AtomicU64::new(0);
static STAT_PRIORITY_BOOSTS: AtomicU64 = AtomicU64::new(0);
static STAT_BATCH_WAITS: AtomicU64 = AtomicU64::new(0);
static STAT_BATCH_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
static ACTIVE_INSTALL_BASE: AtomicUsize = AtomicUsize::new(0);
static PRIORITY_BOOST_ENABLED: AtomicBool = AtomicBool::new(true);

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
#[inline]
fn update_phase_ewma(table: &[AtomicU64; MAX_PHASE_TYPES], type_id: u32, sample_us: u64) {
    let idx = type_id as usize;
    if idx >= MAX_PHASE_TYPES {
        return;
    }
    let clamped = sample_us.min(DURATION_MASK);
    let slot = &table[idx];
    let mut prev = slot.load(Ordering::Relaxed);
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
            Err(observed) => prev = observed,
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
    if idx >= MAX_PHASE_TYPES || elapsed_us == 0 {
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

/// Returns `true` when `type_id` is the critical-path `lighting` phase or has an EWMA
/// duration warranting a scoped thread-priority boost over background RAGE job workers.
#[inline]
pub(crate) const fn should_boost_phase_priority(type_id: u32, ewma_us: u64) -> bool {
    type_id == LIGHTING_PHASE_TYPE_ID || ewma_us >= CRITICAL_PHASE_BOOST_US
}

/// Unwind-safe RAII guard temporarily elevating the active subrender worker thread to
/// `THREAD_PRIORITY_HIGHEST` while executing `lighting` or critical-path heavy phases.
struct ThreadPriorityBoostGuard {
    #[cfg(windows)]
    prev_priority: Option<i32>,
}

impl ThreadPriorityBoostGuard {
    #[inline]
    fn enter(boost: bool) -> Self {
        #[cfg(windows)]
        {
            if !boost || !PRIORITY_BOOST_ENABLED.load(Ordering::Relaxed) {
                return Self {
                    prev_priority: None,
                };
            }
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
            };
            // Win32 `THREAD_PRIORITY_ERROR_RETURN == MAXLONG (0x7FFF_FFFF)`.
            const THREAD_PRIORITY_ERROR_RETURN: i32 = i32::MAX;
            // SAFETY: `GetCurrentThread()` returns a valid pseudo-handle for this thread.
            let prev = unsafe {
                let h = GetCurrentThread();
                let cur = GetThreadPriority(h);
                if cur != THREAD_PRIORITY_ERROR_RETURN
                    && cur < THREAD_PRIORITY_HIGHEST
                    && SetThreadPriority(h, THREAD_PRIORITY_HIGHEST) != 0
                {
                    STAT_PRIORITY_BOOSTS.fetch_add(1, Ordering::Relaxed);
                    Some(cur)
                } else {
                    None
                }
            };
            Self {
                prev_priority: prev,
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
        if let Some(prev) = self.prev_priority {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
            // SAFETY: Restores the exact thread priority recorded on `enter`.
            unsafe {
                let _ = SetThreadPriority(GetCurrentThread(), prev);
            }
        }
    }
}

/// Pure ring selection kernel shared by the live hook and offline unit tests.
///
/// Scans the `live` active items `[head .. head + live) mod cap` and returns the
/// ring index to swap into `head`:
/// - `is_sweeper == true` (Worker 0): strict FIFO head-of-line sweeper; chooses the
///   non-null slot with the minimum slot address, guaranteeing deadlock freedom.
/// - `is_sweeper == false` (Workers `1..W-1`): chooses the non-null slot maximizing
///   `(is_ready_now, priority_us(type_id), Reverse(slot_ptr))` so phases whose
///   visibility prerequisites are already ready run ahead of phases that would stall.
/// - Never chooses a `NULL` sentinel (`0`) while any non-null slot remains in the ring.
#[allow(clippy::too_many_arguments)]
fn select_ring_entry<F>(
    ring: &[usize],
    read_idx: u32,
    live_count: usize,
    is_sweeper: bool,
    batch_elapsed_us: u64,
    mut type_id_of: F,
    ewma: &[AtomicU64; MAX_PHASE_TYPES],
    ready_at: &[AtomicU64; MAX_PHASE_TYPES],
) -> usize
where
    F: FnMut(usize) -> Option<u32>,
{
    let cap = ring.len();
    let head = ring_slot_index(read_idx, 0, cap);
    let live = live_count.min(cap);
    if live <= 1 {
        return head;
    }

    let mut best_ring_idx: Option<usize> = None;
    let mut best_slot_ptr: usize = usize::MAX;
    let mut best_ready = false;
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
        } else {
            let (ready, prio) = type_id_of(ptr).map_or((true, 0), |tid| {
                let is_ready = phase_ready_at_us(ready_at, tid) <= ready_horizon_us;
                (is_ready, phase_priority_us(ewma, tid))
            });
            let better = match best_ring_idx {
                None => true,
                Some(_) => {
                    (ready && !best_ready)
                        || (ready == best_ready
                            && (prio > best_priority
                                || (prio == best_priority && ptr < best_slot_ptr)))
                }
            };
            if better {
                best_ring_idx = Some(idx);
                best_slot_ptr = ptr;
                best_ready = ready;
                best_priority = prio;
            }
        }
    }

    best_ring_idx.unwrap_or(head)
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
        BATCH_PUSHING.store(true, Ordering::Release);
    } else if slot_idx >= BATCH_HOLD_MAX_COUNT {
        // Release LPT workers early if a batch ever approaches ring capacity.
        BATCH_PUSHING.store(false, Ordering::Release);
    }
    // SAFETY: Matches verified 5-arg `0x1455cc030` ABI.
    let orig: extern "system" fn(usize, usize, u32, u32, u32) -> u64 =
        unsafe { std::mem::transmute(sched.orig_slot_init) };
    orig(slot, node, batch_idx, slot_idx, rank)
}

extern "system" fn hook_sentinel_lock(mutex: usize) -> u64 {
    BATCH_PUSHING.store(false, Ordering::Release);
    let Some(sched) = SCHED.get() else {
        return 0;
    };
    // SAFETY: Matches verified 1-arg `0x144e9b640` mutex lock ABI.
    let orig: extern "system" fn(usize) -> u64 =
        unsafe { std::mem::transmute(sched.orig_ring_lock) };
    orig(mutex)
}

extern "system" fn hook_worker_pop_lock(mutex: usize) -> u64 {
    let Some(sched) = SCHED.get() else {
        return 0;
    };
    let sweeper = is_worker_zero(sched.tls_worker_index_offset);
    if !sweeper && BATCH_PUSHING.load(Ordering::Acquire) {
        STAT_BATCH_WAITS.fetch_add(1, Ordering::Relaxed);
        let timeout_ns = BATCH_HOLD_TIMEOUT_US * 1_000;
        let start_ns = BATCH_START_NS.load(Ordering::Relaxed);
        while BATCH_PUSHING.load(Ordering::Acquire) {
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
    }

    // SAFETY: Acquires RAGE's native ring mutex (`0x149c3be30`) before inspecting/reordering.
    let orig: extern "system" fn(usize) -> u64 =
        unsafe { std::mem::transmute(sched.orig_ring_lock) };
    let ret = orig(mutex);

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
            let best_idx = select_ring_entry(
                ring,
                read_idx,
                count,
                sweeper,
                batch_elapsed_us,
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
            if best_idx != head {
                if !sweeper && ring[head] >= sched.slot_table_lo && ring[head] < sched.slot_table_hi
                {
                    let head_tid = TitleImage::read::<u32>(ring[head] + sched.slot_type_id_offset);
                    if phase_ready_at_us(&PHASE_READY_AT, head_tid)
                        > batch_elapsed_us.saturating_add(READY_AT_LOOKAHEAD_US)
                    {
                        STAT_READY_DEFERRED.fetch_add(1, Ordering::Relaxed);
                    }
                }
                ring.swap(head, best_idx);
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
    let type_id = if slot >= sched.slot_table_lo && slot < sched.slot_table_hi {
        // SAFETY: Validated slot pointer inside mapped title slot table (`0x149c3be60`).
        Some(unsafe { TitleImage::read::<u32>(slot + sched.slot_type_id_offset) })
    } else {
        None
    };
    let boost = type_id
        .is_some_and(|tid| should_boost_phase_priority(tid, phase_priority_us(&PHASE_EWMA, tid)));
    let _prio_guard = ThreadPriorityBoostGuard::enter(boost);
    let t0 = now_ns();
    let start_offset_us = t0.saturating_sub(BATCH_START_NS.load(Ordering::Relaxed)) / 1_000;
    // SAFETY: Matches verified 3-arg `0x1443c4370` execution ABI.
    let orig: extern "system" fn(usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(sched.orig_exec_slot) };
    let ret = orig(slot, worker_ctx, async_ctx);
    if let Some(tid) = type_id {
        let elapsed_us = now_ns().saturating_sub(t0) / 1_000;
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

/// Installs the deadlock-free LPT Subrender Phase Scheduler if `PEGASUS_LPT_DISPATCH` is
/// enabled and all four title call sites match their verified byte signatures.
pub fn install(build_hash: &str, img: TitleImage) {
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
    PRIORITY_BOOST_ENABLED.store(
        parse_lpt_env(pegasus_core::env::var_os("PEGASUS_LPT_PRIORITY_BOOST").as_deref()),
        Ordering::Release,
    );
    seed_initial_priors();
    let slot_table_lo = img.rva(spec.slot_table_rva);
    let slot_table_hi = slot_table_lo + spec.ring_capacity * spec.slot_stride;
    let _ = SCHED.set(LiveSched {
        ring_entries: img.rva(spec.ring_entries_rva),
        ring_read_idx: img.rva(spec.ring_read_idx_rva),
        ring_count: img.rva(spec.ring_count_rva),
        slot_table_lo,
        slot_table_hi,
        ring_capacity: spec.ring_capacity,
        slot_type_id_offset: spec.slot_type_id_offset,
        tls_worker_index_offset: spec.tls_worker_index_offset,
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
        batch_hold_timeout_us = BATCH_HOLD_TIMEOUT_US,
        seeded_priors = INITIAL_PHASE_PRIORS_US.len(),
        "subrender_sched: installed deadlock-free LPT scheduler (Worker 0 FIFO sweeper + Workers 1..N EWMA LPT)"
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
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(pick_w0, 2);
        assert_eq!(ring[pick_w0], s0);

        // Worker 1 (LPT) must pick phase_78 (s44 at index 1, 12_000 µs > lighting 10_500 µs).
        let pick_w1 = select_ring_entry(
            &ring,
            125,
            5,
            false,
            0,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(pick_w1, 1);
        assert_eq!(ring[pick_w1], s44);

        // If only NULL sentinels remain, both pick head (126).
        let nulls = [0usize; 128];
        assert_eq!(
            select_ring_entry(&nulls, 125, 4, true, 0, |_| None, &ewma, &ready),
            126
        );
        assert_eq!(
            select_ring_entry(&nulls, 125, 4, false, 0, |_| None, &ewma, &ready),
            126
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
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(ring[pick_early], s_light);

        // At t = 4,050 µs (within 250 µs lookahead of 4,200 µs), phase_78 promotes immediately!
        let pick_ready = select_ring_entry(
            &ring,
            127,
            2,
            false,
            4_050,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(ring[pick_ready], s_bvh);

        // Worker 0 (FIFO sweeper) ignores ready_at and still strictly sweeps minimum slot address.
        let pick_sweeper = select_ring_entry(
            &ring,
            127,
            2,
            true,
            500,
            |p| types.get(&p).copied(),
            &ewma,
            &ready,
        );
        assert_eq!(ring[pick_sweeper], s_bvh);
    }

    #[test]
    fn critical_path_priority_boost_targets_lighting_and_heavy_phases() {
        assert!(should_boost_phase_priority(LIGHTING_PHASE_TYPE_ID, 1_000));
        assert!(should_boost_phase_priority(78, 12_000));
        assert!(should_boost_phase_priority(69, CRITICAL_PHASE_BOOST_US));
        assert!(!should_boost_phase_priority(20, 1_500));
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
        let pick = select_ring_entry(&ring, 127, 3, false, 0, |_| Some(42), &ewma, &ready);
        assert_eq!(pick, 1);
        assert_eq!(ring[pick], 0x2000);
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
                |p| types.get(&p).copied(),
                &ewma,
                &ready,
            );
            ring.swap(head, best);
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
                |p| types.get(&p).copied(),
                &ewma,
                &ready,
            );
            ring.swap(head, best);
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
}
