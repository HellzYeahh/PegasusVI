//! Phase 3 Persistent Parallel `DeferredClose` Replay Worker Pool.
//!
//! Eliminates single-threaded `DeferredClose::finish_in_place` command-list replay and
//! `ID3D12GraphicsCommandList::Close()` bottlenecks on `pegasus-submit` by fanning out
//! batches of `>= 2` disjoint `DeferredClose` items across `2..=4` persistent worker
//! threads (with the caller participating in lock-free work stealing).
//!
//! # Concurrency, Lifetime, & Zero-Allocation Proof
//! 1. **Zero per-batch heap allocations:** Work items are dispatched via a generation-stamped
//!    48-bit-epoch / 16-bit-index atomic cursor (`cursor: AtomicU64`), a stack-borrowed
//!    context pointer on the caller thread, and a single `Condvar` wakeup.
//! 2. **Strict happens-before lifetime safety:** Every thread claiming item `idx < len` of
//!    epoch `g` succeeds via CAS only while `cursor >> 16 == g` and `(cursor & 0xFFFF) < len`.
//!    Because `remaining` starts at `len` and is decremented strictly *after* `call_fn` finishes
//!    for each claimed item (guarded against unwinding via `catch_unwind`), `remaining >= 1`
//!    holds for every active worker until it completes, guaranteeing the caller never returns
//!    or drops the borrowed slice while any worker still accesses it. Delayed workers waking
//!    after epoch `g` finishes immediately see `cur_gen != g` or `cur_idx >= len` and never
//!    dereference stale pointers.
//! 3. **Zero idle CPU burn:** Workers sleep on `Condvar` between batches (`0.0%` idle CPU)
//!    and are only spawned lazily on the first eligible parallel batch.
//! 4. **Multi-hardware & core-count portability:** Auto-sizes to
//!    `min(4, max(2, physical_cores / 2))` via `std::thread::available_parallelism()`
//!    (overridable via `PEGASUS_FG_REPLAY_WORKERS=1..=4`).

use std::collections::VecDeque;
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::JoinHandle;

/// Maximum items per atomic 16-bit-indexed dispatch chunk.
const MAX_CHUNK_ITEMS: usize = 0xFFFE;

/// Bounded capacity of the background early-replay queue (zero per-job heap allocs).
const MAX_BG_QUEUE: usize = 256;

/// Minimum total `StreamCmd`s across `>= 2` items before waking replay workers (unless the
/// batch contains `>= PARALLEL_MIN_LISTS_ANY_SIZE` lists where driver `Close()` cost dominates).
pub(crate) const PARALLEL_MIN_CMDS: usize = 96;

/// Always parallelize batches with at least this many disjoint `DeferredClose` lists
/// regardless of per-list command count to overlap driver `ID3D12GraphicsCommandList::Close()`.
pub(crate) const PARALLEL_MIN_LISTS_ANY_SIZE: usize = 4;

/// Whether `PEGASUS_CPU_PRIO_FIX` (default ON) should elevate `pegasus-replay-0..3` to
/// `THREAD_PRIORITY_ABOVE_NORMAL` (`+1`), matching `rage-render-main`, `rage-subrender`,
/// `pegasus-submit`, `Pool 0/1`, and `dstorage` above background OS noise while staying
/// strictly below `+2` `pegasus-frame-pacer` and Pool 3 audio/DSP.
#[inline]
pub(crate) fn cpu_prio_fix_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var_os("PEGASUS_CPU_PRIO_FIX");
        let trimmed = raw
            .as_deref()
            .and_then(std::ffi::OsStr::to_str)
            .map(str::trim);
        let enabled = !matches!(trimmed, Some(s) if s == "0" || s.eq_ignore_ascii_case("off"));
        tracing::info!(
            flag = "PEGASUS_CPU_PRIO_FIX",
            enabled,
            scope = "pegasus-replay",
            "replay worker priority elevation"
        );
        enabled
    })
}

fn configured_worker_count() -> usize {
    if let Some(raw) = pegasus_core::env::var_os("PEGASUS_FG_REPLAY_WORKERS")
        && let Some(parsed) = raw.to_str().and_then(|s| s.trim().parse::<usize>().ok())
    {
        return parsed.clamp(1, 4);
    }
    let logical = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(8);
    // Estimate physical cores as `logical / 2` and target `min(4, max(2, physical / 2))`.
    (logical / 4).clamp(2, 4)
}

#[derive(Clone, Copy)]
struct BatchMeta {
    generation: u64,
    len: usize,
    call_fn: fn(*const (), usize),
    ctx: usize,
    shutdown: bool,
}

impl Default for BatchMeta {
    fn default() -> Self {
        Self {
            generation: 0,
            len: 0,
            call_fn: noop_call,
            ctx: 0,
            shutdown: false,
        }
    }
}

fn noop_call(_ctx: *const (), _idx: usize) {}

#[derive(Clone, Copy)]
struct BgJob {
    key: usize,
    claim_fn: fn(usize) -> bool,
    run_fn: fn(usize),
    mark_done_fn: fn(usize),
}

struct WakeState {
    meta: BatchMeta,
    bg_queue: VecDeque<BgJob>,
}

impl WakeState {
    fn new() -> Self {
        Self {
            meta: BatchMeta::default(),
            bg_queue: VecDeque::with_capacity(MAX_BG_QUEUE),
        }
    }
}

struct SharedPool {
    wake_mu: Mutex<WakeState>,
    wake_cv: Condvar,
    done_mu: Mutex<()>,
    done_cv: Condvar,
    early_done_mu: Mutex<()>,
    early_done_cv: Condvar,
    /// Packed `(generation_48 << 16) | next_idx_16`.
    cursor: AtomicU64,
    remaining: AtomicUsize,
    panicked: AtomicBool,
}

impl SharedPool {
    fn new() -> Self {
        Self {
            wake_mu: Mutex::new(WakeState::new()),
            wake_cv: Condvar::new(),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
            early_done_mu: Mutex::new(()),
            early_done_cv: Condvar::new(),
            cursor: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
        }
    }

    #[inline]
    fn pack_cursor(generation: u64, idx: usize) -> u64 {
        ((generation & 0x0000_FFFF_FFFF_FFFF) << 16) | ((idx as u64) & 0xFFFF)
    }

    /// Executes work-stealing loop for batch `generation` of length `len`.
    #[inline]
    fn drain_batch(&self, generation: u64, len: usize, call_fn: fn(*const (), usize), ctx: usize) {
        let gen48 = generation & 0x0000_FFFF_FFFF_FFFF;
        loop {
            let cur = self.cursor.load(Ordering::Acquire);
            let cur_gen = cur >> 16;
            let cur_idx = (cur & 0xFFFF) as usize;
            if cur_gen != gen48 || cur_idx >= len {
                break;
            }
            let next = Self::pack_cursor(gen48, cur_idx + 1);
            if self
                .cursor
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
                .is_err()
            {
                continue;
            }
            if catch_unwind(AssertUnwindSafe(|| call_fn(ctx as *const (), cur_idx))).is_err() {
                self.panicked.store(true, Ordering::Release);
            }
            let prev = self.remaining.fetch_sub(1, Ordering::AcqRel);
            if prev == 1 {
                let _guard = self.done_mu.lock().unwrap_or_else(|e| e.into_inner());
                self.done_cv.notify_one();
            }
        }
    }
}

/// Persistent worker pool backing parallel `DeferredClose` command-list replay.
pub(crate) struct ReplayPool {
    worker_count: usize,
    dispatch_lock: Mutex<()>,
    shared: Arc<SharedPool>,
    handles: Vec<JoinHandle<()>>,
}

impl ReplayPool {
    /// Spawns a persistent pool with `worker_count` background threads (`1..=4`).
    /// When `worker_count <= 1`, spawns zero background threads and executes inline.
    pub(crate) fn new(worker_count: usize) -> Self {
        let count = worker_count.clamp(1, 4);
        let shared = Arc::new(SharedPool::new());
        let mut handles = Vec::new();
        // Spawn `count - 1` background threads since the caller thread also participates
        // directly in work stealing (so total concurrent threads == `count`).
        let bg_workers = count.saturating_sub(1);
        for idx in 0..bg_workers {
            let pool = Arc::clone(&shared);
            let name = format!("pegasus-replay-{idx}");
            match std::thread::Builder::new().name(name).spawn(move || {
                worker_loop(&pool);
            }) {
                Ok(h) => handles.push(h),
                Err(err) => {
                    tracing::warn!(
                        worker = idx,
                        error = %err,
                        "framegraph parallel replay: failed to spawn worker thread"
                    );
                }
            }
        }
        Self {
            worker_count: handles.len() + 1,
            dispatch_lock: Mutex::new(()),
            shared,
            handles,
        }
    }

    #[inline]
    pub(crate) fn worker_count(&self) -> usize {
        self.worker_count
    }

    /// Executes `f(&mut items[i])` for every element of `items` across the persistent pool
    /// plus the calling thread, joining completely before returning.
    pub(crate) fn for_each_mut<T, F>(&self, items: &mut [T], f: &F)
    where
        T: Send,
        F: Fn(&mut T) + Sync,
    {
        if items.len() <= 1 || self.handles.is_empty() {
            for item in items {
                f(item);
            }
            return;
        }
        for chunk in items.chunks_mut(MAX_CHUNK_ITEMS) {
            self.run_chunk(chunk, f);
        }
    }

    fn run_chunk<T, F>(&self, items: &mut [T], f: &F)
    where
        T: Send,
        F: Fn(&mut T) + Sync,
    {
        struct BatchCtx<'a, T, F> {
            base: *mut T,
            func: &'a F,
        }

        fn trampoline<T, F: Fn(&mut T) + Sync>(ctx_ptr: *const (), idx: usize) {
            // SAFETY: `ctx_ptr` points to the caller's live `BatchCtx` for this generation,
            // and the atomic cursor guarantees `idx` is uniquely owned by this thread.
            unsafe {
                let ctx = &*ctx_ptr.cast::<BatchCtx<'_, T, F>>();
                let slot = &mut *ctx.base.add(idx);
                (ctx.func)(slot);
            }
        }

        let len = items.len();
        let _serial = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
        let ctx = BatchCtx {
            base: items.as_mut_ptr(),
            func: f,
        };
        let ctx_addr = (&raw const ctx) as usize;

        self.shared.remaining.store(len, Ordering::Release);
        self.shared.panicked.store(false, Ordering::Relaxed);

        let generation = {
            let mut state = self
                .shared
                .wake_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let meta = &mut state.meta;
            let mut next_gen = meta.generation.wrapping_add(1) & 0x0000_FFFF_FFFF_FFFF;
            if next_gen == 0 {
                next_gen = 1;
            }
            meta.generation = next_gen;
            meta.len = len;
            meta.call_fn = trampoline::<T, F>;
            meta.ctx = ctx_addr;
            self.shared
                .cursor
                .store(SharedPool::pack_cursor(next_gen, 0), Ordering::Release);
            if len == 2 {
                self.shared.wake_cv.notify_one();
            } else {
                self.shared.wake_cv.notify_all();
            }
            next_gen
        };

        // Caller participates directly in work stealing at zero wakeup latency.
        self.shared
            .drain_batch(generation, len, trampoline::<T, F>, ctx_addr);

        self.finish_generation(generation, len);
    }

    #[inline]
    fn finish_generation(&self, generation: u64, len: usize) {
        // Short bounded spin for sub-microsecond worker tails, then Condvar wait.
        for _ in 0..64 {
            if self.shared.remaining.load(Ordering::Acquire) == 0 {
                break;
            }
            std::hint::spin_loop();
        }
        if self.shared.remaining.load(Ordering::Acquire) != 0 {
            let mut done = self
                .shared
                .done_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            while self.shared.remaining.load(Ordering::Acquire) != 0 {
                done = self
                    .shared
                    .done_cv
                    .wait(done)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }

        // Seal cursor so any belated worker waking for `generation` exits immediately.
        self.shared
            .cursor
            .store(SharedPool::pack_cursor(generation, len), Ordering::Release);

        if self.shared.panicked.load(Ordering::Acquire) {
            tracing::error!(
                items = len,
                "framegraph parallel replay: worker caught panic during DeferredClose replay"
            );
        }
    }

    /// Launches a disjoint slice onto background replay workers WITHOUT blocking the caller
    /// thread, returning an RAII [`AsyncBatchGuard`] that guarantees all workers join before
    /// `items` can be accessed or dropped.
    ///
    /// Returns `None` when `items` is empty, exceeds `MAX_CHUNK_ITEMS`, or this pool has no
    /// background workers.
    pub(crate) fn start_async_batch<'p, 'a, T: Send>(
        &'p self,
        items: &'a mut [T],
        call_fn: fn(*const (), usize),
    ) -> Option<AsyncBatchGuard<'p, 'a, T>> {
        let len = items.len();
        if len == 0 || len > MAX_CHUNK_ITEMS || self.handles.is_empty() {
            return None;
        }
        let serial = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
        let base_addr = items.as_mut_ptr() as usize;

        self.shared.remaining.store(len, Ordering::Release);
        self.shared.panicked.store(false, Ordering::Relaxed);

        let generation = {
            let mut state = self
                .shared
                .wake_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if state.meta.shutdown {
                return None;
            }
            let meta = &mut state.meta;
            let mut next_gen = meta.generation.wrapping_add(1) & 0x0000_FFFF_FFFF_FFFF;
            if next_gen == 0 {
                next_gen = 1;
            }
            meta.generation = next_gen;
            meta.len = len;
            meta.call_fn = call_fn;
            meta.ctx = base_addr;
            self.shared
                .cursor
                .store(SharedPool::pack_cursor(next_gen, 0), Ordering::Release);
            if len == 1 {
                self.shared.wake_cv.notify_one();
            } else {
                self.shared.wake_cv.notify_all();
            }
            next_gen
        };

        Some(AsyncBatchGuard {
            pool: self,
            _serial: serial,
            generation,
            len,
            call_fn,
            base_addr,
            joined: false,
            _marker: PhantomData,
        })
    }

    /// Enqueues a background early-replay job onto idle replay workers with zero heap
    /// allocation. `on_enqueue` runs under `wake_mu` to transition the caller's state from
    /// `IDLE -> QUEUED`; `claim_fn` runs under `wake_mu` when a worker pops the job to
    /// transition `QUEUED -> RUNNING`; `mark_done_fn` runs under `early_done_mu` after
    /// `run_fn` completes so waiters never race with lifetime release.
    pub(crate) fn try_enqueue_bg(
        &self,
        key: usize,
        on_enqueue: fn(usize) -> bool,
        claim_fn: fn(usize) -> bool,
        run_fn: fn(usize),
        mark_done_fn: fn(usize),
    ) -> bool {
        if self.handles.is_empty() {
            return false;
        }
        let mut state = self
            .shared
            .wake_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if state.meta.shutdown || state.bg_queue.len() >= MAX_BG_QUEUE {
            return false;
        }
        if !on_enqueue(key) {
            return false;
        }
        state.bg_queue.push_back(BgJob {
            key,
            claim_fn,
            run_fn,
            mark_done_fn,
        });
        self.shared.wake_cv.notify_one();
        true
    }

    /// Cancels a queued background job before any worker claims it, or blocks until an
    /// in-flight worker finishes running it and releases all references to `key`.
    /// Returns `true` if cancelled before execution, `false` if already running/finished.
    pub(crate) fn cancel_or_wait_bg(
        &self,
        key: usize,
        is_running_fn: fn(usize) -> bool,
        reset_idle_fn: fn(usize),
    ) -> bool {
        {
            let mut state = self
                .shared
                .wake_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = state.bg_queue.iter().position(|job| job.key == key) {
                state.bg_queue.remove(pos);
                reset_idle_fn(key);
                return true;
            }
        }
        let mut done = self
            .shared
            .early_done_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while is_running_fn(key) {
            done = self
                .shared
                .early_done_cv
                .wait(done)
                .unwrap_or_else(|e| e.into_inner());
        }
        reset_idle_fn(key);
        false
    }
}

/// RAII join guard for a pipelined asynchronous foreground batch running on [`ReplayPool`].
///
/// Guarantees every replay worker finishes accessing the borrowed slice before the guard
/// drops (even across panics), letting `pegasus-submit` overlap `ExecuteCommandLists` of
/// chunk `k` with parallel `DeferredClose` replay of chunk `k + 1`.
pub(crate) struct AsyncBatchGuard<'p, 'a, T: Send> {
    pool: &'p ReplayPool,
    _serial: MutexGuard<'p, ()>,
    generation: u64,
    len: usize,
    call_fn: fn(*const (), usize),
    base_addr: usize,
    joined: bool,
    _marker: PhantomData<&'a mut [T]>,
}

impl<T: Send> AsyncBatchGuard<'_, '_, T> {
    /// Participates in stealing any remaining items and blocks until the batch completes.
    #[inline]
    pub(crate) fn join(mut self) {
        self.join_inner();
    }

    fn join_inner(&mut self) {
        if self.joined {
            return;
        }
        self.joined = true;
        self.pool
            .shared
            .drain_batch(self.generation, self.len, self.call_fn, self.base_addr);
        self.pool.finish_generation(self.generation, self.len);
        pegasus_framegraph::record_parallel_replay(self.len as u64);
    }
}

impl<T: Send> Drop for AsyncBatchGuard<'_, '_, T> {
    fn drop(&mut self) {
        self.join_inner();
    }
}

impl Drop for ReplayPool {
    fn drop(&mut self) {
        {
            let mut state = self
                .shared
                .wake_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            state.meta.shutdown = true;
            state.bg_queue.clear();
            self.shared.wake_cv.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(shared: &SharedPool) {
    #[cfg(windows)]
    if cpu_prio_fix_enabled() {
        use windows::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
        };
        // SAFETY: current thread's own pseudo handle.
        let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
    }
    let mut seen_gen = 0u64;
    loop {
        enum Work {
            Foreground(u64, usize, fn(*const (), usize), usize),
            Background(BgJob),
            Shutdown,
        }
        let work = {
            let mut state = shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.meta.shutdown {
                    break Work::Shutdown;
                }
                if state.meta.generation != seen_gen {
                    seen_gen = state.meta.generation;
                    break Work::Foreground(
                        state.meta.generation,
                        state.meta.len,
                        state.meta.call_fn,
                        state.meta.ctx,
                    );
                }
                if let Some(job) = state.bg_queue.pop_front() {
                    if (job.claim_fn)(job.key) {
                        break Work::Background(job);
                    }
                    continue;
                }
                state = shared
                    .wake_cv
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
            }
        };
        match work {
            Work::Shutdown => return,
            Work::Foreground(gen_now, len, call_fn, ctx) => {
                shared.drain_batch(gen_now, len, call_fn, ctx);
            }
            Work::Background(job) => {
                if catch_unwind(AssertUnwindSafe(|| (job.run_fn)(job.key))).is_err() {
                    tracing::error!(
                        key = format_args!("{:#x}", job.key),
                        "early replay: worker caught panic during background CmdStream materialize"
                    );
                }
                let _done = shared
                    .early_done_mu
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                (job.mark_done_fn)(job.key);
                shared.early_done_cv.notify_all();
            }
        }
    }
}

static GLOBAL_POOL: OnceLock<ReplayPool> = OnceLock::new();

fn global_pool() -> &'static ReplayPool {
    GLOBAL_POOL.get_or_init(|| {
        let count = configured_worker_count();
        let pool = ReplayPool::new(count);
        tracing::info!(
            workers = pool.worker_count(),
            prio_elevated = cpu_prio_fix_enabled(),
            "framegraph: parallel DeferredClose replay pool ready (PEGASUS_FG_PARALLEL_REPLAY=1)"
        );
        pool
    })
}

/// Starts a pipelined asynchronous replay batch on the global persistent replay pool.
pub(crate) fn start_deferred_batch<'a, T: Send>(
    items: &'a mut [T],
    call_fn: fn(*const (), usize),
) -> Option<AsyncBatchGuard<'static, 'a, T>> {
    if items.is_empty() || !pegasus_framegraph::parallel_replay_enabled() {
        return None;
    }
    let pool = global_pool();
    if pool.worker_count() <= 1 {
        return None;
    }
    pool.start_async_batch(items, call_fn)
}

/// Schedules a background early-replay job on the global persistent replay pool.
pub(crate) fn enqueue_early_replay(
    key: usize,
    on_enqueue: fn(usize) -> bool,
    claim_fn: fn(usize) -> bool,
    run_fn: fn(usize),
    mark_done_fn: fn(usize),
) -> bool {
    if !pegasus_framegraph::parallel_replay_enabled() {
        return false;
    }
    let pool = global_pool();
    if pool.worker_count() <= 1 {
        return false;
    }
    pool.try_enqueue_bg(key, on_enqueue, claim_fn, run_fn, mark_done_fn)
}

/// Cancels or waits for an early-replay job on the global persistent replay pool.
pub(crate) fn cancel_or_wait_early_replay(
    key: usize,
    is_running_fn: fn(usize) -> bool,
    reset_idle_fn: fn(usize),
) -> bool {
    let Some(pool) = GLOBAL_POOL.get() else {
        reset_idle_fn(key);
        return true;
    };
    pool.cancel_or_wait_bg(key, is_running_fn, reset_idle_fn)
}

/// Returns `true` when `batch_len` disjoint `DeferredClose` items carrying `total_cmds`
/// captured commands should fan out across the persistent replay worker pool.
#[inline]
pub(crate) fn should_fan_out(batch_len: usize, total_cmds: usize) -> bool {
    if batch_len < 2 || !pegasus_framegraph::parallel_replay_enabled() {
        return false;
    }
    total_cmds >= PARALLEL_MIN_CMDS || batch_len >= PARALLEL_MIN_LISTS_ANY_SIZE
}

/// Fans out `f` over disjoint `items` using the persistent replay pool and records
/// Phase 3 telemetry counters.
pub(crate) fn run_deferred_batch<T, F>(items: &mut [T], f: F)
where
    T: Send,
    F: Fn(&mut T) + Sync,
{
    if items.len() < 2 {
        for item in items {
            f(item);
        }
        return;
    }
    let pool = global_pool();
    if pool.worker_count() <= 1 {
        for item in items {
            f(item);
        }
        return;
    }
    pool.for_each_mut(items, &f);
    pegasus_framegraph::record_parallel_replay(items.len() as u64);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn replay_pool_stress_processes_every_item_exactly_once_in_parallel() {
        let pool = ReplayPool::new(4);
        assert_eq!(pool.worker_count(), 4);

        // Run 200 back-to-back batches of varying sizes (including 1, 2, 3, 8, 32).
        for round in 0u64..200 {
            let len = match round % 5 {
                0 => 1,
                1 => 2,
                2 => 4,
                3 => 8,
                _ => 32,
            };
            let mut items: Vec<(u64, u64)> = (0..len).map(|i| (round * 100 + i, 0)).collect();
            let touched = AtomicU64::new(0);
            pool.for_each_mut(&mut items, &|(input, output)| {
                // Deterministic CPU work to encourage multi-worker overlap.
                let mut acc = *input ^ 0x9E37_79B9_7F4A_7C15;
                for _ in 0..64 {
                    acc = acc.wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(13);
                }
                *output = acc;
                touched.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(touched.load(Ordering::Relaxed), len);
            for (i, (input, output)) in items.iter().enumerate() {
                let mut expected = (*input) ^ 0x9E37_79B9_7F4A_7C15;
                for _ in 0..64 {
                    expected = expected.wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(13);
                }
                assert_eq!(*output, expected, "mismatch at round {round} item {i}");
            }
        }
    }

    #[test]
    fn replay_pool_recovers_without_deadlock_when_item_panics() {
        let pool = ReplayPool::new(3);
        let mut items = vec![1u32, 2, 3, 4, 5, 6];
        let done = AtomicUsize::new(0);
        pool.for_each_mut(&mut items, &|slot| {
            if *slot == 3 {
                panic!("simulated replay fault");
            }
            *slot *= 10;
            done.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(done.load(Ordering::Relaxed), 5);
        assert_eq!(items, vec![10, 20, 3, 40, 50, 60]);

        // Subsequent batch on the same pool must still succeed cleanly.
        let mut next = vec![1u32, 2, 3, 4];
        pool.for_each_mut(&mut next, &|slot| *slot += 1);
        assert_eq!(next, vec![2, 3, 4, 5]);
    }

    #[test]
    fn single_worker_pool_executes_inline_with_zero_threads() {
        let pool = ReplayPool::new(1);
        assert_eq!(pool.worker_count(), 1);
        assert!(pool.handles.is_empty());
        let mut items = vec![10u32, 20, 30];
        pool.for_each_mut(&mut items, &|v| *v += 5);
        assert_eq!(items, vec![15, 25, 35]);
        assert!(
            pool.start_async_batch(&mut items, |_, _| {}).is_none(),
            "single-worker pool must not start async batches"
        );
    }

    #[test]
    fn async_batch_guard_overlaps_and_joins_on_drop_and_explicit_join() {
        fn add_ten(base: *const (), idx: usize) {
            // SAFETY: test slice is pinned for the guard's lifetime.
            unsafe {
                let slot = &mut *(base as *mut u32).add(idx);
                *slot += 10;
            }
        }

        let pool = ReplayPool::new(3);
        for round in 0..50 {
            let mut items: Vec<u32> = (0..16).map(|i| round * 100 + i).collect();
            {
                let guard = pool
                    .start_async_batch(&mut items, add_ten)
                    .expect("multi-worker pool starts async batch");
                // Simulate concurrent caller work (`ExecuteCommandLists`).
                std::hint::spin_loop();
                if round % 2 == 0 {
                    guard.join();
                }
            }
            for (i, &val) in items.iter().enumerate() {
                assert_eq!(val, round * 100 + i as u32 + 10);
            }
        }

        // Single-item async prefetch must also complete cleanly.
        let mut single = [42u32];
        pool.start_async_batch(&mut single, add_ten)
            .expect("single-item prefetch")
            .join();
        assert_eq!(single, [52]);
    }

    #[test]
    fn bg_early_replay_runs_cancels_and_recovers_from_panic_without_deadlock() {
        use std::sync::atomic::AtomicU8;

        const IDLE: u8 = 0;
        const QUEUED: u8 = 1;
        const RUNNING: u8 = 2;
        const DONE: u8 = 3;

        struct FakeItem {
            state: AtomicU8,
            ran: AtomicUsize,
            should_panic: bool,
        }

        fn on_enqueue(key: usize) -> bool {
            let item = unsafe { &*(key as *const FakeItem) };
            item.state
                .compare_exchange(IDLE, QUEUED, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        }
        fn claim(key: usize) -> bool {
            let item = unsafe { &*(key as *const FakeItem) };
            item.state
                .compare_exchange(QUEUED, RUNNING, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        }
        fn run(key: usize) {
            let item = unsafe { &*(key as *const FakeItem) };
            if item.should_panic {
                panic!("simulated early replay panic");
            }
            item.ran.fetch_add(1, Ordering::Relaxed);
        }
        fn mark_done(key: usize) {
            let item = unsafe { &*(key as *const FakeItem) };
            item.state.store(DONE, Ordering::Release);
        }
        fn is_running(key: usize) -> bool {
            let item = unsafe { &*(key as *const FakeItem) };
            item.state.load(Ordering::Acquire) == RUNNING
        }
        fn reset_idle(key: usize) {
            let item = unsafe { &*(key as *const FakeItem) };
            item.state.store(IDLE, Ordering::Release);
        }

        let pool = ReplayPool::new(3);
        let items: Vec<FakeItem> = (0..32)
            .map(|i| FakeItem {
                state: AtomicU8::new(IDLE),
                ran: AtomicUsize::new(0),
                should_panic: i == 7,
            })
            .collect();

        for item in &items {
            let key = std::ptr::from_ref(item) as usize;
            assert!(pool.try_enqueue_bg(key, on_enqueue, claim, run, mark_done));
        }

        // Wait or cancel every item; none may deadlock, and every item returns to IDLE.
        for item in &items {
            let key = std::ptr::from_ref(item) as usize;
            let st = item.state.load(Ordering::Acquire);
            if st == DONE {
                reset_idle(key);
            } else if st != IDLE {
                let _ = pool.cancel_or_wait_bg(key, is_running, reset_idle);
            }
            assert_eq!(item.state.load(Ordering::Acquire), IDLE);
            assert!(item.ran.load(Ordering::Relaxed) <= 1);
        }

        // Subsequent job after the simulated panic must still execute cleanly.
        let probe = FakeItem {
            state: AtomicU8::new(IDLE),
            ran: AtomicUsize::new(0),
            should_panic: false,
        };
        let key = std::ptr::from_ref(&probe) as usize;
        assert!(pool.try_enqueue_bg(key, on_enqueue, claim, run, mark_done));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while probe.state.load(Ordering::Acquire) != DONE {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for bg job"
            );
            std::thread::yield_now();
        }
        assert_eq!(probe.ran.load(Ordering::Relaxed), 1);
        reset_idle(key);
    }
}
