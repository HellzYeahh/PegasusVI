//! Phase 3 Persistent Parallel `DeferredClose` Replay Worker Pool (`omnissiah_parallel`).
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

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;

/// Maximum items per atomic 16-bit-indexed dispatch chunk.
const MAX_CHUNK_ITEMS: usize = 0xFFFE;

/// Minimum total `StreamCmd`s across `>= 2` items before waking replay workers (unless the
/// batch contains `>= PARALLEL_MIN_LISTS_ANY_SIZE` lists where driver `Close()` cost dominates).
pub(crate) const PARALLEL_MIN_CMDS: usize = 96;

/// Always parallelize batches with at least this many disjoint `DeferredClose` lists
/// regardless of per-list command count to overlap driver `ID3D12GraphicsCommandList::Close()`.
pub(crate) const PARALLEL_MIN_LISTS_ANY_SIZE: usize = 4;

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

struct SharedPool {
    wake_mu: Mutex<BatchMeta>,
    wake_cv: Condvar,
    done_mu: Mutex<()>,
    done_cv: Condvar,
    /// Packed `(generation_48 << 16) | next_idx_16`.
    cursor: AtomicU64,
    remaining: AtomicUsize,
    panicked: AtomicBool,
}

impl SharedPool {
    fn new() -> Self {
        Self {
            wake_mu: Mutex::new(BatchMeta::default()),
            wake_cv: Condvar::new(),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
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
                        "omnissiah parallel replay: failed to spawn worker thread"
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
            let mut meta = self
                .shared
                .wake_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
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
                "omnissiah parallel replay: worker caught panic during DeferredClose replay"
            );
        }
    }
}

impl Drop for ReplayPool {
    fn drop(&mut self) {
        {
            let mut meta = self
                .shared
                .wake_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            meta.shutdown = true;
            self.shared.wake_cv.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(shared: &SharedPool) {
    let mut seen_gen = 0u64;
    loop {
        let (gen_now, len, call_fn, ctx) = {
            let mut meta = shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            while meta.generation == seen_gen && !meta.shutdown {
                meta = shared.wake_cv.wait(meta).unwrap_or_else(|e| e.into_inner());
            }
            if meta.shutdown {
                return;
            }
            seen_gen = meta.generation;
            (meta.generation, meta.len, meta.call_fn, meta.ctx)
        };
        shared.drain_batch(gen_now, len, call_fn, ctx);
    }
}

static GLOBAL_POOL: OnceLock<ReplayPool> = OnceLock::new();

fn global_pool() -> &'static ReplayPool {
    GLOBAL_POOL.get_or_init(|| {
        let count = configured_worker_count();
        let pool = ReplayPool::new(count);
        tracing::info!(
            workers = pool.worker_count(),
            "omnissiah: parallel DeferredClose replay pool ready (PEGASUS_FG_PARALLEL_REPLAY=1)"
        );
        pool
    })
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
    }
}
