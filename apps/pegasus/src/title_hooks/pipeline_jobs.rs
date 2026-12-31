//! Clean-room gameplay PSO job isolation (`apps/pegasus/src/title_hooks/pipeline_jobs.rs`).
//!
//! In retail `game_scarlett_master.exe` (`b99f876b74d4a77f`), asynchronous PSO creation
//! jobs are backed by a fixed 32-record static pool (`0x075E_7F80..0x075E_8D80`, `0x70`
//! bytes per `sysDependency` record) posted to RAGE Queue 1 (`0x00F9_FBC0`). During active
//! gameplay, RAGE allows Queue-0 frame workers to steal Queue-1 jobs, and saturating the
//! 32-record cap stalls recording threads inside `pop_pso_record` (`0x00F9_FBD0`).
//!
//! This hook cleanly separates the two phases:
//! - **Loading Screens (`!pegasus_gpu::pipeline::gameplay_active()`):** Passes straight
//!   through to stock RAGE Queue 1 for maximum boot throughput.
//! - **Live Gameplay (`gameplay_active()`):** Routes new PSO records to an unbounded host
//!   record pool executed by dedicated `THREAD_PRIORITY_BELOW_NORMAL` background workers
//!   (with `>= 8 MiB` stack — `64 MiB` reserved on NVIDIA — and verified RAGE TLS + MXCSR
//!   initialization). Queue-0 frame workers never steal a slow driver PSO compile, and
//!   recording threads never block on a 32-record cap.
//! - **Synchronous Wait (`wait_for_pso_jobs`, `0x0580_44A0`):** Preserves `activity.wtf`
//!   G1a (`0` dropped draws) by boosting isolated workers to `THREAD_PRIORITY_NORMAL`
//!   (priority inheritance) and letting the waiting thread assist-drain queued host jobs
//!   before waiting for in-flight completion.
//!
//! Every retail RVA and prologue/call-site byte sequence is verified atomically before a
//! single byte is patched (fail-closed no-op on mismatch or unknown build).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use pegasus_game::hooks::{CallSite, Function};
use windows_sys::Win32::Foundation::{CloseHandle, DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
    THREAD_PRIORITY_NORMAL,
};

use crate::title_mem::{
    TitleImage, TrampolineSlot, title_tls_block, unpoison_mutex, verify_call_site,
    verify_function_prologues,
};

/// Retail `game_scarlett_master.exe` BLAKE3 verified against local retail PE bytes.
const RETAIL_BUILD_BLAKE3: &str =
    "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Size and alignment of one RAGE `sysDependency` PSO job record (`0x70` = 112 bytes).
pub(crate) const PSO_RECORD_BYTES: usize = 0x70;
const PSO_RECORD_ALIGN: usize = 16;

/// Retail static 32-record PSO job pool boundaries (`32 * 0x70 = 0xE00` bytes).
const STATIC_POOL_START_RVA: usize = 0x075E_7F80;
const STATIC_POOL_END_RVA: usize = 0x075E_8D80;

/// RAGE static TLS offsets initialized on PSO worker threads (verified via `llvm-objdump`
/// on `0x142215EA0`, `0x14221C1F0`, and `0x142479760`).
const TLS_ALLOCATOR_OFFSET: usize = 0x410;
const TLS_POOL_ID_OFFSET: usize = 0x534;

/// Worker stack reservation: `8 MiB` minimum (`0x142479760` runs `_alloca(0x32000)` = 200 KiB),
/// expanded to `64 MiB` reserved on NVIDIA adapters for deep `nvgpucomp64.dll` compilation stacks.
const WORKER_STACK_DEFAULT_BYTES: usize = 8 << 20;
const WORKER_STACK_NVIDIA_BYTES: usize = 64 << 20;

/// Verified retail `pop_pso_record` (`0x140F9FBD0`): 9-byte prologue, zero RIP-relative ops.
const POP_PSO_RECORD: Function = Function {
    rva: 0x00F9_FBD0,
    entry: &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28],
    rip_fixups: &[],
};

/// Verified retail `post_pso_job` body (`0x140F9FBC0`): `mov byte ptr [rcx+0xd], 0x10; jmp 0x1450F6BB0`.
/// Left unpatched so loading-screen static records pass straight through to stock Queue 1.
const POST_PSO_JOB_RVA: usize = 0x00F9_FBC0;
const POST_PSO_JOB_BODY: &[u8] = &[0xC6, 0x41, 0x0D, 0x10, 0xE9, 0xE7, 0x6F, 0x15, 0x04];

/// All 3 retail call sites invoking `post_pso_job` (`0x140F9FBC0`).
const POST_CALL_SITES: [(&str, CallSite); 3] = [
    (
        "post_pso_job_graphics",
        CallSite {
            rva: 0x00B5_AC21,
            bytes: [0xE8, 0x9A, 0x4F, 0x44, 0x00],
        },
    ),
    (
        "post_pso_job_compute",
        CallSite {
            rva: 0x00F9_F863,
            bytes: [0xE8, 0x58, 0x03, 0x00, 0x00],
        },
    ),
    (
        "post_pso_job_batch",
        CallSite {
            rva: 0x0248_0149,
            bytes: [0xE8, 0x72, 0xFA, 0xB1, 0xFE],
        },
    ),
];

/// Verified retail `free_pso_record` (`0x140699390`): 15-byte prologue, zero RIP-relative ops.
const FREE_PSO_RECORD: Function = Function {
    rva: 0x0069_9390,
    entry: &[
        0x48, 0x83, 0xEC, 0x28, 0x48, 0x8D, 0x44, 0x24, 0x20, 0x48, 0x89, 0x08, 0x48, 0x89, 0xC1,
    ],
    rip_fixups: &[],
};

/// Verified retail `wait_for_pso_jobs` (`0x1458044A0`): 10-byte prologue with RIP-rel disp32 at +6.
const WAIT_FOR_PSO_JOBS: Function = Function {
    rva: 0x0580_44A0,
    entry: &[0x48, 0x83, 0xEC, 0x28, 0x8B, 0x05, 0x06, 0x4A, 0xDE, 0x01],
    rip_fixups: &[6],
};

/// Verified retail MXCSR FTZ/DAZ helper (`0x1443A42E0`): sets bits `0x8900` in MXCSR.
const MXCSR_INIT_RVA: usize = 0x043A_42E0;
const MXCSR_INIT_BYTES: &[u8] = &[
    0x50, 0xC5, 0xF8, 0xAE, 0x5C, 0x24, 0x04, 0xB8, 0x00, 0x89, 0x00, 0x00,
];

/// 16-byte aligned host PSO job record matching RAGE's 112-byte `sysDependency` footprint.
#[repr(C, align(16))]
pub(crate) struct AlignedPsoRecord {
    pub(crate) bytes: [u8; PSO_RECORD_BYTES],
}

const _: () = assert!(size_of::<AlignedPsoRecord>() == PSO_RECORD_BYTES);
const _: () = assert!(align_of::<AlignedPsoRecord>() == PSO_RECORD_ALIGN);

/// Pure env-switch parser for `PEGASUS_PIPELINE_JOBS` (default ON unless `0`/`off`/`false`/`no`).
pub(crate) fn enabled_from_env(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Pure worker stack reservation policy for `pegasus-rage-pso-*` threads:
/// - Always reserves at least `8 MiB` (`0x142479760` runs `_alloca(0x32000)`).
/// - Unset env: reserves `64 MiB` strictly on NVIDIA or Wine adapters; `8 MiB` on native
///   non-NVIDIA (AMD / Intel) adapters.
/// - Explicit `PEGASUS_WORKER_STACK_MB > 0`: honors requested size clamped to `8..=1024 MiB`.
/// - Explicit `PEGASUS_WORKER_STACK_MB = 0`: uses the `8 MiB` RAGE safety floor.
pub(crate) fn worker_stack_bytes_for(
    wanted_mb: Option<usize>,
    on_wine: bool,
    is_nvidia: bool,
) -> usize {
    let bytes = match wanted_mb {
        Some(mb) if mb > 0 => mb.min(1024) << 20,
        Some(_) => WORKER_STACK_DEFAULT_BYTES,
        None if on_wine || is_nvidia => WORKER_STACK_NVIDIA_BYTES,
        None => WORKER_STACK_DEFAULT_BYTES,
    };
    bytes.max(WORKER_STACK_DEFAULT_BYTES)
}

/// Checks whether `record_addr` lies inside retail RAGE's static 32-record PSO pool.
#[inline]
pub(crate) const fn is_static_record(record_addr: usize, image_base: usize) -> bool {
    let start = image_base.wrapping_add(STATIC_POOL_START_RVA);
    let end = image_base.wrapping_add(STATIC_POOL_END_RVA);
    record_addr >= start && record_addr < end
}

/// Pure, lock-safe unbounded host PSO job pool with waiter-assisted drain and
/// priority-inheritance reference counting (unit-tested independently of the title PE).
pub(crate) struct IsolatedJobPool {
    state: Mutex<PoolState>,
    has_work: Condvar,
    drained: Condvar,
}

#[derive(Default)]
struct PoolState {
    /// Queued host records awaiting execution by an isolated worker or assisting waiter.
    queue: VecDeque<usize>,
    /// Reusable heap-allocated `AlignedPsoRecord` raw pointers (unbounded growth, zero 32-cap).
    free_list: Vec<usize>,
    /// Total allocated host records (for diagnostics & leak-free unit tests).
    allocated_total: usize,
    /// Number of host records currently checked out (`pop` -> `free`, including queued + running).
    in_flight: usize,
    /// Active synchronous waiters inside `wait_for_pso_jobs` requesting priority boost.
    active_waiters: usize,
    /// Shutdown signal (used in unit tests to cleanly join worker threads).
    shutdown: bool,
}

impl IsolatedJobPool {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(PoolState::default()),
            has_work: Condvar::new(),
            drained: Condvar::new(),
        }
    }

    /// Allocates or reuses a zeroed 16-byte-aligned 112-byte host record and increments
    /// `in_flight` (never blocks on a 32-record cap).
    pub(crate) fn pop_record(&self) -> usize {
        let mut s = unpoison_mutex(&self.state);
        s.in_flight += 1;
        let ptr = match s.free_list.pop() {
            Some(reused) => reused,
            None => {
                s.allocated_total += 1;
                let boxed = Box::new(AlignedPsoRecord {
                    bytes: [0u8; PSO_RECORD_BYTES],
                });
                Box::into_raw(boxed) as usize
            }
        };
        drop(s);
        // SAFETY: `ptr` came from `Box::into_raw(Box<AlignedPsoRecord>)` and is exclusively owned.
        unsafe { std::ptr::write_bytes(ptr as *mut u8, 0, PSO_RECORD_BYTES) };
        ptr
    }

    /// Enqueues a populated host record for background worker execution, also waking any
    /// synchronous `wait_all()` waiter parked on `self.drained` so waiter-assisted draining
    /// runs immediately even if zero background workers are available.
    pub(crate) fn post_job(&self, record_addr: usize) {
        let wake_waiters = {
            let mut s = unpoison_mutex(&self.state);
            s.queue.push_back(record_addr);
            s.active_waiters > 0
        };
        self.has_work.notify_one();
        if wake_waiters {
            self.drained.notify_all();
        }
    }

    /// Blocks a worker until a queued host record arrives, or returns `None` on shutdown.
    pub(crate) fn worker_take(&self) -> Option<usize> {
        let mut s = unpoison_mutex(&self.state);
        loop {
            if let Some(rec) = s.queue.pop_front() {
                return Some(rec);
            }
            if s.shutdown {
                return None;
            }
            s = self
                .has_work
                .wait(s)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    /// Returns a completed host record to the free list, decrements `in_flight`, and wakes
    /// any synchronous waiters once all host jobs have drained. Rejects null or unaligned
    /// pointers defensively so corrupt addresses can never poison `free_list`.
    pub(crate) fn free_record(&self, record_addr: usize) {
        if record_addr == 0 || !record_addr.is_multiple_of(PSO_RECORD_ALIGN) {
            return;
        }
        let mut s = unpoison_mutex(&self.state);
        s.free_list.push(record_addr);
        s.in_flight = s.in_flight.saturating_sub(1);
        let now_empty = s.in_flight == 0;
        drop(s);
        if now_empty {
            self.drained.notify_all();
        }
    }

    /// Synchronously waits for all queued and in-flight host jobs to finish:
    /// 1. Invokes `on_boost(true)` when transitioning `active_waiters: 0 -> 1` (priority inheritance).
    /// 2. Assists by popping and running queued jobs directly on the waiting thread (`run_job`).
    /// 3. Waits on `drained` until every running worker completes `free_record`.
    /// 4. Invokes `on_boost(false)` when the last waiter exits (`active_waiters: 1 -> 0`).
    pub(crate) fn wait_all(
        &self,
        mut on_boost: impl FnMut(bool),
        mut run_job: impl FnMut(usize),
    ) -> usize {
        let mut assisted = 0usize;
        let should_boost = {
            let mut s = unpoison_mutex(&self.state);
            if s.in_flight == 0 {
                return 0;
            }
            s.active_waiters += 1;
            s.active_waiters == 1
        };
        if should_boost {
            on_boost(true);
        }

        loop {
            let next_queued = {
                let mut s = unpoison_mutex(&self.state);
                s.queue.pop_front()
            };
            if let Some(rec) = next_queued {
                assisted += 1;
                run_job(rec);
                continue;
            }
            let mut s = unpoison_mutex(&self.state);
            if s.in_flight == 0 {
                break;
            }
            if !s.queue.is_empty() {
                continue;
            }
            s = self
                .drained
                .wait(s)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if s.in_flight == 0 {
                break;
            }
        }

        let should_unboost = {
            let mut s = unpoison_mutex(&self.state);
            s.active_waiters = s.active_waiters.saturating_sub(1);
            s.active_waiters == 0
        };
        if should_unboost {
            on_boost(false);
        }
        assisted
    }

    #[cfg(test)]
    fn shutdown_and_reclaim(&self) {
        let ptrs: Vec<usize> = {
            let mut s = unpoison_mutex(&self.state);
            s.shutdown = true;
            std::mem::take(&mut s.free_list)
        };
        self.has_work.notify_all();
        self.drained.notify_all();
        for ptr in ptrs {
            // SAFETY: every pointer in `free_list` was allocated by `Box::into_raw` in `pop_record`.
            unsafe {
                drop(Box::from_raw(ptr as *mut AlignedPsoRecord));
            }
        }
    }

    #[cfg(test)]
    fn stats(&self) -> (usize, usize, usize) {
        let s = unpoison_mutex(&self.state);
        (s.allocated_total, s.in_flight, s.free_list.len())
    }
}

struct OwnedThreadHandle(HANDLE);
// SAFETY: Win32 duplicated thread HANDLEs are process-wide kernel handles usable from any thread.
unsafe impl Send for OwnedThreadHandle {}
// SAFETY: Synchronized via `WORKER_HANDLES` mutex.
unsafe impl Sync for OwnedThreadHandle {}

impl Drop for OwnedThreadHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: Valid duplicated Win32 thread handle owned exclusively by this wrapper.
            unsafe {
                CloseHandle(self.0);
            }
        }
    }
}

#[derive(Default)]
struct WorkerHandlesState {
    boosted: bool,
    handles: Vec<OwnedThreadHandle>,
}

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static POP_ORIG: TrampolineSlot = TrampolineSlot::empty();
static FREE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static WAIT_ORIG: TrampolineSlot = TrampolineSlot::empty();
static CAPTURED_TLS_ALLOCATOR: AtomicUsize = AtomicUsize::new(0);
static WORKERS_STARTED: AtomicBool = AtomicBool::new(false);
static WORKER_HANDLES: Mutex<WorkerHandlesState> = Mutex::new(WorkerHandlesState {
    boosted: false,
    handles: Vec::new(),
});
static HOST_POOL: OnceLock<Arc<IsolatedJobPool>> = OnceLock::new();

static STAT_ISOLATED_JOBS: AtomicU64 = AtomicU64::new(0);
static STAT_PASSTHROUGH_JOBS: AtomicU64 = AtomicU64::new(0);
static STAT_WAIT_ASSISTED: AtomicU64 = AtomicU64::new(0);
static STAT_PRIORITY_BOOSTS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn host_pool() -> &'static Arc<IsolatedJobPool> {
    HOST_POOL.get_or_init(|| Arc::new(IsolatedJobPool::new()))
}

fn duplicate_current_thread_handle() -> Option<OwnedThreadHandle> {
    let mut dup: HANDLE = std::ptr::null_mut();
    // SAFETY: Standard Win32 `DuplicateHandle` on current process/thread pseudo-handles.
    let ok = unsafe {
        let proc = GetCurrentProcess();
        let cur = GetCurrentThread();
        DuplicateHandle(proc, cur, proc, &mut dup, 0, 0, DUPLICATE_SAME_ACCESS)
    };
    (ok != 0 && !dup.is_null()).then_some(OwnedThreadHandle(dup))
}

fn set_workers_boosted(boosted: bool) {
    let prio = if boosted {
        STAT_PRIORITY_BOOSTS.fetch_add(1, Ordering::Relaxed);
        THREAD_PRIORITY_NORMAL
    } else {
        THREAD_PRIORITY_BELOW_NORMAL
    };
    let mut state = unpoison_mutex(&WORKER_HANDLES);
    state.boosted = boosted;
    for h in &state.handles {
        // SAFETY: Valid duplicated Win32 thread handle.
        unsafe {
            let _ = SetThreadPriority(h.0, prio);
        }
    }
}

fn register_worker_and_apply_initial_priority() {
    let handle = duplicate_current_thread_handle();
    let mut state = unpoison_mutex(&WORKER_HANDLES);
    let initial_prio = if state.boosted {
        THREAD_PRIORITY_NORMAL
    } else {
        THREAD_PRIORITY_BELOW_NORMAL
    };
    // SAFETY: Synchronized under `WORKER_HANDLES` with `set_workers_boosted` so a worker
    // completing startup during an active `wait_for_pso_jobs` inherits NORMAL priority and
    // receives the matching drop back to BELOW_NORMAL when the wait completes.
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), initial_prio);
    }
    if let Some(h) = handle {
        state.handles.push(h);
    }
}

fn init_worker_rage_tls(img: TitleImage) {
    let tls = title_tls_block();
    if tls != 0 {
        let alloc_ptr = CAPTURED_TLS_ALLOCATOR.load(Ordering::Acquire);
        if alloc_ptr != 0 {
            // SAFETY: Title static TLS block has RAGE allocator pointer at `+0x410`.
            unsafe {
                TitleImage::write::<usize>(tls + TLS_ALLOCATOR_OFFSET, alloc_ptr);
            }
        }
        // SAFETY: Title static TLS block has RAGE job pool_id (`u32`) at `+0x534`; set pool 1.
        unsafe {
            TitleImage::write::<u32>(tls + TLS_POOL_ID_OFFSET, 1);
        }
    }
    // SAFETY: Verified retail MXCSR FTZ/DAZ setup helper (`0x1443A42E0`).
    unsafe {
        let set_mxcsr: extern "system" fn() = img.fn_at(MXCSR_INIT_RVA);
        set_mxcsr();
    }
}

#[inline]
unsafe fn execute_pso_record(record_addr: usize) {
    // SAFETY: RAGE `sysDependency` record stores callback `extern "system" fn(*mut u8) -> u8` at `+0x00`.
    let callback_ptr = unsafe { TitleImage::read::<usize>(record_addr) };
    if callback_ptr == 0 {
        host_pool().free_record(record_addr);
        return;
    }
    let callback: extern "system" fn(usize) -> u8 = unsafe { std::mem::transmute(callback_ptr) };
    let _ = callback(record_addr);
}

fn ensure_workers_started() {
    if WORKERS_STARTED.load(Ordering::Acquire) {
        return;
    }
    if WORKERS_STARTED
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let base = IMAGE_BASE.load(Ordering::Acquire);
    let img = TitleImage::new(base);
    let pool = Arc::clone(host_pool());
    let logical = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    let worker_count = (logical / 4).clamp(2, 4);
    let wanted_mb = pegasus_core::env::var("PEGASUS_WORKER_STACK_MB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok());
    let (on_wine, is_nvidia) = pegasus_gpu::pipeline::compile_host_flags();
    let stack_bytes = worker_stack_bytes_for(wanted_mb, on_wine, is_nvidia);

    for idx in 0..worker_count {
        let pool_ref = Arc::clone(&pool);
        let spawned = std::thread::Builder::new()
            .name(format!("pegasus-rage-pso-{idx}"))
            .stack_size(stack_bytes)
            .spawn(move || {
                register_worker_and_apply_initial_priority();
                init_worker_rage_tls(img);
                let mut tls_synced = CAPTURED_TLS_ALLOCATOR.load(Ordering::Acquire) != 0;
                while let Some(rec) = pool_ref.worker_take() {
                    if !tls_synced {
                        let alloc = CAPTURED_TLS_ALLOCATOR.load(Ordering::Acquire);
                        if alloc != 0 {
                            let tls = title_tls_block();
                            if tls != 0 {
                                // SAFETY: Propagate captured RAGE allocator pointer into worker TLS.
                                unsafe {
                                    TitleImage::write::<usize>(tls + TLS_ALLOCATOR_OFFSET, alloc);
                                }
                            }
                            tls_synced = true;
                        }
                    }
                    // SAFETY: Record was populated by RAGE's verified PSO job submitter.
                    unsafe { execute_pso_record(rec) };
                }
            });
        if let Err(err) = spawned {
            tracing::warn!(worker = idx, %err, "pipeline_jobs: failed spawning isolated PSO worker");
        }
    }
    tracing::info!(
        workers = worker_count,
        stack_mib = stack_bytes >> 20,
        "pipeline_jobs: started isolated gameplay PSO workers"
    );
}

#[inline]
fn capture_caller_tls_allocator() {
    if CAPTURED_TLS_ALLOCATOR.load(Ordering::Relaxed) != 0 {
        return;
    }
    let tls = title_tls_block();
    if tls != 0 {
        // SAFETY: Title thread's static TLS block holds RAGE's allocator pointer at `+0x410`.
        let alloc = unsafe { TitleImage::read::<usize>(tls + TLS_ALLOCATOR_OFFSET) };
        if alloc != 0 {
            let _ = CAPTURED_TLS_ALLOCATOR.compare_exchange(
                0,
                alloc,
                Ordering::Release,
                Ordering::Relaxed,
            );
        }
    }
}

extern "system" fn hook_pop_pso_record() -> usize {
    capture_caller_tls_allocator();
    if !pegasus_gpu::pipeline::gameplay_active() {
        // Loading screen: preserve full RAGE Queue-1 static pool throughput.
        // SAFETY: Matches verified 0-arg `pop_pso_record` (`0x140F9FBD0`).
        let orig: extern "system" fn() -> usize = unsafe { POP_ORIG.load_fn() };
        return orig();
    }
    ensure_workers_started();
    host_pool().pop_record()
}

extern "system" fn hook_post_pso_job(record_addr: usize) {
    let base = IMAGE_BASE.load(Ordering::Acquire);
    if is_static_record(record_addr, base) {
        STAT_PASSTHROUGH_JOBS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Unpatched retail `post_pso_job` (`0x140F9FBC0`), 1-arg `extern "system"`.
        let orig: extern "system" fn(usize) =
            unsafe { TitleImage::new(base).fn_at(POST_PSO_JOB_RVA) };
        orig(record_addr);
        return;
    }
    capture_caller_tls_allocator();
    ensure_workers_started();
    STAT_ISOLATED_JOBS.fetch_add(1, Ordering::Relaxed);
    host_pool().post_job(record_addr);
}

extern "system" fn hook_free_pso_record(record_addr: usize) {
    if record_addr == 0 {
        return;
    }
    let base = IMAGE_BASE.load(Ordering::Acquire);
    if is_static_record(record_addr, base) {
        // SAFETY: Matches verified 1-arg `free_pso_record` (`0x140699390`).
        let orig: extern "system" fn(usize) = unsafe { FREE_ORIG.load_fn() };
        orig(record_addr);
        return;
    }
    if !record_addr.is_multiple_of(PSO_RECORD_ALIGN) {
        tracing::warn!(
            addr = format_args!("{record_addr:#x}"),
            "pipeline_jobs: ignoring unaligned non-static record in hook_free_pso_record"
        );
        return;
    }
    host_pool().free_record(record_addr);
}

extern "system" fn hook_wait_for_pso_jobs() {
    // 1. Drain any stock Queue-1 static PSO jobs (e.g., stragglers from loading screen).
    // SAFETY: Matches verified 0-arg `wait_for_pso_jobs` (`0x1458044A0`).
    let orig: extern "system" fn() = unsafe { WAIT_ORIG.load_fn() };
    orig();

    // 2. Drain isolated gameplay host jobs with priority inheritance + waiter-assisted execution.
    if let Some(pool) = HOST_POOL.get() {
        let assisted = pool.wait_all(set_workers_boosted, |rec| {
            // SAFETY: Waiting title thread already holds valid RAGE TLS; execute job inline.
            unsafe { execute_pso_record(rec) };
        });
        if assisted > 0 {
            STAT_WAIT_ASSISTED.fetch_add(assisted as u64, Ordering::Relaxed);
        }
    }
}

/// Atomically verifies ALL 8 retail code sites (`pop`, `post` body, 3 `post` call sites,
/// `free`, `wait`, and MXCSR helper) before patching a single byte.
///
/// # Safety
/// `img` must point to a mapped, readable PE image covering every verified retail RVA.
unsafe fn verify_all_retail_sites(img: TitleImage) -> Result<(), (&'static str, usize)> {
    let prologues = [
        ("pop_pso_record", &POP_PSO_RECORD, 0usize),
        ("free_pso_record", &FREE_PSO_RECORD, 0usize),
        ("wait_for_pso_jobs", &WAIT_FOR_PSO_JOBS, 0usize),
    ];
    // SAFETY: Upheld by caller contract.
    unsafe { verify_function_prologues(img, &prologues)? };

    // SAFETY: Upheld by caller contract.
    let post_body = unsafe { img.code_slice(POST_PSO_JOB_RVA, POST_PSO_JOB_BODY.len()) };
    if post_body != POST_PSO_JOB_BODY {
        return Err(("post_pso_job_body", POST_PSO_JOB_RVA));
    }

    for (label, site) in &POST_CALL_SITES {
        // SAFETY: Upheld by caller contract.
        if !unsafe { verify_call_site(img, site) } {
            return Err((label, site.rva));
        }
    }

    // SAFETY: Upheld by caller contract.
    let mxcsr = unsafe { img.code_slice(MXCSR_INIT_RVA, MXCSR_INIT_BYTES.len()) };
    if mxcsr != MXCSR_INIT_BYTES {
        return Err(("mxcsr_init", MXCSR_INIT_RVA));
    }

    Ok(())
}

/// Installs the byte-verified gameplay PSO job isolation hook (`PEGASUS_PIPELINE_JOBS=0` opts out).
/// Fails closed (zero bytes patched + diagnostic warning) on unknown builds or any byte mismatch.
pub fn install(build_hash: &str, img: TitleImage) {
    if !enabled_from_env(
        pegasus_core::env::var("PEGASUS_PIPELINE_JOBS")
            .ok()
            .as_deref(),
    ) {
        tracing::info!("pipeline_jobs: disabled by PEGASUS_PIPELINE_JOBS=0");
        return;
    }
    if build_hash != RETAIL_BUILD_BLAKE3 {
        tracing::warn!(
            build_hash,
            "pipeline_jobs: unverified title build hash; failing closed (no-op)"
        );
        return;
    }

    // SAFETY: Retail build hash verified; image is mapped and idle before title threads run.
    if let Err((label, rva)) = unsafe { verify_all_retail_sites(img) } {
        tracing::warn!(
            site = label,
            rva = format_args!("{rva:#x}"),
            "pipeline_jobs: retail byte verification mismatch; failing closed (0 bytes patched)"
        );
        return;
    }

    IMAGE_BASE.store(img.base(), Ordering::Release);

    // Install detours & call-site patches strictly after full 8-site verification passed.
    // SAFETY: Every RVA and prologue/call-site byte sequence was just verified above.
    let result = unsafe {
        img.install_detour(
            &POP_PSO_RECORD,
            hook_pop_pso_record as *const () as usize,
            &POP_ORIG,
        )
        .and_then(|_| {
            img.install_detour(
                &FREE_PSO_RECORD,
                hook_free_pso_record as *const () as usize,
                &FREE_ORIG,
            )
        })
        .and_then(|_| {
            img.install_detour(
                &WAIT_FOR_PSO_JOBS,
                hook_wait_for_pso_jobs as *const () as usize,
                &WAIT_ORIG,
            )
        })
        .and_then(|_| {
            for (_, site) in &POST_CALL_SITES {
                img.install_call_site(site, hook_post_pso_job as *const () as usize)?;
            }
            Ok(())
        })
    };

    match result {
        Ok(()) => {
            tracing::info!(
                pop_rva = format_args!("{:#x}", POP_PSO_RECORD.rva),
                post_sites = POST_CALL_SITES.len(),
                free_rva = format_args!("{:#x}", FREE_PSO_RECORD.rva),
                wait_rva = format_args!("{:#x}", WAIT_FOR_PSO_JOBS.rva),
                "pipeline_jobs: installed byte-verified gameplay PSO job isolation"
            );
        }
        Err(err) => {
            tracing::warn!(
                %err,
                "pipeline_jobs: detour/call-site installation failed"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    #[test]
    fn env_opt_out_and_static_pool_range_classification() {
        assert!(enabled_from_env(None));
        assert!(enabled_from_env(Some("1")));
        assert!(!enabled_from_env(Some("0")));
        assert!(!enabled_from_env(Some("off")));

        let base = 0x1_4000_0000usize;
        let first = base + STATIC_POOL_START_RVA;
        let last = base + STATIC_POOL_END_RVA - PSO_RECORD_BYTES;
        assert!(is_static_record(first, base));
        assert!(is_static_record(last, base));
        assert!(!is_static_record(first - PSO_RECORD_BYTES, base));
        assert!(!is_static_record(base + STATIC_POOL_END_RVA, base));
        assert!(!is_static_record(0x0000_7FF0_0000_1230, base));
    }

    #[test]
    fn isolated_job_pool_exceeds_32_record_cap_and_reuses_freed_records() {
        let pool = IsolatedJobPool::new();
        let mut ptrs = Vec::new();
        for i in 0..96usize {
            let ptr = pool.pop_record();
            assert_eq!(ptr % PSO_RECORD_ALIGN, 0);
            // SAFETY: freshly allocated 112-byte record.
            unsafe {
                TitleImage::write::<usize>(ptr + 0x20, i);
            }
            ptrs.push(ptr);
        }
        assert_eq!(pool.stats(), (96, 96, 0));

        for ptr in ptrs {
            pool.free_record(ptr);
        }
        assert_eq!(pool.stats(), (96, 0, 96));

        // Next pop reuses from free_list and zeroes all 112 bytes.
        let reused = pool.pop_record();
        assert_eq!(pool.stats(), (96, 1, 95));
        // SAFETY: reused record is zeroed.
        let prev_arg = unsafe { TitleImage::read::<usize>(reused + 0x20) };
        assert_eq!(prev_arg, 0);
        pool.free_record(reused);
        pool.shutdown_and_reclaim();
    }

    #[test]
    fn wait_all_boosts_priority_and_assists_drain_until_inflight_completes() {
        let pool = Arc::new(IsolatedJobPool::new());
        let executed = Arc::new(AtomicUsize::new(0));
        let worker_started = Arc::new((Mutex::new(false), Condvar::new()));
        let release_worker = Arc::new((Mutex::new(false), Condvar::new()));

        let pool_w = Arc::clone(&pool);
        let exec_w = Arc::clone(&executed);
        let ws = Arc::clone(&worker_started);
        let rw = Arc::clone(&release_worker);
        let worker = std::thread::spawn(move || {
            while let Some(rec) = pool_w.worker_take() {
                {
                    let mut g = ws.0.lock().unwrap();
                    *g = true;
                    ws.1.notify_all();
                }
                {
                    let mut g = rw.0.lock().unwrap();
                    while !*g {
                        g = rw.1.wait(g).unwrap();
                    }
                }
                exec_w.fetch_add(1, Ordering::Relaxed);
                pool_w.free_record(rec);
            }
        });

        // Post 5 jobs: worker grabs #0 and blocks; jobs #1..#4 stay queued for waiter assist.
        let first = pool.pop_record();
        pool.post_job(first);
        {
            let mut g = worker_started.0.lock().unwrap();
            while !*g {
                g = worker_started.1.wait(g).unwrap();
            }
        }
        for _ in 0..4 {
            let rec = pool.pop_record();
            pool.post_job(rec);
        }

        let mut boost_events = Vec::new();
        let rw_unblock = Arc::clone(&release_worker);
        let pool_assist = Arc::clone(&pool);
        let exec_assist = Arc::clone(&executed);
        let assisted = pool.wait_all(
            |boost| {
                boost_events.push(boost);
                if boost {
                    // Unblock the running worker shortly after boost activates.
                    let rw2 = Arc::clone(&rw_unblock);
                    std::thread::spawn(move || {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                        let mut g = rw2.0.lock().unwrap();
                        *g = true;
                        rw2.1.notify_all();
                    });
                }
            },
            |rec| {
                exec_assist.fetch_add(1, Ordering::Relaxed);
                pool_assist.free_record(rec);
            },
        );

        assert_eq!(boost_events, vec![true, false]);
        assert_eq!(assisted, 4);
        assert_eq!(executed.load(Ordering::Relaxed), 5);
        assert_eq!(pool.stats().1, 0);

        pool.shutdown_and_reclaim();
        worker.join().unwrap();
    }

    #[test]
    fn retail_byte_verification_fails_closed_on_mismatched_buffer() {
        // Synthetic zeroed buffer cannot pass retail byte verification.
        let mut fake = vec![0u8; 0x0580_4500];
        let img = TitleImage::new(fake.as_mut_ptr() as usize);
        // SAFETY: `fake` covers every verified RVA up to `0x0580_44AA`.
        let res = unsafe { verify_all_retail_sites(img) };
        assert_eq!(res, Err(("pop_pso_record", POP_PSO_RECORD.rva)));

        // Stamp all 8 verified byte sequences -> verification succeeds cleanly!
        let stamp = |buf: &mut [u8], rva: usize, bytes: &[u8]| {
            buf[rva..rva + bytes.len()].copy_from_slice(bytes);
        };
        stamp(&mut fake, POP_PSO_RECORD.rva, POP_PSO_RECORD.entry);
        stamp(&mut fake, FREE_PSO_RECORD.rva, FREE_PSO_RECORD.entry);
        stamp(&mut fake, WAIT_FOR_PSO_JOBS.rva, WAIT_FOR_PSO_JOBS.entry);
        stamp(&mut fake, POST_PSO_JOB_RVA, POST_PSO_JOB_BODY);
        for (_, site) in &POST_CALL_SITES {
            stamp(&mut fake, site.rva, &site.bytes);
        }
        stamp(&mut fake, MXCSR_INIT_RVA, MXCSR_INIT_BYTES);

        let img_ok = TitleImage::new(fake.as_mut_ptr() as usize);
        // SAFETY: `fake` covers every verified RVA and holds exact expected bytes.
        assert_eq!(unsafe { verify_all_retail_sites(img_ok) }, Ok(()));

        // Corrupt a single byte in the 3rd call site -> fails closed immediately!
        fake[POST_CALL_SITES[2].1.rva + 2] ^= 0xFF;
        let img_bad = TitleImage::new(fake.as_mut_ptr() as usize);
        // SAFETY: `fake` covers every verified RVA.
        assert_eq!(
            unsafe { verify_all_retail_sites(img_bad) },
            Err(("post_pso_job_batch", POST_CALL_SITES[2].1.rva))
        );
    }

    #[test]
    fn worker_stack_policy_reserves_64_mib_strictly_on_nvidia_or_wine_and_honors_overrides() {
        assert_eq!(worker_stack_bytes_for(None, false, true), 64 << 20);
        assert_eq!(worker_stack_bytes_for(None, true, false), 64 << 20);
        assert_eq!(worker_stack_bytes_for(None, true, true), 64 << 20);
        // Native AMD/Intel adapters keep the lean 8 MiB RAGE floor (NOT 64 MiB!).
        assert_eq!(worker_stack_bytes_for(None, false, false), 8 << 20);
        // Explicit env overrides clamp cleanly to 8..=1024 MiB.
        assert_eq!(worker_stack_bytes_for(Some(0), true, true), 8 << 20);
        assert_eq!(worker_stack_bytes_for(Some(4), false, true), 8 << 20);
        assert_eq!(worker_stack_bytes_for(Some(32), false, false), 32 << 20);
        assert_eq!(worker_stack_bytes_for(Some(2048), false, false), 1024 << 20);
    }

    #[test]
    fn wait_all_wakes_on_late_post_with_zero_workers_and_guards_invalid_free() {
        let pool = Arc::new(IsolatedJobPool::new());
        // Invalid null/unaligned frees are ignored safely and never poison `free_list`.
        pool.free_record(0);
        pool.free_record(0x1235);
        assert_eq!(pool.stats(), (0, 0, 0));

        // Simulate 0 background workers: Thread A pops (in_flight=1, queue empty),
        // Thread B enters wait_all() and parks on `drained`, then Thread A posts!
        let rec = pool.pop_record();
        let pool_waiter = Arc::clone(&pool);
        let waiter = std::thread::spawn(move || {
            let mut boosts = Vec::new();
            let assisted = pool_waiter.wait_all(|b| boosts.push(b), |r| pool_waiter.free_record(r));
            (assisted, boosts)
        });

        std::thread::sleep(std::time::Duration::from_millis(20));
        pool.post_job(rec);

        let (assisted, boosts) = waiter.join().unwrap();
        assert_eq!(assisted, 1);
        assert_eq!(boosts, vec![true, false]);
        assert_eq!(pool.stats(), (1, 0, 1));
        pool.shutdown_and_reclaim();
    }
}
