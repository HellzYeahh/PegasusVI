//! RAGE CPU Turbo & Zero-Spin Synchronization Hooks (`game_scarlett_master.exe`).
//!
//! Four byte-verified, multi-hardware-safe clean-room hooks:
//! 1. **Zero-Spin GPU Fence Wait (`+0x04FB_0A90`):** Detours the retail wrapper
//!    whose callee `+0x04FB_0AD0` holds the binary's only two `monitorx`/`mwaitx`
//!    instructions. Replaces AMD-only `monitorx`/`mwaitx` spinning (which `#UD`
//!    traps on Intel CPUs and burns cores during GPU stalls) with a brief
//!    adaptive spin followed by Win32 `WaitOnAddress` paired with
//!    `ConsoleFence::advance_and_notify`'s `WakeByAddressAll`.
//! 2. **RAGE Job Worker Adaptive Spin-Before-Sleep (`+0x0221_C3A0`):** Wraps the
//!    `try_pop_job(pool)` call immediately preceding `WaitForSingleObject`
//!    (`+0x0221_C3BD`) with a bounded adaptive spin while the pool is active,
//!    catching short bursts of newly enqueued RAGE jobs without paying a kernel
//!    sleep/wake round-trip.
//! 3. **Waker-Side `SetEvent` Syscall Elision (`+0x04DA_42B1` + `+0x0221_C3BD`):**
//!    Pairs worker-side spin-before-sleep with a `SeqCst` Dekker `asleep_in_os` +
//!    `wake_pending` state machine per worker event handle so RAGE's job pool
//!    waker (`+0x04DA_4240`) skips kernel `SetEvent` syscalls whenever the target
//!    worker is spinning or active in user mode, with zero possibility of missed
//!    wakeups.
//! 4. **Byte-Verified `XblInitialize` Online-Service Stub (`+0x055E_A1B0`):**
//!    Short-circuits embedded XSAPI initialization (`S_OK` on valid args,
//!    `E_INVALIDARG` on null) to eliminate background Xbox Live service churn.

use std::ffi::{OsStr, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use pegasus_game::hooks::CallSite;

use crate::title_mem::{TitleImage, TrampolineSlot, rel32_call_target, verify_call_site};

/// Retail GPU fence counter width is 56 bits (`target & 0x00FF_FFFF_FFFF_FFFF`).
pub(crate) const FENCE_VALUE_MASK: u64 = (1u64 << 56) - 1;
/// Short spin-loop burst before parking in `WaitOnAddress` (~2–4 µs on modern x86-64).
const FENCE_BRIEF_SPIN_ITERS: u32 = 256;
/// Bounded timeout (ms) per `WaitOnAddress` sleep so external waiters never deadlock.
const FENCE_WAIT_TIMEOUT_MS: u32 = 2;
/// Phase-aware spin budgets (µs) for RAGE `SysDependency` job workers before
/// entering `WaitForSingleObject`:
/// - Update/sim phase (no active subrender workers, no blocked GPU fence waits):
///   `12 µs` on Pool 0/1 to catch rapid job fan-out without kernel round-trips.
/// - Light subrender overlap or audio Pool 3: `4 µs`.
/// - Blocked GPU/render fence waits, background Pool 2 (`-2`), or saturated 8-core
///   subrender recording: `0 µs` (never burn V-Cache or steal cores spinning!).
const JOB_SPIN_UPDATE_PHASE_US: u64 = 12;
const JOB_SPIN_OVERLAP_PHASE_US: u64 = 4;
const JOB_SPIN_AUDIO_PHASE_US: u64 = 4;
/// Byte offset of `pool_id: u32` inside RAGE's `SysDependency` job pool struct
/// (verified at `0x14221C229: mov eax, dword ptr [rdi + 0x10]`).
const JOB_POOL_ID_OFFSET: usize = 0x10;
/// Initial and ceiling `spin_loop` pause counts for progressive job-pool probe backoff.
const JOB_SPIN_PAUSE_INIT: u32 = 32;
const JOB_SPIN_PAUSE_MAX: u32 = 128;
/// `HRESULT` for invalid null argument (`E_INVALIDARG`).
const HRESULT_E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;

/// Retail call site of worker `WaitForSingleObject(event, INFINITE)` wrapper (`+0x0017_84D0`)
/// inside RAGE's job worker loop (`+0x0221_C1F0`).
const JOB_WORKER_WAIT_PREFIX_RVA: usize = 0x0221_C3B9;
const JOB_WORKER_WAIT_PREFIX_BYTES: [u8; 4] = [0x48, 0x8B, 0x4E, 0x18];
const JOB_WORKER_WAIT_CALL: CallSite = CallSite {
    rva: 0x0221_C3BD,
    bytes: [0xE8, 0x0E, 0xC1, 0xF5, 0xFD],
};

/// Retail call site of `SetEvent(event)` thunk (`+0x0000_5930`) inside RAGE's job pool
/// waker (`+0x04DA_4240`), preceded by verified `worker->awake` test/set and handle load.
const JOB_WAKER_ANCHOR_RVA: usize = 0x04DA_4292;
const JOB_WAKER_ANCHOR_BYTES: [u8; 16] = [
    0x44, 0x8B, 0x04, 0x18, 0x45, 0x85, 0xC0, 0x75, 0x20, 0xC7, 0x04, 0x18, 0x01, 0x00, 0x00, 0x00,
];
const JOB_WAKER_LOAD_EVENT_RVA: usize = 0x04DA_42A7;
const JOB_WAKER_LOAD_EVENT_BYTES: [u8; 10] =
    [0x48, 0x8B, 0x44, 0x18, 0x08, 0x89, 0xD5, 0x48, 0x89, 0xC1];
const JOB_WAKER_SET_EVENT_CALL: CallSite = CallSite {
    rva: 0x04DA_42B1,
    bytes: [0xE8, 0x7A, 0x16, 0x26, 0xFB],
};

/// Maximum distinct job-worker Win32 event handles tracked for `SetEvent` syscall elision
/// (retail RAGE spawns <= 24 job-pool workers across pools 0..3; excess falls back safely).
const MAX_WAKE_ELISION_SLOTS: usize = 64;

/// Cache-line-isolated Dekker synchronization slot for one job worker event handle.
///
/// Protocol (100% deadlock-free under `SeqCst` total order):
/// - **Waker:** `wake_pending.store(true, SeqCst)` (P1) -> `if asleep_in_os.swap(false, SeqCst)` (P2)
///   call `SetEvent`; else elide `SetEvent`.
/// - **Worker:** `asleep_in_os.store(true, SeqCst)` (W1) -> `if wake_pending.swap(false, SeqCst)` (W2)
///   clear `asleep_in_os` and return without `WaitForSingleObject`; else call `WaitForSingleObject`
///   and clear `asleep_in_os` on return.
///
/// Worker is actively running or spinning in user mode.
const WAKE_STATE_ACTIVE: u8 = 0;
/// Worker published intent to enter `WaitForSingleObject` on its event handle.
const WAKE_STATE_ASLEEP: u8 = 1;
/// Waker observed `WAKE_STATE_ACTIVE` and elided `SetEvent`; worker must re-poll once
/// before entering OS sleep.
const WAKE_STATE_WOKEN: u8 = 2;

/// Single-atomic 3-state wake-elision slot per worker event handle.
///
/// Replaces the 2-bool Dekker slot (`asleep_in_os` + `wake_pending`), which leaked a
/// stale `wake_pending = true` across `SetEvent` -> `os_wait()` returns and forced every
/// woken worker into a redundant second spin-before-sleep on its next empty poll (`D46-C1`).
///
/// Because both `waker_notify` and `worker_wait` perform `SeqCst` atomic CAS transitions
/// on the exact same `state` byte:
/// - `waker_notify`: `ASLEEP -> ACTIVE` (issues `SetEvent`, leaving ZERO stale `WOKEN`),
///   or `ACTIVE -> WOKEN` (elides `SetEvent`), or observes `WOKEN` (elides `SetEvent`).
/// - `worker_wait`: `WOKEN -> ACTIVE` (elides `os_wait`, immediately re-polling the pool),
///   or `ACTIVE -> ASLEEP` (enters `os_wait`, then CAS `ASLEEP -> ACTIVE` on return).
#[repr(C, align(64))]
pub(crate) struct WakeElisionSlot {
    event_handle: AtomicUsize,
    state: AtomicU8,
}

impl WakeElisionSlot {
    const fn empty() -> Self {
        Self {
            event_handle: AtomicUsize::new(0),
            state: AtomicU8::new(WAKE_STATE_ACTIVE),
        }
    }
}

/// Fixed-capacity lock-free table mapping worker event handles to [`WakeElisionSlot`]s.
pub(crate) struct WakeElisionTable<const N: usize> {
    slots: [WakeElisionSlot; N],
    set_event_elided: AtomicU64,
    set_event_issued: AtomicU64,
    worker_wait_elided: AtomicU64,
    worker_wait_os: AtomicU64,
}

impl<const N: usize> WakeElisionTable<N> {
    pub(crate) const fn new() -> Self {
        Self {
            slots: [const { WakeElisionSlot::empty() }; N],
            set_event_elided: AtomicU64::new(0),
            set_event_issued: AtomicU64::new(0),
            worker_wait_elided: AtomicU64::new(0),
            worker_wait_os: AtomicU64::new(0),
        }
    }

    #[inline]
    fn find_or_register(&self, handle: usize) -> Option<&WakeElisionSlot> {
        if handle == 0 {
            return None;
        }
        // Fast pass: handle already registered.
        for slot in &self.slots {
            let cur = slot.event_handle.load(Ordering::Acquire);
            if cur == handle {
                return Some(slot);
            }
            if cur == 0 {
                break;
            }
        }
        // Claim an empty slot atomically (handling concurrent registration of the same handle).
        for slot in &self.slots {
            let cur = slot.event_handle.load(Ordering::Acquire);
            if cur == handle {
                return Some(slot);
            }
            if cur == 0 {
                match slot.event_handle.compare_exchange(
                    0,
                    handle,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return Some(slot),
                    Err(observed) if observed == handle => return Some(slot),
                    Err(_) => continue,
                }
            }
        }
        None
    }

    /// Waker path: atomically transitions `ASLEEP -> ACTIVE` (and invokes `os_set_event`
    /// with ZERO stale `WOKEN` flag left behind) or `ACTIVE -> WOKEN` (eliding `SetEvent`).
    #[inline]
    pub(crate) fn waker_notify(&self, handle: usize, os_set_event: impl FnOnce() -> i32) -> i32 {
        let Some(slot) = self.find_or_register(handle) else {
            self.set_event_issued.fetch_add(1, Ordering::Relaxed);
            return os_set_event();
        };
        loop {
            let cur = slot.state.load(Ordering::SeqCst);
            match cur {
                WAKE_STATE_ASLEEP => {
                    if slot
                        .state
                        .compare_exchange(
                            WAKE_STATE_ASLEEP,
                            WAKE_STATE_ACTIVE,
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                        )
                        .is_ok()
                    {
                        self.set_event_issued.fetch_add(1, Ordering::Relaxed);
                        return os_set_event();
                    }
                }
                WAKE_STATE_ACTIVE => {
                    if slot
                        .state
                        .compare_exchange(
                            WAKE_STATE_ACTIVE,
                            WAKE_STATE_WOKEN,
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                        )
                        .is_ok()
                    {
                        self.set_event_elided.fetch_add(1, Ordering::Relaxed);
                        return 1;
                    }
                }
                _ => {
                    // Already `WAKE_STATE_WOKEN`: wake pending, elide duplicate `SetEvent`.
                    self.set_event_elided.fetch_add(1, Ordering::Relaxed);
                    return 1;
                }
            }
        }
    }

    /// Worker wait path: atomically consumes `WOKEN -> ACTIVE` (skipping `os_wait` to
    /// re-poll immediately) or publishes `ACTIVE -> ASLEEP` and enters `os_wait`.
    #[inline]
    pub(crate) fn worker_wait(&self, handle: usize, os_wait: impl FnOnce() -> u32) -> u32 {
        let Some(slot) = self.find_or_register(handle) else {
            self.worker_wait_os.fetch_add(1, Ordering::Relaxed);
            return os_wait();
        };
        loop {
            let cur = slot.state.load(Ordering::SeqCst);
            match cur {
                WAKE_STATE_WOKEN => {
                    if slot
                        .state
                        .compare_exchange(
                            WAKE_STATE_WOKEN,
                            WAKE_STATE_ACTIVE,
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                        )
                        .is_ok()
                    {
                        self.worker_wait_elided.fetch_add(1, Ordering::Relaxed);
                        return 0; // WAIT_OBJECT_0: immediately re-poll job pool
                    }
                }
                WAKE_STATE_ACTIVE => {
                    if slot
                        .state
                        .compare_exchange(
                            WAKE_STATE_ACTIVE,
                            WAKE_STATE_ASLEEP,
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                        )
                        .is_ok()
                    {
                        break;
                    }
                }
                _ => break,
            }
        }
        self.worker_wait_os.fetch_add(1, Ordering::Relaxed);
        let ret = os_wait();
        // Reset only if woken by an unhooked direct `SetEvent` (e.g. RAGE shutdown);
        // normal `waker_notify` already transitioned `ASLEEP -> ACTIVE` without setting `WOKEN`.
        let _ = slot.state.compare_exchange(
            WAKE_STATE_ASLEEP,
            WAKE_STATE_ACTIVE,
            Ordering::SeqCst,
            Ordering::Acquire,
        );
        ret
    }

    #[cfg(test)]
    fn stats(&self) -> (u64, u64, u64, u64) {
        (
            self.set_event_elided.load(Ordering::Relaxed),
            self.set_event_issued.load(Ordering::Relaxed),
            self.worker_wait_elided.load(Ordering::Relaxed),
            self.worker_wait_os.load(Ordering::Relaxed),
        )
    }
}

static FENCE_WAIT_ORIG: TrampolineSlot = TrampolineSlot::empty();
static JOB_POP_ORIG_ADDR: AtomicUsize = AtomicUsize::new(0);
static JOB_WAIT_ORIG_ADDR: AtomicUsize = AtomicUsize::new(0);
static JOB_WAKER_SET_EVENT_ORIG_ADDR: AtomicUsize = AtomicUsize::new(0);
static WAKE_ELISION: WakeElisionTable<MAX_WAKE_ELISION_SLOTS> = WakeElisionTable::new();
static CLOCK_EPOCH: OnceLock<Instant> = OnceLock::new();
static ACTIVE_JOB_SPINNERS: AtomicU32 = AtomicU32::new(0);
static ACTIVE_FENCE_WAITERS: AtomicU32 = AtomicU32::new(0);
static HOST_LOGICAL_CPUS: OnceLock<usize> = OnceLock::new();
static MAX_JOB_SPINNERS: OnceLock<u32> = OnceLock::new();

static STAT_FENCE_FAST_HITS: AtomicU64 = AtomicU64::new(0);
static STAT_FENCE_WAKE_WAITS: AtomicU64 = AtomicU64::new(0);
static STAT_JOB_SPIN_HITS: AtomicU64 = AtomicU64::new(0);
static STAT_XBL_INIT_STUBBED: AtomicU64 = AtomicU64::new(0);

#[inline]
fn host_logical_cpus() -> usize {
    *HOST_LOGICAL_CPUS.get_or_init(|| std::thread::available_parallelism().map_or(8, |n| n.get()))
}

/// Phase-aware `SysDependency` spin budget in microseconds.
#[inline]
pub(crate) const fn phase_spin_budget_us(
    pool_id: u32,
    active_fence_waiters: u32,
    active_subrender_workers: u32,
    logical_cpus: usize,
) -> u64 {
    // Never spin background pool 2 or while any render/GPU fence wait is blocked.
    if pool_id == 2 || active_fence_waiters > 0 {
        return 0;
    }
    // On 6C–8C (<= 16T) CPUs, yield immediately as soon as >= 4 subrender workers are active
    // (or half physical cores on narrower CPUs) so job workers never burn L3 V-Cache or preempt
    // drawlist recording threads (`D46-C1`).
    let quarter = (logical_cpus / 4) as u32;
    let overlap_cutoff = if quarter < 2 {
        2
    } else if quarter > 4 {
        4
    } else {
        quarter
    };
    if logical_cpus <= 16 && active_subrender_workers >= overlap_cutoff {
        return 0;
    }
    match pool_id {
        0 | 1 => {
            if active_subrender_workers == 0 {
                JOB_SPIN_UPDATE_PHASE_US
            } else {
                JOB_SPIN_OVERLAP_PHASE_US
            }
        }
        3 => JOB_SPIN_AUDIO_PHASE_US,
        _ => 0,
    }
}

/// Unwind-safe RAII guard marking a thread as actively blocked in a GPU fence wait.
struct FenceWaiterGuard;

impl FenceWaiterGuard {
    #[inline]
    fn enter() -> Self {
        ACTIVE_FENCE_WAITERS.fetch_add(1, Ordering::Release);
        Self
    }
}

impl Drop for FenceWaiterGuard {
    #[inline]
    fn drop(&mut self) {
        ACTIVE_FENCE_WAITERS.fetch_sub(1, Ordering::Release);
    }
}

/// Limits concurrent spinning RAGE job workers by host logical core count so
/// idle job workers never starve `sim`, `rage-render-main`, or `pegasus-submit`
/// on 6C–8C CPUs (`1` concurrent spinner on `<= 16` logical threads, `2` above).
#[inline]
pub(crate) const fn max_job_spinners_for_logical_cpus(logical_cpus: usize) -> u32 {
    if logical_cpus <= 16 { 1 } else { 2 }
}

#[inline]
fn max_job_spinners() -> u32 {
    *MAX_JOB_SPINNERS.get_or_init(|| max_job_spinners_for_logical_cpus(host_logical_cpus()))
}

/// Attempts to claim one concurrent job-spinner slot without blocking.
#[inline]
pub(crate) fn try_acquire_spinner_slot(active: &AtomicU32, limit: u32) -> bool {
    let mut cur = active.load(Ordering::Relaxed);
    while cur < limit {
        match active.compare_exchange_weak(cur, cur + 1, Ordering::Acquire, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(observed) => cur = observed,
        }
    }
    false
}

/// Unwind-safe RAII guard releasing a claimed job-spinner slot on scope exit.
struct SpinnerSlotGuard<'a> {
    active: &'a AtomicU32,
}

impl<'a> SpinnerSlotGuard<'a> {
    #[inline]
    fn try_enter(active: &'a AtomicU32, limit: u32) -> Option<Self> {
        try_acquire_spinner_slot(active, limit).then(|| Self { active })
    }
}

impl Drop for SpinnerSlotGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::Release);
    }
}

#[cfg(windows)]
type WaitOnAddressFn = unsafe extern "system" fn(
    address: *const c_void,
    compare_address: *const c_void,
    address_size: usize,
    milliseconds: u32,
) -> i32;

#[cfg(windows)]
static WAIT_ON_ADDRESS: OnceLock<Option<WaitOnAddressFn>> = OnceLock::new();

#[cfg(windows)]
fn resolve_wait_on_address() -> Option<WaitOnAddressFn> {
    *WAIT_ON_ADDRESS.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{
            GetModuleHandleA, GetProcAddress, LoadLibraryA,
        };

        for dll in [
            c"api-ms-win-core-synch-l1-2-0.dll",
            c"kernelbase.dll",
            c"kernel32.dll",
        ] {
            // SAFETY: Static NUL-terminated ASCII module names.
            let module = unsafe {
                let existing = GetModuleHandleA(dll.as_ptr().cast());
                if !existing.is_null() {
                    existing
                } else {
                    LoadLibraryA(dll.as_ptr().cast())
                }
            };
            if module.is_null() {
                continue;
            }
            // SAFETY: Valid module handle and Win32 `WaitOnAddress` signature.
            if let Some(sym) = unsafe { GetProcAddress(module, c"WaitOnAddress".as_ptr().cast()) } {
                return Some(unsafe {
                    std::mem::transmute::<unsafe extern "system" fn() -> isize, WaitOnAddressFn>(
                        sym,
                    )
                });
            }
        }
        None
    })
}

fn parse_env_default_on(raw: Option<&OsStr>) -> bool {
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
fn now_us() -> u64 {
    let epoch = CLOCK_EPOCH.get_or_init(Instant::now);
    epoch.elapsed().as_micros().min(u64::MAX as u128) as u64
}

/// 56-bit wrap-safe fence completion predicate matching retail `+0x04FB_0A90`.
#[inline]
pub(crate) fn fence_reached(completed: u64, target_masked: u64) -> bool {
    let diff = (completed & FENCE_VALUE_MASK).wrapping_sub(target_masked);
    ((diff >> 55) & 1) == 0
}

/// Pure return-code policy for the `XblInitialize(const XblInitArgs*)` stub.
#[inline]
pub(crate) const fn xbl_initialize_result(args: usize) -> i32 {
    if args == 0 {
        HRESULT_E_INVALIDARG
    } else {
        0 // S_OK
    }
}

#[inline]
fn yield_thread() {
    #[cfg(windows)]
    {
        // SAFETY: Win32 `SwitchToThread` takes no arguments and never fails fatally.
        unsafe {
            windows_sys::Win32::System::Threading::SwitchToThread();
        }
    }
    #[cfg(not(windows))]
    {
        std::thread::yield_now();
    }
}

extern "system" fn hook_gpu_fence_wait(fence: usize, target_raw: u64, spin: u8) -> u64 {
    // SAFETY: Matches verified 3-arg `0x144FB0A90(fence, target, spin_mode)`.
    let orig: extern "system" fn(usize, u64, u8) -> u64 = unsafe { FENCE_WAIT_ORIG.load_fn() };
    if fence < 0x10000 {
        return orig(fence, target_raw, spin);
    }

    // SAFETY: Live fence object exposes GPU-visible completion word address at vtable +0x60.
    let word_ptr = unsafe {
        let get_word: extern "system" fn(usize) -> usize = TitleImage::vtable_fn(fence, 0x60);
        get_word(fence)
    };
    if word_ptr < 0x10000 {
        return orig(fence, target_raw, spin);
    }

    let target = target_raw & FENCE_VALUE_MASK;

    // Fast path: check volatile fence value before spinning or sleeping.
    // SAFETY: `word_ptr` is the 8-byte aligned fence completion address.
    let initial = unsafe { TitleImage::read_volatile::<u64>(word_ptr) };
    if initial == u64::MAX {
        return orig(fence, target_raw, spin);
    }
    if fence_reached(initial, target) {
        STAT_FENCE_FAST_HITS.fetch_add(1, Ordering::Relaxed);
        return 0;
    }

    // Adaptive brief spin to catch imminent GPU completions without kernel entry.
    for _ in 0..FENCE_BRIEF_SPIN_ITERS {
        std::hint::spin_loop();
        // SAFETY: Same validated 8-byte fence word.
        let cur = unsafe { TitleImage::read_volatile::<u64>(word_ptr) };
        if cur == u64::MAX {
            return orig(fence, target_raw, spin);
        }
        if fence_reached(cur, target) {
            STAT_FENCE_FAST_HITS.fetch_add(1, Ordering::Relaxed);
            return 0;
        }
    }

    STAT_FENCE_WAKE_WAITS.fetch_add(1, Ordering::Relaxed);
    let _fence_waiter = FenceWaiterGuard::enter();
    let _stall =
        pegasus_hle::stall_prof::scope(pegasus_hle::stall_prof::StallBucket::CpuTurboFenceWait);
    let _inq_turbo = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::CpuTurbo,
        "cpu_turbo::gpu_fence_wait",
        target,
    );
    // Flush any deferred host D3D12 command batches before blocking so this thread
    // never stalls waiting on an unsubmitted GPU signal (matches `fence.rs` null-event wait).
    pegasus_hle::settle_for_fence_if_ahead();
    loop {
        // SAFETY: Same validated 8-byte fence word.
        let observed = unsafe { TitleImage::read_volatile::<u64>(word_ptr) };
        if observed == u64::MAX {
            return orig(fence, target_raw, spin);
        }
        if fence_reached(observed, target) {
            return 0;
        }

        #[cfg(windows)]
        if let Some(wait_on_addr) = resolve_wait_on_address() {
            // SAFETY: `word_ptr` is readable 8-byte memory; `observed` lives on this stack
            // frame for the entire call; `ConsoleFence::advance_and_notify` invokes
            // `WakeByAddressAll(word_ptr)` immediately after advancing the value.
            let _ = unsafe {
                wait_on_addr(
                    word_ptr as *const c_void,
                    (&observed as *const u64).cast(),
                    size_of::<u64>(),
                    FENCE_WAIT_TIMEOUT_MS,
                )
            };
            continue;
        }

        yield_thread();
    }
}

extern "system" fn hook_job_worker_try_pop(pool: usize) -> usize {
    let orig_addr = JOB_POP_ORIG_ADDR.load(Ordering::Acquire);
    if orig_addr == 0 {
        return 0;
    }
    // SAFETY: Matches verified 1-arg `0x144D9D9F0(pool) -> job_ptr` ABI.
    let orig =
        unsafe { std::mem::transmute::<usize, extern "system" fn(usize) -> usize>(orig_addr) };

    let first = orig(pool);
    if first != 0 || pool < 0x10000 {
        return first;
    }

    // Read verified `pool_id` (`pool + 0x10`) and compute phase-aware spin budget:
    // 0 µs during blocked render/GPU waits, Pool 2 background work, or saturated 8C recording.
    // SAFETY: `pool` is the live RAGE `SysDependency` job pool passed to `try_pop_job`.
    let pool_id = unsafe { TitleImage::read_volatile::<u32>(pool + JOB_POOL_ID_OFFSET) };
    let spin_budget_us = phase_spin_budget_us(
        pool_id,
        ACTIVE_FENCE_WAITERS.load(Ordering::Acquire),
        super::subrender_sched::active_subrender_workers(),
        host_logical_cpus(),
    );
    if spin_budget_us == 0 {
        return 0;
    }

    // At most 1–2 workers spin concurrently so excess idle workers park immediately
    // in `WaitForSingleObject` instead of contending on RAGE's job pool lock and
    // starving `sim`, `rage-render-main`, and `pegasus-submit`.
    let Some(_spin_slot) = SpinnerSlotGuard::try_enter(&ACTIVE_JOB_SPINNERS, max_job_spinners())
    else {
        return 0;
    };

    // Bounded brief phase-aware spin with progressive pause backoff before kernel sleep.
    let _inq_turbo = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::CpuTurbo,
        "cpu_turbo::job_worker_spin",
        pool as u64,
    );
    let start_us = now_us();
    let mut pause_iters = JOB_SPIN_PAUSE_INIT;
    let mut tries = 0u32;
    loop {
        // Exit immediately if the pool is shutting down or a GPU fence wait starts.
        // SAFETY: `pool` is the live RAGE job pool passed to `try_pop_job`.
        if ACTIVE_FENCE_WAITERS.load(Ordering::Relaxed) > 0
            || unsafe { TitleImage::read_volatile::<u32>(pool + 0x20) } == 0
        {
            pegasus_hle::stall_prof::record_us(
                pegasus_hle::stall_prof::StallBucket::CpuTurboJobSpin,
                now_us().saturating_sub(start_us),
            );
            return 0;
        }
        for _ in 0..pause_iters {
            std::hint::spin_loop();
        }
        pause_iters = (pause_iters << 1).min(JOB_SPIN_PAUSE_MAX);
        let job = orig(pool);
        if job != 0 {
            STAT_JOB_SPIN_HITS.fetch_add(1, Ordering::Relaxed);
            pegasus_hle::stall_prof::record_us(
                pegasus_hle::stall_prof::StallBucket::CpuTurboJobSpin,
                now_us().saturating_sub(start_us),
            );
            return job;
        }
        tries = tries.wrapping_add(1);
        // Amortize QPC clock checks across every 4 spin polls instead of every iteration.
        if (tries & 3) == 0 && now_us().saturating_sub(start_us) >= spin_budget_us {
            break;
        }
    }
    pegasus_hle::stall_prof::record_us(
        pegasus_hle::stall_prof::StallBucket::CpuTurboJobSpin,
        now_us().saturating_sub(start_us),
    );
    0
}

extern "system" fn hook_job_worker_wait_event(event_handle: usize) -> u32 {
    let orig_addr = JOB_WAIT_ORIG_ADDR.load(Ordering::Acquire);
    if orig_addr == 0 {
        return 0;
    }
    // SAFETY: Matches verified 1-arg `0x1401784D0(event_handle) -> u32` ABI.
    let orig = unsafe { std::mem::transmute::<usize, extern "system" fn(usize) -> u32>(orig_addr) };
    WAKE_ELISION.worker_wait(event_handle, || orig(event_handle))
}

extern "system" fn hook_job_waker_set_event(event_handle: usize) -> i32 {
    let orig_addr = JOB_WAKER_SET_EVENT_ORIG_ADDR.load(Ordering::Acquire);
    if orig_addr == 0 {
        return 1;
    }
    // SAFETY: Matches verified 1-arg `0x140005930(event_handle) -> i32` (`SetEvent`) ABI.
    let orig = unsafe { std::mem::transmute::<usize, extern "system" fn(usize) -> i32>(orig_addr) };
    WAKE_ELISION.waker_notify(event_handle, || orig(event_handle))
}

fn verify_wake_elision_sites(img: TitleImage) -> bool {
    // SAFETY: Mapped retail title `.text` before title startup.
    unsafe {
        img.code_slice(
            JOB_WORKER_WAIT_PREFIX_RVA,
            JOB_WORKER_WAIT_PREFIX_BYTES.len(),
        ) == JOB_WORKER_WAIT_PREFIX_BYTES
            && verify_call_site(img, &JOB_WORKER_WAIT_CALL)
            && img.code_slice(JOB_WAKER_ANCHOR_RVA, JOB_WAKER_ANCHOR_BYTES.len())
                == JOB_WAKER_ANCHOR_BYTES
            && img.code_slice(JOB_WAKER_LOAD_EVENT_RVA, JOB_WAKER_LOAD_EVENT_BYTES.len())
                == JOB_WAKER_LOAD_EVENT_BYTES
            && verify_call_site(img, &JOB_WAKER_SET_EVENT_CALL)
    }
}

/// Restores a previously patched 5-byte `call rel32` site back to `site.bytes` using
/// `install_patch` against `patched_bytes` (because `install_call_site` validates against
/// the original retail bytes, which have already been overwritten).
///
/// # Safety
/// `img.rva(site.rva)` must point to 5 bytes of mapped executable code while single-threaded.
unsafe fn rollback_call_site(
    img: TitleImage,
    site: &CallSite,
    patched_bytes: &[u8; 5],
) -> anyhow::Result<()> {
    // SAFETY: Upheld by caller contract.
    unsafe { img.install_patch(site.rva, patched_bytes, &site.bytes) }
}

extern "system" fn hook_xbl_initialize(args: usize) -> i32 {
    let n = STAT_XBL_INIT_STUBBED.fetch_add(1, Ordering::Relaxed) + 1;
    let hr = xbl_initialize_result(args);
    if n <= 4 {
        tracing::info!(
            call = n,
            args = format_args!("{args:#x}"),
            hr = format_args!("{hr:#010x}"),
            "cpu_turbo: short-circuited embedded XblInitialize"
        );
    }
    hr
}

/// Installs byte-verified RAGE CPU Turbo hooks (zero-spin `WaitOnAddress` GPU fence wait,
/// job worker adaptive spin-before-sleep, and embedded `XblInitialize` stub).
pub fn install(build_hash: &str, img: TitleImage) {
    let Some(spec) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.cpu_turbo) else {
        tracing::warn!("cpu_turbo: no verified CPU turbo hook spec for this build");
        return;
    };

    let _ = CLOCK_EPOCH.get_or_init(Instant::now);
    let turbo_on = parse_env_default_on(pegasus_core::env::var_os("PEGASUS_CPU_TURBO").as_deref());
    let wake_elision_on =
        parse_env_default_on(pegasus_core::env::var_os("PEGASUS_JOB_WAKE_ELISION").as_deref());
    let xbl_stub_on =
        parse_env_default_on(pegasus_core::env::var_os("PEGASUS_XBL_STUB").as_deref());

    let mut installed = 0u32;

    if turbo_on {
        // 1. Zero-spin GPU fence wait (`+0x04FB_0A90` wrapping `+0x04FB_0AD0` monitorx/mwaitx).
        // SAFETY: Mapped retail title `.text` before title startup.
        let inner_ok = unsafe {
            img.code_slice(
                spec.fence_wait_inner_verify_rva,
                spec.fence_wait_inner_verify_bytes.len(),
            ) == spec.fence_wait_inner_verify_bytes
        };
        if !inner_ok {
            tracing::warn!(
                rva = format_args!("{:#x}", spec.fence_wait_inner_verify_rva),
                "cpu_turbo: fence wait inner anchor mismatch; skipping +0x04FB_0A90 detour"
            );
        } else {
            // SAFETY: Prologue verified inside `install_detour`; no title threads running yet.
            match unsafe {
                img.install_detour(
                    &spec.fence_wait,
                    hook_gpu_fence_wait as *const () as usize,
                    &FENCE_WAIT_ORIG,
                )
            } {
                Ok(()) => {
                    installed += 1;
                    tracing::info!(
                        rva = format_args!("{:#x}", spec.fence_wait.rva),
                        "cpu_turbo: installed WaitOnAddress zero-spin GPU fence waiter"
                    );
                }
                Err(err) => tracing::warn!(
                    "cpu_turbo: fence_wait detour failed at title+{:#x}: {err}",
                    spec.fence_wait.rva
                ),
            }
        }

        // 2. RAGE job worker adaptive spin-before-sleep (`+0x0221_C3A0`).
        // SAFETY: Mapped retail title `.text` before title startup.
        let job_sites_ok = unsafe {
            verify_call_site(img, &spec.job_worker_pop_call)
                && img.code_slice(
                    spec.job_worker_wait_verify_rva,
                    spec.job_worker_wait_verify_bytes.len(),
                ) == spec.job_worker_wait_verify_bytes
        };
        if !job_sites_ok {
            tracing::warn!(
                rva = format_args!("{:#x}", spec.job_worker_pop_call.rva),
                "cpu_turbo: job worker call-site mismatch; skipping adaptive spin hook"
            );
        } else {
            let orig_pop = rel32_call_target(
                img.rva(spec.job_worker_pop_call.rva),
                &spec.job_worker_pop_call.bytes,
            );
            JOB_POP_ORIG_ADDR.store(orig_pop, Ordering::Release);
            // SAFETY: Verified 5-byte `call rel32` site before title startup.
            match unsafe {
                img.install_call_site(
                    &spec.job_worker_pop_call,
                    hook_job_worker_try_pop as *const () as usize,
                )
            } {
                Ok(()) => {
                    installed += 1;
                    tracing::info!(
                        rva = format_args!("{:#x}", spec.job_worker_pop_call.rva),
                        update_spin_us = JOB_SPIN_UPDATE_PHASE_US,
                        overlap_spin_us = JOB_SPIN_OVERLAP_PHASE_US,
                        max_spinners = max_job_spinners(),
                        "cpu_turbo: installed phase-aware RAGE job worker spin-before-sleep"
                    );
                }
                Err(err) => tracing::warn!(
                    "cpu_turbo: job worker call-site patch failed at title+{:#x}: {err}",
                    spec.job_worker_pop_call.rva
                ),
            }
        }

        // 3. Waker-side SetEvent syscall elision (`+0x0221_C3BD` + `+0x04DA_42B1`).
        if wake_elision_on {
            if !verify_wake_elision_sites(img) {
                tracing::warn!(
                    wait_rva = format_args!("{:#x}", JOB_WORKER_WAIT_CALL.rva),
                    waker_rva = format_args!("{:#x}", JOB_WAKER_SET_EVENT_CALL.rva),
                    "cpu_turbo: wake-elision anchor/call-site mismatch; keeping stock SetEvent/WaitForSingleObject"
                );
            } else {
                let orig_wait = rel32_call_target(
                    img.rva(JOB_WORKER_WAIT_CALL.rva),
                    &JOB_WORKER_WAIT_CALL.bytes,
                );
                let orig_set = rel32_call_target(
                    img.rva(JOB_WAKER_SET_EVENT_CALL.rva),
                    &JOB_WAKER_SET_EVENT_CALL.bytes,
                );
                JOB_WAIT_ORIG_ADDR.store(orig_wait, Ordering::Release);
                JOB_WAKER_SET_EVENT_ORIG_ADDR.store(orig_set, Ordering::Release);
                // SAFETY: Both 5-byte call sites and surrounding instructions were verified above
                // before title threads have started.
                match unsafe {
                    img.install_call_site(
                        &JOB_WORKER_WAIT_CALL,
                        hook_job_worker_wait_event as *const () as usize,
                    )
                } {
                    Ok(()) => {
                        // Capture the live 5 patched bytes immediately so rollback can restore
                        // `JOB_WORKER_WAIT_CALL.bytes` via `install_patch` if the second site fails.
                        let mut patched_wait_bytes = [0u8; 5];
                        // SAFETY: Mapped retail `.text`; `install_call_site` just wrote 5 bytes here.
                        patched_wait_bytes.copy_from_slice(unsafe {
                            img.code_slice(JOB_WORKER_WAIT_CALL.rva, 5)
                        });
                        match unsafe {
                            img.install_call_site(
                                &JOB_WAKER_SET_EVENT_CALL,
                                hook_job_waker_set_event as *const () as usize,
                            )
                        } {
                            Ok(()) => {
                                installed += 1;
                                tracing::info!(
                                    wait_rva = format_args!("{:#x}", JOB_WORKER_WAIT_CALL.rva),
                                    waker_rva = format_args!("{:#x}", JOB_WAKER_SET_EVENT_CALL.rva),
                                    slots = MAX_WAKE_ELISION_SLOTS,
                                    "cpu_turbo: installed deadlock-free SeqCst waker-side SetEvent syscall elision"
                                );
                            }
                            Err(err) => {
                                // Roll back worker wait hook using the live patched bytes so
                                // waker/worker can never stay half-installed.
                                let rollback_res = unsafe {
                                    rollback_call_site(
                                        img,
                                        &JOB_WORKER_WAIT_CALL,
                                        &patched_wait_bytes,
                                    )
                                };
                                JOB_WAIT_ORIG_ADDR.store(0, Ordering::Release);
                                JOB_WAKER_SET_EVENT_ORIG_ADDR.store(0, Ordering::Release);
                                tracing::warn!(
                                    rollback_ok = rollback_res.is_ok(),
                                    "cpu_turbo: waker SetEvent call-site patch failed at title+{:#x}: {err}",
                                    JOB_WAKER_SET_EVENT_CALL.rva
                                );
                            }
                        }
                    }
                    Err(err) => {
                        JOB_WAIT_ORIG_ADDR.store(0, Ordering::Release);
                        JOB_WAKER_SET_EVENT_ORIG_ADDR.store(0, Ordering::Release);
                        tracing::warn!(
                            "cpu_turbo: worker WaitForSingleObject call-site patch failed at title+{:#x}: {err}",
                            JOB_WORKER_WAIT_CALL.rva
                        );
                    }
                }
            }
        } else {
            tracing::info!(
                "cpu_turbo: waker-side SetEvent elision disabled via PEGASUS_JOB_WAKE_ELISION=0"
            );
        }
    } else {
        tracing::info!("cpu_turbo: fence wait & job worker spin disabled via PEGASUS_CPU_TURBO=0");
    }

    if xbl_stub_on {
        // 3. Embedded XSAPI `XblInitialize` stub (`+0x055E_A1B0`).
        // SAFETY: Mapped retail title `.text` before title startup.
        let caller_ok = unsafe {
            img.code_slice(
                spec.xbl_init_caller_verify_rva,
                spec.xbl_init_caller_verify_bytes.len(),
            ) == spec.xbl_init_caller_verify_bytes
        };
        if !caller_ok {
            tracing::warn!(
                rva = format_args!("{:#x}", spec.xbl_init_caller_verify_rva),
                "cpu_turbo: XblInitialize caller anchor mismatch; skipping stub"
            );
        } else {
            // SAFETY: Verified prologue and sole caller before title threads start.
            match unsafe {
                img.install_replace(
                    &spec.xbl_initialize,
                    hook_xbl_initialize as *const () as usize,
                )
            } {
                Ok(()) => {
                    installed += 1;
                    tracing::info!(
                        rva = format_args!("{:#x}", spec.xbl_initialize.rva),
                        "cpu_turbo: installed byte-verified XblInitialize online-service stub"
                    );
                }
                Err(err) => tracing::warn!(
                    "cpu_turbo: XblInitialize replace failed at title+{:#x}: {err}",
                    spec.xbl_initialize.rva
                ),
            }
        }
    } else {
        tracing::info!("cpu_turbo: XblInitialize stub disabled via PEGASUS_XBL_STUB=0");
    }

    tracing::debug!(installed, "cpu_turbo: initialization complete");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fence_reached_handles_normal_ordering_and_56bit_wraparound() {
        assert!(fence_reached(0, 0));
        assert!(fence_reached(100, 100));
        assert!(fence_reached(101, 100));
        assert!(!fence_reached(99, 100));

        // 56-bit wrap boundary: completed wrapped past 0, target just below 2^56.
        assert!(fence_reached(5, FENCE_VALUE_MASK));
        assert!(!fence_reached(FENCE_VALUE_MASK, 5));

        // Upper 8 tag bits are ignored on completed value.
        assert!(fence_reached(0xAB00_0000_0000_0064, 100));
        assert!(!fence_reached(0xAB00_0000_0000_0063, 100));
    }

    #[test]
    fn xbl_initialize_stub_rejects_null_and_returns_s_ok_for_valid_args() {
        assert_eq!(xbl_initialize_result(0), HRESULT_E_INVALIDARG);
        assert_eq!(xbl_initialize_result(0x0000_7FF0_0010_0000), 0);
    }

    #[test]
    fn env_toggles_default_on_and_honor_off_values() {
        assert!(parse_env_default_on(None));
        assert!(parse_env_default_on(Some(OsStr::new("1"))));
        assert!(!parse_env_default_on(Some(OsStr::new("0"))));
        assert!(!parse_env_default_on(Some(OsStr::new("off"))));
        assert!(!parse_env_default_on(Some(OsStr::new("FALSE"))));
    }

    #[test]
    fn job_spinner_concurrency_cap_bounds_8c_and_releases_on_drop() {
        assert_eq!(max_job_spinners_for_logical_cpus(8), 1);
        assert_eq!(max_job_spinners_for_logical_cpus(16), 1);
        assert_eq!(max_job_spinners_for_logical_cpus(24), 2);
        assert_eq!(max_job_spinners_for_logical_cpus(32), 2);

        let active = AtomicU32::new(0);
        let g1 = SpinnerSlotGuard::try_enter(&active, 1).expect("first spinner acquires");
        assert_eq!(active.load(Ordering::Relaxed), 1);
        assert!(
            SpinnerSlotGuard::try_enter(&active, 1).is_none(),
            "second spinner must park immediately when cap is 1"
        );
        drop(g1);
        assert_eq!(active.load(Ordering::Relaxed), 0);
        let _g2 = SpinnerSlotGuard::try_enter(&active, 1).expect("slot reusable after drop");
        assert_eq!(active.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn phase_aware_spin_budget_zeros_on_blocked_waits_background_pool_and_8c_saturation() {
        // Active update/sim phase on 8C/16T (7800X3D): Pool 0/1 gets 12 µs, Pool 3 gets 4 µs, Pool 2 gets 0 µs.
        assert_eq!(phase_spin_budget_us(0, 0, 0, 16), JOB_SPIN_UPDATE_PHASE_US);
        assert_eq!(phase_spin_budget_us(1, 0, 0, 16), JOB_SPIN_UPDATE_PHASE_US);
        assert_eq!(phase_spin_budget_us(3, 0, 0, 16), JOB_SPIN_AUDIO_PHASE_US);
        assert_eq!(phase_spin_budget_us(2, 0, 0, 16), 0);

        // Blocked render/GPU fence wait: 0 µs across ALL pools so 8C never burns V-Cache spinning!
        for pool in 0..=3 {
            assert_eq!(phase_spin_budget_us(pool, 1, 0, 16), 0);
            assert_eq!(phase_spin_budget_us(pool, 1, 0, 32), 0);
        }

        // Very light subrender overlap on 8C/16T (2 workers < 4 cutoff): brief 4 µs spin.
        assert_eq!(phase_spin_budget_us(0, 0, 2, 16), JOB_SPIN_OVERLAP_PHASE_US);
        // Active subrender fan-out on 8C/16T (>= 4 workers): 0 µs spin to preserve V-Cache!
        assert_eq!(phase_spin_budget_us(0, 0, 4, 16), 0);
        assert_eq!(phase_spin_budget_us(0, 0, 8, 16), 0);
        assert_eq!(phase_spin_budget_us(1, 0, 8, 16), 0);
        // High-core 16C/32T CPU with 8 subrender workers still retains 4 µs overlap spin.
        assert_eq!(phase_spin_budget_us(0, 0, 8, 32), JOB_SPIN_OVERLAP_PHASE_US);
    }

    #[test]
    fn wake_elision_skips_set_event_while_active_fires_when_asleep_and_falls_back_on_overflow() {
        let table: WakeElisionTable<2> = WakeElisionTable::new();
        let mut os_sets = 0u32;
        let mut os_waits = 0u32;

        // 1. Worker active/spinning (not asleep_in_os): waker elides SetEvent!
        assert_eq!(
            table.waker_notify(0x1001, || {
                os_sets += 1;
                1
            }),
            1
        );
        assert_eq!(
            os_sets, 0,
            "SetEvent must be elided while worker is not asleep"
        );

        // 2. Worker now attempts to sleep: sees wake_pending == true and skips WaitForSingleObject!
        assert_eq!(
            table.worker_wait(0x1001, || {
                os_waits += 1;
                0
            }),
            0
        );
        assert_eq!(
            os_waits, 0,
            "worker must consume pending wake without OS sleep"
        );

        // 3. Second wait with no pending wake enters OS wait and exposes asleep_in_os == true
        //    so a concurrent waker issues SetEvent.
        let mut woke_inside = false;
        assert_eq!(
            table.worker_wait(0x1001, || {
                os_waits += 1;
                table.waker_notify(0x1001, || {
                    woke_inside = true;
                    os_sets += 1;
                    1
                });
                0
            }),
            0
        );
        assert!(
            woke_inside,
            "waker must issue SetEvent while worker is asleep_in_os"
        );
        assert_eq!(os_sets, 1);
        assert_eq!(os_waits, 1);

        // 3b. Regression guard (`D46-C1`): waking from OS sleep must NOT leave a stale `WOKEN`
        //     flag that causes a spurious wait-elision / double-spin on the very next empty cycle!
        assert_eq!(
            table.worker_wait(0x1001, || {
                os_waits += 1;
                0
            }),
            0
        );
        assert_eq!(
            os_waits, 2,
            "next empty cycle after OS wake must enter OS wait directly with zero stale double-spin"
        );

        // 4. Table capacity overflow (slot 3 on a 2-slot table) fails safe to real OS syscalls.
        table.waker_notify(0x1002, || 1);
        assert_eq!(
            table.waker_notify(0x1003, || {
                os_sets += 1;
                1
            }),
            1
        );
        assert_eq!(
            os_sets, 2,
            "table overflow must fall back directly to OS SetEvent"
        );

        let (elided, issued, wait_elided, wait_os) = table.stats();
        assert_eq!(elided, 2); // 0x1001 initial + 0x1002 initial
        assert_eq!(issued, 2); // 0x1001 asleep + 0x1003 overflow
        assert_eq!(wait_elided, 1);
        assert_eq!(wait_os, 2);
    }

    #[test]
    fn wake_elision_multithreaded_stress_zero_missed_wakeups() {
        use std::sync::atomic::AtomicBool;
        use std::sync::{Arc, Condvar, Mutex};
        use std::time::Duration;

        struct AutoResetEvent {
            lock: Mutex<bool>,
            cv: Condvar,
        }

        impl AutoResetEvent {
            fn new() -> Self {
                Self {
                    lock: Mutex::new(false),
                    cv: Condvar::new(),
                }
            }

            fn set(&self) -> i32 {
                let mut signaled = self.lock.lock().unwrap();
                *signaled = true;
                self.cv.notify_one();
                1
            }

            fn wait(&self) -> u32 {
                let mut signaled = self.lock.lock().unwrap();
                while !*signaled {
                    let (guard, timeout) = self
                        .cv
                        .wait_timeout(signaled, Duration::from_secs(5))
                        .unwrap();
                    signaled = guard;
                    assert!(
                        !timeout.timed_out(),
                        "MISSED WAKEUP DETECTED in WakeElisionTable stress test!"
                    );
                }
                *signaled = false;
                0
            }
        }

        const WORKERS: usize = 4;
        const PRODUCERS: usize = 4;
        const JOBS_PER_PRODUCER: u64 = 5_000;
        const TOTAL_JOBS: u64 = (PRODUCERS as u64) * JOBS_PER_PRODUCER;

        struct SharedPool {
            table: WakeElisionTable<16>,
            pending_jobs: AtomicU64,
            completed_jobs: AtomicU64,
            shutdown: AtomicBool,
            awake: [AtomicU32; WORKERS],
            events: [AutoResetEvent; WORKERS],
        }

        let pool = Arc::new(SharedPool {
            table: WakeElisionTable::new(),
            pending_jobs: AtomicU64::new(0),
            completed_jobs: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            awake: [const { AtomicU32::new(1) }; WORKERS],
            events: std::array::from_fn(|_| AutoResetEvent::new()),
        });

        let try_pop = |p: &SharedPool| -> bool {
            let mut cur = p.pending_jobs.load(Ordering::Acquire);
            while cur > 0 {
                match p.pending_jobs.compare_exchange_weak(
                    cur,
                    cur - 1,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return true,
                    Err(obs) => cur = obs,
                }
            }
            false
        };

        let mut worker_handles = Vec::with_capacity(WORKERS);
        for w in 0..WORKERS {
            let p = Arc::clone(&pool);
            worker_handles.push(std::thread::spawn(move || {
                let handle_id = 0x5000 + w;
                loop {
                    if try_pop(&p) {
                        p.completed_jobs.fetch_add(1, Ordering::Release);
                        continue;
                    }
                    if p.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    // Mirror RAGE's exact `xchg [worker+0x10], 0` -> spin `try_pop` -> `wait_event` sequence.
                    p.awake[w].swap(0, Ordering::SeqCst);
                    let mut popped = false;
                    // Brief adaptive spin (~200 iterations) to exercise waker-side SetEvent elision.
                    for _ in 0..200 {
                        if try_pop(&p) {
                            popped = true;
                            break;
                        }
                        if p.shutdown.load(Ordering::Acquire) {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    if popped {
                        p.awake[w].store(1, Ordering::SeqCst);
                        p.completed_jobs.fetch_add(1, Ordering::Release);
                        continue;
                    }
                    if p.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    p.table.worker_wait(handle_id, || p.events[w].wait());
                }
            }));
        }

        let mut prod_handles = Vec::with_capacity(PRODUCERS);
        for prod in 0..PRODUCERS {
            let p = Arc::clone(&pool);
            prod_handles.push(std::thread::spawn(move || {
                for j in 0..JOBS_PER_PRODUCER {
                    p.pending_jobs.fetch_add(1, Ordering::SeqCst);
                    // Mirror RAGE's waker (`0x144da4240`): claim a sleeping worker atomically
                    // after publishing the job (SeqCst pair with worker's `awake.swap(0, SeqCst)`).
                    for w in 0..WORKERS {
                        let idx = (prod + w + (j as usize)) % WORKERS;
                        if p.awake[idx]
                            .compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst)
                            .is_ok()
                        {
                            p.table.waker_notify(0x5000 + idx, || p.events[idx].set());
                            break;
                        }
                    }
                    // Periodic micro-pauses force real transitions into OS sleep so BOTH
                    // SetEvent elision and OS wake paths get exercised under contention.
                    if (j & 0xFF) == 0xFF {
                        std::thread::sleep(Duration::from_micros(50));
                    }
                }
            }));
        }

        for h in prod_handles {
            h.join().unwrap();
        }
        // Wait strictly with NO fallback re-waker: any lost wakeup causes an immediate assertion failure.
        let deadline = Instant::now() + Duration::from_secs(5);
        while pool.completed_jobs.load(Ordering::Acquire) < TOTAL_JOBS {
            assert!(
                Instant::now() < deadline,
                "stalled at {}/{} completed jobs — missed wakeup!",
                pool.completed_jobs.load(Ordering::Acquire),
                TOTAL_JOBS
            );
            std::thread::yield_now();
        }

        // Shutdown mirrors RAGE's unhooked direct SetEvent at `0x14221c417`.
        pool.shutdown.store(true, Ordering::SeqCst);
        for w in 0..WORKERS {
            pool.events[w].set();
        }
        for h in worker_handles {
            h.join().unwrap();
        }

        assert_eq!(pool.completed_jobs.load(Ordering::Acquire), TOTAL_JOBS);
        let (elided, issued, _wait_elided, _wait_os) = pool.table.stats();
        assert!(
            elided > 0,
            "expected waker-side SetEvent elision during active spin bursts (elided={elided}, issued={issued})"
        );
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn partial_install_rollback_restores_exact_original_call_site_bytes() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        let mem = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        };
        assert!(!mem.is_null());
        unsafe {
            let base = mem as usize;
            let site = CallSite {
                rva: 0x40,
                bytes: JOB_WORKER_WAIT_CALL.bytes,
            };
            std::ptr::copy_nonoverlapping(
                site.bytes.as_ptr(),
                (base + site.rva) as *mut u8,
                site.bytes.len(),
            );
            let img = TitleImage::new(base);
            let fake_patched: [u8; 5] = [0xE8, 0x11, 0x22, 0x33, 0x44];
            img.install_patch(site.rva, &site.bytes, &fake_patched)
                .expect("simulate first call-site patch");
            assert_eq!(img.code_slice(site.rva, 5), &fake_patched);

            rollback_call_site(img, &site, &fake_patched).expect("rollback must succeed");
            assert_eq!(img.code_slice(site.rva, 5), &site.bytes);

            let _ = VirtualFree(mem, 0, MEM_RELEASE);
        }
    }
}
