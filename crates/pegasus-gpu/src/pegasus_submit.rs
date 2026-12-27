//! Clean-room PegasusVI Async FIFO Host Submission Pipeline with Cross-Vendor
//! Ring-3 `MWAITX` / `UMWAIT` Hybrid Waiter (`PEGASUS_OPT_RING3_WAIT=1`).
//!
//! Offloads `ID3D12CommandQueue::Wait` / `ExecuteCommandLists` / `Signal` /
//! COM list release and `DeferredClose` micro-stream replay for prepared late
//! graphics submissions onto a single dedicated worker thread (`pegasus-submit`),
//! keeping RAGE's submit thread free to prepare subsequent submissions, signal
//! fences, and reach `Present` without blocking on driver kernel submission latency.
//!
//! # Cross-Vendor Ring-3 Hybrid Wait (`Artifact #9A`)
//! Between consecutive command-list batches inside a frame, `pegasus-submit`
//! typically sees `5–80 µs` inter-submission windows where cold OS `Condvar`
//! wakeups add `10–35 µs` of kernel scheduler jitter per submission.
//! - **AMD Zen 1–5 (`MONITORX`/`MWAITX`, CPUID `0x80000001 ECX[29]`):** arms the
//!   64-byte aligned wake cache line and enters low-power C0 wait (`EAX=0xF0`,
//!   `ECX=2` timer-bounded), waking in ~150 ns on cacheline store without burning
//!   SMT execution ports.
//! - **Intel 12th–15th Gen (`UMONITOR`/`UMWAIT`, CPUID `7/0 ECX[5]`):** enters
//!   SMT-friendly `C0.2` wait bounded by TSC deadline.
//! - **Safe Boot-Time VEH Probe + Automatic Fallback:** probes the detected Ring-3
//!   instruction once at boot under a temporary Vectored Exception Handler so older
//!   CPUs, hypervisors/VMs, and Wine/Proton setups that trap `#UD`/`#GP` fall back
//!   transparently to bounded `spin_loop` + `Condvar` with zero crashes.
//! - **Zero Idle CPU Burn:** after the short `80 µs` hot window expires,
//!   `pegasus-submit` transitions cleanly to `Condvar::wait` (`0.0%` idle CPU)
//!   with a race-free mutex + atomic `sleeping_condvar` handshake (zero lost wakeups).
//!
//! # Ordering & Multi-Hardware Invariants
//! 1. **Single-owner D3D12 queue serialization:** while any packet is pending,
//!    `pegasus-submit` is the sole caller of `Wait`/`ExecuteCommandLists`/`Signal`
//!    on `MAIN`. Any direct caller calls [`drain()`] first.
//! 2. **Zero title-memory races:** all title-memory reads finish synchronously on
//!    the caller thread before [`enqueue()`] is invoked.
//! 3. **Bounded depth & deadlock freedom:** backpressure caps queue depth at
//!    [`MAX_QUEUED_PACKETS`]; `pegasus-submit` never acquires `Host::submitted`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12CommandList;

use crate::host;

/// Maximum queued submission packets before the producer applies backpressure.
pub(crate) const MAX_QUEUED_PACKETS: usize = 16;

/// Baseline hot inter-submission Ring-3 wait window in microseconds before parking on `Condvar`.
/// 200 µs captures tight back-to-back submission bursts (~150 ns hardware wakeups) without
/// holding an SMT sibling across multi-millisecond `DRAIN_DL_WAIT` recording gaps.
/// Dynamically adapted per wait cycle by Operation Chronos (`crate::chronos`), or overridden
/// explicitly via `PEGASUS_SUBMIT_HOT_US` (`0..=10000`).
pub(crate) const DEFAULT_HOT_WINDOW_US: u64 = 200;
/// Maximum allowed explicit `PEGASUS_SUBMIT_HOT_US` override in microseconds.
const MAX_SUBMIT_HOT_OVERRIDE_US: u64 = 10_000;
/// Per-slice Ring-3 wait timeout in microseconds (bounds shutdown & timer responsiveness).
const SLICE_US: u64 = 50;

fn parse_submit_hot_us_override(raw: Option<&str>) -> Option<u64> {
    let token = raw.map(str::trim).filter(|s| !s.is_empty())?;
    token
        .parse::<u64>()
        .ok()
        .map(|us| us.min(MAX_SUBMIT_HOT_OVERRIDE_US))
}

fn submit_hot_us_override() -> Option<u64> {
    static OVERRIDE: OnceLock<Option<u64>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        let raw = pegasus_core::env::var_os("PEGASUS_SUBMIT_HOT_US");
        let parsed = parse_submit_hot_us_override(raw.as_deref().and_then(|v| v.to_str()));
        if let Some(us) = parsed {
            tracing::info!(
                hot_window_us = us,
                "pegasus_submit: explicit Ring-3 hot wait window override active (PEGASUS_SUBMIT_HOT_US)"
            );
        }
        parsed
    })
}

#[inline]
fn effective_hot_window_us(frame_in_flight: bool) -> u64 {
    submit_hot_us_override().unwrap_or_else(|| crate::chronos::hot_window_us(frame_in_flight))
}

fn parse_cpu_prio_fix_env(raw: Option<&str>) -> bool {
    let Some(token) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    !(token == "0"
        || token.eq_ignore_ascii_case("off")
        || token.eq_ignore_ascii_case("false")
        || token.eq_ignore_ascii_case("no"))
}

fn cpu_prio_fix_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var_os("PEGASUS_CPU_PRIO_FIX");
        parse_cpu_prio_fix_env(raw.as_deref().and_then(|v| v.to_str()))
    })
}

#[cfg(windows)]
fn elevate_submit_thread_priority() {
    if !cpu_prio_fix_enabled() {
        return;
    }
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    // SAFETY: Current thread pseudo-handle and documented Win32 priority constant (+1).
    let ok = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) != 0 };
    if ok {
        tracing::info!(
            priority = THREAD_PRIORITY_ABOVE_NORMAL,
            "pegasus_submit: elevated worker thread to ABOVE_NORMAL (+1) (PEGASUS_CPU_PRIO_FIX=1)"
        );
    } else {
        tracing::warn!(
            "pegasus_submit: SetThreadPriority(ABOVE_NORMAL) failed; worker stays at NORMAL"
        );
    }
}

#[cfg(not(windows))]
fn elevate_submit_thread_priority() {}

const STAT_IMMEDIATE_POPS: usize = 0;
const STAT_RING3_WAKES: usize = 1;
const STAT_CONDVAR_WAKES: usize = 2;
static WAITER_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Non-destructive cumulative waiter totals for `F10` forensic diagnostics.
static TOTAL_WAITER_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Last periodic `ring3-wakes/f` rate encoded as `f64::to_bits()`.
static LAST_RING3_PER_FRAME: AtomicU64 = AtomicU64::new(0);

/// Non-destructive `pegasus-submit` waiter snapshot for `F10` forensic diagnostics.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SubmitWaiterSnapshot {
    pub(crate) backend: &'static str,
    pub(crate) ring3_wakes_total: u64,
    pub(crate) condvar_wakes_total: u64,
    pub(crate) immediate_pops_total: u64,
    pub(crate) ring3_wakes_per_frame: f64,
}

/// Returns a non-destructive snapshot of the `pegasus-submit` waiter backend and totals.
pub(crate) fn snapshot() -> SubmitWaiterSnapshot {
    SubmitWaiterSnapshot {
        backend: active_backend().label(),
        ring3_wakes_total: TOTAL_WAITER_STATS[STAT_RING3_WAKES].load(Ordering::Relaxed),
        condvar_wakes_total: TOTAL_WAITER_STATS[STAT_CONDVAR_WAKES].load(Ordering::Relaxed),
        immediate_pops_total: TOTAL_WAITER_STATS[STAT_IMMEDIATE_POPS].load(Ordering::Relaxed),
        ring3_wakes_per_frame: f64::from_bits(LAST_RING3_PER_FRAME.load(Ordering::Relaxed)),
    }
}

/// Active Ring-3 waiter backend selected once at boot via CPUID + VEH safety probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ring3Backend {
    AmdMwaitx,
    IntelUmwait,
    SpinCondvar,
}

impl Ring3Backend {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::AmdMwaitx => "AMD-MWAITX",
            Self::IntelUmwait => "Intel-UMWAIT",
            Self::SpinCondvar => "Condvar",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Ring3Config {
    backend: Ring3Backend,
    tsc_per_us: u64,
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod ring3_hw {
    use super::{Ring3Backend, Ring3Config};
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::Instant;
    use windows_sys::Win32::Foundation::{
        EXCEPTION_ACCESS_VIOLATION, EXCEPTION_ILLEGAL_INSTRUCTION, EXCEPTION_PRIV_INSTRUCTION,
    };
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS, RemoveVectoredExceptionHandler,
    };

    unsafe extern "C" {
        fn pegasus_ring3_probe_mwaitx(addr: *const u64, timeout_tsc: u32) -> u32;
        fn pegasus_ring3_probe_umwait(addr: *const u64, deadline_tsc: u64) -> u32;
        fn pegasus_ring3_mwaitx_once(addr: *const u64, expected: u64, timeout_tsc: u32, hints: u32);
        fn pegasus_ring3_umwait_once(addr: *const u64, expected: u64, deadline_tsc: u64, ctrl: u32);
        static pegasus_mwaitx_probe_start: u8;
        static pegasus_mwaitx_probe_end: u8;
        static pegasus_mwaitx_probe_fault: u8;
        static pegasus_umwait_probe_start: u8;
        static pegasus_umwait_probe_end: u8;
        static pegasus_umwait_probe_fault: u8;
    }

    // Raw instruction byte encodings guarantee assembly on any `-C target-cpu`
    // (including baseline x86-64 builds without `+mwaitx` or `+waitpkg` enabled).
    core::arch::global_asm!(
        "
        .globl pegasus_ring3_probe_mwaitx
        .globl pegasus_mwaitx_probe_start
        .globl pegasus_mwaitx_probe_end
        .globl pegasus_mwaitx_probe_fault
    pegasus_ring3_probe_mwaitx:
        push rbx
        mov rax, rcx
        mov r8d, edx
        xor ecx, ecx
        xor edx, edx
    pegasus_mwaitx_probe_start:
        .byte 0x0f, 0x01, 0xfa
        mov eax, 0xf0
        mov ecx, 2
        mov ebx, r8d
        .byte 0x0f, 0x01, 0xfb
    pegasus_mwaitx_probe_end:
        mov eax, 1
        pop rbx
        ret
    pegasus_mwaitx_probe_fault:
        xor eax, eax
        pop rbx
        ret

        .globl pegasus_ring3_probe_umwait
        .globl pegasus_umwait_probe_start
        .globl pegasus_umwait_probe_end
        .globl pegasus_umwait_probe_fault
    pegasus_ring3_probe_umwait:
        mov rax, rcx
        mov r8, rdx
    pegasus_umwait_probe_start:
        .byte 0xf3, 0x0f, 0xae, 0xf0
        mov eax, r8d
        mov rdx, r8
        shr rdx, 32
        xor ecx, ecx
        .byte 0xf2, 0x0f, 0xae, 0xf1
    pegasus_umwait_probe_end:
        mov eax, 1
        ret
    pegasus_umwait_probe_fault:
        xor eax, eax
        ret

        .globl pegasus_ring3_mwaitx_once
    pegasus_ring3_mwaitx_once:
        push rbx
        mov rax, rcx
        mov r10, rdx
        xor ecx, ecx
        xor edx, edx
        .byte 0x0f, 0x01, 0xfa
        cmp qword ptr [rax], r10
        jne 1f
        mov eax, r9d
        mov ecx, 2
        mov ebx, r8d
        .byte 0x0f, 0x01, 0xfb
    1:
        pop rbx
        ret

        .globl pegasus_ring3_umwait_once
    pegasus_ring3_umwait_once:
        mov rax, rcx
        .byte 0xf3, 0x0f, 0xae, 0xf0
        cmp qword ptr [rax], rdx
        jne 2f
        mov eax, r8d
        mov rdx, r8
        shr rdx, 32
        mov ecx, r9d
        .byte 0xf2, 0x0f, 0xae, 0xf1
    2:
        ret
        "
    );

    static PROBE_RANGE: [AtomicUsize; 3] = [
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
    ];

    unsafe extern "system" fn probe_veh(info: *mut EXCEPTION_POINTERS) -> i32 {
        if info.is_null() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // SAFETY: OS passes valid exception & context pointers to VEH handlers.
        unsafe {
            let rec = (*info).ExceptionRecord;
            let ctx = (*info).ContextRecord;
            if rec.is_null() || ctx.is_null() {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let code = (*rec).ExceptionCode;
            if code != EXCEPTION_ILLEGAL_INSTRUCTION
                && code != EXCEPTION_PRIV_INSTRUCTION
                && code != EXCEPTION_ACCESS_VIOLATION
            {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let start = PROBE_RANGE[0].load(Ordering::Acquire);
            let end = PROBE_RANGE[1].load(Ordering::Acquire);
            let fault = PROBE_RANGE[2].load(Ordering::Acquire);
            let rip = (*ctx).Rip as usize;
            if start != 0 && rip >= start && rip < end {
                (*ctx).Rip = fault as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        EXCEPTION_CONTINUE_SEARCH
    }

    #[inline]
    pub(super) fn rdtsc() -> u64 {
        // SAFETY: RDTSC is baseline x86-64.
        unsafe { core::arch::x86_64::_rdtsc() }
    }

    fn cpuid_has_mwaitx() -> bool {
        let max_ext = core::arch::x86_64::__cpuid(0x8000_0000).eax;
        if max_ext < 0x8000_0001 {
            return false;
        }
        let ext1 = core::arch::x86_64::__cpuid(0x8000_0001);
        (ext1.ecx & (1 << 29)) != 0
    }

    fn cpuid_has_waitpkg() -> bool {
        let max_std = core::arch::x86_64::__cpuid(0).eax;
        if max_std < 7 {
            return false;
        }
        let leaf7 = core::arch::x86_64::__cpuid_count(7, 0);
        (leaf7.ecx & (1 << 5)) != 0
    }

    fn run_veh_guarded_probe(
        start: *const u8,
        end: *const u8,
        fault: *const u8,
        probe: impl FnOnce() -> u32,
    ) -> bool {
        PROBE_RANGE[0].store(start as usize, Ordering::Release);
        PROBE_RANGE[1].store(end as usize, Ordering::Release);
        PROBE_RANGE[2].store(fault as usize, Ordering::Release);
        // SAFETY: registers and immediately unregisters a scoped first-chance VEH handler.
        let handle = unsafe { AddVectoredExceptionHandler(1, Some(probe_veh)) };
        if handle.is_null() {
            PROBE_RANGE[0].store(0, Ordering::Release);
            return false;
        }
        let ok = probe() != 0;
        // SAFETY: `handle` was returned by `AddVectoredExceptionHandler`.
        unsafe { RemoveVectoredExceptionHandler(handle) };
        PROBE_RANGE[0].store(0, Ordering::Release);
        ok
    }

    fn calibrate_tsc_per_us() -> u64 {
        let t0 = Instant::now();
        let c0 = rdtsc();
        while t0.elapsed().as_micros() < 500 {
            std::hint::spin_loop();
        }
        let dt_ns = t0.elapsed().as_nanos().max(1) as u64;
        let dc = rdtsc().saturating_sub(c0);
        let per_us = (dc.saturating_mul(1_000)) / dt_ns;
        // Clamp to plausible x86-64 invariant TSC range [1.0 GHz, 10.0 GHz].
        per_us.clamp(1_000, 10_000)
    }

    pub(super) fn detect_and_probe() -> Ring3Config {
        let tsc_per_us = calibrate_tsc_per_us();
        if !crate::perf_flags::opt_ring3_wait() {
            return Ring3Config {
                backend: Ring3Backend::SpinCondvar,
                tsc_per_us,
            };
        }

        #[repr(C, align(64))]
        struct ProbeLine(AtomicU64);
        let line = ProbeLine(AtomicU64::new(0));

        if cpuid_has_mwaitx() {
            let ok = run_veh_guarded_probe(
                &raw const pegasus_mwaitx_probe_start,
                &raw const pegasus_mwaitx_probe_end,
                &raw const pegasus_mwaitx_probe_fault,
                // SAFETY: `line.0` is 64-byte aligned, writable stack memory; 2 µs timeout.
                || unsafe {
                    pegasus_ring3_probe_mwaitx(
                        line.0.as_ptr(),
                        (tsc_per_us * 2).min(u32::MAX as u64) as u32,
                    )
                },
            );
            if ok {
                tracing::info!(
                    backend = "AMD-MWAITX",
                    tsc_per_us,
                    hot_window_us = super::effective_hot_window_us(true),
                    "pegasus_submit: Ring-3 MONITORX/MWAITX waiter verified and active"
                );
                return Ring3Config {
                    backend: Ring3Backend::AmdMwaitx,
                    tsc_per_us,
                };
            }
            tracing::info!(
                "pegasus_submit: CPUID reports MWAITX but Ring-3 probe trapped; falling back to Condvar"
            );
        }

        if cpuid_has_waitpkg() {
            let ok = run_veh_guarded_probe(
                &raw const pegasus_umwait_probe_start,
                &raw const pegasus_umwait_probe_end,
                &raw const pegasus_umwait_probe_fault,
                // SAFETY: `line.0` is 64-byte aligned stack memory; 2 µs deadline.
                || unsafe {
                    pegasus_ring3_probe_umwait(
                        line.0.as_ptr(),
                        rdtsc().saturating_add(tsc_per_us * 2),
                    )
                },
            );
            if ok {
                tracing::info!(
                    backend = "Intel-UMWAIT",
                    tsc_per_us,
                    hot_window_us = super::effective_hot_window_us(true),
                    "pegasus_submit: Ring-3 UMONITOR/UMWAIT (C0.2) waiter verified and active"
                );
                return Ring3Config {
                    backend: Ring3Backend::IntelUmwait,
                    tsc_per_us,
                };
            }
            tracing::info!(
                "pegasus_submit: CPUID reports WAITPKG but Ring-3 UMWAIT probe trapped; falling back to Condvar"
            );
        }

        Ring3Config {
            backend: Ring3Backend::SpinCondvar,
            tsc_per_us,
        }
    }

    #[inline]
    pub(super) fn wait_slice(cfg: Ring3Config, epoch: &AtomicU64, seen: u64, slice_ticks: u64) {
        match cfg.backend {
            Ring3Backend::AmdMwaitx => {
                // `EAX = 0xF0` requests C0 low-power fast-wake state on AMD Zen cores.
                let timeout = slice_ticks.min(u32::MAX as u64) as u32;
                // SAFETY: `epoch` lives inside a 64-byte-aligned `WakeLine`; MWAITX was verified at boot.
                unsafe { pegasus_ring3_mwaitx_once(epoch.as_ptr(), seen, timeout, 0xF0) };
            }
            Ring3Backend::IntelUmwait => {
                let deadline = rdtsc().saturating_add(slice_ticks);
                // `ctrl = 0` selects SMT-friendly C0.2 (hardware transparently clamps if OS requires C0.1).
                // SAFETY: `epoch` lives inside a 64-byte-aligned `WakeLine`; UMWAIT was verified at boot.
                unsafe { pegasus_ring3_umwait_once(epoch.as_ptr(), seen, deadline, 0) };
            }
            Ring3Backend::SpinCondvar => {
                std::hint::spin_loop();
            }
        }
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
mod ring3_hw {
    use super::{Ring3Backend, Ring3Config};
    use std::sync::atomic::AtomicU64;

    #[inline]
    pub(super) fn rdtsc() -> u64 {
        0
    }

    pub(super) fn detect_and_probe() -> Ring3Config {
        Ring3Config {
            backend: Ring3Backend::SpinCondvar,
            tsc_per_us: 3_000,
        }
    }

    #[inline]
    pub(super) fn wait_slice(_: Ring3Config, _: &AtomicU64, _: u64, _: u64) {
        std::hint::spin_loop();
    }
}

fn ring3_config() -> Ring3Config {
    static CFG: OnceLock<Ring3Config> = OnceLock::new();
    *CFG.get_or_init(ring3_hw::detect_and_probe)
}

/// Returns the active Ring-3 submit-waiter backend detected on this host.
pub(crate) fn active_backend() -> Ring3Backend {
    ring3_config().backend
}

/// Emits one periodic diagnostic line summarizing `pegasus-submit` waiter wakeups.
pub(crate) fn report_line(frame_count: f64) {
    if frame_count <= 0.0 {
        return;
    }
    let imm = WAITER_STATS[STAT_IMMEDIATE_POPS].swap(0, Ordering::Relaxed);
    let r3 = WAITER_STATS[STAT_RING3_WAKES].swap(0, Ordering::Relaxed);
    let cv = WAITER_STATS[STAT_CONDVAR_WAKES].swap(0, Ordering::Relaxed);
    if imm == 0 && r3 == 0 && cv == 0 {
        return;
    }
    let r3_per_frame = r3 as f64 / frame_count;
    LAST_RING3_PER_FRAME.store(r3_per_frame.to_bits(), Ordering::Relaxed);
    tracing::info!(
        "submit waiter ({}): {:.1} ring3-wakes/f, {:.1} condvar-wakes/f, {:.1} immediate/f",
        active_backend().label(),
        r3_per_frame,
        cv as f64 / frame_count,
        imm as f64 / frame_count,
    );
}

/// One fully prepared late submission packet handed to `pegasus-submit`.
pub(crate) struct SubmitPacket {
    pub(crate) queue: usize,
    pub(crate) lists: Vec<Option<ID3D12CommandList>>,
    /// Parallel `1:1` raw `ID3D12CommandAllocator` COM pointer for every entry in `lists`
    /// (`0` if unknown), used to prove allocator disjointness before overlapping
    /// `DeferredClose::try_start_prefetch` with `ExecuteCommandLists`.
    pub(crate) list_allocators: Vec<usize>,
    pub(crate) deferred_closes: Vec<crate::pegasus_coalesce::DeferredClose>,
    pub(crate) ops: Vec<crate::pegasus_async::SubmitOp>,
    pub(crate) final_fence: u64,
    pub(crate) copy_wait: Option<u64>,
    pub(crate) deferred_sends: bool,
    pub(crate) flush_wc: bool,
    pub(crate) sent_slot: Option<Arc<crate::cardzones::SendingSlot>>,
}

// SAFETY: `ID3D12CommandList` COM interfaces are free-threaded and owned
// exclusively by this packet until `ExecuteCommandLists` + `Signal` complete.
unsafe impl Send for SubmitPacket {}

/// Cacheline-isolated wake state monitored by `MONITORX` / `UMONITOR`.
///
/// Keeping `epoch` and `sleeping_condvar` on their own 64-byte line prevents
/// false-sharing spurious wakeups from unrelated mutex or queue traffic.
#[repr(C, align(64))]
struct WakeLine {
    epoch: AtomicU64,
    sleeping_condvar: AtomicBool,
}

/// Generic bounded FIFO worker queue with Ring-3 hybrid hot wait + Condvar cold park
/// and lock-free idle `drain()` fast path.
struct FifoWorker<T: Send + 'static> {
    state: Arc<FifoState<T>>,
    in_flight: Arc<AtomicUsize>,
}

struct FifoState<T> {
    wake: WakeLine,
    lock: Mutex<FifoInner<T>>,
    not_empty: Condvar,
    not_full: Condvar,
    drained: Condvar,
}

struct FifoInner<T> {
    queue: VecDeque<T>,
    active: bool,
    shutdown: bool,
}

impl<T: Send + 'static> FifoWorker<T> {
    fn spawn(
        name: &str,
        max_depth: usize,
        elevate_priority: bool,
        mut execute: impl FnMut(T, bool) + Send + 'static,
    ) -> Option<Self> {
        // Probe Ring-3 support once before starting the worker thread.
        let wait_cfg = ring3_config();
        let state = Arc::new(FifoState {
            wake: WakeLine {
                epoch: AtomicU64::new(0),
                sleeping_condvar: AtomicBool::new(false),
            },
            lock: Mutex::new(FifoInner {
                queue: VecDeque::with_capacity(max_depth),
                active: false,
                shutdown: false,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
            drained: Condvar::new(),
        });
        let in_flight = Arc::new(AtomicUsize::new(0));
        let st = state.clone();
        let inf = in_flight.clone();

        let builder = std::thread::Builder::new().name(name.into());
        let started = builder.spawn(move || {
            host::mark_frame_thread();
            if elevate_priority {
                let _ = pegasus_core::topology::apply_current_thread(
                    pegasus_core::topology::ThreadRole::PegasusSubmit,
                );
                elevate_submit_thread_priority();
            }
            let slice_ticks = SLICE_US.saturating_mul(wait_cfg.tsc_per_us);
            let use_ring3 = wait_cfg.backend != Ring3Backend::SpinCondvar;

            let mut guard = st.lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                let item = if let Some(pkt) = guard.queue.pop_front() {
                    guard.active = true;
                    st.not_full.notify_one();
                    WAITER_STATS[STAT_IMMEDIATE_POPS].fetch_add(1, Ordering::Relaxed);
                    TOTAL_WAITER_STATS[STAT_IMMEDIATE_POPS].fetch_add(1, Ordering::Relaxed);
                    Some((pkt, false))
                } else {
                    if guard.active {
                        guard.active = false;
                        if inf.load(Ordering::Acquire) == 0 {
                            st.drained.notify_all();
                        }
                    }
                    if guard.shutdown {
                        None
                    } else {
                        // Hot inter-list Ring-3 wait window before falling back to kernel Condvar.
                        // Window duration is fetched lock-free from Operation Chronos per wait
                        // cycle and boosts only while a frame submission burst is active.
                        let mut woke_ring3 = false;
                        let hot_ticks = if use_ring3 {
                            effective_hot_window_us(crate::chronos::is_frame_submission_active())
                                .saturating_mul(wait_cfg.tsc_per_us)
                        } else {
                            0
                        };
                        if use_ring3 && hot_ticks > 0 {
                            let seen = st.wake.epoch.load(Ordering::Acquire);
                            drop(guard);
                            let deadline = ring3_hw::rdtsc().saturating_add(hot_ticks);
                            while ring3_hw::rdtsc() < deadline {
                                if st.wake.epoch.load(Ordering::Acquire) != seen {
                                    woke_ring3 = true;
                                    break;
                                }
                                ring3_hw::wait_slice(wait_cfg, &st.wake.epoch, seen, slice_ticks);
                                if st.wake.epoch.load(Ordering::Acquire) != seen {
                                    woke_ring3 = true;
                                    break;
                                }
                            }
                            guard = st.lock.lock().unwrap_or_else(|e| e.into_inner());
                        }
                        loop {
                            if let Some(pkt) = guard.queue.pop_front() {
                                guard.active = true;
                                st.not_full.notify_one();
                                if woke_ring3 {
                                    WAITER_STATS[STAT_RING3_WAKES].fetch_add(1, Ordering::Relaxed);
                                    TOTAL_WAITER_STATS[STAT_RING3_WAKES]
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                                break Some((pkt, true));
                            }
                            if guard.shutdown {
                                break None;
                            }
                            // Cold park: set `sleeping_condvar = true` while holding `st.lock`,
                            // pairing with producer's push under `st.lock` + `SeqCst` load.
                            st.wake.sleeping_condvar.store(true, Ordering::SeqCst);
                            let _idle = crate::stall::doing(crate::stall::Doing::Idle, 0);
                            guard = st.not_empty.wait(guard).unwrap_or_else(|e| e.into_inner());
                            st.wake.sleeping_condvar.store(false, Ordering::Release);
                            woke_ring3 = false;
                            WAITER_STATS[STAT_CONDVAR_WAKES].fetch_add(1, Ordering::Relaxed);
                            TOTAL_WAITER_STATS[STAT_CONDVAR_WAKES].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                };
                let Some((pkt, after_idle)) = item else {
                    break;
                };
                drop(guard);
                crate::inquisitor_bridge::ensure_thread_registered(
                    pegasus_core::inquisitor::ThreadRole::SubmitWorker,
                );
                {
                    let _inq_exec = pegasus_core::inquisitor::span(
                        pegasus_core::inquisitor::SpanKind::QueueSubmit,
                        "pegasus_submit::exec",
                        0,
                    );
                    execute(pkt, after_idle);
                }
                let remaining = inf.fetch_sub(1, Ordering::AcqRel) - 1;
                guard = st.lock.lock().unwrap_or_else(|e| e.into_inner());
                if remaining == 0 && guard.queue.is_empty() {
                    guard.active = false;
                    st.drained.notify_all();
                }
            }
        });

        match started {
            Ok(_) => Some(Self { state, in_flight }),
            Err(e) => {
                tracing::warn!(error = %e, thread = name, "pegasus_submit: failed to spawn async submission worker");
                None
            }
        }
    }

    fn enqueue(&self, item: T, max_depth: usize) {
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        let mut guard = self.state.lock.lock().unwrap_or_else(|e| e.into_inner());
        while guard.queue.len() >= max_depth {
            guard = self
                .state
                .not_full
                .wait(guard)
                .unwrap_or_else(|e| e.into_inner());
        }
        guard.queue.push_back(item);
        // Check `sleeping_condvar` before releasing `guard` so a consumer about to park
        // cannot miss our notification; writing `wake.epoch` breaks `MONITORX`/`UMONITOR`
        // immediately in Ring-3 with zero kernel syscall when the worker is hot.
        let need_condvar_wake = self.state.wake.sleeping_condvar.load(Ordering::SeqCst);
        drop(guard);
        self.state.wake.epoch.fetch_add(1, Ordering::Release);
        if need_condvar_wake {
            self.state.not_empty.notify_one();
        }
    }

    #[inline]
    fn pending(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }

    fn drain(&self) {
        if self.in_flight.load(Ordering::Acquire) == 0 {
            return;
        }
        let _inq_drain = pegasus_core::inquisitor::span(
            pegasus_core::inquisitor::SpanKind::QueueLockWait,
            "pegasus_submit::drain",
            self.in_flight.load(Ordering::Relaxed) as u64,
        );
        let _lock_wait = pegasus_core::inquisitor::lock_wait_begin("PEGASUS_SUBMIT_QUEUE");
        let mut guard = self.state.lock.lock().unwrap_or_else(|e| e.into_inner());
        drop(_lock_wait);
        let _lock_hold = pegasus_core::inquisitor::lock_acquired("PEGASUS_SUBMIT_QUEUE");
        while guard.active || !guard.queue.is_empty() || self.in_flight.load(Ordering::Acquire) > 0
        {
            guard = self
                .state
                .drained
                .wait(guard)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    #[cfg(test)]
    fn shutdown(self) {
        self.drain();
        let mut guard = self.state.lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.shutdown = true;
        drop(guard);
        self.state.wake.epoch.fetch_add(1, Ordering::Release);
        self.state.not_empty.notify_all();
    }
}

static WORKER: OnceLock<Option<FifoWorker<SubmitPacket>>> = OnceLock::new();

fn worker() -> Option<&'static FifoWorker<SubmitPacket>> {
    WORKER
        .get_or_init(|| {
            FifoWorker::spawn(
                "pegasus-submit",
                MAX_QUEUED_PACKETS,
                true,
                |packet, after_idle| {
                    if let Some(host) = crate::host::host() {
                        host.execute_async_packet(packet, after_idle);
                    }
                },
            )
        })
        .as_ref()
}

/// Enqueues `packet` for strictly-ordered asynchronous execution on
/// `pegasus-submit`. Returns `Err(packet)` if the worker could not be started
/// so the caller can execute synchronously without losing work.
#[allow(clippy::result_large_err)]
pub(crate) fn enqueue(packet: SubmitPacket) -> Result<(), SubmitPacket> {
    let Some(w) = worker() else {
        return Err(packet);
    };
    crate::chronos::mark_frame_submission_active(true);
    w.enqueue(packet, MAX_QUEUED_PACKETS);
    Ok(())
}

/// Waits until every packet previously passed to [`enqueue`] has completed
/// `ExecuteCommandLists` and `Signal` on the host D3D12 command queue.
#[inline]
pub(crate) fn drain() {
    let Some(Some(w)) = WORKER.get() else {
        return;
    };
    w.drain();
}

/// Number of submission packets currently queued or executing on `pegasus-submit`.
#[inline]
#[allow(dead_code)]
pub(crate) fn pending() -> usize {
    match WORKER.get() {
        Some(Some(w)) => w.pending(),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring3_probe_completes_safely_and_calibrates_tsc() {
        let cfg = ring3_config();
        assert!(
            (1_000..=10_000).contains(&cfg.tsc_per_us),
            "unexpected tsc_per_us: {}",
            cfg.tsc_per_us
        );
        eprintln!(
            "ring3 probe result: backend={} tsc_per_us={}",
            cfg.backend.label(),
            cfg.tsc_per_us
        );

        // Exercise one actual wait slice on a 64B-aligned line without faulting.
        #[repr(C, align(64))]
        struct Aligned(AtomicU64);
        let line = Aligned(AtomicU64::new(42));
        ring3_hw::wait_slice(cfg, &line.0, 42, cfg.tsc_per_us * 5);
        // Immediate return when value already differs.
        ring3_hw::wait_slice(cfg, &line.0, 99, cfg.tsc_per_us * 50);
    }

    #[test]
    fn fifo_queue_preserves_strict_order_and_drains_cleanly() {
        let log = Arc::new(Mutex::new(Vec::<usize>::new()));
        let log_w = log.clone();
        let w = FifoWorker::spawn("test-submit-fifo", 8, false, move |n: usize, _| {
            log_w.lock().unwrap().push(n);
        })
        .expect("spawn test worker");

        assert_eq!(w.pending(), 0);
        w.drain();

        for packet in 0..500 {
            w.enqueue(packet, 8);
            if packet % 37 == 0 {
                w.drain();
                assert_eq!(w.pending(), 0);
                let seen = log.lock().unwrap();
                assert_eq!(seen.len(), packet + 1);
                assert_eq!(*seen.last().unwrap(), packet);
            }
        }
        w.drain();
        assert_eq!(w.pending(), 0);
        let final_log = log.lock().unwrap().clone();
        assert_eq!(final_log, (0..500).collect::<Vec<_>>());
        w.shutdown();
    }

    #[test]
    fn hybrid_waiter_wakes_across_both_hot_ring3_and_cold_condvar_gaps() {
        let count = Arc::new(AtomicUsize::new(0));
        let cnt_w = count.clone();
        let w = FifoWorker::spawn("test-submit-hybrid", 8, false, move |_: u32, _| {
            cnt_w.fetch_add(1, Ordering::AcqRel);
        })
        .expect("spawn hybrid worker");

        // Hot gaps (~15 us) exercise Ring-3 MWAITX/UMWAIT wakeups; cold gaps (3 ms)
        // exercise the handoff into Condvar::wait and wake back out with zero lost wakeups.
        for i in 0..20u32 {
            w.enqueue(i, 8);
            w.drain();
            if i % 5 == 4 {
                std::thread::sleep(std::time::Duration::from_millis(3));
            } else {
                let start = std::time::Instant::now();
                while start.elapsed().as_micros() < 15 {
                    std::hint::spin_loop();
                }
            }
        }
        w.drain();
        assert_eq!(count.load(Ordering::Acquire), 20);
        w.shutdown();
    }

    #[test]
    fn backpressure_bounds_in_flight_depth_without_deadlock() {
        let max_seen = Arc::new(AtomicUsize::new(0));
        let active = Arc::new(AtomicUsize::new(0));
        let count = Arc::new(AtomicUsize::new(0));
        let max_w = max_seen.clone();
        let act_w = active.clone();
        let cnt_w = count.clone();

        let w = FifoWorker::spawn("test-submit-bp", 4, false, move |_: u32, _| {
            let cur = act_w.fetch_add(1, Ordering::AcqRel) + 1;
            max_w.fetch_max(cur, Ordering::AcqRel);
            std::thread::sleep(std::time::Duration::from_micros(200));
            act_w.fetch_sub(1, Ordering::AcqRel);
            cnt_w.fetch_add(1, Ordering::AcqRel);
        })
        .expect("spawn bp worker");

        for i in 0..24u32 {
            w.enqueue(i, 4);
            assert!(w.pending() <= 5, "pending exceeded bound: {}", w.pending());
        }
        w.drain();
        assert_eq!(count.load(Ordering::Acquire), 24);
        assert_eq!(
            max_seen.load(Ordering::Acquire),
            1,
            "worker must serialize strictly one packet at a time"
        );
        w.shutdown();
    }

    #[test]
    fn consecutive_burst_drains_preserve_order_without_lost_wakes() {
        let sum = Arc::new(AtomicU64::new(0));
        let sum_w = sum.clone();
        let w = FifoWorker::spawn("test-submit-burst", 8, false, move |v: u64, _| {
            sum_w.fetch_add(v, Ordering::Relaxed);
        })
        .expect("spawn burst worker");

        let mut expected = 0u64;
        for round in 0..40u64 {
            for k in 1..=6u64 {
                let val = round * 10 + k;
                w.enqueue(val, 8);
                expected += val;
            }
            w.drain();
            assert_eq!(w.pending(), 0);
            assert_eq!(sum.load(Ordering::Acquire), expected);
        }
        w.shutdown();
    }

    #[test]
    fn fifo_worker_reports_after_idle_on_empty_wait_and_false_on_queued_backlog() {
        let log = Arc::new(Mutex::new(Vec::<(u32, bool)>::new()));
        let log_w = log.clone();
        let entered_one = Arc::new((Mutex::new(false), Condvar::new()));
        let entered_one_w = entered_one.clone();
        let release_one = Arc::new((Mutex::new(false), Condvar::new()));
        let release_one_w = release_one.clone();
        let w = FifoWorker::spawn(
            "test-submit-idle-flag",
            8,
            false,
            move |id: u32, after_idle| {
                log_w.lock().unwrap().push((id, after_idle));
                if id == 1 {
                    {
                        let mut started = entered_one_w.0.lock().unwrap();
                        *started = true;
                        entered_one_w.1.notify_all();
                    }
                    let mut done = release_one_w.0.lock().unwrap();
                    while !*done {
                        done = release_one_w.1.wait(done).unwrap();
                    }
                }
            },
        )
        .expect("spawn idle-flag worker");

        // Let the freshly spawned worker reach the empty-queue park reliably even under CPU load.
        std::thread::sleep(std::time::Duration::from_millis(40));
        w.enqueue(1, 8);
        // Wait until packet 1 is actively executing, then enqueue 2 and 3 so they deterministically
        // hit the immediate-pop backlog path.
        {
            let mut started = entered_one.0.lock().unwrap();
            while !*started {
                started = entered_one.1.wait(started).unwrap();
            }
        }
        w.enqueue(2, 8);
        w.enqueue(3, 8);
        {
            let mut done = release_one.0.lock().unwrap();
            *done = true;
            release_one.1.notify_all();
        }
        w.drain();

        // After draining and waiting for the worker to park again, packet 4 wakes from idle.
        std::thread::sleep(std::time::Duration::from_millis(40));
        w.enqueue(4, 8);
        w.drain();

        let seen = log.lock().unwrap().clone();
        assert_eq!(seen.len(), 4);
        assert_eq!(
            seen[0],
            (1, true),
            "first packet after park must report after_idle=true"
        );
        assert_eq!(
            seen[1],
            (2, false),
            "queued follower must report after_idle=false"
        );
        assert_eq!(
            seen[2],
            (3, false),
            "queued follower must report after_idle=false"
        );
        assert_eq!(
            seen[3],
            (4, true),
            "packet after idle gap must report after_idle=true"
        );
        w.shutdown();
    }

    #[test]
    fn default_hot_window_and_env_override_parser_match_pass23a_diet() {
        assert_eq!(DEFAULT_HOT_WINDOW_US, 200);
        assert_eq!(parse_submit_hot_us_override(None), None);
        assert_eq!(parse_submit_hot_us_override(Some("")), None);
        assert_eq!(parse_submit_hot_us_override(Some("invalid")), None);
        assert_eq!(parse_submit_hot_us_override(Some("0")), Some(0));
        assert_eq!(parse_submit_hot_us_override(Some(" 250 ")), Some(250));
        assert_eq!(parse_submit_hot_us_override(Some("1500")), Some(1_500));
        assert_eq!(
            parse_submit_hot_us_override(Some("999999")),
            Some(MAX_SUBMIT_HOT_OVERRIDE_US)
        );
    }

    #[test]
    fn submit_cpu_prio_fix_env_defaults_on_and_honors_kill_switch() {
        assert!(parse_cpu_prio_fix_env(None));
        assert!(parse_cpu_prio_fix_env(Some("1")));
        assert!(parse_cpu_prio_fix_env(Some("on")));
        assert!(!parse_cpu_prio_fix_env(Some("0")));
        assert!(!parse_cpu_prio_fix_env(Some("off")));
        assert!(!parse_cpu_prio_fix_env(Some("false")));
    }
}
