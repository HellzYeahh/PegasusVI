//! RAGE CPU Turbo & Zero-Spin Synchronization Hooks (`game_scarlett_master.exe`).
//!
//! Three byte-verified, multi-hardware-safe clean-room hooks:
//! 1. **Zero-Spin GPU Fence Wait (`+0x04FB_0A90`):** Detours the retail wrapper
//!    whose callee `+0x04FB_0AD0` holds the binary's only two `monitorx`/`mwaitx`
//!    instructions. Replaces AMD-only `monitorx`/`mwaitx` spinning (which `#UD`
//!    traps on Intel CPUs and burns cores during GPU stalls) with a brief
//!    adaptive spin followed by Win32 `WaitOnAddress` paired with
//!    `ConsoleFence::advance_and_notify`'s `WakeByAddressAll`.
//! 2. **RAGE Job Worker Adaptive Spin-Before-Sleep (`+0x0221_C3A0`):** Wraps the
//!    `try_pop_job(pool)` call immediately preceding `WaitForSingleObject`
//!    (`+0x0221_C3BD`) with a bounded adaptive spin (~60 µs) while the pool is
//!    active, catching short bursts of newly enqueued RAGE jobs without paying
//!    a kernel sleep/wake round-trip.
//! 3. **Byte-Verified `XblInitialize` Online-Service Stub (`+0x055E_A1B0`):**
//!    Short-circuits embedded XSAPI initialization (`S_OK` on valid args,
//!    `E_INVALIDARG` on null) to eliminate background Xbox Live service churn.

use std::ffi::{OsStr, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use crate::title_mem::{TitleImage, TrampolineSlot, rel32_call_target, verify_call_site};

/// Retail GPU fence counter width is 56 bits (`target & 0x00FF_FFFF_FFFF_FFFF`).
pub(crate) const FENCE_VALUE_MASK: u64 = (1u64 << 56) - 1;
/// Short spin-loop burst before parking in `WaitOnAddress` (~2–4 µs on modern x86-64).
const FENCE_BRIEF_SPIN_ITERS: u32 = 256;
/// Bounded timeout (ms) per `WaitOnAddress` sleep so external waiters never deadlock.
const FENCE_WAIT_TIMEOUT_MS: u32 = 2;
/// Adaptive spin budget (µs) for RAGE job workers before entering `WaitForSingleObject`.
const JOB_WORKER_SPIN_BUDGET_US: u64 = 60;
/// `HRESULT` for invalid null argument (`E_INVALIDARG`).
const HRESULT_E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;

static FENCE_WAIT_ORIG: TrampolineSlot = TrampolineSlot::empty();
static JOB_POP_ORIG_ADDR: AtomicUsize = AtomicUsize::new(0);
static CLOCK_EPOCH: OnceLock<Instant> = OnceLock::new();

static STAT_FENCE_FAST_HITS: AtomicU64 = AtomicU64::new(0);
static STAT_FENCE_WAKE_WAITS: AtomicU64 = AtomicU64::new(0);
static STAT_JOB_SPIN_HITS: AtomicU64 = AtomicU64::new(0);
static STAT_XBL_INIT_STUBBED: AtomicU64 = AtomicU64::new(0);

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

    // Adaptive spin before falling through to `WaitForSingleObject` at `+0x0221_C3BD`.
    let start_us = now_us();
    while now_us().saturating_sub(start_us) < JOB_WORKER_SPIN_BUDGET_US {
        // Check pool active flag (`*(u32*)(pool + 0x20)`); exit promptly on shutdown.
        // SAFETY: `pool` is the live RAGE job pool passed to `try_pop_job`.
        if unsafe { TitleImage::read_volatile::<u32>(pool + 0x20) } == 0 {
            return 0;
        }
        for _ in 0..16 {
            std::hint::spin_loop();
        }
        let job = orig(pool);
        if job != 0 {
            STAT_JOB_SPIN_HITS.fetch_add(1, Ordering::Relaxed);
            return job;
        }
    }
    0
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
                        spin_budget_us = JOB_WORKER_SPIN_BUDGET_US,
                        "cpu_turbo: installed RAGE job worker adaptive spin-before-sleep"
                    );
                }
                Err(err) => tracing::warn!(
                    "cpu_turbo: job worker call-site patch failed at title+{:#x}: {err}",
                    spec.job_worker_pop_call.rva
                ),
            }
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
}
