//! Windows Structured Exception Handling (SEH) isolation guard for D3D12 PSO compilation.
//!
//! Protects `CreateGraphicsPipelineState`, `CreateComputePipelineState`, and
//! `CreatePipelineState` calls inside an MSVC `__try`/`__except` frame (`seh/pso_seh.c`)
//! on AMD / non-NVIDIA adapters (or whenever `PEGASUS_PSO_SEH_GUARD=1`). If a third-party
//! shader compiler DLL (for example `amdxc64.dll`) raises an access violation (`0xC0000005`)
//! on a specific translated pipeline, the guard catches the hardware fault cleanly, logs the
//! exception code, faulting IP, pipeline hash/key, and active `crash_context` breadcrumb,
//! quarantines that single pipeline key, and lets the rest of the world continue rendering.

use std::collections::HashSet;
use std::ffi::c_void;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{LazyLock, Mutex};

use windows::Win32::Foundation::E_FAIL;
use windows::Win32::Graphics::Direct3D12::{ID3D12PipelineState, ID3D12RootSignature};
use windows::core::{Error, Result};

/// Environment switch controlling SEH PSO isolation (`auto` | `1`/`on` | `0`/`off`).
pub const PSO_SEH_GUARD_ENV: &str = "PEGASUS_PSO_SEH_GUARD";

/// Resolved SEH PSO-isolation policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SehPolicy {
    /// Enabled automatically on non-NVIDIA adapters (AMD, Intel, WARP, Wine/vkd3d);
    /// zero overhead on native NVIDIA adapters.
    Auto,
    /// Always wrap D3D12 PSO compilation in the SEH isolation frame.
    ForceOn,
    /// Never wrap D3D12 PSO compilation in SEH.
    ForceOff,
}

/// Parses `PEGASUS_PSO_SEH_GUARD` (`auto` default; `1|on|true|yes|force` -> `ForceOn`;
/// `0|off|false|no|disabled` -> `ForceOff`).
pub fn parse_policy(value: Option<&str>) -> SehPolicy {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        None => SehPolicy::Auto,
        Some(v) if v.is_empty() || v == "auto" => SehPolicy::Auto,
        Some(v) if matches!(v.as_str(), "1" | "on" | "true" | "yes" | "force") => {
            SehPolicy::ForceOn
        }
        Some(v) if matches!(v.as_str(), "0" | "off" | "false" | "no" | "disabled") => {
            SehPolicy::ForceOff
        }
        Some(_) => SehPolicy::Auto,
    }
}

/// Decides whether SEH isolation should wrap PSO creation for the current adapter.
pub const fn should_guard(policy: SehPolicy, is_nvidia: bool) -> bool {
    match policy {
        SehPolicy::Auto => !is_nvidia,
        SehPolicy::ForceOn => true,
        SehPolicy::ForceOff => false,
    }
}

/// Returns whether SEH PSO isolation is active for an adapter with `is_nvidia`.
pub fn is_guard_enabled_for(is_nvidia: bool) -> bool {
    let policy = parse_policy(pegasus_core::env::var(PSO_SEH_GUARD_ENV).ok().as_deref());
    should_guard(policy, is_nvidia)
}

/// Hardware exception caught by `pegasus_seh_invoke`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SehFault {
    pub code: u32,
    pub addr: u64,
}

/// Resolves `addr` to `module.dll+0xRVA` when it lies inside a loaded image, or raw hex otherwise.
pub fn resolve_fault_location(addr: u64) -> String {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::HMODULE;
        use windows_sys::Win32::System::LibraryLoader::{
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            GetModuleFileNameW, GetModuleHandleExW,
        };
        if addr != 0 {
            let mut module: HMODULE = std::ptr::null_mut();
            let flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
            // SAFETY: queries owning module without changing its reference count.
            let ok = unsafe { GetModuleHandleExW(flags, addr as usize as *const u16, &mut module) };
            if ok != 0 && !module.is_null() {
                let mut buf = [0u16; 260];
                // SAFETY: `module` is a live loaded module handle and `buf` is writable.
                let written =
                    unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) };
                if written > 0 {
                    let full = String::from_utf16_lossy(&buf[..written as usize]);
                    let name = full.rsplit('\\').next().unwrap_or(&full);
                    let rva = (addr as usize).saturating_sub(module as usize);
                    return format!("{name}+{rva:#x}");
                }
            }
        }
    }
    format!("{addr:#018x}")
}

impl fmt::Display for SehFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SEH exception {:#010x} at {} ({:#018x})",
            self.code,
            resolve_fault_location(self.addr),
            self.addr
        )
    }
}

static QUARANTINED: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

/// Reports whether a pipeline key was previously quarantined after a driver SEH fault.
pub fn is_quarantined(key: &str) -> bool {
    QUARANTINED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(key)
}

fn record_quarantine(key: &str) -> usize {
    let mut set = QUARANTINED.lock().unwrap_or_else(|e| e.into_inner());
    set.insert(key.to_owned());
    set.len()
}

#[cfg(windows)]
unsafe extern "C" {
    fn pegasus_seh_invoke(
        func: unsafe extern "C" fn(*mut c_void) -> i32,
        ctx: *mut c_void,
        out_exception_code: *mut u32,
        out_exception_addr: *mut u64,
    ) -> i32;
}

/// Runs `op` inside the C SEH isolation trampoline (`seh/pso_seh.c`).
///
/// Returns `Ok(op_result)` when `op` completes normally (whether `Ok` or D3D12 `Err`),
/// or `Err(SehFault)` when the host driver raises a Windows hardware exception inside `op`.
pub fn invoke_guarded<F, T>(op: F) -> std::result::Result<Result<T>, SehFault>
where
    F: FnOnce() -> Result<T>,
{
    #[cfg(windows)]
    {
        struct CallCtx<F, T> {
            op: Option<F>,
            out: Option<Result<T>>,
            panicked: bool,
        }

        unsafe extern "C" fn trampoline<F, T>(raw: *mut c_void) -> i32
        where
            F: FnOnce() -> Result<T>,
        {
            // SAFETY: `raw` points to the caller's live stack `CallCtx<F, T>`.
            let ctx = unsafe { &mut *raw.cast::<CallCtx<F, T>>() };
            let Some(func) = ctx.op.take() else {
                return E_FAIL.0;
            };
            // Never allow a Rust panic to unwind across the `extern "C"` SEH frame.
            match catch_unwind(AssertUnwindSafe(func)) {
                Ok(result) => {
                    ctx.out = Some(result);
                    0 // S_OK
                }
                Err(_) => {
                    ctx.panicked = true;
                    E_FAIL.0
                }
            }
        }

        let mut ctx = CallCtx {
            op: Some(op),
            out: None,
            panicked: false,
        };
        let mut exc_code: u32 = 0;
        let mut exc_addr: u64 = 0;
        // SAFETY: `trampoline` matches `pegasus_seh_fn`; `ctx`, `exc_code`, and `exc_addr`
        // live for the entire synchronous C call.
        let rc = unsafe {
            pegasus_seh_invoke(
                trampoline::<F, T>,
                (&raw mut ctx).cast::<c_void>(),
                &raw mut exc_code,
                &raw mut exc_addr,
            )
        };
        if exc_code != 0 {
            return Err(SehFault {
                code: exc_code,
                addr: exc_addr,
            });
        }
        if ctx.panicked {
            return Ok(Err(Error::from_hresult(E_FAIL)));
        }
        match ctx.out.take() {
            Some(result) => Ok(result),
            None => Err(SehFault {
                code: rc as u32,
                addr: exc_addr,
            }),
        }
    }
    #[cfg(not(windows))]
    {
        Ok(op())
    }
}

/// Creates a D3D12 PSO with optional SEH isolation and single-PSO quarantine on driver faults.
pub(crate) fn create_pso_guarded<F>(
    key: &str,
    stage: &str,
    guard_enabled: bool,
    make_pso: F,
) -> Result<ID3D12PipelineState>
where
    F: FnOnce() -> Result<ID3D12PipelineState>,
{
    create_pso_guarded_with_quarantine(key, stage, guard_enabled, true, make_pso)
}

/// Creates a D3D12 PSO with optional SEH isolation, recording `key` in the quarantine table
/// only when `allow_quarantine` is true.
///
/// Cached-blob loads pass `allow_quarantine = false` so a corrupt or driver-mismatched cached
/// PSO blob that triggers an `amdxc64.dll` access violation does not poison the immediate fresh
/// compilation retry (`blob = None`) in `pipeline::blobs::pipeline`.
pub(crate) fn create_pso_guarded_with_quarantine<F>(
    key: &str,
    stage: &str,
    guard_enabled: bool,
    allow_quarantine: bool,
    make_pso: F,
) -> Result<ID3D12PipelineState>
where
    F: FnOnce() -> Result<ID3D12PipelineState>,
{
    if guard_enabled && is_quarantined(key) {
        tracing::debug!(
            stage,
            pso_key = key,
            "pso_seh: skipping previously quarantined pipeline"
        );
        return Err(Error::from_hresult(E_FAIL));
    }
    if !guard_enabled {
        return make_pso();
    }
    match invoke_guarded(make_pso) {
        Ok(res) => res,
        Err(fault) => {
            let location = resolve_fault_location(fault.addr);
            let mut ctx_buf = [0u8; pegasus_core::crash_context::MAX_LEN];
            let breadcrumb = pegasus_core::crash_context::current(&mut ctx_buf).unwrap_or("none");
            if allow_quarantine {
                let quarantined_total = record_quarantine(key);
                tracing::error!(
                    stage,
                    pso_key = key,
                    exception_code = format_args!("{:#010x}", fault.code),
                    exception_loc = %location,
                    exception_addr = format_args!("{:#018x}", fault.addr),
                    crash_context = breadcrumb,
                    quarantined_total,
                    "pso_seh: caught D3D12 driver exception during PSO compilation; quarantining pipeline"
                );
                eprintln!(
                    "pso_seh: caught {fault} compiling {stage} pipeline ({breadcrumb}, key={key}); quarantined (total={quarantined_total})"
                );
            } else {
                tracing::warn!(
                    stage,
                    pso_key = key,
                    exception_code = format_args!("{:#010x}", fault.code),
                    exception_loc = %location,
                    exception_addr = format_args!("{:#018x}", fault.addr),
                    crash_context = breadcrumb,
                    "pso_seh: caught D3D12 driver exception loading cached PSO blob; skipping quarantine to allow fresh recompile"
                );
                eprintln!(
                    "pso_seh: caught {fault} loading cached {stage} blob ({breadcrumb}, key={key}); retrying fresh compile"
                );
            }
            Err(Error::from_hresult(E_FAIL))
        }
    }
}

/// Runs a D3D12 `CreateRootSignature` call inside SEH isolation when `guard_enabled` is true.
pub(crate) fn create_root_signature_guarded<F>(
    label: &str,
    guard_enabled: bool,
    make_rs: F,
) -> Result<ID3D12RootSignature>
where
    F: FnOnce() -> Result<ID3D12RootSignature>,
{
    invoke_driver_op_guarded(label, guard_enabled, make_rs)
}

/// Runs an arbitrary fallible host driver operation (such as `GetCachedBlob` or
/// `CreateRootSignature`) inside SEH isolation when `guard_enabled` is true.
pub(crate) fn invoke_driver_op_guarded<F, T>(label: &str, guard_enabled: bool, op: F) -> Result<T>
where
    F: FnOnce() -> Result<T>,
{
    if !guard_enabled {
        return op();
    }
    match invoke_guarded(op) {
        Ok(res) => res,
        Err(fault) => {
            let location = resolve_fault_location(fault.addr);
            let mut ctx_buf = [0u8; pegasus_core::crash_context::MAX_LEN];
            let breadcrumb = pegasus_core::crash_context::current(&mut ctx_buf).unwrap_or("none");
            tracing::error!(
                op = label,
                exception_code = format_args!("{:#010x}", fault.code),
                exception_loc = %location,
                exception_addr = format_args!("{:#018x}", fault.addr),
                crash_context = breadcrumb,
                "pso_seh: caught D3D12 driver exception during host driver call"
            );
            eprintln!("pso_seh: caught {fault} during {label} ({breadcrumb})");
            Err(Error::from_hresult(E_FAIL))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_matrix_guards_amd_and_intel_by_default_and_honors_overrides() {
        assert_eq!(parse_policy(None), SehPolicy::Auto);
        assert_eq!(parse_policy(Some("")), SehPolicy::Auto);
        assert_eq!(parse_policy(Some("auto")), SehPolicy::Auto);
        assert_eq!(parse_policy(Some("1")), SehPolicy::ForceOn);
        assert_eq!(parse_policy(Some("force")), SehPolicy::ForceOn);
        assert_eq!(parse_policy(Some("0")), SehPolicy::ForceOff);
        assert_eq!(parse_policy(Some("off")), SehPolicy::ForceOff);

        // Auto: zero overhead on NVIDIA, active on AMD / Intel / Wine.
        assert!(!should_guard(SehPolicy::Auto, true));
        assert!(should_guard(SehPolicy::Auto, false));
        // Overrides work on all vendors.
        assert!(should_guard(SehPolicy::ForceOn, true));
        assert!(should_guard(SehPolicy::ForceOn, false));
        assert!(!should_guard(SehPolicy::ForceOff, true));
        assert!(!should_guard(SehPolicy::ForceOff, false));
    }

    #[cfg(windows)]
    #[test]
    fn seh_trampoline_catches_raised_hardware_exceptions_without_crashing_process() {
        use windows_sys::Win32::System::Diagnostics::Debug::RaiseException;

        const CUSTOM_FAULT: u32 = 0xE000_1234;
        const ACCESS_VIOLATION: u32 = 0xC000_0005;

        // 1. Custom raised exception is caught cleanly with exact code and non-zero IP.
        let err1 = invoke_guarded::<_, ()>(|| {
            // SAFETY: intentionally triggers a test SEH exception inside our guarded frame.
            unsafe { RaiseException(CUSTOM_FAULT, 0, 0, std::ptr::null()) };
            Ok(())
        })
        .expect_err("SEH trampoline must catch RaiseException(0xE0001234)");
        assert_eq!(err1.code, CUSTOM_FAULT);
        assert_ne!(err1.addr, 0);

        // 2. Simulated `amdxc64.dll` access violation (0xC0000005) is caught cleanly.
        let err2 = invoke_guarded::<_, ()>(|| {
            // SAFETY: intentionally raises STATUS_ACCESS_VIOLATION inside guarded frame.
            unsafe { RaiseException(ACCESS_VIOLATION, 0, 0, std::ptr::null()) };
            Ok(())
        })
        .expect_err("SEH trampoline must catch simulated 0xC0000005 access violation");
        assert_eq!(err2.code, ACCESS_VIOLATION);

        // 3. Normal Ok / Err return values pass straight through untouched.
        let ok_val = invoke_guarded(|| Ok(42u32)).expect("no SEH fault");
        assert_eq!(ok_val.unwrap(), 42u32);
    }

    #[cfg(windows)]
    #[test]
    fn quarantine_records_faulting_pso_and_skips_repeat_compiles() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use windows_sys::Win32::System::Diagnostics::Debug::RaiseException;

        let key = format!("unit-test-seh-quarantine-{}", std::process::id());
        let calls = AtomicUsize::new(0);
        let _ctx = pegasus_core::crash_context::ContextGuard::enter("unit-test compiling pso");

        assert!(!is_quarantined(&key));
        let first = create_pso_guarded(&key, "compute", true, || {
            calls.fetch_add(1, Ordering::Relaxed);
            // SAFETY: deliberate test SEH exception inside guarded PSO compile path.
            unsafe { RaiseException(0xE000_5678, 0, 0, std::ptr::null()) };
            Err(Error::from_hresult(E_FAIL))
        });
        assert!(first.is_err());
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(is_quarantined(&key));

        // Second attempt for the same quarantined PSO key must short-circuit without invoking driver.
        let second = create_pso_guarded(&key, "compute", true, || {
            calls.fetch_add(1, Ordering::Relaxed);
            Err(Error::from_hresult(E_FAIL))
        });
        assert!(second.is_err());
        assert_eq!(
            calls.load(Ordering::Relaxed),
            1,
            "quarantined PSO must not re-enter faulting driver compiler"
        );
    }

    #[cfg(windows)]
    #[test]
    fn cached_blob_seh_fault_does_not_quarantine_fresh_compile_retry() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use windows_sys::Win32::System::Diagnostics::Debug::RaiseException;

        let key = format!("unit-test-cached-blob-retry-{}", std::process::id());
        let calls = AtomicUsize::new(0);

        // Cached blob attempt faults (`allow_quarantine = false`): must NOT quarantine `key`.
        let cached_attempt =
            create_pso_guarded_with_quarantine(&key, "graphics", true, false, || {
                calls.fetch_add(1, Ordering::Relaxed);
                // SAFETY: deliberate test SEH exception simulating corrupt cached PSO blob AV.
                unsafe { RaiseException(0xC000_0005, 0, 0, std::ptr::null()) };
                Err(Error::from_hresult(E_FAIL))
            });
        assert!(cached_attempt.is_err());
        assert!(!is_quarantined(&key));

        // Fresh compile attempt (`allow_quarantine = true`) must still execute instead of
        // being prematurely blocked by the cached-blob fault.
        let fresh_attempt =
            create_pso_guarded_with_quarantine(&key, "graphics", true, true, || {
                calls.fetch_add(1, Ordering::Relaxed);
                Err(Error::from_hresult(E_FAIL))
            });
        assert!(fresh_attempt.is_err());
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert!(!is_quarantined(&key));
    }

    #[cfg(windows)]
    #[test]
    fn fault_location_and_guarded_driver_op_resolve_module_rva() {
        use windows_sys::Win32::System::Diagnostics::Debug::RaiseException;

        let loc = resolve_fault_location(resolve_fault_location as *const () as usize as u64);
        assert!(loc.contains("+0x"), "expected module+0xRVA, got {loc}");

        let res: Result<u32> = invoke_driver_op_guarded("unit-test-op", true, || {
            // SAFETY: deliberate SEH exception inside guarded driver op.
            unsafe { RaiseException(0xE000_9999, 0, 0, std::ptr::null()) };
            Ok(7)
        });
        assert!(res.is_err());
    }
}
