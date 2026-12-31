//! Real-time audio thread hardening (`PEGASUS_AUDIO_RT`, default on).
//!
//! Provides zero-allocation RAII guards for PegasusVI's XMA, APU, DSP convolution,
//! and WASAPI audio threads:
//! - Registers dedicated worker threads with Windows MMCSS (`"Pro Audio"`) via
//!   dynamically loaded `avrt.dll` (cleanly falling back if unavailable).
//! - Elevates worker scheduling priority to `THREAD_PRIORITY_TIME_CRITICAL` (`15`),
//!   automatically restoring prior priority and reverting MMCSS on `Drop`.
//! - Sets x86_64 MXCSR Flush-To-Zero (`bit 15`) + Denormals-Are-Zero (`bit 6`)
//!   (`0x8040`) so decaying reverb/filter tails never trigger x86 subnormal stalls,
//!   saving and restoring the previous MXCSR word on `Drop`.

/// Environment switch controlling real-time audio hardening (`default: on`).
pub const AUDIO_RT_ENV: &str = "PEGASUS_AUDIO_RT";

/// x86_64 MXCSR Flush-To-Zero bit (`bit 15`).
pub const MXCSR_FTZ_BIT: u32 = 0x8000;
/// x86_64 MXCSR Denormals-Are-Zero bit (`bit 6`).
pub const MXCSR_DAZ_BIT: u32 = 0x0040;
/// Combined FTZ + DAZ mask (`0x8040`).
pub const MXCSR_FTZ_DAZ: u32 = MXCSR_FTZ_BIT | MXCSR_DAZ_BIT;

/// Parses `PEGASUS_AUDIO_RT` (`default: true`; `0`/`off`/`false`/`no` disables).
pub fn parse_audio_rt_enabled(value: Option<&str>) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        None => true,
        Some(v) if v.is_empty() => true,
        Some(v) => !matches!(v.as_str(), "0" | "off" | "false" | "no" | "disabled"),
    }
}

/// Returns whether real-time audio hardening is enabled (cached in `OnceLock` in
/// production so per-packet `MxcsrGuard::enter` never calls `GetEnvironmentVariableW`
/// or allocates on the hot audio thread).
#[inline]
pub fn is_enabled() -> bool {
    #[cfg(not(test))]
    {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            parse_audio_rt_enabled(pegasus_core::env::var(AUDIO_RT_ENV).ok().as_deref())
        })
    }
    #[cfg(test)]
    {
        parse_audio_rt_enabled(pegasus_core::env::var(AUDIO_RT_ENV).ok().as_deref())
    }
}

/// Reads the current thread's x86_64 MXCSR control/status register (`0` on non-x86_64).
#[inline]
pub fn current_mxcsr() -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        let mut csr: u32 = 0;
        // SAFETY: `stmxcsr` is part of the baseline x86_64 SSE2 ISA and writes 4 bytes to `csr`.
        unsafe {
            core::arch::asm!(
                "stmxcsr [{}]",
                in(reg) &mut csr,
                options(nostack, preserves_flags),
            );
        }
        csr
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn write_mxcsr(csr: u32) {
    // SAFETY: `ldmxcsr` is part of the baseline x86_64 SSE2 ISA and reads 4 bytes from `csr`.
    unsafe {
        core::arch::asm!(
            "ldmxcsr [{}]",
            in(reg) &csr,
            options(nostack, preserves_flags),
        );
    }
}

/// Reports whether both FTZ and DAZ (`0x8040`) are currently enabled on this thread.
#[inline]
pub fn ftz_daz_active() -> bool {
    (current_mxcsr() & MXCSR_FTZ_DAZ) == MXCSR_FTZ_DAZ
}

/// Scoped RAII guard enabling x86_64 MXCSR FTZ+DAZ (`0x8040`) and restoring on `Drop`.
///
/// Safe to use on both dedicated audio workers and synchronous title-thread DSP calls
/// (`XDspSubmitCommand`, inline `VoicePipeline::run_process`) because it restores the
/// exact pre-existing MXCSR bits before returning to title code.
pub struct MxcsrGuard {
    prev: Option<u32>,
}

impl MxcsrGuard {
    /// Enables FTZ+DAZ (`0x8040`) if `PEGASUS_AUDIO_RT` is enabled; restores on `Drop`.
    #[inline]
    pub fn enter() -> Self {
        Self::enter_with_enabled(is_enabled())
    }

    #[inline]
    fn enter_with_enabled(enabled: bool) -> Self {
        #[cfg(target_arch = "x86_64")]
        if enabled {
            // SAFETY: SSE2 is guaranteed on x86_64; toggling FTZ/DAZ affects only this thread.
            let prev = current_mxcsr();
            let desired = prev | MXCSR_FTZ_DAZ;
            if desired != prev {
                unsafe { write_mxcsr(desired) };
                return Self { prev: Some(prev) };
            }
            return Self { prev: None };
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = enabled;
        Self { prev: None }
    }
}

impl Drop for MxcsrGuard {
    #[inline]
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        if let Some(prev) = self.prev {
            // SAFETY: restores the exact MXCSR value captured at guard entry.
            unsafe { write_mxcsr(prev) };
        }
    }
}

#[cfg(windows)]
mod win_mmcss {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL,
    };

    const THREAD_PRIORITY_ERROR_RETURN: i32 = i32::MAX;

    type AvSetMmThreadCharacteristicsWFn =
        unsafe extern "system" fn(task_name: *const u16, task_index: *mut u32) -> HANDLE;
    type AvRevertMmThreadCharacteristicsFn = unsafe extern "system" fn(avrt_handle: HANDLE) -> i32;

    struct AvrtApi {
        set_characteristics: AvSetMmThreadCharacteristicsWFn,
        revert_characteristics: AvRevertMmThreadCharacteristicsFn,
    }

    static AVRT: OnceLock<Option<AvrtApi>> = OnceLock::new();

    fn load_avrt() -> Option<&'static AvrtApi> {
        AVRT.get_or_init(|| {
            const AVRT_DLL: [u16; 9] = [
                b'a' as u16,
                b'v' as u16,
                b'r' as u16,
                b't' as u16,
                b'.' as u16,
                b'd' as u16,
                b'l' as u16,
                b'l' as u16,
                0,
            ];
            // SAFETY: NUL-terminated static DLL name; module handle intentionally stays loaded.
            let module = unsafe { LoadLibraryW(AVRT_DLL.as_ptr()) };
            if module.is_null() {
                return None;
            }
            // SAFETY: static NUL-terminated export names from standard Windows `avrt.dll`.
            let set_sym =
                unsafe { GetProcAddress(module, c"AvSetMmThreadCharacteristicsW".as_ptr().cast()) };
            let revert_sym = unsafe {
                GetProcAddress(module, c"AvRevertMmThreadCharacteristics".as_ptr().cast())
            };
            match (set_sym, revert_sym) {
                (Some(set_p), Some(rev_p)) => Some(AvrtApi {
                    // SAFETY: function signatures match Microsoft Docs `avrt.h`.
                    set_characteristics: unsafe {
                        std::mem::transmute::<
                            unsafe extern "system" fn() -> isize,
                            AvSetMmThreadCharacteristicsWFn,
                        >(set_p)
                    },
                    revert_characteristics: unsafe {
                        std::mem::transmute::<
                            unsafe extern "system" fn() -> isize,
                            AvRevertMmThreadCharacteristicsFn,
                        >(rev_p)
                    },
                }),
                _ => None,
            }
        })
        .as_ref()
    }

    /// RAII handle holding MMCSS `"Pro Audio"` registration + thread priority elevation.
    pub(super) struct PlatformGuard {
        mmcss_handle: *mut c_void,
        #[cfg(test)]
        task_index: u32,
        prev_priority: Option<i32>,
        #[cfg(test)]
        applied_priority: Option<i32>,
    }

    impl PlatformGuard {
        pub(super) fn enter(
            thread_label: &'static str,
            rt_enabled: bool,
            explicit_priority: Option<i32>,
        ) -> Self {
            const PRO_AUDIO: [u16; 10] = [
                b'P' as u16,
                b'r' as u16,
                b'o' as u16,
                b' ' as u16,
                b'A' as u16,
                b'u' as u16,
                b'd' as u16,
                b'i' as u16,
                b'o' as u16,
                0,
            ];

            let mut mmcss_handle: *mut c_void = std::ptr::null_mut();
            let mut task_index: u32 = 0;

            // Capture original priority BEFORE MMCSS registration so Drop restores cleanly.
            // SAFETY: pseudo-handle for current thread.
            let orig_prio = unsafe { GetThreadPriority(GetCurrentThread()) };
            let orig_prio = (orig_prio != THREAD_PRIORITY_ERROR_RETURN).then_some(orig_prio);

            if rt_enabled && let Some(api) = load_avrt() {
                // SAFETY: `PRO_AUDIO` is NUL-terminated UTF-16; `task_index` is valid stack storage.
                let h = unsafe { (api.set_characteristics)(PRO_AUDIO.as_ptr(), &mut task_index) };
                if !h.is_null() {
                    mmcss_handle = h;
                }
            }

            let target_prio = match (explicit_priority, rt_enabled) {
                (Some(p), _) => Some(p),
                (None, true) => Some(THREAD_PRIORITY_TIME_CRITICAL),
                (None, false) => None,
            };

            let mut applied_priority = None;
            let mut prev_priority = None;
            if let Some(target) = target_prio {
                // SAFETY: adjusts scheduling priority of the current worker thread only.
                if unsafe { SetThreadPriority(GetCurrentThread(), target) } != 0 {
                    applied_priority = Some(target);
                    prev_priority = orig_prio;
                }
            }

            tracing::info!(
                thread = thread_label,
                rt_enabled,
                mmcss_pro_audio = !mmcss_handle.is_null(),
                mmcss_task_index = task_index,
                priority = ?applied_priority,
                mxcsr_ftz_daz = super::ftz_daz_active(),
                "audio_rt: real-time audio thread hardened"
            );

            Self {
                mmcss_handle,
                #[cfg(test)]
                task_index,
                prev_priority,
                #[cfg(test)]
                applied_priority,
            }
        }

        pub(super) fn mmcss_registered(&self) -> bool {
            !self.mmcss_handle.is_null()
        }

        #[cfg(test)]
        pub(super) fn task_index(&self) -> u32 {
            self.task_index
        }

        #[cfg(test)]
        pub(super) fn applied_priority(&self) -> Option<i32> {
            self.applied_priority
        }
    }

    impl Drop for PlatformGuard {
        fn drop(&mut self) {
            if !self.mmcss_handle.is_null()
                && let Some(api) = load_avrt()
            {
                // SAFETY: `mmcss_handle` was returned by `AvSetMmThreadCharacteristicsW` on this thread.
                unsafe {
                    let _ = (api.revert_characteristics)(self.mmcss_handle);
                }
                self.mmcss_handle = std::ptr::null_mut();
            }
            if let Some(prev) = self.prev_priority {
                // SAFETY: restores the worker thread's original priority after reverting MMCSS.
                unsafe {
                    let _ = SetThreadPriority(GetCurrentThread(), prev);
                }
            }
        }
    }
}

#[cfg(not(windows))]
mod win_mmcss {
    pub(super) struct PlatformGuard;

    impl PlatformGuard {
        pub(super) fn enter(
            _thread_label: &'static str,
            _rt_enabled: bool,
            _explicit_priority: Option<i32>,
        ) -> Self {
            Self
        }

        pub(super) fn mmcss_registered(&self) -> bool {
            false
        }
    }
}

/// Full real-time audio worker RAII guard: MXCSR FTZ+DAZ (`0x8040`), Windows MMCSS
/// `"Pro Audio"`, and `THREAD_PRIORITY_TIME_CRITICAL` (`15`), auto-reverted on `Drop`.
pub struct AudioRtGuard {
    _mxcsr: MxcsrGuard,
    platform: win_mmcss::PlatformGuard,
    rt_enabled: bool,
}

impl AudioRtGuard {
    /// Hardens the calling dedicated audio/DSP/WASAPI worker thread until dropped.
    ///
    /// Pass `explicit_priority = None` to elevate to `THREAD_PRIORITY_TIME_CRITICAL` (`15`),
    /// or `Some(prio)` when an explicit user env override (such as `PEGASUS_XMA_PRIORITY`)
    /// is configured.
    pub fn enter(thread_label: &'static str, explicit_priority: Option<i32>) -> Self {
        Self::enter_with_enabled(thread_label, is_enabled(), explicit_priority)
    }

    fn enter_with_enabled(
        thread_label: &'static str,
        rt_enabled: bool,
        explicit_priority: Option<i32>,
    ) -> Self {
        let mxcsr = MxcsrGuard::enter_with_enabled(rt_enabled);
        let platform = win_mmcss::PlatformGuard::enter(thread_label, rt_enabled, explicit_priority);
        Self {
            _mxcsr: mxcsr,
            platform,
            rt_enabled,
        }
    }

    /// Returns whether Windows MMCSS `"Pro Audio"` registration succeeded on this thread.
    pub fn mmcss_registered(&self) -> bool {
        self.platform.mmcss_registered()
    }

    /// Returns whether FTZ+DAZ (`0x8040`) hardening was activated by this guard.
    pub fn ftz_daz_enabled(&self) -> bool {
        self.rt_enabled && ftz_daz_active()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_audio_rt_enabled_defaults_on_and_respects_opt_out() {
        assert!(parse_audio_rt_enabled(None));
        assert!(parse_audio_rt_enabled(Some("")));
        assert!(parse_audio_rt_enabled(Some("1")));
        assert!(parse_audio_rt_enabled(Some("on")));
        assert!(!parse_audio_rt_enabled(Some("0")));
        assert!(!parse_audio_rt_enabled(Some("off")));
        assert!(!parse_audio_rt_enabled(Some("false")));
        assert!(!parse_audio_rt_enabled(Some("no")));
    }

    #[test]
    fn mxcsr_guard_enables_ftz_daz_flushes_denormals_and_restores_on_drop() {
        let before = current_mxcsr();
        {
            let _guard = MxcsrGuard::enter_with_enabled(true);
            #[cfg(target_arch = "x86_64")]
            {
                assert_eq!(current_mxcsr() & MXCSR_FTZ_DAZ, MXCSR_FTZ_DAZ);
                assert!(ftz_daz_active());
                // Force an SSE subnormal product (~1e-43, well below FLT_MIN ~1.17e-38):
                // with FTZ+DAZ active, hardware flushes the denormal directly to +0.0.
                let tiny = std::hint::black_box(1.0e-38_f32);
                let scale = std::hint::black_box(1.0e-5_f32);
                let flushed = std::hint::black_box(tiny * scale);
                assert_eq!(
                    flushed, 0.0_f32,
                    "FTZ+DAZ must flush subnormal float to 0.0"
                );
            }
        }
        assert_eq!(
            current_mxcsr(),
            before,
            "MxcsrGuard::drop must restore exact prior MXCSR bits"
        );
    }

    #[cfg(windows)]
    #[test]
    fn audio_rt_guard_registers_mmcss_pro_audio_sets_time_critical_and_reverts_on_drop() {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL,
        };

        // Run on a dedicated thread so unit-test harness thread priority stays untouched.
        std::thread::Builder::new()
            .name("audio-rt-test".into())
            .spawn(|| {
                let prio_before = unsafe { GetThreadPriority(GetCurrentThread()) };
                let mxcsr_before = current_mxcsr();
                {
                    let guard = AudioRtGuard::enter_with_enabled("audio-rt-test", true, None);
                    assert!(
                        guard.mmcss_registered(),
                        "AvSetMmThreadCharacteristicsW(\"Pro Audio\") should succeed on Windows"
                    );
                    assert_eq!(
                        guard.platform.applied_priority(),
                        Some(THREAD_PRIORITY_TIME_CRITICAL)
                    );
                    let _task_idx = guard.platform.task_index();
                    let prio_during = unsafe { GetThreadPriority(GetCurrentThread()) };
                    assert_eq!(prio_during, THREAD_PRIORITY_TIME_CRITICAL);
                    assert!(guard.ftz_daz_enabled());
                }
                let prio_after = unsafe { GetThreadPriority(GetCurrentThread()) };
                let mxcsr_after = current_mxcsr();
                assert_eq!(
                    prio_after, prio_before,
                    "thread priority must be restored after AudioRtGuard drops"
                );
                assert_eq!(
                    mxcsr_after, mxcsr_before,
                    "MXCSR must be restored after AudioRtGuard drops"
                );
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
