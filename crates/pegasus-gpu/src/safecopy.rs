//! Copies title memory straight into host buffers, with a fault guard.
//!
//! The copy is a single `rep movsb` (ERMS/FSRM): ascending, non-overlapping
//! stores, which is what write-combined `UPLOAD` / `GPU_UPLOAD` memory needs.
//! If a source page turns out to be missing, a vectored exception handler
//! moves the instruction pointer past the copy and the routine reports how
//! many bytes were left, so the caller can take the kernel read path instead.
//!
//! The handler allocates nothing, takes no lock and logs nothing: it only
//! compares the faulting instruction with the one `rep movsb` below.

#[cfg(all(target_arch = "x86_64", not(miri)))]
use std::arch::global_asm;
#[cfg(any(test, feature = "diagnostics"))]
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(all(target_arch = "x86_64", not(miri)))]
use crate::vmcalls::{self, VmCall};

// `guarded_movsb(count, dest, source) -> bytes not copied`
//
// rdi and rsi are callee-saved on Win64, so they are pushed with unwind notes
// (a stack walk through a fault here must find them). The count already
// arrives in rcx. Whether the copy ends normally or the handler resumes it at
// `guarded_movsb_resume`, rcx then holds the bytes still to go (zero on
// success), and that is the return value.
#[cfg(all(target_arch = "x86_64", not(miri)))]
global_asm!(
    ".text",
    ".balign 16",
    ".globl pegasus_guarded_movsb",
    ".def pegasus_guarded_movsb; .scl 2; .type 32; .endef",
    ".seh_proc pegasus_guarded_movsb",
    "pegasus_guarded_movsb:",
    "push rdi",
    ".seh_pushreg rdi",
    "push rsi",
    ".seh_pushreg rsi",
    ".seh_endprologue",
    "mov rdi, rdx",
    "mov rsi, r8",
    ".globl pegasus_guarded_movsb_copy",
    "pegasus_guarded_movsb_copy:",
    "rep movsb",
    ".globl pegasus_guarded_movsb_resume",
    "pegasus_guarded_movsb_resume:",
    "mov rax, rcx",
    "pop rsi",
    "pop rdi",
    "ret",
    ".seh_endproc",
);

#[cfg(all(target_arch = "x86_64", not(miri)))]
unsafe extern "C" {
    /// Copies `count` bytes from `source` to `dest`; returns how many were not copied.
    fn pegasus_guarded_movsb(count: usize, dest: *mut u8, source: *const u8) -> usize;
    /// The `rep movsb` instruction itself.
    static pegasus_guarded_movsb_copy: u8;
    /// The instruction after it, where a faulted copy resumes.
    static pegasus_guarded_movsb_resume: u8;
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
fn ensure_veh_installed() {
    use std::sync::Once;
    use windows_sys::Win32::{
        Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_IN_PAGE_ERROR, NTSTATUS},
        System::Diagnostics::Debug::{
            AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
            EXCEPTION_POINTERS,
        },
    };

    unsafe extern "system" fn skip_faulted_copy(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: Windows passes valid exception and context records. Nothing
        // here allocates, locks or logs.
        unsafe {
            let code = (*(*info).ExceptionRecord).ExceptionCode;
            let memory_fault = [EXCEPTION_ACCESS_VIOLATION, EXCEPTION_IN_PAGE_ERROR]
                .iter()
                .any(|&fault| code == fault as NTSTATUS);
            let context = &mut *(*info).ContextRecord;
            let copy_at = std::ptr::addr_of!(pegasus_guarded_movsb_copy) as u64;
            if !memory_fault || context.Rip != copy_at {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            context.Rip = std::ptr::addr_of!(pegasus_guarded_movsb_resume) as u64;
        }
        EXCEPTION_CONTINUE_EXECUTION
    }

    static HANDLER_ADDED: Once = Once::new();
    HANDLER_ADDED.call_once(|| {
        // SAFETY: the handler only redirects faults of our own copy instruction.
        unsafe {
            AddVectoredExceptionHandler(1, Some(skip_faulted_copy));
        }
    });
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(always)]
unsafe fn stream_copy_guarded(dest: *mut u8, source: *const u8, byte_count: usize) -> bool {
    // SAFETY: `dest` holds `byte_count` writable bytes owned by the caller; a
    // fault on `source` ends the copy early instead of crashing.
    let left = unsafe { pegasus_guarded_movsb(byte_count, dest, source) };
    left == 0
}

/// Fallback-read counters `(reads, bytes)` indexed by fallback cause:
/// - `0`: destination lies in title memory (CPU-side title copy)
/// - `1`: reserved
/// - `2`: title memory mapping transition in progress
/// - `3`: guard lock contended
/// - `4`: guarded view currently writable
/// - `5`: untracked address range
pub(crate) static NOT_IN_PLACE: [[AtomicU64; 2]; 6] =
    [const { [const { AtomicU64::new(0) }; 2] }; 6];

/// Records a kernel-fallback read of `byte_len` bytes under cause slot `cause`.
pub(crate) fn not_in_place(cause: usize, byte_len: usize) {
    // A cause past the table panics; callers pass the named ones.
    let bucket = &NOT_IN_PLACE[cause];
    bucket[0].fetch_add(1, Ordering::Relaxed);
    bucket[1].fetch_add(byte_len as u64, Ordering::Relaxed);
}

/// Tags for how a copy or fill step did its first read of title memory.
pub(crate) mod how {
    /// The tags in value order.
    #[allow(dead_code)]
    enum Kind {
        ViewCovered,
        GuardCovered,
        GpuSide,
        TitleDestination,
        NoProof,
        Remapping,
        Faulted,
        FromHeaps,
        NoRead,
        Total,
    }

    /// Direct copy proven safe by mapped runtime view coverage.
    pub(crate) const VIEWS: u8 = Kind::ViewCovered as u8;
    /// Direct copy proven safe by read-only guard ownership.
    pub(crate) const GUARDS: u8 = Kind::GuardCovered as u8;
    /// Executed GPU-side without CPU read.
    #[cfg(feature = "diagnostics")]
    pub(crate) const CARD: u8 = Kind::GpuSide as u8;
    /// Kernel read/write because destination resides in title memory.
    pub(crate) const TITLE_DST: u8 = Kind::TitleDestination as u8;
    /// Kernel fallback because range lacked full view or read-only guard proof.
    pub(crate) const NOT_SHOWN: u8 = Kind::NoProof as u8;
    /// Kernel fallback because runtime mapping lock was busy.
    pub(crate) const CHANGING: u8 = Kind::Remapping as u8;
    /// Kernel fallback after the in-place copy caught a page fault.
    pub(crate) const FAULTED: u8 = Kind::Faulted as u8;
    /// Direct copy from a permanently committed title heap or pager arena.
    pub(crate) const HEAPS: u8 = Kind::FromHeaps as u8;
    /// No title memory read occurred.
    #[cfg(any(test, feature = "diagnostics"))]
    pub(crate) const NONE: u8 = Kind::NoRead as u8;
    #[cfg(feature = "diagnostics")]
    pub(crate) const N: usize = Kind::Total as usize;
}

#[cfg(any(test, feature = "diagnostics"))]
const OUTSIDE_STEP: u8 = u8::MAX;

#[cfg(any(test, feature = "diagnostics"))]
thread_local! {
    static ACTIVE_STEP_MODE: Cell<u8> = const { Cell::new(OUTSIDE_STEP) };
}

/// Scoped guard tracking how a copy/fill step performs its first title-memory read.
/// Zero-sized no-op in release builds without `diagnostics`.
pub(crate) struct Step {
    _private: (),
}

impl Step {
    /// Returns the [`how`] tag recorded for this step's first read.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn first_read(&self) -> u8 {
        ACTIVE_STEP_MODE.with(Cell::get)
    }
}

#[cfg(any(test, feature = "diagnostics"))]
impl Drop for Step {
    fn drop(&mut self) {
        ACTIVE_STEP_MODE.with(|slot| slot.set(OUTSIDE_STEP));
    }
}

/// Begins tracking title-memory read classification for the current copy/fill step.
#[inline(always)]
pub(crate) fn begin_step() -> Step {
    #[cfg(any(test, feature = "diagnostics"))]
    ACTIVE_STEP_MODE.with(|slot| slot.set(how::NONE));
    Step { _private: () }
}

/// Latches `mode` as the active step's read method if no method has been recorded yet.
#[inline(always)]
pub(crate) fn step_read(mode: u8) {
    #[cfg(any(test, feature = "diagnostics"))]
    ACTIVE_STEP_MODE.with(|slot| {
        if slot.get() == how::NONE {
            slot.set(mode);
        }
    });
    #[cfg(not(any(test, feature = "diagnostics")))]
    let _ = mode;
}

#[cfg(feature = "diagnostics")]
struct StepBuckets {
    rows: [[[AtomicU64; 2]; how::N]; crate::host::StepSource::N],
}

#[cfg(feature = "diagnostics")]
impl StepBuckets {
    const fn new() -> Self {
        Self {
            rows: [const { [const { [const { AtomicU64::new(0) }; 2] }; how::N] };
                crate::host::StepSource::N],
        }
    }

    fn record(&self, producer: crate::host::StepSource, mode: u8, bytes: usize) {
        let mode_idx = usize::from(mode).min(how::N - 1);
        let pair = &self.rows[producer as usize][mode_idx];
        pair[0].fetch_add(1, Ordering::Relaxed);
        pair[1].fetch_add(bytes as u64, Ordering::Relaxed);
    }

    fn drain_row(&self, producer: crate::host::StepSource, frames: f64) -> [[f64; 2]; how::N] {
        std::array::from_fn(|idx| {
            let pair = &self.rows[producer as usize][idx];
            let count = pair[0].swap(0, Ordering::Relaxed) as f64 / frames;
            let megabytes = pair[1].swap(0, Ordering::Relaxed) as f64 / (1e6 * frames);
            [count, megabytes]
        })
    }
}

#[cfg(feature = "diagnostics")]
static STEP_BUCKETS: StepBuckets = StepBuckets::new();

/// Records diagnostics telemetry for a completed copy/fill step.
#[cfg(feature = "diagnostics")]
pub(crate) fn count_step(producer: crate::host::StepSource, mode: u8, byte_len: usize) {
    STEP_BUCKETS.record(producer, mode, byte_len);
}

/// Emits per-producer per-frame diagnostics lines summarizing copy/fill read modes.
#[cfg(feature = "diagnostics")]
pub(crate) fn steps_line(frame_count: f64) {
    for producer in crate::host::StepSource::ALL {
        let rates = STEP_BUCKETS.drain_row(producer, frame_count);
        let total_steps: f64 = rates.iter().map(|entry| entry[0]).sum();
        if total_steps == 0.0 {
            continue;
        }
        let total_mb: f64 = rates.iter().map(|entry| entry[1]).sum();
        let kernel_steps = rates[usize::from(how::TITLE_DST)][0]
            + rates[usize::from(how::NOT_SHOWN)][0]
            + rates[usize::from(how::CHANGING)][0]
            + rates[usize::from(how::FAULTED)][0];
        let fmt_cell = |mode: u8| {
            let entry = rates[usize::from(mode)];
            format!("{:.0} ({:.2} MB)", entry[0], entry[1])
        };
        tracing::debug!(
            "  safecopy steps/frame [{}]: {total_steps:.0} steps ({total_mb:.2} MB) | views {}, guards {}, heaps {}, gpu {} | kernel {kernel_steps:.0} (title_dst {}, unshown {}, remapping {}, faulted {}) | none {}",
            producer.label(),
            fmt_cell(how::VIEWS),
            fmt_cell(how::GUARDS),
            fmt_cell(how::HEAPS),
            fmt_cell(how::CARD),
            fmt_cell(how::TITLE_DST),
            fmt_cell(how::NOT_SHOWN),
            fmt_cell(how::CHANGING),
            fmt_cell(how::FAULTED),
            fmt_cell(how::NONE),
        );
    }
}

/// Directly streams `byte_len` bytes from `source` to host-owned writable `dest`
/// under VEH fault protection without checking page-guard tables first.
///
/// Returns `false` if any source page faults (in which case a prefix of `dest`
/// may already have been written).
pub(crate) fn copy_known(source: *const u8, dest: *mut u8, byte_len: usize) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        ensure_veh_installed();
        // SAFETY: `dest` is caller-owned writable memory; VEH intercepts any source fault.
        unsafe { stream_copy_guarded(dest, source, byte_len) }
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        let _ = (source, dest, byte_len);
        false
    }
}

/// Verifies source readability (committed heap, active view coverage, or read-only
/// guard ownership) and streams `byte_len` bytes into host-owned `dest` in place.
///
/// Returns `false` when the caller should fall back to a kernel memory read.
pub(crate) fn read(source: *const u8, dest: *mut u8, byte_len: usize) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        ensure_veh_installed();
        let at = source as usize;
        let in_heaps =
            crate::regions::in_committed_heap(at, byte_len) || crate::pager::in_arena(at, byte_len);

        // Held for the copy, so no remap of a view can start under it.
        let _view_pin: crate::watch::Reading;
        // Ok(tag of the proof) or Err((tag, fallback counter slot)).
        let checked = if in_heaps {
            Ok(how::HEAPS)
        } else if let Some(pin) = crate::watch::title_memory_reading_now(at, byte_len) {
            _view_pin = pin;
            if crate::titleviews::shown(at, byte_len) {
                Ok(how::VIEWS)
            } else {
                match crate::watch::read_only_why(at, byte_len) {
                    0 => Ok(how::GUARDS),
                    refusal => Err((how::NOT_SHOWN, 2 + usize::from(refusal))),
                }
            }
        } else {
            Err((how::CHANGING, 2))
        };
        let proof = match checked {
            Ok(tag) => tag,
            Err((tag, slot)) => {
                not_in_place(slot, byte_len);
                step_read(tag);
                return false;
            }
        };

        let copied = vmcalls::timed(
            || unsafe { stream_copy_guarded(dest, source, byte_len) },
            |_| VmCall::InPlaceRead,
        );
        step_read(if copied { proof } else { how::FAULTED });
        copied
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        let _ = (source, dest, byte_len);
        false
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn veh_stream_copy_handles_unaligned_lengths_and_preserves_sentinels() {
        ensure_veh_installed();
        let payload: Vec<u8> = (0..66_000usize)
            .map(|idx| ((idx.wrapping_mul(97)).wrapping_add(29) & 0xFF) as u8)
            .collect();
        // Every length up to 260, then both sides of the usual block sizes.
        let mut test_lengths: Vec<usize> = (0..=260).collect();
        test_lengths.extend([
            511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097, 65_535, 65_536,
        ]);
        for &n in &test_lengths {
            for &s_off in &[0usize, 1, 5, 7, 15, 31] {
                for &d_off in &[0usize, 1, 3, 5, 8, 16, 17, 31] {
                    let mut target = vec![0xCCu8; d_off + n + 48];
                    let ok = copy_known(
                        unsafe { payload.as_ptr().add(s_off) },
                        unsafe { target.as_mut_ptr().add(d_off) },
                        n,
                    );
                    assert!(
                        ok,
                        "stream copy failed at len={n} s_off={s_off} d_off={d_off}"
                    );
                    assert!(target[..d_off].iter().all(|&b| b == 0xCC));
                    assert_eq!(&target[d_off..d_off + n], &payload[s_off..s_off + n]);
                    assert!(target[d_off + n..].iter().all(|&b| b == 0xCC));
                }
            }
        }
    }

    #[test]
    fn veh_intercepts_uncommitted_page_boundary_faults_cleanly() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        ensure_veh_installed();
        const PAGE_BYTES: usize = 4096;
        let region = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGE_BYTES * 2,
                MEM_RESERVE,
                PAGE_READWRITE,
            )
        } as *mut u8;
        assert!(!region.is_null());
        let committed =
            unsafe { VirtualAlloc(region.cast(), PAGE_BYTES, MEM_COMMIT, PAGE_READWRITE) }
                as *mut u8;
        assert_eq!(committed, region);
        unsafe { std::ptr::write_bytes(region, 0x3Cu8, PAGE_BYTES) };

        let mut scratch = vec![0u8; PAGE_BYTES];
        for &n in &[
            1usize, 3, 4, 7, 8, 15, 16, 31, 32, 33, 64, 65, 92, 128, 129, 256, 257, PAGE_BYTES,
        ] {
            let start = unsafe { region.add(PAGE_BYTES - n) };
            assert!(
                copy_known(start, scratch.as_mut_ptr(), n),
                "valid tail copy len={n} failed"
            );
            assert!(scratch[..n].iter().all(|&b| b == 0x3C));
        }

        // Half before the end of the committed page, half after; a single
        // byte starts on the reserved page itself.
        for &n in &[
            1usize, 2, 3, 4, 7, 8, 15, 16, 31, 32, 33, 64, 65, 92, 128, 129, 256, 512,
        ] {
            let crossing = unsafe { region.add(PAGE_BYTES - n / 2) };
            assert!(
                !copy_known(crossing, scratch.as_mut_ptr(), n),
                "straddling copy len={n} must fault"
            );
        }
        for &n in &[1usize, 4, 8, 16, 32, 64, 92, 128, 256] {
            assert!(
                !copy_known(unsafe { region.add(PAGE_BYTES) }, scratch.as_mut_ptr(), n),
                "copy of len={n} from the reserved page must fault"
            );
        }

        unsafe { VirtualFree(region.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn step_scope_latches_first_read_mode_and_resets_on_drop() {
        {
            let _guard = begin_step();
            step_read(how::VIEWS);
            step_read(how::FAULTED);
            assert_eq!(ACTIVE_STEP_MODE.with(Cell::get), how::VIEWS);
        }
        assert_eq!(ACTIVE_STEP_MODE.with(Cell::get), OUTSIDE_STEP);
    }
}

#[cfg(test)]
mod old_edges {
    use super::*;

    fn panics<R>(work: impl FnOnce() -> R) -> Result<R, ()> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).map_err(|_| ())
    }

    /// Whether this build checks integer overflow (debug and test builds
    /// do, `--release` does not).
    fn overflow_checked() -> bool {
        panics(|| std::hint::black_box(u64::MAX) + std::hint::black_box(1)).is_err()
    }

    /// As the old code (read): a cause past the six rows panics.
    #[test]
    fn a_cause_past_the_table_panics() {
        assert!(panics(|| not_in_place(5, 0)).is_ok());
        assert!(panics(|| not_in_place(6, 1)).is_err());
        let _ = overflow_checked;
    }
}
