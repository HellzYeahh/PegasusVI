//! Fault-guarded ascending `rep movsb` streaming copy from title memory into
//! host write-combined upload buffers.
//!
//! Write-combined `UPLOAD` and `GPU_UPLOAD` destinations require sequential
//! forward stores (`rep movsb` / ERMS / FSRM). If a source page inside title
//! address space faults concurrently, a lightweight vectored exception handler
//! advances `RIP` directly to the resume label without allocating, locking, or
//! logging, allowing the caller to fall back to the kernel memory read path.

#[cfg(all(target_arch = "x86_64", not(miri)))]
use std::arch::global_asm;
#[cfg(any(test, feature = "diagnostics"))]
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(all(target_arch = "x86_64", not(miri)))]
use crate::vmcalls::{self, VmCall};

// Win64 calling convention:
//   rcx = byte_count, rdx = dest_ptr, r8 = src_ptr -> rax = uncopied_bytes
// Callee-saved registers `rsi` and `rdi` are preserved with SEH unwind entries
// so stack unwinding across a page fault remains intact.
#[cfg(all(target_arch = "x86_64", not(miri)))]
global_asm!(
    ".text",
    ".balign 16",
    ".globl pegasus_safe_stream_copy",
    ".def pegasus_safe_stream_copy; .scl 2; .type 32; .endef",
    ".seh_proc pegasus_safe_stream_copy",
    "pegasus_safe_stream_copy:",
    "push rsi",
    ".seh_pushreg rsi",
    "push rdi",
    ".seh_pushreg rdi",
    ".seh_endprologue",
    "mov rsi, r8",
    "mov rdi, rdx",
    ".globl pegasus_safe_stream_movsb",
    "pegasus_safe_stream_movsb:",
    "rep movsb",
    ".globl pegasus_safe_stream_done",
    "pegasus_safe_stream_done:",
    "mov rax, rcx",
    "pop rdi",
    "pop rsi",
    "ret",
    ".seh_endproc",
);

#[cfg(all(target_arch = "x86_64", not(miri)))]
unsafe extern "C" {
    fn pegasus_safe_stream_copy(byte_count: usize, dest: *mut u8, src: *const u8) -> usize;
    static pegasus_safe_stream_movsb: u8;
    static pegasus_safe_stream_done: u8;
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
fn install_fault_guard_once() {
    use std::sync::Once;
    use windows_sys::Win32::Foundation::{
        EXCEPTION_ACCESS_VIOLATION, EXCEPTION_IN_PAGE_ERROR, NTSTATUS,
    };
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };

    unsafe extern "system" fn fault_redirect_veh(ep: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: OS delivers valid non-null exception and context records.
        // Strictly lock-free, allocation-free, and log-free.
        unsafe {
            let exc_code = (*(*ep).ExceptionRecord).ExceptionCode;
            let is_page_fault = exc_code == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
                || exc_code == EXCEPTION_IN_PAGE_ERROR as NTSTATUS;
            if !is_page_fault {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let ctx = &mut *(*ep).ContextRecord;
            let guarded_ip = std::ptr::addr_of!(pegasus_safe_stream_movsb) as u64;
            if ctx.Rip != guarded_ip {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            ctx.Rip = std::ptr::addr_of!(pegasus_safe_stream_done) as u64;
        }
        EXCEPTION_CONTINUE_EXECUTION
    }

    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| {
        // SAFETY: Handler inspects only faults originating at `pegasus_safe_stream_movsb`.
        unsafe {
            AddVectoredExceptionHandler(1, Some(fault_redirect_veh));
        }
    });
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(always)]
unsafe fn run_guarded_copy(dest: *mut u8, src: *const u8, len: usize) -> bool {
    // SAFETY: Caller guarantees `dest` has `len` writable bytes; VEH handles source faults.
    unsafe { pegasus_safe_stream_copy(len, dest, src) == 0 }
}

/// Kernel-fallback counters `(invocations, bytes)` indexed by cause:
/// - `0`: destination lies inside title memory
/// - `1`: reserved
/// - `2`: title memory remap currently active
/// - `3`: guard table lock contended
/// - `4`: guarded view currently writable
/// - `5`: untracked source address range
pub(crate) static NOT_IN_PLACE: [[AtomicU64; 2]; 6] =
    [const { [const { AtomicU64::new(0) }; 2] }; 6];

/// Tallies a fallback read of `byte_len` bytes under cause slot `cause`.
pub(crate) fn not_in_place(cause: usize, byte_len: usize) {
    let slot = &NOT_IN_PLACE[cause];
    slot[0].fetch_add(1, Ordering::Relaxed);
    slot[1].fetch_add(byte_len as u64, Ordering::Relaxed);
}

/// Classification tags describing how a copy or fill step read title memory.
pub(crate) mod how {
    #[allow(dead_code)]
    #[repr(u8)]
    enum ReadMethod {
        Views = 0,
        Guards = 1,
        Card = 2,
        TitleDst = 3,
        NotShown = 4,
        Changing = 5,
        Faulted = 6,
        Heaps = 7,
        None = 8,
        Count = 9,
    }

    pub(crate) const VIEWS: u8 = ReadMethod::Views as u8;
    pub(crate) const GUARDS: u8 = ReadMethod::Guards as u8;
    #[cfg(feature = "diagnostics")]
    pub(crate) const CARD: u8 = ReadMethod::Card as u8;
    pub(crate) const TITLE_DST: u8 = ReadMethod::TitleDst as u8;
    pub(crate) const NOT_SHOWN: u8 = ReadMethod::NotShown as u8;
    pub(crate) const CHANGING: u8 = ReadMethod::Changing as u8;
    pub(crate) const FAULTED: u8 = ReadMethod::Faulted as u8;
    pub(crate) const HEAPS: u8 = ReadMethod::Heaps as u8;
    #[cfg(any(test, feature = "diagnostics"))]
    pub(crate) const NONE: u8 = ReadMethod::None as u8;
    #[cfg(feature = "diagnostics")]
    pub(crate) const N: usize = ReadMethod::Count as usize;
}

#[cfg(any(test, feature = "diagnostics"))]
const INACTIVE_TAG: u8 = u8::MAX;

#[cfg(any(test, feature = "diagnostics"))]
thread_local! {
    static STEP_READ_TAG: Cell<u8> = const { Cell::new(INACTIVE_TAG) };
}

/// RAII scope latching the first title-memory read mode used by a copy/fill step.
pub(crate) struct Step {
    _sealed: (),
}

impl Step {
    #[cfg(feature = "diagnostics")]
    pub(crate) fn first_read(&self) -> u8 {
        STEP_READ_TAG.with(Cell::get)
    }
}

#[cfg(any(test, feature = "diagnostics"))]
impl Drop for Step {
    fn drop(&mut self) {
        STEP_READ_TAG.with(|cell| cell.set(INACTIVE_TAG));
    }
}

/// Starts a copy/fill classification scope on the calling thread.
#[inline(always)]
pub(crate) fn begin_step() -> Step {
    #[cfg(any(test, feature = "diagnostics"))]
    STEP_READ_TAG.with(|cell| cell.set(how::NONE));
    Step { _sealed: () }
}

/// Records `mode` as the active step's read method if none has been latched yet.
#[inline(always)]
pub(crate) fn step_read(mode: u8) {
    #[cfg(any(test, feature = "diagnostics"))]
    STEP_READ_TAG.with(|cell| {
        if cell.get() == how::NONE {
            cell.set(mode);
        }
    });
    #[cfg(not(any(test, feature = "diagnostics")))]
    let _ = mode;
}

#[cfg(feature = "diagnostics")]
mod step_telemetry {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::how;
    use crate::host::StepSource;

    struct Matrix {
        cells: [[[AtomicU64; 2]; how::N]; StepSource::N],
    }

    impl Matrix {
        const fn zeroed() -> Self {
            Self {
                cells: [const { [const { [const { AtomicU64::new(0) }; 2] }; how::N] };
                    StepSource::N],
            }
        }

        fn add(&self, source: StepSource, mode: u8, bytes: usize) {
            let idx = usize::from(mode).min(how::N - 1);
            let pair = &self.cells[source as usize][idx];
            pair[0].fetch_add(1, Ordering::Relaxed);
            pair[1].fetch_add(bytes as u64, Ordering::Relaxed);
        }

        fn take_rates(&self, source: StepSource, frames: f64) -> [[f64; 2]; how::N] {
            std::array::from_fn(|idx| {
                let pair = &self.cells[source as usize][idx];
                let per_frame_ops = pair[0].swap(0, Ordering::Relaxed) as f64 / frames;
                let per_frame_mb = pair[1].swap(0, Ordering::Relaxed) as f64 / (1e6 * frames);
                [per_frame_ops, per_frame_mb]
            })
        }
    }

    static MATRIX: Matrix = Matrix::zeroed();

    pub(super) fn record(source: StepSource, mode: u8, bytes: usize) {
        MATRIX.add(source, mode, bytes);
    }

    pub(super) fn emit(frames: f64) {
        for source in StepSource::ALL {
            let row = MATRIX.take_rates(source, frames);
            let total_ops: f64 = row.iter().map(|c| c[0]).sum();
            if total_ops == 0.0 {
                continue;
            }
            let total_mb: f64 = row.iter().map(|c| c[1]).sum();
            let fallback_ops = [how::TITLE_DST, how::NOT_SHOWN, how::CHANGING, how::FAULTED]
                .into_iter()
                .map(|m| row[usize::from(m)][0])
                .sum::<f64>();
            let cell_str = |mode: u8| {
                let [ops, mb] = row[usize::from(mode)];
                format!("{ops:.0} ({mb:.2} MB)")
            };
            tracing::debug!(
                "  safecopy steps/frame [{}]: {total_ops:.0} steps ({total_mb:.2} MB) | views {}, guards {}, heaps {}, gpu {} | kernel {fallback_ops:.0} (title_dst {}, unshown {}, remapping {}, faulted {}) | none {}",
                source.label(),
                cell_str(how::VIEWS),
                cell_str(how::GUARDS),
                cell_str(how::HEAPS),
                cell_str(how::CARD),
                cell_str(how::TITLE_DST),
                cell_str(how::NOT_SHOWN),
                cell_str(how::CHANGING),
                cell_str(how::FAULTED),
                cell_str(how::NONE),
            );
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn count_step(producer: crate::host::StepSource, mode: u8, byte_len: usize) {
    step_telemetry::record(producer, mode, byte_len);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn steps_line(frame_count: f64) {
    step_telemetry::emit(frame_count);
}

/// Streams `byte_len` bytes from `source` to host-owned writable `dest` under
/// VEH fault protection without consulting page-guard tracking tables.
pub(crate) fn copy_known(source: *const u8, dest: *mut u8, byte_len: usize) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        install_fault_guard_once();
        // SAFETY: `dest` is host-owned writable memory; VEH catches any fault on `source`.
        unsafe { run_guarded_copy(dest, source, byte_len) }
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        let _ = (source, dest, byte_len);
        false
    }
}

/// Verifies title-memory readability proof (committed heap, active view, or
/// read-only guard ownership) before streaming `byte_len` bytes into `dest`.
/// Returns `false` when the caller must take the kernel-read fallback path.
pub(crate) fn read(source: *const u8, dest: *mut u8, byte_len: usize) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        install_fault_guard_once();
        let addr = source as usize;
        let committed_static = crate::regions::in_committed_heap(addr, byte_len)
            || crate::pager::in_arena(addr, byte_len);

        let _pin: Option<crate::watch::Reading>;
        let proof_tag = if committed_static {
            _pin = None;
            how::HEAPS
        } else {
            let Some(pin) = crate::watch::title_memory_reading_now(addr, byte_len) else {
                not_in_place(2, byte_len);
                step_read(how::CHANGING);
                return false;
            };
            _pin = Some(pin);
            if crate::titleviews::shown(addr, byte_len) {
                how::VIEWS
            } else {
                match crate::watch::read_only_why(addr, byte_len) {
                    0 => how::GUARDS,
                    code => {
                        not_in_place(2 + usize::from(code), byte_len);
                        step_read(how::NOT_SHOWN);
                        return false;
                    }
                }
            }
        };

        let ok = vmcalls::timed(
            || unsafe { run_guarded_copy(dest, source, byte_len) },
            |_| VmCall::InPlaceRead,
        );
        step_read(if ok { proof_tag } else { how::FAULTED });
        ok
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        let _ = (source, dest, byte_len);
        false
    }
}

// Unit coverage for VEH guarded streaming copies and step classification.
#[cfg(all(test, target_arch = "x86_64"))]
mod unit_tests {
    use super::{
        INACTIVE_TAG, STEP_READ_TAG, begin_step, copy_known, how, install_fault_guard_once,
        not_in_place, step_read,
    };
    use std::cell::Cell;

    #[test]
    fn guarded_copy_preserves_unaligned_payloads_and_sentinels() {
        install_fault_guard_once();
        let src: Vec<u8> = (0..66_000usize)
            .map(|i| ((i.wrapping_mul(97)).wrapping_add(29) & 0xFF) as u8)
            .collect();
        let mut sizes: Vec<usize> = (0..=260).collect();
        sizes.extend([
            511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097, 65_535, 65_536,
        ]);
        for &len in &sizes {
            for &src_off in &[0usize, 1, 5, 7, 15, 31] {
                for &dst_off in &[0usize, 1, 3, 5, 8, 16, 17, 31] {
                    let mut dst = vec![0xCCu8; dst_off + len + 48];
                    let ok = copy_known(
                        unsafe { src.as_ptr().add(src_off) },
                        unsafe { dst.as_mut_ptr().add(dst_off) },
                        len,
                    );
                    assert!(
                        ok,
                        "copy failed len={len} src_off={src_off} dst_off={dst_off}"
                    );
                    assert!(dst[..dst_off].iter().all(|&b| b == 0xCC));
                    assert_eq!(&dst[dst_off..dst_off + len], &src[src_off..src_off + len]);
                    assert!(dst[dst_off + len..].iter().all(|&b| b == 0xCC));
                }
            }
            // All alignment combinations verified for this byte length.
        }
    }

    #[test]
    fn veh_catches_uncommitted_page_boundary_faults() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        install_fault_guard_once();
        const PAGE_LEN: usize = 4096;
        let base =
            unsafe { VirtualAlloc(std::ptr::null(), PAGE_LEN * 2, MEM_RESERVE, PAGE_READWRITE) }
                as *mut u8;
        assert!(!base.is_null());
        let committed =
            unsafe { VirtualAlloc(base.cast(), PAGE_LEN, MEM_COMMIT, PAGE_READWRITE) } as *mut u8;
        assert_eq!(committed, base);
        unsafe { std::ptr::write_bytes(base, 0x3Cu8, PAGE_LEN) };

        let mut buf = vec![0u8; PAGE_LEN];
        for &len in &[
            1usize, 3, 4, 7, 8, 15, 16, 31, 32, 33, 64, 65, 92, 128, 129, 256, 257, PAGE_LEN,
        ] {
            let tail = unsafe { base.add(PAGE_LEN - len) };
            assert!(copy_known(tail, buf.as_mut_ptr(), len));
            assert!(buf[..len].iter().all(|&b| b == 0x3C));
        }

        for &len in &[
            1usize, 2, 3, 4, 7, 8, 15, 16, 31, 32, 33, 64, 65, 92, 128, 129, 256, 512,
        ] {
            let straddle = unsafe { base.add(PAGE_LEN - len / 2) };
            assert!(!copy_known(straddle, buf.as_mut_ptr(), len));
        }
        for &len in &[1usize, 4, 8, 16, 32, 64, 92, 128, 256] {
            let unmapped = unsafe { base.add(PAGE_LEN) };
            assert!(!copy_known(unmapped, buf.as_mut_ptr(), len));
        }

        unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn step_scope_latches_first_tag_and_clears_on_drop() {
        {
            let _scope = begin_step();
            step_read(how::VIEWS);
            step_read(how::FAULTED);
            assert_eq!(STEP_READ_TAG.with(Cell::get), how::VIEWS);
        }
        assert_eq!(STEP_READ_TAG.with(Cell::get), INACTIVE_TAG);
    }

    #[test]
    fn out_of_range_fallback_cause_panics() {
        let ok = std::panic::catch_unwind(|| not_in_place(5, 0));
        let bad = std::panic::catch_unwind(|| not_in_place(6, 1));
        assert!(ok.is_ok());
        assert!(bad.is_err());
    }
}
