//! Vectored and unhandled exception diagnostics, crash logging, Win64 stack
//! unwinding, and fallback AMD Zen 2 instruction emulation.
//!
//! Installing [`report_crashes`] attaches:
//! - a vectored exception handler that first dispatches `#UD` traps through
//!   [`crate::isa_emu::emulate`] and a secondary Zen 2 fallback emulator before
//!   reporting fatal first-chance exceptions to stderr; and
//! - an unhandled-exception filter (`report_unhandled`) that logs full register
//!   state, unwound `module+rva` frames, virtual memory diagnostics, C++ RTTI
//!   throw details, and buffered title debug output to both stderr and the file
//!   configured via [`log_crashes_to`].

use std::collections::VecDeque;
use std::ffi::{CStr, c_char, c_void};
use std::io::Write;
use std::mem::offset_of;
use std::path::PathBuf;
use std::ptr::null_mut;
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use windows_sys::Win32::{
    Foundation as win_base,
    System::{
        Diagnostics::Debug as win_dbg, LibraryLoader as win_lib, Memory as win_mem,
        Threading as win_thr,
    },
};

const VEH_CONTINUE_SEARCH: i32 = 0;
const VEH_CONTINUE_EXECUTION: i32 = -1;
const BREAKPOINT_CODE_U32: u32 = 0x8000_0003;
const MSVC_CPP_THROW_CODE: i32 = 0xE06D_7363_u32 as i32;
const MSVC_CPP_MAGIC: usize = 0x1993_0520;
const PAGE_BYTES: usize = 0x1000;
const MAX_X86_INSN_BYTES: usize = 15;
const OUTPUT_RING_CAP: usize = 8;

/// Maximum stack frames captured per crash or stall report.
pub(crate) const MAX_FRAMES: usize = 40;

/// 16-byte aligned wrapper for Win64 `CONTEXT`, required by `RtlVirtualUnwind`
/// and `GetThreadContext` (which issue aligned XMM stores).
#[repr(C, align(16))]
pub(crate) struct Aligned16(pub(crate) win_dbg::CONTEXT);

const STATUS_HEAP_CORRUPTION_I32: i32 = 0xC000_0374_u32 as i32;
const STATUS_STACK_BUFFER_OVERRUN_I32: i32 = 0xC000_0409_u32 as i32;
const STATUS_FATAL_APP_EXIT_I32: i32 = 0x4000_0015_u32 as i32;

fn is_first_chance_fatal(code: i32) -> bool {
    matches!(
        code,
        win_base::EXCEPTION_ACCESS_VIOLATION
            | win_base::EXCEPTION_ILLEGAL_INSTRUCTION
            | win_base::EXCEPTION_PRIV_INSTRUCTION
            | win_base::EXCEPTION_INT_DIVIDE_BY_ZERO
            | win_base::EXCEPTION_STACK_OVERFLOW
            | win_base::EXCEPTION_BREAKPOINT
            | STATUS_HEAP_CORRUPTION_I32
            | STATUS_STACK_BUFFER_OVERRUN_I32
            | STATUS_FATAL_APP_EXIT_I32
    )
}

static CRASH_LOG_FILE: OnceLock<PathBuf> = OnceLock::new();
static MIRROR_CRASH_LOG_FILE: OnceLock<PathBuf> = OnceLock::new();
static BLACKBOX_HOOK: OnceLock<fn(&str)> = OnceLock::new();

/// Registers an optional black-box flush hook (e.g. Augur Sentinel `CRASH_BLACKBOX.json`)
/// invoked safely whenever a panic or unhandled exception record is persisted.
pub fn register_blackbox_hook(cb: fn(&str)) {
    let _ = BLACKBOX_HOOK.set(cb);
}
/// Serializes multi-thread crash record appends (for example when 8 worker threads hit
/// `DXGI_ERROR_DEVICE_HUNG` simultaneously) so neither `logs\crashes.log`,
/// `data\7952987A\crashes.log`, nor stderr ever interleave bytes across records.
static CRASH_LOG_LOCK: Mutex<()> = Mutex::new(());
/// Thread ID currently holding `CRASH_LOG_LOCK` (`0` when unlocked) so a reentrant VEH
/// trap on the owning thread degrades without self-deadlock.
static CRASH_LOG_OWNER_TID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static PANIC_HOOK_INSTALLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static VEH_INSTALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct CrashLogLockGuard {
    _guard: Option<std::sync::MutexGuard<'static, ()>>,
}

impl CrashLogLockGuard {
    fn acquire() -> Self {
        // SAFETY: `GetCurrentThreadId` is lock-free and never fails.
        let tid = unsafe { win_thr::GetCurrentThreadId() };
        if tid != 0 && CRASH_LOG_OWNER_TID.load(std::sync::atomic::Ordering::Acquire) == tid {
            return Self { _guard: None };
        }
        let guard = CRASH_LOG_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        CRASH_LOG_OWNER_TID.store(tid, std::sync::atomic::Ordering::Release);
        Self {
            _guard: Some(guard),
        }
    }
}

impl Drop for CrashLogLockGuard {
    fn drop(&mut self) {
        if self._guard.is_some() {
            CRASH_LOG_OWNER_TID.store(0, std::sync::atomic::Ordering::Release);
        }
    }
}

struct RecentTitleLog {
    capacity: usize,
    entries: VecDeque<String>,
}

impl RecentTitleLog {
    const fn with_capacity(capacity: usize) -> Self {
        Self {
            capacity,
            entries: VecDeque::new(),
        }
    }

    fn record(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        while self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(text.to_owned());
    }

    fn format_lines(&self) -> String {
        self.entries.iter().fold(String::new(), |mut acc, item| {
            acc.push_str("  title said: ");
            acc.push_str(item);
            acc.push('\n');
            acc
        })
    }
}

static RECENT_TITLE_OUTPUT: Mutex<RecentTitleLog> =
    Mutex::new(RecentTitleLog::with_capacity(OUTPUT_RING_CAP));

/// Configures the primary crash log file path (or registers a secondary mirror path
/// when a primary is already set) and installs the Rust panic hook once so panics
/// are persisted alongside active crash context and recent title output.
pub fn log_crashes_to(file: PathBuf) {
    register_crash_log_path(file);
    install_panic_hook_once();
}

/// Registers an additional mirror crash log path (for example mirroring
/// `data\7952987A\crashes.log` alongside `logs\crashes.log`).
pub fn also_log_crashes_to(file: PathBuf) {
    log_crashes_to(file);
}

fn register_crash_log_path(file: PathBuf) {
    if let Some(parent) = file.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if CRASH_LOG_FILE.set(file.clone()).is_ok() {
        return;
    }
    if CRASH_LOG_FILE
        .get()
        .is_some_and(|existing| existing == &file)
    {
        return;
    }
    let _ = MIRROR_CRASH_LOG_FILE.set(file);
}

fn install_panic_hook_once() {
    if PANIC_HOOK_INSTALLED.swap(true, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    let previous_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic_info| {
        previous_hook(panic_info);
        let mut ctx_storage = [0u8; pegasus_core::crash_context::MAX_LEN];
        let ctx_section = pegasus_core::crash_context::current(&mut ctx_storage)
            .map(|ctx| format!("  context: {ctx}\n"))
            .unwrap_or_default();
        let thread_label = current_thread_identity();
        let entry = format!(
            "pegasus: panic on thread {thread_label}: {panic_info}\n{ctx_section}{}",
            snapshot_title_output()
        );
        persist_crash_record(&entry);
    }));
}

fn current_thread_identity() -> String {
    // SAFETY: Win32 `GetCurrentThreadId` is always safe and lock-free.
    let tid = unsafe { win_thr::GetCurrentThreadId() };
    let name = std::panic::catch_unwind(|| std::thread::current().name().map(str::to_owned))
        .ok()
        .flatten();
    match name {
        Some(n) if !n.is_empty() => format!("{n:?} (tid={tid})"),
        _ => format!("tid={tid}"),
    }
}

/// Prints a non-exception fatal diagnostic (such as a host GPU device removal)
/// to stderr and appends it to the crash log with recent title debug lines.
pub fn log_crash(text: &str) {
    let combined = format!("{text}\n{}", snapshot_title_output());
    let _lock = CrashLogLockGuard::acquire();
    eprint!("{combined}");
    persist_crash_record_locked(&combined);
}

/// Retains one non-empty line of title debug output in the crash ring buffer.
pub fn note_title_output(line: &str) {
    let mut ring = RECENT_TITLE_OUTPUT
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    ring.record(line);
}

fn snapshot_title_output() -> String {
    // Use try_lock so faulting while another thread logs never deadlocks reporting.
    RECENT_TITLE_OUTPUT
        .try_lock()
        .map(|ring| ring.format_lines())
        .unwrap_or_default()
}

fn format_crash_record(unix_secs: u64, pid: u32, payload: &str) -> String {
    format!("unix time {unix_secs}, process {pid}\n{payload}\n")
}

fn write_record_to_path(path: &std::path::Path, record: &str) {
    let _lock = CrashLogLockGuard::acquire();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let opened = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path);
    if let Ok(mut file) = opened {
        let _ = file.write_all(record.as_bytes());
        let _ = file.flush();
    }
}

fn persist_crash_record_locked(payload: &str) {
    if let Some(hook) = BLACKBOX_HOOK.get() {
        let first_line = payload.lines().next().unwrap_or("unhandled crash");
        let _ = std::panic::catch_unwind(|| hook(first_line));
    }
    let primary = CRASH_LOG_FILE.get();
    let mirror = MIRROR_CRASH_LOG_FILE.get();
    if primary.is_none() && mirror.is_none() {
        return;
    }
    let unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |dur| dur.as_secs());
    let record = format_crash_record(unix_secs, std::process::id(), payload);
    if let Some(path) = primary {
        write_record_to_path(path, &record);
    }
    if let Some(path) = mirror {
        write_record_to_path(path, &record);
    }
}

fn persist_crash_record(payload: &str) {
    let _lock = CrashLogLockGuard::acquire();
    persist_crash_record_locked(payload);
}

/// Registers the process vectored exception handler (once) and installs or refreshes
/// the unhandled-exception filter so crashes on worker/D3D12 threads are captured
/// even if a loaded third-party DLL overwrites the filter during initialization.
pub fn report_crashes() {
    unsafe extern "system" fn unhandled_filter(info: *const win_dbg::EXCEPTION_POINTERS) -> i32 {
        // SAFETY: Windows passes valid exception pointers for the faulting thread.
        unsafe { report_unhandled(info) };
        VEH_CONTINUE_SEARCH
    }

    // SAFETY: installs read-mostly diagnostic/emulation handlers; `first = 0` ensures
    // diagnostic hardware-watch handlers (if enabled) run ahead of this VEH.
    unsafe {
        if !VEH_INSTALLED.swap(true, std::sync::atomic::Ordering::AcqRel) {
            win_dbg::AddVectoredExceptionHandler(0, Some(vectored_exception_entry));
            #[cfg(feature = "diagnostics")]
            crate::tls_guard::install_guard();
        }
        win_dbg::SetUnhandledExceptionFilter(Some(unhandled_filter));
    }
}

/// Formats and persists an unhandled-exception report for `info`.
///
/// # Safety
/// `info` must be a valid `EXCEPTION_POINTERS` structure supplied by Windows SEH.
pub unsafe fn report_unhandled(info: *const win_dbg::EXCEPTION_POINTERS) {
    // SAFETY: forwarded from caller.
    unsafe { emit_exception_report("unhandled exception", info, true) };
}

unsafe extern "system" fn vectored_exception_entry(info: *mut win_dbg::EXCEPTION_POINTERS) -> i32 {
    // SAFETY: Windows supplies valid exception and context records to VEH callbacks.
    let exc_code = unsafe { (*(*info).ExceptionRecord).ExceptionCode };
    if exc_code == win_base::EXCEPTION_ILLEGAL_INSTRUCTION {
        // SAFETY: live faulting thread context for `#UD` emulation.
        let emu_status = unsafe { crate::isa_emu::emulate(&mut *(*info).ContextRecord) };
        if emu_status != 0 {
            return emu_status;
        }
        // Secondary fallback handles fused `clwb` cache-flush loops and direct opcodes
        // when `isa_emu` delegates back.
        // SAFETY: live exception pointers for `#UD` fallback emulation.
        if unsafe { amd_fallback::try_emulate(info) } {
            return VEH_CONTINUE_EXECUTION;
        }
    }

    if is_first_chance_fatal(exc_code) {
        // SAFETY: valid exception pointers for read-only first-chance reporting.
        unsafe { emit_exception_report("first-chance exception", info, false) };
    }
    VEH_CONTINUE_SEARCH
}

/// Secondary fallback emulation for Zen 2 instructions (`clzero`, `monitorx`,
/// `mwaitx`, fused `clwb` sweep loops, standalone `clwb`, and SSE4a `extrq`/`insertq`).
mod amd_fallback {
    use super::{PAGE_BYTES, offset_of, win_base, win_dbg};

    const ARITH_FLAGS_MASK: u32 = 0x08D5;

    /// Byte offsets of the 16 x86-64 GPR fields in Win64 `CONTEXT`, ordered by ModRM encoding.
    const CONTEXT_GPR_OFFSETS: [usize; 16] = [
        offset_of!(win_dbg::CONTEXT, Rax),
        offset_of!(win_dbg::CONTEXT, Rcx),
        offset_of!(win_dbg::CONTEXT, Rdx),
        offset_of!(win_dbg::CONTEXT, Rbx),
        offset_of!(win_dbg::CONTEXT, Rsp),
        offset_of!(win_dbg::CONTEXT, Rbp),
        offset_of!(win_dbg::CONTEXT, Rsi),
        offset_of!(win_dbg::CONTEXT, Rdi),
        offset_of!(win_dbg::CONTEXT, R8),
        offset_of!(win_dbg::CONTEXT, R9),
        offset_of!(win_dbg::CONTEXT, R10),
        offset_of!(win_dbg::CONTEXT, R11),
        offset_of!(win_dbg::CONTEXT, R12),
        offset_of!(win_dbg::CONTEXT, R13),
        offset_of!(win_dbg::CONTEXT, R14),
        offset_of!(win_dbg::CONTEXT, R15),
    ];

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(super) struct ClwbSweep {
        pub(super) ptr_reg: u8,
        pub(super) bound_reg: u8,
        pub(super) byte_len: usize,
    }

    /// Attempts to emulate an AMD-specific `#UD` instruction at `info.ContextRecord.Rip`.
    ///
    /// # Safety
    /// `info` must point to valid live `EXCEPTION_POINTERS` for an `#UD` fault.
    pub(super) unsafe fn try_emulate(info: *mut win_dbg::EXCEPTION_POINTERS) -> bool {
        // SAFETY: validated live VEH exception pointers.
        let (record, ctx) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
        if record.ExceptionCode != win_base::EXCEPTION_ILLEGAL_INSTRUCTION {
            return false;
        }
        let ip_ptr = ctx.Rip as *const u8;
        let page_rem = PAGE_BYTES - ((ctx.Rip as usize) & (PAGE_BYTES - 1));
        let mut window = [0u8; 32];
        let avail = page_rem.min(window.len());
        // SAFETY: bytes up to the end of the current page are executable and readable.
        unsafe {
            std::ptr::copy_nonoverlapping(ip_ptr, window.as_mut_ptr(), avail);
        }

        if avail >= 3 {
            match [window[0], window[1], window[2]] {
                [0x0F, 0x01, 0xFC] => {
                    // `clzero`: zero the 64-byte cache line containing `rax`.
                    let line_va = (ctx.Rax & !63u64) as *mut u8;
                    // SAFETY: faulting `clzero` targeted this writable line.
                    unsafe { std::ptr::write_bytes(line_va, 0, 64) };
                    ctx.Rip = ctx.Rip.wrapping_add(3);
                    return true;
                }
                [0x0F, 0x01, 0xFA] => {
                    // `monitorx`: memory-monitoring hint; harmless no-op on PC.
                    ctx.Rip = ctx.Rip.wrapping_add(3);
                    return true;
                }
                [0x0F, 0x01, 0xFB] => {
                    // `mwaitx`: timed wait hint; yield timeslice.
                    std::thread::yield_now();
                    ctx.Rip = ctx.Rip.wrapping_add(3);
                    return true;
                }
                _ => {}
            }
        }

        if let Some(sweep) = match_clwb_sweep_loop(&window[..avail]) {
            execute_clwb_sweep(ctx, sweep);
            return true;
        }

        if let Some(insn_len) = decode_clwb_length(&window[..avail]) {
            // `clwb` is a cache write-back hint; PC memory is coherent.
            ctx.Rip = ctx.Rip.wrapping_add(insn_len as u64);
            return true;
        }

        // SAFETY: `FltSave.XmmRegisters` stores the thread's 16 XMM registers in Win64 CONTEXT.
        let xmms = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
        if let Some(insn_len) = emulate_sse4a_slice(&window[..avail], xmms) {
            ctx.Rip = ctx.Rip.wrapping_add(insn_len as u64);
            return true;
        }

        false
    }

    /// Recognizes the canonical compiler-emitted cache-line flush loop:
    /// `clwb [ptr]; add ptr, 0x40; cmp ptr, bound; jbe top`.
    pub(super) fn match_clwb_sweep_loop(bytes: &[u8]) -> Option<ClwbSweep> {
        if *bytes.first()? != 0x66 {
            return None;
        }
        let (rex_b, op_pos) = match *bytes.get(1)? {
            0x40 => (0u8, 2usize),
            0x41 => (1u8, 2usize),
            _ => (0u8, 1usize),
        };
        if bytes.get(op_pos..op_pos + 2)? != [0x0F, 0xAE] {
            return None;
        }
        let modrm = *bytes.get(op_pos + 2)?;
        let rm = modrm & 7;
        let mod_bits = modrm >> 6;
        let reg_ext = (modrm >> 3) & 7;
        if mod_bits != 0 || reg_ext != 6 || rm == 4 || rm == 5 {
            return None;
        }
        let ptr_reg = rm | (rex_b << 3);

        let add_pos = op_pos + 3;
        let expected_add = [0x48 | (ptr_reg >> 3), 0x83, 0xC0 | (ptr_reg & 7), 0x40];
        if bytes.get(add_pos..add_pos + 4)? != expected_add {
            return None;
        }

        let cmp_pos = add_pos + 4;
        let cmp_bytes = bytes.get(cmp_pos..cmp_pos + 3)?;
        let cmp_rex = cmp_bytes[0];
        if !(0x48..=0x4F).contains(&cmp_rex) || cmp_bytes[1] != 0x39 {
            return None;
        }
        let cmp_modrm = cmp_bytes[2];
        if (cmp_modrm >> 6) != 3 {
            return None;
        }
        let cmp_rm = (cmp_modrm & 7) | ((cmp_rex & 1) << 3);
        if cmp_rm != ptr_reg {
            return None;
        }
        let bound_reg = ((cmp_modrm >> 3) & 7) | ((cmp_rex & 4) << 1);
        if bound_reg == ptr_reg {
            return None;
        }

        let jcc_pos = cmp_pos + 3;
        let total_len = jcc_pos + 2;
        if *bytes.get(jcc_pos)? != 0x76 {
            return None;
        }
        let disp = i64::from(*bytes.get(jcc_pos + 1)? as i8);
        if disp != -(total_len as i64) {
            return None;
        }
        Some(ClwbSweep {
            ptr_reg,
            bound_reg,
            byte_len: total_len,
        })
    }

    fn execute_clwb_sweep(ctx: &mut win_dbg::CONTEXT, sweep: ClwbSweep) {
        let bound_val = *gpr_slot_mut(ctx, sweep.bound_reg);
        let ptr_slot = gpr_slot_mut(ctx, sweep.ptr_reg);
        let start_val = *ptr_slot;
        let iterations = if start_val <= bound_val {
            ((bound_val - start_val) >> 6).wrapping_add(1)
        } else {
            1
        };
        let end_val = start_val.wrapping_add(iterations.wrapping_mul(64));
        *ptr_slot = end_val;

        let new_flags = compute_cmp_eflags(end_val, bound_val);
        ctx.EFlags = (ctx.EFlags & !ARITH_FLAGS_MASK) | new_flags;
        ctx.Rip = ctx.Rip.wrapping_add(sweep.byte_len as u64);
    }

    /// Decodes the length in bytes of a standalone `clwb m8` (`66 [REX] 0F AE /6`).
    pub(super) fn decode_clwb_length(bytes: &[u8]) -> Option<usize> {
        if *bytes.first()? != 0x66 {
            return None;
        }
        let has_rex = (*bytes.get(1)? & 0xF0) == 0x40;
        let op_pos = if has_rex { 2 } else { 1 };
        if bytes.get(op_pos..op_pos + 2)? != [0x0F, 0xAE] {
            return None;
        }
        let modrm = *bytes.get(op_pos + 2)?;
        let mod_bits = modrm >> 6;
        let reg_ext = (modrm >> 3) & 7;
        let rm = modrm & 7;
        if mod_bits == 3 || reg_ext != 6 {
            return None;
        }

        let mut cursor = op_pos + 3;
        let mut sib_base = rm;
        if rm == 4 {
            let sib = *bytes.get(cursor)?;
            sib_base = sib & 7;
            cursor += 1;
        }
        let disp_bytes = match mod_bits {
            0 if rm == 5 || (rm == 4 && sib_base == 5) => 4,
            1 => 1,
            2 => 4,
            _ => 0,
        };
        let total = cursor + disp_bytes;
        (total <= bytes.len()).then_some(total)
    }

    /// Emulates register-form SSE4a `extrq` (`66 0F 78/79`) and `insertq` (`F2 0F 78/79`).
    pub(super) fn emulate_sse4a_slice(
        bytes: &[u8],
        xmms: &mut [win_dbg::M128A; 16],
    ) -> Option<usize> {
        let prefix = *bytes.first()?;
        if prefix != 0x66 && prefix != 0xF2 {
            return None;
        }
        let b1 = *bytes.get(1)?;
        let (rex, op_pos) = if (b1 & 0xF0) == 0x40 {
            (b1, 2usize)
        } else {
            (0u8, 1usize)
        };
        if *bytes.get(op_pos)? != 0x0F {
            return None;
        }
        let opcode = *bytes.get(op_pos + 1)?;
        let is_imm = match opcode {
            0x78 => true,
            0x79 => false,
            _ => return None,
        };
        let modrm = *bytes.get(op_pos + 2)?;
        if (modrm >> 6) != 3 {
            return None;
        }

        let dst_idx = usize::from(((modrm >> 3) & 7) | ((rex & 4) << 1));
        let src_idx = usize::from((modrm & 7) | ((rex & 1) << 3));

        let ((raw_len, raw_idx), total_len) = if is_imm {
            (
                (*bytes.get(op_pos + 3)?, *bytes.get(op_pos + 4)?),
                op_pos + 5,
            )
        } else {
            let ctrl = if prefix == 0x66 {
                xmms[src_idx].Low
            } else {
                xmms[src_idx].High as u64
            };
            ((ctrl as u8, (ctrl >> 8) as u8), op_pos + 3)
        };

        let width_bits = match u32::from(raw_len & 63) {
            0 => 64u32,
            w => w,
        };
        let shift_bits = u32::from(raw_idx & 63);
        let bit_mask = if width_bits == 64 {
            u64::MAX
        } else {
            (1u64 << width_bits) - 1
        };

        if prefix == 0x66 {
            if is_imm && ((modrm >> 3) & 7) != 0 {
                return None;
            }
            let target = if is_imm { src_idx } else { dst_idx };
            xmms[target].Low = (xmms[target].Low >> shift_bits) & bit_mask;
        } else {
            let inserted = (xmms[src_idx].Low & bit_mask) << shift_bits;
            let cleared = xmms[dst_idx].Low & !(bit_mask << shift_bits);
            xmms[dst_idx].Low = cleared | inserted;
        }
        Some(total_len)
    }

    pub(super) fn compute_cmp_eflags(lhs: u64, rhs: u64) -> u32 {
        let diff = lhs.wrapping_sub(rhs);
        let cf = u32::from(lhs < rhs);
        let pf = u32::from((diff as u8).count_ones().is_multiple_of(2)) << 2;
        let af = ((((lhs ^ rhs ^ diff) >> 4) & 1) as u32) << 4;
        let zf = u32::from(diff == 0) << 6;
        let sf = ((diff >> 63) as u32) << 7;
        let of = ((((lhs ^ rhs) & (lhs ^ diff)) >> 63) as u32) << 11;
        cf | pf | af | zf | sf | of
    }

    fn gpr_slot_mut(ctx: &mut win_dbg::CONTEXT, reg_num: u8) -> &mut u64 {
        let byte_off = CONTEXT_GPR_OFFSETS[usize::from(reg_num & 0x0F)];
        let base_ptr = std::ptr::from_mut(ctx).cast::<u8>();
        // SAFETY: `CONTEXT_GPR_OFFSETS` contains compile-time `offset_of!` offsets
        // of `u64` fields inside `win_dbg::CONTEXT`.
        unsafe { &mut *base_ptr.add(byte_off).cast::<u64>() }
    }
}

/// Streams a structured crash report line by line to stderr, optionally
/// persisting the complete report plus recent title output to the crash log.
unsafe fn emit_exception_report(
    label: &str,
    info: *const win_dbg::EXCEPTION_POINTERS,
    persist: bool,
) {
    // SAFETY: caller guarantees valid Windows exception pointers.
    let (record, ctx) = unsafe { (&*(*info).ExceptionRecord, &*(*info).ContextRecord) };
    let exc_code = record.ExceptionCode;
    let fault_va = record.ExceptionAddress as usize;
    let params = &record.ExceptionInformation;

    let extra_detail = if exc_code == win_base::EXCEPTION_ACCESS_VIOLATION {
        let access_kind = match params[0] {
            0 => "read",
            1 => "write",
            _ => "execute",
        };
        let target_va = params[1];
        format!(
            " ({access_kind} {target_va:#x}: {})",
            describe_vm_region(target_va)
        )
    } else if exc_code == MSVC_CPP_THROW_CODE
        && record.NumberParameters >= 4
        && params[0] == MSVC_CPP_MAGIC
    {
        // SAFETY: live MSVC C++ throw exception parameters.
        format!(" (C++ {} thrown)", unsafe { decode_msvc_throw(params) })
    } else if exc_code == win_base::EXCEPTION_ILLEGAL_INSTRUCTION
        || exc_code == win_base::EXCEPTION_PRIV_INSTRUCTION
    {
        // SAFETY: the CPU fetched the faulting instruction at `fault_va`.
        format!(" (code {})", unsafe { format_instruction_window(fault_va) })
    } else {
        String::new()
    };

    let mut transcript = String::new();
    let mut emit = |msg: String| {
        eprintln!("{msg}");
        transcript.push_str(&msg);
        transcript.push('\n');
    };

    emit(format!(
        "pegasus: {label} {:#010x} at {}{extra_detail}",
        exc_code as u32,
        locate(fault_va)
    ));
    emit(format!("  thread: {}", current_thread_identity()));

    let mut ctx_buf = [0u8; pegasus_core::crash_context::MAX_LEN];
    if let Some(ctx_str) = pegasus_core::crash_context::current(&mut ctx_buf) {
        emit(format!("  context: {ctx_str}"));
    }

    emit(format!(
        "  rax {:#x} rbx {:#x} rcx {:#x} rdx {:#x} rsi {:#x} rdi {:#x} rsp {:#x} rbp {:#x}",
        ctx.Rax, ctx.Rbx, ctx.Rcx, ctx.Rdx, ctx.Rsi, ctx.Rdi, ctx.Rsp, ctx.Rbp
    ));
    emit(format!(
        "  r8 {:#x} r9 {:#x} r10 {:#x} r11 {:#x} r12 {:#x} r13 {:#x} r14 {:#x} r15 {:#x}",
        ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15
    ));

    for (frame_idx, rip) in unwind(*ctx).into_iter().enumerate() {
        emit(format!("  #{frame_idx:<2} {}", locate(rip as usize)));
    }

    // On `int3` assertion traps, capture the title's static TLS region (+0x180..+0x1c8).
    if exc_code as u32 == BREAKPOINT_CODE_U32 {
        emit_breakpoint_tls_snapshot(&mut emit);
    }

    if persist {
        let title_tail = snapshot_title_output();
        eprint!("{title_tail}");
        transcript.push_str(&title_tail);
        persist_crash_record(&transcript);
    }
}

fn emit_breakpoint_tls_snapshot(emit: &mut dyn FnMut(String)) {
    let Some(slot) = crate::tls::active_tls_slot() else {
        return;
    };
    let tls_array: usize;
    // SAFETY: reads TEB+0x58 static TLS pointer array on the current thread.
    unsafe {
        std::arch::asm!(
            "mov {out_arr}, gs:[0x58]",
            out_arr = out(reg) tls_array,
            options(nostack, readonly, preserves_flags)
        );
    }
    if tls_array == 0 {
        return;
    }
    // SAFETY: reads the title's TLS block pointer at `tls_array[slot]`.
    let tls_block = unsafe { ((tls_array + (slot as usize) * 8) as *const usize).read() };
    if tls_block == 0 {
        return;
    }
    let mut words = Vec::with_capacity(10);
    for off in (0x180usize..0x1D0usize).step_by(8) {
        // SAFETY: reads live static TLS block words of the faulting thread.
        let val = unsafe { ((tls_block + off) as *const u64).read() };
        words.push(format!("{val:#x}"));
    }
    emit(format!(
        "  title TLS block {tls_block:#x} [+0x180..+0x1c8]: {}",
        words.join(" ")
    ));
    #[cfg(feature = "diagnostics")]
    emit(crate::tls_guard::at_assertion(tls_block));
}

/// Reads up to 15 instruction bytes starting at `va`, stopping at the end of `va`'s 4 KiB page.
///
/// # Safety
/// The page containing `va` must be readable.
unsafe fn format_instruction_window(va: usize) -> String {
    let count = (PAGE_BYTES - (va & (PAGE_BYTES - 1))).min(MAX_X86_INSN_BYTES);
    // SAFETY: `count` stays strictly within `va`'s readable 4 KiB page.
    let slice = unsafe { std::slice::from_raw_parts(va as *const u8, count) };
    let mut out = String::with_capacity(count * 3);
    for (idx, byte) in slice.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Extracts the MSVC C++ RTTI type name (and integer value or `std::exception::what()`
/// string when recognizable) from an `0xE06D7363` throw record.
///
/// # Safety
/// `params` must be the 4+ exception parameters of a live MSVC C++ exception.
unsafe fn decode_msvc_throw(params: &[usize]) -> String {
    let obj_va = params[1];
    let throw_info_va = params[2];
    let img_base = params[3];
    // SAFETY: traverses MSVC `ThrowInfo` -> `CatchableTypeArray` -> `CatchableType` -> `TypeDescriptor`.
    unsafe {
        let read_rva = |addr: usize| (addr as *const u32).read_unaligned() as usize;
        let catchable_array = img_base + read_rva(throw_info_va + 12);
        let type_count = read_rva(catchable_array);
        let type_name = |idx: usize| -> String {
            let catchable = img_base + read_rva(catchable_array + 4 + idx * 4);
            let type_desc = img_base + read_rva(catchable + 4);
            CStr::from_ptr((type_desc + 16) as *const c_char)
                .to_string_lossy()
                .into_owned()
        };

        let primary = type_name(0);
        let suffix = match primary.as_str() {
            ".H" | ".I" | ".J" | ".K" if obj_va != 0 => {
                format!(" = {:#010x}", (obj_va as *const u32).read_unaligned())
            }
            _ if (0..type_count).any(|idx| type_name(idx) == ".?AVexception@std@@") => {
                let msg_ptr = (obj_va as *const *const c_char).add(1).read();
                if msg_ptr.is_null() {
                    String::new()
                } else {
                    format!(": {}", CStr::from_ptr(msg_ptr).to_string_lossy())
                }
            }
            _ => String::new(),
        };
        format!("{primary}{suffix}")
    }
}

/// Unwinds the current thread's call stack starting from `ctx`.
pub(crate) fn unwind(ctx: win_dbg::CONTEXT) -> Vec<u64> {
    let (mut stack_lo, mut stack_hi) = (0usize, 0usize);
    // SAFETY: writes stack bounds for the calling thread.
    unsafe { win_thr::GetCurrentThreadStackLimits(&mut stack_lo, &mut stack_hi) };
    let mut frames = Vec::with_capacity(MAX_FRAMES);
    unwind_into(ctx, stack_lo, stack_hi, &mut frames);
    frames
}

/// Unwinds up to [`MAX_FRAMES`] return addresses from `context` bounded by stack
/// range `[low, high)` into `frames` without allocating if `frames` has capacity.
pub(crate) fn unwind_into(
    context: win_dbg::CONTEXT,
    low: usize,
    high: usize,
    frames: &mut Vec<u64>,
) {
    let mut aligned = Aligned16(context);
    let state = &mut aligned.0;
    frames.push(state.Rip);

    while frames.len() < MAX_FRAMES {
        let rsp = state.Rsp as usize;
        if rsp < low || rsp.checked_add(8).is_none_or(|end| end > high) {
            break;
        }
        let mut image_base = 0u64;
        // SAFETY: queries runtime `.pdata` unwind table for `state.Rip`.
        let fn_entry =
            unsafe { win_dbg::RtlLookupFunctionEntry(state.Rip, &mut image_base, null_mut()) };
        if fn_entry.is_null() {
            // Leaf function or generated stub without `.pdata`: pop return address directly.
            // SAFETY: `[rsp, rsp + 8)` verified inside thread stack `[low, high)`.
            state.Rip = unsafe { (rsp as *const u64).read() };
            state.Rsp = state.Rsp.wrapping_add(8);
        } else {
            let mut handler_data = null_mut::<c_void>();
            let mut establisher_frame = 0u64;
            // SAFETY: `fn_entry` belongs to `image_base` and `state` is 16-byte aligned.
            unsafe {
                win_dbg::RtlVirtualUnwind(
                    win_dbg::UNW_FLAG_NHANDLER,
                    image_base,
                    state.Rip,
                    fn_entry,
                    state,
                    &mut handler_data,
                    &mut establisher_frame,
                    null_mut(),
                );
            }
        }
        if state.Rip == 0 {
            break;
        }
        frames.push(state.Rip);
    }
}

/// Formats `address` as `module.dll+0xRVA`, or a bare hex address if unmapped.
pub fn locate(address: usize) -> String {
    resolve_module_offset(address).unwrap_or_else(|| format!("{address:#x}"))
}

fn resolve_module_offset(address: usize) -> Option<String> {
    let mut handle: win_base::HMODULE = null_mut();
    let flags = win_lib::GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
        | win_lib::GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    // SAFETY: queries owning module without modifying its reference count.
    let ok = unsafe { win_lib::GetModuleHandleExW(flags, address as *const u16, &mut handle) };
    if ok == 0 {
        return None;
    }
    let mut wide_buf = [0u16; 260];
    // SAFETY: `handle` is a valid loaded module; buffer length matches array capacity.
    let written = unsafe {
        win_lib::GetModuleFileNameW(handle, wide_buf.as_mut_ptr(), wide_buf.len() as u32)
    };
    let full_path = String::from_utf16_lossy(&wide_buf[..written as usize]);
    let basename = full_path.rsplit('\\').next().unwrap_or(&full_path);
    let rva = address.saturating_sub(handle as usize);
    Some(format!("{basename}+{rva:#x}"))
}

/// Describes the virtual memory state and protection at `address` for access-violation diagnostics.
fn describe_vm_region(address: usize) -> String {
    // SAFETY: zero-initialized `MEMORY_BASIC_INFORMATION` is valid for `VirtualQuery`.
    let mut mbi: win_mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: queries VM page metadata without dereferencing `address`.
    let queried =
        unsafe { win_mem::VirtualQuery(address as *const c_void, &mut mbi, size_of_val(&mbi)) };
    if queried == 0 {
        return "outside the address space".to_owned();
    }
    if mbi.State == win_mem::MEM_FREE {
        return "nothing mapped there".to_owned();
    }
    if mbi.State == win_mem::MEM_RESERVE {
        return "reserved, never committed".to_owned();
    }
    if (mbi.Protect & win_mem::PAGE_GUARD) != 0 {
        return "a guard page".to_owned();
    }

    let prot_label = match mbi.Protect & 0xFF {
        win_mem::PAGE_NOACCESS => "no access".to_owned(),
        win_mem::PAGE_READONLY => "read-only".to_owned(),
        win_mem::PAGE_READWRITE => "read-write".to_owned(),
        win_mem::PAGE_WRITECOPY => "copy-on-write".to_owned(),
        win_mem::PAGE_EXECUTE => "execute-only".to_owned(),
        win_mem::PAGE_EXECUTE_READ => "read-execute".to_owned(),
        win_mem::PAGE_EXECUTE_READWRITE => "read-write-execute".to_owned(),
        win_mem::PAGE_EXECUTE_WRITECOPY => "copy-on-write, executable".to_owned(),
        _ => format!("protection {:#x}", mbi.Protect),
    };

    if mbi.Type == win_mem::MEM_IMAGE
        && let Some(mod_loc) = resolve_module_offset(address)
    {
        return format!("{prot_label}, in {mod_loc}");
    }
    prot_label
}

#[cfg(test)]
mod crash_unit_tests {
    use std::io::Write;

    use super::{
        Aligned16, RecentTitleLog, amd_fallback, describe_vm_region, format_crash_record, locate,
        win_base, win_dbg,
    };

    #[repr(align(32))]
    struct AlignedCode([u8; 32]);

    #[test]
    fn clwb_sweep_wraps_cleanly_at_u64_max_boundary() {
        let mut code = AlignedCode([0u8; 32]);
        // `clwb [rax]; add rax, 0x40; cmp rax, rdx; jbe -13`
        let seq = [
            0x66u8, 0x0F, 0xAE, 0x30, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x76, 0xF3,
        ];
        code.0[..seq.len()].copy_from_slice(&seq);

        let mut rec: win_dbg::EXCEPTION_RECORD = unsafe { std::mem::zeroed() };
        rec.ExceptionCode = win_base::EXCEPTION_ILLEGAL_INSTRUCTION;

        let mut ctx = Aligned16(unsafe { std::mem::zeroed() });
        ctx.0.Rip = code.0.as_ptr() as u64;
        ctx.0.Rax = 0;
        ctx.0.Rdx = u64::MAX - 63;

        let mut ptrs = win_dbg::EXCEPTION_POINTERS {
            ExceptionRecord: &mut rec,
            ContextRecord: &mut ctx.0,
        };

        assert!(unsafe { amd_fallback::try_emulate(&mut ptrs) });
        assert_eq!(ctx.0.Rip, code.0.as_ptr() as u64 + seq.len() as u64);
        assert_eq!(ctx.0.Rax, 0);
    }

    #[test]
    fn clwb_decoder_handles_addressing_modes_and_rejects_invalid() {
        assert_eq!(
            amd_fallback::decode_clwb_length(&[0x66, 0x0F, 0xAE, 0x30]),
            Some(4)
        );
        assert_eq!(
            amd_fallback::decode_clwb_length(&[0x66, 0x41, 0x0F, 0xAE, 0x74, 0x24, 0x10]),
            Some(7)
        );
        assert_eq!(
            amd_fallback::decode_clwb_length(&[0x66, 0x0F, 0xAE, 0x35, 0, 0x10, 0, 0]),
            Some(8)
        );
        // Reject mod == 3 (register) and reg != 6 (clflush /7).
        assert!(amd_fallback::decode_clwb_length(&[0x66, 0x0F, 0xAE, 0xF0]).is_none());
        assert!(amd_fallback::decode_clwb_length(&[0x66, 0x0F, 0xAE, 0x38]).is_none());
    }

    #[test]
    fn sse4a_extrq_and_insertq_immediate_forms() {
        let mut xmms = [win_dbg::M128A { Low: 0, High: 0 }; 16];
        xmms[1].Low = 0x1122_3344_5566_7788;
        let len =
            amd_fallback::emulate_sse4a_slice(&[0x66, 0x0F, 0x78, 0xC1, 0x10, 0x08], &mut xmms)
                .expect("extrq imm decoded");
        assert_eq!(len, 6);
        assert_eq!(xmms[1].Low, 0x6677);

        xmms[2].Low = 0xFFFF_0000_FFFF_0000;
        xmms[3].Low = 0x0000_0000_0000_00AB;
        let len2 =
            amd_fallback::emulate_sse4a_slice(&[0xF2, 0x0F, 0x78, 0xD3, 0x08, 0x08], &mut xmms)
                .expect("insertq imm decoded");
        assert_eq!(len2, 6);
        assert_eq!(xmms[2].Low, 0xFFFF_0000_FFFF_AB00);
    }

    #[test]
    fn cmp_flags_ring_buffer_and_address_lookup() {
        assert_eq!(
            amd_fallback::compute_cmp_eflags(42, 42) & 0x08D5,
            (1 << 6) | (1 << 2)
        );
        let under = amd_fallback::compute_cmp_eflags(0, 1);
        assert_ne!(under & (1 << 0), 0);
        assert_ne!(under & (1 << 7), 0);

        let mut ring = RecentTitleLog::with_capacity(2);
        ring.record("");
        ring.record("first");
        ring.record("second");
        ring.record("third");
        assert_eq!(
            ring.format_lines(),
            "  title said: second\n  title said: third\n"
        );

        let fn_loc = locate(locate as *const () as usize);
        assert!(fn_loc.contains('+'), "expected module+rva, got {fn_loc}");

        let stack_var = 0u64;
        let desc = describe_vm_region(&raw const stack_var as usize);
        assert_eq!(desc, "read-write");
    }

    #[test]
    fn crash_record_is_formatted_as_single_atomic_payload() {
        let formatted = format_crash_record(1_700_000_000, 4242, "line1\nline2");
        assert_eq!(
            formatted,
            "unix time 1700000000, process 4242\nline1\nline2\n"
        );

        let path = std::env::temp_dir().join(format!(
            "pegasus-atomic-crash-log-{}.log",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        std::thread::scope(|s| {
            for tid in 0..4u32 {
                let p = path.clone();
                s.spawn(move || {
                    for iter in 0..8u32 {
                        let rec = format_crash_record(
                            100 + u64::from(iter),
                            tid,
                            &format!("worker-{tid}-iter-{iter}"),
                        );
                        let mut f = std::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(&p)
                            .unwrap();
                        f.write_all(rec.as_bytes()).unwrap();
                    }
                });
            }
        });
        let content = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 4 * 8 * 2);
        for pair in lines.chunks_exact(2) {
            assert!(
                pair[0].starts_with("unix time "),
                "interleaved header: {:?}",
                pair
            );
            assert!(
                pair[1].starts_with("worker-"),
                "interleaved body: {:?}",
                pair
            );
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn first_chance_fatal_includes_heap_fastfail_and_abort_codes() {
        assert!(super::is_first_chance_fatal(
            win_base::EXCEPTION_ACCESS_VIOLATION
        ));
        assert!(super::is_first_chance_fatal(
            super::STATUS_HEAP_CORRUPTION_I32
        ));
        assert!(super::is_first_chance_fatal(
            super::STATUS_STACK_BUFFER_OVERRUN_I32
        ));
        assert!(super::is_first_chance_fatal(
            super::STATUS_FATAL_APP_EXIT_I32
        ));
        assert!(!super::is_first_chance_fatal(0));
    }

    #[test]
    fn crash_writer_creates_parent_dirs_and_formats_thread_identity() {
        let base =
            std::env::temp_dir().join(format!("pegasus-dual-crash-log-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let target = base.join("logs").join("crashes.log");
        let rec = format_crash_record(1_750_000_000, 99, "amdxc64.dll+0x42");
        super::write_record_to_path(&target, &rec);
        let body = std::fs::read_to_string(&target).unwrap();
        assert!(body.contains("unix time 1750000000, process 99"));
        assert!(body.contains("amdxc64.dll+0x42"));
        let tid_str = super::current_thread_identity();
        assert!(
            tid_str.contains("tid="),
            "unexpected thread identity: {tid_str}"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn concurrent_eight_thread_crash_log_writes_never_interleave_bytes() {
        let path = std::env::temp_dir().join(format!(
            "pegasus-concurrent-8t-crash-log-{}.log",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        let padding = "x".repeat(2048);
        std::thread::scope(|scope| {
            for worker in 0..8u32 {
                let p = path.clone();
                let pad = padding.as_str();
                scope.spawn(move || {
                    for iter in 0..12u32 {
                        let body = format!(
                            "host command list failed to reset (0x887A0006) worker={worker} iter={iter}\n  payload={pad}"
                        );
                        let record = format_crash_record(1_797_779_586 + u64::from(iter), 3660, &body);
                        super::write_record_to_path(&p, &record);
                    }
                });
            }
        });
        let content = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 8 * 12 * 3);
        for record_lines in lines.chunks_exact(3) {
            assert!(
                record_lines[0].starts_with("unix time 1797779")
                    && record_lines[0].ends_with(", process 3660"),
                "interleaved header line: {:?}",
                record_lines[0]
            );
            assert!(
                record_lines[1]
                    .starts_with("host command list failed to reset (0x887A0006) worker="),
                "interleaved diagnostic line: {:?}",
                record_lines[1]
            );
            assert_eq!(
                record_lines[2].len(),
                "  payload=".len() + 2048,
                "interleaved payload line length"
            );
        }
        let _ = std::fs::remove_file(&path);
    }
}
