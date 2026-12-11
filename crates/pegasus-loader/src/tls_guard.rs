//! Hardware debug-register (`DR0..DR2`) write-watch diagnostics for the title's
//! static TLS block (`diagnostics` feature only).
//!
//! Arms per-thread 8-byte data write breakpoints on offsets `+0x188`, `+0x198`,
//! and `+0x1A8` of the mapped title's TLS block to catch bogus non-pointer small
//! values (`1..0x10000`) written into per-thread list headers.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows_sys::Win32::Foundation as win_base;
use windows_sys::Win32::System::{Diagnostics::Debug as win_dbg, Threading as win_thr};

use crate::crash as crash_util;

/// Offsets inside the title's static TLS block watched via DR0, DR1, and DR2.
const WATCHED_OFFSETS: [usize; 3] = [0x188, 0x198, 0x1A8];
/// Non-zero values below 64 KiB cannot be valid user-mode heap pointers on Win64.
const BOGUS_PTR_CEILING: u64 = 0x1_0000;
const MAX_SMALL_LOGS: u32 = 16;

// DR7 layout for DR0..DR2: L0/L1/L2 local enable + RW=01 (write) + LEN=10 (8 bytes).
const DR7_WATCH_BITS: u64 = 0b01_0101 | (0x999u64 << 16);
const DR7_CONTROL_MASK: u64 = 0b11_1111 | (0xFFFu64 << 16);
const DR6_SINGLE_STEP_BIT: u64 = 1u64 << 14;
const CONTEXT_DEBUG_FLAG: u32 = 0x10;

const VEH_CONTINUE_SEARCH: i32 = 0;
const VEH_CONTINUE_EXEC: i32 = -1;

// Bit layout stored inside a single process-wide Win32 TLS slot per thread:
// bits 0..2  = WatchPhase
// bit  3     = observed_small_write flag
// bits 4..23 / 24..43 / 44..63 = 20-bit per-slot hit counters
const PHASE_MASK: usize = 0b111;
const PHASE_UNARMED: usize = 0;
const PHASE_SELFTEST: usize = 1;
const PHASE_ACTIVE: usize = 2;
const PHASE_REG_REJECTED: usize = 3;
const PHASE_TRAP_MISSED: usize = 4;
const FLAG_SMALL_OBSERVED: usize = 1 << 3;
const COUNTER_SHIFTS: [u32; 3] = [4, 24, 44];
const COUNTER_CAP: usize = 0xF_FFFF;

static TLS_STATE_SLOT: OnceLock<u32> = OnceLock::new();

static STAT_ARMED: AtomicU32 = AtomicU32::new(0);
static STAT_REG_REJECTED: AtomicU32 = AtomicU32::new(0);
static STAT_TRAP_MISSED: AtomicU32 = AtomicU32::new(0);
static STAT_TOTAL_HITS: AtomicU64 = AtomicU64::new(0);
static STAT_SMALL_HITS: AtomicU64 = AtomicU64::new(0);
static STAT_LOGGED_SMALL: AtomicU32 = AtomicU32::new(0);

type ThreadStat = u32;
type HitCounter = u64;

/// Process-wide counters exported by the TLS hardware write watch.
#[derive(Clone, Copy, Debug)]
pub struct TlsWatchSnapshot {
    pub threads_armed: ThreadStat,
    pub threads_not_set: ThreadStat,
    pub threads_not_firing: ThreadStat,
    pub hits: HitCounter,
    pub small_hits: HitCounter,
}

/// Snapshots current process-wide TLS write-watch diagnostics.
pub fn snapshot_counts() -> TlsWatchSnapshot {
    TlsWatchSnapshot {
        threads_armed: STAT_ARMED.load(Ordering::Relaxed),
        threads_not_set: STAT_REG_REJECTED.load(Ordering::Relaxed),
        threads_not_firing: STAT_TRAP_MISSED.load(Ordering::Relaxed),
        hits: STAT_TOTAL_HITS.load(Ordering::Relaxed),
        small_hits: STAT_SMALL_HITS.load(Ordering::Relaxed),
    }
}

/// Allocates a dedicated Win32 TLS slot and registers the first-chance VEH handler.
pub(crate) fn install_guard() {
    // SAFETY: allocates a dynamic Win32 TLS index for this process.
    let idx = unsafe { win_thr::TlsAlloc() };
    if idx == win_thr::TLS_OUT_OF_INDEXES {
        tracing::debug!("tls-watch: no dynamic TLS slot available; watch disabled");
        return;
    }
    if TLS_STATE_SLOT.set(idx).is_ok() {
        // SAFETY: VEH inspects only hardware single-step traps matching our DR0..DR2 watches.
        unsafe { win_dbg::AddVectoredExceptionHandler(1, Some(watch_veh)) };
    }
}

fn load_thread_word(slot: u32) -> usize {
    // SAFETY: preserves thread-local Win32 LastError across TLS read.
    unsafe {
        let saved_err = win_base::GetLastError();
        let val = win_thr::TlsGetValue(slot).addr();
        win_base::SetLastError(saved_err);
        val
    }
}

fn store_thread_word(slot: u32, val: usize) {
    // SAFETY: preserves thread-local Win32 LastError across TLS write.
    unsafe {
        let saved_err = win_base::GetLastError();
        win_thr::TlsSetValue(slot, std::ptr::without_provenance(val));
        win_base::SetLastError(saved_err);
    }
}

fn slot_hits(packed: usize, reg_idx: usize) -> usize {
    (packed >> COUNTER_SHIFTS[reg_idx]) & COUNTER_CAP
}

fn inc_slot_hits(packed: usize, reg_idx: usize) -> usize {
    if slot_hits(packed, reg_idx) >= COUNTER_CAP {
        packed
    } else {
        packed + (1usize << COUNTER_SHIFTS[reg_idx])
    }
}

fn current_title_tls_block() -> Option<usize> {
    let tls_idx = crate::tls::active_tls_slot()? as usize;
    let tls_array: usize;
    // SAFETY: reads TEB+0x58 (ThreadLocalStoragePointer) for the current thread.
    unsafe {
        std::arch::asm!(
            "mov {out}, gs:[0x58]",
            out = out(reg) tls_array,
            options(nostack, readonly, preserves_flags)
        );
    }
    if tls_array == 0 {
        return None;
    }
    // SAFETY: reads the title's static TLS block pointer from the OS TLS array.
    let blk = unsafe { ((tls_array + tls_idx * 8) as *const usize).read() };
    if blk != 0 { Some(blk) } else { None }
}

fn capture_debug_ctx() -> Option<crash_util::Aligned16> {
    // SAFETY: queries debug registers of the calling thread into a 16-byte aligned CONTEXT.
    unsafe {
        let mut ctx = crash_util::Aligned16(std::mem::zeroed());
        ctx.0.ContextFlags = win_dbg::CONTEXT_DEBUG_REGISTERS_AMD64;
        if win_dbg::GetThreadContext(win_thr::GetCurrentThread(), &mut ctx.0) != 0 {
            Some(ctx)
        } else {
            None
        }
    }
}

/// Arms DR0..DR2 on the calling thread for the three watched TLS words and
/// self-verifies via readback and volatile identity writes.
pub(crate) fn arm_current_thread() {
    let Some(&slot) = TLS_STATE_SLOT.get() else {
        return;
    };
    let Some(blk) = current_title_tls_block() else {
        return;
    };
    let addrs = WATCHED_OFFSETS.map(|off| (blk + off) as u64);

    let applied = blk % 8 == 0
        && capture_debug_ctx().is_some_and(|mut ctx| {
            let inner = &mut ctx.0;
            inner.ContextFlags = win_dbg::CONTEXT_DEBUG_REGISTERS_AMD64;
            inner.Dr0 = addrs[0];
            inner.Dr1 = addrs[1];
            inner.Dr2 = addrs[2];
            inner.Dr6 = 0;
            inner.Dr7 = (inner.Dr7 & !DR7_CONTROL_MASK) | DR7_WATCH_BITS;
            // SAFETY: modifies only debug registers of the calling thread.
            unsafe { win_dbg::SetThreadContext(win_thr::GetCurrentThread(), inner) != 0 }
        })
        && capture_debug_ctx().is_some_and(|verify| {
            let inner = &verify.0;
            [inner.Dr0, inner.Dr1, inner.Dr2] == addrs
                && (inner.Dr7 & DR7_CONTROL_MASK) == DR7_WATCH_BITS
        });

    // SAFETY: plain OS query for calling thread ID.
    let tid = unsafe { win_thr::GetCurrentThreadId() };
    if !applied {
        store_thread_word(slot, PHASE_REG_REJECTED);
        if STAT_REG_REJECTED.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::debug!(
                tid,
                "tls-watch: DR0..DR2 readback mismatch; thread unwatched"
            );
        }
        return;
    }

    store_thread_word(slot, PHASE_SELFTEST);
    for va in addrs {
        let ptr = va as *mut u64;
        // SAFETY: writes back the existing value of this thread's own TLS word to verify traps fire.
        unsafe { ptr.write_volatile(ptr.read_volatile()) };
    }

    let post_test = load_thread_word(slot);
    if (0..WATCHED_OFFSETS.len()).all(|idx| slot_hits(post_test, idx) == 1) {
        store_thread_word(slot, PHASE_ACTIVE);
        if STAT_ARMED.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::debug!(
                tid,
                block = format_args!("{blk:#x}"),
                "tls-watch: first thread armed"
            );
        }
    } else {
        store_thread_word(slot, PHASE_TRAP_MISSED);
        if STAT_TRAP_MISSED.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::debug!(
                tid,
                "tls-watch: DR0..DR2 set but self-test writes did not trap"
            );
        }
    }
}

unsafe extern "system" fn watch_veh(info: *mut win_dbg::EXCEPTION_POINTERS) -> i32 {
    // SAFETY: Windows passes valid non-null exception pointers to VEH callbacks.
    let (rec, ctx) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    if rec.ExceptionCode != win_base::EXCEPTION_SINGLE_STEP {
        return VEH_CONTINUE_SEARCH;
    }
    let Some(&slot) = TLS_STATE_SLOT.get() else {
        return VEH_CONTINUE_SEARCH;
    };
    let mut word = load_thread_word(slot);
    let phase = word & PHASE_MASK;
    if phase == PHASE_UNARMED || phase == PHASE_REG_REJECTED {
        return VEH_CONTINUE_SEARCH;
    }
    let Some(blk) = current_title_tls_block() else {
        return VEH_CONTINUE_SEARCH;
    };

    if (ctx.ContextFlags & CONTEXT_DEBUG_FLAG) == 0 {
        let Some(regs) = capture_debug_ctx() else {
            return VEH_CONTINUE_SEARCH;
        };
        ctx.Dr0 = regs.0.Dr0;
        ctx.Dr1 = regs.0.Dr1;
        ctx.Dr2 = regs.0.Dr2;
        ctx.Dr3 = regs.0.Dr3;
        ctx.Dr6 = regs.0.Dr6;
        ctx.Dr7 = regs.0.Dr7;
        ctx.ContextFlags |= win_dbg::CONTEXT_DEBUG_REGISTERS_AMD64;
    }

    let dr_addrs = [ctx.Dr0, ctx.Dr1, ctx.Dr2];
    let mut matched_bits = 0u64;
    for (idx, off) in WATCHED_OFFSETS.into_iter().enumerate() {
        let bit = 1u64 << idx;
        if (ctx.Dr6 & bit) == 0 || dr_addrs[idx] != (blk + off) as u64 {
            continue;
        }
        matched_bits |= bit;
        word = inc_slot_hits(word, idx);
        if phase == PHASE_SELFTEST {
            continue;
        }
        STAT_TOTAL_HITS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: reads the watched 8-byte slot in the calling thread's live TLS block.
        let written_val = unsafe { ((blk + off) as *const u64).read_volatile() };
        if written_val != 0 && written_val < BOGUS_PTR_CEILING {
            word |= FLAG_SMALL_OBSERVED;
            STAT_SMALL_HITS.fetch_add(1, Ordering::Relaxed);
            if STAT_LOGGED_SMALL.fetch_add(1, Ordering::Relaxed) < MAX_SMALL_LOGS {
                report_small_write(off, written_val, ctx);
            }
        }
    }

    if matched_bits == 0 {
        return VEH_CONTINUE_SEARCH;
    }
    store_thread_word(slot, word);
    ctx.Dr6 &= !matched_bits;
    if (ctx.Dr6 & DR6_SINGLE_STEP_BIT) != 0 {
        return VEH_CONTINUE_SEARCH;
    }
    VEH_CONTINUE_EXEC
}

fn report_small_write(offset: usize, val: u64, ctx: &win_dbg::CONTEXT) {
    // SAFETY: plain OS query for calling thread ID.
    let tid = unsafe { win_thr::GetCurrentThreadId() };
    let frames = crash_util::unwind(*ctx);
    // Frame 0 is the faulting instruction itself; the callers follow it.
    let return_ips = frames.get(1..).unwrap_or_default();
    let callers: Vec<String> = return_ips
        .iter()
        .map(|&ip| crash_util::locate(ip as usize))
        .collect();
    tracing::warn!(
        tid,
        offset = format_args!("+{offset:#x}"),
        value = format_args!("{val:#x}"),
        after_ip = %crash_util::locate(ctx.Rip as usize),
        stack = %callers.join(" "),
        "tls-watch: small non-pointer written to watched TLS word"
    );
}

/// Formats a crash-report summary of this thread's TLS watch state at an assertion.
pub(crate) fn at_assertion(blk: usize) -> String {
    let Some(&slot) = TLS_STATE_SLOT.get() else {
        return "  tls-watch: not installed".to_owned();
    };
    let word = load_thread_word(slot);
    let status = match word & PHASE_MASK {
        PHASE_UNARMED => "unarmed",
        PHASE_SELFTEST => "self-test in progress",
        PHASE_ACTIVE => "armed",
        PHASE_REG_REJECTED => "DR readback rejected",
        _ => "DR set but traps did not fire",
    };
    let per_slot: Vec<String> = WATCHED_OFFSETS
        .iter()
        .enumerate()
        .map(|(idx, off)| format!("+{off:#x}={}", slot_hits(word, idx)))
        .collect();
    let saw_small = (word & FLAG_SMALL_OBSERVED) != 0;
    let mut summary = format!(
        "  tls-watch: {status}; thread hits [{}]; small-write seen={saw_small}",
        per_slot.join(", ")
    );
    let current_small = WATCHED_OFFSETS.iter().any(|&off| {
        // SAFETY: reads the calling thread's live TLS block.
        let val = unsafe { ((blk + off) as *const u64).read_volatile() };
        val != 0 && val < BOGUS_PTR_CEILING
    });
    if current_small && !saw_small {
        summary.push_str(
            " (small value present without local trap: cross-thread, kernel, or pre-arm write)",
        );
    }
    let totals = snapshot_counts();
    summary.push_str(&format!(
        "; process totals: armed={} rejected={} misfired={} hits={} small={}",
        totals.threads_armed,
        totals.threads_not_set,
        totals.threads_not_firing,
        totals.hits,
        totals.small_hits
    ));
    summary
}
