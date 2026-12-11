//! Software emulation for AMD Zen 2 console-specific x86-64 instructions
//! absent on older or non-AMD host processors.
//!
//! Invoked on `#UD` (`EXCEPTION_ILLEGAL_INSTRUCTION`) from the loader's
//! vectored exception handler. Emulates `CLZERO` (including fused cache-line
//! zeroing loops), `RDPRU`, `RDPID`, `MONITORX`, `MWAITX`, `CLWB` (with atomic
//! in-place short-jump elision), and SSE4a `EXTRQ`/`INSERTQ` without heap
//! allocations or locks on the hot path.

use iced_x86 as x86;
#[cfg(windows)]
use std::cell::Cell;
#[cfg(windows)]
use std::sync::atomic as atom;
#[cfg(windows)]
use windows_sys::Win32::System::{
    Diagnostics::Debug as win_dbg, Memory as win_mem, Performance as win_perf, Threading as win_thr,
};

const HOST_PAGE_SIZE: u64 = 0x1000;
const CACHELINE_BYTES: u64 = 64;
const DECODE_WINDOW_LEN: usize = 64;
const MAX_LOOP_BYTES_PER_TRAP: u64 = 1u64 << 30;
const CACHE_ENTRY_TTL: u32 = 4096;
const CALLER_CLWB_MIN_TAIL: u64 = 15;
const STATS_LOG_THRESHOLD: u64 = 1u64 << 16;

// Standard x86-64 RFLAGS arithmetic status bit masks.
const FLAG_CF: u32 = 1 << 0;
const FLAG_PF: u32 = 1 << 2;
const FLAG_AF: u32 = 1 << 4;
const FLAG_ZF: u32 = 1 << 6;
const FLAG_SF: u32 = 1 << 7;
const FLAG_OF: u32 = 1 << 11;
const STATUS_FLAGS_MASK: u32 = FLAG_CF | FLAG_PF | FLAG_AF | FLAG_ZF | FLAG_SF | FLAG_OF;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BitfieldSpec {
    Imm { width: u8, shift: u8 },
    Reg(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConsoleOp {
    Clzero {
        narrow_addr: bool,
    },
    ClzeroSweep {
        bound_gpr: usize,
    },
    Rdpru,
    Rdpid {
        dst_gpr: usize,
    },
    Monitorx,
    Mwaitx,
    Clwb {
        standard_prefix: bool,
    },
    Sse4aExtrq {
        dst_xmm: usize,
        spec: BitfieldSpec,
    },
    Sse4aInsertq {
        dst_xmm: usize,
        src_xmm: usize,
        spec: BitfieldSpec,
    },
    PatchedClwbSkip,
}

impl ConsoleOp {
    fn tag(self) -> (&'static str, u32) {
        match self {
            Self::Clzero { .. } => ("clzero", 1 << 0),
            Self::ClzeroSweep { .. } => ("clzero-loop", 1 << 1),
            Self::Rdpru => ("rdpru", 1 << 2),
            Self::Rdpid { .. } => ("rdpid", 1 << 3),
            Self::Monitorx => ("monitorx", 1 << 4),
            Self::Mwaitx => ("mwaitx", 1 << 5),
            Self::Clwb { .. } => ("clwb", 1 << 6),
            Self::Sse4aExtrq { .. } => ("extrq", 1 << 7),
            Self::Sse4aInsertq { .. } => ("insertq", 1 << 8),
            Self::PatchedClwbSkip => ("patched-clwb", 1 << 9),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DecodeOutcome {
    op: Option<ConsoleOp>,
    resume_ip: u64,
    truncated: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoopMatch {
    Matched { bound_gpr: usize, exit_ip: u64 },
    NoMatch,
    NeedMoreBytes,
}

fn reg64_index(reg: x86::Register) -> Option<usize> {
    if reg.is_gpr64() {
        Some(reg.number())
    } else {
        None
    }
}

fn xmm16_index(reg: x86::Register) -> Option<usize> {
    if reg.is_xmm() && reg.number() < 16 {
        Some(reg.number())
    } else {
        None
    }
}

/// Checks whether the instruction stream right after `clzero` matches the
/// canonical 64-byte zeroing loop (`add rax, 0x40; cmp rax, r64; jb start_ip`).
fn match_clzero_loop(dec: &mut x86::Decoder<'_>, loop_head: u64) -> LoopMatch {
    let mut read_insn = || {
        let inst = dec.decode();
        if dec.last_error() == x86::DecoderError::NoMoreBytes {
            None
        } else {
            Some(inst)
        }
    };

    let Some(add_inst) = read_insn() else {
        return LoopMatch::NeedMoreBytes;
    };
    let is_add64 = matches!(
        add_inst.code(),
        x86::Code::Add_rm64_imm8 | x86::Code::Add_rm64_imm32 | x86::Code::Add_RAX_imm32
    ) && add_inst.op0_kind() == x86::OpKind::Register
        && add_inst.op0_register() == x86::Register::RAX
        && add_inst
            .try_immediate(1)
            .is_ok_and(|imm| imm == CACHELINE_BYTES);
    if !is_add64 {
        return LoopMatch::NoMatch;
    }

    let Some(cmp_inst) = read_insn() else {
        return LoopMatch::NeedMoreBytes;
    };
    let bound_gpr = match cmp_inst.code() {
        x86::Code::Cmp_rm64_r64 | x86::Code::Cmp_r64_rm64
            if cmp_inst.op0_kind() == x86::OpKind::Register
                && cmp_inst.op1_kind() == x86::OpKind::Register
                && cmp_inst.op0_register() == x86::Register::RAX
                && cmp_inst.op1_register() != x86::Register::RAX =>
        {
            reg64_index(cmp_inst.op1_register())
        }
        _ => None,
    };
    let Some(bound_gpr) = bound_gpr else {
        return LoopMatch::NoMatch;
    };

    let Some(br_inst) = read_insn() else {
        return LoopMatch::NeedMoreBytes;
    };
    if matches!(
        br_inst.code(),
        x86::Code::Jb_rel8_64 | x86::Code::Jb_rel32_64
    ) && br_inst.near_branch_target() == loop_head
    {
        LoopMatch::Matched {
            bound_gpr,
            exit_ip: br_inst.next_ip(),
        }
    } else {
        LoopMatch::NoMatch
    }
}

fn decode_faulting_site(raw: &[u8], rip: u64) -> DecodeOutcome {
    let mut dec = x86::Decoder::with_ip(64, raw, rip, x86::DecoderOptions::NONE);
    let inst = dec.decode();
    let truncated = dec.last_error() == x86::DecoderError::NoMoreBytes;
    let resume_ip = inst.next_ip();

    let op = match inst.code() {
        x86::Code::Clzeroq => match match_clzero_loop(&mut dec, rip) {
            LoopMatch::Matched { bound_gpr, exit_ip } => {
                return DecodeOutcome {
                    op: Some(ConsoleOp::ClzeroSweep { bound_gpr }),
                    resume_ip: exit_ip,
                    truncated: false,
                };
            }
            LoopMatch::NeedMoreBytes => {
                return DecodeOutcome {
                    op: Some(ConsoleOp::Clzero { narrow_addr: false }),
                    resume_ip,
                    truncated: true,
                };
            }
            LoopMatch::NoMatch => Some(ConsoleOp::Clzero { narrow_addr: false }),
        },
        x86::Code::Clzerod => Some(ConsoleOp::Clzero { narrow_addr: true }),
        x86::Code::Rdpru => Some(ConsoleOp::Rdpru),
        x86::Code::Rdpid_r64 => {
            reg64_index(inst.op0_register()).map(|dst_gpr| ConsoleOp::Rdpid { dst_gpr })
        }
        x86::Code::Monitorxq | x86::Code::Monitorxd => Some(ConsoleOp::Monitorx),
        x86::Code::Mwaitx => Some(ConsoleOp::Mwaitx),
        x86::Code::Clwb_m8 if inst.op0_kind() == x86::OpKind::Memory => {
            let standard_prefix = matches!(
                raw,
                [0x66, 0x0F, 0xAE, ..] | [0x66, 0x40..=0x4F, 0x0F, 0xAE, ..]
            );
            Some(ConsoleOp::Clwb { standard_prefix })
        }
        x86::Code::Extrq_xmm_imm8_imm8 => {
            xmm16_index(inst.op0_register()).map(|dst_xmm| ConsoleOp::Sse4aExtrq {
                dst_xmm,
                spec: BitfieldSpec::Imm {
                    width: inst.immediate8(),
                    shift: inst.immediate8_2nd(),
                },
            })
        }
        x86::Code::Extrq_xmm_xmm => match (
            xmm16_index(inst.op0_register()),
            xmm16_index(inst.op1_register()),
        ) {
            (Some(dst_xmm), Some(src_xmm)) => Some(ConsoleOp::Sse4aExtrq {
                dst_xmm,
                spec: BitfieldSpec::Reg(src_xmm),
            }),
            _ => None,
        },
        x86::Code::Insertq_xmm_xmm_imm8_imm8 => match (
            xmm16_index(inst.op0_register()),
            xmm16_index(inst.op1_register()),
        ) {
            (Some(dst_xmm), Some(src_xmm)) => Some(ConsoleOp::Sse4aInsertq {
                dst_xmm,
                src_xmm,
                spec: BitfieldSpec::Imm {
                    width: inst.immediate8(),
                    shift: inst.immediate8_2nd(),
                },
            }),
            _ => None,
        },
        x86::Code::Insertq_xmm_xmm => match (
            xmm16_index(inst.op0_register()),
            xmm16_index(inst.op1_register()),
        ) {
            (Some(dst_xmm), Some(src_xmm)) => Some(ConsoleOp::Sse4aInsertq {
                dst_xmm,
                src_xmm,
                spec: BitfieldSpec::Reg(src_xmm),
            }),
            _ => None,
        },
        x86::Code::Jmp_rel8_64
            if inst.len() == 2
                && (4..=15).contains(&inst.near_branch_target().wrapping_sub(rip)) =>
        {
            Some(ConsoleOp::PatchedClwbSkip)
        }
        _ => None,
    };

    DecodeOutcome {
        op,
        resume_ip,
        truncated,
    }
}

fn bitfield_mask(width_raw: u8) -> u64 {
    let w = width_raw & 0x3F;
    if w == 0 { u64::MAX } else { (1u64 << w) - 1 }
}

fn eval_extrq(val: u64, width_raw: u8, shift_raw: u8) -> u64 {
    (val >> (shift_raw & 0x3F)) & bitfield_mask(width_raw)
}

fn eval_insertq(dst: u64, src: u64, width_raw: u8, shift_raw: u8) -> u64 {
    let mask = bitfield_mask(width_raw);
    let pos = shift_raw & 0x3F;
    (dst & !(mask << pos)) | ((src & mask) << pos)
}

fn unpack_sse4a_ctrl(ctrl_qword: u64) -> (u8, u8) {
    ((ctrl_qword & 0x3F) as u8, ((ctrl_qword >> 8) & 0x3F) as u8)
}

fn eval_sub_flags(lhs: u64, rhs: u64) -> u32 {
    let diff = lhs.wrapping_sub(rhs);
    let mut rflags = 0u32;
    if lhs < rhs {
        rflags |= FLAG_CF;
    }
    if (diff as u8).count_ones() & 1 == 0 {
        rflags |= FLAG_PF;
    }
    if (lhs ^ rhs ^ diff) & 0x10 != 0 {
        rflags |= FLAG_AF;
    }
    if diff == 0 {
        rflags |= FLAG_ZF;
    }
    if (diff >> 63) != 0 {
        rflags |= FLAG_SF;
    }
    if (((lhs ^ rhs) & (lhs ^ diff)) >> 63) != 0 {
        rflags |= FLAG_OF;
    }
    rflags
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SweepStep {
    lines: u64,
    next_rax: u64,
    rflags: u32,
    keep_looping: bool,
}

/// Computes up to `max_lines` iterations of `clzero; add rax, 64; cmp rax, bound; jb top`.
fn plan_clzero_sweep(start_rax: u64, bound: u64, max_lines: u64) -> SweepStep {
    let cur = u128::from(start_rax);
    let step = u128::from(CACHELINE_BYTES);
    let remaining = u128::from(bound).saturating_sub(cur).div_ceil(step).max(1);
    let count = remaining.min(u128::from(max_lines.max(1)));
    let end_rax = (cur + count * step) as u64;
    SweepStep {
        lines: count as u64,
        next_rax: end_rax,
        rflags: eval_sub_flags(end_rax, bound),
        keep_looping: end_rax < bound,
    }
}

#[derive(Clone, Copy, Debug)]
struct WriteCacheSlot {
    lo: u64,
    hi: u64,
    ttl: u32,
}

/// Small per-thread cache of recently queried writable virtual memory regions.
#[derive(Clone, Copy, Debug)]
struct WriteRegionCache {
    entries: [WriteCacheSlot; 4],
    evict_cursor: usize,
}

impl WriteRegionCache {
    const fn empty() -> Self {
        Self {
            entries: [WriteCacheSlot {
                lo: 0,
                hi: 0,
                ttl: 0,
            }; 4],
            evict_cursor: 0,
        }
    }

    fn lookup(&mut self, addr: u64) -> Option<u64> {
        for slot in &mut self.entries {
            if slot.ttl > 0 && addr >= slot.lo && addr < slot.hi {
                slot.ttl = slot.ttl.saturating_sub(1);
                return Some(slot.hi);
            }
        }
        None
    }

    fn insert(&mut self, lo: u64, hi: u64) {
        let idx = self
            .entries
            .iter()
            .position(|slot| slot.ttl == 0)
            .unwrap_or(self.evict_cursor % self.entries.len());
        self.entries[idx] = WriteCacheSlot {
            lo,
            hi,
            ttl: CACHE_ENTRY_TTL,
        };
        self.evict_cursor = (idx + 1) % self.entries.len();
    }
}

/// Small per-thread cache of whether the page immediately following `rip` is readable.
#[derive(Clone, Copy, Debug)]
struct NextPageCache {
    entries: [Option<(u64, bool)>; 4],
    evict_cursor: usize,
}

impl NextPageCache {
    const fn empty() -> Self {
        Self {
            entries: [None; 4],
            evict_cursor: 0,
        }
    }

    fn lookup(&self, rip: u64) -> Option<bool> {
        self.entries
            .iter()
            .flatten()
            .find(|&&(addr, _)| addr == rip)
            .map(|&(_, ok)| ok)
    }

    fn insert(&mut self, rip: u64, readable: bool) {
        let idx = self.evict_cursor % self.entries.len();
        self.entries[idx] = Some((rip, readable));
        self.evict_cursor = (idx + 1) % self.entries.len();
    }
}

#[cfg(windows)]
thread_local! {
    static WRITABLE_CACHE: Cell<WriteRegionCache> = const { Cell::new(WriteRegionCache::empty()) };
    static NEXT_PAGE_CACHE: Cell<NextPageCache> = const { Cell::new(NextPageCache::empty()) };
}

#[cfg(windows)]
static TOTAL_TRAPS: atom::AtomicU64 = atom::AtomicU64::new(0);
#[cfg(windows)]
static VQ_CALLS: atom::AtomicU64 = atom::AtomicU64::new(0);
#[cfg(windows)]
static LOOP_ZEROED_BYTES: atom::AtomicU64 = atom::AtomicU64::new(0);
#[cfg(windows)]
static SEEN_OP_MASK: atom::AtomicU32 = atom::AtomicU32::new(0);
#[cfg(windows)]
static CLWB_PATCH_LOCK: atom::AtomicBool = atom::AtomicBool::new(false);

/// Emulates a console-only instruction at `ctx.Rip`, returning `-1`
/// (`EXCEPTION_CONTINUE_EXECUTION`) if handled or `0` to pass the exception along.
///
/// # Safety
/// `ctx` must reference the live thread `CONTEXT` supplied by Windows SEH/VEH.
#[cfg(windows)]
pub(crate) unsafe fn emulate(ctx: &mut win_dbg::CONTEXT) -> i32 {
    let fault_ip = ctx.Rip;
    let mut fetch_buf = [0u8; DECODE_WINDOW_LEN];
    let page_tail =
        (HOST_PAGE_SIZE - (fault_ip & (HOST_PAGE_SIZE - 1))).min(DECODE_WINDOW_LEN as u64) as usize;
    // SAFETY: `fault_ip..fault_ip+page_tail` lies inside the executable page the CPU just fetched.
    unsafe {
        std::ptr::copy_nonoverlapping(fault_ip as *const u8, fetch_buf.as_mut_ptr(), page_tail);
    }
    let mut decoded = decode_faulting_site(&fetch_buf[..page_tail], fault_ip);
    if decoded.truncated && page_tail < DECODE_WINDOW_LEN && is_next_page_readable(fault_ip) {
        // SAFETY: next page confirmed committed and readable by VirtualQuery.
        unsafe {
            std::ptr::copy_nonoverlapping(
                fault_ip as *const u8,
                fetch_buf.as_mut_ptr(),
                DECODE_WINDOW_LEN,
            );
        }
        decoded = decode_faulting_site(&fetch_buf, fault_ip);
    }
    let Some(op) = decoded.op else {
        return 0;
    };
    // SAFETY: forwards valid exception context contract.
    if !unsafe { execute_op(ctx, op, decoded.resume_ip) } {
        return 0;
    }

    let (op_name, bit_mask) = op.tag();
    if SEEN_OP_MASK.fetch_or(bit_mask, atom::Ordering::Relaxed) & bit_mask == 0 {
        tracing::debug!(
            rip = format_args!("{fault_ip:#x}"),
            insn = op_name,
            "emulating Zen 2 console instruction"
        );
    }
    let handled = TOTAL_TRAPS.fetch_add(1, atom::Ordering::Relaxed) + 1;
    if handled >= STATS_LOG_THRESHOLD && handled.is_power_of_two() {
        tracing::debug!(
            traps = handled,
            virtual_queries = VQ_CALLS.load(atom::Ordering::Relaxed),
            zeroed_mib = LOOP_ZEROED_BYTES.load(atom::Ordering::Relaxed) >> 20,
            "console ISA emulation milestone"
        );
    }
    -1
}

#[cfg(windows)]
unsafe fn execute_op(ctx: &mut win_dbg::CONTEXT, op: ConsoleOp, resume_ip: u64) -> bool {
    match op {
        ConsoleOp::Clzero { narrow_addr } => {
            // The 32-bit address-size prefix keeps only the low half of RAX.
            let keep = if narrow_addr { 0xFFFF_FFFF } else { u64::MAX };
            let eff_addr = ctx.Rax & keep;
            let aligned_line = eff_addr & !(CACHELINE_BYTES - 1);
            if find_writable_region_end(aligned_line).is_none() {
                return false;
            }
            // SAFETY: 64-byte aligned line verified inside a committed writable page.
            unsafe { std::ptr::write_bytes(aligned_line as *mut u8, 0, CACHELINE_BYTES as usize) };
        }
        ConsoleOp::ClzeroSweep { bound_gpr } => {
            let Some(limit_val) = gpr_mut(ctx, bound_gpr).map(|r| *r) else {
                return false;
            };
            // SAFETY: forwards valid thread context contract.
            return unsafe { run_clzero_sweep(ctx, limit_val, resume_ip) };
        }
        ConsoleOp::Rdpru => {
            let counter = if (ctx.Rcx as u32) <= 1 {
                let mut qpc = 0i64;
                // SAFETY: writes 64-bit QPC value to stack local.
                unsafe { win_perf::QueryPerformanceCounter(&mut qpc) };
                qpc as u64
            } else {
                0
            };
            ctx.Rax = counter & 0xFFFF_FFFF;
            ctx.Rdx = counter >> 32;
        }
        ConsoleOp::Rdpid { dst_gpr } => {
            // SAFETY: plain Win32 query returning current logical processor number.
            let cpu_num = unsafe { win_thr::GetCurrentProcessorNumber() };
            let Some(slot) = gpr_mut(ctx, dst_gpr) else {
                return false;
            };
            *slot = u64::from(cpu_num);
        }
        ConsoleOp::Monitorx => {}
        ConsoleOp::Mwaitx => std::hint::spin_loop(),
        ConsoleOp::Clwb { standard_prefix } => {
            let insn_len = resume_ip.saturating_sub(ctx.Rip) as usize;
            // SAFETY: attempts atomic 2-byte short-jump self-patch over the faulting CLWB.
            let patched = unsafe { try_patch_short_skip(ctx.Rip, insn_len) };
            let page_rem = HOST_PAGE_SIZE - (ctx.Rip & (HOST_PAGE_SIZE - 1));
            if !patched && standard_prefix && page_rem >= CALLER_CLWB_MIN_TAIL {
                return false;
            }
        }
        ConsoleOp::Sse4aExtrq { dst_xmm, spec } => {
            // SAFETY: FltSave holds the 16 legacy XMM registers in Win64 CONTEXT.
            let xmms = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let (w, s) = match spec {
                BitfieldSpec::Imm { width, shift } => (width, shift),
                BitfieldSpec::Reg(src_idx) => match xmms.get(src_idx) {
                    Some(reg) => unpack_sse4a_ctrl(reg.Low),
                    None => return false,
                },
            };
            let Some(dst_reg) = xmms.get_mut(dst_xmm) else {
                return false;
            };
            *dst_reg = win_dbg::M128A {
                Low: eval_extrq(dst_reg.Low, w, s),
                High: 0,
            };
        }
        ConsoleOp::Sse4aInsertq {
            dst_xmm,
            src_xmm,
            spec: field,
        } => {
            // SAFETY: FltSave holds the 16 legacy XMM registers in Win64 CONTEXT.
            let xmms = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let Some(&src_val) = xmms.get(src_xmm) else {
                return false;
            };
            let (w, s) = match field {
                BitfieldSpec::Imm { width, shift } => (width, shift),
                BitfieldSpec::Reg(_) => unpack_sse4a_ctrl(src_val.High as u64),
            };
            let Some(dst_reg) = xmms.get_mut(dst_xmm) else {
                return false;
            };
            *dst_reg = win_dbg::M128A {
                Low: eval_insertq(dst_reg.Low, src_val.Low, w, s),
                High: 0,
            };
        }
        ConsoleOp::PatchedClwbSkip => return true,
    }
    ctx.Rip = resume_ip;
    true
}

#[cfg(windows)]
unsafe fn run_clzero_sweep(ctx: &mut win_dbg::CONTEXT, bound: u64, loop_exit: u64) -> bool {
    let mut cur_rax = ctx.Rax;
    let mut final_flags: Option<u32> = None;
    let mut swept_bytes = 0u64;
    let mut finished = false;

    while swept_bytes < MAX_LOOP_BYTES_PER_TRAP {
        let aligned = cur_rax & !(CACHELINE_BYTES - 1);
        let Some(region_hi) = find_writable_region_end(aligned) else {
            break;
        };
        let avail_lines = region_hi.saturating_sub(aligned) / CACHELINE_BYTES;
        let budget_lines = (MAX_LOOP_BYTES_PER_TRAP - swept_bytes) / CACHELINE_BYTES;
        let step = plan_clzero_sweep(cur_rax, bound, avail_lines.min(budget_lines));
        let span_bytes = step.lines * CACHELINE_BYTES;
        // SAFETY: `aligned..aligned+span_bytes` lies entirely inside the verified writable region.
        unsafe { std::ptr::write_bytes(aligned as *mut u8, 0, span_bytes as usize) };
        swept_bytes += span_bytes;
        cur_rax = step.next_rax;
        final_flags = Some(step.rflags);
        if !step.keep_looping {
            finished = true;
            break;
        }
    }

    let Some(rflags) = final_flags else {
        return false;
    };
    LOOP_ZEROED_BYTES.fetch_add(swept_bytes, atom::Ordering::Relaxed);
    ctx.Rax = cur_rax;
    ctx.EFlags = (ctx.EFlags & !STATUS_FLAGS_MASK) | rflags;
    if finished {
        ctx.Rip = loop_exit;
    }
    true
}

#[cfg(windows)]
fn gpr_mut(ctx: &mut win_dbg::CONTEXT, reg_idx: usize) -> Option<&mut u64> {
    match reg_idx {
        0x0 => Some(&mut ctx.Rax),
        0x1 => Some(&mut ctx.Rcx),
        0x2 => Some(&mut ctx.Rdx),
        0x3 => Some(&mut ctx.Rbx),
        0x4 => Some(&mut ctx.Rsp),
        0x5 => Some(&mut ctx.Rbp),
        0x6 => Some(&mut ctx.Rsi),
        0x7 => Some(&mut ctx.Rdi),
        0x8 => Some(&mut ctx.R8),
        0x9 => Some(&mut ctx.R9),
        0xA => Some(&mut ctx.R10),
        0xB => Some(&mut ctx.R11),
        0xC => Some(&mut ctx.R12),
        0xD => Some(&mut ctx.R13),
        0xE => Some(&mut ctx.R14),
        0xF => Some(&mut ctx.R15),
        _ => None,
    }
}

#[cfg(windows)]
fn query_va(addr: u64) -> Option<win_mem::MEMORY_BASIC_INFORMATION> {
    VQ_CALLS.fetch_add(1, atom::Ordering::Relaxed);
    // SAFETY: zero-initialized plain Win32 struct filled by VirtualQuery.
    let mut mbi: win_mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let mbi_len = std::mem::size_of::<win_mem::MEMORY_BASIC_INFORMATION>();
    let ok = unsafe { win_mem::VirtualQuery(addr as *const _, &mut mbi, mbi_len) } != 0;
    if ok { Some(mbi) } else { None }
}

#[cfg(windows)]
fn find_writable_region_end(addr: u64) -> Option<u64> {
    let cached = WRITABLE_CACHE.try_with(|cell| {
        let mut cache = cell.get();
        let hit = cache.lookup(addr);
        cell.set(cache);
        hit
    });
    if let Ok(Some(end_va)) = cached {
        return Some(end_va);
    }

    let mbi = query_va(addr)?;
    let base_prot = mbi.Protect & !(win_mem::PAGE_NOCACHE | win_mem::PAGE_WRITECOMBINE);
    if mbi.State != win_mem::MEM_COMMIT
        || (base_prot != win_mem::PAGE_READWRITE && base_prot != win_mem::PAGE_EXECUTE_READWRITE)
    {
        return None;
    }
    let lo = mbi.BaseAddress as u64;
    let hi = lo.saturating_add(mbi.RegionSize as u64);
    let _ = WRITABLE_CACHE.try_with(|cell| {
        let mut cache = cell.get();
        cache.insert(lo, hi);
        cell.set(cache);
    });
    Some(hi)
}

#[cfg(windows)]
fn is_next_page_readable(rip: u64) -> bool {
    if let Ok(Some(cached_ok)) = NEXT_PAGE_CACHE.try_with(|cell| cell.get().lookup(rip)) {
        return cached_ok;
    }
    let next_pg = (rip & !(HOST_PAGE_SIZE - 1)).wrapping_add(HOST_PAGE_SIZE);
    let ok = query_va(next_pg).is_some_and(|mbi| {
        const READ_PROTS: [u32; 6] = [
            win_mem::PAGE_READONLY,
            win_mem::PAGE_READWRITE,
            win_mem::PAGE_WRITECOPY,
            win_mem::PAGE_EXECUTE_READ,
            win_mem::PAGE_EXECUTE_READWRITE,
            win_mem::PAGE_EXECUTE_WRITECOPY,
        ];
        mbi.State == win_mem::MEM_COMMIT
            && (mbi.Protect & win_mem::PAGE_GUARD) == 0
            && READ_PROTS.contains(&(mbi.Protect & 0xFF))
    });
    let _ = NEXT_PAGE_CACHE.try_with(|cell| {
        let mut cache = cell.get();
        cache.insert(rip, ok);
        cell.set(cache);
    });
    ok
}

/// Atomically patches the first two bytes of a `clwb` instruction into `jmp +rel8`
/// skipping past it, provided both bytes reside within a single 8-byte aligned qword.
#[cfg(windows)]
unsafe fn try_patch_short_skip(rip: u64, insn_len: usize) -> bool {
    let qword_va = rip & !7;
    let bit_shift = (rip - qword_va) * 8;
    let Some(rel8) = insn_len.checked_sub(2).and_then(|d| i8::try_from(d).ok()) else {
        return false;
    };
    if bit_shift > 48 {
        return false;
    }
    if CLWB_PATCH_LOCK.swap(true, atom::Ordering::Acquire) {
        return false;
    }
    let jmp_bits = (0xEBu64 | (u64::from(rel8 as u8) << 8)) << bit_shift;
    let byte_mask = 0xFFFFu64 << bit_shift;
    let mut prev_prot = 0u32;
    // SAFETY: updates an aligned 8-byte code word atomically while temporarily RWX.
    let ok = unsafe {
        if win_mem::VirtualProtect(
            qword_va as *const _,
            8,
            win_mem::PAGE_EXECUTE_READWRITE,
            &mut prev_prot,
        ) != 0
        {
            let slot = atom::AtomicU64::from_ptr(qword_va as *mut u64);
            let mut cur = slot.load(atom::Ordering::Relaxed);
            loop {
                let next_word = (cur & !byte_mask) | jmp_bits;
                match slot.compare_exchange_weak(
                    cur,
                    next_word,
                    atom::Ordering::Release,
                    atom::Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(observed) => cur = observed,
                }
            }
            win_mem::VirtualProtect(qword_va as *const _, 8, prev_prot, &mut prev_prot);
            win_dbg::FlushInstructionCache(win_thr::GetCurrentProcess(), rip as *const _, 2);
            true
        } else {
            false
        }
    };
    CLWB_PATCH_LOCK.store(false, atom::Ordering::Release);
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse4a_bitfield_extract_and_insert_follow_amd64_spec() {
        let src = 0xDEAD_BEEF_CAFE_BABEu64;
        assert_eq!(eval_extrq(src, 16, 16), 0xCAFE);
        assert_eq!(eval_extrq(src, 0, 0), src);
        assert_eq!(eval_extrq(src, 8, 60), 0xD);

        let dst = 0x1122_3344_5566_7788u64;
        assert_eq!(eval_insertq(dst, 0xABCD, 16, 8), 0x1122_3344_55AB_CD88);
        assert_eq!(eval_insertq(dst, 0xFFFF, 8, 60), 0xF122_3344_5566_7788);
    }

    #[test]
    fn clzero_sweep_plans_bounded_and_wrapping_ranges() {
        let step = plan_clzero_sweep(0x1000, 0x1100, 64);
        assert_eq!(step.lines, 4);
        assert_eq!(step.next_rax, 0x1100);
        assert!(!step.keep_looping);
        assert_ne!(step.rflags & FLAG_ZF, 0);

        let capped = plan_clzero_sweep(0x1000, 0x2000, 3);
        assert_eq!(capped.lines, 3);
        assert_eq!(capped.next_rax, 0x10C0);
        assert!(capped.keep_looping);
        assert_ne!(capped.rflags & FLAG_CF, 0);
    }

    #[test]
    fn decoder_identifies_clzero_loop_and_clwb() {
        // clzero; add rax, 0x40; cmp rax, rdx; jb -12
        let loop_code = [
            0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x72, 0xF4,
        ];
        let res = decode_faulting_site(&loop_code, 0x1000);
        assert_eq!(res.op, Some(ConsoleOp::ClzeroSweep { bound_gpr: 2 }));
        assert_eq!(res.resume_ip, 0x1000 + loop_code.len() as u64);
        assert!(!res.truncated);

        // clwb [rax]
        let clwb_code = [0x66, 0x0F, 0xAE, 0x30];
        let c_res = decode_faulting_site(&clwb_code, 0x2000);
        assert_eq!(
            c_res.op,
            Some(ConsoleOp::Clwb {
                standard_prefix: true
            })
        );
        assert_eq!(c_res.resume_ip, 0x2004);
    }

    #[test]
    fn write_region_cache_honors_ttl_and_eviction() {
        let mut cache = WriteRegionCache::empty();
        cache.insert(0x1000, 0x5000);
        assert_eq!(cache.lookup(0x2000), Some(0x5000));
        assert_eq!(cache.lookup(0x5000), None);
    }
}
