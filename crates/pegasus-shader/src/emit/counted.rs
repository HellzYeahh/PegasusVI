//! Static trip-count analysis for scalar counted loops.
//!
//! Loops controlled by a single SSA induction variable initialized to a scalar
//! constant, updated by a constant additive stride on a single back edge, and
//! tested against a 32-bit constant via `s_cmp_*`/`s_cmpk_*` + `s_cbranch_scc*`
//! terminate after a compile-time-known number of iterations. When an explicit
//! `PEGASUS_SHADER_LOOP_LIMIT` cap is enabled, the lowering omits the runtime
//! iteration guard on such statically counted loops so they run to completion.

use std::cmp::Ordering;
use std::collections::HashMap;

use crate::gfx10::{Fields, Operand};
use crate::ir::{self, Program as IrProgram, Value as SsaVal};

/// Upper bound on simulated iterations before treating a loop as unbounded.
const MAX_SIMULATED_TRIPS: u32 = 1 << 20;
const MAX_COPY_HOPS: usize = 8;
const MAX_AFFINE_STEPS: usize = 64;

#[derive(Clone, Copy)]
enum CmpOp {
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
}

impl CmpOp {
    fn from_mnemonic(op_name: &str) -> Option<Self> {
        match op_name {
            "eq" => Some(Self::Eq),
            "lg" => Some(Self::Ne),
            "gt" => Some(Self::Gt),
            "ge" => Some(Self::Ge),
            "lt" => Some(Self::Lt),
            "le" => Some(Self::Le),
            _ => None,
        }
    }

    fn eval(self, signed: bool, lhs: u32, rhs: u32) -> bool {
        let ord = if signed {
            (lhs as i32).cmp(&(rhs as i32))
        } else {
            lhs.cmp(&rhs)
        };
        match self {
            Self::Eq => ord == Ordering::Equal,
            Self::Ne => ord != Ordering::Equal,
            Self::Gt => ord == Ordering::Greater,
            Self::Ge => ord != Ordering::Less,
            Self::Lt => ord == Ordering::Less,
            Self::Le => ord != Ordering::Greater,
        }
    }
}

/// Decoded 32-bit scalar comparison against a constant bound.
struct ScalarCmp {
    op: CmpOp,
    signed: bool,
    bound: u32,
    tested: SsaVal,
}

/// Affine expression `base + delta (mod 2^32)` traced through copies and steps.
struct AffineVal {
    base: SsaVal,
    delta: u32,
}

/// Latch branch semantics for a single-latch loop.
struct LatchSpec {
    cmp: ScalarCmp,
    continue_when_true: bool,
}

/// Resolved induction variable parameters for simulation.
struct InductionLoop {
    initial: u32,
    stride: u32,
    test_offset: u32,
}

impl InductionLoop {
    fn simulate_trips(&self, latch: &LatchSpec) -> Option<u32> {
        let mut iv = self.initial;
        for trip in 1..=MAX_SIMULATED_TRIPS {
            let probe = iv.wrapping_add(self.test_offset);
            let cmp_result = latch.cmp.op.eval(latch.cmp.signed, probe, latch.cmp.bound);
            if cmp_result != latch.continue_when_true {
                return Some(trip);
            }
            iv = iv.wrapping_add(self.stride);
        }
        None
    }
}

fn decode_scalar_imm(operand: Operand) -> Option<u32> {
    match operand {
        // Inline integer constants [0..=64] and [-1..-16], excluding floats/flags.
        Operand::Const(code @ 128..=208) => crate::resource::inline(code),
        Operand::Literal(lit) => Some(lit),
        _ => None,
    }
}

fn decode_scalar_cmp(inst: &ir::Inst) -> Option<ScalarCmp> {
    let mnemonic = inst.name();
    let (uses_imm16, tail) = if let Some(rest) = mnemonic.strip_prefix("s_cmpk_") {
        (true, rest)
    } else {
        (false, mnemonic.strip_prefix("s_cmp_")?)
    };

    let (op_tag, width_tag) = tail.split_once('_')?;
    let signed = if width_tag == "i32" {
        true
    } else if width_tag == "u32" {
        false
    } else {
        return None;
    };
    let op = CmpOp::from_mnemonic(op_tag)?;

    let Fields::Sop { src, imm, .. } = &inst.fields else {
        return None;
    };
    let bound = match (uses_imm16, src.as_slice(), imm) {
        (true, [Operand::Scalar { dwords: 1, .. }], Some(imm16)) => {
            if signed {
                (*imm16 as i16) as i32 as u32
            } else {
                u32::from(*imm16)
            }
        }
        (false, [Operand::Scalar { dwords: 1, .. }, rhs], _) => decode_scalar_imm(*rhs)?,
        _ => return None,
    };

    let [(ir::Reg::S(_), tested)] = inst.reads.as_slice() else {
        return None;
    };
    Some(ScalarCmp {
        op,
        signed,
        bound,
        tested: *tested,
    })
}

fn decode_const_step(inst: &ir::Inst) -> Option<(SsaVal, u32)> {
    let Fields::Sop { src, imm, .. } = &inst.fields else {
        return None;
    };
    let [(ir::Reg::S(_), prev)] = inst.reads.as_slice() else {
        return None;
    };
    let delta = match (inst.name(), imm, src.as_slice()) {
        ("s_add_i32" | "s_add_u32", _, [Operand::Scalar { dwords: 1, .. }, rhs]) => {
            decode_scalar_imm(*rhs)?
        }
        ("s_add_i32" | "s_add_u32", _, [lhs, Operand::Scalar { dwords: 1, .. }]) => {
            decode_scalar_imm(*lhs)?
        }
        ("s_sub_i32" | "s_sub_u32", _, [Operand::Scalar { dwords: 1, .. }, rhs]) => {
            decode_scalar_imm(*rhs)?.wrapping_neg()
        }
        ("s_addk_i32", Some(imm16), []) => (*imm16 as i16) as i32 as u32,
        _ => return None,
    };
    if delta == 0 {
        None
    } else {
        Some((*prev, delta))
    }
}

/// SSA definition index enabling constant trip-count recognition per loop header.
pub(in crate::emit) struct Counted<'p> {
    program: &'p IrProgram,
    def_map: HashMap<SsaVal, (usize, usize)>,
}

impl<'p> Counted<'p> {
    pub(in crate::emit) fn new(program: &'p IrProgram) -> Self {
        let mut def_map = HashMap::new();
        for (blk_idx, block) in program.blocks.iter().enumerate() {
            for (inst_idx, inst) in block.insts.iter().enumerate() {
                for &(_, val) in &inst.writes {
                    def_map.insert(val, (blk_idx, inst_idx));
                }
            }
        }
        Self { program, def_map }
    }

    fn def_inst(&self, val: SsaVal) -> Option<&'p ir::Inst> {
        let &(blk_idx, inst_idx) = self.def_map.get(&val)?;
        Some(&self.program.blocks[blk_idx].insts[inst_idx])
    }

    fn strip_scalar_copies(&self, mut val: SsaVal) -> SsaVal {
        for _ in 0..MAX_COPY_HOPS {
            let Some(inst) = self.def_inst(val) else {
                break;
            };
            let Fields::Sop { src, .. } = &inst.fields else {
                break;
            };
            if inst.name() != "s_mov_b32" {
                break;
            }
            match (src.as_slice(), inst.reads.as_slice()) {
                ([Operand::Scalar { dwords: 1, .. }], [(ir::Reg::S(_), src_val)]) => {
                    val = *src_val;
                }
                _ => break,
            }
        }
        val
    }

    fn trace_affine(&self, val: SsaVal) -> AffineVal {
        let mut cur = self.strip_scalar_copies(val);
        let mut total_delta = 0u32;
        for _ in 0..MAX_AFFINE_STEPS {
            let Some((prev, step)) = self.def_inst(cur).and_then(decode_const_step) else {
                break;
            };
            total_delta = total_delta.wrapping_add(step);
            cur = self.strip_scalar_copies(prev);
        }
        AffineVal {
            base: cur,
            delta: total_delta,
        }
    }

    fn resolve_const_u32(&self, val: SsaVal) -> Option<u32> {
        let inst = self.def_inst(self.strip_scalar_copies(val))?;
        let Fields::Sop { src, imm, .. } = &inst.fields else {
            return None;
        };
        match (inst.name(), imm, src.as_slice()) {
            ("s_mov_b32", _, [operand]) => decode_scalar_imm(*operand),
            ("s_movk_i32", Some(imm16), []) => Some((*imm16 as i16) as i32 as u32),
            _ => None,
        }
    }

    fn inspect_latch(&self, header_blk: usize, latch: usize) -> Option<LatchSpec> {
        let latch_blk = &self.program.blocks[latch];
        let ir::Exit::Branch { taken, not_taken } = latch_blk.exit else {
            return None;
        };
        let taken_loops = taken == header_blk;
        let fallthrough_loops = not_taken == header_blk;
        if taken_loops == fallthrough_loops {
            return None;
        }
        let terminator = latch_blk.insts.last()?;
        let branch_on_one = if terminator.name() == "s_cbranch_scc1" {
            true
        } else if terminator.name() == "s_cbranch_scc0" {
            false
        } else {
            return None;
        };
        let scc_val = terminator
            .reads
            .iter()
            .find_map(|&(reg, v)| (reg == ir::Reg::Scc).then_some(v))?;
        let cmp = decode_scalar_cmp(self.def_inst(scc_val)?)?;
        Some(LatchSpec {
            cmp,
            continue_when_true: branch_on_one == taken_loops,
        })
    }

    fn resolve_induction(
        &self,
        header_blk: usize,
        latch_edge: usize,
        tested: AffineVal,
    ) -> Option<InductionLoop> {
        let hdr = &self.program.blocks[header_blk];
        let phi = hdr.phis.iter().find(|p| p.value == tested.base)?;
        if phi.args.len() != hdr.preds.len() {
            return None;
        }

        let mut initial_val: Option<u32> = None;
        let mut stride = 0u32;
        for (edge_idx, &incoming) in phi.args.iter().enumerate() {
            if edge_idx == latch_edge {
                let back_affine = self.trace_affine(incoming);
                if back_affine.base != phi.value || back_affine.delta == 0 {
                    return None;
                }
                stride = back_affine.delta;
            } else {
                let c = self.resolve_const_u32(incoming)?;
                match initial_val {
                    Some(prev) if prev != c => return None,
                    None => initial_val = Some(c),
                    Some(_) => {}
                }
            }
        }

        Some(InductionLoop {
            initial: initial_val?,
            stride,
            test_offset: tested.delta,
        })
    }

    /// Computes the exact per-entry trip count for the natural loop headed at
    /// `header`, given a predicate identifying back-edge predecessors.
    pub(super) fn passes(
        &self,
        header: usize,
        is_back_edge: impl Fn(usize) -> bool,
    ) -> Option<u32> {
        let hdr = &self.program.blocks[header];
        let mut back_preds = hdr
            .preds
            .iter()
            .enumerate()
            .filter(|&(_, &pred)| is_back_edge(pred));
        let (latch_edge, &latch_blk) = back_preds.next()?;
        if back_preds.next().is_some() {
            return None;
        }

        let latch_spec = self.inspect_latch(header, latch_blk)?;
        let tested_affine = self.trace_affine(latch_spec.cmp.tested);
        let iv = self.resolve_induction(header, latch_edge, tested_affine)?;
        iv.simulate_trips(&latch_spec)
    }
}
