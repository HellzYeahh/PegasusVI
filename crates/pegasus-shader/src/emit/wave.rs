//! Whole-wave sections (decision 0003): code between `s_or_saveexec -1`
//! (or `s_nand_saveexec 0`) and the restore of the saved mask runs in every lane of the console's
//! wave, the inactive ones included, which is how the compiler expands
//! HLSL wave reductions and prefix sums (an identity put into the inactive
//! lanes with `v_cndmask`, then DPP, `v_permlanex16` and `v_readlane`
//! steps). A host lane that is elsewhere cannot run that code, so each
//! section is simulated on the console's lanes with symbolic values, and a
//! value it leaves is lowered by what it turned out to be: the reduction or
//! prefix of one operation over the lanes' (masked) inputs, which DXIL's
//! wave operations compute over the host's active lanes. No instruction
//! sequence is matched; any step the simulation does not model leaves the
//! values it writes unknown.

use std::collections::HashMap;

use crate::gfx10::{Dpp, Fields, NULL, Operand, Valu};
use crate::ir::{EXEC, Inst, Program, Reg, Value};

/// An associative operation and its identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Op {
    AddU,
    AddF,
    /// A sum of 16-bit floats in the low halves (`v_add_f16`), each addition rounded to 16
    /// bits: not associative, so only the balanced tree over the lanes in their order is
    /// followed (see [`buddies`]), which is how the compiler sums a wave.
    AddH,
    MinU,
    MaxU,
    MinI,
    MaxI,
    MinF,
    MaxF,
    Or,
    And,
    Xor,
}

impl Op {
    fn of(name: &str) -> Option<Op> {
        // Only accept exact opcode/type pairs. The low dword of an add
        // with carry has the same reduction as the non-carrying sum.
        match name.strip_prefix("v_")? {
            "add_nc_u32" | "add_co_u32" => Some(Self::AddU),
            "add_f32" => Some(Self::AddF),
            "add_f16" => Some(Self::AddH),
            "min_u32" => Some(Self::MinU),
            "max_u32" => Some(Self::MaxU),
            "min_i32" => Some(Self::MinI),
            "max_i32" => Some(Self::MaxI),
            "min_f32" => Some(Self::MinF),
            "max_f32" => Some(Self::MaxF),
            "or_b32" => Some(Self::Or),
            "and_b32" => Some(Self::And),
            "xor_b32" => Some(Self::Xor),
            _ => None,
        }
    }

    /// Whether `k` leaves the other operand unchanged.
    fn identity(self, k: u32) -> bool {
        match self {
            Op::AddU | Op::AddH | Op::Or | Op::Xor | Op::MaxU => k == 0,
            Op::AddF => k == 0 || k == 0x8000_0000,
            Op::MinU | Op::And => k == u32::MAX,
            Op::MinI => k == 0x7FFF_FFFF,
            Op::MaxI => k == 0x8000_0000,
            Op::MinF => k == 0x7F80_0000,
            Op::MaxF => k == 0xFF80_0000,
        }
    }

    /// Counting a lane twice changes the result.
    fn counts(self) -> bool {
        matches!(self, Op::AddU | Op::AddF | Op::AddH | Op::Xor)
    }
}

/// Whether the lane sets `a` and `b` are the two halves of one aligned run of lanes: lanes
/// 2k and 2k+1, then two such pairs side by side, and so on up to the two halves of the
/// wave. Sums joined only that way form the balanced tree over the lanes in their order,
/// whichever of the two a lane adds to the other (the addition is commutative).
fn buddies(a: u64, b: u64) -> bool {
    // In an aligned pair the low set bits differ in exactly the size bit.
    let width = a.count_ones();
    if !width.is_power_of_two() || width > 32 {
        return false;
    }
    let base = a.trailing_zeros();
    let block = (1u64 << width) - 1;
    base & (width - 1) == 0 && a == block << base && b == block << (base ^ width)
}

/// Symbolic 64-bit floating-point wave sum accumulator over a set of lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct F64Reduce {
    lo_val: Value,
    hi_val: Value,
    pred_mask: Value,
    lane_bits: u64,
}

impl F64Reduce {
    fn from_halves(lo_sym: Sym, hi_sym: Sym) -> Option<Self> {
        match (lo_sym, hi_sym) {
            (
                Sym::Red {
                    op: None,
                    src: lo_val,
                    mask: mask_lo,
                    ident: 0,
                    lanes: bits_lo,
                },
                Sym::Red {
                    op: None,
                    src: hi_val,
                    mask: mask_hi,
                    ident: 0,
                    lanes: bits_hi,
                },
            ) if mask_lo == mask_hi && bits_lo == bits_hi => Some(Self {
                lo_val,
                hi_val,
                pred_mask: mask_lo,
                lane_bits: bits_lo,
            }),
            (
                Sym::F64Half {
                    sum: a,
                    is_high: false,
                },
                Sym::F64Half {
                    sum: b,
                    is_high: true,
                },
            ) if a == b => Some(a),
            _ => None,
        }
    }

    fn merge(self, rhs: Self) -> Option<Self> {
        let same_input = self.lo_val == rhs.lo_val
            && self.hi_val == rhs.hi_val
            && self.pred_mask == rhs.pred_mask;
        let disjoint = (self.lane_bits & rhs.lane_bits) == 0;
        (same_input && disjoint).then_some(Self {
            lane_bits: self.lane_bits | rhs.lane_bits,
            ..self
        })
    }

    fn split_halves(self) -> (Sym, Sym) {
        (
            Sym::F64Half {
                sum: self,
                is_high: false,
            },
            Sym::F64Half {
                sum: self,
                is_high: true,
            },
        )
    }
}

/// A lane's value inside a section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Sym {
    Unknown,
    K(u32),
    /// The lane's own value of a VGPR value from before the section.
    Own(Value),
    /// A uniform value from before the section.
    Uni(Value),
    /// `op` over `lanes` of `mask ? src : ident` (`op` none: one lane).
    Red {
        op: Option<Op>,
        src: Value,
        mask: Value,
        ident: u32,
        lanes: u64,
    },
    /// Either 32-bit half (`is_high = false` low, `true` high) of an active `f64` sum.
    F64Half {
        sum: F64Reduce,
        is_high: bool,
    },
}

/// What a value a section leaves holds in every lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shape {
    K(u32),
    Value(Value),
    /// The lane's own `mask ? src : ident`.
    Masked(Value, Value, u32),
    /// `op` over every lane.
    Active(Op, Value, Value, u32),
    /// One 32-bit half of an all-lane `f64` wave sum (`lo, hi, mask, is_high`).
    ActiveF64(Value, Value, Value, bool), // 64-bit float wave sum half
    /// `op` over the lanes below (`inclusive`: and including) each lane.
    Prefix(Op, Value, Value, u32, bool),
}

/// The section starting at instruction `start` of a block: its restore
/// index and the shapes of the values it writes.
pub(crate) struct Section {
    pub end: usize,
    pub shapes: HashMap<Value, Shape>,
}

/// Every whole-wave section of `block`, by start index.
pub(crate) fn sections(p: &Program, block: usize) -> HashMap<usize, Section> {
    let code = &p.blocks[block].insts;
    let width = if p.wave64 { 64 } else { 32 };
    let mut sections = HashMap::new();
    let mut cursor = 0;
    while let Some(inst) = code.get(cursor) {
        let start = cursor;
        cursor += 1;
        let Fields::Sop {
            dst: Some(Operand::Scalar { code: reg, .. }),
            src,
            ..
        } = &inst.fields
        else {
            continue;
        };
        match (inst.name(), src.first()) {
            ("s_or_saveexec_b32" | "s_or_saveexec_b64", Some(Operand::Const(193)))
            | ("s_nand_saveexec_b32" | "s_nand_saveexec_b64", Some(Operand::Const(128))) => {}
            _ => continue,
        }
        let reg = Reg::S(*reg);
        let Some(saved) = inst.write(reg) else {
            continue;
        };
        let restore = (cursor..code.len()).find(|&index| {
            let candidate = &code[index];
            candidate.write(Reg::S(EXEC)).is_some() && candidate.read(reg) == Some(saved)
        });
        // No further section has a known entry mask after an unmatched save.
        let Some(end) = restore else { return sections };
        let shapes = simulate(p, block, cursor, end, width, saved);
        sections.insert(start, Section { end, shapes });
        cursor = end + 1;
    }
    sections
}

// A disabled destination keeps its own previous value. An enabled lane
// crossing a row boundary can instead read a literal zero.
enum Fetch {
    Keep,
    Zero,
    Lane(usize),
}

fn dpp_lane(d: Dpp, lane: usize) -> Option<Fetch> {
    let (ctrl, row_mask, bank_mask, bound_ctrl) = match d {
        Dpp::Lanes { sel, .. } => {
            let pick = (sel as usize >> (3 * (lane % 8))) & 7;
            return Some(Fetch::Lane((lane & !7) | pick));
        }
        Dpp::Row {
            ctrl,
            row_mask,
            bank_mask,
            bound_ctrl,
            ..
        } => (ctrl, row_mask, bank_mask, bound_ctrl),
    };
    let pos = lane % 16;
    let n = usize::from(ctrl & 15);
    let source = match ctrl {
        0..=0xff => Some((pos & !3) | ((usize::from(ctrl) >> (2 * (pos % 4))) & 3)),
        0x101..=0x10f => (pos + n < 16).then_some(pos + n),
        0x111..=0x11f => pos.checked_sub(n),
        0x121..=0x12f => Some((pos + 16 - n) % 16),
        0x140 => Some(pos ^ 15),
        0x141 => Some(pos ^ 7),
        0x150..=0x15f => Some(n),
        0x160..=0x16f => Some(pos ^ n),
        _ => return None,
    };
    let enabled = row_mask & (1 << (lane / 16)) != 0 && bank_mask & (1 << (pos / 4)) != 0;
    Some(match source {
        _ if !enabled => Fetch::Keep,
        Some(p) => Fetch::Lane(lane - pos + p),
        None if bound_ctrl => Fetch::Zero,
        None => Fetch::Keep,
    })
}

fn combine(op: Op, a: Sym, b: Sym) -> Sym {
    if let Sym::K(val) = a
        && op.identity(val)
    {
        return b;
    }
    if let Sym::K(val) = b
        && op.identity(val)
    {
        return a;
    }
    reduce(op, a, b, false)
}

// Subtraction is only valid for an integer sum with a known subset removed.
// Addition of partial results must respect multiplicity and rounding order.
fn reduce(op: Op, a: Sym, b: Sym, subtract: bool) -> Sym {
    let Sym::Red {
        op: left,
        src,
        mask,
        ident,
        lanes: x,
    } = a
    else {
        return Sym::Unknown;
    };
    let Sym::Red {
        op: right,
        src: other,
        mask: pred,
        ident: unit,
        lanes: y,
    } = b
    else {
        return Sym::Unknown;
    };
    if (src, mask, ident) != (other, pred, unit)
        || !op.identity(ident)
        || left.is_some_and(|l| l != op)
        || right.is_some_and(|r| r != op)
    {
        return Sym::Unknown;
    }
    let lanes = if subtract {
        if op != Op::AddU || x & y != y {
            return Sym::Unknown;
        }
        if x == y {
            return Sym::K(0);
        }
        x ^ y
    } else {
        if (op.counts() && x & y != 0) || (op == Op::AddH && !buddies(x, y)) {
            return Sym::Unknown;
        }
        x | y
    };
    Sym::Red {
        op: Some(op),
        src,
        mask,
        ident,
        lanes,
    }
}

// DPP and half selection have different rules in each proof.
pub(super) fn unmodified_math(v: &Valu) -> bool {
    (v.abs | v.neg | v.omod) == 0 && !v.clamp && v.sdwa.is_none()
}

pub(super) fn immediate(op: Operand) -> Option<u32> {
    match op {
        Operand::Literal(word) => Some(word),
        Operand::Const(code) => crate::resource::inline(code),
        _ => None,
    }
}

// Resolve each SSA operand once. Reading a scalar or an input VGPR never
// allocates a vector, and an operand of an in-place step borrows the old lanes.
#[derive(Clone, Copy)]
enum Source<'a> {
    Repeat(Sym),
    Lanes(&'a [Sym]),
}

impl Source<'_> {
    fn at(self, lane: usize) -> Sym {
        match self {
            Self::Repeat(sym) => sym,
            Self::Lanes(values) => values.get(lane).copied().unwrap_or(Sym::Unknown),
        }
    }
}

#[derive(Default)]
struct State {
    vectors: HashMap<Value, Vec<Sym>>,
    scalars: HashMap<Value, Sym>,
}

impl State {
    fn source(&self, inst: &Inst, op: Operand) -> Source<'_> {
        let sym = match op {
            Operand::Vector { reg, .. } => {
                if let Some(x) = inst.read(Reg::V(reg)) {
                    return self
                        .vectors
                        .get(&x)
                        .map_or(Source::Repeat(Sym::Own(x)), |v| Source::Lanes(v));
                }
                Sym::Unknown
            }
            Operand::Scalar { code, .. } if code != NULL => {
                inst.read(Reg::S(code)).map_or(Sym::Unknown, |x| {
                    self.scalars.get(&x).copied().unwrap_or(Sym::Uni(x))
                })
            }
            _ => immediate(op).map_or(Sym::Unknown, Sym::K),
        };
        Source::Repeat(sym)
    }

    fn pair(&self, inst: &Inst, op: Operand) -> Option<[Source<'_>; 2]> {
        let high = match op {
            Operand::Vector { reg, .. } => Operand::Vector {
                reg: reg.checked_add(1)?,
                dwords: 1,
            },
            Operand::Scalar { code, .. } if code != NULL => Operand::Scalar {
                code: code.checked_add(1)?,
                dwords: 1,
            },
            _ => return None,
        };
        Some([self.source(inst, op), self.source(inst, high)])
    }

    fn add_double(&mut self, inst: &Inst, dst: Operand, args: &[Operand], exec: u64, width: usize) {
        let (Operand::Vector { reg, .. }, &[a, b]) = (dst, args) else {
            return;
        };
        let (Some(lo), Some(hi)) = (
            inst.write(Reg::V(reg)),
            reg.checked_add(1).and_then(|r| inst.write(Reg::V(r))),
        ) else {
            return;
        };
        let (Some(left), Some(right), Some(old)) =
            (self.pair(inst, a), self.pair(inst, b), self.pair(inst, dst))
        else {
            return;
        };
        let mut low = Vec::with_capacity(width);
        let mut high = Vec::with_capacity(width);
        for l in 0..width {
            let unpack = |[x, y]: [Source; 2]| F64Reduce::from_halves(x.at(l), y.at(l));
            let (x, y) = if exec & (1 << l) == 0 {
                (old[0].at(l), old[1].at(l))
            } else {
                unpack(left)
                    .zip(unpack(right))
                    .and_then(|(a, b)| a.merge(b))
                    .map_or((Sym::Unknown, Sym::Unknown), F64Reduce::split_halves)
            };
            low.push(x);
            high.push(y);
        }
        self.vectors.insert(lo, low);
        self.vectors.insert(hi, high);
    }

    fn vector(
        &self,
        inst: &Inst,
        v: &crate::gfx10::Valu,
        exec: u64,
        width: usize,
        masks: &[Value],
    ) -> Option<Vec<Sym>> {
        enum Step {
            Move,
            Reverse,
            Mask(Value),
            OtherRow(u64),
            Sub,
            Combine(Op),
        }
        let step = match (inst.name(), v.src.as_slice()) {
            ("v_mov_b32", [_]) => Step::Move,
            ("v_bfrev_b32", [_]) => Step::Reverse,
            ("v_cndmask_b32", [_, _, Operand::Scalar { code, .. }]) => {
                let mask = inst.read(Reg::S(*code))?;
                if !masks.contains(&mask) {
                    return None;
                }
                Step::Mask(mask)
            }
            ("v_permlanex16_b32", [_, lo, hi]) if v.dpp.is_none() => {
                Step::OtherRow(u64::from(immediate(*lo)?) | (u64::from(immediate(*hi)?) << 32))
            }
            ("v_sub_nc_u32", [_, _]) => Step::Sub,
            (name, [_, _]) => Step::Combine(Op::of(name)?),
            _ => return None,
        };
        let old = self.source(inst, v.dst?);
        let a = self.source(inst, v.src[0]);
        let b = v
            .src
            .get(1)
            .map_or(Source::Repeat(Sym::Unknown), |&op| self.source(inst, op));
        let mut output = Vec::with_capacity(width);
        for l in 0..width {
            if exec & (1 << l) == 0 {
                output.push(old.at(l));
                continue;
            }
            let x = match v.dpp {
                None => a.at(l),
                Some(d) => match dpp_lane(d, l)? {
                    Fetch::Lane(index) => a.at(index),
                    Fetch::Zero => Sym::K(0),
                    Fetch::Keep => {
                        output.push(old.at(l));
                        continue;
                    }
                },
            };
            output.push(match step {
                Step::Move => x,
                Step::Reverse => match x {
                    Sym::K(k) => Sym::K(k.reverse_bits()),
                    _ => Sym::Unknown,
                },
                Step::Mask(mask) => match (x, b.at(l)) {
                    (Sym::K(ident), Sym::Own(src)) => Sym::Red {
                        op: None,
                        src,
                        mask,
                        ident,
                        lanes: 1 << l,
                    },
                    _ => Sym::Unknown,
                },
                Step::OtherRow(sel) => {
                    let pick = ((sel >> (4 * (l % 16))) & 15) as usize;
                    a.at(((l ^ 16) & !15) | pick)
                }
                Step::Sub => reduce(Op::AddU, x, b.at(l), true),
                Step::Combine(op) => combine(op, x, b.at(l)),
            });
        }
        Some(output)
    }
}

fn simulate(
    p: &Program,
    block: usize,
    start: usize,
    end: usize,
    width: usize,
    saved: Value,
) -> HashMap<Value, Shape> {
    let insts = &p.blocks[block].insts[start..end];
    let all = u64::MAX >> (64 - width);
    let mut exec = all;
    let mut state = State::default();
    let mut masks = vec![saved];
    for inst in insts {
        let name = inst.name();
        let low = inst.write(Reg::S(EXEC)).is_some();
        if low || inst.write(Reg::S(EXEC + 1)).is_some() {
            let Some(word) = constant(inst) else { break };
            exec = match (low, name) {
                (true, "s_mov_b64") => word,
                (true, "s_mov_b32") => (exec & !0xffff_ffff) | word,
                (false, "s_mov_b32" | "s_mov_b64") => (exec & 0xffff_ffff) | (word << 32),
                _ => break,
            } & all;
            continue;
        }
        // Entries distinguish a failed definition from an external input,
        // including secondary results of instructions we only partly model.
        for &(r, w) in &inst.writes {
            match r {
                Reg::V(_) => {
                    state.vectors.insert(w, Vec::new());
                }
                _ => {
                    state.scalars.insert(w, Sym::Unknown);
                }
            }
        }
        match &inst.fields {
            Fields::Sop {
                dst: Some(Operand::Scalar { code, .. }),
                src,
                ..
            } if *code != NULL => {
                let Some(w) = inst.write(Reg::S(*code)) else {
                    continue;
                };
                match (name, src.as_slice()) {
                    ("s_and_b32" | "s_and_b64", [_, _]) if src.iter().any(|op| {
                        matches!(*op, Operand::Scalar { code, .. } if inst.read(Reg::S(code)).is_some_and(|v| masks.contains(&v)))
                    }) => masks.push(w),
                    ("s_mov_b32", &[op]) if !matches!(op, Operand::Vector { .. }) => {
                        let sym = state.source(inst, op).at(0);
                        state.scalars.insert(w, sym);
                    }
                    _ => {}
                }
            }
            Fields::Valu(v) if unmodified_math(v) && (name != "v_add_f16" || v.opsel == 0) => {
                match (name, v.dst, v.src.as_slice()) {
                    ("v_readlane_b32", Some(Operand::Scalar { code, .. }), &[op, index])
                        if v.dpp.is_none() =>
                    {
                        if let Some(l) = immediate(index).filter(|&i| (i as usize) < width)
                            && let Some(w) = inst.write(Reg::S(code))
                        {
                            let sym = state.source(inst, op).at(l as usize);
                            state.scalars.insert(w, sym);
                        }
                    }
                    ("v_add_f64", Some(dst), args) if v.dpp.is_none() => {
                        state.add_double(inst, dst, args, exec, width);
                    }
                    (_, Some(Operand::Vector { reg, .. }), _) if v.dpp.is_none() || exec == all => {
                        if let Some(w) = inst.write(Reg::V(reg))
                            && let Some(output) = state.vector(inst, v, exec, width, &masks)
                        {
                            state.vectors.insert(w, output);
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    let mut shapes = HashMap::new();
    for (value, sym) in state.scalars {
        if let Some(shape) = single(sym, all) {
            shapes.insert(value, shape);
        }
    }
    for (value, lanes) in state.vectors {
        if let Some(shape) = per_lane(&lanes, all) {
            shapes.insert(value, shape);
        } else if let Some(shape) = reduced_for_readlanes(p, block, start, end, value, &lanes, all)
        {
            shapes.insert(value, shape);
        }
    }
    shapes
}

/// If a vector written inside a whole-wave section only holds the complete wave
/// reduction on a subset of lanes (e.g. upper half-wave lanes `32..64` after
/// `v_readlane lane 0` + `v_or_b32`) and every external consumer across the
/// program is a `v_readlane_b32` reading one of those exact complete lanes,
/// expose that reduction shape so the readlane gets the exact wave result.
fn reduced_for_readlanes(
    p: &Program,
    sec_block: usize,
    start: usize,
    end: usize,
    value: Value,
    lanes: &[Sym],
    all: u64,
) -> Option<Shape> {
    let &last = lanes.last()?;
    let shape = single(last, all)?;
    let mut saw_read = false;
    for (b_idx, blk) in p.blocks.iter().enumerate() {
        if blk.phis.iter().any(|phi| phi.args.contains(&value)) {
            return None;
        }
        for (i_idx, inst) in blk.insts.iter().enumerate() {
            if b_idx == sec_block && (start..end).contains(&i_idx) {
                continue;
            }
            if !inst.reads.iter().any(|&(_, v)| v == value) {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else {
                return None;
            };
            if inst.name() != "v_readlane_b32" || v.dpp.is_some() {
                return None;
            }
            let [Operand::Vector { reg, .. }, idx_op] = v.src.as_slice() else {
                return None;
            };
            if inst.read(Reg::V(*reg)) != Some(value) {
                return None;
            }
            let lane = immediate(*idx_op)? as usize;
            if lanes.get(lane).copied() != Some(last) {
                return None;
            }
            saw_read = true;
        }
    }
    saw_read.then_some(shape)
}

fn constant(inst: &Inst) -> Option<u64> {
    let Fields::Sop { src, .. } = &inst.fields else {
        return None;
    };
    let &op = src.first()?;
    if matches!(op, Operand::Scalar { code: NULL, .. }) {
        return Some(0);
    }
    let word = immediate(op)?;
    // A literal always supplies one unsigned word. Only integer inline
    // operands have a known upper word for a wide EXEC move.
    match (inst.name(), op) {
        ("s_mov_b64", Operand::Const(128..=208)) => Some(i64::from(word as i32) as u64),
        ("s_mov_b64", Operand::Const(_)) => None,
        _ => Some(u64::from(word)),
    }
}

fn single(s: Sym, all: u64) -> Option<Shape> {
    Some(match s {
        Sym::K(k) => Shape::K(k),
        Sym::Own(value) | Sym::Uni(value) => Shape::Value(value),
        Sym::Red {
            op,
            src,
            mask,
            ident,
            lanes,
        } if lanes == all => Shape::Active(op?, src, mask, ident),
        Sym::F64Half { sum, is_high } if sum.lane_bits == all => {
            Shape::ActiveF64(sum.lo_val, sum.hi_val, sum.pred_mask, is_high)
        }
        Sym::Unknown | Sym::Red { .. } | Sym::F64Half { .. } => return None,
    })
}

// The final lane distinguishes an inclusive scan from an exclusive one.
// Check its proposed operation, provenance and exact prefix at every lane.
fn per_lane(values: &[Sym], all: u64) -> Option<Shape> {
    let &last = values.last()?;
    if let Some(shape) = single(last, all)
        && values.iter().all(|&s| s == last)
    {
        return Some(shape);
    }
    let Sym::Red {
        op,
        src,
        mask,
        ident,
        lanes,
    } = last
    else {
        return None;
    };
    let shape = match op {
        None => Shape::Masked(src, mask, ident),
        Some(op) if op.identity(ident) && (lanes == all || lanes == all >> 1) => {
            Shape::Prefix(op, src, mask, ident, lanes == all)
        }
        _ => return None,
    };
    for (l, &sym) in values.iter().enumerate() {
        let own = 1u64 << l;
        let expected = match shape {
            Shape::Masked(..) => own,
            Shape::Prefix(_, _, _, _, true) => own | (own - 1),
            _ => own - 1,
        };
        if expected == 0 {
            if sym != Sym::K(ident) {
                return None;
            }
            continue;
        }
        let Sym::Red {
            op: step,
            src: input,
            mask: pred,
            ident: unit,
            lanes: set,
        } = sym
        else {
            return None;
        };
        if (input, pred, unit, set) != (src, mask, ident, expected)
            || (step != op && !(step.is_none() && set.is_power_of_two()))
        {
            return None;
        }
    }
    Some(shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_reductions_require_known_operations_and_exact_coverage() {
        assert_eq!(Op::of("v_add_co_u32"), Some(Op::AddU));
        for name in ["s_add_nc_u32", "v_add_u32", "v_add_f32_extra", "v_unknown"] {
            assert_eq!(Op::of(name), None);
        }
        let red = |op, lanes| Sym::Red {
            op,
            lanes,
            src: Value(2),
            mask: Value(3),
            ident: 0,
        };
        for all in [u64::from(u32::MAX), u64::MAX] {
            assert!(single(Sym::Unknown, all).is_none());
            assert!(single(red(None, all), all).is_none());
            assert!(single(red(Some(Op::Or), all - 1), all).is_none());
            assert!(matches!(
                single(red(Some(Op::Or), all), all),
                Some(Shape::Active(Op::Or, Value(2), Value(3), 0))
            ));
        }
    }

    #[test]
    fn exec_moves_extend_only_wide_inline_integers() {
        for wide in [false, true] {
            let mov = if wide { 0xbefe_04c1u32 } else { 0xbefe_03c1 };
            let bytes: Vec<_> = [mov, 0xbf81_0000]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            let mut p = crate::ir::build(&bytes, wide, 1).unwrap();
            let inst = &mut p.blocks[0].insts[0];
            let mut decode = |op| {
                let Fields::Sop { src, .. } = &mut inst.fields else {
                    unreachable!()
                };
                src[0] = op;
                constant(inst)
            };
            assert_eq!(
                decode(Operand::Scalar {
                    code: NULL,
                    dwords: 1
                }),
                Some(0)
            );
            assert_eq!(decode(Operand::Literal(u32::MAX)), Some(0xffff_ffff));
            for code in 0..=u8::MAX {
                let expected = match code {
                    128..=192 => Some(u64::from(code - 128)),
                    193..=208 if wide => Some((192 - i64::from(code)) as u64),
                    193..=208 | 240..=248 if !wide => crate::resource::inline(code).map(u64::from),
                    _ => None,
                };
                assert_eq!(decode(Operand::Const(code)), expected, "{wide} {code}");
            }
        }
    }

    #[test]
    fn row_scans_carry_across_the_half_wave_boundary() {
        for wide in [false, true] {
            let mut words: Vec<u32> = vec![
                if wide { 0xbeea_25c1 } else { 0xbeea_3dc1 },
                0x0202_0080, // v1 = vcc ? v0 : 0
                0x7e04_0301, // v2 = v1
            ];
            for shift in [1, 2, 4, 8] {
                // v2 += v2 row_shr:shift, OOB reads zero
                words.extend([0x4a04_04fa, 0xff09_1002 | (shift << 8)]);
            }
            for row in 1..if wide { 4 } else { 2 } {
                let last = 16 * row - 1;
                words.extend([0xd760_0004, 0x10102 | (last << 9)]); // s4 = v2[last]
                let enabled = 0xffffu64 << (16 * row);
                words.extend([0xbefe_03ff, enabled as u32]);
                if wide {
                    words.extend([0xbeff_03ff, (enabled >> 32) as u32]);
                }
                words.push(0x4a04_0404); // v2 += s4
            }
            words.extend([
                if wide { 0xbefe_04c1 } else { 0xbefe_03c1 },
                0x4c06_0302, // v3 = v2 - v1
                if wide { 0xbefe_046a } else { 0xbefe_036a },
                0xbf81_0000,
            ]);
            let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            let mut p = crate::ir::build(&bytes, wide, 4).unwrap();
            let insts = &p.blocks[0].insts;
            let src = insts[1].read(Reg::V(0)).unwrap();
            let mask = insts[0].write(Reg::S(crate::ir::VCC)).unwrap();
            let shapes = &sections(&p, 0)[&0].shapes;
            let mut outputs = Vec::new();
            for (reg, inclusive) in [(2, true), (3, false)] {
                let out = insts
                    .iter()
                    .rev()
                    .find_map(|i| i.write(Reg::V(reg)))
                    .unwrap();
                assert_eq!(
                    shapes.get(&out),
                    Some(&Shape::Prefix(Op::AddU, src, mask, 0, inclusive))
                );
                outputs.push(out);
            }
            // An unsupported operation and a repeated addend both break the scan.
            for opcode in [0x08, 0x25] {
                p.blocks[0].insts[3].machine.opcode = opcode;
                let Fields::Valu(v) = &mut p.blocks[0].insts[3].fields else {
                    unreachable!()
                };
                v.dpp = None;
                let broken = &sections(&p, 0)[&0];
                assert!(outputs.iter().all(|v| !broken.shapes.contains_key(v)));
            }
        }
    }

    #[test]
    fn double_sum_requires_both_words_to_follow_the_same_lanes() {
        let mut words: Vec<u32> = vec![
            0xbeea_3dc1, // save EXEC in vcc
            0x0204_0080,
            0x0206_0280, // masked v[2:3] from v[0:1]
        ];
        for distance in [1, 2, 4, 8, 16] {
            for half in 0..2 {
                let dst = 4 + half;
                let src = 2 + half;
                if distance == 16 {
                    words.extend([0xd778_0000 | dst, 0x0201_0100 | src]);
                } else {
                    words.extend([0x7e00_02fa | dst << 17, 0xff01_6000 | distance << 8 | src]);
                }
            }
            words.extend([0xd564_0002, 0x0002_0902]); // v[2:3] += v[4:5]
        }
        words.extend([0xbefe_036a, 0xbf81_0000]);
        let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let mut p = crate::ir::build(&bytes, false, 6).unwrap();
        let insts = &p.blocks[0].insts;
        let mask = insts[0].write(Reg::S(crate::ir::VCC)).unwrap();
        let lo = insts[1].read(Reg::V(0)).unwrap();
        let hi = insts[2].read(Reg::V(1)).unwrap();
        let sum = insts
            .iter()
            .rev()
            .find(|i| i.name() == "v_add_f64")
            .unwrap();
        let outputs = [2, 3].map(|reg| sum.write(Reg::V(reg)).unwrap());
        let section = &sections(&p, 0)[&0];
        for (i, out) in outputs.iter().enumerate() {
            assert_eq!(
                section.shapes.get(out),
                Some(&Shape::ActiveF64(lo, hi, mask, i == 1))
            );
        }
        // Only the high word comes from a different partner.
        let Fields::Valu(v) = &mut p.blocks[0].insts[4].fields else {
            unreachable!()
        };
        v.dpp = None;
        let broken = &sections(&p, 0)[&0];
        assert!(outputs.iter().all(|out| !broken.shapes.contains_key(out)));
    }

    #[test]
    fn dpp_distinguishes_disabled_writes_zero_fill_and_unsupported_controls() {
        let route = |ctrl, bound_ctrl, lane| {
            dpp_lane(
                Dpp::Row {
                    ctrl,
                    row_mask: 0b1101,
                    bank_mask: 0b0111,
                    bound_ctrl,
                    fi: false,
                },
                lane,
            )
        };
        assert!(matches!(route(0x111, false, 32), Some(Fetch::Keep)));
        assert!(matches!(route(0x111, true, 32), Some(Fetch::Zero)));
        assert!(matches!(route(0x111, true, 16), Some(Fetch::Keep)));
        assert!(matches!(route(0x111, true, 63), Some(Fetch::Keep)));
        assert!(matches!(route(0x121, false, 48), Some(Fetch::Lane(63))));
        assert!(route(0x110, true, 0).is_none());
    }

    #[test]
    fn rounded_sums_require_sibling_subtrees_and_matching_halves() {
        let term = |lanes, src| Sym::Red {
            op: None,
            src: Value(src),
            mask: Value(3),
            ident: 0,
            lanes,
        };
        for level in 0..6 {
            let n = 1 << level;
            let run = (1u64 << n) - 1;
            for start in (0..64).step_by(n) {
                for peer in (0..64).step_by(n) {
                    assert_eq!(buddies(run << start, run << peer), peer == start ^ n);
                }
            }
        }
        assert!(!buddies(0b0101, 0b1010));
        assert_eq!(combine(Op::AddH, term(1, 1), term(4, 1)), Sym::Unknown);
        assert_eq!(combine(Op::Xor, term(1, 1), term(1, 1)), Sym::Unknown);
        assert_eq!(
            combine(Op::AddF, Sym::K(0x8000_0000), term(1, 1)),
            term(1, 1)
        );
        let pair = |bits| F64Reduce::from_halves(term(bits, 1), term(bits, 2)).unwrap();
        let (lo, hi) = pair(1).merge(pair(2)).unwrap().split_halves();
        assert_eq!(F64Reduce::from_halves(lo, hi), Some(pair(3)));
        assert!(F64Reduce::from_halves(hi, lo).is_none());
        assert!(pair(3).merge(pair(2)).is_none());
        assert!(F64Reduce::from_halves(term(1, 1), term(2, 2)).is_none());
    }
}
