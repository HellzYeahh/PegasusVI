//! Clean-room PegasusVI 2.0 DXIL IR Optimizer (`pegasus_opt`).
//!
//! All passes here are 100% vendor-neutral and mathematically exact (except
//! finite-proven `legacy_mul` collapse, which requires `nsz` fast-math and
//! strict finiteness proof, and `UMin` clamp elision, which honors the
//! module's `opt_umin_bounds` flag):
//!
//! 1. **Dead-Lane `rawBufferLoad` Mask Shrinking (`shrink_raw_buffer_loads`)**:
//!    Tightens `dx.op.rawBufferLoad.*` masks (`15 -> 7/3/1`, `7 -> 3/1`, `3 -> 1`)
//!    strictly to the contiguous prefix `[0..=max_extracted_lane]` when all
//!    uses are data-lane extracts (`0..4`).
//! 2. **Bitcast-Through-`Select` / `Phi` Canonicalization (`elim_bitcast_churn`)**:
//!    Rewrites `i32` `Select` and `Phi` nodes directly to `f32` (and `i16` to
//!    `half`) whenever all incoming operands and all uses are bitcast-compatible,
//!    eliminating redundant `bitcast` churn and unlocking downstream CSE/folding.
//! 3. **Integer Bit-Mask / Shift / Address Peepholes & Deep Bounds
//!    (`peephole_int_and_bounds`)**:
//!    - `lshr(shl(x, k), k) -> and(x, mask >> k)`
//!    - `shl(lshr(x, k), k) -> and(x, mask << k)`
//!    - `and(and(x, m1), m2) -> and(x, m1 & m2)`, `or(or)`, `xor(xor)`, `xor(x,x) -> 0`, `sub(x,x) -> 0`
//!    - `add(add(x, k1), k2) -> add(x, k1 + k2)`, `lshr(lshr)`, `shl(shl)`
//!    - `and(x, m) -> x` when `deep_u32_bound(x) <= m` and `m` is `(1<<k)-1`
//!    - `trunc(and(x, m)) -> trunc(x)` when `m` covers all target bits
//!    - Packed 16-bit lane unpack cancellation: `trunc_i16(or(zext_i16(lo), shl(hi, 16))) -> lo`,
//!      `trunc_i16(lshr(or(zext_i16(lo), shl(zext_i16(hi), 16)), 16)) -> hi`
//!    - Deep sound unsigned upper-bound analysis (`Ubfe`, `Countbits`, `UMin`, `UMax`,
//!      `SLOT_SHIFTS` `t253` bounded by `SHIFT_STRUCTURE = 0x80`, bounded `Phi`s)
//!    - Overflow-proof wrap-check elimination: `icmp iult (add a, b), b` -> `false`
//!      when `bound(a) + bound(b) <= u32::MAX` (elides redundant `shifted()` guards).
//! 4. **Provably-Finite `legacy_mul` Elision (`elim_provably_finite_legacy_mul`)**:
//!    When `nsz` (`fast_math & 0x08`) is active, simplifies `legacy_mul(a, b)`
//!    patterns to plain `FMul(a, b)` whenever both `a` and `b` are mathematically
//!    proven finite (never `±Inf` or `NaN`), with zero risk of `0 * Inf -> NaN`.
//! 5. **Exact Guarded-Select Dead-Lane Propagation (`elim_guarded_selects`)**:
//!    100% vendor-neutral backward lane-demand analysis eliminating redundant
//!    `EXEC`-guard `select(g, new, old)` instructions on intermediate VGPR
//!    temporaries whose results are only observed in lanes where `g` holds
//!    (inside matching/nested `select(g, ...)` arms or single-predecessor
//!    `CondBr(g, then, _)` guarded stores), preserving all live-out selects,
//!    `Phi` loop values, memory-indexing operands, and cross-lane wave/quad/
//!    derivative ops identically.

use super::{
    Bin, Cast, Const, FastMap, Module, Op, Term, Ty, TypeDef, V, for_each_operand, opt, pred,
    rewrite_operands, successors,
};
use crate::emit::shader::{ROOT_CBV_SPACE, SHIFT_STRUCTURE, SLOT_SHIFTS};

/// Sound IEEE-754 interval + FP-class over-approximation (`KnownFPClass` lattice).
///
/// Tracks `[lo, hi]` over finite values in `f64` alongside `may_nan` and `may_zero`.
/// All bounds are strictly conservative (with outward ULP slack on arithmetic) and
/// fixed-point iteration shrinks monotonically from `UNKNOWN` (`TOP`), guaranteeing
/// loop soundness on arbitrary reducible and irreducible CFGs.
#[derive(Clone, Copy, Debug, PartialEq)]
struct FpRange {
    lo: f64,
    hi: f64,
    may_nan: bool,
    may_zero: bool,
}

impl FpRange {
    /// Conservative finite ceiling below `f32::MAX` (`3.4028e38`) leaving billions of ULPs of margin.
    const MAX_FINITE: f64 = 3.0e38;
    /// Maximum finite binary16 (`half`) magnitude.
    const MAX_HALF: f64 = 65504.0;
    /// Minimum strictly normal non-zero magnitude (`~1000x` above `f32::MIN_POSITIVE` = `1.175e-38`,
    /// completely immune to GPU flush-to-zero / denorm-flush hardware modes).
    const MIN_NORMAL: f64 = 1.0e-35;

    const UNKNOWN: Self = Self {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
        may_nan: true,
        may_zero: true,
    };

    #[inline]
    fn exact(lo: f64, hi: f64, may_nan: bool) -> Self {
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Self::UNKNOWN;
        }
        let may_zero = !(lo >= Self::MIN_NORMAL || hi <= -Self::MIN_NORMAL);
        Self {
            lo,
            hi,
            may_nan,
            may_zero,
        }
    }

    /// Outward-widened range for arithmetic outputs to absorb `f32`/`f16` rounding safely.
    #[inline]
    fn widened(lo: f64, hi: f64, may_nan: bool) -> Self {
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Self::UNKNOWN;
        }
        let w_lo = if lo.is_finite() {
            if lo > 0.0 {
                lo * (1.0 - 1e-5)
            } else if lo < 0.0 {
                lo * (1.0 + 1e-5)
            } else {
                0.0
            }
        } else {
            lo
        };
        let w_hi = if hi.is_finite() {
            if hi > 0.0 {
                hi * (1.0 + 1e-5)
            } else if hi < 0.0 {
                hi * (1.0 - 1e-5)
            } else {
                0.0
            }
        } else {
            hi
        };
        Self::exact(w_lo, w_hi, may_nan)
    }

    #[inline]
    fn from_const_f64(x: f64) -> Self {
        if x.is_nan() {
            Self::UNKNOWN
        } else if x.is_infinite() {
            Self {
                lo: x,
                hi: x,
                may_nan: false,
                may_zero: false,
            }
        } else {
            Self::exact(x, x, false)
        }
    }

    #[inline]
    fn is_finite(self) -> bool {
        !self.may_nan
            && self.lo.is_finite()
            && self.hi.is_finite()
            && self.lo >= -Self::MAX_FINITE
            && self.hi <= Self::MAX_FINITE
            && self.lo <= self.hi
    }

    #[inline]
    fn is_strictly_nonzero_finite(self) -> bool {
        self.is_finite() && !self.may_zero
    }

    #[inline]
    fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
            may_nan: self.may_nan,
            may_zero: self.may_zero,
        }
    }

    #[inline]
    fn abs(self) -> Self {
        if self.lo >= 0.0 {
            Self::exact(self.lo, self.hi, self.may_nan)
        } else if self.hi <= 0.0 {
            Self::exact(-self.hi, -self.lo, self.may_nan)
        } else {
            Self::exact(0.0, (-self.lo).max(self.hi), self.may_nan)
        }
    }

    #[inline]
    fn join(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
            may_nan: self.may_nan || other.may_nan,
            may_zero: self.may_zero || other.may_zero,
        }
    }

    /// Monotone downward intersection with `old` (guarantees fixed-point monotonicity).
    #[inline]
    fn tighten_into(old: Self, cand: Self) -> Option<Self> {
        let lo = old.lo.max(cand.lo);
        let hi = old.hi.min(cand.hi);
        if lo > hi {
            return None;
        }
        let may_nan = old.may_nan && cand.may_nan;
        let may_zero =
            old.may_zero && cand.may_zero && !(lo >= Self::MIN_NORMAL || hi <= -Self::MIN_NORMAL);
        let next = Self {
            lo,
            hi,
            may_nan,
            may_zero,
        };
        if next != old { Some(next) } else { None }
    }

    /// IEEE 754-2008 / DXIL `FMax` (`maxNum`): returns non-NaN operand if the other is NaN.
    #[inline]
    fn fmax(a: Self, b: Self) -> Self {
        let may_nan = a.may_nan && b.may_nan;
        let lo = match (!a.may_nan, !b.may_nan) {
            (true, true) => a.lo.max(b.lo),
            (true, false) => a.lo,
            (false, true) => b.lo,
            (false, false) => a.lo.min(b.lo),
        };
        let hi = a.hi.max(b.hi);
        Self::exact(lo, hi, may_nan)
    }

    /// IEEE 754-2008 / DXIL `FMin` (`minNum`): returns non-NaN operand if the other is NaN.
    #[inline]
    fn fmin(a: Self, b: Self) -> Self {
        let may_nan = a.may_nan && b.may_nan;
        let lo = a.lo.min(b.lo);
        let hi = match (!a.may_nan, !b.may_nan) {
            (true, true) => a.hi.min(b.hi),
            (true, false) => a.hi,
            (false, true) => b.hi,
            (false, false) => a.hi.max(b.hi),
        };
        Self::exact(lo, hi, may_nan)
    }

    #[inline]
    fn add(a: Self, b: Self) -> Self {
        if a.may_nan || b.may_nan {
            return Self::UNKNOWN;
        }
        if a.is_finite() && b.is_finite() {
            let lo = a.lo + b.lo;
            let hi = a.hi + b.hi;
            if lo.abs() <= Self::MAX_FINITE && hi.abs() <= Self::MAX_FINITE {
                return Self::widened(lo, hi, false);
            }
        }
        // Semi-infinite addition is NaN-free when infinities cannot oppose (`+Inf + -Inf`).
        if a.lo > f64::NEG_INFINITY && b.lo > f64::NEG_INFINITY {
            return Self::widened(a.lo + b.lo, f64::INFINITY, false);
        }
        if a.hi < f64::INFINITY && b.hi < f64::INFINITY {
            return Self::widened(f64::NEG_INFINITY, a.hi + b.hi, false);
        }
        Self::UNKNOWN
    }

    #[inline]
    fn mul_square(a: Self) -> Self {
        if a.may_nan {
            return Self::UNKNOWN;
        }
        if a.is_finite() {
            let sq = |v: f64| v * v;
            let (lo, hi) = if a.lo >= 0.0 {
                (sq(a.lo), sq(a.hi))
            } else if a.hi <= 0.0 {
                (sq(a.hi), sq(a.lo))
            } else {
                (0.0, sq(a.lo).max(sq(a.hi)))
            };
            if hi <= Self::MAX_FINITE {
                return Self::widened(lo, hi, false);
            }
        }
        // Any non-NaN square is guaranteed `>= 0.0` (including `(±Inf)^2 = +Inf`, `(±0)^2 = +0`).
        let lo = if a.lo >= Self::MIN_NORMAL {
            (a.lo * a.lo).min(Self::MAX_FINITE)
        } else if a.hi <= -Self::MIN_NORMAL {
            (a.hi * a.hi).min(Self::MAX_FINITE)
        } else {
            0.0
        };
        Self::widened(lo, f64::INFINITY, false)
    }

    #[inline]
    fn mul(a: Self, b: Self) -> Self {
        if a.may_nan || b.may_nan {
            return Self::UNKNOWN;
        }
        if a.is_finite() && b.is_finite() {
            let p0 = a.lo * b.lo;
            let p1 = a.lo * b.hi;
            let p2 = a.hi * b.lo;
            let p3 = a.hi * b.hi;
            let lo = p0.min(p1).min(p2).min(p3);
            let hi = p0.max(p1).max(p2).max(p3);
            if lo.abs() <= Self::MAX_FINITE && hi.abs() <= Self::MAX_FINITE {
                return Self::widened(lo, hi, false);
            }
        }
        // Strictly positive finite * non-negative semi-infinite cannot produce `0 * Inf = NaN`.
        if a.is_strictly_nonzero_finite() && a.lo >= Self::MIN_NORMAL && b.lo >= 0.0 {
            return Self::widened(a.lo * b.lo, f64::INFINITY, false);
        }
        if b.is_strictly_nonzero_finite() && b.lo >= Self::MIN_NORMAL && a.lo >= 0.0 {
            return Self::widened(b.lo * a.lo, f64::INFINITY, false);
        }
        Self::UNKNOWN
    }

    #[inline]
    fn div(a: Self, b: Self) -> Self {
        if !a.is_finite() || b.may_nan {
            return Self::UNKNOWN;
        }
        if b.lo >= Self::MIN_NORMAL {
            let inv_lo = if b.hi.is_finite() { 1.0 / b.hi } else { 0.0 };
            let inv_hi = 1.0 / b.lo;
            if inv_hi <= Self::MAX_FINITE {
                return Self::mul(a, Self::widened(inv_lo, inv_hi, false));
            }
        } else if b.hi <= -Self::MIN_NORMAL {
            let inv_lo = 1.0 / b.hi;
            let inv_hi = if b.lo.is_finite() { 1.0 / b.lo } else { 0.0 };
            if inv_lo.abs() <= Self::MAX_FINITE {
                return Self::mul(a, Self::widened(inv_lo, inv_hi, false));
            }
        }
        Self::UNKNOWN
    }
}

#[inline]
fn decode_f16_bits(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 31 {
        if frac == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else if exp == 0 {
        if frac == 0 {
            sign * 0.0
        } else {
            sign * (frac as f64) * 2.0f64.powi(-24)
        }
    } else {
        sign * (1.0 + (frac as f64) / 1024.0) * 2.0f64.powi(exp - 15)
    }
}

impl Module {
    /// Runs PegasusVI 2.0/2.2 clean-room IR passes integrated with `Module::optimise`.
    pub(crate) fn pegasus_optimise_round(&mut self, passes: u32) -> bool {
        let mut changed = false;
        if passes & opt::FOLD != 0 {
            changed |= self.elim_guarded_selects();
            changed |= self.elim_bitcast_churn();
            changed |= self.peephole_int_and_bounds();
            if self.fast_math & 0x08 != 0 {
                changed |= self.elim_provably_finite_legacy_mul();
            }
        }
        if passes & (opt::REUSE | opt::FIXED) != 0 {
            changed |= self.uniformize_heap_handles();
            changed |= self.hoist_handles_and_host_tables();
        }
        changed
    }

    /// Post-DCE clean-room passes that inspect final live uses.
    pub(crate) fn pegasus_optimise_post_dce(&mut self, passes: u32) {
        if passes & opt::DEAD != 0 {
            self.shrink_raw_buffer_loads();
        }
    }

    // ---- 1. Dead-lane rawBufferLoad mask shrinking ----

    /// Tightens `dx.op.rawBufferLoad.*` masks to the smallest contiguous prefix
    /// `{1, 3, 7, 15}` covering all extracted data lanes (`0..=3`).
    fn shrink_raw_buffer_loads(&mut self) {
        let n = self.insts.len();
        if n == 0 {
            return;
        }
        let is_raw_load: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.rawBufferLoad."))
            .collect();
        if !is_raw_load.iter().any(|&b| b) {
            return;
        }

        // Track maximum extracted data lane (0..=3) for each instruction;
        // `u8::MAX` marks an instruction with any non-data-extract user (e.g. lane 4 status).
        const UNSAFE: u8 = 0xFF;
        const UNUSED: u8 = 0xFE;
        let mut max_lane = vec![UNUSED; n];

        let reached = self.reached();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                match &self.insts[id as usize].op {
                    Op::Extract(V::Inst(src), lane) if *lane < 4 => {
                        let slot = &mut max_lane[*src as usize];
                        if *slot != UNSAFE {
                            let l = *lane as u8;
                            *slot = if *slot == UNUSED { l } else { (*slot).max(l) };
                        }
                    }
                    other => {
                        for_each_operand(other, |v| {
                            if let V::Inst(src) = v {
                                max_lane[src as usize] = UNSAFE;
                            }
                        });
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                max_lane[c as usize] = UNSAFE;
            }
        }

        // Apply contiguous mask tightening on live `rawBufferLoad` instructions.
        let mut patches: Vec<(usize, u8)> = Vec::new();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                let hi = max_lane[id as usize];
                if hi >= 3 {
                    // Already needs lane 3 (mask=15), unused, or unsafe.
                    continue;
                }
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                if !is_raw_load[*f as usize] || args.len() < 5 {
                    continue;
                }
                if self.int_k(args[0]).is_none_or(|(_, code)| code != 139) {
                    continue;
                }
                let Some((_, cur_mask)) = self.int_k(args[4]) else {
                    continue;
                };
                let needed_mask = (1u8 << (hi + 1)) - 1;
                if u64::from(needed_mask) < cur_mask {
                    patches.push((id as usize, needed_mask));
                }
            }
        }

        for (idx, needed_mask) in patches {
            let mask_val = self.i8(needed_mask);
            if let Op::Call(_, args) = &mut self.insts[idx].op {
                args[4] = mask_val;
            }
        }
    }

    // ---- 2. Bitcast-through-Select / Phi canonicalization ----

    /// Converts a constant or bitcast operand `v` from `src_ty` to `dst_ty`
    /// (`i32 <-> f32` or `i16 <-> half`) without emitting any new instructions.
    fn unwrap_bitcast_operand(&mut self, v: V, dst_ty: Ty) -> Option<V> {
        let dst_def = self.types[dst_ty.0 as usize].clone();
        match v {
            V::Inst(id) => {
                if let Op::Cast(Cast::Bitcast, inner) = self.insts[id as usize].op
                    && self.type_of(inner) == dst_ty
                {
                    return Some(inner);
                }
                None
            }
            V::Const(ci) => {
                let (cty, cval) = self.consts[ci as usize].clone();
                let src_def = self.types[cty.0 as usize].clone();
                match (src_def, cval, dst_def) {
                    (_, Const::Undef, _) => Some(self.undef(dst_ty)),
                    (TypeDef::Int(32), Const::Int(bits), TypeDef::Float) => {
                        Some(self.f32(bits as u32))
                    }
                    (TypeDef::Float, Const::Float(bits), TypeDef::Int(32)) => Some(self.i32(bits)),
                    (TypeDef::Int(16), Const::Int(bits), TypeDef::Half) => {
                        Some(self.f16(bits as u16))
                    }
                    (TypeDef::Half, Const::Half(bits), TypeDef::Int(16)) => Some(self.i16(bits)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Rewrites connected components of `Select` and `Phi` instructions whose
    /// boundary inputs and uses are all bitcast-compatible into their canonical
    /// scalar type (`i32 <-> f32`, `i16 <-> half`) without inserting any new bitcast.
    fn elim_bitcast_churn(&mut self) -> bool {
        let mut any = false;
        let pairs: [(TypeDef, TypeDef); 4] = [
            (TypeDef::Int(32), TypeDef::Float),
            (TypeDef::Float, TypeDef::Int(32)),
            (TypeDef::Int(16), TypeDef::Half),
            (TypeDef::Half, TypeDef::Int(16)),
        ];
        for (src_def, dst_def) in pairs {
            let (Some(&src_id), Some(&dst_id)) =
                (self.type_ids.get(&src_def), self.type_ids.get(&dst_def))
            else {
                continue;
            };
            if self.elim_bitcast_churn_pair(Ty(src_id), Ty(dst_id)) {
                any = true;
            }
        }
        any
    }

    fn can_unwrap_bitcast_imm(&self, v: V, dst_ty: Ty) -> bool {
        match v {
            V::Inst(id) => {
                matches!(self.insts[id as usize].op, Op::Cast(Cast::Bitcast, inner) if self.type_of(inner) == dst_ty)
            }
            V::Const(ci) => {
                let (cty, cval) = &self.consts[ci as usize];
                let src_def = &self.types[cty.0 as usize];
                let dst_def = &self.types[dst_ty.0 as usize];
                matches!(
                    (src_def, cval, dst_def),
                    (_, Const::Undef, _)
                        | (TypeDef::Int(32), Const::Int(_), TypeDef::Float)
                        | (TypeDef::Float, Const::Float(_), TypeDef::Int(32))
                        | (TypeDef::Int(16), Const::Int(_), TypeDef::Half)
                        | (TypeDef::Half, Const::Half(_), TypeDef::Int(16))
                )
            }
            _ => false,
        }
    }

    fn elim_bitcast_churn_pair(&mut self, src_ty: Ty, dst_ty: Ty) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let reached = self.reached();

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum UseKind {
            BitcastToDst,
            SelectOrPhiVal,
            Other,
        }

        // Scan ALL blocks for uses so no block (even unreachable before DCE) can end up ill-typed.
        let mut users: Vec<Vec<(u32, UseKind)>> = vec![Vec::new(); n];
        let mut cand = vec![false; n];
        let mut cand_ids: Vec<u32> = Vec::new();

        for (bi, blk) in self.blocks.iter().enumerate() {
            let live = reached[bi];
            for &id in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[id as usize];
                if live && inst.ty == src_ty && matches!(inst.op, Op::Select(..) | Op::Phi(..)) {
                    cand[id as usize] = true;
                    cand_ids.push(id);
                }
                match &inst.op {
                    Op::Cast(Cast::Bitcast, V::Inst(src)) if inst.ty == dst_ty => {
                        users[*src as usize].push((id, UseKind::BitcastToDst));
                    }
                    Op::Select(cond, t, f) => {
                        if let V::Inst(s) = *cond {
                            users[s as usize].push((id, UseKind::Other));
                        }
                        let uk = if live && inst.ty == src_ty {
                            UseKind::SelectOrPhiVal
                        } else {
                            UseKind::Other
                        };
                        if let V::Inst(s) = *t {
                            users[s as usize].push((id, uk));
                        }
                        if let V::Inst(s) = *f {
                            users[s as usize].push((id, uk));
                        }
                    }
                    Op::Phi(incoming) => {
                        let uk = if live && inst.ty == src_ty {
                            UseKind::SelectOrPhiVal
                        } else {
                            UseKind::Other
                        };
                        for &(v, _) in incoming {
                            if let V::Inst(s) = v
                                && s != id
                            {
                                users[s as usize].push((id, uk));
                            }
                        }
                    }
                    other => {
                        for_each_operand(other, |v| {
                            if let V::Inst(s) = v {
                                users[s as usize].push((id, UseKind::Other));
                            }
                        });
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                users[c as usize].push((u32::MAX, UseKind::Other));
            }
        }

        if cand_ids.is_empty() {
            return false;
        }

        // Fixed-point pruning: a candidate survives iff every value operand is either
        // directly unwrappable to `dst_ty` or another surviving candidate, and every use
        // is either a `Bitcast -> dst_ty` or a value operand of another surviving candidate.
        loop {
            let mut pruned = false;
            for &id in &cand_ids {
                if !cand[id as usize] {
                    continue;
                }
                let ok_inputs = match &self.insts[id as usize].op {
                    Op::Select(_, t, f) => {
                        let ok_v = |v: V| {
                            self.can_unwrap_bitcast_imm(v, dst_ty)
                                || matches!(v, V::Inst(s) if cand[s as usize])
                        };
                        ok_v(*t) && ok_v(*f)
                    }
                    Op::Phi(incoming) => incoming.iter().all(|&(v, _)| {
                        v == V::Inst(id)
                            || self.can_unwrap_bitcast_imm(v, dst_ty)
                            || matches!(v, V::Inst(s) if cand[s as usize])
                    }),
                    _ => false,
                };
                let ok_uses = ok_inputs
                    && users[id as usize].iter().all(|&(u, kind)| match kind {
                        UseKind::BitcastToDst => true,
                        UseKind::SelectOrPhiVal => cand[u as usize],
                        UseKind::Other => false,
                    });
                if !ok_uses {
                    cand[id as usize] = false;
                    pruned = true;
                }
            }
            if !pruned {
                break;
            }
        }

        // Keep only connected components of `cand` that actually eliminate at least one `Bitcast`.
        let mut useful = vec![false; n];
        let mut queue: Vec<u32> = Vec::new();
        for &id in &cand_ids {
            if !cand[id as usize] {
                continue;
            }
            let has_bc_user = users[id as usize]
                .iter()
                .any(|&(_, k)| k == UseKind::BitcastToDst);
            let is_bc_input = |v: V| {
                matches!(
                    v,
                    V::Inst(s) if matches!(self.insts[s as usize].op, Op::Cast(Cast::Bitcast, _))
                )
            };
            let has_bc_in = match &self.insts[id as usize].op {
                Op::Select(_, t, f) => is_bc_input(*t) || is_bc_input(*f),
                Op::Phi(incoming) => incoming.iter().any(|&(v, _)| is_bc_input(v)),
                _ => false,
            };
            if has_bc_user || has_bc_in {
                useful[id as usize] = true;
                queue.push(id);
            }
        }

        while let Some(id) = queue.pop() {
            // Propagate to candidate operands and candidate users (undirected component closure).
            match &self.insts[id as usize].op {
                Op::Select(_, t, f) => {
                    for v in [*t, *f] {
                        if let V::Inst(src_id) = v
                            && cand[src_id as usize]
                            && !useful[src_id as usize]
                        {
                            useful[src_id as usize] = true;
                            queue.push(src_id);
                        }
                    }
                }
                Op::Phi(incoming) => {
                    for &(v, _) in incoming {
                        if let V::Inst(src_id) = v
                            && cand[src_id as usize]
                            && !useful[src_id as usize]
                        {
                            useful[src_id as usize] = true;
                            queue.push(src_id);
                        }
                    }
                }
                _ => {}
            }
            for &(u, kind) in &users[id as usize] {
                if kind == UseKind::SelectOrPhiVal && cand[u as usize] && !useful[u as usize] {
                    useful[u as usize] = true;
                    queue.push(u);
                }
            }
        }

        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut changed = false;

        for &id in &cand_ids {
            if !useful[id as usize] {
                continue;
            }
            match self.insts[id as usize].op.clone() {
                Op::Select(cond, t, f) => {
                    let nt = if matches!(t, V::Inst(s) if useful[s as usize]) {
                        t
                    } else {
                        self.unwrap_bitcast_operand(t, dst_ty)
                            .expect("validated bitcast operand")
                    };
                    let nf = if matches!(f, V::Inst(s) if useful[s as usize]) {
                        f
                    } else {
                        self.unwrap_bitcast_operand(f, dst_ty)
                            .expect("validated bitcast operand")
                    };
                    self.insts[id as usize].ty = dst_ty;
                    self.insts[id as usize].op = Op::Select(cond, nt, nf);
                }
                Op::Phi(incoming) => {
                    let mut new_in = Vec::with_capacity(incoming.len());
                    for (val, from) in incoming {
                        let nv = if val == V::Inst(id)
                            || matches!(val, V::Inst(s) if useful[s as usize])
                        {
                            val
                        } else {
                            self.unwrap_bitcast_operand(val, dst_ty)
                                .expect("validated bitcast operand")
                        };
                        new_in.push((nv, from));
                    }
                    self.insts[id as usize].ty = dst_ty;
                    self.insts[id as usize].op = Op::Phi(new_in);
                }
                _ => continue,
            }
            for &(u, kind) in &users[id as usize] {
                if kind == UseKind::BitcastToDst {
                    repl[u as usize] = Some(V::Inst(id));
                }
            }
            changed = true;
        }

        if changed {
            self.apply_replacements(&repl);
        }
        changed
    }

    // ---- 3. Integer peepholes, packed-16 unpack cancellation & deep bounds ----

    /// Sound upper bound on an unsigned 32-bit integer value, extending `opt::u32_max_bound`
    /// with `Ubfe`, `Countbits`, `UMax`, `Mul`, `SLOT_SHIFTS` (`<= 0x80`), and bounded `Phi`s.
    fn deep_u32_bound(&self, v: V, depth: u32, shifts_fn: Option<(u32, u32, u32)>) -> u32 {
        if let Some((bits, k)) = self.int_k(v) {
            return if bits <= 32 { k as u32 } else { u32::MAX };
        }
        if depth == 0 {
            return u32::MAX;
        }
        let V::Inst(i) = v else {
            return u32::MAX;
        };
        let inst = &self.insts[i as usize];
        match &inst.op {
            Op::Bin(Bin::And, a, b) => self
                .deep_u32_bound(*a, depth - 1, shifts_fn)
                .min(self.deep_u32_bound(*b, depth - 1, shifts_fn)),
            Op::Bin(Bin::LShr, a, b) => match self.int_k(*b) {
                Some((_, s)) if s < 32 => {
                    self.deep_u32_bound(*a, depth - 1, shifts_fn) >> (s as u32)
                }
                _ => u32::MAX,
            },
            Op::Bin(Bin::Shl, a, b) => match self.int_k(*b) {
                Some((_, 0)) => self.deep_u32_bound(*a, depth - 1, shifts_fn),
                Some((_, s)) if s < 32 => {
                    let s = s as u32;
                    let ba = self.deep_u32_bound(*a, depth - 1, shifts_fn);
                    if ba <= (u32::MAX >> s) {
                        ba << s
                    } else {
                        u32::MAX
                    }
                }
                _ => u32::MAX,
            },
            Op::Bin(Bin::Add, a, b) => self
                .deep_u32_bound(*a, depth - 1, shifts_fn)
                .checked_add(self.deep_u32_bound(*b, depth - 1, shifts_fn))
                .unwrap_or(u32::MAX),
            Op::Bin(Bin::Mul, a, b) => self
                .deep_u32_bound(*a, depth - 1, shifts_fn)
                .checked_mul(self.deep_u32_bound(*b, depth - 1, shifts_fn))
                .unwrap_or(u32::MAX),
            Op::Bin(Bin::Or, a, b) => {
                let u = self.deep_u32_bound(*a, depth - 1, shifts_fn)
                    | self.deep_u32_bound(*b, depth - 1, shifts_fn);
                if u == 0 {
                    0
                } else {
                    u32::MAX >> u.leading_zeros()
                }
            }
            Op::Select(_, t, f) => self
                .deep_u32_bound(*t, depth - 1, shifts_fn)
                .max(self.deep_u32_bound(*f, depth - 1, shifts_fn)),
            Op::Cast(Cast::ZExt, x) => match self.int_bits_of(self.type_of(*x)) {
                Some(bits) if bits < 32 => (1u32 << bits) - 1,
                _ => u32::MAX,
            },
            Op::Phi(incoming) if !incoming.is_empty() => {
                let mut hi = 0u32;
                for &(val, _) in incoming {
                    if val == V::Inst(i) {
                        continue;
                    }
                    let b = self.deep_u32_bound(val, depth - 1, shifts_fn);
                    if b == u32::MAX {
                        return u32::MAX;
                    }
                    hi = hi.max(b);
                }
                hi
            }
            Op::Extract(V::Inst(src), 0) => {
                // `t<SLOT_SHIFTS>` (`t253` space 1) entries are guaranteed by the host to be
                // `0, 4, 8, 12` or `SHIFT_STRUCTURE` (`0x80`).
                if let Some((raw_i32, annotate, binding)) = shifts_fn
                    && self.is_slot_shifts_load(*src, raw_i32, annotate, binding)
                {
                    return SHIFT_STRUCTURE;
                }
                u32::MAX
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                match (name, args.first().and_then(|&c| self.int_k(c)).map(|k| k.1)) {
                    // UMin(40)
                    ("dx.op.binary.i32", Some(40)) if args.len() == 3 => self
                        .deep_u32_bound(args[1], depth - 1, shifts_fn)
                        .min(self.deep_u32_bound(args[2], depth - 1, shifts_fn)),
                    // UMax(39)
                    ("dx.op.binary.i32", Some(39)) if args.len() == 3 => self
                        .deep_u32_bound(args[1], depth - 1, shifts_fn)
                        .max(self.deep_u32_bound(args[2], depth - 1, shifts_fn)),
                    // Ubfe(52): width is args[1], masked to 5 bits [0..31]
                    ("dx.op.tertiary.i32", Some(52)) if args.len() == 4 => {
                        match self.int_k(args[1]) {
                            Some((_, w)) => {
                                let w = (w as u32) & 31;
                                if w == 0 { 0 } else { (1u32 << w) - 1 }
                            }
                            None => u32::MAX,
                        }
                    }
                    // Countbits(31): always in 0..=32
                    ("dx.op.unaryBits.i32", Some(31)) => 32,
                    _ => u32::MAX,
                }
            }
            _ => u32::MAX,
        }
    }

    fn int_bits_of(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(b) => Some(b),
            _ => None,
        }
    }

    /// Finds `(dx.op.rawBufferLoad.i32, dx.op.annotateHandle, dx.op.createHandleFromBinding)` ids.
    fn shifts_func_ids(&self) -> Option<(u32, u32, u32)> {
        let (mut load_fn, mut ann_fn, mut bind_fn) = (None, None, None);
        for (fid, decl) in self.funcs.iter().enumerate() {
            match decl.name.as_str() {
                "dx.op.rawBufferLoad.i32" => load_fn = Some(fid as u32),
                "dx.op.annotateHandle" => ann_fn = Some(fid as u32),
                "dx.op.createHandleFromBinding" => bind_fn = Some(fid as u32),
                _ => {}
            }
        }
        Some((load_fn?, ann_fn?, bind_fn?))
    }

    /// Returns true iff `load_id` is a `dx.op.rawBufferLoad.i32` reading `t<SLOT_SHIFTS>` space `ROOT_CBV_SPACE`.
    fn is_slot_shifts_load(&self, load_id: u32, raw_i32: u32, annotate: u32, binding: u32) -> bool {
        let Op::Call(f, args) = &self.insts[load_id as usize].op else {
            return false;
        };
        if *f != raw_i32 || args.len() < 2 {
            return false;
        }
        let V::Inst(ann_id) = args[1] else {
            return false;
        };
        let Op::Call(af, aargs) = &self.insts[ann_id as usize].op else {
            return false;
        };
        if *af != annotate || aargs.len() < 2 {
            return false;
        }
        let V::Inst(bind_id) = aargs[1] else {
            return false;
        };
        let Op::Call(bf, bargs) = &self.insts[bind_id as usize].op else {
            return false;
        };
        if *bf != binding || bargs.len() < 2 {
            return false;
        }
        let V::Const(bind_c) = bargs[1] else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[bind_c as usize].1 else {
            return false;
        };
        let read_u32 = |slot: usize| -> Option<u32> {
            let &cid = fields.get(slot)?;
            match self.consts[cid as usize].1 {
                Const::Int(raw) => Some(raw as u32),
                _ => None,
            }
        };
        read_u32(0) == Some(u32::from(SLOT_SHIFTS))
            && read_u32(2) == Some(ROOT_CBV_SPACE)
            && read_u32(3) == Some(0)
    }

    /// Runs exact integer bit/shift/add/and peepholes, packed 16-bit lane unpack
    /// cancellation, overflow-proof wrap-check elimination, and deep `UMin` elision.
    fn peephole_int_and_bounds(&mut self) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let reached = self.reached();
        let shifts_fn = self.shifts_func_ids();
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut changed = false;

        for bi in 0..self.blocks.len() {
            if !reached[bi] {
                continue;
            }
            let body = self.blocks[bi].body.clone();
            for i in body {
                let ty = self.insts[i as usize].ty;
                let op = self.insts[i as usize].op.clone();
                match op {
                    Op::Bin(bop, a, b) => {
                        let Some(bits) = self.int_bits_of(ty) else {
                            continue;
                        };
                        let full = if bits == 64 {
                            u64::MAX
                        } else {
                            (1u64 << bits) - 1
                        };
                        let kb = self.int_k(b).map(|k| k.1);

                        // Self-cancelling identities: `x ^ x -> 0`, `x - x -> 0`.
                        if a == b && matches!(bop, Bin::Xor | Bin::Sub) {
                            let z = self.int_const(ty, 0);
                            repl[i as usize] = Some(z);
                            changed = true;
                            continue;
                        }

                        match bop {
                            // `lshr(shl(x, k), k) -> and(x, full >> k)`
                            // `lshr(lshr(x, k1), k2) -> lshr(x, k1 + k2)` (when k1 + k2 < bits)
                            Bin::LShr => {
                                if let (Some(k2), V::Inst(ai)) = (kb, a) {
                                    match self.insts[ai as usize].op {
                                        Op::Bin(Bin::Shl, x, k1v)
                                            if k2 > 0
                                                && k2 < u64::from(bits)
                                                && self
                                                    .int_k(k1v)
                                                    .is_some_and(|(_, k1)| k1 == k2) =>
                                        {
                                            let m = self.int_const(ty, sign_ext(bits, full >> k2));
                                            self.insts[i as usize].op = Op::Bin(Bin::And, x, m);
                                            changed = true;
                                            continue;
                                        }
                                        Op::Bin(Bin::LShr, x, k1v)
                                            if let Some((_, k1)) = self.int_k(k1v)
                                                && k1 + k2 < u64::from(bits) =>
                                        {
                                            let s = self.int_const(ty, sign_ext(bits, k1 + k2));
                                            self.insts[i as usize].op = Op::Bin(Bin::LShr, x, s);
                                            changed = true;
                                            continue;
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            // `shl(lshr(x, k), k) -> and(x, full << k)`
                            // `shl(shl(x, k1), k2) -> shl(x, k1 + k2)` (when k1 + k2 < bits)
                            Bin::Shl => {
                                if let (Some(k2), V::Inst(ai)) = (kb, a) {
                                    match self.insts[ai as usize].op {
                                        Op::Bin(Bin::LShr, x, k1v)
                                            if k2 > 0
                                                && k2 < u64::from(bits)
                                                && self
                                                    .int_k(k1v)
                                                    .is_some_and(|(_, k1)| k1 == k2) =>
                                        {
                                            let m = self
                                                .int_const(ty, sign_ext(bits, (full << k2) & full));
                                            self.insts[i as usize].op = Op::Bin(Bin::And, x, m);
                                            changed = true;
                                            continue;
                                        }
                                        Op::Bin(Bin::Shl, x, k1v)
                                            if let Some((_, k1)) = self.int_k(k1v)
                                                && k1 + k2 < u64::from(bits) =>
                                        {
                                            let s = self.int_const(ty, sign_ext(bits, k1 + k2));
                                            self.insts[i as usize].op = Op::Bin(Bin::Shl, x, s);
                                            changed = true;
                                            continue;
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            // `and(and(x, m1), m2) -> and(x, m1 & m2)`
                            // `and(x, (1<<k)-1) -> x` when `deep_u32_bound(x) <= (1<<k)-1`
                            Bin::And => {
                                if let Some(m2) = kb {
                                    if bits == 32 {
                                        let m32 = m2 as u32;
                                        if m32 != u32::MAX
                                            && (m32 & m32.wrapping_add(1)) == 0
                                            && self.deep_u32_bound(a, 6, shifts_fn) <= m32
                                        {
                                            repl[i as usize] = Some(a);
                                            changed = true;
                                            continue;
                                        }
                                    }
                                    if let V::Inst(ai) = a
                                        && let Op::Bin(Bin::And, x, m1v) =
                                            self.insts[ai as usize].op
                                        && let Some((_, m1)) = self.int_k(m1v)
                                    {
                                        let m = self.int_const(ty, sign_ext(bits, m1 & m2));
                                        self.insts[i as usize].op = Op::Bin(Bin::And, x, m);
                                        changed = true;
                                        continue;
                                    }
                                }
                            }
                            // `or(or(x, m1), m2) -> or(x, m1 | m2)`
                            Bin::Or => {
                                if let (Some(m2), V::Inst(ai)) = (kb, a)
                                    && let Op::Bin(Bin::Or, x, m1v) = self.insts[ai as usize].op
                                    && let Some((_, m1)) = self.int_k(m1v)
                                {
                                    let m = self.int_const(ty, sign_ext(bits, m1 | m2));
                                    self.insts[i as usize].op = Op::Bin(Bin::Or, x, m);
                                    changed = true;
                                    continue;
                                }
                            }
                            // `xor(xor(x, m1), m2) -> xor(x, m1 ^ m2)`
                            Bin::Xor => {
                                if let (Some(m2), V::Inst(ai)) = (kb, a)
                                    && let Op::Bin(Bin::Xor, x, m1v) = self.insts[ai as usize].op
                                    && let Some((_, m1)) = self.int_k(m1v)
                                {
                                    let m = self.int_const(ty, sign_ext(bits, m1 ^ m2));
                                    self.insts[i as usize].op = Op::Bin(Bin::Xor, x, m);
                                    changed = true;
                                    continue;
                                }
                            }
                            // `add(add(x, k1), k2) -> add(x, k1 + k2)`
                            Bin::Add => {
                                if let (Some(k2), V::Inst(ai)) = (kb, a)
                                    && let Op::Bin(Bin::Add, x, k1v) = self.insts[ai as usize].op
                                    && let Some((_, k1)) = self.int_k(k1v)
                                {
                                    let sum = k1.wrapping_add(k2) & full;
                                    let kv = self.int_const(ty, sign_ext(bits, sum));
                                    self.insts[i as usize].op = Op::Bin(Bin::Add, x, kv);
                                    changed = true;
                                    continue;
                                }
                            }
                            _ => {}
                        }
                    }

                    // Trunc peepholes + packed 16-bit lane unpack cancellation.
                    Op::Cast(Cast::Trunc, V::Inst(src)) => {
                        let Some(dst_bits) = self.int_bits_of(ty) else {
                            continue;
                        };
                        let dst_mask = if dst_bits == 64 {
                            u64::MAX
                        } else {
                            (1u64 << dst_bits) - 1
                        };
                        match self.insts[src as usize].op.clone() {
                            // `trunc(and(x, m)) -> trunc(x)` when `m` preserves all target bits.
                            Op::Bin(Bin::And, x, mv)
                                if self
                                    .int_k(mv)
                                    .is_some_and(|(_, m)| (m & dst_mask) == dst_mask) =>
                            {
                                self.insts[i as usize].op = Op::Cast(Cast::Trunc, x);
                                changed = true;
                                continue;
                            }
                            // Packed low-half extraction:
                            // `trunc_i16(or(lo, shl(hi, 16))) -> trunc_i16(lo)`
                            // `trunc_i16(or(lo, and(old, 0xFFFF_0000))) -> trunc_i16(lo)`
                            Op::Bin(Bin::Or, x, y) if dst_bits == 16 => {
                                let low16_zero = |v: V| -> bool {
                                    matches!(
                                        v,
                                        V::Inst(si) if match self.insts[si as usize].op {
                                            Op::Bin(Bin::Shl, _, sh) => self.int_k(sh).is_some_and(|(_, k)| k >= 16),
                                            Op::Bin(Bin::And, _, mv) => self.int_k(mv).is_some_and(|(_, m)| (m & 0xFFFF) == 0),
                                            _ => false,
                                        }
                                    )
                                };
                                if low16_zero(y) {
                                    self.insts[i as usize].op = Op::Cast(Cast::Trunc, x);
                                    changed = true;
                                    continue;
                                } else if low16_zero(x) {
                                    self.insts[i as usize].op = Op::Cast(Cast::Trunc, y);
                                    changed = true;
                                    continue;
                                }
                            }
                            // Packed high-half extraction:
                            // `trunc_i16(lshr(or(lo_u16, shl(hi, 16)), 16)) -> trunc_i16(hi)`
                            Op::Bin(Bin::LShr, V::Inst(or_id), shv)
                                if dst_bits == 16
                                    && self.int_k(shv).is_some_and(|(_, k)| k == 16) =>
                            {
                                if let Op::Bin(Bin::Or, x, y) = self.insts[or_id as usize].op {
                                    let extract_hi = |lo_side: V, hi_side: V| -> Option<V> {
                                        if self.deep_u32_bound(lo_side, 4, shifts_fn) > 0xFFFF {
                                            return None;
                                        }
                                        let V::Inst(si) = hi_side else {
                                            return None;
                                        };
                                        if let Op::Bin(Bin::Shl, hi, sh2) =
                                            self.insts[si as usize].op
                                            && self.int_k(sh2).is_some_and(|(_, k)| k == 16)
                                        {
                                            return Some(hi);
                                        }
                                        None
                                    };
                                    if let Some(hi) = extract_hi(x, y).or_else(|| extract_hi(y, x))
                                    {
                                        self.insts[i as usize].op = Op::Cast(Cast::Trunc, hi);
                                        changed = true;
                                        continue;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }

                    // Overflow-proof wrap check elimination:
                    // `icmp iult (add a, b), b` (or `a`) -> `false` when `bound(a) + bound(b) <= u32::MAX`.
                    Op::Cmp(pred::IULT, V::Inst(lhs), rhs) => {
                        if self.int_bits_of(self.insts[lhs as usize].ty) == Some(32)
                            && let Op::Bin(Bin::Add, a, b) = self.insts[lhs as usize].op
                            && (rhs == a || rhs == b)
                        {
                            let ba = self.deep_u32_bound(a, 6, shifts_fn);
                            let bb = self.deep_u32_bound(b, 6, shifts_fn);
                            if ba.checked_add(bb).is_some() {
                                let no = self.bool(false);
                                repl[i as usize] = Some(no);
                                changed = true;
                                continue;
                            }
                        }
                    }

                    // Deep `UMin(a, k)` clamp elision (honors `self.opt_umin_bounds`).
                    Op::Call(f, ref args)
                        if self.opt_umin_bounds
                            && args.len() == 3
                            && self.funcs[f as usize].name == "dx.op.binary.i32"
                            && self.int_k(args[0]).is_some_and(|(_, code)| code == 40) =>
                    {
                        let (a, b) = (args[1], args[2]);
                        if let Some((_, kb)) = self.int_k(b)
                            && self.deep_u32_bound(a, 6, shifts_fn) <= kb as u32
                        {
                            repl[i as usize] = Some(a);
                            changed = true;
                            continue;
                        }
                        if let Some((_, ka)) = self.int_k(a)
                            && self.deep_u32_bound(b, 6, shifts_fn) <= ka as u32
                        {
                            repl[i as usize] = Some(b);
                            changed = true;
                            continue;
                        }
                    }

                    _ => {}
                }
            }
        }

        if changed {
            self.apply_replacements(&repl);
        }
        changed
    }

    // ---- 4. Full IEEE-754 KnownFPClass + Asymmetric Interval Lattice (Compiler 2.2) ----

    /// Sound `KnownFPClass` + asymmetric `[lo, hi, may_nan, may_zero]` interval solver
    /// collapsing `legacy_mul(a, b)` patterns with zero fireflies:
    /// 1. **Clamp-to-Finite:** DXIL `FMax(35)`/`FMin(36)` (`maxNum`/`minNum`) clamp even
    ///    unknown loads into `[C_lo, C_hi], may_nan = false`, cascading through `Sqrt`,
    ///    `Rsqrt`, `Rcp` (`SDiv`), `normalize ∈ [-1, 1]`, `Exp`, `Log`, `Dot2/3/4`,
    ///    `FMad`, `Select`-clamps, `CondBr` guards, and `FpExt(half)`.
    /// 2. **One-Sided Finite + Non-Zero:** If `a` is provably finite AND strictly normal
    ///    non-zero (`|a| >= 1e-35`), simplifies `legacy_mul(a, b) -> FMul(a, b)` even
    ///    when `b` is completely unknown (`±Inf`/`NaN`).
    /// 3. **One-Sided Finite / Non-Zero Guard Halving:** Reduces 2-sided `or(a==0, b==0)`
    ///    guards to 1-sided `select(finite_op == 0.0, 0.0, a * b)` when one side is finite
    ///    (or the other side is provably non-zero), saving 2 ops + predicate register.
    fn elim_provably_finite_legacy_mul(&mut self) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let reached = self.reached();
        let nb = self.blocks.len();
        let shifts_fn = self.shifts_func_ids();

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum FpFn {
            None,
            UnaryF32,
            UnaryF16,
            BinaryF32,
            BinaryF16,
            TertiaryF32,
            TertiaryF16,
            Dot2,
            Dot3,
            Dot4,
            LegacyF16ToF32,
            LegacyF32ToF16,
        }
        let fp_fns: Vec<FpFn> = self
            .funcs
            .iter()
            .map(|decl| match decl.name.as_str() {
                "dx.op.unary.f32" => FpFn::UnaryF32,
                "dx.op.unary.f16" => FpFn::UnaryF16,
                "dx.op.binary.f32" => FpFn::BinaryF32,
                "dx.op.binary.f16" => FpFn::BinaryF16,
                "dx.op.tertiary.f32" => FpFn::TertiaryF32,
                "dx.op.tertiary.f16" => FpFn::TertiaryF16,
                "dx.op.dot2.f32" => FpFn::Dot2,
                "dx.op.dot3.f32" => FpFn::Dot3,
                "dx.op.dot4.f32" => FpFn::Dot4,
                "dx.op.legacyF16ToF32" => FpFn::LegacyF16ToF32,
                "dx.op.legacyF32ToF16" => FpFn::LegacyF32ToF16,
                _ => FpFn::None,
            })
            .collect();

        // Collect single-predecessor CondBr float range narrowings (`x > C`, `x >= C`, `x < C`, `x <= C`).
        #[derive(Clone, Copy)]
        struct EdgeBound {
            val_id: u32,
            lo: f64,
            hi: f64,
            no_nan: bool,
        }
        let mut pred_count = vec![0u32; nb];
        let mut single_pred_edge: Vec<Option<(usize, Option<EdgeBound>)>> = vec![None; nb];
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            match blk.term {
                Some(Term::Br(t)) => {
                    pred_count[t] += 1;
                    single_pred_edge[t] = Some((bi, None));
                }
                Some(Term::CondBr(c, t, f)) => {
                    pred_count[t] += 1;
                    pred_count[f] += 1;
                    if t != f {
                        let mut eb_t = None;
                        let mut eb_f = None;
                        if let V::Inst(cid) = c
                            && let Op::Cmp(p, lhs, rhs) = self.insts[cid as usize].op
                        {
                            let extracted = match (lhs, self.float_k(rhs), self.float_k(lhs), rhs) {
                                (V::Inst(vid), Some(k), _, _) if k.is_finite() => {
                                    Some((vid, p, f64::from(k)))
                                }
                                (_, _, Some(k), V::Inst(vid)) if k.is_finite() => {
                                    // Flip operand order: `k < x` == `x > k`, etc.
                                    let flipped = match p {
                                        pred::OGT => pred::OLT,
                                        pred::OGE => pred::OLE,
                                        pred::OLT => pred::OGT,
                                        pred::OLE => pred::OGE,
                                        pred::UGT => pred::ULT,
                                        pred::UGE => pred::ULE,
                                        pred::ULT => pred::UGT,
                                        pred::ULE => pred::UGE,
                                        other => other,
                                    };
                                    Some((vid, flipped, f64::from(k)))
                                }
                                _ => None,
                            };
                            if let Some((vid, pred_code, k)) = extracted {
                                match pred_code {
                                    pred::OGT | pred::OGE => {
                                        eb_t = Some(EdgeBound {
                                            val_id: vid,
                                            lo: k,
                                            hi: f64::INFINITY,
                                            no_nan: true,
                                        });
                                    }
                                    pred::OLT | pred::OLE => {
                                        eb_t = Some(EdgeBound {
                                            val_id: vid,
                                            lo: f64::NEG_INFINITY,
                                            hi: k,
                                            no_nan: true,
                                        });
                                    }
                                    pred::UGT | pred::UGE => {
                                        // False edge of `x >_u k` implies `x <=_o k` (ordered!).
                                        eb_f = Some(EdgeBound {
                                            val_id: vid,
                                            lo: f64::NEG_INFINITY,
                                            hi: k,
                                            no_nan: true,
                                        });
                                    }
                                    pred::ULT | pred::ULE => {
                                        // False edge of `x <_u k` implies `x >=_o k` (ordered!).
                                        eb_f = Some(EdgeBound {
                                            val_id: vid,
                                            lo: k,
                                            hi: f64::INFINITY,
                                            no_nan: true,
                                        });
                                    }
                                    _ => {}
                                }
                            }
                        }
                        single_pred_edge[t] = Some((bi, eb_t));
                        single_pred_edge[f] = Some((bi, eb_f));
                    } else {
                        single_pred_edge[t] = Some((bi, None));
                    }
                }
                _ => {}
            }
        }
        let mut blk_edge_bounds: Vec<[Option<EdgeBound>; 4]> = vec![[None; 4]; nb];
        for bi in 1..nb {
            if !reached[bi] || pred_count[bi] != 1 {
                continue;
            }
            let mut cur = bi;
            let mut hops = 0u32;
            let mut len = 0usize;
            while cur != 0 && pred_count[cur] == 1 && hops < 16 && len < 4 {
                let Some((p, eb)) = single_pred_edge[cur] else {
                    break;
                };
                if let Some(bound) = eb {
                    blk_edge_bounds[bi][len] = Some(bound);
                    len += 1;
                }
                cur = p;
                hops += 1;
            }
        }

        let mut ranges = vec![FpRange::UNKNOWN; n];
        let range_of_i32_bits =
            |m: &Module, ranges: &[FpRange], bi: usize, v: V, depth: u8| -> FpRange {
                fn walk(m: &Module, ranges: &[FpRange], bi: usize, v: V, depth: u8) -> FpRange {
                    match v {
                        V::Const(ci) => match m.consts[ci as usize].1 {
                            Const::Int(bits) => {
                                FpRange::from_const_f64(f64::from(f32::from_bits(bits as u32)))
                            }
                            _ => FpRange::UNKNOWN,
                        },
                        V::Inst(id) => match &m.insts[id as usize].op {
                            Op::Cast(Cast::Bitcast, inner)
                                if m.types[m.type_of(*inner).0 as usize] == TypeDef::Float =>
                            {
                                match *inner {
                                    V::Const(ci) => match m.consts[ci as usize].1 {
                                        Const::Float(b) => {
                                            FpRange::from_const_f64(f64::from(f32::from_bits(b)))
                                        }
                                        _ => FpRange::UNKNOWN,
                                    },
                                    V::Inst(fid) => ranges[fid as usize],
                                    _ => FpRange::UNKNOWN,
                                }
                            }
                            Op::Select(_, t, f) if depth > 0 => {
                                let rt = walk(m, ranges, bi, *t, depth - 1);
                                let rf = walk(m, ranges, bi, *f, depth - 1);
                                rt.join(rf)
                            }
                            Op::Phi(incoming) if depth > 0 && !incoming.is_empty() => {
                                let mut acc: Option<FpRange> = None;
                                for &(iv, _) in incoming {
                                    if iv == V::Inst(id) {
                                        continue;
                                    }
                                    let rv = walk(m, ranges, bi, iv, depth - 1);
                                    acc = Some(match acc {
                                        Some(prev) => prev.join(rv),
                                        None => rv,
                                    });
                                }
                                acc.unwrap_or(FpRange::UNKNOWN)
                            }
                            _ => FpRange::UNKNOWN,
                        },
                        _ => FpRange::UNKNOWN,
                    }
                }
                walk(m, ranges, bi, v, depth)
            };
        let range_of = |m: &Module, ranges: &[FpRange], bi: usize, v: V| -> FpRange {
            let mut r = match v {
                V::Const(ci) => match m.consts[ci as usize].1 {
                    Const::Float(bits) => FpRange::from_const_f64(f64::from(f32::from_bits(bits))),
                    Const::Half(bits) => FpRange::from_const_f64(decode_f16_bits(bits)),
                    _ => FpRange::UNKNOWN,
                },
                V::Inst(id) => ranges[id as usize],
                _ => FpRange::UNKNOWN,
            };
            if let V::Inst(id) = v
                && bi < blk_edge_bounds.len()
            {
                for eb in blk_edge_bounds[bi].iter().flatten() {
                    if eb.val_id == id {
                        let cand = FpRange::exact(
                            r.lo.max(eb.lo),
                            r.hi.min(eb.hi),
                            r.may_nan && !eb.no_nan,
                        );
                        if let Some(tighter) = FpRange::tighten_into(r, cand) {
                            r = tighter;
                        }
                    }
                }
            }
            r
        };

        // Helper: checks if `sum_v` is provably `>= x^2` with `>= 0` additive terms
        // (recognizes `normalize(v) = v_i * rsqrt(v.x^2 + v.y^2 + v.z^2 [+ eps])` -> `[-1, 1]`).
        fn contains_square_of(
            m: &Module,
            ranges: &[FpRange],
            bi: usize,
            sum_v: V,
            x: V,
            depth: u8,
            fp_fns: &[FpFn],
        ) -> bool {
            let V::Inst(id) = sum_v else { return false };
            match &m.insts[id as usize].op {
                Op::Bin(Bin::Mul, a, b) => *a == x && *b == x,
                Op::Call(f, args)
                    if matches!(fp_fns[*f as usize], FpFn::TertiaryF32 | FpFn::TertiaryF16)
                        && args.len() >= 4
                        && m.int_k(args[0]).is_some_and(|(_, c)| c == 46) =>
                {
                    // FMad(a, b, c): either `a==x && b==x && c>=0`, or `a==b && contains(c, x)`.
                    let rc = ranges_get_nonneg(m, ranges, args[3]);
                    if args[1] == x && args[2] == x && rc {
                        return true;
                    }
                    depth > 0
                        && args[1] == args[2]
                        && !ranges_may_nan(m, ranges, args[1])
                        && contains_square_of(m, ranges, bi, args[3], x, depth - 1, fp_fns)
                }
                Op::Bin(Bin::Add, a, b) if depth > 0 => {
                    (ranges_get_nonneg(m, ranges, *b)
                        && contains_square_of(m, ranges, bi, *a, x, depth - 1, fp_fns))
                        || (ranges_get_nonneg(m, ranges, *a)
                            && contains_square_of(m, ranges, bi, *b, x, depth - 1, fp_fns))
                }
                Op::Call(f, args)
                    if matches!(fp_fns[*f as usize], FpFn::BinaryF32 | FpFn::BinaryF16)
                        && args.len() >= 3
                        && m.int_k(args[0]).is_some_and(|(_, c)| c == 35)
                        && depth > 0 =>
                {
                    // FMax(sum, eps) >= sum when eps >= 0 (or FMax(eps, sum)).
                    contains_square_of(m, ranges, bi, args[1], x, depth - 1, fp_fns)
                        || contains_square_of(m, ranges, bi, args[2], x, depth - 1, fp_fns)
                }
                Op::Call(f, args)
                    if matches!(fp_fns[*f as usize], FpFn::Dot2 | FpFn::Dot3 | FpFn::Dot4) =>
                {
                    let comps = match fp_fns[*f as usize] {
                        FpFn::Dot2 => 2usize,
                        FpFn::Dot3 => 3usize,
                        _ => 4usize,
                    };
                    if args.len() >= 1 + 2 * comps {
                        let mut self_dot = true;
                        let mut has_x = false;
                        for k in 0..comps {
                            let ak = args[1 + k];
                            let bk = args[1 + comps + k];
                            if ak != bk || ranges_may_nan(m, ranges, ak) {
                                self_dot = false;
                                break;
                            }
                            if ak == x {
                                has_x = true;
                            }
                        }
                        self_dot && has_x
                    } else {
                        false
                    }
                }
                _ => false,
            }
        }
        fn ranges_may_nan(m: &Module, ranges: &[FpRange], v: V) -> bool {
            match v {
                V::Const(ci) => match m.consts[ci as usize].1 {
                    Const::Float(b) => f32::from_bits(b).is_nan(),
                    Const::Half(b) => decode_f16_bits(b).is_nan(),
                    _ => true,
                },
                V::Inst(id) => ranges[id as usize].may_nan,
                _ => true,
            }
        }
        fn ranges_get_nonneg(m: &Module, ranges: &[FpRange], v: V) -> bool {
            match v {
                V::Const(ci) => match m.consts[ci as usize].1 {
                    Const::Float(b) => {
                        let f = f32::from_bits(b);
                        !f.is_nan() && f >= 0.0
                    }
                    Const::Half(b) => {
                        let f = decode_f16_bits(b);
                        !f.is_nan() && f >= 0.0
                    }
                    _ => false,
                },
                V::Inst(id) => !ranges[id as usize].may_nan && ranges[id as usize].lo >= 0.0,
                _ => false,
            }
        }

        let is_nan_check_of = |m: &Module, cond: V, x: V| -> bool {
            let V::Inst(cid) = cond else { return false };
            let Op::Cmp(pred::IUGT, V::Inst(abs_id), inf_v) = m.insts[cid as usize].op else {
                return false;
            };
            if !m.int_k(inf_v).is_some_and(|(_, k)| k == 0x7F80_0000) {
                return false;
            }
            let Op::Bin(Bin::And, a, b) = m.insts[abs_id as usize].op else {
                return false;
            };
            let bits_v = if m.int_k(b).is_some_and(|(_, k)| k == 0x7FFF_FFFF) {
                a
            } else if m.int_k(a).is_some_and(|(_, k)| k == 0x7FFF_FFFF) {
                b
            } else {
                return false;
            };
            matches!(bits_v, V::Inst(bid) if matches!(m.insts[bid as usize].op, Op::Cast(Cast::Bitcast, inner) if inner == x))
        };

        // Monotone greatest-fixed-point iteration from `UNKNOWN` (loop-safe!).
        for _ in 0..8 {
            let mut grew = false;
            for (bi, blk) in self.blocks.iter().enumerate() {
                if !reached[bi] {
                    continue;
                }
                for &id in blk.phis.iter().chain(&blk.body) {
                    let inst = &self.insts[id as usize];
                    let is_half = self.types[inst.ty.0 as usize] == TypeDef::Half;
                    let is_float = self.types[inst.ty.0 as usize] == TypeDef::Float;
                    if !is_float && !is_half {
                        continue;
                    }
                    let cand = match &inst.op {
                        Op::Cast(Cast::UiToFp, x) => match self.int_bits_of(self.type_of(*x)) {
                            Some(32) => {
                                let hi = self.deep_u32_bound(*x, 4, shifts_fn) as f64;
                                if is_half && hi > FpRange::MAX_HALF {
                                    FpRange::UNKNOWN
                                } else {
                                    FpRange::exact(0.0, hi, false)
                                }
                            }
                            Some(b) if b < 32 => {
                                let hi = ((1u64 << b) - 1) as f64;
                                if is_half && hi > FpRange::MAX_HALF {
                                    FpRange::UNKNOWN
                                } else {
                                    FpRange::exact(0.0, hi, false)
                                }
                            }
                            _ => FpRange::UNKNOWN,
                        },
                        Op::Cast(Cast::SiToFp, x) => match self.int_bits_of(self.type_of(*x)) {
                            Some(b) if (1..=32).contains(&b) => {
                                let lo = -(1i64 << (b - 1)) as f64;
                                let hi = ((1i64 << (b - 1)) - 1) as f64;
                                if is_half && hi > FpRange::MAX_HALF {
                                    FpRange::UNKNOWN
                                } else {
                                    FpRange::exact(lo, hi, false)
                                }
                            }
                            _ => FpRange::UNKNOWN,
                        },
                        Op::Cast(Cast::FpExt, x) if is_float => range_of(self, &ranges, bi, *x),
                        Op::Cast(Cast::FpTrunc, x) if is_half => {
                            let rx = range_of(self, &ranges, bi, *x);
                            if rx.is_finite()
                                && rx.lo >= -FpRange::MAX_HALF
                                && rx.hi <= FpRange::MAX_HALF
                            {
                                FpRange::widened(rx.lo, rx.hi, false)
                            } else {
                                FpRange::UNKNOWN
                            }
                        }
                        Op::Cast(Cast::Bitcast, V::Inst(src)) if is_float => {
                            // Recognize bit-level abs (`and(bitcast(f), 0x7FFFFFFF)`) and neg (`xor(bitcast(f), 0x80000000)`).
                            match self.insts[*src as usize].op {
                                Op::Bin(Bin::And, a, b) => {
                                    let inner = if self
                                        .int_k(b)
                                        .is_some_and(|(_, k)| k == 0x7FFF_FFFF)
                                    {
                                        Some(a)
                                    } else if self.int_k(a).is_some_and(|(_, k)| k == 0x7FFF_FFFF) {
                                        Some(b)
                                    } else {
                                        None
                                    };
                                    if let Some(V::Inst(bi_id)) = inner
                                        && let Op::Cast(Cast::Bitcast, f_val) =
                                            self.insts[bi_id as usize].op
                                        && self.types[self.type_of(f_val).0 as usize]
                                            == TypeDef::Float
                                    {
                                        range_of(self, &ranges, bi, f_val).abs()
                                    } else {
                                        FpRange::UNKNOWN
                                    }
                                }
                                Op::Bin(Bin::Xor, a, b) => {
                                    let inner = if self
                                        .int_k(b)
                                        .is_some_and(|(_, k)| k == 0x8000_0000)
                                    {
                                        Some(a)
                                    } else if self.int_k(a).is_some_and(|(_, k)| k == 0x8000_0000) {
                                        Some(b)
                                    } else {
                                        None
                                    };
                                    if let Some(V::Inst(bi_id)) = inner
                                        && let Op::Cast(Cast::Bitcast, f_val) =
                                            self.insts[bi_id as usize].op
                                        && self.types[self.type_of(f_val).0 as usize]
                                            == TypeDef::Float
                                    {
                                        range_of(self, &ranges, bi, f_val).neg()
                                    } else {
                                        FpRange::UNKNOWN
                                    }
                                }
                                Op::Select(_, _, _) | Op::Phi(_) => {
                                    range_of_i32_bits(self, &ranges, bi, V::Inst(*src), 3)
                                }
                                _ => FpRange::UNKNOWN,
                            }
                        }
                        Op::Call(f, args)
                            if matches!(fp_fns[*f as usize], FpFn::UnaryF32 | FpFn::UnaryF16)
                                && args.len() >= 2 =>
                        {
                            let ra = range_of(self, &ranges, bi, args[1]);
                            match self.int_k(args[0]).map(|k| k.1) {
                                // Saturate(7) clamps ALL inputs (including ±Inf/NaN) into [0.0, 1.0].
                                Some(7) => FpRange::exact(0.0, 1.0, false),
                                // FAbs(6)
                                Some(6) => ra.abs(),
                                // Cos(12), Sin(13) of finite input stay in [-1.0, 1.0].
                                Some(12 | 13) if ra.is_finite() => FpRange::exact(-1.0, 1.0, false),
                                // Frc(22) of finite input stays in [0.0, 1.0].
                                Some(22) if ra.is_finite() => FpRange::exact(0.0, 1.0, false),
                                // Exp(21) (`exp2(x)`): finite whenever `!may_nan && hi <= 126.0` (15.0 for half).
                                Some(21) => {
                                    let exp_max = if is_half { 15.0 } else { 126.0 };
                                    if !ra.may_nan && ra.hi <= exp_max {
                                        let lo = if ra.lo.is_finite() { ra.lo.exp2() } else { 0.0 };
                                        let hi = ra.hi.exp2();
                                        FpRange::widened(lo, hi, false)
                                    } else {
                                        FpRange::UNKNOWN
                                    }
                                }
                                // Log(23) (`log2(x)`): finite whenever `!may_nan && lo >= MIN_NORMAL && hi.is_finite()`.
                                Some(23)
                                    if !ra.may_nan
                                        && ra.lo >= FpRange::MIN_NORMAL
                                        && ra.hi.is_finite() =>
                                {
                                    FpRange::widened(ra.lo.log2(), ra.hi.log2(), false)
                                }
                                // Sqrt(24): finite whenever `!may_nan && lo >= 0.0 && hi.is_finite()`.
                                Some(24) if !ra.may_nan && ra.lo >= 0.0 && ra.hi.is_finite() => {
                                    FpRange::widened(ra.lo.sqrt(), ra.hi.sqrt(), false)
                                }
                                // Rsqrt(25): finite whenever `!may_nan && lo >= MIN_NORMAL` (even if `hi == +INF`!).
                                Some(25) if !ra.may_nan && ra.lo >= FpRange::MIN_NORMAL => {
                                    let hi = 1.0 / ra.lo.sqrt();
                                    let lo = if ra.hi.is_finite() {
                                        1.0 / ra.hi.sqrt()
                                    } else {
                                        0.0
                                    };
                                    if hi <= FpRange::MAX_FINITE {
                                        FpRange::widened(lo, hi, false)
                                    } else {
                                        FpRange::UNKNOWN
                                    }
                                }
                                // Rounding ops (26..=29) preserve finiteness.
                                Some(26 | 27 | 28 | 29) if ra.is_finite() => {
                                    FpRange::exact(ra.lo.floor(), ra.hi.ceil(), false)
                                }
                                _ => FpRange::UNKNOWN,
                            }
                        }
                        Op::Call(f, args)
                            if matches!(fp_fns[*f as usize], FpFn::BinaryF32 | FpFn::BinaryF16)
                                && args.len() >= 3 =>
                        {
                            let ra = range_of(self, &ranges, bi, args[1]);
                            let rb = range_of(self, &ranges, bi, args[2]);
                            match self.int_k(args[0]).map(|k| k.1) {
                                Some(35) => FpRange::fmax(ra, rb),
                                Some(36) => FpRange::fmin(ra, rb),
                                _ => FpRange::UNKNOWN,
                            }
                        }
                        Op::Call(f, args)
                            if matches!(
                                fp_fns[*f as usize],
                                FpFn::TertiaryF32 | FpFn::TertiaryF16
                            ) && args.len() >= 4 =>
                        {
                            if self.int_k(args[0]).is_some_and(|(_, c)| c == 46) {
                                let ra = range_of(self, &ranges, bi, args[1]);
                                let rb = range_of(self, &ranges, bi, args[2]);
                                let rc = range_of(self, &ranges, bi, args[3]);
                                let prod = if args[1] == args[2] {
                                    FpRange::mul_square(ra)
                                } else {
                                    FpRange::mul(ra, rb)
                                };
                                FpRange::add(prod, rc)
                            } else {
                                FpRange::UNKNOWN
                            }
                        }
                        Op::Call(f, args)
                            if matches!(
                                fp_fns[*f as usize],
                                FpFn::Dot2 | FpFn::Dot3 | FpFn::Dot4
                            ) =>
                        {
                            let comps = match fp_fns[*f as usize] {
                                FpFn::Dot2 => 2usize,
                                FpFn::Dot3 => 3usize,
                                _ => 4usize,
                            };
                            if args.len() >= 1 + 2 * comps {
                                let mut acc = FpRange::exact(0.0, 0.0, false);
                                for k in 0..comps {
                                    let ak = args[1 + k];
                                    let bk = args[1 + comps + k];
                                    let ra = range_of(self, &ranges, bi, ak);
                                    let rb = range_of(self, &ranges, bi, bk);
                                    let term = if ak == bk {
                                        FpRange::mul_square(ra)
                                    } else {
                                        FpRange::mul(ra, rb)
                                    };
                                    acc = FpRange::add(acc, term);
                                }
                                acc
                            } else {
                                FpRange::UNKNOWN
                            }
                        }
                        Op::Call(f, args)
                            if fp_fns[*f as usize] == FpFn::LegacyF16ToF32 && args.len() >= 2 =>
                        {
                            if let V::Inst(src) = args[1]
                                && let Op::Call(sf, sargs) = &self.insts[src as usize].op
                                && fp_fns[*sf as usize] == FpFn::LegacyF32ToF16
                                && sargs.len() >= 2
                            {
                                let r = range_of(self, &ranges, bi, sargs[1]);
                                if r.is_finite()
                                    && r.lo >= -FpRange::MAX_HALF
                                    && r.hi <= FpRange::MAX_HALF
                                {
                                    FpRange::widened(r.lo, r.hi, false)
                                } else {
                                    FpRange::UNKNOWN
                                }
                            } else {
                                FpRange::UNKNOWN
                            }
                        }
                        Op::Bin(Bin::Add, a, b) => FpRange::add(
                            range_of(self, &ranges, bi, *a),
                            range_of(self, &ranges, bi, *b),
                        ),
                        Op::Bin(Bin::Sub, a, b) => FpRange::add(
                            range_of(self, &ranges, bi, *a),
                            range_of(self, &ranges, bi, *b).neg(),
                        ),
                        Op::Bin(Bin::Mul, a, b) => {
                            let ra = range_of(self, &ranges, bi, *a);
                            let rb = range_of(self, &ranges, bi, *b);
                            let base = if *a == *b {
                                FpRange::mul_square(ra)
                            } else {
                                FpRange::mul(ra, rb)
                            };
                            // Recognize `normalize(v) = v_i * rsqrt(v_i^2 + nonneg) ∈ [-1, 1]`.
                            let check_norm = |comp: V,
                                              rcomp: FpRange,
                                              other: V|
                             -> Option<FpRange> {
                                if !rcomp.is_finite() {
                                    return None;
                                }
                                let V::Inst(oid) = other else { return None };
                                let Op::Call(of, oargs) = &self.insts[oid as usize].op else {
                                    return None;
                                };
                                if matches!(fp_fns[*of as usize], FpFn::UnaryF32 | FpFn::UnaryF16)
                                    && oargs.len() >= 2
                                    && self.int_k(oargs[0]).is_some_and(|(_, c)| c == 25)
                                    && range_of(self, &ranges, bi, other).is_finite()
                                    && contains_square_of(
                                        self, &ranges, bi, oargs[1], comp, 5, &fp_fns,
                                    )
                                {
                                    return Some(FpRange::exact(-1.0, 1.0, false));
                                }
                                None
                            };
                            if let Some(norm_r) =
                                check_norm(*a, ra, *b).or_else(|| check_norm(*b, rb, *a))
                            {
                                FpRange::tighten_into(base, norm_r).unwrap_or(base)
                            } else {
                                base
                            }
                        }
                        Op::Bin(Bin::SDiv, a, b) => FpRange::div(
                            range_of(self, &ranges, bi, *a),
                            range_of(self, &ranges, bi, *b),
                        ),
                        Op::Select(cond, t, f) => {
                            let rt = range_of(self, &ranges, bi, *t);
                            let rf = range_of(self, &ranges, bi, *f);
                            let mut joined = rt.join(rf);
                            // Recognize `select(cmp(x, C), x, C)` / `select(cmp(x, C), C, x)` clamps.
                            if let V::Inst(cid) = *cond
                                && let Op::Cmp(p, lhs, rhs) = self.insts[cid as usize].op
                            {
                                let cmp_norm = match (self.float_k(rhs), self.float_k(lhs)) {
                                    (Some(k), _) if k.is_finite() => {
                                        Some((lhs, p, f64::from(k), rhs))
                                    }
                                    (_, Some(k)) if k.is_finite() => {
                                        let fp = match p {
                                            pred::OGT => pred::OLT,
                                            pred::OGE => pred::OLE,
                                            pred::OLT => pred::OGT,
                                            pred::OLE => pred::OGE,
                                            other => other,
                                        };
                                        Some((rhs, fp, f64::from(k), lhs))
                                    }
                                    _ => None,
                                };
                                if let Some((x, fp, k, kv)) = cmp_norm {
                                    let rx = range_of(self, &ranges, bi, x);
                                    if *t == x && *f == kv {
                                        match fp {
                                            pred::OLT | pred::OLE => {
                                                // If x is NaN, OLT is false -> returns k (non-NaN!).
                                                let c = FpRange::exact(rx.lo.min(k), k, false);
                                                joined = FpRange::tighten_into(joined, c)
                                                    .unwrap_or(joined);
                                            }
                                            pred::OGT | pred::OGE => {
                                                let c = FpRange::exact(k, rx.hi.max(k), false);
                                                joined = FpRange::tighten_into(joined, c)
                                                    .unwrap_or(joined);
                                            }
                                            _ => {}
                                        }
                                    } else if *t == kv && *f == x && !rx.may_nan {
                                        match fp {
                                            pred::OLT | pred::OLE => {
                                                let c = FpRange::exact(k, rx.hi.max(k), false);
                                                joined = FpRange::tighten_into(joined, c)
                                                    .unwrap_or(joined);
                                            }
                                            pred::OGT | pred::OGE => {
                                                let c = FpRange::exact(rx.lo.min(k), k, false);
                                                joined = FpRange::tighten_into(joined, c)
                                                    .unwrap_or(joined);
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                            // Recognize NaN guard: `select(is_nan_f32(x), non_nan_fallback, x)` clears `may_nan`.
                            if !rt.may_nan && is_nan_check_of(self, *cond, *f) {
                                let c = FpRange::exact(rt.lo.min(rf.lo), rt.hi.max(rf.hi), false);
                                joined = FpRange::tighten_into(joined, c).unwrap_or(joined);
                            }
                            joined
                        }
                        Op::Phi(incoming) if !incoming.is_empty() => {
                            let mut acc: Option<FpRange> = None;
                            for &(v, from_blk) in incoming {
                                if v == V::Inst(id) || !reached[from_blk] {
                                    continue;
                                }
                                let rv = range_of(self, &ranges, from_blk, v);
                                acc = Some(match acc {
                                    Some(prev) => prev.join(rv),
                                    None => rv,
                                });
                            }
                            acc.unwrap_or(FpRange::UNKNOWN)
                        }
                        _ => FpRange::UNKNOWN,
                    };
                    if let Some(next) = FpRange::tighten_into(ranges[id as usize], cand) {
                        ranges[id as usize] = next;
                        grew = true;
                    }
                }
            }
            if !grew {
                break;
            }
        }

        // Apply sound rewrites:
        // 1. Fold `fcmp OEQ(x, 0.0)` -> `false` when `!range(x).may_zero` (exact even for NaN/Inf).
        // 2. Collapse 2-sided `legacy_mul(a, b)` -> `FMul(a, b)` when both finite OR either is
        //    strictly non-zero finite, OR halve to 1-sided guard when one side is finite or non-zero.
        // 3. Collapse 1-sided `select(x == 0, 0.0, a * b)` -> `FMul(a, b)` when `!range(x).may_zero`
        //    OR `other` is finite OR `a == b`.
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut cond_patches: Vec<(usize, V)> = Vec::new();
        let mut changed = false;
        let bool_false = self.bool(false);

        let is_zero_cmp = |m: &Module, v: V, expected: V| -> bool {
            let V::Inst(ci) = v else { return false };
            match m.insts[ci as usize].op {
                Op::Cmp(pred::OEQ, x, y) => {
                    (x == expected && m.float_k(y) == Some(0.0))
                        || (y == expected && m.float_k(x) == Some(0.0))
                }
                _ => false,
            }
        };

        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                match self.insts[id as usize].op {
                    Op::Cmp(pred::OEQ, x, y) => {
                        let tested = if self.float_k(y) == Some(0.0) {
                            Some(x)
                        } else if self.float_k(x) == Some(0.0) {
                            Some(y)
                        } else {
                            None
                        };
                        if let Some(val) = tested
                            && !range_of(self, &ranges, bi, val).may_zero
                        {
                            repl[id as usize] = Some(bool_false);
                            changed = true;
                        }
                    }
                    Op::Select(cond, t, f) => {
                        if self.float_k(t) != Some(0.0) {
                            continue;
                        }
                        let V::Inst(mul_id) = f else {
                            continue;
                        };
                        let Op::Bin(Bin::Mul, a, b) = self.insts[mul_id as usize].op else {
                            continue;
                        };
                        if self.types[self.insts[mul_id as usize].ty.0 as usize] != TypeDef::Float {
                            continue;
                        }
                        let ra = range_of(self, &ranges, bi, a);
                        let rb = range_of(self, &ranges, bi, b);

                        // Identify 2-sided vs 1-sided legacy_mul select.
                        enum LegacyGuard {
                            TwoSided { cmp_a: V, cmp_b: V },
                            OneSided { tested_is_a: bool },
                        }
                        let guard = match cond {
                            V::Inst(oi) => match self.insts[oi as usize].op {
                                Op::Bin(Bin::Or, c1, c2) => {
                                    if is_zero_cmp(self, c1, a) && is_zero_cmp(self, c2, b) {
                                        Some(LegacyGuard::TwoSided {
                                            cmp_a: c1,
                                            cmp_b: c2,
                                        })
                                    } else if is_zero_cmp(self, c1, b) && is_zero_cmp(self, c2, a) {
                                        Some(LegacyGuard::TwoSided {
                                            cmp_a: c2,
                                            cmp_b: c1,
                                        })
                                    } else {
                                        None
                                    }
                                }
                                _ if is_zero_cmp(self, cond, a) => {
                                    Some(LegacyGuard::OneSided { tested_is_a: true })
                                }
                                _ if is_zero_cmp(self, cond, b) => {
                                    Some(LegacyGuard::OneSided { tested_is_a: false })
                                }
                                _ => None,
                            },
                            _ => None,
                        };
                        let Some(guard) = guard else {
                            continue;
                        };

                        // Exact collapse: `a == b` (squaring agrees on 0, ±Inf, NaN!), OR both finite,
                        // OR either side strictly finite non-zero!
                        let can_collapse_full = a == b
                            || (ra.is_finite() && rb.is_finite())
                            || ra.is_strictly_nonzero_finite()
                            || rb.is_strictly_nonzero_finite();

                        match guard {
                            LegacyGuard::TwoSided { cmp_a, cmp_b } => {
                                if can_collapse_full {
                                    repl[id as usize] = Some(f);
                                    changed = true;
                                } else if ra.is_finite() {
                                    // `a` is finite (may be 0) and `b` is unknown: `b==0` cannot cause
                                    // `0 * Inf`, so keep only `a == 0`.
                                    cond_patches.push((id as usize, cmp_a));
                                    changed = true;
                                } else if rb.is_finite() {
                                    // `b` is finite (may be 0) and `a` is unknown: keep only `b == 0`.
                                    cond_patches.push((id as usize, cmp_b));
                                    changed = true;
                                } else if !ra.may_zero {
                                    // `a` can never be 0 (even if Inf/NaN): `a == 0` is always false.
                                    cond_patches.push((id as usize, cmp_b));
                                    changed = true;
                                } else if !rb.may_zero {
                                    cond_patches.push((id as usize, cmp_a));
                                    changed = true;
                                }
                            }
                            LegacyGuard::OneSided { tested_is_a } => {
                                let (r_tested, r_other) =
                                    if tested_is_a { (ra, rb) } else { (rb, ra) };
                                if can_collapse_full || !r_tested.may_zero || r_other.is_finite() {
                                    repl[id as usize] = Some(f);
                                    changed = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        for (idx, new_cond) in cond_patches {
            if repl[idx].is_none()
                && let Op::Select(_, t, f) = self.insts[idx].op
            {
                self.insts[idx].op = Op::Select(new_cond, t, f);
            }
        }
        if changed {
            self.apply_replacements(&repl);
        }
        changed
    }

    // ---- 4B. Wave-Uniformity Analysis & Waterfall Handle Elimination ----

    /// Marks every `annotateHandle` and `createHandleFromHeap` feeding `dx.op.getDimensions*`.
    ///
    /// CRITICAL AMD RDNA4 (`amdxc64`) INVARIANT (`lower.rs:10167`): handles feeding
    /// `getDimensions` MUST remain distinct and uncached/non-uniform so driver compilation
    /// never crashes with `0xC0000005`.
    fn find_get_dimensions_handles(&self) -> Vec<bool> {
        let n = self.insts.len();
        let mut protected = vec![false; n];
        let mut is_get_dim = vec![false; self.funcs.len()];
        let mut is_ann = vec![false; self.funcs.len()];
        let mut is_heap = vec![false; self.funcs.len()];
        let mut any_get_dim = false;
        for (fid, decl) in self.funcs.iter().enumerate() {
            let s = decl.name.as_str();
            if s.starts_with("dx.op.getDimensions") {
                is_get_dim[fid] = true;
                any_get_dim = true;
            } else if s == "dx.op.annotateHandle" {
                is_ann[fid] = true;
            } else if s == "dx.op.createHandleFromHeap" {
                is_heap[fid] = true;
            }
        }
        if !any_get_dim {
            return protected;
        }
        let mut stack: Vec<u32> = Vec::new();
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && is_get_dim[*f as usize]
                    && let Some(&V::Inst(h_id)) = args.get(1)
                    && !protected[h_id as usize]
                {
                    protected[h_id as usize] = true;
                    stack.push(h_id);
                }
            }
        }
        while let Some(id) = stack.pop() {
            if let Op::Call(f, args) = &self.insts[id as usize].op
                && is_ann[*f as usize]
                && let Some(&V::Inst(src_id)) = args.get(1)
                && !protected[src_id as usize]
                && let Op::Call(sf, _) = &self.insts[src_id as usize].op
                && is_heap[*sf as usize]
            {
                protected[src_id as usize] = true;
                stack.push(src_id);
            }
        }
        protected
    }

    /// Computes exact reverse-CFG immediate post-dominators (`nb` = synthetic virtual exit).
    fn post_dominators(&self, reached: &[bool]) -> Vec<usize> {
        let nb = self.blocks.len();
        let vexit = nb;
        let mut rpreds: Vec<Vec<usize>> = vec![Vec::new(); nb + 1];
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            let succs = successors(blk.term);
            if succs.is_empty() {
                rpreds[vexit].push(bi);
            } else {
                for &s in succs.iter() {
                    if reached[s] {
                        rpreds[s].push(bi);
                    }
                }
            }
        }
        // Reverse-CFG RPO from `vexit`.
        let mut seen = vec![false; nb + 1];
        let mut post = Vec::with_capacity(nb + 1);
        let mut stack = vec![(vexit, 0usize)];
        seen[vexit] = true;
        while let Some(top) = stack.last_mut() {
            let (u, k) = *top;
            top.1 += 1;
            match rpreds[u].get(k) {
                Some(&p) if !seen[p] => {
                    seen[p] = true;
                    stack.push((p, 0));
                }
                Some(_) => {}
                None => {
                    post.push(u);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut rpo_num = vec![usize::MAX; nb + 1];
        for (idx, &u) in post.iter().enumerate() {
            rpo_num[u] = idx;
        }
        // Forward-CFG successors (with `Ret` -> `vexit`) are reverse-CFG predecessors.
        let mut ipdom = vec![vexit; nb + 1];
        for &u in &post {
            ipdom[u] = usize::MAX;
        }
        ipdom[vexit] = vexit;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &post[1..] {
                let succs = successors(self.blocks[b].term);
                let mut new_pd = usize::MAX;
                if succs.is_empty() {
                    new_pd = vexit;
                } else {
                    for &s in succs.iter() {
                        if !reached[s] || ipdom[s] == usize::MAX || rpo_num[s] == usize::MAX {
                            continue;
                        }
                        if new_pd == usize::MAX {
                            new_pd = s;
                            continue;
                        }
                        let (mut x, mut y) = (s, new_pd);
                        while x != y {
                            while rpo_num[x] > rpo_num[y] {
                                x = ipdom[x];
                            }
                            while rpo_num[y] > rpo_num[x] {
                                y = ipdom[y];
                            }
                        }
                        new_pd = x;
                    }
                }
                if new_pd != usize::MAX && ipdom[b] != new_pd {
                    ipdom[b] = new_pd;
                    changed = true;
                }
            }
        }
        // Any block unable to reach `Ret` (infinite loop) falls back to `vexit`.
        for pd in ipdom.iter_mut().take(nb) {
            if *pd == usize::MAX {
                *pd = vexit;
            }
        }
        ipdom
    }

    /// Sound forward wave-uniformity analysis clearing false `nonUniform = true` flags
    /// on `dx.op.createHandleFromHeap` ONLY when the descriptor index is mathematically
    /// proven identical across all active lanes of a wave (SGPR/cbuffer, `SV_GroupID`,
    /// `WaveReadLaneFirst`, wave-uniform host-table loads, uniform control flow).
    ///
    /// Strictly preserves `nonUniform = true` on divergent lane indices AND on all
    /// AMD RDNA4 `getDimensions` handles.
    fn uniformize_heap_handles(&mut self) -> bool {
        let n = self.insts.len();
        let nb = self.blocks.len();
        if n == 0 || nb == 0 {
            return false;
        }
        let heap_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.createHandleFromHeap")
            .map(|i| i as u32);
        let Some(heap_fn) = heap_fn else {
            return false;
        };

        let reached = self.reached();
        let get_dim_handles = self.find_get_dimensions_handles();

        // Fast exit if there are no non-uniform non-getDimensions heap handles to inspect.
        let mut has_candidate = false;
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                if !get_dim_handles[id as usize]
                    && let Op::Call(f, args) = &self.insts[id as usize].op
                    && *f == heap_fn
                    && args.len() >= 4
                    && self.int_k(args[3]).is_some_and(|(_, k)| k != 0)
                {
                    has_candidate = true;
                    break;
                }
            }
            if has_candidate {
                break;
            }
        }
        if !has_candidate {
            return false;
        }

        let ipdom = self.post_dominators(&reached);
        let vexit = nb;

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum UnifCall {
            AlwaysUniform,
            UniformIfArgsUniform,
            WaveReadLaneAt,
            CbufferLoad,
            HandleFromBinding,
            HandleFromHeap,
            AnnotateHandle,
            Divergent,
        }
        let call_unif: Vec<UnifCall> = self
            .funcs
            .iter()
            .map(|decl| {
                let s = decl.name.as_str();
                if s == "dx.op.groupId"
                    || s.starts_with("dx.op.waveReadLaneFirst.")
                    || s == "dx.op.waveActiveBallot"
                    || s.starts_with("dx.op.waveActiveOp.")
                    || s.starts_with("dx.op.waveActiveBit.")
                    || s.starts_with("dx.op.waveActiveAllEqual.")
                    || s == "dx.op.waveActiveAnyTrue"
                    || s == "dx.op.waveActiveAllTrue"
                    || s == "dx.op.waveActiveAllBits"
                    || s == "dx.op.waveAllBitCount"
                {
                    UnifCall::AlwaysUniform
                } else if s.starts_with("dx.op.waveReadLaneAt.") {
                    UnifCall::WaveReadLaneAt
                } else if s.starts_with("dx.op.cbufferLoadLegacy.") {
                    UnifCall::CbufferLoad
                } else if s == "dx.op.createHandleFromBinding" {
                    UnifCall::HandleFromBinding
                } else if s == "dx.op.createHandleFromHeap" {
                    UnifCall::HandleFromHeap
                } else if s == "dx.op.annotateHandle" {
                    UnifCall::AnnotateHandle
                } else if s.starts_with("dx.op.unary.")
                    || s.starts_with("dx.op.binary.")
                    || s.starts_with("dx.op.tertiary.")
                    || s.starts_with("dx.op.unaryBits.")
                    || s.starts_with("dx.op.dot")
                    || s == "dx.op.legacyF16ToF32"
                    || s == "dx.op.legacyF32ToF16"
                    || s.starts_with("dx.op.isSpecialFloat.")
                    || s == "dx.op.makeDouble"
                    || s == "dx.op.splitDouble"
                    || s.starts_with("dx.op.rawBufferLoad.")
                    || s.starts_with("dx.op.bufferLoad.")
                    || s.starts_with("dx.op.getDimensions")
                {
                    UnifCall::UniformIfArgsUniform
                } else {
                    UnifCall::Divergent
                }
            })
            .collect();

        let mut uniform_inst = vec![false; n];
        let is_u = |uniform_inst: &[bool], v: V| -> bool {
            match v {
                V::Const(_) | V::Global(_) | V::Func(_) => true,
                V::Inst(id) => uniform_inst[id as usize],
            }
        };

        let mut block_divergent = vec![false; nb];
        let mut phi_divergent_join = vec![false; nb];
        let mut dfs_stack: Vec<usize> = Vec::new();
        let mut visited_div = vec![false; nb];

        // Monotone fixed point: as more instructions become uniform, fewer CondBrs are divergent,
        // allowing more uniform-control-flow Phis to prove uniform.
        for _ in 0..8 {
            block_divergent.fill(false);
            phi_divergent_join.fill(false);
            for (bi, blk) in self.blocks.iter().enumerate() {
                if !reached[bi] {
                    continue;
                }
                if let Some(Term::CondBr(c, t, f)) = blk.term
                    && t != f
                    && !is_u(&uniform_inst, c)
                {
                    let stop = ipdom[bi];
                    if stop < nb {
                        phi_divergent_join[stop] = true;
                    }
                    visited_div.fill(false);
                    dfs_stack.clear();
                    for start in [t, f] {
                        if start < nb && reached[start] && start != stop && !visited_div[start] {
                            visited_div[start] = true;
                            block_divergent[start] = true;
                            dfs_stack.push(start);
                        }
                    }
                    while let Some(u) = dfs_stack.pop() {
                        for &s in successors(self.blocks[u].term).iter() {
                            if s < nb && reached[s] && s != stop && !visited_div[s] {
                                visited_div[s] = true;
                                block_divergent[s] = true;
                                dfs_stack.push(s);
                            } else if s == stop && stop < nb && stop != vexit {
                                phi_divergent_join[stop] = true;
                            }
                        }
                    }
                }
            }

            let mut grew = false;
            for (bi, blk) in self.blocks.iter().enumerate() {
                if !reached[bi] {
                    continue;
                }
                for &id in &blk.phis {
                    if uniform_inst[id as usize] || block_divergent[bi] || phi_divergent_join[bi] {
                        continue;
                    }
                    if let Op::Phi(incoming) = &self.insts[id as usize].op
                        && !incoming.is_empty()
                    {
                        let mut any_non_self = false;
                        let mut all_ok = true;
                        for &(v, from_blk) in incoming {
                            if !reached[from_blk] {
                                continue;
                            }
                            if block_divergent[from_blk] {
                                all_ok = false;
                                break;
                            }
                            if v == V::Inst(id) {
                                continue;
                            }
                            any_non_self = true;
                            if !is_u(&uniform_inst, v) {
                                all_ok = false;
                                break;
                            }
                        }
                        if all_ok && any_non_self {
                            uniform_inst[id as usize] = true;
                            grew = true;
                        }
                    }
                }
                for &id in &blk.body {
                    if uniform_inst[id as usize] {
                        continue;
                    }
                    let u = match &self.insts[id as usize].op {
                        Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
                            is_u(&uniform_inst, *a) && is_u(&uniform_inst, *b)
                        }
                        Op::Cast(_, a) | Op::Extract(a, _) => is_u(&uniform_inst, *a),
                        Op::Select(c, t, f) => {
                            is_u(&uniform_inst, *c)
                                && is_u(&uniform_inst, *t)
                                && is_u(&uniform_inst, *f)
                        }
                        Op::Call(f, args) => match call_unif[*f as usize] {
                            UnifCall::AlwaysUniform => true,
                            UnifCall::UniformIfArgsUniform => {
                                args.iter().all(|&a| is_u(&uniform_inst, a))
                            }
                            UnifCall::WaveReadLaneAt => {
                                args.get(2).is_some_and(|&lane| is_u(&uniform_inst, lane))
                            }
                            UnifCall::CbufferLoad => {
                                args.get(1).is_some_and(|&h| is_u(&uniform_inst, h))
                                    && args.get(2).is_some_and(|&r| is_u(&uniform_inst, r))
                            }
                            UnifCall::HandleFromBinding => {
                                args.get(2).is_some_and(|&idx| is_u(&uniform_inst, idx))
                            }
                            UnifCall::HandleFromHeap => {
                                args.get(1).is_some_and(|&idx| is_u(&uniform_inst, idx))
                            }
                            UnifCall::AnnotateHandle => {
                                args.get(1).is_some_and(|&h| is_u(&uniform_inst, h))
                            }
                            UnifCall::Divergent => false,
                        },
                        _ => false,
                    };
                    if u {
                        uniform_inst[id as usize] = true;
                        grew = true;
                    }
                }
            }
            if !grew {
                break;
            }
        }

        let no = self.bool(false);
        let mut changed = false;
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                if get_dim_handles[id as usize] {
                    continue;
                }
                if let Op::Call(f, args) = &mut self.insts[id as usize].op
                    && *f == heap_fn
                    && args.len() >= 4
                    && self
                        .consts
                        .get(match args[3] {
                            V::Const(ci) => ci as usize,
                            _ => usize::MAX,
                        })
                        .is_some_and(|(_, c)| matches!(c, Const::Int(k) if *k != 0))
                    && is_u(&uniform_inst, args[1])
                {
                    args[3] = no;
                    changed = true;
                }
            }
        }
        changed
    }

    // ---- 4C. Dominator-Tree Handle / t252 / t253 Hoisting (LICM + Sibling LCA) ----

    /// Hoists loop-invariant and sibling-duplicated `t252`/`t253`/`t254` host-table loads,
    /// `UMin` slot clamps, `createHandleFromHeap`, and `annotateHandle` chains to their
    /// safe common dominator (or loop pre-dominator).
    ///
    /// Strictly excludes AMD RDNA4 `getDimensions` handles (`lower.rs:10167`) and verifies
    /// SSA operand dominance before every move.
    fn hoist_handles_and_host_tables(&mut self) -> bool {
        let n = self.insts.len();
        let nb = self.blocks.len();
        if n == 0 || nb <= 1 {
            return false;
        }
        let tree = self.dominator_tree();
        let ro_cat = self.build_readonly_catalog();
        let get_dim_handles = self.find_get_dimensions_handles();

        // Compute O(1) dominance queries via DFS entry/exit timestamps on `tree.children`.
        let mut tin = vec![0u32; nb];
        let mut tout = vec![0u32; nb];
        let mut depth = vec![0u32; nb];
        let mut timer = 0u32;
        let mut dfs: Vec<(usize, bool)> = vec![(0, false)];
        while let Some((u, leaving)) = dfs.pop() {
            if leaving {
                tout[u] = timer;
            } else {
                timer += 1;
                tin[u] = timer;
                dfs.push((u, true));
                for &c in tree.children[u].iter().rev() {
                    depth[c] = depth[u] + 1;
                    dfs.push((c, false));
                }
            }
        }
        let dominates = |a: usize, b: usize| -> bool {
            a < nb && b < nb && tin[a] != 0 && tin[b] != 0 && tin[a] <= tin[b] && tout[b] <= tout[a]
        };
        let dom_lca = |mut a: usize, mut b: usize| -> usize {
            while depth[a] > depth[b] {
                a = tree.idom[a];
            }
            while depth[b] > depth[a] {
                b = tree.idom[b];
            }
            while a != b {
                a = tree.idom[a];
                b = tree.idom[b];
            }
            a
        };

        // Classify functions relevant to descriptor-handle / host-table hoisting.
        let mut is_heap_fn = vec![false; self.funcs.len()];
        let mut is_ann_fn = vec![false; self.funcs.len()];
        let mut is_bind_fn = vec![false; self.funcs.len()];
        let mut is_cbuf_fn = vec![false; self.funcs.len()];
        let mut is_bin_i32 = vec![false; self.funcs.len()];
        for (fid, decl) in self.funcs.iter().enumerate() {
            let s = decl.name.as_str();
            if s == "dx.op.createHandleFromHeap" {
                is_heap_fn[fid] = true;
            } else if s == "dx.op.annotateHandle" {
                is_ann_fn[fid] = true;
            } else if s == "dx.op.createHandleFromBinding" {
                is_bind_fn[fid] = true;
            } else if s.starts_with("dx.op.cbufferLoadLegacy.") {
                is_cbuf_fn[fid] = true;
            } else if s == "dx.op.binary.i32" {
                is_bin_i32[fid] = true;
            }
        }

        // Map every reached instruction to its defining block.
        let mut inst_block = vec![usize::MAX; n];
        for &bi in &tree.order {
            for &id in self.blocks[bi].phis.iter().chain(&self.blocks[bi].body) {
                inst_block[id as usize] = bi;
            }
        }

        // Identify instructions eligible for safe descriptor/host-table hoisting.
        let is_host_table_load = |m: &Module, id: u32| -> bool {
            let Op::Call(f, args) = &m.insts[id as usize].op else {
                return false;
            };
            ro_cat.load_fns[*f as usize]
                && args
                    .get(1)
                    .is_some_and(|&h| m.is_host_table_handle(h, &ro_cat))
        };
        let is_safe_hoist_op = |m: &Module, id: u32| -> bool {
            if get_dim_handles[id as usize] {
                return false;
            }
            let inst = &m.insts[id as usize];
            match &inst.op {
                Op::Call(f, args) => {
                    is_heap_fn[*f as usize]
                        || is_ann_fn[*f as usize]
                        || is_bind_fn[*f as usize]
                        || is_cbuf_fn[*f as usize]
                        || is_host_table_load(m, id)
                        || (is_bin_i32[*f as usize]
                            && args
                                .first()
                                .and_then(|&c| m.int_k(c))
                                .is_some_and(|(_, code)| code == 39 || code == 40))
                }
                Op::Extract(V::Inst(src), _) => {
                    is_host_table_load(m, *src)
                        || matches!(m.insts[*src as usize].op, Op::Call(sf, _) if is_cbuf_fn[sf as usize])
                }
                Op::Cast(Cast::Bitcast | Cast::ZExt | Cast::Trunc, _) => {
                    matches!(
                        m.types[inst.ty.0 as usize],
                        TypeDef::Int(_) | TypeDef::Float
                    )
                }
                Op::Bin(
                    Bin::Add
                    | Bin::Sub
                    | Bin::Mul
                    | Bin::Shl
                    | Bin::LShr
                    | Bin::And
                    | Bin::Or
                    | Bin::Xor,
                    _,
                    _,
                ) => matches!(m.types[inst.ty.0 as usize], TypeDef::Int(_)),
                Op::Cmp(p, _, _) => *p >= 32,
                Op::Select(_, _, _) => matches!(m.types[inst.ty.0 as usize], TypeDef::Int(_)),
                _ => false,
            }
        };

        // Mark strictly handle/host-table chains so general ALU arithmetic is NOT hoisted
        // (prevents VGPR bloat outside loops/branches).
        let mut in_chain = vec![false; n];
        let mut chain_work: Vec<u32> = Vec::new();
        for &bi in &tree.order {
            for &id in &self.blocks[bi].body {
                if get_dim_handles[id as usize] {
                    continue;
                }
                let is_root = match &self.insts[id as usize].op {
                    Op::Call(f, _) => {
                        is_heap_fn[*f as usize]
                            || is_ann_fn[*f as usize]
                            || is_host_table_load(self, id)
                    }
                    Op::Extract(V::Inst(src), 0) => is_host_table_load(self, *src),
                    Op::Cast(Cast::Bitcast, V::Inst(ext_id)) => {
                        matches!(self.insts[*ext_id as usize].op, Op::Extract(V::Inst(src), 0) if is_host_table_load(self, src))
                    }
                    _ => false,
                };
                if is_root && !in_chain[id as usize] {
                    in_chain[id as usize] = true;
                    chain_work.push(id);
                }
            }
        }
        while let Some(id) = chain_work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(op_id) = v
                    && !in_chain[op_id as usize]
                    && inst_block[op_id as usize] != usize::MAX
                    && is_safe_hoist_op(self, op_id)
                {
                    in_chain[op_id as usize] = true;
                    chain_work.push(op_id);
                }
            });
        }

        let mut any_changed = false;

        // --- Phase A: Natural-loop LICM for handle / t252 / t253 chains ---
        // Identify natural loops via back-edges `(latch -> header)` with `dominates(header, latch)`.
        let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
        for &latch in &tree.order {
            for &hdr in successors(self.blocks[latch].term).iter() {
                if dominates(hdr, latch) {
                    let mut members = vec![false; nb];
                    members[hdr] = true;
                    let mut work = Vec::new();
                    if !members[latch] {
                        members[latch] = true;
                        work.push(latch);
                    }
                    while let Some(u) = work.pop() {
                        for &p in &tree.preds[u] {
                            if !members[p] {
                                members[p] = true;
                                work.push(p);
                            }
                        }
                    }
                    if let Some((_, existing)) = loops.iter_mut().find(|(h, _)| *h == hdr) {
                        for (e, m) in existing.iter_mut().zip(members) {
                            *e |= m;
                        }
                    } else {
                        loops.push((hdr, members));
                    }
                }
            }
        }
        // Sort outermost loops first (smallest dominator depth).
        loops.sort_by_key(|(hdr, _)| depth[*hdr]);

        if !loops.is_empty() {
            for _ in 0..8 {
                let mut hoisted_round = false;
                for &bi in &tree.order {
                    if !loops.iter().any(|(_, m)| m[bi]) {
                        continue;
                    }
                    let body = std::mem::take(&mut self.blocks[bi].body);
                    let mut kept = Vec::with_capacity(body.len());
                    for id in body {
                        let mut target_dst = None;
                        if in_chain[id as usize] && is_safe_hoist_op(self, id) {
                            // Find outermost loop containing `bi` where every operand strictly dominates `hdr`.
                            for (hdr, members) in &loops {
                                if !members[bi] || *hdr == 0 {
                                    continue;
                                }
                                let pre = tree.idom[*hdr];
                                if pre == usize::MAX || pre == bi || !dominates(pre, *hdr) {
                                    continue;
                                }
                                let mut all_dom = true;
                                for_each_operand(&self.insts[id as usize].op, |v| {
                                    if let V::Inst(op_id) = v {
                                        let ob = inst_block[op_id as usize];
                                        if ob == usize::MAX || !dominates(ob, pre) {
                                            all_dom = false;
                                        }
                                    }
                                });
                                if all_dom {
                                    target_dst = Some(pre);
                                    break;
                                }
                            }
                        }
                        if let Some(dst) = target_dst {
                            self.blocks[dst].body.push(id);
                            inst_block[id as usize] = dst;
                            hoisted_round = true;
                            any_changed = true;
                        } else {
                            kept.push(id);
                        }
                    }
                    self.blocks[bi].body = kept;
                }
                if !hoisted_round {
                    break;
                }
            }
        }

        // --- Phase B: Sibling-Branch Common-Dominator Hoisting (bottom-up GVN-Hoist) ---
        #[derive(Clone, PartialEq, Eq, Hash)]
        enum HoistKey {
            Bin(u8, Ty, V, V),
            Cast(u8, Ty, V),
            Cmp(u8, V, V),
            Select(V, V, V),
            Extract(V, u32),
            Call(u32, Vec<V>),
        }
        let make_key = |m: &Module, id: u32| -> Option<HoistKey> {
            let inst = &m.insts[id as usize];
            match &inst.op {
                Op::Bin(op, a, b) => {
                    let commutes =
                        matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                            && matches!(m.types[inst.ty.0 as usize], TypeDef::Int(_));
                    let (x, y) = if commutes && *b < *a {
                        (*b, *a)
                    } else {
                        (*a, *b)
                    };
                    Some(HoistKey::Bin(*op as u8, inst.ty, x, y))
                }
                Op::Cast(op, v) => Some(HoistKey::Cast(*op as u8, inst.ty, *v)),
                Op::Cmp(p, a, b) => Some(HoistKey::Cmp(*p, *a, *b)),
                Op::Select(c, t, f) => Some(HoistKey::Select(*c, *t, *f)),
                Op::Extract(v, idx) => Some(HoistKey::Extract(*v, *idx)),
                Op::Call(f, args) => Some(HoistKey::Call(*f, args.clone())),
                _ => None,
            }
        };

        for _ in 0..8 {
            let mut groups: FastMap<HoistKey, Vec<(u32, usize)>> = FastMap::default();
            for &bi in &tree.order {
                for &id in &self.blocks[bi].body {
                    if !in_chain[id as usize] || !is_safe_hoist_op(self, id) {
                        continue;
                    }
                    if let Some(key) = make_key(self, id) {
                        groups.entry(key).or_default().push((id, bi));
                    }
                }
            }

            let mut repl: Vec<Option<V>> = vec![None; n];
            let mut moves: Vec<(u32, usize, usize)> = Vec::new();
            let mut moved_flag = vec![false; n];
            let mut round_changed = false;

            // Deterministic order: iterate in RPO block/body order by checking leader `(id0, b0)`.
            let mut ordered_groups: Vec<Vec<(u32, usize)>> =
                groups.into_values().filter(|g| g.len() >= 2).collect();
            ordered_groups.sort_by_key(|g| g[0].0);

            for g in ordered_groups {
                let mut lca = g[0].1;
                for &(_, bi) in &g[1..] {
                    lca = dom_lca(lca, bi);
                }
                // Pick an occurrence already in `lca` if present (avoids moving before existing users).
                let leader_pos = g.iter().position(|&(_, bi)| bi == lca).unwrap_or(0);
                let (leader_id, leader_blk) = g[leader_pos];

                // Verify all operands of `leader_id` dominate `lca` (and weren't just moved/replaced in this batch).
                let mut ok = true;
                for_each_operand(&self.insts[leader_id as usize].op, |v| {
                    if let V::Inst(op_id) = v {
                        let ob = inst_block[op_id as usize];
                        if ob == usize::MAX
                            || !dominates(ob, lca)
                            || moved_flag[op_id as usize]
                            || repl[op_id as usize].is_some()
                        {
                            ok = false;
                        }
                    }
                });
                if !ok {
                    continue;
                }

                if leader_blk != lca {
                    moves.push((leader_id, leader_blk, lca));
                    moved_flag[leader_id as usize] = true;
                }
                for &(other_id, _) in &g {
                    if other_id != leader_id {
                        repl[other_id as usize] = Some(V::Inst(leader_id));
                    }
                }
                round_changed = true;
            }

            if !round_changed {
                break;
            }
            for (id, from_blk, to_blk) in moves {
                self.blocks[from_blk].body.retain(|&x| x != id);
                self.blocks[to_blk].body.push(id);
                inst_block[id as usize] = to_blk;
            }
            self.apply_replacements(&repl);
            any_changed = true;
        }

        any_changed
    }

    // ---- 5. Exact guarded-select dead-lane propagation & elision ----

    /// Exact, 100% vendor-neutral backward lane-demand pass eliminating redundant
    /// `select(g, new, old)` chains on temporary VGPRs whose values are only
    /// observed in lanes where `g` holds (or `!g` holds).
    ///
    /// Soundness invariants:
    /// - Never eliminates a `Select` read by a `Phi` (loop-safe), memory address/
    ///   handle/index (`Gep`, `Load`, `createHandleFromHeap`, `annotateHandle`,
    ///   load/store addresses), or cross-lane instruction (`Wave*`, `Quad*`,
    ///   `Deriv*`, implicit-LOD `sample`).
    /// - Only bypasses `select(sc, sx, sy)` -> `sx` when the lane-demand guard
    ///   `g` mathematically implies `sc == true` (`g == sc` or `g = and(..., sc)`),
    ///   or -> `sy` when `g` implies `sc == false`.
    fn elim_guarded_selects(&mut self) -> bool {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Need {
            Unused,
            OnlyTrue(u32),
            OnlyFalse(u32),
            All,
        }

        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let reached = self.reached();
        let nb = self.blocks.len();

        // 1. Identify single-predecessor guarded blocks (`CondBr(V::Inst(c), t, f)`),
        //    collecting up to 4 enclosing edge guards (handles nested `if (exec) { if (typed) { ... } }`).
        let mut pred_count = vec![0u32; nb];
        let mut single_pred: Vec<Option<(usize, Option<Need>)>> = vec![None; nb];
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            match blk.term {
                Some(Term::Br(t)) => {
                    pred_count[t] += 1;
                    single_pred[t] = Some((bi, None));
                }
                Some(Term::CondBr(c, t, f)) => {
                    pred_count[t] += 1;
                    pred_count[f] += 1;
                    if t != f {
                        let g_t = match c {
                            V::Inst(cid) => Some(Need::OnlyTrue(cid)),
                            _ => None,
                        };
                        let g_f = match c {
                            V::Inst(cid) => Some(Need::OnlyFalse(cid)),
                            _ => None,
                        };
                        single_pred[t] = Some((bi, g_t));
                        single_pred[f] = Some((bi, g_f));
                    } else {
                        single_pred[t] = Some((bi, None));
                    }
                }
                _ => {}
            }
        }
        let mut block_guard: Vec<Option<Need>> = vec![None; nb];
        let mut block_guards: Vec<[Option<Need>; 4]> = vec![[None; 4]; nb];
        for bi in 0..nb {
            if bi == 0 || !reached[bi] || pred_count[bi] != 1 {
                continue;
            }
            let mut cur = bi;
            let mut hops = 0u32;
            let mut g_len = 0usize;
            while cur != 0 && pred_count[cur] == 1 && hops < 24 && g_len < 4 {
                let Some((p, edge_g)) = single_pred[cur] else {
                    break;
                };
                if let Some(g) = edge_g {
                    if block_guard[bi].is_none() {
                        block_guard[bi] = Some(g);
                    }
                    block_guards[bi][g_len] = Some(g);
                    g_len += 1;
                }
                cur = p;
                hops += 1;
            }
        }

        // Exact edge guard for a CFG edge `from_blk -> to_blk` (used for `Phi` incoming arms).
        let phi_edge_guard = |m: &Module, from_blk: usize, to_blk: usize| -> Option<Need> {
            if let Some(Term::CondBr(V::Inst(c), t, f)) = m.blocks[from_blk].term
                && t != f
            {
                if t == to_blk {
                    return Some(Need::OnlyTrue(c));
                }
                if f == to_blk {
                    return Some(Need::OnlyFalse(c));
                }
            }
            block_guard[from_blk]
        };

        // 2. Helper predicates on i1 SSA conditions (strictly pure, bounded depth).
        let is_not_of = |m: &Module, a: u32, b: u32| -> bool {
            match m.insts[a as usize].op {
                Op::Bin(Bin::Xor, V::Inst(x), k) | Op::Bin(Bin::Xor, k, V::Inst(x)) => {
                    x == b && m.int_k(k).is_some_and(|(bits, val)| bits == 1 && val == 1)
                }
                _ => false,
            }
        };
        fn implies_true(m: &Module, a: u32, target: u32, depth: u8) -> bool {
            if a == target {
                return true;
            }
            if depth == 0 {
                return false;
            }
            match m.insts[a as usize].op {
                Op::Bin(Bin::And, x, y) => {
                    (matches!(x, V::Inst(xi) if implies_true(m, xi, target, depth - 1)))
                        || (matches!(y, V::Inst(yi) if implies_true(m, yi, target, depth - 1)))
                }
                // `select(c, t, false)` is equivalent to `and(c, t)`.
                Op::Select(c, t, f) if m.int_k(f).is_some_and(|(_, val)| val == 0) => {
                    (matches!(c, V::Inst(ci) if implies_true(m, ci, target, depth - 1)))
                        || (matches!(t, V::Inst(ti) if implies_true(m, ti, target, depth - 1)))
                }
                _ => false,
            }
        }
        let sat_true = |m: &Module, demand: Need, sel_cond: u32| -> bool {
            match demand {
                Need::OnlyTrue(g) => implies_true(m, g, sel_cond, 4),
                Need::OnlyFalse(g) => is_not_of(m, sel_cond, g) || is_not_of(m, g, sel_cond),
                _ => false,
            }
        };
        let sat_false = |m: &Module, demand: Need, sel_cond: u32| -> bool {
            match demand {
                Need::OnlyFalse(g) => g == sel_cond,
                Need::OnlyTrue(g) => is_not_of(m, g, sel_cond) || is_not_of(m, sel_cond, g),
                _ => false,
            }
        };
        let join_need = |m: &Module, a: Need, b: Need| -> Need {
            match (a, b) {
                (Need::Unused, x) | (x, Need::Unused) => x,
                (Need::All, _) | (_, Need::All) => Need::All,
                (Need::OnlyTrue(x), Need::OnlyTrue(y)) => {
                    if x == y {
                        Need::OnlyTrue(x)
                    } else if implies_true(m, x, y, 4) {
                        Need::OnlyTrue(y)
                    } else if implies_true(m, y, x, 4) {
                        Need::OnlyTrue(x)
                    } else {
                        Need::All
                    }
                }
                (Need::OnlyFalse(x), Need::OnlyFalse(y)) if x == y => Need::OnlyFalse(x),
                _ => Need::All,
            }
        };

        // 3. Classify DXIL helper calls.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum CallClass {
            LanePure,
            LaneLocalMem,
            GuardedStore,
            Other,
        }
        let effects = self.effects();
        let call_class: Vec<CallClass> = self
            .funcs
            .iter()
            .map(|f| {
                let s = f.name.as_str();
                if s.starts_with("dx.op.unary.")
                    || s.starts_with("dx.op.binary.")
                    || s.starts_with("dx.op.tertiary.")
                    || s.starts_with("dx.op.dot")
                    || s == "dx.op.legacyF16ToF32"
                    || s == "dx.op.legacyF32ToF16"
                    || s.starts_with("dx.op.isSpecialFloat.")
                    || s == "dx.op.makeDouble"
                    || s == "dx.op.splitDouble"
                {
                    CallClass::LanePure
                } else if s.starts_with("dx.op.rawBufferStore.")
                    || s.starts_with("dx.op.bufferStore.")
                    || s.starts_with("dx.op.textureStore.")
                    || s.starts_with("dx.op.storeOutput.")
                {
                    CallClass::GuardedStore
                } else if s.starts_with("dx.op.rawBufferLoad.")
                    || s.starts_with("dx.op.bufferLoad.")
                    || s.starts_with("dx.op.textureLoad.")
                    || s.starts_with("dx.op.sampleLevel.")
                    || s.starts_with("dx.op.sampleGrad.")
                    || s.starts_with("dx.op.sampleCmpLevelZero.")
                    || s == "dx.op.createHandleFromHeap"
                    || s == "dx.op.annotateHandle"
                    || s == "dx.op.createHandleFromBinding"
                    || s.starts_with("dx.op.getDimensions")
                {
                    CallClass::LaneLocalMem
                } else {
                    CallClass::Other
                }
            })
            .collect();

        // Map each instruction id to its owning block (for Phi edge & block-guard lookups).
        let mut inst_block = vec![usize::MAX; n];
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                inst_block[id as usize] = bi;
            }
        }

        // Helper: strengthen a demand using the enclosing block's guard stack.
        let bypass_with_guards =
            |m: &Module, v: V, demand: Need, guards: &[Option<Need>; 4]| -> V {
                let mut cur_v = v;
                let mut hops = 0u8;
                while let V::Inst(sid) = cur_v
                    && hops < 8
                {
                    let Op::Select(V::Inst(sc), sx, sy) = m.insts[sid as usize].op else {
                        break;
                    };
                    if sat_true(m, demand, sc)
                        || guards.iter().flatten().any(|&g| sat_true(m, g, sc))
                    {
                        cur_v = sx;
                        hops += 1;
                    } else if sat_false(m, demand, sc)
                        || guards.iter().flatten().any(|&g| sat_false(m, g, sc))
                    {
                        cur_v = sy;
                        hops += 1;
                    } else {
                        break;
                    }
                }
                cur_v
            };

        // 4. Worklist-based backward demand propagation (fixed point).
        let mut need = vec![Need::Unused; n];
        let mut work: Vec<u32> = Vec::with_capacity(n / 4);
        let mut in_work = vec![false; n];
        let raise = |v: V,
                     delta: Need,
                     m: &Module,
                     need: &mut [Need],
                     work: &mut Vec<u32>,
                     in_work: &mut [bool]| {
            if delta == Need::Unused {
                return;
            }
            let V::Inst(id) = v else { return };
            let idx = id as usize;
            let joined = join_need(m, need[idx], delta);
            if joined != need[idx] {
                need[idx] = joined;
                if !in_work[idx] {
                    in_work[idx] = true;
                    work.push(id);
                }
            }
        };

        // Seed roots (side-effecting instructions & conditional branches).
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            let bg = block_guard[bi];
            if let Some(Term::CondBr(c, _, _)) = blk.term {
                raise(
                    c,
                    bg.unwrap_or(Need::All),
                    self,
                    &mut need,
                    &mut work,
                    &mut in_work,
                );
            }
            for &id in &blk.body {
                match &self.insts[id as usize].op {
                    Op::Store(val, ptr) => {
                        let d = bg.unwrap_or(Need::All);
                        raise(*ptr, d, self, &mut need, &mut work, &mut in_work);
                        raise(*val, d, self, &mut need, &mut work, &mut in_work);
                    }
                    Op::AtomicRmw(_, ptr, val) => {
                        let d = bg.unwrap_or(Need::All);
                        raise(*ptr, d, self, &mut need, &mut work, &mut in_work);
                        raise(*val, d, self, &mut need, &mut work, &mut in_work);
                    }
                    Op::CmpXchg(ptr, cmp, val) => {
                        let d = bg.unwrap_or(Need::All);
                        raise(*ptr, d, self, &mut need, &mut work, &mut in_work);
                        raise(*cmp, d, self, &mut need, &mut work, &mut in_work);
                        raise(*val, d, self, &mut need, &mut work, &mut in_work);
                    }
                    Op::Call(f, args) if effects[*f as usize] == opt::Effect::Writes => {
                        let d = if call_class[*f as usize] == CallClass::GuardedStore {
                            bg.unwrap_or(Need::All)
                        } else {
                            Need::All
                        };
                        for &a in args {
                            raise(a, d, self, &mut need, &mut work, &mut in_work);
                        }
                    }
                    _ => {}
                }
            }
        }

        // Propagate demands backward until convergence.
        while let Some(id) = work.pop() {
            let idx = id as usize;
            in_work[idx] = false;
            let cur = need[idx];
            if cur == Need::Unused {
                continue;
            }
            let bi = inst_block[idx];
            let bg = if bi < nb { block_guard[bi] } else { None };
            match &self.insts[idx].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
                    raise(*a, cur, self, &mut need, &mut work, &mut in_work);
                    raise(*b, cur, self, &mut need, &mut work, &mut in_work);
                }
                Op::Cast(_, a) | Op::Extract(a, _) => {
                    raise(*a, cur, self, &mut need, &mut work, &mut in_work);
                }
                Op::Select(cond, t, f) => {
                    if let V::Inst(cid) = *cond {
                        if sat_true(self, cur, cid) {
                            raise(*t, cur, self, &mut need, &mut work, &mut in_work);
                        } else if sat_false(self, cur, cid) {
                            raise(*f, cur, self, &mut need, &mut work, &mut in_work);
                        } else {
                            let t_need = match cur {
                                Need::OnlyTrue(g) if implies_true(self, g, cid, 4) => {
                                    Need::OnlyTrue(g)
                                }
                                _ => Need::OnlyTrue(cid),
                            };
                            raise(*cond, cur, self, &mut need, &mut work, &mut in_work);
                            raise(*t, t_need, self, &mut need, &mut work, &mut in_work);
                            raise(
                                *f,
                                Need::OnlyFalse(cid),
                                self,
                                &mut need,
                                &mut work,
                                &mut in_work,
                            );
                        }
                    } else {
                        raise(*cond, cur, self, &mut need, &mut work, &mut in_work);
                        raise(*t, cur, self, &mut need, &mut work, &mut in_work);
                        raise(*f, cur, self, &mut need, &mut work, &mut in_work);
                    }
                }
                Op::Phi(incoming) if bi < nb => {
                    // Loop-safe: only use each incoming CFG edge's own local guard, never `cur`.
                    for &(val, from_blk) in incoming {
                        if reached[from_blk] {
                            let d = phi_edge_guard(self, from_blk, bi).unwrap_or(Need::All);
                            raise(val, d, self, &mut need, &mut work, &mut in_work);
                        }
                    }
                }
                Op::Gep(_, base, indices) => {
                    let d = bg.unwrap_or(Need::All);
                    raise(*base, d, self, &mut need, &mut work, &mut in_work);
                    for &index in indices {
                        raise(index, d, self, &mut need, &mut work, &mut in_work);
                    }
                }
                Op::Load(ptr) => {
                    raise(
                        *ptr,
                        bg.unwrap_or(Need::All),
                        self,
                        &mut need,
                        &mut work,
                        &mut in_work,
                    );
                }
                Op::Call(f, args) if call_class[*f as usize] == CallClass::LanePure => {
                    for &a in args {
                        raise(a, cur, self, &mut need, &mut work, &mut in_work);
                    }
                }
                Op::Call(f, args) if call_class[*f as usize] == CallClass::LaneLocalMem => {
                    let d = bg.unwrap_or(Need::All);
                    for &a in args {
                        raise(a, d, self, &mut need, &mut work, &mut in_work);
                    }
                }
                other => {
                    // Conservative barrier for cross-lane wave/quad/deriv/implicit-sample/rayQuery ops.
                    for_each_operand(other, |a| {
                        raise(a, Need::All, self, &mut need, &mut work, &mut in_work);
                    });
                }
            }
        }

        // 5. Rewrite eliminated selects and per-operand select bypasses.
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut changed = false;

        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                let idx = id as usize;
                let cur = need[idx];
                if cur == Need::Unused {
                    continue;
                }
                if let Op::Select(V::Inst(cid), t, f) = self.insts[idx].op {
                    if sat_true(self, cur, cid) {
                        repl[idx] = Some(t);
                        changed = true;
                    } else if sat_false(self, cur, cid) {
                        repl[idx] = Some(f);
                        changed = true;
                    }
                }
            }
        }

        // Collect operand patches without borrowing `self.insts` mutably while reading it.
        enum Patch {
            SelectArms(usize, V, V),
            Operand(usize, Need, [Option<Need>; 4]),
            PhiIncoming(usize, Vec<(V, usize)>),
            CondBrTerm(usize, V),
        }
        let mut patches: Vec<Patch> = Vec::new();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            let bg = block_guard[bi];
            let bgs = block_guards[bi];

            // Bypass selects on Phi incoming edges using each edge's own exact guard.
            for &id in &blk.phis {
                let idx = id as usize;
                if let Op::Phi(ref incoming) = self.insts[idx].op {
                    let mut any = false;
                    let mut new_in = Vec::with_capacity(incoming.len());
                    for &(val, from_blk) in incoming {
                        let nv = if reached[from_blk] {
                            if let Some(eg) = phi_edge_guard(self, from_blk, bi) {
                                bypass_with_guards(self, val, eg, &block_guards[from_blk])
                            } else {
                                val
                            }
                        } else {
                            val
                        };
                        if nv != val {
                            any = true;
                        }
                        new_in.push((nv, from_blk));
                    }
                    if any {
                        patches.push(Patch::PhiIncoming(idx, new_in));
                    }
                }
            }

            // Bypass selects on guarded block terminators (`CondBr`).
            if let Some(Term::CondBr(c, _, _)) = blk.term
                && let Some(g) = bg
            {
                let nc = bypass_with_guards(self, c, g, &bgs);
                if nc != c {
                    patches.push(Patch::CondBrTerm(bi, nc));
                }
            }

            for &id in &blk.body {
                let idx = id as usize;
                if repl[idx].is_some() {
                    continue;
                }
                let cur = need[idx];
                match &self.insts[idx].op {
                    Op::Select(V::Inst(cid), t, f) => {
                        let t_need = match cur {
                            Need::OnlyTrue(g) if implies_true(self, g, *cid, 4) => {
                                Need::OnlyTrue(g)
                            }
                            _ => Need::OnlyTrue(*cid),
                        };
                        let nt = bypass_with_guards(self, *t, t_need, &bgs);
                        let nf = bypass_with_guards(self, *f, Need::OnlyFalse(*cid), &bgs);
                        if nt != *t || nf != *f {
                            patches.push(Patch::SelectArms(idx, nt, nf));
                        }
                    }
                    Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) => {
                        if matches!(cur, Need::OnlyTrue(_) | Need::OnlyFalse(_)) || bg.is_some() {
                            let d = if matches!(cur, Need::OnlyTrue(_) | Need::OnlyFalse(_)) {
                                cur
                            } else {
                                Need::Unused
                            };
                            let mut any = false;
                            for_each_operand(&self.insts[idx].op, |v| {
                                if bypass_with_guards(self, v, d, &bgs) != v {
                                    any = true;
                                }
                            });
                            if any {
                                patches.push(Patch::Operand(idx, d, bgs));
                            }
                        }
                    }
                    Op::Call(f, args) if call_class[*f as usize] == CallClass::LanePure => {
                        if matches!(cur, Need::OnlyTrue(_) | Need::OnlyFalse(_)) || bg.is_some() {
                            let d = if matches!(cur, Need::OnlyTrue(_) | Need::OnlyFalse(_)) {
                                cur
                            } else {
                                Need::Unused
                            };
                            if args
                                .iter()
                                .any(|&v| bypass_with_guards(self, v, d, &bgs) != v)
                            {
                                patches.push(Patch::Operand(idx, d, bgs));
                            }
                        }
                    }
                    Op::Call(f, args)
                        if matches!(
                            call_class[*f as usize],
                            CallClass::GuardedStore | CallClass::LaneLocalMem
                        ) =>
                    {
                        if let Some(g) = bg
                            && args
                                .iter()
                                .any(|&v| bypass_with_guards(self, v, g, &bgs) != v)
                        {
                            patches.push(Patch::Operand(idx, g, bgs));
                        }
                    }
                    Op::Store(..)
                    | Op::AtomicRmw(..)
                    | Op::CmpXchg(..)
                    | Op::Gep(..)
                    | Op::Load(..) => {
                        if let Some(g) = bg {
                            let mut any = false;
                            for_each_operand(&self.insts[idx].op, |v| {
                                if bypass_with_guards(self, v, g, &bgs) != v {
                                    any = true;
                                }
                            });
                            if any {
                                patches.push(Patch::Operand(idx, g, bgs));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if !patches.is_empty() {
            let mut resolved_ops: Vec<(usize, Op)> = Vec::new();
            let mut resolved_terms: Vec<(usize, V)> = Vec::new();
            for p in patches {
                match p {
                    Patch::SelectArms(idx, nt, nf) => {
                        if let Op::Select(c, _, _) = self.insts[idx].op {
                            resolved_ops.push((idx, Op::Select(c, nt, nf)));
                        }
                    }
                    Patch::Operand(idx, d, bgs) => {
                        let mut op = self.insts[idx].op.clone();
                        rewrite_operands(&mut op, |v| bypass_with_guards(self, v, d, &bgs));
                        resolved_ops.push((idx, op));
                    }
                    Patch::PhiIncoming(idx, new_in) => {
                        resolved_ops.push((idx, Op::Phi(new_in)));
                    }
                    Patch::CondBrTerm(bi, nc) => {
                        resolved_terms.push((bi, nc));
                    }
                }
            }
            for (idx, op) in resolved_ops {
                self.insts[idx].op = op;
            }
            for (bi, nc) in resolved_terms {
                if let Some(Term::CondBr(_, t, f)) = self.blocks[bi].term {
                    self.blocks[bi].term = Some(Term::CondBr(nc, t, f));
                }
            }
            changed = true;
        }

        if changed {
            self.apply_replacements(&repl);
        }
        changed
    }

    /// Rewrites all operand uses according to `repl` and strips replaced instructions from blocks.
    fn apply_replacements(&mut self, repl: &[Option<V>]) {
        let resolve = |mut v: V| -> V {
            let mut hops = 0;
            while let V::Inst(id) = v
                && let Some(next) = repl[id as usize]
                && hops < 64
            {
                v = next;
                hops += 1;
            }
            v
        };

        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            blk.body.retain(|&i| repl[i as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                rewrite_operands(&mut insts[i as usize].op, resolve);
            }
        }
    }
}

#[inline]
fn sign_ext(bits: u32, x: u64) -> i64 {
    if bits >= 64 {
        x as i64
    } else {
        let sh = 64 - bits;
        ((x << sh) as i64) >> sh
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Attr;

    #[test]
    fn shrink_raw_buffer_load_mask_to_used_prefix_only() {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let ty_i8 = m.int(8);
        let f32t = m.float();
        let p_i8 = m.ptr(ty_i8);
        let h_ty = m.named_struct("dx.types.Handle", vec![p_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let entry_sig = m.func_ty(void, vec![]);
        m.ptr(entry_sig);
        let _entry_fn = m.function("main", entry_sig, None, true);
        let load_ty = m.func_ty(res_ret, vec![i32t, h_ty, i32t, i32t, ty_i8, i32t]);
        m.ptr(load_ty);
        let f_load = m.function(
            "dx.op.rawBufferLoad.f32",
            load_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let store_ty = m.func_ty(
            void,
            vec![i32t, h_ty, i32t, i32t, f32t, f32t, f32t, f32t, ty_i8, i32t],
        );
        m.ptr(store_ty);
        let f_store = m.function(
            "dx.op.rawBufferStore.f32",
            store_ty,
            Some(Attr::NoUnwind),
            false,
        );

        let b = m.new_block();
        let h = m.undef(h_ty);
        let op_l = m.i32(139);
        let op_s = m.i32(140);
        let off0 = m.i32(0);
        let off16 = m.i32(16);
        let off32 = m.i32(32);
        let undef_i32 = m.undef(i32t);
        let m15 = m.i8(15);
        let al = m.i32(4);

        // Load A: only lane 0 extracted -> must shrink to mask 1.
        let r0 = m.call(b, f_load, vec![op_l, h, off0, undef_i32, m15, al]);
        let x0 = m.extract(b, r0, 0);
        // Load B: lanes 0 and 2 extracted -> must shrink to mask 7 (contiguous prefix).
        let r1 = m.call(b, f_load, vec![op_l, h, off16, undef_i32, m15, al]);
        let x1 = m.extract(b, r1, 2);
        // Load C: lane 4 (residency status) extracted and used -> must stay mask 15.
        let r2 = m.call(b, f_load, vec![op_l, h, off32, undef_i32, m15, al]);
        let st = m.extract(b, r2, 4);
        let st_f = m.cast(b, Cast::Bitcast, st, f32t);
        let x2 = m.extract(b, r2, 0);
        m.call(
            b,
            f_store,
            vec![op_s, h, off0, undef_i32, x0, x1, x2, st_f, m15, al],
        );
        m.terminate(b, Term::Ret);

        m.optimise(opt::ALL);

        let mask_of = |v: V| -> u64 {
            let V::Inst(id) = v else {
                panic!("expected inst")
            };
            let Op::Call(_, args) = &m.insts[id as usize].op else {
                panic!("expected call")
            };
            m.int_k(args[4]).unwrap().1
        };
        assert_eq!(mask_of(r0), 1);
        assert_eq!(mask_of(r1), 7);
        assert_eq!(mask_of(r2), 15);
    }

    #[test]
    fn bitcast_through_select_and_shift_mask_simplify() {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let f32t = m.float();
        let entry_sig = m.func_ty(void, vec![]);
        m.ptr(entry_sig);
        let _entry_fn = m.function("main", entry_sig, None, true);
        let sink_ty = m.func_ty(void, vec![f32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);
        let src_ty = m.func_ty(i32t, vec![]);
        m.ptr(src_ty);
        let src_fn = m.function("src", src_ty, Some(Attr::ReadOnly), false);

        let b = m.new_block();
        let x = m.call(b, src_fn, vec![]);
        let k8 = m.i32(8);
        let shl = m.bin(b, Bin::Shl, x, k8);
        let lshr = m.bin(b, Bin::LShr, shl, k8); // -> and(x, 0x00FFFFFF)
        let mask24 = m.i32(0x00FF_FFFF);
        let red_and = m.bin(b, Bin::And, lshr, mask24); // -> elided!

        let f_in = m.cast(b, Cast::UiToFp, x, f32t);
        let f_as_i = m.cast(b, Cast::Bitcast, f_in, i32t);
        let one_bits = m.i32(1.0f32.to_bits());
        let zero_i32 = m.i32(0);
        let cond = m.cmp(b, pred::NE, x, zero_i32);
        let sel_i = m.select(b, cond, f_as_i, one_bits);
        let sel_f = m.cast(b, Cast::Bitcast, sel_i, f32t);

        m.call(b, sink, vec![sel_f, red_and]);
        m.terminate(b, Term::Ret);

        m.optimise(opt::ALL);

        let ops: Vec<&Op> = m.blocks[b]
            .body
            .iter()
            .map(|&id| &m.insts[id as usize].op)
            .collect();
        assert!(
            !ops.iter()
                .any(|op| matches!(op, Op::Cast(Cast::Bitcast, _))),
            "bitcasts should be gone: {ops:?}"
        );
        assert!(
            !ops.iter()
                .any(|op| matches!(op, Op::Bin(Bin::Shl | Bin::LShr, _, _))),
            "shl+lshr should become single and: {ops:?}"
        );
        let ands = ops
            .iter()
            .filter(|op| matches!(op, Op::Bin(Bin::And, _, _)))
            .count();
        assert_eq!(ands, 1, "redundant second mask should fold: {ops:?}");
    }

    #[test]
    fn elim_guarded_selects_strips_temp_chain_and_preserves_live_out_and_phi() {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        let _main = m.function("main", fty, None, true);
        let src_ty = m.func_ty(i32t, vec![]);
        m.ptr(src_ty);
        let src = m.function("src", src_ty, Some(Attr::ReadOnly), false);
        let cond_ty = m.func_ty(i1t, vec![]);
        m.ptr(cond_ty);
        let cond_fn = m.function("cond", cond_ty, Some(Attr::ReadOnly), false);
        let sink_ty = m.func_ty(void, vec![i32t]);
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let g = m.call(b, cond_fn, vec![]);
        let c2 = m.call(b, cond_fn, vec![]);
        let g2 = m.bin(b, Bin::And, g, c2); // nested guard: g2 -> g
        let a = m.call(b, src, vec![]);
        let old0 = m.i32(11);
        let old1 = m.i32(22);
        let old2 = m.i32(33);
        let k1 = m.i32(1);
        let k2 = m.i32(2);

        // Temp chain under guard `g`, ending in live-out select under `g2` (which implies `g`).
        let t0 = m.bin(b, Bin::Add, a, k1);
        let v0 = m.select(b, g, t0, old0); // dead select! only used under g/g2
        let t1 = m.bin(b, Bin::Mul, v0, k2);
        let v1 = m.select(b, g, t1, old1); // dead select! only used under g2
        let v2 = m.select(b, g2, v1, old2); // live-out: MUST survive!

        m.call(b, sink, vec![v2]);
        m.terminate(b, Term::Ret);

        m.optimise(opt::ALL);

        let selects: usize = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(
            selects, 1,
            "only live-out select v2 should remain; temps v0/v1 must vanish"
        );
    }

    #[test]
    fn elim_guarded_selects_keeps_select_feeding_cross_lane_wave_op() {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        let _main = m.function("main", fty, None, true);
        let src_ty = m.func_ty(i32t, vec![]);
        m.ptr(src_ty);
        let src = m.function("src", src_ty, Some(Attr::ReadOnly), false);
        let cond_ty = m.func_ty(i1t, vec![]);
        m.ptr(cond_ty);
        let cond_fn = m.function("cond", cond_ty, Some(Attr::ReadOnly), false);
        let wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(wave_ty);
        let wave_fn = m.function(
            "dx.op.waveReadLaneFirst.i32",
            wave_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let sink_ty = m.func_ty(void, vec![i32t]);
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let g = m.call(b, cond_fn, vec![]);
        let a = m.call(b, src, vec![]);
        let old = m.i32(7);
        let op_w = m.i32(118);
        let v0 = m.select(b, g, a, old);
        let w = m.call(b, wave_fn, vec![op_w, v0]); // cross-lane! must keep v0 select!
        let v1 = m.select(b, g, w, old);
        m.call(b, sink, vec![v1]);
        m.terminate(b, Term::Ret);

        m.optimise(opt::ALL);

        let selects: usize = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(
            selects, 2,
            "cross-lane wave op must demand All and keep v0 select"
        );
    }

    fn emit_legacy_mul_ir(m: &mut Module, b: usize, a: V, bb: V) -> V {
        let zero = m.f32(0);
        let mul = m.bin(b, Bin::Mul, a, bb);
        let az = m.cmp(b, pred::OEQ, a, zero);
        let bz = m.cmp(b, pred::OEQ, bb, zero);
        let z = m.bin(b, Bin::Or, az, bz);
        m.select(b, z, zero, mul)
    }

    #[test]
    fn known_fp_class_clamp_to_finite_rcp_and_one_sided_nonzero() {
        let mut m = Module::default();
        m.fast_math = 0x08; // nsz enabled (matches HOST_FLOAT_DEFAULT = 0x3F7)
        let void = m.void();
        let i32t = m.int(32);
        let f32t = m.float();
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        let _main = m.function("main", fty, None, true);
        let src_ty = m.func_ty(f32t, vec![i32t]);
        m.ptr(src_ty);
        let src = m.function("src", src_ty, Some(Attr::ReadOnly), false);
        let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        m.ptr(bin_ty);
        let bin_f32 = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let un_ty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(un_ty);
        let un_f32 = m.function("dx.op.unary.f32", un_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.func_ty(void, vec![f32t, f32t, f32t, f32t]);
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let unk_a = m.call(b, src, vec![k0]);
        let unk_b = m.call(b, src, vec![k1]);
        let op_fmax = m.i32(35);
        let op_fmin = m.i32(36);
        let op_rsq = m.i32(25);
        let eps = m.f32(1e-6f32.to_bits());
        let ten = m.f32(10.0f32.to_bits());
        let zero = m.f32(0.0f32.to_bits());
        let one = m.f32(1.0f32.to_bits());

        // 1. Clamp-to-finite + strictly non-zero: `FMin(FMax(unk_a, 1e-6), 10.0)` ∈ [1e-6, 10.0], !may_zero.
        //    `legacy_mul(clamped_nz, unk_b)` MUST collapse to plain `FMul` even though `unk_b` is unknown!
        let ge_eps = m.call(b, bin_f32, vec![op_fmax, unk_a, eps]);
        let clamped_nz = m.call(b, bin_f32, vec![op_fmin, ge_eps, ten]);
        let mul1 = emit_legacy_mul_ir(&mut m, b, clamped_nz, unk_b);

        // 2. `rcp(FMax(unk_a, 1e-6))` ∈ [0, 1e6] (provably finite) and `rsqrt(FMax(unk_a, 1e-6))` ∈ [0, 1e3] (finite).
        //    `legacy_mul(rcp, rsq)` MUST collapse completely to plain `FMul`!
        let rcp = m.bin(b, Bin::SDiv, one, ge_eps);
        let rsq = m.call(b, un_f32, vec![op_rsq, ge_eps]);
        let mul2 = emit_legacy_mul_ir(&mut m, b, rcp, rsq);

        // 3. Finite-with-zero * unknown: `FMin(FMax(unk_a, 0.0), 10.0)` ∈ [0, 10] (may be 0) * `unk_b`.
        //    MUST halve 2-sided `or(a==0, b==0)` to 1-sided `select(a==0, 0, a*b)` (no `Or`, 1 `Select`)!
        let ge_zero = m.call(b, bin_f32, vec![op_fmax, unk_a, zero]);
        let clamped_z = m.call(b, bin_f32, vec![op_fmin, ge_zero, ten]);
        let mul3 = emit_legacy_mul_ir(&mut m, b, clamped_z, unk_b);

        // 4. Both completely unknown: `legacy_mul(unk_a, unk_b)` MUST retain full 2-sided guard (zero fireflies!).
        let mul4 = emit_legacy_mul_ir(&mut m, b, unk_a, unk_b);

        m.call(b, sink, vec![mul1, mul2, mul3, mul4]);
        m.terminate(b, Term::Ret);

        m.optimise(opt::ALL);

        let selects: Vec<u32> = m.blocks[b]
            .body
            .iter()
            .copied()
            .filter(|&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .collect();
        let ors = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Bin(Bin::Or, _, _)))
            .count();
        assert_eq!(
            selects.len(),
            2,
            "mul1 & mul2 must collapse; only mul3 (1-sided) & mul4 (2-sided) selects remain"
        );
        assert_eq!(
            ors, 1,
            "only mul4 keeps 2-sided Or; mul3 must be halved to 1-sided OEQ"
        );
    }

    #[test]
    fn known_fp_class_loop_phi_stays_sound_without_underapproximation() {
        let mut m = Module::default();
        m.fast_math = 0x08;
        let void = m.void();
        let i1t = m.int(1);
        let f32t = m.float();
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        let _main = m.function("main", fty, None, true);
        let cond_ty = m.func_ty(i1t, vec![]);
        m.ptr(cond_ty);
        let cond_fn = m.function("cond", cond_ty, Some(Attr::ReadOnly), false);
        let src_ty = m.func_ty(f32t, vec![]);
        m.ptr(src_ty);
        let src = m.function("src", src_ty, Some(Attr::ReadOnly), false);
        let sink_ty = m.func_ty(void, vec![f32t]);
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);

        let entry = m.new_block();
        let header = m.new_block();
        let exit = m.new_block();

        let one = m.f32(1.0f32.to_bits());
        let unk = m.call(entry, src, vec![]);
        m.terminate(entry, Term::Br(header));

        // Unbounded loop accumulator `acc = phi(1.0, acc + 1.0)` can overflow to +Inf!
        let acc = m.phi(header, f32t);
        let next = m.bin(header, Bin::Add, acc, one);
        m.set_phi(acc, vec![(one, entry), (next, header)]);
        let c = m.call(header, cond_fn, vec![]);
        m.terminate(header, Term::CondBr(c, header, exit));

        let prod = emit_legacy_mul_ir(&mut m, exit, acc, unk);
        m.call(exit, sink, vec![prod]);
        m.terminate(exit, Term::Ret);

        m.optimise(opt::ALL);

        let exit_selects = m.blocks[exit]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(
            exit_selects, 1,
            "unbounded loop accumulator may overflow to +Inf and must keep legacy_mul guard"
        );
    }

    #[test]
    fn uniformize_clears_group_id_and_preserves_divergent_and_get_dimensions() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let i8p = m.ptr(i8t);
        let h_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let dims_ty = m.named_struct("dx.types.Dimensions", vec![i32t, i32t, i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);
        let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(gid_ty);
        let fn_gid = m.function("dx.op.groupId", gid_ty, Some(Attr::ReadNone), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(tid_ty);
        let fn_tid = m.function("dx.op.threadId", tid_ty, Some(Attr::ReadNone), false);
        let heap_ty = m.func_ty(h_ty, vec![i32t, i32t, i1t, i1t]);
        m.ptr(heap_ty);
        let fn_heap = m.function(
            "dx.op.createHandleFromHeap",
            heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let ann_ty = m.func_ty(h_ty, vec![i32t, h_ty, props_ty]);
        m.ptr(ann_ty);
        let fn_ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let dim_ty = m.func_ty(dims_ty, vec![i32t, h_ty, i32t]);
        m.ptr(dim_ty);
        let fn_dim = m.function("dx.op.getDimensions", dim_ty, Some(Attr::ReadOnly), false);
        let load_ty = m.func_ty(res_ret, vec![i32t, h_ty, i32t, i32t, i8t, i32t]);
        m.ptr(load_ty);
        let fn_load = m.function(
            "dx.op.rawBufferLoad.i32",
            load_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let sink_ty = m.func_ty(void, vec![i32t, i32t, i32t]);
        m.ptr(sink_ty);
        let fn_sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let k0 = m.i32(0);
        let op_gid = m.i32(94);
        let op_tid = m.i32(93);
        let op_heap = m.i32(218);
        let op_ann = m.i32(216);
        let op_dim = m.i32(72);
        let op_load = m.i32(139);
        let no = m.bool(false);
        let yes = m.bool(true);
        let k11 = m.i32(11);
        let props = m.aggregate(props_ty, &[k11, k0]);
        let undef_i32 = m.undef(i32t);
        let m1 = m.i8(1);
        let al = m.i32(4);

        let k1 = m.i32(1);
        let gid = m.call(b, fn_gid, vec![op_gid, k0]);
        let gid_dim = m.call(b, fn_gid, vec![op_gid, k1]);
        let tid = m.call(b, fn_tid, vec![op_tid, k0]);

        // Handle 1: uniform SV_GroupID index, data load -> MUST clear nonUniform to false.
        let h1 = m.call(b, fn_heap, vec![op_heap, gid, no, yes]);
        let a1 = m.call(b, fn_ann, vec![op_ann, h1, props]);
        let l1 = m.call(b, fn_load, vec![op_load, a1, k0, undef_i32, m1, al]);
        let v1 = m.extract(b, l1, 0);

        // Handle 2: divergent SV_DispatchThreadID index -> MUST keep nonUniform = true!
        let h2 = m.call(b, fn_heap, vec![op_heap, tid, no, yes]);
        let a2 = m.call(b, fn_ann, vec![op_ann, h2, props]);
        let l2 = m.call(b, fn_load, vec![op_load, a2, k0, undef_i32, m1, al]);
        let v2 = m.extract(b, l2, 0);

        // Handle 3: uniform index BUT feeds `getDimensions` -> MUST keep nonUniform = true (AMD RDNA4 safety)!
        let h3 = m.call(b, fn_heap, vec![op_heap, gid_dim, no, yes]);
        let a3 = m.call(b, fn_ann, vec![op_ann, h3, props]);
        let d3 = m.call(b, fn_dim, vec![op_dim, a3, undef_i32]);
        let v3 = m.extract(b, d3, 0);

        m.call(b, fn_sink, vec![v1, v2, v3]);
        m.terminate(b, Term::Ret);

        m.optimise(opt::ALL);

        let non_unif_of = |v: V| -> bool {
            let V::Inst(id) = v else {
                panic!("expected inst")
            };
            let Op::Call(_, args) = &m.insts[id as usize].op else {
                panic!("expected call")
            };
            m.int_k(args[3]).unwrap().1 != 0
        };
        assert!(
            !non_unif_of(h1),
            "SV_GroupID data handle must clear nonUniform"
        );
        assert!(
            non_unif_of(h2),
            "SV_DispatchThreadID handle must stay nonUniform"
        );
        assert!(
            non_unif_of(h3),
            "getDimensions handle must stay nonUniform for AMD RDNA4"
        );
    }

    #[test]
    fn dominator_hoist_dedups_sibling_handles_and_hoists_loop_invariant_handle() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let i8p = m.ptr(i8t);
        let h_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);
        let cond_ty = m.func_ty(i1t, vec![]);
        m.ptr(cond_ty);
        let fn_cond = m.function("cond", cond_ty, Some(Attr::ReadOnly), false);
        let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(gid_ty);
        let fn_gid = m.function("dx.op.groupId", gid_ty, Some(Attr::ReadNone), false);
        let heap_ty = m.func_ty(h_ty, vec![i32t, i32t, i1t, i1t]);
        m.ptr(heap_ty);
        let fn_heap = m.function(
            "dx.op.createHandleFromHeap",
            heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let ann_ty = m.func_ty(h_ty, vec![i32t, h_ty, props_ty]);
        m.ptr(ann_ty);
        let fn_ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(res_ret, vec![i32t, h_ty, i32t, i32t, i8t, i32t]);
        m.ptr(load_ty);
        let fn_load = m.function(
            "dx.op.rawBufferLoad.i32",
            load_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let sink_ty = m.func_ty(void, vec![i32t]);
        m.ptr(sink_ty);
        let fn_sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);

        let entry = m.new_block();
        let then_b = m.new_block();
        let else_b = m.new_block();
        let loop_b = m.new_block();
        let exit_b = m.new_block();

        let k0 = m.i32(0);
        let k4 = m.i32(4);
        let op_gid = m.i32(94);
        let op_heap = m.i32(218);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let no = m.bool(false);
        let k11 = m.i32(11);
        let props = m.aggregate(props_ty, &[k11, k0]);
        let undef_i32 = m.undef(i32t);
        let m1 = m.i8(1);
        let al = m.i32(4);

        let slot = m.call(entry, fn_gid, vec![op_gid, k0]);
        let c0 = m.call(entry, fn_cond, vec![]);
        m.terminate(entry, Term::CondBr(c0, then_b, else_b));

        // Identical handles created in sibling branches `then_b` and `else_b` -> must hoist to `entry` & merge!
        let h_then = m.call(then_b, fn_heap, vec![op_heap, slot, no, no]);
        let a_then = m.call(then_b, fn_ann, vec![op_ann, h_then, props]);
        let l_then = m.call(
            then_b,
            fn_load,
            vec![op_load, a_then, k0, undef_i32, m1, al],
        );
        let v_then = m.extract(then_b, l_then, 0);
        m.terminate(then_b, Term::Br(loop_b));

        let h_else = m.call(else_b, fn_heap, vec![op_heap, slot, no, no]);
        let a_else = m.call(else_b, fn_ann, vec![op_ann, h_else, props]);
        let l_else = m.call(
            else_b,
            fn_load,
            vec![op_load, a_else, k4, undef_i32, m1, al],
        );
        let v_else = m.extract(else_b, l_else, 0);
        m.terminate(else_b, Term::Br(loop_b));

        // Loop body also constructs another handle with loop-invariant `slot + 4` -> must hoist out of `loop_b`!
        let acc = m.phi(loop_b, i32t);
        let slot2 = m.bin(loop_b, Bin::Add, slot, k4);
        let h_loop = m.call(loop_b, fn_heap, vec![op_heap, slot2, no, no]);
        let a_loop = m.call(loop_b, fn_ann, vec![op_ann, h_loop, props]);
        let l_loop = m.call(
            loop_b,
            fn_load,
            vec![op_load, a_loop, acc, undef_i32, m1, al],
        );
        let v_loop = m.extract(loop_b, l_loop, 0);
        let next_acc = m.bin(loop_b, Bin::Add, acc, v_loop);
        m.set_phi(
            acc,
            vec![(v_then, then_b), (v_else, else_b), (next_acc, loop_b)],
        );
        let c1 = m.call(loop_b, fn_cond, vec![]);
        m.terminate(loop_b, Term::CondBr(c1, loop_b, exit_b));

        m.call(exit_b, fn_sink, vec![next_acc]);
        m.terminate(exit_b, Term::Ret);

        m.optimise(opt::ALL);

        let count_heap_in = |blk: usize| -> usize {
            m.blocks[blk]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(
                        &m.insts[id as usize].op,
                        Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    )
                })
                .count()
        };
        assert_eq!(
            count_heap_in(then_b),
            0,
            "then_b handle must hoist to entry"
        );
        assert_eq!(
            count_heap_in(else_b),
            0,
            "else_b handle must hoist to entry"
        );
        assert_eq!(
            count_heap_in(loop_b),
            0,
            "loop-invariant handle must hoist out of loop_b"
        );
        assert_eq!(
            count_heap_in(entry),
            2,
            "entry holds exactly 1 merged sibling handle + 1 hoisted loop handle"
        );
    }
}
