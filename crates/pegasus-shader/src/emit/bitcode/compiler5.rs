//! Clean-room PegasusVI Compiler 5.0 DXIL IR Optimizer (`compiler5`).
//!
//! Modular passes gated by `PEGASUS_C5_OPT` (`C5_*`):
//! - **Pass C5-1 (`C5_CLASS_CONE_V2`, in `compiler41.rs`)**: Storage-transparent
//!   `bitcast f32/f16 -> i32/i16` refinement and transitive pole/Inf/NaN dataflow
//!   inside `C41_CLASS_CONE`.
//! - **Pass C5-2 (`C5_BOOL_SELECT_SIMP`, here)**: Vendor-neutral `select.i1`
//!   algebraic reduction, sound condition-implication absorption (`And`/`Or`/`Not`),
//!   and common-arm factoring without ever increasing instruction count or emitting
//!   unsafe predicates.
//! - **Pass C5-3 (`C5_POST_C41_CLEANUP`, in `opt.rs`)**: Post-`C41_CLASS_CONE`
//!   `FMad`/`FSub`/bitcast/GVN cleanup rounds once stripped `legacy_mul` guards
//!   expose newly single-use multiplications and bitcast webs.
//! - **Pass C5-4 (`C5_SCALAR_CBV_LICM`, in `compiler4.rs`)**: Pressure-bounded
//!   uniform scalar/pair (`<= 2` distinct lanes) `cbufferLoadLegacy` LICM in large
//!   compute loops (`<= 48` header Phis, `<= 2048` loop insts).

use super::{Bin, Inst, Module, Op, Term, TypeDef, V, for_each_operand, opt};
use crate::emit::C5_BOOL_SELECT_SIMP;

/// Result of attempting a zero- or single-instruction collapse of `select.i1(c, a, b)`.
enum BoolSelectCollapse {
    /// Collapses to an existing value (0 new instructions).
    Val(V),
    /// Collapses to a single `i1` binary op (1 instruction).
    Bin(Bin, V, V),
    /// Cannot collapse below a `select.i1`.
    KeepSelect,
}

/// Checks if `v` is a live, unmutated `Xor(x, true)` / `Xor(true, x)` boolean negation.
#[inline]
fn is_not_i1(m: &Module, repl: &[Option<V>], mutated: &[bool], v: V) -> Option<(u32, V)> {
    let V::Inst(vid) = v else { return None };
    let idx = vid as usize;
    if idx >= repl.len() || repl[idx].is_some() || mutated[idx] {
        return None;
    }
    if let Op::Bin(Bin::Xor, a, b) = m.insts[idx].op {
        if m.int_k(b).is_some_and(|(w, k)| w == 1 && k == 1) {
            return Some((vid, a));
        }
        if m.int_k(a).is_some_and(|(w, k)| w == 1 && k == 1) {
            return Some((vid, b));
        }
    }
    None
}

#[inline]
fn is_clean_inst(repl: &[Option<V>], mutated: &[bool], v: V) -> Option<u32> {
    let V::Inst(id) = v else { return None };
    let idx = id as usize;
    (idx < repl.len() && repl[idx].is_none() && !mutated[idx]).then_some(id)
}

#[inline]
fn bool_const(m: &Module, v: V) -> Option<bool> {
    m.int_k(v).and_then(|(w, k)| (w == 1).then_some(k != 0))
}

#[derive(Default)]
struct BoolFacts {
    entries: [(u32, bool); 8],
    len: usize,
}

impl BoolFacts {
    #[inline]
    fn as_slice(&self) -> &[(u32, bool)] {
        &self.entries[..self.len]
    }
}

/// Collects sound boolean facts implied by `cond == holds`:
/// - `And(a, b) == true` implies `a == true` and `b == true` (NEVER implies anything when `false`).
/// - `Or(a, b) == false` implies `a == false` and `b == false` (NEVER implies anything when `true`).
/// - `Xor(a, true) == h` implies `a == !h`.
fn collect_known_bools(
    m: &Module,
    repl: &[Option<V>],
    mutated: &[bool],
    cond: V,
    holds: bool,
    out: &mut BoolFacts,
    depth: u8,
) {
    let Some(cid) = is_clean_inst(repl, mutated, cond) else {
        return;
    };
    if out.as_slice().iter().any(|&(id, _)| id == cid) {
        return;
    }
    if out.len < out.entries.len() {
        out.entries[out.len] = (cid, holds);
        out.len += 1;
    }
    if depth == 0 {
        return;
    }
    match m.insts[cid as usize].op {
        Op::Bin(Bin::And, a, b) if holds => {
            collect_known_bools(m, repl, mutated, a, true, out, depth - 1);
            collect_known_bools(m, repl, mutated, b, true, out, depth - 1);
        }
        Op::Bin(Bin::Or, a, b) if !holds => {
            collect_known_bools(m, repl, mutated, a, false, out, depth - 1);
            collect_known_bools(m, repl, mutated, b, false, out, depth - 1);
        }
        Op::Bin(Bin::Xor, a, b) => {
            if m.int_k(b).is_some_and(|(w, k)| w == 1 && k == 1) {
                collect_known_bools(m, repl, mutated, a, !holds, out, depth - 1);
            } else if m.int_k(a).is_some_and(|(w, k)| w == 1 && k == 1) {
                collect_known_bools(m, repl, mutated, b, !holds, out, depth - 1);
            }
        }
        _ => {}
    }
}

/// Evaluates `v` if its truth value is fixed by `facts`.
fn lookup_known_bool(
    m: &Module,
    repl: &[Option<V>],
    mutated: &[bool],
    facts: &[(u32, bool)],
    v: V,
) -> Option<bool> {
    if let Some(k) = bool_const(m, v) {
        return Some(k);
    }
    let cid = is_clean_inst(repl, mutated, v)?;
    for &(fid, val) in facts {
        if fid == cid {
            return Some(val);
        }
    }
    if let Some((_, inner)) = is_not_i1(m, repl, mutated, v)
        && let Some(inner_id) = is_clean_inst(repl, mutated, inner)
    {
        for &(fid, val) in facts {
            if fid == inner_id {
                return Some(!val);
            }
        }
    }
    None
}

/// Simplifies an `i1` arm expression `v` given sound `facts` (guaranteed to hold on this arm).
fn simplify_i1_arm_with_facts(
    m: &Module,
    repl: &[Option<V>],
    mutated: &[bool],
    facts: &[(u32, bool)],
    yes: V,
    no: V,
    mut v: V,
) -> V {
    for _ in 0..6 {
        if let Some(known) = lookup_known_bool(m, repl, mutated, facts, v) {
            return if known { yes } else { no };
        }
        let Some(vid) = is_clean_inst(repl, mutated, v) else {
            break;
        };
        let next = match m.insts[vid as usize].op {
            Op::Select(c2, t2, f2) => match lookup_known_bool(m, repl, mutated, facts, c2) {
                Some(true) => Some(t2),
                Some(false) => Some(f2),
                None => None,
            },
            Op::Bin(Bin::And, a, b) => match (
                lookup_known_bool(m, repl, mutated, facts, a),
                lookup_known_bool(m, repl, mutated, facts, b),
            ) {
                (Some(false), _) | (_, Some(false)) => Some(no),
                (Some(true), _) => Some(b),
                (_, Some(true)) => Some(a),
                _ => None,
            },
            Op::Bin(Bin::Or, a, b) => match (
                lookup_known_bool(m, repl, mutated, facts, a),
                lookup_known_bool(m, repl, mutated, facts, b),
            ) {
                (Some(true), _) | (_, Some(true)) => Some(yes),
                (Some(false), _) => Some(b),
                (_, Some(false)) => Some(a),
                _ => None,
            },
            Op::Bin(Bin::Xor, a, b) => {
                if m.int_k(b).is_some_and(|(w, k)| w == 1 && k == 1) {
                    lookup_known_bool(m, repl, mutated, facts, a)
                        .map(|av| if av { no } else { yes })
                } else if m.int_k(a).is_some_and(|(w, k)| w == 1 && k == 1) {
                    lookup_known_bool(m, repl, mutated, facts, b)
                        .map(|bv| if bv { no } else { yes })
                } else {
                    None
                }
            }
            _ => None,
        };
        match next {
            Some(nv) if nv != v => v = nv,
            _ => break,
        }
    }
    v
}

/// Attempts strictly non-expanding (`<= 1` instruction) algebraic collapse of `select.i1(c, t, f)`.
fn try_collapse_bool_select(
    m: &Module,
    repl: &[Option<V>],
    mutated: &[bool],
    c: V,
    t: V,
    f: V,
    yes: V,
) -> BoolSelectCollapse {
    if let Some(ck) = bool_const(m, c) {
        return BoolSelectCollapse::Val(if ck { t } else { f });
    }
    if t == f {
        return BoolSelectCollapse::Val(t);
    }
    let tk = bool_const(m, t);
    let fk = bool_const(m, f);
    if tk == Some(true) && fk == Some(false) {
        return BoolSelectCollapse::Val(c);
    }
    if tk == Some(false) && fk == Some(true) {
        return BoolSelectCollapse::Bin(Bin::Xor, c, yes);
    }
    if tk == Some(true) || t == c {
        return BoolSelectCollapse::Bin(Bin::Or, c, f);
    }
    if fk == Some(false) || f == c {
        return BoolSelectCollapse::Bin(Bin::And, c, t);
    }
    // `select(c, !c, f)` reusing existing `t == !c` -> `and(!c, f)` (1 op).
    if let Some((_, inner)) = is_not_i1(m, repl, mutated, t)
        && inner == c
    {
        return BoolSelectCollapse::Bin(Bin::And, t, f);
    }
    // `select(c, t, !c)` reusing existing `f == !c` -> `or(!c, t)` (1 op).
    if let Some((_, inner)) = is_not_i1(m, repl, mutated, f)
        && inner == c
    {
        return BoolSelectCollapse::Bin(Bin::Or, f, t);
    }
    // `select(c, !f, f) -> xor(c, f)` (1 op, drops `!f` if single-use).
    if let Some((_, inner)) = is_not_i1(m, repl, mutated, t)
        && inner == f
    {
        return BoolSelectCollapse::Bin(Bin::Xor, c, f);
    }
    // `select(c, t, !t)` reusing existing `f == !t` -> `xor(c, !t)` (1 op).
    if let Some((_, inner)) = is_not_i1(m, repl, mutated, f)
        && inner == t
    {
        return BoolSelectCollapse::Bin(Bin::Xor, c, f);
    }
    // `select(!x, false, f) -> and(x, f)` and `select(!x, t, true) -> or(x, t)`
    if let Some((_, x)) = is_not_i1(m, repl, mutated, c) {
        if tk == Some(false) {
            return BoolSelectCollapse::Bin(Bin::And, x, f);
        }
        if fk == Some(true) {
            return BoolSelectCollapse::Bin(Bin::Or, x, t);
        }
    }
    BoolSelectCollapse::KeepSelect
}

/// Checks whether two commutative binary ops `(op, a1, b1)` and `(op, a2, b2)` share an operand,
/// returning `(shared, rem_t, rem_f)`.
#[inline]
fn match_shared_comm_operand(a1: V, b1: V, a2: V, b2: V) -> Option<(V, V, V)> {
    if a1 == a2 {
        Some((a1, b1, b2))
    } else if b1 == b2 {
        Some((b1, a1, a2))
    } else if a1 == b2 {
        Some((a1, b1, a2))
    } else if b1 == a2 {
        Some((b1, a1, b2))
    } else {
        None
    }
}

impl Module {
    /// Runs per-round Compiler 5.0 passes inside `Module::optimise`.
    pub(crate) fn c5_optimise_round(&mut self, passes: u32) -> bool {
        let mask = self.opt_c5_mask;
        if mask == 0 {
            return false;
        }
        let mut changed = false;
        if passes & opt::FOLD != 0 && mask & C5_BOOL_SELECT_SIMP != 0 {
            changed |= self.c5_simplify_bool_selects();
        }
        changed
    }

    // =========================================================================
    // PASS C5-2: Vendor-Neutral `select.i1` Algebraic Simplifier
    // =========================================================================

    /// Algebraically reduces `select.i1` chains using strictly non-expanding (`<= 1` op)
    /// constant/identity collapses, sound `And`/`Or`/`Not` condition-implication absorption,
    /// and common-arm factoring (`Or`/`Or`, `And`/`And`, `Xor`/`Xor`, `Or(x, a)` vs `x`,
    /// `And(x, a)` vs `x`, and same-condition nested `select.i1`).
    ///
    /// Strictly safe: never mutates operand instructions in-place, never inspects instructions
    /// already replaced or mutated earlier in the same scan, and never emits unsafe predicates.
    pub(crate) fn c5_simplify_bool_selects(&mut self) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let reached = self.reached();

        // Count uses across ALL blocks (same safety discipline as `canonicalize_bool_selects`).
        let mut uses = vec![0u32; n];
        let mut any_bool_sel = false;
        for (bi, blk) in self.blocks.iter().enumerate() {
            for &id in blk.phis.iter().chain(&blk.body) {
                if reached[bi]
                    && self.types[self.insts[id as usize].ty.0 as usize] == TypeDef::Int(1)
                    && matches!(self.insts[id as usize].op, Op::Select(..))
                {
                    any_bool_sel = true;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        uses[src as usize] = uses[src as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                uses[c as usize] = uses[c as usize].saturating_add(1);
            }
        }
        if !any_bool_sel {
            return false;
        }

        let i1_ty = self.int(1);
        let yes = self.bool(true);
        let no = self.bool(false);
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut mutated = vec![false; n];
        let mut insert_before: Vec<(usize, u32, u32)> = Vec::new();
        let mut changed = false;

        for bi in 0..self.blocks.len() {
            if !reached[bi] {
                continue;
            }
            let body = self.blocks[bi].body.clone();
            for id in body {
                if self.types[self.insts[id as usize].ty.0 as usize] != TypeDef::Int(1) {
                    continue;
                }
                let Op::Select(mut c, mut t, mut f) = self.insts[id as usize].op else {
                    continue;
                };

                // 0. Flip negated condition `select(!x, t, f) -> select(x, f, t)`.
                let mut flipped = false;
                if let Some((_, x)) = is_not_i1(self, &repl, &mutated, c) {
                    c = x;
                    std::mem::swap(&mut t, &mut f);
                    flipped = true;
                }

                // 1. Direct trivial / 1-op collapse before arm simplification.
                match try_collapse_bool_select(self, &repl, &mutated, c, t, f, yes) {
                    BoolSelectCollapse::Val(v) => {
                        repl[id as usize] = Some(v);
                        changed = true;
                        continue;
                    }
                    BoolSelectCollapse::Bin(bop, a, b) => {
                        self.insts[id as usize].op = Op::Bin(bop, a, b);
                        mutated[id as usize] = true;
                        changed = true;
                        continue;
                    }
                    BoolSelectCollapse::KeepSelect => {}
                }

                // 2. Sound condition-implication & nested absorption on `t` (under `c == true`)
                //    and `f` (under `c == false`).
                let mut t_facts = BoolFacts::default();
                collect_known_bools(self, &repl, &mutated, c, true, &mut t_facts, 4);
                let mut f_facts = BoolFacts::default();
                collect_known_bools(self, &repl, &mutated, c, false, &mut f_facts, 4);

                let nt = simplify_i1_arm_with_facts(
                    self,
                    &repl,
                    &mutated,
                    t_facts.as_slice(),
                    yes,
                    no,
                    t,
                );
                let nf = simplify_i1_arm_with_facts(
                    self,
                    &repl,
                    &mutated,
                    f_facts.as_slice(),
                    yes,
                    no,
                    f,
                );
                if nt != t || nf != f || flipped {
                    match try_collapse_bool_select(self, &repl, &mutated, c, nt, nf, yes) {
                        BoolSelectCollapse::Val(v) => {
                            repl[id as usize] = Some(v);
                            changed = true;
                            continue;
                        }
                        BoolSelectCollapse::Bin(bop, a, b) => {
                            self.insts[id as usize].op = Op::Bin(bop, a, b);
                            mutated[id as usize] = true;
                            changed = true;
                            continue;
                        }
                        BoolSelectCollapse::KeepSelect => {
                            self.insts[id as usize].op = Op::Select(c, nt, nf);
                            mutated[id as usize] = true;
                            changed = true;
                            continue;
                        }
                    }
                }

                // 3. Common-arm factoring for `Or`/`Or`, `And`/`And`, `Xor`/`Xor`:
                //    `sel(c, op(x, a), op(x, b)) == op(x, sel(c, a, b))`.
                if let (Some(tid), Some(fid)) = (
                    is_clean_inst(&repl, &mutated, t),
                    is_clean_inst(&repl, &mutated, f),
                ) && let (Op::Bin(op1, a1, b1), Op::Bin(op2, a2, b2)) = (
                    self.insts[tid as usize].op.clone(),
                    self.insts[fid as usize].op.clone(),
                ) && op1 == op2
                    && matches!(op1, Bin::Or | Bin::And | Bin::Xor)
                    && let Some((shared, rem_t, rem_f)) = match_shared_comm_operand(a1, b1, a2, b2)
                {
                    let st = simplify_i1_arm_with_facts(
                        self,
                        &repl,
                        &mutated,
                        t_facts.as_slice(),
                        yes,
                        no,
                        rem_t,
                    );
                    let sf = simplify_i1_arm_with_facts(
                        self,
                        &repl,
                        &mutated,
                        f_facts.as_slice(),
                        yes,
                        no,
                        rem_f,
                    );
                    match try_collapse_bool_select(self, &repl, &mutated, c, st, sf, yes) {
                        // 0 extra ops: valid for ANY use counts of `tid` and `fid`!
                        BoolSelectCollapse::Val(r) => {
                            self.insts[id as usize].op = Op::Bin(op1, shared, r);
                            mutated[id as usize] = true;
                            changed = true;
                            continue;
                        }
                        // 1 extra binary op: net <= 0 ops whenever either arm is single-use!
                        BoolSelectCollapse::Bin(ibop, u, w)
                            if uses[tid as usize] == 1 || uses[fid as usize] == 1 =>
                        {
                            let new_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(ibop, u, w),
                            });
                            insert_before.push((bi, id, new_id));
                            self.insts[id as usize].op = Op::Bin(op1, shared, V::Inst(new_id));
                            mutated[id as usize] = true;
                            changed = true;
                            continue;
                        }
                        // 1 select op: strictly saves 1 op when both arms are single-use!
                        BoolSelectCollapse::KeepSelect
                            if uses[tid as usize] == 1 && uses[fid as usize] == 1 =>
                        {
                            let sel_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Select(c, st, sf),
                            });
                            insert_before.push((bi, id, sel_id));
                            self.insts[id as usize].op = Op::Bin(op1, shared, V::Inst(sel_id));
                            mutated[id as usize] = true;
                            changed = true;
                            continue;
                        }
                        _ => {}
                    }
                }

                // 4. Asymmetric absorption/factoring: `sel(c, op(x, a), x)` and `sel(c, x, op(x, b))`.
                if let Some(tid) = is_clean_inst(&repl, &mutated, t)
                    && let Op::Bin(op1, a1, b1) = self.insts[tid as usize].op
                    && matches!(op1, Bin::Or | Bin::And)
                    && (a1 == f || b1 == f)
                {
                    let other = if a1 == f { b1 } else { a1 };
                    let so = simplify_i1_arm_with_facts(
                        self,
                        &repl,
                        &mutated,
                        t_facts.as_slice(),
                        yes,
                        no,
                        other,
                    );
                    if op1 == Bin::Or {
                        // `sel(c, Or(x, other), x) == Or(x, And(c, other))`
                        match bool_const(self, so) {
                            Some(false) => {
                                repl[id as usize] = Some(f);
                                changed = true;
                                continue;
                            }
                            Some(true) => {
                                self.insts[id as usize].op = Op::Bin(Bin::Or, f, c);
                                mutated[id as usize] = true;
                                changed = true;
                                continue;
                            }
                            None if uses[tid as usize] == 1 => {
                                let and_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Bin(Bin::And, c, so),
                                });
                                insert_before.push((bi, id, and_id));
                                self.insts[id as usize].op = Op::Bin(Bin::Or, f, V::Inst(and_id));
                                mutated[id as usize] = true;
                                changed = true;
                                continue;
                            }
                            None => {}
                        }
                    } else {
                        // `sel(c, And(x, other), x) == And(x, Or(!c, other))`
                        if bool_const(self, so) == Some(true) {
                            repl[id as usize] = Some(f);
                            changed = true;
                            continue;
                        }
                        if is_not_i1(self, &repl, &mutated, other).is_some_and(|(_, x)| x == c) {
                            // `other == !c` -> `And(x, !c)` (1 op, reuses existing `other`!).
                            self.insts[id as usize].op = Op::Bin(Bin::And, f, other);
                            mutated[id as usize] = true;
                            changed = true;
                            continue;
                        }
                    }
                }

                if let Some(fid) = is_clean_inst(&repl, &mutated, f)
                    && let Op::Bin(op2, a2, b2) = self.insts[fid as usize].op
                    && matches!(op2, Bin::Or | Bin::And)
                    && (a2 == t || b2 == t)
                {
                    let other = if a2 == t { b2 } else { a2 };
                    let so = simplify_i1_arm_with_facts(
                        self,
                        &repl,
                        &mutated,
                        f_facts.as_slice(),
                        yes,
                        no,
                        other,
                    );
                    if op2 == Bin::And {
                        // `sel(c, x, And(x, other)) == And(x, Or(c, other))`
                        match bool_const(self, so) {
                            Some(true) => {
                                repl[id as usize] = Some(t);
                                changed = true;
                                continue;
                            }
                            Some(false) => {
                                self.insts[id as usize].op = Op::Bin(Bin::And, t, c);
                                mutated[id as usize] = true;
                                changed = true;
                                continue;
                            }
                            None if uses[fid as usize] == 1 => {
                                let or_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Bin(Bin::Or, c, so),
                                });
                                insert_before.push((bi, id, or_id));
                                self.insts[id as usize].op = Op::Bin(Bin::And, t, V::Inst(or_id));
                                mutated[id as usize] = true;
                                changed = true;
                                continue;
                            }
                            None => {}
                        }
                    } else {
                        // `sel(c, x, Or(x, other)) == Or(x, And(!c, other))`
                        if bool_const(self, so) == Some(false) {
                            repl[id as usize] = Some(t);
                            changed = true;
                            continue;
                        }
                        if is_not_i1(self, &repl, &mutated, other).is_some_and(|(_, x)| x == c) {
                            // `other == !c` -> `Or(x, !c)` (1 op, reuses existing `other`!).
                            self.insts[id as usize].op = Op::Bin(Bin::Or, t, other);
                            mutated[id as usize] = true;
                            changed = true;
                            continue;
                        }
                    }
                }

                // 5. Same-inner-condition select factoring (both arms 1-use, saves >= 1 op):
                //    `sel(c1, sel(c2, a, b), sel(c2, a, d)) -> sel(c2, a, sel(c1, b, d))`
                //    `sel(c1, sel(c2, a, b), sel(c2, d, b)) -> sel(c2, sel(c1, a, d), b)`
                if let (Some(tid), Some(fid)) = (
                    is_clean_inst(&repl, &mutated, t),
                    is_clean_inst(&repl, &mutated, f),
                ) && uses[tid as usize] == 1
                    && uses[fid as usize] == 1
                    && let (Op::Select(c2a, ta, fa), Op::Select(c2b, tb, fb)) = (
                        self.insts[tid as usize].op.clone(),
                        self.insts[fid as usize].op.clone(),
                    )
                    && c2a == c2b
                {
                    if ta == tb {
                        let inner_v =
                            match try_collapse_bool_select(self, &repl, &mutated, c, fa, fb, yes) {
                                BoolSelectCollapse::Val(v) => v,
                                BoolSelectCollapse::Bin(bop, u, w) => {
                                    let nid = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty: i1_ty,
                                        op: Op::Bin(bop, u, w),
                                    });
                                    insert_before.push((bi, id, nid));
                                    V::Inst(nid)
                                }
                                BoolSelectCollapse::KeepSelect => {
                                    let nid = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty: i1_ty,
                                        op: Op::Select(c, fa, fb),
                                    });
                                    insert_before.push((bi, id, nid));
                                    V::Inst(nid)
                                }
                            };
                        self.insts[id as usize].op = Op::Select(c2a, ta, inner_v);
                        mutated[id as usize] = true;
                        changed = true;
                        continue;
                    }
                    if fa == fb {
                        let inner_v =
                            match try_collapse_bool_select(self, &repl, &mutated, c, ta, tb, yes) {
                                BoolSelectCollapse::Val(v) => v,
                                BoolSelectCollapse::Bin(bop, u, w) => {
                                    let nid = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty: i1_ty,
                                        op: Op::Bin(bop, u, w),
                                    });
                                    insert_before.push((bi, id, nid));
                                    V::Inst(nid)
                                }
                                BoolSelectCollapse::KeepSelect => {
                                    let nid = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty: i1_ty,
                                        op: Op::Select(c, ta, tb),
                                    });
                                    insert_before.push((bi, id, nid));
                                    V::Inst(nid)
                                }
                            };
                        self.insts[id as usize].op = Op::Select(c2a, inner_v, fa);
                        mutated[id as usize] = true;
                        changed = true;
                    }
                }
            }
        }

        if !insert_before.is_empty() {
            let mut by_block: super::FastMap<usize, Vec<(u32, u32)>> = super::FastMap::default();
            for (bi, anchor, new_id) in insert_before {
                by_block.entry(bi).or_default().push((anchor, new_id));
            }
            for (bi, items) in by_block {
                let old_body = std::mem::take(&mut self.blocks[bi].body);
                let mut new_body = Vec::with_capacity(old_body.len() + items.len());
                for inst_id in old_body {
                    for &(anchor, new_id) in &items {
                        if anchor == inst_id {
                            new_body.push(new_id);
                        }
                    }
                    new_body.push(inst_id);
                }
                self.blocks[bi].body = new_body;
            }
        }
        if repl.iter().any(Option::is_some) {
            repl.resize(self.insts.len(), None);
            self.apply_replacements(&repl);
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Cast, pred};
    use crate::emit::container::SigElement;
    use crate::emit::shader::Shader;
    use crate::emit::validator::Validator;
    use crate::emit::{
        C4_ALL, C4_CFG_ICACHE, C4_GVN_LICM, C5_ALL, C5_BOOL_SELECT_SIMP, C5_CLASS_CONE_V2,
        C5_POST_C41_CLEANUP, C5_SCALAR_CBV_LICM, C41_CLASS_CONE, with_c5_opt,
    };

    fn validate_dxil(mut dxil: Vec<u8>) {
        if let Some(path) = Validator::default_path()
            && let Ok(mut v) = Validator::load(Some(&path))
        {
            v.validate(&mut dxil).expect("dxil.dll validation failed");
        }
    }

    fn emit_legacy_mul(m: &mut Module, b: usize, x: V, y: V) -> V {
        let zero = m.f32(0);
        let mul = m.bin(b, Bin::Mul, x, y);
        let zx = m.cmp(b, pred::OEQ, x, zero);
        let zy = m.cmp(b, pred::OEQ, y, zero);
        let z = m.bin(b, Bin::Or, zx, zy);
        m.select(b, z, zero, mul)
    }

    fn count_legacy_muls(m: &Module) -> usize {
        let mut count = 0usize;
        for blk in &m.blocks {
            for &id in &blk.body {
                if let Op::Select(V::Inst(cid), t, V::Inst(mid)) = m.insts[id as usize].op
                    && m.float_k(t) == Some(0.0)
                    && matches!(m.insts[mid as usize].op, Op::Bin(Bin::Mul, _, _))
                    && matches!(
                        m.insts[cid as usize].op,
                        Op::Bin(Bin::Or, _, _) | Op::Cmp(pred::OEQ, _, _)
                    )
                {
                    count += 1;
                }
            }
        }
        count
    }

    #[test]
    fn c5_class_cone_v2_strips_storage_transparent_bitcast_and_protects_transitive_poles() {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        sh.m.opt_c41_mask = C41_CLASS_CONE;
        sh.m.opt_c5_mask = C5_CLASS_CONE_V2;
        sh.m.opt_c4_mask = 0;
        sh.m.opt_p24_mask = 0;

        let b0 = sh.entry;
        let srv = sh.root_srv_handle(0);
        let uav = sh.root_uav_handle(1);
        let c0 = sh.m.i32(0);
        let c4 = sh.m.i32(4);
        let c16 = sh.m.i32(16);
        let c32 = sh.m.i32(32);
        let c48 = sh.m.i32(48);
        let m15 = sh.m.i8(15);
        let m1 = sh.m.i8(1);
        let undef = sh.m.undef(sh.t.i32);
        let one_f = sh.m.f32(1.0f32.to_bits());

        let ld = sh.op(
            b0,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            139,
            &[srv, c0, undef, m15, c4],
        );
        let a = sh.m.extract(b0, ld, 0);
        let b = sh.m.extract(b0, ld, 1);
        let c = sh.m.extract(b0, ld, 2);

        // 1. Storage-transparent bitcast `f32 -> i32 -> rawBufferStore.i32 payload`: MUST strip!
        let stored_mul = emit_legacy_mul(&mut sh.m, b0, a, b);
        let stored_bits = sh.m.cast(b0, Cast::Bitcast, stored_mul, sh.t.i32);
        let void_ty = sh.t.void;
        sh.op(
            b0,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void_ty,
            140,
            &[uav, c0, undef, stored_bits, undef, undef, undef, m1, c4],
        );

        // 2. Bit-inspected bitcast (`And` mask before store): MUST stay protected!
        let inspected_mul = emit_legacy_mul(&mut sh.m, b0, b, c);
        let inspected_bits = sh.m.cast(b0, Cast::Bitcast, inspected_mul, sh.t.i32);
        let k_mask = sh.m.i32(0x7FFF_FFFF);
        let masked = sh.m.bin(b0, Bin::And, inspected_bits, k_mask);
        sh.op(
            b0,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void_ty,
            140,
            &[uav, c16, undef, masked, undef, undef, undef, m1, c4],
        );

        // 3. Transitive 2-hop pole (`rcp = 1/c` -> `rcp + 1.0` -> `legacy_mul`): MUST stay protected!
        let rcp = sh.m.bin(b0, Bin::SDiv, one_f, c);
        let rcp_plus = sh.m.bin(b0, Bin::Add, rcp, one_f);
        let trans_pole_mul = emit_legacy_mul(&mut sh.m, b0, a, rcp_plus);
        let trans_pole_bits = sh.m.cast(b0, Cast::Bitcast, trans_pole_mul, sh.t.i32);
        sh.op(
            b0,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void_ty,
            140,
            &[
                uav,
                c32,
                undef,
                trans_pole_bits,
                undef,
                undef,
                undef,
                m1,
                c4,
            ],
        );

        // 4. Pole clamped by `Saturate(7)` barrier -> `legacy_mul` -> rawBufferStore: MUST strip!
        let sat_rcp = sh.op(b0, "unary.f32", Attr::ReadNone, sh.t.f32, 7, &[rcp]);
        let sat_mul = emit_legacy_mul(&mut sh.m, b0, a, sat_rcp);
        let sat_bits = sh.m.cast(b0, Cast::Bitcast, sat_mul, sh.t.i32);
        sh.op(
            b0,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void_ty,
            140,
            &[uav, c48, undef, sat_bits, undef, undef, undef, m1, c4],
        );
        sh.m.terminate(b0, Term::Ret);

        assert!(sh.m.c41_class_cone_legacy_mul());
        sh.m.optimise(opt::DEAD);
        assert_eq!(
            count_legacy_muls(&sh.m),
            2,
            "storage-transparent and saturated legacy_muls must strip while bit-inspected and 2-hop pole guards survive"
        );
        let dxil = with_c5_opt(C5_CLASS_CONE_V2, || sh.finish());
        validate_dxil(dxil);
    }

    #[test]
    fn c5_bool_select_simp_reduces_nested_and_common_arm_patterns() {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        sh.m.opt_c5_mask = C5_BOOL_SELECT_SIMP;
        sh.m.opt_c4_mask = 0;
        sh.m.opt_c41_mask = 0;
        sh.m.opt_p24_mask = 0;

        let b0 = sh.entry;
        let srv = sh.root_srv_handle(0);
        let uav = sh.root_uav_handle(1);
        let res_i32 = sh.m.named_struct("dx.types.ResRet.i32", vec![sh.t.i32; 5]);
        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let c4 = sh.m.i32(4);
        let m15 = sh.m.i8(15);
        let m1 = sh.m.i8(1);
        let undef = sh.m.undef(sh.t.i32);
        let yes = sh.m.bool(true);
        let no = sh.m.bool(false);

        let ld = sh.op(
            b0,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            res_i32,
            139,
            &[srv, c0, undef, m15, c4],
        );
        let r0 = sh.m.extract(b0, ld, 0);
        let r1 = sh.m.extract(b0, ld, 1);
        let r2 = sh.m.extract(b0, ld, 2);
        let r3 = sh.m.extract(b0, ld, 3);

        let p0 = sh.m.cmp(b0, pred::EQ, r0, c0);
        let p1 = sh.m.cmp(b0, pred::EQ, r1, c0);
        let p2 = sh.m.cmp(b0, pred::EQ, r2, c0);
        let p3 = sh.m.cmp(b0, pred::EQ, r3, c0);

        // 1. `sel(p0, or(p0, p1), p2)` -> `or(p0, p2)`
        let or01 = sh.m.bin(b0, Bin::Or, p0, p1);
        let s1 = sh.m.select(b0, p0, or01, p2);

        // 2. `sel(And(p0, p1), sel(p0, p2, p3), false)` -> `and(And(p0, p1), p2)`
        let c_and = sh.m.bin(b0, Bin::And, p0, p1);
        let inner = sh.m.select(b0, p0, p2, p3);
        let s2 = sh.m.select(b0, c_and, inner, no);

        // 3. `sel(p0, or(p3, p0), or(p3, false))` (common-arm `or/or`!) -> `or(p3, p0)`
        let or_t = sh.m.bin(b0, Bin::Or, p3, p0);
        let or_f = sh.m.bin(b0, Bin::Or, p3, no);
        let s3 = sh.m.select(b0, p0, or_t, or_f);

        // 4. `sel(p1, !p2, p2)` -> `xor(p1, p2)`
        let not_p2 = sh.m.bin(b0, Bin::Xor, p2, yes);
        let s4 = sh.m.select(b0, p1, not_p2, p2);

        let comb1 = sh.m.bin(b0, Bin::Or, s1, s2);
        let comb2 = sh.m.bin(b0, Bin::And, s3, s4);
        let fin = sh.m.bin(b0, Bin::Xor, comb1, comb2);
        let out_i32 = sh.m.select(b0, fin, c1, c0);
        let void_ty = sh.t.void;
        sh.op(
            b0,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void_ty,
            140,
            &[uav, c0, undef, out_i32, undef, undef, undef, m1, c4],
        );
        sh.m.terminate(b0, Term::Ret);

        sh.m.optimise(opt::MODULE);

        let remaining_i1_selects = sh.m.blocks[0]
            .body
            .iter()
            .filter(|&&id| {
                sh.m.types[sh.m.insts[id as usize].ty.0 as usize] == TypeDef::Int(1)
                    && matches!(sh.m.insts[id as usize].op, Op::Select(..))
            })
            .count();
        assert_eq!(
            remaining_i1_selects, 0,
            "all four test select.i1 chains must collapse to pure boolean ops"
        );
        let dxil = with_c5_opt(C5_BOOL_SELECT_SIMP, || sh.finish());
        validate_dxil(dxil);
    }

    #[test]
    fn c5_post_c41_cleanup_fuses_newly_exposed_pow2_fmad() {
        let build = |c5_mask: u32| {
            let mut sh = Shader::new(true);
            sh.m.fast_math = 0x18; // nsz | arcp
            sh.m.opt_c4_mask = C4_CFG_ICACHE;
            sh.m.opt_c41_mask = C41_CLASS_CONE;
            sh.m.opt_c5_mask = c5_mask;
            sh.m.opt_c6_mask = 0;
            sh.m.opt_c61_mask = 0;
            sh.m.opt_driver_guards = 0;
            sh.m.opt_tuning_mask = 0;
            sh.m.opt_corrections_mask = 0;
            sh.m.opt_p24_mask = 0;
            sh.outputs = vec![SigElement {
                name: "SV_Target".into(),
                index: 0,
                kind: 16,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0x1,
                half: false,
            }];
            let b0 = sh.entry;
            let srv = sh.root_srv_handle(0);
            let c0 = sh.m.i32(0);
            let c4 = sh.m.i32(4);
            let m15 = sh.m.i8(15);
            let undef = sh.m.undef(sh.t.i32);
            let two_f = sh.m.f32(2.0f32.to_bits());
            let ld = sh.op(
                b0,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                139,
                &[srv, c0, undef, m15, c4],
            );
            let a = sh.m.extract(b0, ld, 0);
            let b = sh.m.extract(b0, ld, 1);
            let c = sh.m.extract(b0, ld, 2);
            let d = sh.m.extract(b0, ld, 3);
            let cond = sh.m.cmp(b0, pred::OGT, d, c);
            // Two-sided dynamic `legacy_mul(a, b)` survives the main round (unknown finiteness).
            // `select(cond, fmul(lm, 2.0), fmul(fmul(a, b), 2.0)) + c` cannot fuse until
            // `C41_CLASS_CONE` strips `lm` -> `fmul(a, b)`, `merge` collapses the select, and
            // `C5_POST_C41_CLEANUP` runs `c4_optimise_round` to fuse `FMad(fmul(a, b), 2.0, c)`.
            let lmul = emit_legacy_mul(&mut sh.m, b0, a, b);
            let plain_mul = sh.m.bin(b0, Bin::Mul, a, b);
            let m1 = sh.m.bin(b0, Bin::Mul, lmul, two_f);
            let m2 = sh.m.bin(b0, Bin::Mul, plain_mul, two_f);
            let sel = sh.m.select(b0, cond, m1, m2);
            let sum = sh.m.bin(b0, Bin::Add, sel, c);
            let void_ty = sh.t.void;
            let col0 = sh.m.i8(0);
            sh.op(
                b0,
                "storeOutput.f32",
                Attr::NoUnwind,
                void_ty,
                5,
                &[c0, c0, col0, sum],
            );
            sh.m.terminate(b0, Term::Ret);
            sh.m.optimise(opt::MODULE);
            let fmads = sh.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(
                        &sh.m.insts[id as usize].op,
                        Op::Call(fid, args)
                            if sh.m.funcs[*fid as usize].name == "dx.op.tertiary.f32"
                                && args.first().and_then(|&v| sh.m.int_k(v)) == Some((32, 46))
                    )
                })
                .count();
            let dxil = with_c5_opt(c5_mask, || sh.finish());
            validate_dxil(dxil);
            fmads
        };

        assert_eq!(
            build(0),
            0,
            "without C5_POST_C41_CLEANUP, post-C41 exposed mul+add stays unfused"
        );
        assert_eq!(
            build(C5_POST_C41_CLEANUP),
            1,
            "C5_POST_C41_CLEANUP must fuse newly exposed 0-ULP pow2 FMad"
        );
    }

    #[test]
    fn c5_scalar_cbv_licm_hoists_single_lane_cbv_in_large_phi_loop_but_keeps_wide_cbv_in_loop() {
        let run = |c5_mask: u32| -> (usize, usize) {
            let mut sh = Shader::new(false);
            sh.threads = Some([64, 1, 1]);
            sh.m.opt_c4_mask = C4_GVN_LICM;
            sh.m.opt_c41_mask = 0;
            sh.m.opt_c5_mask = c5_mask;
            sh.m.opt_p24_mask = 0;

            let b_pre = sh.entry;
            let b_hdr = sh.m.new_block();
            let b_exit = sh.m.new_block();
            let cbv = sh.root_cbv_handle(0);
            let uav = sh.root_uav_handle(1);
            let c0 = sh.m.i32(0);
            let c1 = sh.m.i32(1);
            let c2 = sh.m.i32(2);
            let c4 = sh.m.i32(4);
            let c10 = sh.m.i32(10);
            let m1 = sh.m.i8(1);
            let undef = sh.m.undef(sh.t.i32);
            sh.m.terminate(b_pre, Term::Br(b_hdr));

            // Create 20 loop-header Phis (> MAX_C4_LOOP_PHIS_FOR_CBUF_LICM=16, <= 48)
            // so C4 LICM skips CBVs while C5_SCALAR_CBV_LICM hoists ONLY the scalar/pair CBV.
            let mut phis = Vec::with_capacity(20);
            for _ in 0..20 {
                phis.push(sh.m.phi(b_hdr, sh.t.i32));
            }
            let iv = phis[0];

            // Scalar (1-lane) loop-invariant CBV at row 1 -> MUST hoist under C5_SCALAR_CBV_LICM!
            let cb_scalar = sh.op(
                b_hdr,
                "cbufferLoadLegacy.i32",
                Attr::ReadOnly,
                sh.t.cbuf_ret,
                59,
                &[cbv, c1],
            );
            let s0 = sh.m.extract(b_hdr, cb_scalar, 0);

            // Wide (4-lane) loop-invariant CBV at row 2 -> MUST stay in loop to protect VGPRs!
            let cb_wide = sh.op(
                b_hdr,
                "cbufferLoadLegacy.i32",
                Attr::ReadOnly,
                sh.t.cbuf_ret,
                59,
                &[cbv, c2],
            );
            let w0 = sh.m.extract(b_hdr, cb_wide, 0);
            let w1 = sh.m.extract(b_hdr, cb_wide, 1);
            let w2 = sh.m.extract(b_hdr, cb_wide, 2);
            let w3 = sh.m.extract(b_hdr, cb_wide, 3);
            let w01 = sh.m.bin(b_hdr, Bin::Add, w0, w1);
            let w23 = sh.m.bin(b_hdr, Bin::Add, w2, w3);
            let wsum = sh.m.bin(b_hdr, Bin::Add, w01, w23);

            let iv_next = sh.m.bin(b_hdr, Bin::Add, iv, c1);
            sh.m.set_phi(iv, vec![(c0, b_pre), (iv_next, b_hdr)]);
            let mut acc_out = iv_next;
            for (i, &p) in phis.iter().enumerate().skip(1) {
                let delta = if i == 1 {
                    s0
                } else if i == 2 {
                    wsum
                } else {
                    c1
                };
                let next_p = sh.m.bin(b_hdr, Bin::Add, p, delta);
                sh.m.set_phi(p, vec![(c0, b_pre), (next_p, b_hdr)]);
                acc_out = sh.m.bin(b_hdr, Bin::Xor, acc_out, next_p);
            }
            let cond = sh.m.cmp(b_hdr, pred::IULT, iv_next, c10);
            sh.m.terminate(b_hdr, Term::CondBr(cond, b_hdr, b_exit));

            let void_ty = sh.t.void;
            sh.op(
                b_exit,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void_ty,
                140,
                &[uav, c0, undef, acc_out, undef, undef, undef, m1, c4],
            );
            sh.m.terminate(b_exit, Term::Ret);

            sh.m.optimise(opt::MODULE);
            let count_cbuf_in = |blk_idx: usize| -> usize {
                sh.m.blocks[blk_idx]
                    .body
                    .iter()
                    .filter(|&&id| {
                        matches!(
                            &sh.m.insts[id as usize].op,
                            Op::Call(fid, _)
                                if sh.m.funcs[*fid as usize]
                                    .name
                                    .starts_with("dx.op.cbufferLoadLegacy.")
                        )
                    })
                    .count()
            };
            let in_pre = count_cbuf_in(b_pre);
            let in_hdr = count_cbuf_in(b_hdr);
            let dxil = with_c5_opt(c5_mask, || sh.finish());
            validate_dxil(dxil);
            (in_pre, in_hdr)
        };

        assert_eq!(
            run(0),
            (0, 2),
            "baseline C4 must keep both CBVs inside 20-Phi loop"
        );
        assert_eq!(
            run(C5_SCALAR_CBV_LICM),
            (1, 1),
            "C5_SCALAR_CBV_LICM must hoist ONLY the 1-lane CBV into preheader and keep the 4-lane CBV in loop"
        );
    }

    #[test]
    fn c5_all_lowering_and_optimization_is_bit_deterministic() {
        let make = || {
            let mut sh = Shader::new(false);
            sh.threads = Some([64, 1, 1]);
            sh.m.fast_math = 0x18;
            sh.m.opt_c4_mask = C4_ALL;
            sh.m.opt_c41_mask = C41_CLASS_CONE;
            sh.m.opt_c5_mask = C5_ALL;
            let b0 = sh.entry;
            let srv = sh.root_srv_handle(0);
            let uav = sh.root_uav_handle(1);
            let c0 = sh.m.i32(0);
            let c4 = sh.m.i32(4);
            let m15 = sh.m.i8(15);
            let m1 = sh.m.i8(1);
            let undef = sh.m.undef(sh.t.i32);
            let two_f = sh.m.f32(2.0f32.to_bits());
            let ld = sh.op(
                b0,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                139,
                &[srv, c0, undef, m15, c4],
            );
            let a = sh.m.extract(b0, ld, 0);
            let b = sh.m.extract(b0, ld, 1);
            let lm = emit_legacy_mul(&mut sh.m, b0, a, two_f);
            let sum = sh.m.bin(b0, Bin::Add, lm, b);
            let bits = sh.m.cast(b0, Cast::Bitcast, sum, sh.t.i32);
            let void_ty = sh.t.void;
            sh.op(
                b0,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void_ty,
                140,
                &[uav, c0, undef, bits, undef, undef, undef, m1, c4],
            );
            sh.m.terminate(b0, Term::Ret);
            with_c5_opt(C5_ALL, || sh.finish())
        };
        let a = make();
        let b = make();
        assert_eq!(
            a, b,
            "Compiler 5.0 DXIL emission must be 100% bit-identical"
        );
        validate_dxil(a);
    }
}
