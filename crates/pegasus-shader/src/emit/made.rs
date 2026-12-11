//! Shadow scalar-derived VGPR analysis for Wave32 `v_readfirstlane_b32` elision.
//!
//! GFX10 lacks a scalar floating-point unit, so console shaders routinely copy
//! wave-uniform SGPRs into VGPRs, evaluate float math across active EXEC lanes,
//! and extract the identical result back with `v_readfirstlane_b32`. Under
//! Wave64-as-2xWave32 execution, generic `v_readfirstlane_b32` lowering demands
//! cross-half LDS synchronization barriers.
//!
//! [`find`] proves via a greatest fixed point which VGPR values and `v_cmp_*`
//! masks depend purely on non-mask scalars (and wave-uniform control flow), so
//! every host thread can maintain an unguarded shadow copy (`Lower::free`) and
//! satisfy qualifying `v_readfirstlane_b32` instructions locally with zero
//! barriers.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{self, EXEC, Inst, Program, Reg, Value};
use crate::structure::{Atom, Bool, LaneExit};
use crate::structure::{Meets, Structured};

const MAX_UNWRAP_DEPTH: usize = 6;
const MAX_SOLVER_BUDGET: usize = 256;

type ValueSet = HashSet<Value>;
type SiteSet = HashSet<(usize, usize)>;

/// Analysis output naming scalar-reproducible VGPR values, compares, and reads.
#[derive(Debug, Default)]
pub(in crate::emit) struct Made {
    /// VGPR SSA values requiring an unguarded shadow copy alongside the register.
    pub needed: ValueSet,
    /// `(block, inst)` vector compares consumed by shadow-tracked `v_cndmask_b32`.
    pub compares: SiteSet,
    /// `(block, inst)` `v_readfirstlane_b32` sites satisfied directly from shadow state.
    pub reads: SiteSet,
}

/// Lane predicate under which a thread's register equals the scalar-derived value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValidityScope {
    Unconditional,
    Guarded(Bool),
}

/// Classification of VALU instructions eligible for shadow scalar evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValuRole {
    /// Lane-independent 32-bit VGPR producer.
    Compute(Value),
    /// `v_cmp_*` producing a scalar lane mask (tracked by low dword).
    Compare { mask: Value },
    /// `v_cndmask_b32` writing `dst` conditioned on scalar mask `mask`.
    Select { dst: Value, mask: Value },
}

fn classify_valu(inst: &Inst) -> Option<ValuRole> {
    let Fields::Valu(ref valu) = inst.fields else {
        return None;
    };
    if valu.dpp.is_some() || valu.sdwa.is_some() {
        return None;
    }
    let reads_exec_as_num = valu.src.iter().any(|op| {
        matches!(*op, Operand::Scalar { code, .. } if code == EXEC || code == EXEC + 1)
            || *op == Operand::Const(252)
    });
    if reads_exec_as_num {
        return None;
    }

    let mnemonic = inst.name();
    if mnemonic.starts_with("v_cmp_") {
        let Some(Operand::Scalar { code, .. }) = valu.dst else {
            return None;
        };
        return inst
            .write(Reg::S(code))
            .map(|mask| ValuRole::Compare { mask });
    }

    let disqualified = mnemonic.starts_with("v_cmp")
        || mnemonic.starts_with("v_mbcnt")
        || mnemonic.contains("lane")
        || mnemonic.contains("_co_")
        || mnemonic.contains("_ci_")
        || !matches!(valu.dst, Some(Operand::Vector { .. }));
    if disqualified || partial(mnemonic) {
        return None;
    }

    let &[(Reg::V(_), dst_val)] = inst.writes.as_slice() else {
        return None;
    };

    if mnemonic == "v_cndmask_b32" {
        let Some(&Operand::Scalar { code, .. }) = valu.src.get(2) else {
            return None;
        };
        let mask_val = inst.read(Reg::S(code))?;
        return Some(ValuRole::Select {
            dst: dst_val,
            mask: mask_val,
        });
    }
    Some(ValuRole::Compute(dst_val))
}

/// Returns `true` if `mnemonic` writes only a 16-bit or 8-bit sub-register,
/// preserving unmodified upper bits from the destination VGPR.
pub(in crate::emit) fn partial(mnemonic: &str) -> bool {
    if mnemonic.starts_with("v_pk_") || mnemonic.starts_with("v_cvt_pk") {
        return false;
    }
    if mnemonic.contains("mixlo") || mnemonic.contains("mixhi") {
        return true;
    }
    mnemonic
        .split('_')
        .find(|tok| {
            let bytes = tok.as_bytes();
            bytes.len() > 1
                && matches!(bytes[0], b'f' | b'i' | b'u' | b'b')
                && bytes[1..].iter().all(u8::is_ascii_digit)
        })
        .is_some_and(|tok| tok.ends_with("16") || tok.ends_with('8'))
}

/// Returns operand register reads plus the implicit destination accumulator
/// register for MAC / dot-accumulate VALU instructions.
pub(in crate::emit) fn operands(program: &Program, inst: &Inst) -> Vec<Reg> {
    let mut out_regs = ir::operand_reads(program, inst);
    let mnemonic = inst.name();
    let is_accum =
        mnemonic.contains("mac_") || (mnemonic.starts_with("v_dot") && mnemonic.contains("c_"));
    if is_accum
        && let Fields::Valu(ref valu) = inst.fields
        && let Some(Operand::Vector { reg: dst_reg, .. }) = valu.dst
    {
        out_regs.push(Reg::V(dst_reg));
    }
    out_regs
}

fn cndmask_scalar_code(inst: &Inst) -> Option<u8> {
    if inst.name() != "v_cndmask_b32" {
        return None;
    }
    let Fields::Valu(ref valu) = inst.fields else {
        return None;
    };
    match valu.src.get(2) {
        Some(&Operand::Scalar { code: mask_reg, .. }) => Some(mask_reg),
        _ => None,
    }
}

/// Dominator tree helper over IR blocks.
struct DomTree {
    rpo: Vec<usize>,
    idom: Vec<usize>,
}

impl DomTree {
    fn build(program: &Program) -> Self {
        let rpo = ir::reverse_postorder(&program.blocks);
        let mut rpo_rank = vec![usize::MAX; program.blocks.len()];
        for (pos, &blk) in rpo.iter().enumerate() {
            rpo_rank[blk] = pos;
        }
        let idom = ir::idoms(&program.blocks, &rpo, &rpo_rank);
        Self { rpo, idom }
    }

    fn dominates(&self, anc: usize, mut cur: usize) -> bool {
        loop {
            if anc == cur {
                return true;
            }
            let parent = self.idom.get(cur).copied().unwrap_or(usize::MAX);
            if parent == cur || parent == usize::MAX {
                return false;
            }
            cur = parent;
        }
    }
}

/// Unwrapped incoming mask sources for a joined EXEC/lane-mask phi.
struct UnwrappedPhi {
    head_blk: usize,
    incoming_edges: Vec<(Bool, usize)>,
    cyclic_handoff: bool,
}

/// Memoized boolean entailment solver with phi-mask case splitting.
struct EntailmentCtx<'a> {
    prog: &'a Program,
    st: &'a Structured,
    dom: &'a DomTree,
    defs: &'a HashMap<Value, (usize, Option<usize>)>,
    meets_cache: RefCell<Meets>,
    query_cache: RefCell<HashMap<(Vec<(Bool, bool)>, usize, Bool), bool>>,
}

impl<'a> EntailmentCtx<'a> {
    fn new(
        prog: &'a Program,
        st: &'a Structured,
        dom: &'a DomTree,
        defs: &'a HashMap<Value, (usize, Option<usize>)>,
    ) -> EntailmentCtx<'a> {
        Self {
            prog,
            st,
            dom,
            defs,
            meets_cache: RefCell::new(Meets::default()),
            query_cache: RefCell::new(HashMap::new()),
        }
    }

    fn bare_phi_mask(&self, expr: Bool) -> Option<(Value, usize)> {
        let (Atom::Phi(phi_val), Bool::FALSE, Bool::TRUE) = self.st.bools.node(expr)? else {
            return None;
        };
        if self.st.masks.get(&phi_val) != Some(&expr) {
            return None;
        }
        match self.defs.get(&phi_val) {
            Some(&(blk, None)) => Some((phi_val, blk)),
            _ => None,
        }
    }

    fn unwrap_phi(&self, root_phi: Value) -> Option<UnwrappedPhi> {
        let root_expr = *self.st.masks.get(&root_phi)?;
        let (_, head_blk) = self.bare_phi_mask(root_expr)?;

        let mut seen = vec![root_phi];
        let mut stack = vec![root_phi];
        let mut incoming_edges = Vec::new();
        let mut cyclic_handoff = false;

        while let Some(cur_phi) = stack.pop() {
            let edge_masks = self.st.phi_masks.get(&cur_phi)?;
            let &(cur_blk, _) = self.defs.get(&cur_phi)?;
            let preds = &self.prog.blocks[cur_blk].preds;
            if edge_masks.len() != preds.len() {
                return None;
            }
            for (&edge_expr, &pred_blk) in edge_masks.iter().zip(preds) {
                if let Some((next_phi, next_blk)) = self.bare_phi_mask(edge_expr)
                    && self.st.phi_masks.contains_key(&next_phi)
                    && self.dom.dominates(head_blk, next_blk)
                    && self.dom.dominates(next_blk, pred_blk)
                {
                    cyclic_handoff = true;
                    if !seen.contains(&next_phi) {
                        seen.push(next_phi);
                        stack.push(next_phi);
                    }
                } else {
                    incoming_edges.push((edge_expr, pred_blk));
                }
            }
        }

        if incoming_edges.is_empty() {
            None
        } else {
            Some(UnwrappedPhi {
                head_blk,
                incoming_edges,
                cyclic_handoff,
            })
        }
    }

    fn is_clobbered_under(&self, expr: Bool, barrier_blks: &[usize]) -> bool {
        self.st.bools.support(expr).iter().any(|atom| {
            atom.values().any(|val| {
                self.defs.get(&val).is_some_and(|&(def_blk, _)| {
                    barrier_blks
                        .iter()
                        .any(|&hb| self.dom.dominates(hb, def_blk))
                })
            })
        })
    }

    fn is_settled_before(&self, expr: Bool, block_id: usize) -> bool {
        self.st.bools.support(expr).iter().all(|atom| {
            atom.values().all(|val| {
                self.defs.get(&val).is_none_or(|&(def_blk, _)| {
                    def_blk != block_id && self.dom.dominates(def_blk, block_id)
                })
            })
        })
    }

    fn entails(&self, assumptions: &[(Bool, bool)], at_blk: usize, goal: Bool) -> bool {
        let cache_key = (assumptions.to_vec(), at_blk, goal);
        if let Some(&known) = self.query_cache.borrow().get(&cache_key) {
            return known;
        }
        let mut budget = MAX_SOLVER_BUDGET;
        let result = self.entails_rec(
            assumptions,
            at_blk,
            &[],
            goal,
            MAX_UNWRAP_DEPTH,
            &mut budget,
        );
        self.query_cache.borrow_mut().insert(cache_key, result);
        result
    }

    fn entails_rec(
        &self,
        assumptions: &[(Bool, bool)],
        at_blk: usize,
        barriers: &[usize],
        goal: Bool,
        depth: usize,
        budget: &mut usize,
    ) -> bool {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;

        let mut negated = Vec::with_capacity(assumptions.len() + 1);
        negated.extend_from_slice(assumptions);
        negated.push((goal, false));
        if !self
            .st
            .bools
            .meet_seen(&negated, &mut self.meets_cache.borrow_mut())
        {
            return true;
        }
        if depth == 0 {
            return false;
        }

        // Case 1: expand a phi-mask goal into its incoming edges.
        if let Some((goal_phi, _)) = self.bare_phi_mask(goal)
            && let Some(unwrapped) = self.unwrap_phi(goal_phi)
            && self.dom.dominates(unwrapped.head_blk, at_blk)
        {
            let mut next_barriers = barriers.to_vec();
            next_barriers.push(unwrapped.head_blk);
            let all_edges_hold = unwrapped.incoming_edges.iter().all(|&(edge_expr, _)| {
                !self.is_clobbered_under(edge_expr, &next_barriers)
                    && self.entails_rec(
                        assumptions,
                        at_blk,
                        &next_barriers,
                        edge_expr,
                        depth - 1,
                        budget,
                    )
            });
            if all_edges_hold {
                return true;
            }
        }

        // Case 2: split on any phi-mask atom appearing in the assumptions.
        let mut phi_atoms = Vec::new();
        for &(expr, _) in assumptions {
            for atom in self.st.bools.support(expr) {
                if let Atom::Phi(phi_val) = atom {
                    phi_atoms.push(phi_val);
                }
            }
        }

        for phi_val in phi_atoms {
            let Some(&phi_bit) = self.st.masks.get(&phi_val) else {
                continue;
            };
            let Some(unwrapped) = self.unwrap_phi(phi_val) else {
                continue;
            };
            if !self.dom.dominates(unwrapped.head_blk, at_blk) {
                continue;
            }

            let mut next_barriers = barriers.to_vec();
            next_barriers.push(unwrapped.head_blk);
            let any_edge_stale = unwrapped
                .incoming_edges
                .iter()
                .any(|&(edge_expr, _)| self.is_clobbered_under(edge_expr, &next_barriers));
            if any_edge_stale
                || (unwrapped.cyclic_handoff && self.is_clobbered_under(goal, &next_barriers))
            {
                continue;
            }

            let mut false_branch = Vec::with_capacity(assumptions.len() + 1);
            false_branch.extend_from_slice(assumptions);
            false_branch.push((phi_bit, false));
            if !self.entails_rec(
                &false_branch,
                at_blk,
                &next_barriers,
                goal,
                depth - 1,
                budget,
            ) {
                continue;
            }

            let true_branches_hold =
                unwrapped
                    .incoming_edges
                    .iter()
                    .all(|&(edge_expr, pred_blk)| {
                        let mut branch_facts = Vec::with_capacity(assumptions.len() + 2);
                        branch_facts.extend_from_slice(assumptions);
                        branch_facts.push((phi_bit, true));
                        branch_facts.push((edge_expr, true));
                        self.entails_rec(
                            &branch_facts,
                            pred_blk,
                            &next_barriers,
                            goal,
                            depth - 1,
                            budget,
                        )
                    });
            if true_branches_hold {
                return true;
            }
        }

        false
    }

    fn scope_holds(
        &self,
        assumptions: &[(Bool, bool)],
        at_blk: usize,
        scope: Option<ValidityScope>,
    ) -> bool {
        match scope {
            None => false,
            Some(ValidityScope::Unconditional) => true,
            Some(ValidityScope::Guarded(cond)) => self.entails(assumptions, at_blk, cond),
        }
    }
}

/// Verifies that the backward VGPR/compare dependency cone of a first-lane read
/// is wave-uniform across all per-lane control-flow regions.
fn collect_uniform_cone(
    program: &Program,
    defs: &HashMap<Value, (usize, Option<usize>)>,
    lane_regions: &[(usize, Vec<bool>)],
    root_val: Value,
    read_blk: usize,
) -> Option<(HashSet<Value>, HashSet<(usize, usize)>)> {
    let crosses_lane_branch = |def_blk: usize, use_blk: usize| -> bool {
        lane_regions
            .iter()
            .any(|(_, mask)| mask[def_blk] && !mask[use_blk])
    };
    let merges_lane_branch = |merge_blk: usize| -> bool {
        lane_regions.iter().any(|(br_blk, mask)| {
            !mask[merge_blk]
                && program.blocks[merge_blk]
                    .preds
                    .iter()
                    .any(|&pred| pred == *br_blk || mask[pred])
        })
    };
    let vgpr_deps = |blk_id: usize, inst_pos: usize| -> Vec<Value> {
        let inst = &program.blocks[blk_id].insts[inst_pos];
        operands(program, inst)
            .into_iter()
            .filter_map(|reg| matches!(reg, Reg::V(_)).then(|| inst.read(reg)).flatten())
            .collect()
    };

    let mut needed_vals = HashSet::new();
    let mut needed_cmps = HashSet::new();
    let mut visited = HashSet::new();
    let mut queue = vec![(root_val, read_blk)];

    while let Some((val, use_blk)) = queue.pop() {
        if !visited.insert((val, use_blk)) {
            continue;
        }
        needed_vals.insert(val);

        let Some(&(def_blk, inst_opt)) = defs.get(&val) else {
            continue;
        };
        if crosses_lane_branch(def_blk, use_blk) {
            return None;
        }

        match inst_opt {
            None => {
                if merges_lane_branch(def_blk) {
                    return None;
                }
                if let Some(phi) = program.blocks[def_blk].phis.iter().find(|p| p.value == val) {
                    for &arg in &phi.args {
                        queue.push((arg, def_blk));
                    }
                }
            }
            Some(inst_pos) => {
                for dep in vgpr_deps(def_blk, inst_pos) {
                    queue.push((dep, def_blk));
                }
                let def_inst = &program.blocks[def_blk].insts[inst_pos];
                if let Some(ValuRole::Select { mask, .. }) = classify_valu(def_inst)
                    && let Some(&(cmp_blk, Some(cmp_pos))) = defs.get(&mask)
                {
                    if crosses_lane_branch(cmp_blk, def_blk) {
                        return None;
                    }
                    needed_cmps.insert((cmp_blk, cmp_pos));
                    for dep in vgpr_deps(cmp_blk, cmp_pos) {
                        queue.push((dep, cmp_blk));
                    }
                }
            }
        }
    }

    Some((needed_vals, needed_cmps))
}

/// Computes scalar-reproducible VGPR values and qualifying `v_readfirstlane_b32`
/// sites for `program` given `st` and per-block wave-convergence flags `all_lanes`.
pub(in crate::emit) fn find(program: &Program, st: &Structured, all_lanes: &[bool]) -> Made {
    let dom = DomTree::build(program);
    let is_lane_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);

    let mut defs: HashMap<Value, (usize, Option<usize>)> = HashMap::new();
    let mut vgpr_scopes: HashMap<Value, ValidityScope> = HashMap::new();
    let mut cmp_scopes: HashMap<Value, ValidityScope> = HashMap::new();

    for &blk_id in &dom.rpo {
        let block = &program.blocks[blk_id];
        for phi in &block.phis {
            defs.insert(phi.value, (blk_id, None));
            if let Reg::V(_) = phi.reg {
                vgpr_scopes.insert(phi.value, ValidityScope::Unconditional);
            }
        }
        for (inst_pos, inst) in block.insts.iter().enumerate() {
            for &(_, written) in &inst.writes {
                defs.insert(written, (blk_id, Some(inst_pos)));
            }
            let scope = match st.guards[blk_id][inst_pos] {
                None => ValidityScope::Unconditional,
                Some(guard) => ValidityScope::Guarded(guard),
            };
            match classify_valu(inst) {
                Some(ValuRole::Compute(dst) | ValuRole::Select { dst, .. }) => {
                    vgpr_scopes.insert(dst, scope);
                }
                Some(ValuRole::Compare { mask }) => {
                    cmp_scopes.insert(mask, scope);
                }
                None => {}
            }
        }
    }

    let solver = EntailmentCtx::new(program, st, &dom, &defs);

    // Greatest fixed point: prune values/compares whose operands do not preserve
    // scalar reproducibility across incoming paths or guards.
    loop {
        let mut mutated = false;
        for &blk_id in &dom.rpo {
            let block = &program.blocks[blk_id];

            for phi in &block.phis {
                let Some(&prev_scope) = vgpr_scopes.get(&phi.value) else {
                    continue;
                };
                let next_scope = refine_phi_scope(block, phi, blk_id, &vgpr_scopes, &solver);
                if next_scope != Some(prev_scope) {
                    mutated = true;
                    match next_scope {
                        Some(sc) => {
                            vgpr_scopes.insert(phi.value, sc);
                        }
                        None => {
                            vgpr_scopes.remove(&phi.value);
                        }
                    }
                }
            }

            for (inst_pos, inst) in block.insts.iter().enumerate() {
                let Some(role) = classify_valu(inst) else {
                    continue;
                };
                let tracked = match role {
                    ValuRole::Compute(w) | ValuRole::Select { dst: w, .. } => {
                        vgpr_scopes.contains_key(&w)
                    }
                    ValuRole::Compare { mask } => cmp_scopes.contains_key(&mask),
                };
                if !tracked {
                    continue;
                }

                let mut facts = vec![(st.reach[blk_id], true)];
                if let Some(g) = st.guards[blk_id][inst_pos] {
                    facts.push((g, true));
                }
                let sel_code = cndmask_scalar_code(inst);
                let mut valid = operands(program, inst).into_iter().all(|reg| match reg {
                    Reg::S(code) if code == EXEC || code == EXEC + 1 => true,
                    Reg::S(c) if sel_code.is_some_and(|m| c == m || c == m + 1) => true,
                    Reg::S(_) => inst.read(reg).is_none_or(|v| !is_lane_mask(v)),
                    Reg::V(_) => {
                        let op_scope = inst.read(reg).and_then(|v| vgpr_scopes.get(&v).copied());
                        solver.scope_holds(&facts, blk_id, op_scope)
                    }
                    _ => false,
                });

                if let ValuRole::Select { mask, .. } = role {
                    valid =
                        valid && solver.scope_holds(&facts, blk_id, cmp_scopes.get(&mask).copied());
                }

                if !valid {
                    match role {
                        ValuRole::Compute(w) | ValuRole::Select { dst: w, .. } => {
                            vgpr_scopes.remove(&w);
                        }
                        ValuRole::Compare { mask } => {
                            cmp_scopes.remove(&mask);
                        }
                    }
                    mutated = true;
                }
            }
        }
        if !mutated {
            break;
        }
    }

    let mut found = Made::default();
    let Some(lane_regions) = super::lower::lane_regions(st) else {
        return found;
    };

    for &blk_id in &dom.rpo {
        for (inst_pos, inst) in program.blocks[blk_id].insts.iter().enumerate() {
            let is_rfl = inst.name() == "v_readfirstlane_b32";
            if !is_rfl {
                continue;
            }
            let Fields::Valu(ref valu) = inst.fields else {
                continue;
            };
            let Some(&Operand::Vector { reg, .. }) = valu.src.first() else {
                continue;
            };
            let Some(src_val) = inst.read(Reg::V(reg)) else {
                continue;
            };

            let guard = st.guards[blk_id][inst_pos];
            let mut facts = vec![(st.reach[blk_id], true)];
            if let Some(g) = guard {
                facts.push((g, true));
            }
            if !solver.scope_holds(&facts, blk_id, vgpr_scopes.get(&src_val).copied()) {
                continue;
            }

            if let Some(guard_expr) = guard {
                let has_guaranteed_lane = all_lanes.get(blk_id).copied().unwrap_or(false)
                    && st.wide.iter().any(|&br_blk| {
                        let LaneExit::Branch {
                            when,
                            taken,
                            not_taken,
                        } = st.exits[br_blk]
                        else {
                            return false;
                        };
                        if taken == not_taken {
                            return false;
                        }
                        let Some(any_polarity) = st.wave_any.get(br_blk).copied().flatten() else {
                            return false;
                        };
                        let target_blk = if any_polarity { taken } else { not_taken };
                        program.blocks[target_blk].preds.as_slice() == [br_blk]
                            && dom.dominates(target_blk, blk_id)
                            && solver.entails(
                                &[(when, any_polarity), (st.reach[blk_id], true)],
                                blk_id,
                                guard_expr,
                            )
                    });
                if !has_guaranteed_lane {
                    continue;
                }
            }

            if let Some((cone_vals, cone_cmps)) =
                collect_uniform_cone(program, &defs, &lane_regions, src_val, blk_id)
            {
                found.reads.insert((blk_id, inst_pos));
                found.needed.extend(cone_vals);
                found.compares.extend(cone_cmps);
            }
        }
    }

    found
}

fn refine_phi_scope(
    block: &ir::Block,
    phi: &ir::Phi,
    blk_id: usize,
    vgpr_scopes: &HashMap<Value, ValidityScope>,
    solver: &EntailmentCtx<'_>,
) -> Option<ValidityScope> {
    let mut incoming = Vec::with_capacity(phi.args.len());
    for (edge_idx, &arg_val) in phi.args.iter().enumerate() {
        let arg_scope = *vgpr_scopes.get(&arg_val)?;
        let pred_blk = *block.preds.get(edge_idx)?;
        incoming.push((arg_scope, pred_blk));
    }

    let check_edges = |extra_cond: &dyn Fn(usize) -> Option<Bool>| -> bool {
        incoming
            .iter()
            .enumerate()
            .all(|(edge_idx, &(sc, pred_blk))| {
                let mut facts = vec![(solver.st.reach[pred_blk], true)];
                if let Some(cond) = extra_cond(edge_idx) {
                    facts.push((cond, true));
                }
                solver.scope_holds(&facts, pred_blk, Some(sc))
            })
    };

    if check_edges(&|_| None) {
        return Some(ValidityScope::Unconditional);
    }

    for &(sc, _) in &incoming {
        if let ValidityScope::Guarded(cond) = sc
            && solver.is_settled_before(cond, blk_id)
            && check_edges(&|_| Some(cond))
        {
            return Some(ValidityScope::Guarded(cond));
        }
    }

    let exec_phi_val = block.phis.iter().find(|p| p.reg == Reg::S(EXEC))?.value;
    let &exec_bit = solver.st.masks.get(&exec_phi_val)?;
    let exec_edges = solver.st.phi_masks.get(&exec_phi_val)?;
    let is_bare_exec_phi =
        solver.st.bools.node(exec_bit) == Some((Atom::Phi(exec_phi_val), Bool::FALSE, Bool::TRUE));
    if is_bare_exec_phi
        && exec_edges.len() == incoming.len()
        && check_edges(&|edge_idx| Some(exec_edges[edge_idx]))
    {
        Some(ValidityScope::Guarded(exec_bit))
    } else {
        None
    }
}
