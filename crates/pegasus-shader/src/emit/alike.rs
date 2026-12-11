//! Greatest-fixed-point wave-uniformity and convergence analysis for
//! Wave64-on-Wave32 compute lowering (`by_hash::ALIKE`).
//!
//! When a 64-lane console compute shader executes as two 32-lane host waves,
//! cross-half LDS exchanges are valid only at blocks reached identically by
//! both halves ([`Alike::all`]). Conversely, a value guaranteed equal in every
//! lane of the console wave ([`Alike::holds`]) makes branches on it uniform
//! ([`Alike::together`]) and eliminates cross-half exchanges for
//! `v_readfirstlane_b32`.
//!
//! [`find`] computes both sets simultaneously as a greatest fixed point,
//! optimistically marking non-mask scalars/VGPRs uniform and all branches
//! convergent, then pruning violations until convergence.

use std::collections::{HashMap, HashSet};

use super::wave;
use crate::gfx10::{Fields, Operand};
use crate::ir::{self, EXEC, Inst, Program, Reg, Value};
use crate::structure::{Atom, Bool, LaneExit, Structured};

type BlockMask = Vec<bool>;

/// Natural loop structure extracted from the dominator tree.
struct NaturalLoop {
    header_blk: usize,
    latch_count: usize,
    member_mask: BlockMask,
    exit_blks: Vec<usize>,
}

/// Precomputed CFG topology: reachability, dominators, loops, and phi merge zones.
struct CfgTopology {
    rpo: Vec<usize>,
    reached: BlockMask,
    nat_loops: Vec<NaturalLoop>,
    enclosing_loops: Vec<Vec<usize>>,
    merge_zones: HashMap<usize, Vec<usize>>,
}

impl CfgTopology {
    fn build(program: &Program, st: &Structured) -> Self {
        let block_count = program.blocks.len();
        let rpo = ir::reverse_postorder(&program.blocks);
        let mut rpo_rank = vec![usize::MAX; block_count];
        for (pos, &blk) in rpo.iter().enumerate() {
            rpo_rank[blk] = pos;
        }
        let reached: Vec<bool> = rpo_rank.iter().map(|&rank| rank != usize::MAX).collect();
        let idom = ir::idoms(&program.blocks, &rpo, &rpo_rank);

        let dominates = |anc: usize, mut cur: usize| -> bool {
            loop {
                if anc == cur {
                    return true;
                }
                let parent = idom.get(cur).copied().unwrap_or(usize::MAX);
                if parent == cur || parent == usize::MAX {
                    return false;
                }
                cur = parent;
            }
        };

        let successors = |blk: usize| -> Vec<usize> {
            match st.exits[blk] {
                LaneExit::Jump(target) => vec![target],
                LaneExit::Branch {
                    taken, not_taken, ..
                } => vec![taken, not_taken],
                LaneExit::End | LaneExit::Indirect => Vec::new(),
            }
        };

        // Discover natural loops by backward flood-fill from back-edge latches.
        let mut nat_loops = Vec::new();
        for &hdr in &rpo {
            let mut work: Vec<usize> = program.blocks[hdr]
                .preds
                .iter()
                .copied()
                .filter(|&pred| reached[pred] && dominates(hdr, pred))
                .collect();
            if work.is_empty() {
                continue;
            }
            let latch_count = work.len();
            let mut member_mask = vec![false; block_count];
            member_mask[hdr] = true;
            while let Some(cur) = work.pop() {
                if !member_mask[cur] {
                    member_mask[cur] = true;
                    for &pred in &program.blocks[cur].preds {
                        if reached[pred] {
                            work.push(pred);
                        }
                    }
                }
            }
            let exit_blks = (0..block_count)
                .filter(|&blk| {
                    member_mask[blk]
                        && matches!(st.exits[blk], LaneExit::Branch { .. })
                        && successors(blk).iter().any(|&succ| !member_mask[succ])
                })
                .collect();
            nat_loops.push(NaturalLoop {
                header_blk: hdr,
                latch_count,
                member_mask,
                exit_blks,
            });
        }

        let mut enclosing_loops = Vec::with_capacity(block_count);
        for blk_id in 0..block_count {
            let inside: Vec<usize> = nat_loops
                .iter()
                .enumerate()
                .filter_map(|(l_idx, lp)| lp.member_mask[blk_id].then_some(l_idx))
                .collect();
            enclosing_loops.push(inside);
        }

        // Blocks lying strictly on paths between `idom[b]` and a phi block `b`.
        let mut merge_zones = HashMap::new();
        for blk in 0..block_count {
            if !reached[blk] || program.blocks[blk].phis.is_empty() {
                continue;
            }
            let dom_blk = idom[blk];
            if dom_blk == usize::MAX || dom_blk == blk {
                merge_zones.insert(blk, Vec::new());
                continue;
            }
            let mut fwd_seen = vec![false; block_count];
            let mut fwd_stack = vec![dom_blk];
            while let Some(node) = fwd_stack.pop() {
                if fwd_seen[node] || node == blk {
                    continue;
                }
                fwd_seen[node] = true;
                fwd_stack.extend(successors(node));
            }
            let mut bwd_seen = vec![false; block_count];
            let mut bwd_stack = program.blocks[blk].preds.clone();
            while let Some(node) = bwd_stack.pop() {
                if bwd_seen[node] || !reached[node] {
                    continue;
                }
                bwd_seen[node] = true;
                if node != dom_blk {
                    bwd_stack.extend(program.blocks[node].preds.iter().copied());
                }
            }
            let zone: Vec<usize> = (0..block_count)
                .filter(|&node| fwd_seen[node] && bwd_seen[node])
                .collect();
            merge_zones.insert(blk, zone);
        }

        Self {
            rpo,
            reached,
            nat_loops,
            enclosing_loops,
            merge_zones,
        }
    }
}

fn is_exec_reg(reg: Reg) -> bool {
    matches!(reg, Reg::S(code) if code == EXEC || code == EXEC + 1)
}

fn is_lane_mask_val(st: &Structured, val: Value) -> bool {
    st.masks.contains_key(&val) || st.highs.contains_key(&val)
}

fn is_valu_compare_write(st: &Structured, inst: &Inst, reg: Reg, val: Value) -> bool {
    matches!(inst.fields, Fields::Valu(_)) && matches!(reg, Reg::S(_)) && is_lane_mask_val(st, val)
}

/// Returns `true` for instructions whose output is inherently lane-divergent
/// regardless of operand uniformity or wave convergence.
fn is_inherently_divergent(inst: &Inst) -> bool {
    let mnemonic = inst.name();
    match inst.fields {
        Fields::Sop { src: _, .. } | Fields::Smem { .. } => false,
        Fields::Valu(ref valu) => {
            if matches!(mnemonic, "v_readfirstlane_b32" | "v_readlane_b32") {
                return false;
            }
            let reads_exec_src = valu.src.iter().any(|op| {
                matches!(*op, Operand::Scalar { code, .. } if code == EXEC || code == EXEC + 1)
            });
            valu.dpp.is_some()
                || valu.sdwa.is_some()
                || mnemonic.starts_with("v_mbcnt")
                || mnemonic.starts_with("v_cmpx")
                || mnemonic.contains("lane")
                || reads_exec_src
        }
        Fields::Buffer { .. } => !mnemonic.starts_with("buffer_load_"),
        Fields::Image { .. } => {
            !(mnemonic.starts_with("image_load")
                || mnemonic.starts_with("image_sample")
                || mnemonic.starts_with("image_gather"))
        }
        _ => true,
    }
}

/// Converged wave-uniformity state queried by Wave32 lowering and branch widening.
pub(in crate::emit) struct Alike {
    uniform_vals: HashSet<Value>,
    def_block: HashMap<Value, usize>,
    loops: Vec<NaturalLoop>,
    enclosing_loops: Vec<Vec<usize>>,
    loop_uniform_exit: BlockMask,
    /// Per block: `true` if its terminating branch is taken identically by all 64 lanes.
    pub(in crate::emit) together: BlockMask,
    branch_regions: Vec<(usize, BlockMask)>,
    /// Per block: `true` if all surviving lanes of the console wave reach it together.
    pub(in crate::emit) all: BlockMask,
    own_reads: Vec<Value>,
}

type WaveUniformity = Alike;

impl WaveUniformity {
    /// Returns `true` if every lane of the console wave reaching `at_blk` holds
    /// the identical value for `val`.
    pub(in crate::emit) fn holds(&self, val: Value, at_blk: usize) -> bool {
        self.uniform_vals.contains(&val) && self.same_loop_iteration(val, at_blk)
    }

    fn same_loop_iteration(&self, val: Value, at_blk: usize) -> bool {
        let Some(&def_blk) = self.def_block.get(&val) else {
            return true;
        };
        self.enclosing_loops[def_blk]
            .iter()
            .all(|&l_idx| self.loops[l_idx].member_mask[at_blk] || self.loop_uniform_exit[l_idx])
    }

    fn bool_uniform(&self, st: &Structured, expr: Bool, at_blk: usize) -> bool {
        st.bools.support(expr).iter().all(|atom| match *atom {
            Atom::Uniform(v) | Atom::Lane(v) => self.holds(v, at_blk),
            _ => false,
        })
    }

    /// Computes lane-mask branch blocks that must be widened to wave-wide
    /// execution so all blocks in `need_blks` (and the producers of divergent
    /// scalar branches guarding them) execute with converged waves.
    pub(in crate::emit) fn branches_around(
        &self,
        prog: &Program,
        st: &Structured,
        need_blks: &[usize],
    ) -> Option<Vec<usize>> {
        let is_lane_branch = |blk: usize| st.wave_any.get(blk).copied().flatten().is_some();
        let mut widen_list = Vec::new();
        let mut sync_blocks = vec![false; prog.blocks.len()];
        let mut visited_vals = HashSet::new();

        for (br_blk, region) in &self.branch_regions {
            if self.together[*br_blk] {
                continue;
            }
            let covers_target = need_blks
                .iter()
                .any(|&t| region.get(t).copied().unwrap_or(false));
            if !covers_target {
                continue;
            }
            if is_lane_branch(*br_blk) {
                widen_list.push(*br_blk);
            } else if let LaneExit::Branch { when, .. } = st.exits[*br_blk] {
                for support_atom in st.bools.support(when) {
                    if let Atom::Uniform(val) | Atom::Lane(val) = support_atom
                        && !self.holds(val, *br_blk)
                    {
                        self.trace_sync_producers(
                            prog,
                            st,
                            val,
                            &mut sync_blocks,
                            &mut visited_vals,
                        );
                    }
                }
            }
        }

        for (br_blk, region) in &self.branch_regions {
            if self.together[*br_blk] || !is_lane_branch(*br_blk) || widen_list.contains(br_blk) {
                continue;
            }
            let encloses_producer = region
                .iter()
                .zip(&sync_blocks)
                .any(|(&in_reg, &needs_sync)| in_reg && needs_sync);
            if encloses_producer {
                widen_list.push(*br_blk);
            }
        }

        Some(widen_list)
    }

    /// Walks backward through non-uniform definitions of `root_val` to mark
    /// non-convergent blocks where cross-half synchronization would make
    /// `root_val` uniform.
    fn trace_sync_producers(
        &self,
        program: &Program,
        st: &Structured,
        root_val: Value,
        marked_blks: &mut [bool],
        visited: &mut HashSet<Value>,
    ) {
        let mut section_cache: HashMap<usize, HashMap<usize, wave::Section>> = HashMap::new();
        let mut stack = vec![root_val];

        while let Some(cur_val) = stack.pop() {
            if !visited.insert(cur_val) {
                continue;
            }
            let Some(&def_blk) = self.def_block.get(&cur_val) else {
                continue;
            };
            let block = &program.blocks[def_blk];

            if let Some(phi) = block.phis.iter().find(|p| p.value == cur_val) {
                for (&pred_blk, &arg_val) in block.preds.iter().zip(&phi.args) {
                    if !self.all[pred_blk] {
                        marked_blks[pred_blk] = true;
                    }
                    if !self.holds(arg_val, pred_blk) {
                        stack.push(arg_val);
                    }
                }
                continue;
            }

            let Some(inst_pos) = block
                .insts
                .iter()
                .position(|inst| inst.writes.iter().any(|&(_, w)| w == cur_val))
            else {
                continue;
            };
            let inst = &block.insts[inst_pos];

            let blk_sections = section_cache
                .entry(def_blk)
                .or_insert_with(|| wave::sections(program, def_blk));
            if let Some((_, sec)) = blk_sections
                .iter()
                .find(|&(&start, ref sec)| inst_pos > start && inst_pos < sec.end)
            {
                match sec.shapes.get(&cur_val) {
                    Some(&wave::Shape::Value(inner)) => {
                        if !self.holds(inner, def_blk) {
                            stack.push(inner);
                        }
                    }
                    Some(wave::Shape::Active(..) | wave::Shape::ActiveF64(..)) => {
                        if !self.all[def_blk] {
                            marked_blks[def_blk] = true;
                        }
                    }
                    _ => {}
                }
                continue;
            }

            if is_inherently_divergent(inst) {
                continue;
            }

            let mut upstream = Vec::new();
            let mnemonic = inst.name();
            match inst.fields {
                Fields::Valu(_) if mnemonic == "v_readfirstlane_b32" => {
                    if !self.own_reads.contains(&cur_val) && !self.all[def_blk] {
                        marked_blks[def_blk] = true;
                    }
                    continue;
                }
                Fields::Valu(_) if mnemonic == "v_readlane_b32" => {
                    if !self.all[def_blk] {
                        marked_blks[def_blk] = true;
                    }
                    continue;
                }
                Fields::Sop { src: _, .. } => {
                    let writes_mask_or_exec = inst.writes.iter().any(|&(reg, w)| {
                        matches!(reg, Reg::S(_)) && (is_lane_mask_val(st, w) || is_exec_reg(reg))
                    });
                    if writes_mask_or_exec {
                        if !self.all[def_blk] {
                            marked_blks[def_blk] = true;
                        }
                        continue;
                    }
                    if super::lower::reads_mask_as_data(st, inst) {
                        for &(reg, src_val) in &inst.reads {
                            if is_exec_reg(reg) || is_lane_mask_val(st, src_val) {
                                let lo = st.highs.get(&src_val).copied().unwrap_or(src_val);
                                if let Some(&mask_blk) = self.def_block.get(&lo)
                                    && !self.all[mask_blk]
                                {
                                    marked_blks[mask_blk] = true;
                                }
                            } else {
                                upstream.push(src_val);
                            }
                        }
                    } else {
                        collect_operand_deps(st, inst, &mut upstream);
                    }
                }
                _ => collect_operand_deps(st, inst, &mut upstream),
            }

            for dep in upstream {
                if !self.holds(dep, def_blk) {
                    stack.push(dep);
                }
            }
        }
    }
}

fn collect_operand_deps(st: &Structured, inst: &Inst, out: &mut Vec<Value>) {
    for &(reg, src_val) in &inst.reads {
        if is_exec_reg(reg) {
            continue;
        }
        let lo = st.highs.get(&src_val).copied().unwrap_or(src_val);
        if matches!(reg, Reg::S(_))
            && is_lane_mask_val(st, src_val)
            && let Some(&mask_expr) = st.masks.get(&lo)
        {
            for atom in st.bools.support(mask_expr) {
                if let Atom::Uniform(u) | Atom::Lane(u) = atom {
                    out.push(u);
                }
            }
        } else {
            out.push(src_val);
        }
    }
}

/// Transfer-function verdict for one instruction: `(data_uniform, cmp_mask_uniform)`.
#[derive(Clone, Copy)]
struct InstVerdict {
    data_uniform: bool,
    cmp_mask_uniform: bool,
}

impl InstVerdict {
    const DIVERGENT: Self = Self {
        data_uniform: false,
        cmp_mask_uniform: false,
    };
}

/// Evaluates whether `inst` at `(blk_id, inst_pos)` preserves wave uniformity
/// under the current fixed-point hypothesis `state`.
fn eval_instruction(
    program: &Program,
    st: &Structured,
    state: &Alike,
    blk_id: usize,
    inst_pos: usize,
    inst: &Inst,
) -> InstVerdict {
    let operands_uniform = || -> bool {
        let active = ir::operand_reads(program, inst);
        inst.reads
            .iter()
            .filter(|&&(reg, _)| active.contains(&reg) && !is_exec_reg(reg))
            .all(|&(reg, val)| {
                if matches!(reg, Reg::S(_)) && is_lane_mask_val(st, val) {
                    let lo = st.highs.get(&val).copied().unwrap_or(val);
                    st.masks
                        .get(&lo)
                        .is_some_and(|&expr| state.bool_uniform(st, expr, blk_id))
                } else {
                    state.holds(val, blk_id)
                }
            })
    };

    let guard_uniform = || -> bool {
        let Some(guard_expr) = st.guards[blk_id][inst_pos] else {
            return true;
        };
        state.bool_uniform(st, guard_expr, blk_id)
            && inst
                .writes
                .iter()
                .filter(|&&(reg, _)| matches!(reg, Reg::V(_)))
                .all(|&(reg, _)| inst.read(reg).is_none_or(|old| state.holds(old, blk_id)))
    };

    match inst.fields {
        Fields::Sop { src: _, .. } => {
            let writes_mask_or_exec = inst.writes.iter().any(|&(reg, w)| {
                matches!(reg, Reg::S(_)) && (is_lane_mask_val(st, w) || is_exec_reg(reg))
            });
            if writes_mask_or_exec {
                return InstVerdict {
                    data_uniform: state.all[blk_id],
                    cmp_mask_uniform: false,
                };
            }
            if super::lower::reads_mask_as_data(st, inst) {
                let ballot_ok = inst.reads.iter().all(|&(reg, val)| {
                    if is_exec_reg(reg) || is_lane_mask_val(st, val) {
                        let lo = st.highs.get(&val).copied().unwrap_or(val);
                        state.def_block.get(&lo).is_none_or(|&d| state.all[d])
                    } else {
                        state.holds(val, blk_id)
                    }
                });
                return InstVerdict {
                    data_uniform: ballot_ok,
                    cmp_mask_uniform: false,
                };
            }
            InstVerdict {
                data_uniform: inst.reads.iter().all(|&(_, val)| state.holds(val, blk_id)),
                cmp_mask_uniform: false,
            }
        }
        Fields::Smem { .. } => InstVerdict {
            data_uniform: inst.reads.iter().all(|&(_, val)| state.holds(val, blk_id)),
            cmp_mask_uniform: false,
        },
        Fields::Valu(ref valu) => {
            match inst.name() {
                "v_readfirstlane_b32" => {
                    if inst
                        .writes
                        .iter()
                        .any(|&(_, w)| state.own_reads.contains(&w))
                    {
                        return InstVerdict::DIVERGENT;
                    }
                    let src_uniform = match valu.src.first() {
                        Some(&Operand::Vector { reg, .. }) => inst
                            .read(Reg::V(reg))
                            .is_some_and(|v| state.holds(v, blk_id)),
                        _ => false,
                    };
                    return InstVerdict {
                        data_uniform: src_uniform || state.all[blk_id],
                        cmp_mask_uniform: false,
                    };
                }
                "v_readlane_b32" => {
                    return InstVerdict {
                        data_uniform: state.all[blk_id],
                        cmp_mask_uniform: false,
                    };
                }
                _ => {}
            }
            if is_inherently_divergent(inst) {
                return InstVerdict::DIVERGENT;
            }
            let ops_ok = operands_uniform();
            InstVerdict {
                data_uniform: ops_ok && guard_uniform(),
                cmp_mask_uniform: ops_ok,
            }
        }
        Fields::Buffer { .. } | Fields::Image { .. } if !is_inherently_divergent(inst) => {
            InstVerdict {
                data_uniform: operands_uniform() && guard_uniform(),
                cmp_mask_uniform: false,
            }
        }
        _ => InstVerdict::DIVERGENT,
    }
}

/// Runs the coupled uniformity and wave-convergence fixed-point analysis on
/// `program`. Returns `None` if `st` contains an indirect exit.
pub(in crate::emit) fn find(
    program: &Program,
    st: &Structured,
    per_lane_reads: &[Value],
) -> Option<Alike> {
    let block_count = program.blocks.len();
    let branch_regions = super::lower::branch_regions(st, true)?;
    let topo = CfgTopology::build(program, st);
    let blk_sections: Vec<HashMap<usize, wave::Section>> = (0..block_count)
        .map(|blk| wave::sections(program, blk))
        .collect();

    let mut def_block = HashMap::new();
    let mut uniform_vals = HashSet::new();

    for &(reg, val) in &program.inputs {
        if matches!(reg, Reg::S(_)) && !is_exec_reg(reg) {
            uniform_vals.insert(val);
        }
    }

    for (blk_id, block) in program.blocks.iter().enumerate() {
        let is_live = topo.reached[blk_id];
        for phi in &block.phis {
            def_block.insert(phi.value, blk_id);
            if is_live && !is_exec_reg(phi.reg) && !is_lane_mask_val(st, phi.value) {
                uniform_vals.insert(phi.value);
            }
        }
        for inst in &block.insts {
            for &(reg, val) in &inst.writes {
                def_block.insert(val, blk_id);
                let track_val =
                    !is_lane_mask_val(st, val) || is_valu_compare_write(st, inst, reg, val);
                if is_live && track_val && !is_exec_reg(reg) {
                    uniform_vals.insert(val);
                }
            }
        }
    }

    let loop_count = topo.nat_loops.len();
    let mut state = Alike {
        uniform_vals,
        def_block,
        loops: topo.nat_loops,
        enclosing_loops: topo.enclosing_loops,
        loop_uniform_exit: vec![true; loop_count],
        together: vec![true; block_count],
        branch_regions,
        all: vec![true; block_count],
        own_reads: per_lane_reads.to_vec(),
    };

    // Greatest fixed point: recompute branch/loop/block convergence, then prune
    // any phi or instruction write whose inputs fail uniformity.
    loop {
        for blk_id in 0..block_count {
            state.together[blk_id] = match st.exits[blk_id] {
                LaneExit::Branch { when, .. } => {
                    st.wide.contains(&blk_id) || state.bool_uniform(st, when, blk_id)
                }
                _ => true,
            };
        }
        for l_idx in 0..state.loops.len() {
            state.loop_uniform_exit[l_idx] = state.loops[l_idx]
                .exit_blks
                .iter()
                .all(|&exit_blk| state.together[exit_blk]);
        }
        state.all.fill(true);
        for (br_blk, region) in &state.branch_regions {
            if !state.together[*br_blk] {
                for (blk_id, &in_reg) in region.iter().enumerate() {
                    if in_reg {
                        state.all[blk_id] = false;
                    }
                }
            }
        }

        let mut pruned = Vec::new();
        for &blk_id in &topo.rpo {
            let block = &program.blocks[blk_id];
            prune_block_phis(
                block,
                blk_id,
                block_count,
                &topo.reached,
                &topo.merge_zones,
                &state,
                &mut pruned,
            );

            for (inst_pos, inst) in block.insts.iter().enumerate() {
                if !inst
                    .writes
                    .iter()
                    .any(|&(_, w)| state.uniform_vals.contains(&w))
                {
                    continue;
                }
                if let Some((_, sec)) = blk_sections[blk_id]
                    .iter()
                    .find(|&(&start, ref sec)| inst_pos > start && inst_pos < sec.end)
                {
                    for &(_, written) in &inst.writes {
                        let shape_ok = match sec.shapes.get(&written) {
                            Some(wave::Shape::K(_)) => true,
                            Some(&wave::Shape::Value(inner)) => state.holds(inner, blk_id),
                            Some(wave::Shape::Active(..) | wave::Shape::ActiveF64(..)) => {
                                state.all[blk_id]
                            }
                            _ => false,
                        };
                        if !shape_ok && state.uniform_vals.contains(&written) {
                            pruned.push(written);
                        }
                    }
                    continue;
                }

                let verdict = eval_instruction(program, st, &state, blk_id, inst_pos, inst);
                for &(reg, written) in &inst.writes {
                    let keep = if is_valu_compare_write(st, inst, reg, written) {
                        verdict.cmp_mask_uniform
                    } else {
                        verdict.data_uniform
                    };
                    if !keep && state.uniform_vals.contains(&written) {
                        pruned.push(written);
                    }
                }
            }
        }

        if pruned.is_empty() {
            return Some(state);
        }
        for val in pruned {
            state.uniform_vals.remove(&val);
        }
    }
}

fn prune_block_phis(
    block: &ir::Block,
    blk_id: usize,
    block_count: usize,
    reached: &[bool],
    merge_zones: &HashMap<usize, Vec<usize>>,
    state: &Alike,
    pruned: &mut Vec<Value>,
) {
    if block.phis.is_empty() {
        return;
    }
    let lp_idx = state.loops.iter().position(|lp| lp.header_blk == blk_id);
    let paths_converged = match lp_idx {
        Some(idx) => {
            let lp = &state.loops[idx];
            let live_preds = block.preds.iter().filter(|&&pred| reached[pred]).count();
            let entry_cnt = live_preds - lp.latch_count;
            let latches_ok = lp.latch_count <= 1
                || (0..block_count).all(|node| !lp.member_mask[node] || state.together[node]);
            let entries_ok = entry_cnt <= 1
                || merge_zones[&blk_id]
                    .iter()
                    .all(|&node| lp.member_mask[node] || state.together[node]);
            latches_ok && entries_ok
        }
        None => merge_zones[&blk_id]
            .iter()
            .all(|&node| state.together[node]),
    };

    for phi in &block.phis {
        if !state.uniform_vals.contains(&phi.value) {
            continue;
        }
        let inputs_ok = paths_converged
            && block
                .preds
                .iter()
                .zip(&phi.args)
                .all(|(&pred, &arg)| !reached[pred] || state.holds(arg, pred));
        if !inputs_ok {
            pruned.push(phi.value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure;

    const REG_VCC: u32 = 106;
    const REG_EXEC: u32 = 126;
    const SRC_DPP: u32 = 0xFA;

    const OP_S_MOV_B32: u32 = 0x03;
    const OP_S_BCNT1_I32_B64: u32 = 0x10;
    const OP_S_AND_SAVEEXEC_B64: u32 = 0x24;
    const OP_S_AND_B64: u32 = 0x0F;
    const OP_S_OR_B64: u32 = 0x11;
    const OP_S_CMP_EQ_U32: u32 = 0x06;
    const OP_S_CBRANCH_SCC1: u32 = 0x05;
    const OP_S_CBRANCH_EXECZ: u32 = 0x08;
    const OP_S_ENDPGM: u32 = 0xBF81_0000;
    const OP_V_MOV_B32: u32 = 0x01;
    const OP_V_READFIRSTLANE_B32: u32 = 0x02;
    const OP_V_CMP_EQ_U32: u32 = 0xC2;
    const OP_V_CMP_GT_U32: u32 = 0xC4;

    const fn imm_i(val: u32) -> u32 {
        128 + val
    }
    const fn vreg_src(idx: u32) -> u32 {
        256 + idx
    }
    const fn enc_sop1(op: u32, dst: u32, src0: u32) -> u32 {
        0xBE80_0000 | (dst << 16) | (op << 8) | src0
    }
    const fn enc_sop2(op: u32, dst: u32, src0: u32, src1: u32) -> u32 {
        0x8000_0000 | (op << 23) | (dst << 16) | (src1 << 8) | src0
    }
    const fn enc_sopc(op: u32, src0: u32, src1: u32) -> u32 {
        0xBF00_0000 | (op << 16) | (src1 << 8) | src0
    }
    const fn enc_sopp_br(op: u32, pc_bytes: u32, target_bytes: u32) -> u32 {
        0xBF80_0000 | (op << 16) | ((target_bytes - pc_bytes - 4) / 4)
    }
    const fn enc_vop1(op: u32, dst: u32, src0: u32) -> u32 {
        0x7E00_0000 | (dst << 17) | (op << 9) | src0
    }
    const fn enc_vopc(op: u32, src0: u32, src1_v: u32) -> u32 {
        0x7C00_0000 | (op << 17) | (src1_v << 9) | src0
    }

    const DPP_ROW_SHR1_FULL_MASK: u32 = 0xFF01_1103;

    struct AnalyzedFixture {
        prog: Program,
        st: Structured,
        alike: Alike,
    }

    fn no_own_reads(_prog: &Program) -> Vec<Value> {
        Vec::new()
    }

    fn run_analysis(
        isa: &[u32],
        expected_text: &str,
        pick_own: impl Fn(&Program) -> Vec<Value>,
    ) -> AnalyzedFixture {
        let raw_bytes: Vec<u8> = isa.iter().flat_map(|w| w.to_le_bytes()).collect();
        let disasm: Vec<String> = crate::gfx10::decode(&raw_bytes)
            .expect("GFX10 decode")
            .iter()
            .map(|inst| inst.text(true))
            .collect();
        let expected_lines: Vec<&str> = expected_text
            .lines()
            .map(str::trim)
            .filter(|ln| !ln.is_empty())
            .collect();
        assert_eq!(disasm, expected_lines);
        let prog = ir::build(&raw_bytes, true, 8).expect("IR build");
        let st = structure::structure(&prog).expect("structure pass");
        let alike = find(&prog, &st, &pick_own(&prog)).expect("alike analysis");
        AnalyzedFixture { prog, st, alike }
    }

    fn blk_at(prog: &Program, byte_off: usize) -> usize {
        prog.blocks
            .iter()
            .position(|blk| blk.offset == byte_off)
            .expect("block offset")
    }

    fn def_at(prog: &Program, byte_off: usize, reg: Reg) -> Value {
        prog.blocks
            .iter()
            .flat_map(|blk| &blk.insts)
            .find(|inst| inst.machine.offset == byte_off)
            .and_then(|inst| inst.write(reg))
            .expect("written SSA value")
    }

    #[test]
    fn a_scalar_maker_widens_the_lane_branch_around_it() {
        let divergent_read_isa = [
            enc_sop1(OP_S_MOV_B32, 4, imm_i(0)),
            enc_vopc(OP_V_CMP_GT_U32, imm_i(4), 0),
            enc_sop1(OP_S_AND_SAVEEXEC_B64, 0, REG_VCC),
            enc_sopp_br(OP_S_CBRANCH_EXECZ, 0x0C, 0x14),
            enc_vop1(OP_V_READFIRSTLANE_B32, 4, vreg_src(0)),
            enc_sop2(OP_S_OR_B64, REG_EXEC, REG_EXEC, 0),
            enc_sopc(OP_S_CMP_EQ_U32, 4, imm_i(0)),
            enc_sopp_br(OP_S_CBRANCH_SCC1, 0x1C, 0x24),
            enc_vop1(OP_V_MOV_B32, 1, imm_i(0)),
            OP_S_ENDPGM,
        ];
        let fx = run_analysis(
            &divergent_read_isa,
            "
            s_mov_b32 s4, 0
            v_cmp_gt_u32 vcc, 4, v0
            s_and_saveexec_b64 s[0:1], vcc
            s_cbranch_execz label_0014
            v_readfirstlane_b32 s4, v0
            s_or_b64 exec, exec, s[0:1]
            s_cmp_eq_u32 s4, 0
            s_cbranch_scc1 label_0024
            v_mov_b32 v1, 0
            s_endpgm
            ",
            no_own_reads,
        );
        let br_lane = blk_at(&fx.prog, 0x00);
        let blk_read = blk_at(&fx.prog, 0x10);
        let br_scalar = blk_at(&fx.prog, 0x14);
        let blk_target = blk_at(&fx.prog, 0x20);

        assert!(
            fx.st.wave_any[br_lane].is_some()
                && !fx.alike.together[br_lane]
                && !fx.alike.all[blk_read]
        );
        assert!(fx.st.wave_any[br_scalar].is_none() && !fx.alike.together[br_scalar]);
        assert!(!fx.alike.holds(def_at(&fx.prog, 0x10, Reg::S(4)), blk_read));
        assert_eq!(
            fx.alike.branches_around(&fx.prog, &fx.st, &[blk_target]),
            Some(vec![br_lane])
        );

        let converged_read_isa = [
            enc_vop1(OP_V_READFIRSTLANE_B32, 4, vreg_src(0)),
            enc_vopc(OP_V_CMP_GT_U32, imm_i(4), 0),
            enc_sop1(OP_S_AND_SAVEEXEC_B64, 0, REG_VCC),
            enc_sopp_br(OP_S_CBRANCH_EXECZ, 0x0C, 0x14),
            enc_vop1(OP_V_MOV_B32, 2, imm_i(1)),
            enc_sop2(OP_S_OR_B64, REG_EXEC, REG_EXEC, 0),
            enc_sopc(OP_S_CMP_EQ_U32, 4, imm_i(0)),
            enc_sopp_br(OP_S_CBRANCH_SCC1, 0x1C, 0x24),
            enc_vop1(OP_V_MOV_B32, 1, imm_i(0)),
            OP_S_ENDPGM,
        ];
        let fx2 = run_analysis(
            &converged_read_isa,
            "
            v_readfirstlane_b32 s4, v0
            v_cmp_gt_u32 vcc, 4, v0
            s_and_saveexec_b64 s[0:1], vcc
            s_cbranch_execz label_0014
            v_mov_b32 v2, 1
            s_or_b64 exec, exec, s[0:1]
            s_cmp_eq_u32 s4, 0
            s_cbranch_scc1 label_0024
            v_mov_b32 v1, 0
            s_endpgm
            ",
            no_own_reads,
        );
        assert!(fx2.alike.together[blk_at(&fx2.prog, 0x14)]);
        assert_eq!(
            fx2.alike
                .branches_around(&fx2.prog, &fx2.st, &[blk_at(&fx2.prog, 0x20)]),
            Some(Vec::new())
        );
    }

    #[test]
    fn the_rule_places_makers_where_the_wave_must_be_whole() {
        let isa = [
            enc_vopc(OP_V_CMP_GT_U32, imm_i(4), 0),
            enc_sop1(OP_S_AND_SAVEEXEC_B64, 0, REG_VCC),
            enc_sopp_br(OP_S_CBRANCH_EXECZ, 0x08, 0x28),
            enc_vopc(OP_V_CMP_EQ_U32, imm_i(0), 1),
            enc_sop1(OP_S_BCNT1_I32_B64, 4, REG_VCC),
            enc_sop2(OP_S_AND_B64, 6, REG_VCC, REG_EXEC),
            enc_vop1(OP_V_READFIRSTLANE_B32, 5, vreg_src(0)),
            enc_vop1(OP_V_MOV_B32, 3, 5),
            enc_vop1(OP_V_MOV_B32, 2, SRC_DPP),
            DPP_ROW_SHR1_FULL_MASK,
            enc_sop2(OP_S_OR_B64, REG_EXEC, REG_EXEC, 0),
            OP_S_ENDPGM,
        ];
        let expected_asm = "
            v_cmp_gt_u32 vcc, 4, v0
            s_and_saveexec_b64 s[0:1], vcc
            s_cbranch_execz label_0028
            v_cmp_eq_u32 vcc, 0, v1
            s_bcnt1_i32_b64 s4, vcc
            s_and_b64 s[6:7], vcc, exec
            v_readfirstlane_b32 s5, v0
            v_mov_b32 v3, s5
            v_mov_b32 v2, v3 row_shr:1
            s_or_b64 exec, exec, s[0:1]
            s_endpgm
        ";
        let collect_producers = |fx: &AnalyzedFixture, val: Value| -> Vec<usize> {
            let mut marked = vec![false; fx.prog.blocks.len()];
            fx.alike
                .trace_sync_producers(&fx.prog, &fx.st, val, &mut marked, &mut HashSet::new());
            marked
                .iter()
                .enumerate()
                .filter_map(|(b, &set)| set.then_some(b))
                .collect()
        };

        let fx = run_analysis(&isa, expected_asm, no_own_reads);
        let branch_body = blk_at(&fx.prog, 0x0C);
        assert!(!fx.alike.all[branch_body]);

        let ballot_val = def_at(&fx.prog, 0x10, Reg::S(4));
        let mask_scc = def_at(&fx.prog, 0x14, Reg::Scc);
        let first_lane = def_at(&fx.prog, 0x18, Reg::S(5));
        let vgpr_copy = def_at(&fx.prog, 0x1C, Reg::V(3));
        for probe in [ballot_val, mask_scc, first_lane, vgpr_copy] {
            assert!(!fx.alike.holds(probe, branch_body));
            assert_eq!(collect_producers(&fx, probe), vec![branch_body]);
        }

        let dpp_val = def_at(&fx.prog, 0x20, Reg::V(2));
        assert!(!fx.alike.holds(dpp_val, branch_body));
        assert!(collect_producers(&fx, dpp_val).is_empty());

        let fx_own = run_analysis(&isa, expected_asm, |p| vec![def_at(p, 0x18, Reg::S(5))]);
        assert!(collect_producers(&fx_own, def_at(&fx_own.prog, 0x18, Reg::S(5))).is_empty());
    }
}
