//! Clean-room dynamic mesh shader output-count & double-emit elimination analysis
//! (Compiler 3.0 — Pillar 2).
//!
//! Proves when a console RDNA2 NGG mesh shader's single `s_sendmsg(MSG_GS_ALLOC_REQ)`
//! provides threadgroup-uniform `(actual_v, actual_p)` counts strictly dominating every
//! vertex/primitive export, enabling:
//! 1. Dynamic `dx.op.setMeshOutputCounts(clamped_v, clamped_p)` instead of worst-case
//!    `(max_vertices, max_primitives)` allocation.
//! 2. Elimination of the unconditional fixed-max pre-cull `emitIndices(i, 0, 0, 0)` loop
//!    when full `[0..actual_p)` primitive export coverage is statically proven (or a
//!    single dynamic `flat < dyn_p` pre-cull pass otherwise).
//! 3. Per-site stripping of redundant 10-bit vertex-index corner bounds checks on
//!    `exp prim` sites whose indices are already statically culled (`0x8000_0000`) or
//!    bounds-checked against the proven dynamic vertex count.
//!
//! When ANY soundness condition is not statically proven (multiple alloc messages,
//! non-uniform or divergent counts, loop-carried alloc, export preceding count
//! definition, or `PEGASUS_MS_DYNAMIC_COUNTS=0`), returns `None` so lowering falls
//! back 100% unchanged to the static maximum prologue + pre-cull path.

use std::collections::{HashMap, HashSet};

use super::GS_ALLOC_REQ;
use crate::gfx10::{Fields, Operand};
use crate::io::{Export, Input, Io, Target};
use crate::ir::{EXEC, Exit, Inst, M0, Program, Reg, VCC, Value};
use crate::native::MeshIo;
use crate::resource::Site;

/// Source of a dynamic mesh output count (`vertices` or `primitives`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CountSource {
    /// Statically known constant count.
    Const(u32),
    /// Threadgroup-uniform IR SSA value holding the count directly.
    Value(Value),
    /// Packed `m0 = vertices | (primitives << 12)`; `shift` is `0` or `12`.
    Packed { m0: Value, shift: u32 },
}

/// Exact point in the IR where `dx.op.setMeshOutputCounts` is emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EmitPoint {
    /// Immediately before instruction `inst_idx` in IR block `block`.
    BeforeInst { block: usize, inst_idx: usize },
    /// At the end of IR block `block` (after all instructions, before exit).
    BlockEnd(usize),
}

/// Pre-cull `emitIndices` strategy after dynamic `setMeshOutputCounts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PreCullMode {
    /// Every primitive in `[0..actual_p)` is statically proven to execute `exp prim`.
    Skip,
    /// Emit a single dynamic pass: `if (flat < dyn_p) emitIndices(flat, 0, 0, 0)`.
    DynamicOnce,
}

/// Corner bounds-checking strategy for an individual `exp prim` site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PrimCheckMode {
    /// Exported index word is statically known to have bit 31 set (`0x8000_0000`).
    AlwaysCulled,
    /// All 3 10-bit corners are already bounds-checked against `dyn_v` before `exp prim`.
    AlreadyChecked,
    /// Check all 3 10-bit corners against dynamic `dyn_v` inside `emit_indices`.
    CheckDynamic,
}

/// Sound lowering plan for dynamic mesh output counts.
#[derive(Debug, Clone)]
pub(super) struct DynamicMeshPlan {
    pub(super) emit_at: EmitPoint,
    pub(super) verts: CountSource,
    pub(super) prims: CountSource,
    pub(super) pre_cull: PreCullMode,
    pub(super) prim_checks: HashMap<Site, PrimCheckMode>,
}

/// Decodes a 32-bit unsigned inline constant or literal operand.
fn const_u32(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some((-(i32::from(c - 192))) as u32),
        Operand::Literal(k) => Some(k),
        _ => None,
    }
}

/// Reads the single SSA `Value` corresponding to a 1-dword scalar or vector operand.
fn read_operand_val(inst: &Inst, op: &Operand) -> Option<Value> {
    match *op {
        Operand::Scalar { code, .. } => inst.read(Reg::S(code)),
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
        _ => None,
    }
}

/// Checks whether a scalar/vector operand is an inline/literal constant OR all of its
/// read register dwords are in `uniform`.
fn operand_is_uniform(inst: &Inst, op: &Operand, uniform: &HashSet<Value>) -> bool {
    match *op {
        Operand::Const(253) => inst.read(Reg::Scc).is_some_and(|v| uniform.contains(&v)),
        Operand::Const(c) => c <= 248,
        Operand::Literal(_) => true,
        Operand::Scalar { code, dwords } => {
            if code == crate::gfx10::NULL {
                return true;
            }
            if code == EXEC || code == EXEC + 1 {
                return false;
            }
            (0..dwords).all(|k| {
                inst.read(Reg::S(code + k))
                    .is_some_and(|v| uniform.contains(&v))
            })
        }
        Operand::Vector { reg, dwords } => (0..dwords).all(|k| {
            inst.read(Reg::V(reg + k))
                .is_some_and(|v| uniform.contains(&v))
        }),
        Operand::Attr { .. } => false,
    }
}

/// Computes dominance test from `idom` over reachable IR blocks.
fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    if a == b {
        return true;
    }
    while b != usize::MAX {
        if b == a {
            return true;
        }
        let next = idom[b];
        if next == b {
            break;
        }
        b = next;
    }
    false
}

/// Computes exact reverse-CFG immediate post-dominators over reachable IR blocks
/// (`nb` is a synthetic virtual exit; returns `None` if any reachable block has `Exit::Indirect`).
fn post_dominators(p: &Program, reachable: &[bool]) -> Option<Vec<usize>> {
    let nb = p.blocks.len();
    let vexit = nb;
    let mut rpreds: Vec<Vec<usize>> = vec![Vec::new(); nb + 1];
    for (bi, blk) in p.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        match blk.exit {
            Exit::Indirect => return None,
            Exit::End => rpreds[vexit].push(bi),
            Exit::Jump(t) => {
                if reachable[t] {
                    rpreds[t].push(bi);
                }
            }
            Exit::Branch { taken, not_taken } => {
                if reachable[taken] {
                    rpreds[taken].push(bi);
                }
                if reachable[not_taken] {
                    rpreds[not_taken].push(bi);
                }
            }
        }
    }

    let mut seen = vec![false; nb + 1];
    let mut post = Vec::with_capacity(nb + 1);
    let mut stack = vec![(vexit, 0usize)];
    seen[vexit] = true;
    while let Some(top) = stack.last_mut() {
        let (u, k) = *top;
        top.1 += 1;
        match rpreds[u].get(k) {
            Some(&pred_b) if !seen[pred_b] => {
                seen[pred_b] = true;
                stack.push((pred_b, 0));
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

    let mut ipdom = vec![vexit; nb + 1];
    for &u in &post {
        ipdom[u] = usize::MAX;
    }
    ipdom[vexit] = vexit;

    let mut changed = true;
    while changed {
        changed = false;
        for &b in &post[1..] {
            let mut new_pd = usize::MAX;
            let succs = p.blocks[b].exit.successors();
            if succs.is_empty() {
                new_pd = vexit;
            } else {
                for &s in succs.iter() {
                    if !reachable[s] || ipdom[s] == usize::MAX || rpo_num[s] == usize::MAX {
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
    for pd in ipdom.iter_mut().take(nb) {
        if *pd == usize::MAX {
            *pd = vexit;
        }
    }
    Some(ipdom)
}

/// Returns `true` iff `target` executes on EVERY path from `start` to any `Exit::End`
/// (i.e. `target` post-dominates `start` on all terminating paths).
fn on_all_paths_to_end(p: &Program, reachable: &[bool], start: usize, target: usize) -> bool {
    if start == target {
        return true;
    }
    let nb = p.blocks.len();
    let mut visited = vec![false; nb];
    let mut work = vec![start];
    visited[start] = true;
    while let Some(u) = work.pop() {
        if u == target {
            continue;
        }
        match p.blocks[u].exit {
            Exit::End | Exit::Indirect => return false,
            Exit::Jump(t) => {
                if reachable[t] && !visited[t] {
                    visited[t] = true;
                    work.push(t);
                }
            }
            Exit::Branch { taken, not_taken } => {
                for s in [taken, not_taken] {
                    if reachable[s] && !visited[s] {
                        visited[s] = true;
                        work.push(s);
                    }
                }
            }
        }
    }
    true
}

/// Returns `true` iff the SOP instruction name is a pure scalar arithmetic/compare/move op
/// whose output depends strictly on its read operands.
fn is_pure_uniform_sop(name: &str) -> bool {
    matches!(
        name,
        "s_mov_b32"
            | "s_mov_b64"
            | "s_movk_i32"
            | "s_cmov_b32"
            | "s_cmovk_i32"
            | "s_cselect_b32"
            | "s_not_b32"
            | "s_not_b64"
            | "s_brev_b32"
            | "s_abs_i32"
            | "s_sext_i32_i8"
            | "s_sext_i32_i16"
            | "s_add_u32"
            | "s_add_i32"
            | "s_addc_u32"
            | "s_addk_i32"
            | "s_sub_u32"
            | "s_sub_i32"
            | "s_subb_u32"
            | "s_mul_i32"
            | "s_mulk_i32"
            | "s_mul_hi_u32"
            | "s_mul_hi_i32"
            | "s_min_i32"
            | "s_min_u32"
            | "s_max_i32"
            | "s_max_u32"
            | "s_and_b32"
            | "s_and_b64"
            | "s_or_b32"
            | "s_or_b64"
            | "s_xor_b32"
            | "s_xor_b64"
            | "s_andn2_b32"
            | "s_andn2_b64"
            | "s_orn2_b32"
            | "s_orn2_b64"
            | "s_nand_b32"
            | "s_nand_b64"
            | "s_nor_b32"
            | "s_nor_b64"
            | "s_xnor_b32"
            | "s_xnor_b64"
            | "s_lshl_b32"
            | "s_lshl_b64"
            | "s_lshr_b32"
            | "s_lshr_b64"
            | "s_ashr_i32"
            | "s_ashr_i64"
            | "s_bfm_b32"
            | "s_bfe_u32"
            | "s_bfe_i32"
            | "s_lshl1_add_u32"
            | "s_lshl2_add_u32"
            | "s_lshl3_add_u32"
            | "s_lshl4_add_u32"
            | "s_pack_ll_b32_b16"
            | "s_pack_lh_b32_b16"
            | "s_pack_hh_b32_b16"
            | "s_cmp_eq_i32"
            | "s_cmp_lg_i32"
            | "s_cmp_gt_i32"
            | "s_cmp_ge_i32"
            | "s_cmp_lt_i32"
            | "s_cmp_le_i32"
            | "s_cmp_eq_u32"
            | "s_cmp_lg_u32"
            | "s_cmp_gt_u32"
            | "s_cmp_ge_u32"
            | "s_cmp_lt_u32"
            | "s_cmp_le_u32"
            | "s_cmp_eq_u64"
            | "s_cmp_lg_u64"
            | "s_cmpk_eq_i32"
            | "s_cmpk_lg_i32"
            | "s_cmpk_gt_i32"
            | "s_cmpk_ge_i32"
            | "s_cmpk_lt_i32"
            | "s_cmpk_le_i32"
            | "s_cmpk_eq_u32"
            | "s_cmpk_lg_u32"
            | "s_cmpk_gt_u32"
            | "s_cmpk_ge_u32"
            | "s_cmpk_lt_u32"
            | "s_cmpk_le_u32"
            | "s_bitcmp0_b32"
            | "s_bitcmp1_b32"
            | "s_bitcmp0_b64"
            | "s_bitcmp1_b64"
            | "s_getpc_b64"
    )
}

/// Returns `true` iff the VALU instruction name is a pure lane-independent op
/// (never reading lane id, wave id, or another lane's value except `v_readfirstlane_b32`
/// of an already group-uniform value).
fn is_pure_uniform_valu(name: &str) -> bool {
    matches!(
        name,
        "v_readfirstlane_b32"
            | "v_mov_b32"
            | "v_cndmask_b32"
            | "v_bfrev_b32"
            | "v_not_b32"
            | "v_add_nc_u32"
            | "v_add_co_u32"
            | "v_add_co_ci_u32"
            | "v_sub_nc_u32"
            | "v_subrev_nc_u32"
            | "v_sub_co_u32"
            | "v_subrev_co_u32"
            | "v_mul_lo_u32"
            | "v_mul_hi_u32"
            | "v_mul_hi_i32"
            | "v_mul_u32_u24"
            | "v_mul_i32_i24"
            | "v_mad_u32_u24"
            | "v_mad_i32_i24"
            | "v_and_b32"
            | "v_or_b32"
            | "v_xor_b32"
            | "v_and_or_b32"
            | "v_or3_b32"
            | "v_xor3_b32"
            | "v_lshlrev_b32"
            | "v_lshrrev_b32"
            | "v_ashrrev_i32"
            | "v_lshl_add_u32"
            | "v_lshl_or_b32"
            | "v_add_lshl_u32"
            | "v_add3_u32"
            | "v_bfe_u32"
            | "v_bfe_i32"
            | "v_bfi_b32"
            | "v_min_u32"
            | "v_max_u32"
            | "v_min_i32"
            | "v_max_i32"
            | "v_med3_u32"
            | "v_med3_i32"
            | "v_add_f32"
            | "v_sub_f32"
            | "v_subrev_f32"
            | "v_mul_f32"
            | "v_mul_legacy_f32"
            | "v_fma_f32"
            | "v_fmac_f32"
            | "v_min_f32"
            | "v_max_f32"
            | "v_cvt_u32_f32"
            | "v_cvt_i32_f32"
            | "v_cvt_f32_u32"
            | "v_cvt_f32_i32"
            | "v_floor_f32"
            | "v_ceil_f32"
            | "v_trunc_f32"
    ) || name.starts_with("v_cmp_")
}

/// Forward threadgroup-uniformity + post-dominator control-dependence fixed-point over IR.
///
/// A value in the returned set is mathematically proven identical across ALL threads in
/// the mesh threadgroup (all waves, not merely one Wave32/Wave64).
fn compute_group_uniform<S: std::hash::BuildHasher>(
    p: &Program,
    io: &Io,
    params: &HashMap<Value, (usize, u32), S>,
    all_lanes: &[bool],
    order: &[usize],
    reachable: &[bool],
    ipdom: &[usize],
) -> (HashSet<Value>, Vec<bool>) {
    let nb = p.blocks.len();
    let vexit = nb;
    let io_inputs: HashMap<Value, Input> = io.inputs.iter().copied().collect();

    let mut uniform: HashSet<Value> = HashSet::new();
    let mut uniform_masks: HashSet<Value> = HashSet::new();

    // Seed group-uniform entry inputs (NEVER MergedWaveInfo, GroupInfo, or ThreadIdInGroup!).
    for &(reg, v) in &p.inputs {
        let is_u = match reg {
            Reg::S(_) if params.contains_key(&v) => true,
            Reg::S(n) => match io_inputs.get(&v) {
                Some(Input::GroupId(_)) => true,
                Some(_) => false,
                None => {
                    (n <= 105 && io.initialized_sgprs.is_some_and(|k| n >= k))
                        || n >= crate::ir::PARKED
                }
            },
            Reg::V(_) => match io_inputs.get(&v) {
                Some(Input::MeshGroup) => true,
                Some(_) => false,
                None => true, // uninitialized VGPRs read as constant 0
            },
            Reg::Scc => false,
        };
        if is_u {
            uniform.insert(v);
        }
    }

    let mut block_divergent = vec![false; nb];
    let mark_div_region = |br_blk: usize, div: &mut [bool]| {
        let stop = ipdom[br_blk];
        let mut work = Vec::new();
        for &s in p.blocks[br_blk].exit.successors().iter() {
            if reachable[s] && s != stop && s != vexit && !div[s] {
                div[s] = true;
                work.push(s);
            }
        }
        while let Some(u) = work.pop() {
            for &s in p.blocks[u].exit.successors().iter() {
                if reachable[s] && s != stop && s != vexit && !div[s] {
                    div[s] = true;
                    work.push(s);
                }
            }
        }
    };

    for _round in 0..16 {
        // Recompute divergent blocks from current proven uniform branch conditions.
        block_divergent.fill(false);
        for &b in order {
            if !all_lanes[b] {
                block_divergent[b] = true;
            }
        }
        for &b in order {
            if !matches!(p.blocks[b].exit, Exit::Branch { .. }) {
                continue;
            }
            let br_uniform = !block_divergent[b]
                && p.blocks[b]
                    .insts
                    .last()
                    .is_some_and(|inst| match inst.name() {
                        "s_cbranch_scc0" | "s_cbranch_scc1" => {
                            inst.read(Reg::Scc).is_some_and(|v| uniform.contains(&v))
                        }
                        "s_cbranch_vccz" | "s_cbranch_vccnz" => {
                            let lo_ok = inst
                                .read(Reg::S(VCC))
                                .is_some_and(|v| uniform_masks.contains(&v));
                            let hi_ok = !p.wave64
                                || inst
                                    .read(Reg::S(VCC + 1))
                                    .is_some_and(|v| uniform_masks.contains(&v));
                            lo_ok && hi_ok
                        }
                        _ => false,
                    });
            if !br_uniform {
                mark_div_region(b, &mut block_divergent);
            }
        }

        let prev_u = uniform.len();
        let prev_m = uniform_masks.len();

        for &b in order {
            if block_divergent[b] || !all_lanes[b] {
                continue;
            }

            // Phis in a non-divergent all-lane block are uniform if all reachable preds are
            // non-divergent and every non-self incoming value is uniform.
            for phi in &p.blocks[b].phis {
                if uniform.contains(&phi.value) {
                    continue;
                }
                let mut any_non_self = false;
                let mut all_ok = true;
                let mut all_mask = true;
                for (&arg, &pred_b) in phi.args.iter().zip(&p.blocks[b].preds) {
                    if !reachable[pred_b] {
                        continue;
                    }
                    if block_divergent[pred_b] {
                        all_ok = false;
                        break;
                    }
                    if arg == phi.value {
                        continue;
                    }
                    any_non_self = true;
                    if !uniform.contains(&arg) {
                        all_ok = false;
                        break;
                    }
                    all_mask &= uniform_masks.contains(&arg);
                }
                if all_ok && any_non_self {
                    uniform.insert(phi.value);
                    if all_mask {
                        uniform_masks.insert(phi.value);
                    }
                }
            }

            for inst in &p.blocks[b].insts {
                let name = inst.name();
                if inst.writes.is_empty() {
                    continue;
                }
                let mut writes_uniform = false;
                let mut writes_mask = false;

                match &inst.fields {
                    Fields::Sop { src, .. } => {
                        if name == "s_cselect_b64" {
                            // `s_cselect_b64 dst, exec, 0` (or `0, exec`) converts uniform SCC
                            // into a threadgroup-uniform full-wave mask.
                            let scc_ok = inst.read(Reg::Scc).is_some_and(|v| uniform.contains(&v));
                            let exec_zero = src.len() == 2
                                && src.iter().all(|op| {
                                    matches!(
                                        op,
                                        Operand::Scalar { code, .. } if *code == EXEC
                                    ) || const_u32(op).is_some()
                                });
                            if scc_ok && exec_zero {
                                writes_uniform = true;
                                writes_mask = true;
                            }
                        } else if matches!(
                            name,
                            "s_or_b64"
                                | "s_and_b64"
                                | "s_xor_b64"
                                | "s_andn2_b64"
                                | "s_not_b64"
                                | "s_mov_b64"
                        ) {
                            let all_mask_src = src.iter().all(|op| match *op {
                                Operand::Const(c) if c <= 248 => true,
                                Operand::Literal(_) => true,
                                Operand::Scalar { code, .. } if code == EXEC => true,
                                Operand::Scalar { code, dwords } => (0..dwords).all(|k| {
                                    inst.read(Reg::S(code + k))
                                        .is_some_and(|v| uniform_masks.contains(&v))
                                }),
                                _ => false,
                            });
                            if all_mask_src {
                                writes_uniform = true;
                                writes_mask = true;
                            } else if is_pure_uniform_sop(name)
                                && inst.reads.iter().all(|&(r, v)| {
                                    !matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1)
                                        && uniform.contains(&v)
                                })
                            {
                                writes_uniform = true;
                            }
                        } else if is_pure_uniform_sop(name) {
                            writes_uniform = inst.reads.iter().all(|&(r, v)| {
                                !matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1)
                                    && uniform.contains(&v)
                            });
                        }
                    }
                    Fields::Smem { .. } => {
                        if (name.starts_with("s_load_") || name.starts_with("s_buffer_load_"))
                            && inst.reads.iter().all(|&(_, v)| uniform.contains(&v))
                        {
                            writes_uniform = true;
                        }
                    }
                    Fields::Valu(v) => {
                        if is_pure_uniform_valu(name) {
                            if name == "v_cndmask_b32" {
                                // `v_cndmask_b32 dst, src0, src1, mask`: src[0], src[1] uniform
                                // AND src[2] (mask) is a group-uniform mask!
                                let ok = v.src.len() >= 3
                                    && operand_is_uniform(inst, &v.src[0], &uniform)
                                    && operand_is_uniform(inst, &v.src[1], &uniform)
                                    && match v.src[2] {
                                        Operand::Scalar { code, dwords } => (0..dwords).all(|k| {
                                            inst.read(Reg::S(code + k))
                                                .is_some_and(|m| uniform_masks.contains(&m))
                                        }),
                                        _ => false,
                                    };
                                writes_uniform = ok;
                            } else {
                                let ok = v
                                    .src
                                    .iter()
                                    .all(|op| operand_is_uniform(inst, op, &uniform));
                                if ok {
                                    writes_uniform = true;
                                    if name.starts_with("v_cmp_") {
                                        writes_mask = true;
                                    }
                                }
                            }
                        }
                    }
                    Fields::Buffer {
                        addr,
                        rsrc,
                        soffset,
                        offen,
                        idxen,
                        lds,
                        ..
                    } => {
                        if name.starts_with("buffer_load_")
                            && !*lds
                            && operand_is_uniform(inst, rsrc, &uniform)
                            && operand_is_uniform(inst, soffset, &uniform)
                            && (!(*offen || *idxen) || operand_is_uniform(inst, addr, &uniform))
                        {
                            writes_uniform = true;
                        }
                    }
                    _ => {}
                }

                if writes_uniform {
                    for &(reg, val) in &inst.writes {
                        if !matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                            uniform.insert(val);
                            if writes_mask && matches!(reg, Reg::S(_)) {
                                uniform_masks.insert(val);
                            }
                        }
                    }
                }
            }
        }

        if uniform.len() == prev_u && uniform_masks.len() == prev_m {
            break;
        }
    }

    (uniform, block_divergent)
}

/// Peels pure 32-bit scalar moves (`s_mov_b32`, `s_movk_i32`) to resolve an operand or value.
fn peel_s_mov(p: &Program, def_inst: &HashMap<Value, Site>, mut v: Value) -> CountSource {
    for _ in 0..8 {
        let Some(&(bi, ii)) = def_inst.get(&v) else {
            return CountSource::Value(v);
        };
        let inst = &p.blocks[bi].insts[ii];
        match (inst.name(), &inst.fields) {
            ("s_movk_i32", Fields::Sop { imm: Some(k), .. }) => {
                return CountSource::Const((*k as i16) as u32);
            }
            ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                if let Some(k) = const_u32(&src[0]) {
                    return CountSource::Const(k);
                }
                if let Some(prev) = read_operand_val(inst, &src[0]) {
                    v = prev;
                    continue;
                }
                return CountSource::Value(v);
            }
            _ => return CountSource::Value(v),
        }
    }
    CountSource::Value(v)
}

/// Attempts to recognize `v = s_lshl_b32(src, 12)` and return `CountSource` for `src`.
fn match_shl12(
    p: &Program,
    def_inst: &HashMap<Value, Site>,
    op: &Operand,
    inst: &Inst,
) -> Option<CountSource> {
    if let Some(k) = const_u32(op) {
        return (k & 0xFFF == 0).then_some(CountSource::Const((k >> 12) & 0xFFF));
    }
    let val = read_operand_val(inst, op)?;
    let CountSource::Value(peeled) = peel_s_mov(p, def_inst, val) else {
        return None;
    };
    let &(bi, ii) = def_inst.get(&peeled)?;
    let def = &p.blocks[bi].insts[ii];
    if def.name() != "s_lshl_b32" {
        return None;
    }
    let Fields::Sop { src, .. } = &def.fields else {
        return None;
    };
    if src.len() != 2 || const_u32(&src[1]) != Some(12) {
        return None;
    }
    if let Some(k) = const_u32(&src[0]) {
        Some(CountSource::Const(k & 0xFFF))
    } else {
        let inner = read_operand_val(def, &src[0])?;
        Some(peel_s_mov(p, def_inst, inner))
    }
}

/// Unpacks `(verts, prims)` from `m0_val` fed to `s_sendmsg(MSG_GS_ALLOC_REQ)`.
fn unpack_m0_counts(
    p: &Program,
    def_inst: &HashMap<Value, Site>,
    m0_val: Value,
) -> (CountSource, CountSource) {
    match peel_s_mov(p, def_inst, m0_val) {
        CountSource::Const(k) => (
            CountSource::Const(k & 0xFFF),
            CountSource::Const((k >> 12) & 0xFFF),
        ),
        CountSource::Value(packed) => {
            if let Some(&(bi, ii)) = def_inst.get(&packed) {
                let inst = &p.blocks[bi].insts[ii];
                if matches!(inst.name(), "s_or_b32" | "s_add_u32" | "s_add_i32")
                    && let Fields::Sop { src, .. } = &inst.fields
                    && src.len() == 2
                {
                    let to_count = |op: &Operand| -> Option<CountSource> {
                        if let Some(k) = const_u32(op) {
                            Some(CountSource::Const(k & 0xFFF))
                        } else {
                            let val = read_operand_val(inst, op)?;
                            Some(peel_s_mov(p, def_inst, val))
                        }
                    };
                    if let Some(prims) = match_shl12(p, def_inst, &src[0], inst)
                        && let Some(verts) = to_count(&src[1])
                    {
                        return (verts, prims);
                    }
                    if let Some(prims) = match_shl12(p, def_inst, &src[1], inst)
                        && let Some(verts) = to_count(&src[0])
                    {
                        return (verts, prims);
                    }
                }
            }
            (
                CountSource::Packed {
                    m0: packed,
                    shift: 0,
                },
                CountSource::Packed {
                    m0: packed,
                    shift: 12,
                },
            )
        }
        CountSource::Packed { .. } => unreachable!(),
    }
}

/// Returns `Some((orig_count, inv_mask_lo))` when `val` matches the Scarlett NGG clamp
/// `v_readfirstlane_b32(v_cndmask_b32(orig_count, 1, inv_mask))`.
fn match_invalid_fallback_one(
    p: &Program,
    def_inst: &HashMap<Value, Site>,
    src: CountSource,
) -> Option<(Value, Value)> {
    let CountSource::Value(v) = src else {
        return None;
    };
    let &(rbi, rii) = def_inst.get(&v)?;
    let rfl = &p.blocks[rbi].insts[rii];
    if rfl.name() != "v_readfirstlane_b32" {
        return None;
    }
    let Fields::Valu(rv) = &rfl.fields else {
        return None;
    };
    let cnd_val = read_operand_val(rfl, rv.src.first()?)?;
    let &(cbi, cii) = def_inst.get(&cnd_val)?;
    let cnd = &p.blocks[cbi].insts[cii];
    if cnd.name() != "v_cndmask_b32" {
        return None;
    }
    let Fields::Valu(cv) = &cnd.fields else {
        return None;
    };
    if cv.src.len() < 3 || const_u32(&cv.src[1]) != Some(1) {
        return None;
    }
    let orig = read_operand_val(cnd, &cv.src[0])?;
    let mask_lo = match cv.src[2] {
        Operand::Scalar { code, .. } => cnd.read(Reg::S(code))?,
        _ => return None,
    };
    Some((orig, mask_lo))
}

/// Checks if `val` computes the mesh shader's flat thread index `0..threads`
/// (`v_lshl_add_u32(wave_id, 6, mbcnt)` or `v_mbcnt_*` when `threads <= 64` or `ThreadIdInGroup(0)`).
fn is_mesh_flat_thread(
    p: &Program,
    io_inputs: &HashMap<Value, Input>,
    def_inst: &HashMap<Value, Site>,
    val: Value,
    threads: u32,
) -> bool {
    if matches!(io_inputs.get(&val), Some(Input::ThreadIdInGroup(0))) {
        return true;
    }
    let Some(&(bi, ii)) = def_inst.get(&val) else {
        return false;
    };
    let inst = &p.blocks[bi].insts[ii];
    let name = inst.name();
    if name == "v_mbcnt_lo_u32_b32" || name == "v_mbcnt_hi_u32_b32" {
        return threads <= 64;
    }
    if name == "v_lshl_add_u32"
        && let Fields::Valu(v) = &inst.fields
        && v.src.len() == 3
        && const_u32(&v.src[1]).is_some_and(|sh| sh == 5 || sh == 6)
        && let Some(lo_val) = read_operand_val(inst, &v.src[2])
        && let Some(&(mbi, mii)) = def_inst.get(&lo_val)
    {
        let mname = p.blocks[mbi].insts[mii].name();
        return mname == "v_mbcnt_hi_u32_b32" || mname == "v_mbcnt_lo_u32_b32";
    }
    false
}

/// Checks if `mask_lo` (low dword of a 64-bit mask) equals `s_xor_b64(inv_lo, -1)` or `s_not_b64(inv_lo)`.
fn is_inverted_mask(
    p: &Program,
    def_inst: &HashMap<Value, Site>,
    mask_lo: Value,
    inv_lo: Value,
) -> bool {
    let Some(&(bi, ii)) = def_inst.get(&mask_lo) else {
        return false;
    };
    let inst = &p.blocks[bi].insts[ii];
    let Fields::Sop { src, .. } = &inst.fields else {
        return false;
    };
    match inst.name() {
        "s_not_b64" if src.len() == 1 => read_operand_val(inst, &src[0]) == Some(inv_lo),
        "s_xor_b64" if src.len() == 2 => {
            (read_operand_val(inst, &src[0]) == Some(inv_lo)
                && const_u32(&src[1]) == Some(u32::MAX))
                || (read_operand_val(inst, &src[1]) == Some(inv_lo)
                    && const_u32(&src[0]) == Some(u32::MAX))
        }
        _ => false,
    }
}

/// Checks whether `inv_lo` is built by OR-ing a condition `s_cmp_lt_u32(limit, s_v)` (with
/// `limit <= max_v`) or `s_cmp_gt_u32(s_v, limit)` so `!inv_lo => s_v <= max_v`.
fn inv_mask_enforces_upper_bound(
    p: &Program,
    def_inst: &HashMap<Value, Site>,
    val: Value,
    target_sv: Value,
    max_v: u32,
    depth: u8,
) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(&(bi, ii)) = def_inst.get(&val) else {
        return false;
    };
    let inst = &p.blocks[bi].insts[ii];
    let name = inst.name();
    match &inst.fields {
        Fields::Sop { src, .. } => match name {
            "s_or_b64" | "s_or_b32" if src.len() == 2 => src.iter().any(|op| {
                read_operand_val(inst, op).is_some_and(|inner| {
                    inv_mask_enforces_upper_bound(p, def_inst, inner, target_sv, max_v, depth - 1)
                })
            }),
            "s_cselect_b64" => inst.read(Reg::Scc).is_some_and(|scc| {
                inv_mask_enforces_upper_bound(p, def_inst, scc, target_sv, max_v, depth - 1)
            }),
            "s_and_b32" if src.len() == 2 => {
                // `s_and_b32 s0, 1, s0`
                let other = if const_u32(&src[0]) == Some(1) {
                    &src[1]
                } else if const_u32(&src[1]) == Some(1) {
                    &src[0]
                } else {
                    return false;
                };
                read_operand_val(inst, other).is_some_and(|inner| {
                    inv_mask_enforces_upper_bound(p, def_inst, inner, target_sv, max_v, depth - 1)
                })
            }
            "s_cmp_eq_u32" if src.len() == 2 => {
                let other = if const_u32(&src[0]) == Some(1) {
                    &src[1]
                } else if const_u32(&src[1]) == Some(1) {
                    &src[0]
                } else {
                    return false;
                };
                read_operand_val(inst, other).is_some_and(|inner| {
                    inv_mask_enforces_upper_bound(p, def_inst, inner, target_sv, max_v, depth - 1)
                })
            }
            "s_cmp_lt_u32" if src.len() == 2 => {
                // `limit < target_sv` with `limit <= max_v`
                let lim = match const_u32(&src[0]) {
                    Some(k) => Some(k),
                    None => read_operand_val(inst, &src[0]).and_then(|v| {
                        match peel_s_mov(p, def_inst, v) {
                            CountSource::Const(k) => Some(k),
                            _ => None,
                        }
                    }),
                };
                lim.is_some_and(|k| k <= max_v)
                    && read_operand_val(inst, &src[1]) == Some(target_sv)
            }
            "s_cmp_gt_u32" if src.len() == 2 => {
                // `target_sv > limit` with `limit <= max_v`
                let lim = match const_u32(&src[1]) {
                    Some(k) => Some(k),
                    None => read_operand_val(inst, &src[1]).and_then(|v| {
                        match peel_s_mov(p, def_inst, v) {
                            CountSource::Const(k) => Some(k),
                            _ => None,
                        }
                    }),
                };
                lim.is_some_and(|k| k <= max_v)
                    && read_operand_val(inst, &src[0]) == Some(target_sv)
            }
            _ => false,
        },
        Fields::Valu(v) => match name {
            "v_readfirstlane_b32" if !v.src.is_empty() => read_operand_val(inst, &v.src[0])
                .is_some_and(|inner| {
                    inv_mask_enforces_upper_bound(p, def_inst, inner, target_sv, max_v, depth - 1)
                }),
            "v_cndmask_b32"
                if v.src.len() >= 3
                    && const_u32(&v.src[0]) == Some(0)
                    && const_u32(&v.src[1]) == Some(1) =>
            {
                read_operand_val(inst, &v.src[2]).is_some_and(|inner| {
                    inv_mask_enforces_upper_bound(p, def_inst, inner, target_sv, max_v, depth - 1)
                })
            }
            _ => false,
        },
        _ => false,
    }
}

/// Returns `true` iff `val` statically evaluates to a word with bit 31 set (`0x8000_0000`).
fn is_always_culled_prim(p: &Program, def_inst: &HashMap<Value, Site>, val: Value) -> bool {
    let Some(&(bi, ii)) = def_inst.get(&val) else {
        return false;
    };
    let inst = &p.blocks[bi].insts[ii];
    match (inst.name(), &inst.fields) {
        ("v_bfrev_b32", Fields::Valu(v)) => v
            .src
            .first()
            .and_then(const_u32)
            .is_some_and(|k| k.reverse_bits() & 0x8000_0000 != 0),
        ("v_mov_b32", Fields::Valu(v)) => v
            .src
            .first()
            .and_then(const_u32)
            .is_some_and(|k| k & 0x8000_0000 != 0),
        ("s_mov_b32", Fields::Sop { src, .. }) => src
            .first()
            .and_then(const_u32)
            .is_some_and(|k| k & 0x8000_0000 != 0),
        _ => false,
    }
}

/// Checks whether `val` is `v_cndmask_b32(orig, 0x8000_0000, oob_mask)` where `oob_mask`
/// ORs unsigned comparisons proving all 3 10-bit corners (`0..10`, `10..20`, `20..30`) of
/// `orig` are `< s_v` whenever bit 31 is clear.
fn is_corner_checked_against(
    p: &Program,
    def_inst: &HashMap<Value, Site>,
    val: Value,
    s_v: Value,
) -> bool {
    let Some(&(bi, ii)) = def_inst.get(&val) else {
        return false;
    };
    let inst = &p.blocks[bi].insts[ii];
    if inst.name() != "v_cndmask_b32" {
        return false;
    }
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    if v.src.len() < 3 || const_u32(&v.src[1]) != Some(0x8000_0000) {
        return false;
    }
    let Some(orig) = read_operand_val(inst, &v.src[0]) else {
        return false;
    };
    let Some(mask_lo) = read_operand_val(inst, &v.src[2]) else {
        return false;
    };

    // Collect bitmask of corners `{0, 1, 2}` OR'd into `mask_lo`.
    fn collect_corners(
        p: &Program,
        def_inst: &HashMap<Value, Site>,
        mval: Value,
        orig: Value,
        s_v: Value,
        depth: u8,
    ) -> u8 {
        if depth == 0 {
            return 0;
        }
        let Some(&(mbi, mii)) = def_inst.get(&mval) else {
            return 0;
        };
        let min = &p.blocks[mbi].insts[mii];
        match (min.name(), &min.fields) {
            ("s_or_b64" | "s_or_b32", Fields::Sop { src, .. }) if src.len() == 2 => {
                let a = read_operand_val(min, &src[0])
                    .map_or(0, |x| collect_corners(p, def_inst, x, orig, s_v, depth - 1));
                let b = read_operand_val(min, &src[1])
                    .map_or(0, |x| collect_corners(p, def_inst, x, orig, s_v, depth - 1));
                a | b
            }
            ("v_cmp_le_u32" | "v_cmp_ge_u32", Fields::Valu(cv)) if cv.src.len() == 2 => {
                // `s_v <= corner` (v_cmp_le_u32 s_v, corner) or `corner >= s_v` (v_cmp_ge_u32 corner, s_v)
                let corner_op = if min.name() == "v_cmp_le_u32"
                    && read_operand_val(min, &cv.src[0]) == Some(s_v)
                {
                    &cv.src[1]
                } else if min.name() == "v_cmp_ge_u32"
                    && read_operand_val(min, &cv.src[1]) == Some(s_v)
                {
                    &cv.src[0]
                } else {
                    return 0;
                };
                let Some(cval) = read_operand_val(min, corner_op) else {
                    return 0;
                };
                let Some(&(cbi, cii)) = def_inst.get(&cval) else {
                    return 0;
                };
                let cin = &p.blocks[cbi].insts[cii];
                match (cin.name(), &cin.fields) {
                    ("v_and_b32", Fields::Valu(av)) if av.src.len() == 2 => {
                        let ok = (const_u32(&av.src[0]) == Some(0x3FF)
                            && read_operand_val(cin, &av.src[1]) == Some(orig))
                            || (const_u32(&av.src[1]) == Some(0x3FF)
                                && read_operand_val(cin, &av.src[0]) == Some(orig));
                        if ok { 0b001 } else { 0 }
                    }
                    ("v_bfe_u32", Fields::Valu(bv)) if bv.src.len() == 3 => {
                        if read_operand_val(cin, &bv.src[0]) != Some(orig)
                            || const_u32(&bv.src[2]) != Some(10)
                        {
                            return 0;
                        }
                        match const_u32(&bv.src[1]) {
                            Some(0) => 0b001,
                            Some(10) => 0b010,
                            Some(20) => 0b100,
                            _ => 0,
                        }
                    }
                    _ => 0,
                }
            }
            _ => 0,
        }
    }

    collect_corners(p, def_inst, mask_lo, orig, s_v, 6) == 0b111
}

/// Checks if a block `b` checks `s_p > flat` (or `flat < s_p`) AND optionally `&& !inv_lo`
/// via `s_and_saveexec_b64` + `s_cbranch_execz` (or `v_cmpx_gt_u32` + `s_cbranch_execz`),
/// returning the `Some(body_block)` entered by lanes `flat < s_p` (and `!inv_lo`).
fn match_prim_guard_block(
    p: &Program,
    io_inputs: &HashMap<Value, Input>,
    def_inst: &HashMap<Value, Site>,
    b: usize,
    s_p: Value,
    inv_lo: Option<Value>,
    threads: u32,
) -> Option<usize> {
    let Exit::Branch { not_taken, .. } = p.blocks[b].exit else {
        return None;
    };
    let last = p.blocks[b].insts.last()?;
    if last.name() != "s_cbranch_execz" {
        return None;
    }
    let exec_lo = last.read(Reg::S(EXEC))?;
    let &(ebi, eii) = def_inst.get(&exec_lo)?;
    if ebi != b {
        return None;
    }
    let set_exec = &p.blocks[ebi].insts[eii];

    let is_flat_lt_sp = |cmp_val: Value| -> bool {
        let Some(&(cbi, cii)) = def_inst.get(&cmp_val) else {
            return false;
        };
        let cin = &p.blocks[cbi].insts[cii];
        let Fields::Valu(cv) = &cin.fields else {
            return false;
        };
        if cv.src.len() != 2 {
            return false;
        }
        match cin.name() {
            "v_cmp_gt_u32" | "v_cmpx_gt_u32" => {
                read_operand_val(cin, &cv.src[0]) == Some(s_p)
                    && read_operand_val(cin, &cv.src[1])
                        .is_some_and(|fv| is_mesh_flat_thread(p, io_inputs, def_inst, fv, threads))
            }
            "v_cmp_lt_u32" | "v_cmpx_lt_u32" => {
                read_operand_val(cin, &cv.src[1]) == Some(s_p)
                    && read_operand_val(cin, &cv.src[0])
                        .is_some_and(|fv| is_mesh_flat_thread(p, io_inputs, def_inst, fv, threads))
            }
            _ => false,
        }
    };

    if let Some(inv) = inv_lo {
        // Expect `s_and_saveexec_b64 ..., cond` where `cond = s_and_b64(v_cmp_gt_u32(s_p, flat), !inv)`.
        if set_exec.name() != "s_and_saveexec_b64" {
            return None;
        }
        let Fields::Sop { src, .. } = &set_exec.fields else {
            return None;
        };
        let cond_val = read_operand_val(set_exec, src.first()?)?;
        let &(abi, aii) = def_inst.get(&cond_val)?;
        let and_in = &p.blocks[abi].insts[aii];
        if and_in.name() != "s_and_b64" {
            return None;
        }
        let Fields::Sop { src: asrc, .. } = &and_in.fields else {
            return None;
        };
        if asrc.len() != 2 {
            return None;
        }
        let a0 = read_operand_val(and_in, &asrc[0])?;
        let a1 = read_operand_val(and_in, &asrc[1])?;
        let ok = (is_flat_lt_sp(a0) && is_inverted_mask(p, def_inst, a1, inv))
            || (is_flat_lt_sp(a1) && is_inverted_mask(p, def_inst, a0, inv));
        ok.then_some(not_taken)
    } else {
        // Direct `v_cmpx_gt_u32 exec, s_p, flat` or `s_and_saveexec_b64 ..., v_cmp_gt_u32(s_p, flat)`.
        if set_exec.name() == "v_cmpx_gt_u32" || set_exec.name() == "v_cmpx_lt_u32" {
            return is_flat_lt_sp(exec_lo).then_some(not_taken);
        }
        if set_exec.name() == "s_and_saveexec_b64"
            && let Fields::Sop { src, .. } = &set_exec.fields
            && let Some(cond_val) = src.first().and_then(|op| read_operand_val(set_exec, op))
        {
            return is_flat_lt_sp(cond_val).then_some(not_taken);
        }
        None
    }
}

/// Analyzes a console mesh shader IR and builds a sound [`DynamicMeshPlan`] when
/// threadgroup-uniform dynamic vertex/primitive counts can be proven; returns `None`
/// to fall back unchanged to the fixed-max prologue + pre-cull path.
#[allow(clippy::too_many_arguments)]
pub(super) fn analyze<
    S1: std::hash::BuildHasher,
    S2: std::hash::BuildHasher,
    S3: std::hash::BuildHasher,
>(
    p: &Program,
    io: &Io,
    params: &HashMap<Value, (usize, u32), S1>,
    exports: &HashMap<Site, &Export, S2>,
    bad: &HashMap<Value, &'static str, S3>,
    all_lanes: &[bool],
    ms: &MeshIo,
) -> Option<DynamicMeshPlan> {
    if ms.topology != 2 || ms.threads > 128 || ms.max_vertices > 256 || ms.max_primitives > 256 {
        return None;
    }
    let nb = p.blocks.len();
    if nb == 0 || all_lanes.len() != nb {
        return None;
    }

    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; nb];
    for (n, &b) in order.iter().enumerate() {
        index[b] = n;
    }
    let reachable: Vec<bool> = index.iter().map(|&idx| idx != usize::MAX).collect();
    let idom = crate::ir::idoms(&p.blocks, &order, &index);
    let ipdom = post_dominators(p, &reachable)?;

    // Require EXACTLY ONE reachable `s_sendmsg(MSG_GS_ALLOC_REQ)`.
    let mut alloc_sites: Vec<Site> = Vec::new();
    for &b in &order {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if inst.name() == "s_sendmsg"
                && matches!(inst.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
            {
                alloc_sites.push((b, i));
            }
        }
    }
    if alloc_sites.len() != 1 {
        return None;
    }
    let (alloc_blk, alloc_idx) = alloc_sites[0];
    let m0_val = p.blocks[alloc_blk].insts[alloc_idx].read(Reg::S(M0))?;

    // Index all reachable definitions.
    let mut def_inst: HashMap<Value, Site> = HashMap::new();
    let mut def_phi: HashMap<Value, (usize, usize)> = HashMap::new();
    for &b in &order {
        for (pi, phi) in p.blocks[b].phis.iter().enumerate() {
            def_phi.insert(phi.value, (b, pi));
        }
        for (ii, inst) in p.blocks[b].insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                def_inst.insert(w, (b, ii));
            }
        }
    }

    let (verts, prims) = unpack_m0_counts(p, &def_inst, m0_val);

    // Compute natural loops via back-edges `latch -> hdr` with `dominates(hdr, latch)`.
    let mut in_loop = vec![false; nb];
    for &latch in &order {
        for &hdr in p.blocks[latch].exit.successors().iter() {
            if reachable[hdr] && dominates(&idom, hdr, latch) {
                let mut members = vec![false; nb];
                members[hdr] = true;
                let mut work = Vec::new();
                if !members[latch] {
                    members[latch] = true;
                    work.push(latch);
                }
                while let Some(u) = work.pop() {
                    for &pred_b in &p.blocks[u].preds {
                        if reachable[pred_b] && !members[pred_b] {
                            members[pred_b] = true;
                            work.push(pred_b);
                        }
                    }
                }
                for (bi, &m) in members.iter().enumerate() {
                    if m {
                        in_loop[bi] = true;
                    }
                }
            }
        }
    }

    let (group_uniform, block_divergent) =
        compute_group_uniform(p, io, params, all_lanes, &order, &reachable, &ipdom);

    let check_source = |src: CountSource| -> Option<(usize, usize)> {
        match src {
            CountSource::Const(_) => Some((0, 0)),
            CountSource::Value(v) | CountSource::Packed { m0: v, .. } => {
                if bad.contains_key(&v) || !group_uniform.contains(&v) {
                    return None;
                }
                if let Some(&(bi, ii)) = def_inst.get(&v) {
                    Some((bi, ii + 1))
                } else if let Some(&(bi, _)) = def_phi.get(&v) {
                    Some((bi, 0))
                } else {
                    // Entry input register.
                    Some((0, 0))
                }
            }
        }
    };

    let (vb, vi) = check_source(verts)?;
    let (pb, pi) = check_source(prims)?;
    let (emit_blk, min_inst_after) = if vb == pb {
        (vb, vi.max(pi))
    } else if dominates(&idom, vb, pb) {
        (pb, pi)
    } else if dominates(&idom, pb, vb) {
        (vb, vi)
    } else {
        return None;
    };

    // Emission block MUST be threadgroup-uniform, outside loops, and reached on EVERY
    // terminating path from entry `0`.
    if !reachable[emit_blk]
        || !all_lanes[emit_blk]
        || block_divergent[emit_blk]
        || in_loop[emit_blk]
        || !on_all_paths_to_end(p, &reachable, 0, emit_blk)
    {
        return None;
    }

    // Verify `emit_at` strictly precedes/dominates EVERY reachable export in the program.
    let mut same_blk_first_export: Option<usize> = None;
    let mut prim_export_sites: Vec<(Site, &Export)> = Vec::new();
    for (&(eb, ei), &exp) in exports {
        if !reachable[eb] {
            continue;
        }
        if eb == emit_blk {
            if ei < min_inst_after {
                return None;
            }
            same_blk_first_export = Some(same_blk_first_export.map_or(ei, |cur| cur.min(ei)));
        } else if !dominates(&idom, emit_blk, eb) {
            return None;
        }
        if exp.target == Target::Primitive {
            prim_export_sites.push(((eb, ei), exp));
        }
    }

    let emit_at = match same_blk_first_export {
        Some(_) => EmitPoint::BeforeInst {
            block: emit_blk,
            inst_idx: min_inst_after,
        },
        None => EmitPoint::BlockEnd(emit_blk),
    };

    // Level B + C: prove total primitive coverage (PreCullMode::Skip) & per-site corner checks.
    let io_inputs: HashMap<Value, Input> = io.inputs.iter().copied().collect();
    let split = match_invalid_fallback_one(p, &def_inst, verts)
        .zip(match_invalid_fallback_one(p, &def_inst, prims))
        .and_then(|((s_v, inv_v), (s_p, inv_p))| (inv_v == inv_p).then_some((s_v, s_p, inv_v)));

    let has_prim_export_in =
        |blk: usize| -> bool { prim_export_sites.iter().any(|&((eb, _), _)| eb == blk) };

    let mut pre_cull = PreCullMode::DynamicOnce;
    let mut checked_sv: Option<Value> = None;

    if let Some((s_v, s_p, inv_lo)) = split {
        // Check `B_invalid`: lane-0 `alloc_blk` (reached from a `v0 == 0` guard block that
        // executes on every path from `emit_blk` to `End`) branches on `s_andn2_b64 vcc, exec, inv`
        // so its `not_taken` block executes `exp prim` whenever `inv` holds.
        let alloc_pred_ok = p.blocks[alloc_blk].preds.len() == 1
            && {
                let guard_blk = p.blocks[alloc_blk].preds[0];
                on_all_paths_to_end(p, &reachable, emit_blk, guard_blk)
                && p.blocks[guard_blk].insts.last().is_some_and(|br| {
                    br.name() == "s_cbranch_execz"
                        && br.read(Reg::S(EXEC)).and_then(|ev| def_inst.get(&ev)).is_some_and(
                            |&(cbi, cii)| {
                                let cmpx = &p.blocks[cbi].insts[cii];
                                cmpx.name() == "v_cmpx_eq_u32"
                                    && matches!(
                                        &cmpx.fields,
                                        Fields::Valu(cv)
                                            if cv.src.len() == 2
                                                && ((const_u32(&cv.src[0]) == Some(0)
                                                    && read_operand_val(cmpx, &cv.src[1])
                                                        .is_some_and(|fv| is_mesh_flat_thread(
                                                            p, &io_inputs, &def_inst, fv, ms.threads
                                                        )))
                                                    || (const_u32(&cv.src[1]) == Some(0)
                                                        && read_operand_val(cmpx, &cv.src[0])
                                                            .is_some_and(|fv| is_mesh_flat_thread(
                                                                p, &io_inputs, &def_inst, fv, ms.threads
                                                            ))))
                                    )
                            },
                        )
                })
            };
        let b_invalid_ok = alloc_pred_ok
            && match p.blocks[alloc_blk].exit {
                Exit::Branch { not_taken, .. } => {
                    has_prim_export_in(not_taken)
                        && p.blocks[alloc_blk].insts.last().is_some_and(|br| {
                            br.name() == "s_cbranch_vccnz"
                                && br
                                    .read(Reg::S(VCC))
                                    .and_then(|vv| def_inst.get(&vv))
                                    .is_some_and(|&(abi, aii)| {
                                        let an = &p.blocks[abi].insts[aii];
                                        an.name() == "s_andn2_b64"
                                            && matches!(
                                                &an.fields,
                                                Fields::Sop { src, .. }
                                                    if src.len() == 2
                                                        && read_operand_val(an, &src[1])
                                                            == Some(inv_lo)
                                            )
                                    })
                        })
                }
                _ => false,
            };

        // Check `B_prim`: a guard block on every path from `emit_blk` to `End` enters a body
        // block on `flat < s_p && !inv_lo` that unconditionally executes `exp prim`.
        let b_prim_ok = order.iter().any(|&gb| {
            on_all_paths_to_end(p, &reachable, emit_blk, gb)
                && match_prim_guard_block(
                    p,
                    &io_inputs,
                    &def_inst,
                    gb,
                    s_p,
                    Some(inv_lo),
                    ms.threads,
                )
                .is_some_and(has_prim_export_in)
        });

        if b_invalid_ok && b_prim_ok {
            pre_cull = PreCullMode::Skip;
        }
        if ms.max_vertices <= ms.threads
            && inv_mask_enforces_upper_bound(p, &def_inst, inv_lo, s_v, ms.max_vertices, 10)
        {
            checked_sv = Some(s_v);
        }
    } else if let CountSource::Value(s_p) = prims {
        // Direct non-split pattern: `B_prim` guarded only by `flat < s_p` on every path to `End`.
        let direct_ok = order.iter().any(|&gb| {
            on_all_paths_to_end(p, &reachable, emit_blk, gb)
                && match_prim_guard_block(p, &io_inputs, &def_inst, gb, s_p, None, ms.threads)
                    .is_some_and(has_prim_export_in)
        });
        if direct_ok {
            pre_cull = PreCullMode::Skip;
        }
    } else if let CountSource::Const(kp) = prims
        && kp <= ms.threads
        && prim_export_sites
            .iter()
            .any(|&((eb, _), _)| all_lanes[eb] && on_all_paths_to_end(p, &reachable, emit_blk, eb))
    {
        pre_cull = PreCullMode::Skip;
    }

    // Per-site corner check classification.
    let mut prim_checks = HashMap::with_capacity(prim_export_sites.len());
    for (site, exp) in prim_export_sites {
        let mode = match exp.values[0] {
            Some(v) if is_always_culled_prim(p, &def_inst, v) => PrimCheckMode::AlwaysCulled,
            Some(v)
                if checked_sv.is_some_and(|sv| is_corner_checked_against(p, &def_inst, v, sv)) =>
            {
                PrimCheckMode::AlreadyChecked
            }
            _ => PrimCheckMode::CheckDynamic,
        };
        prim_checks.insert(site, mode);
    }

    Some(DynamicMeshPlan {
        emit_at,
        verts,
        prims,
        pre_cull,
        prim_checks,
    })
}
