//! Automatic clean-room RDNA2 BVH walk recognizer for Xbox Series inline ray tracing.
//!
//! Anchors on `image_bvh64_intersect_ray` and `image_bvh_intersect_ray` instructions
//! in decoded RDNA2 SSA IR, recovers walk spans, ray inputs, TLAS view bindings,
//! flags/masks, candidate evaluation bodies, pass-cap aborts, and committed-hit
//! outputs/field loads, and emits standard [`super::sites::Site`] descriptors
//! validated strictly by [`super::sites`]'s existing BDD soundness prover.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::NativeProgram;
use crate::gfx10::{Fields, Operand, Valu};
use crate::ir::{self, EXEC, Exit, Inst, Program, Reg, Value};
use crate::native::RootType;
use crate::resource::{self, Address, Resources};

use super::sites::{
    Body, Commit, Field, FlagsSpec, LdsInit, Meaning, PassCap, RF_ACCEPT_FIRST_HIT, RF_CULL_BACK,
    RF_CULL_FRONT, RF_CULL_NON_OPAQUE, RF_FORCE_NON_OPAQUE, RF_FORCE_OPAQUE, Site, Tmin, ValSrc,
};

/// Auto-recognized BVH walk substitution proposal for a compute shader.
#[derive(Debug, Clone)]
pub(crate) struct Recognized {
    pub sites: Vec<Site>,
    pub lds_init: Option<LdsInit>,
    pub pos_gadgets: Vec<super::positions_gadget::PositionGadget>,
}

/// Precomputed SSA def-use and CFG dominator/loop metadata for `prog`.
struct Analysis<'a> {
    prog: &'a Program,
    native: &'a NativeProgram,
    rpo: Vec<usize>,
    rpo_pos: Vec<usize>,
    idom: Vec<usize>,
    loops: Vec<NatLoop>,
    /// Value -> defining `(block, inst_idx)` (`None` for phis and inputs).
    val_def: HashMap<Value, (usize, usize)>,
    /// Value -> defining `(block, phi_idx)`.
    phi_def: HashMap<Value, (usize, usize)>,
    /// Value -> all `(block, inst_idx)` instructions reading it as an operand.
    val_uses: HashMap<Value, Vec<(usize, usize)>>,
    /// Value -> all `(block, phi_idx)` phis referencing it.
    phi_uses: HashMap<Value, Vec<(usize, usize)>>,
    tracked: Option<Resources>,
    scalar_addr: HashMap<(usize, usize), Address>,
}

#[derive(Debug, Clone)]
struct NatLoop {
    header: usize,
    members: Vec<bool>,
    size: usize,
}

impl<'a> Analysis<'a> {
    fn build(native: &'a NativeProgram, prog: &'a Program) -> Self {
        let n = prog.blocks.len();
        let rpo = ir::reverse_postorder(&prog.blocks);
        let mut rpo_pos = vec![usize::MAX; n];
        for (pos, &b) in rpo.iter().enumerate() {
            rpo_pos[b] = pos;
        }
        let idom = ir::idoms(&prog.blocks, &rpo, &rpo_pos);

        let dominates = |anc: usize, mut cur: usize| -> bool {
            loop {
                if anc == cur {
                    return true;
                }
                let p = idom.get(cur).copied().unwrap_or(usize::MAX);
                if p == cur || p == usize::MAX {
                    return false;
                }
                cur = p;
            }
        };

        let mut loops = Vec::new();
        for &hdr in &rpo {
            let mut work: Vec<usize> = prog.blocks[hdr]
                .preds
                .iter()
                .copied()
                .filter(|&pred| rpo_pos[pred] != usize::MAX && dominates(hdr, pred))
                .collect();
            if work.is_empty() {
                continue;
            }
            let mut members = vec![false; n];
            members[hdr] = true;
            while let Some(cur) = work.pop() {
                if !members[cur] {
                    members[cur] = true;
                    for &pred in &prog.blocks[cur].preds {
                        if rpo_pos[pred] != usize::MAX {
                            work.push(pred);
                        }
                    }
                }
            }
            let size = members.iter().filter(|&&m| m).count();
            loops.push(NatLoop {
                header: hdr,
                members,
                size,
            });
        }
        // Sort innermost (smallest) first.
        loops.sort_by_key(|l| (l.size, rpo_pos[l.header]));

        let mut val_def = HashMap::new();
        let mut phi_def = HashMap::new();
        let mut val_uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
        let mut phi_uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
        for (b, blk) in prog.blocks.iter().enumerate() {
            for (pi, phi) in blk.phis.iter().enumerate() {
                phi_def.insert(phi.value, (b, pi));
                for &arg in &phi.args {
                    phi_uses.entry(arg).or_default().push((b, pi));
                }
            }
            for (i, inst) in blk.insts.iter().enumerate() {
                for &(_, w) in &inst.writes {
                    val_def.insert(w, (b, i));
                }
                for &(_, r) in &inst.reads {
                    val_uses.entry(r).or_default().push((b, i));
                }
            }
        }

        let st = crate::structure::structure(prog).ok();
        let tracked = resource::track(prog, &native.layout, native.stage, st.as_ref()).ok();
        let scalar_addr: HashMap<(usize, usize), Address> = tracked
            .as_ref()
            .map(|t| t.scalar.iter().copied().collect())
            .unwrap_or_default();

        Self {
            prog,
            native,
            rpo,
            rpo_pos,
            idom,
            loops,
            val_def,
            phi_def,
            val_uses,
            phi_uses,
            tracked,
            scalar_addr,
        }
    }

    fn dominates(&self, anc: usize, mut cur: usize) -> bool {
        loop {
            if anc == cur {
                return true;
            }
            let p = self.idom.get(cur).copied().unwrap_or(usize::MAX);
            if p == cur || p == usize::MAX {
                return false;
            }
            cur = p;
        }
    }

    fn inst(&self, coord: (usize, usize)) -> &'a Inst {
        &self.prog.blocks[coord.0].insts[coord.1]
    }
}

/// Decodes a scalar/vector inline integer constant or literal operand.
fn decode_int_const(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some((192i32 - i32::from(c)) as u32),
        Operand::Literal(lit) => Some(lit),
        _ => None,
    }
}

fn operand_regs(op: &Operand) -> Vec<Reg> {
    match *op {
        Operand::Scalar { code, dwords } => (0..dwords).map(|i| Reg::S(code + i)).collect(),
        Operand::Vector { reg, dwords } => (0..dwords).map(|i| Reg::V(reg + i)).collect(),
        _ => Vec::new(),
    }
}

fn is_plain_valu(v: &Valu) -> bool {
    v.abs == 0
        && v.neg == 0
        && v.opsel == 0
        && !v.clamp
        && v.omod == 0
        && v.sdwa.is_none()
        && v.dpp.is_none()
}

fn is_exec_reg(reg: Reg, wave64: bool) -> bool {
    matches!(reg, Reg::S(c) if c == EXEC || (wave64 && c == EXEC + 1))
}

fn is_disallowed_walk_inst(inst: &Inst) -> bool {
    let op = inst.name();
    let is_mem = matches!(
        &inst.fields,
        Fields::Smem { .. } | Fields::Flat { .. } | Fields::Buffer { .. } | Fields::Image { .. }
    );
    if matches!(&inst.fields, Fields::Exp { .. })
        || (is_mem && (op.contains("store") || op.contains("atomic")))
        || op == "s_sendmsg"
    {
        return true;
    }
    if let Fields::Ds { gds, .. } = &inst.fields {
        let ok = op == "ds_wrxchg_rtn_b32"
            || op.starts_with("ds_read")
            || op.starts_with("ds_write")
            || op.starts_with("ds_swizzle")
            || op.starts_with("ds_permute")
            || op.starts_with("ds_bpermute");
        if *gds || !ok {
            return true;
        }
    }
    false
}

/// Discovered walk anchor before full semantic recovery.
struct WalkAnchor {
    entry_b: usize,
    exit_b: usize,
    in_walk: Vec<bool>,
    top_bvh: (usize, usize),
    bottom_bvh: Option<(usize, usize)>,
}

/// Computes the blocks reachable from `entry_b` without passing through `exit_b`,
/// returning `Some(mask)` iff `(entry_b, exit_b)` is a valid single-entry/single-exit
/// walk region containing `required_bvhs` and no other `image_bvh*` or disallowed ops.
fn check_sese_walk(
    a: &Analysis<'_>,
    entry_b: usize,
    exit_b: usize,
    required_bvhs: &[(usize, usize)],
) -> Option<Vec<bool>> {
    let n = a.prog.blocks.len();
    if entry_b == exit_b || a.rpo_pos[entry_b] == usize::MAX {
        return None;
    }
    let mut in_walk = vec![false; n];
    let mut work = vec![entry_b];
    in_walk[entry_b] = true;
    let mut reaches_exit = false;
    while let Some(cur) = work.pop() {
        for succ in a.prog.blocks[cur].exit.successors() {
            if succ == exit_b {
                reaches_exit = true;
            } else if !in_walk[succ] {
                in_walk[succ] = true;
                work.push(succ);
            }
        }
    }
    if !reaches_exit {
        return None;
    }
    // Check single-entry / single-exit and external predecessor.
    let has_ext_pred = a.prog.blocks[entry_b]
        .preds
        .iter()
        .any(|&q| !in_walk[q] && a.rpo_pos[q] != usize::MAX);
    if !has_ext_pred {
        return None;
    }
    let mut found_bvhs = Vec::new();
    for (b, blk) in a.prog.blocks.iter().enumerate() {
        if !in_walk[b] {
            continue;
        }
        if b != entry_b
            && blk
                .preds
                .iter()
                .any(|&q| !in_walk[q] && a.rpo_pos[q] != usize::MAX)
        {
            return None;
        }
        if blk
            .exit
            .successors()
            .iter()
            .any(|&s| !in_walk[s] && s != exit_b)
        {
            return None;
        }
        for (i, inst) in blk.insts.iter().enumerate() {
            if is_disallowed_walk_inst(inst) {
                return None;
            }
            if inst.name().starts_with("image_bvh") {
                found_bvhs.push((b, i));
            }
        }
    }
    if found_bvhs.len() != required_bvhs.len()
        || !required_bvhs.iter().all(|c| found_bvhs.contains(c))
    {
        return None;
    }
    // Check EXEC preservation between entry_b and exit_b.
    if !walk_preserves_exec(a.prog, &in_walk, entry_b, exit_b) {
        return None;
    }
    Some(in_walk)
}

fn walk_preserves_exec(prog: &Program, in_walk: &[bool], entry_b: usize, exit_b: usize) -> bool {
    let wave64 = prog.wave64;
    let lanes = 1 + u8::from(wave64);
    let mov_op = if wave64 { "s_mov_b64" } else { "s_mov_b32" };
    let and_op = if wave64 { "s_and_b64" } else { "s_and_b32" };
    let or_op = if wave64 { "s_or_b64" } else { "s_or_b32" };
    if let Some(head) = prog.blocks[exit_b].insts.first() {
        let fresh = head.name() == mov_op
            && head.write(Reg::S(EXEC)).is_some()
            && (!wave64 || head.write(Reg::S(EXEC + 1)).is_some())
            && !head.reads.iter().any(|&(r, _)| is_exec_reg(r, wave64));
        if fresh {
            return true;
        }
    }
    let rpo = ir::reverse_postorder(&prog.blocks);
    let mut out_sets: Vec<Option<BTreeSet<u8>>> = vec![None; prog.blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().filter(|&&b| in_walk[b]) {
            let mut cur: Option<BTreeSet<u8>> = (b == entry_b).then(|| BTreeSet::from([EXEC]));
            for &pred in prog.blocks[b].preds.iter().filter(|&&q| in_walk[q]) {
                if let Some(ps) = &out_sets[pred] {
                    cur = Some(match cur {
                        None => ps.clone(),
                        Some(c) => c.intersection(ps).copied().collect(),
                    });
                }
            }
            let Some(mut held) = cur else { continue };
            for inst in &prog.blocks[b].insts {
                let op = inst.name();
                let base_of = |operand: &Operand| match *operand {
                    Operand::Scalar { code, dwords } if dwords == lanes => Some(code),
                    _ => None,
                };
                let (s0, s1, dst) = match &inst.fields {
                    Fields::Sop { dst, src, .. } => (
                        src.first().and_then(base_of),
                        src.get(1).and_then(base_of),
                        dst.as_ref().and_then(base_of),
                    ),
                    _ => (None, None, None),
                };
                let preserves = if op == mov_op {
                    s0.is_some_and(|c| held.contains(&c))
                } else if op == and_op || op == or_op {
                    s0.is_some_and(|c| held.contains(&c)) && s1.is_some_and(|c| held.contains(&c))
                } else if op.contains("saveexec") {
                    held.contains(&EXEC)
                } else {
                    false
                };
                for &(w, _) in &inst.writes {
                    if let Reg::S(wc) = w {
                        held.retain(|&base| wc < base || wc >= base.saturating_add(lanes));
                    }
                }
                if preserves && let Some(d) = dst {
                    held.insert(d);
                }
            }
            if out_sets[b].as_ref() != Some(&held) {
                out_sets[b] = Some(held);
                changed = true;
            }
        }
    }
    prog.blocks[exit_b]
        .preds
        .iter()
        .filter(|&&p| in_walk[p])
        .all(|&p| out_sets[p].as_ref().is_some_and(|s| s.contains(&EXEC)))
}

/// Finds the unique exit block of a natural loop `lp` (following short single-pred
/// exit bridges up to a few hops when the loop has multiple exit edges joining at `X`).
fn find_walk_exit(
    a: &Analysis<'_>,
    lp: &NatLoop,
    required_bvhs: &[(usize, usize)],
) -> Option<WalkAnchor> {
    let mut exit_targets: Vec<usize> = Vec::new();
    for (b, blk) in a.prog.blocks.iter().enumerate() {
        if !lp.members[b] {
            continue;
        }
        for succ in blk.exit.successors() {
            if !lp.members[succ] && !exit_targets.contains(&succ) {
                exit_targets.push(succ);
            }
        }
    }
    if exit_targets.is_empty() {
        return None;
    }

    // Collect candidate exit blocks: direct exit targets plus blocks reachable from them
    // within a few forward hops (joining multiple exits from the loop).
    let mut candidates: Vec<usize> = Vec::new();
    let mut frontier: Vec<usize> = exit_targets.clone();
    let mut seen: HashSet<usize> = exit_targets.iter().copied().collect();
    for _depth in 0..8 {
        let mut next = Vec::new();
        for &b in &frontier {
            if !candidates.contains(&b) {
                candidates.push(b);
            }
            for succ in a.prog.blocks[b].exit.successors() {
                if !lp.members[succ] && seen.insert(succ) {
                    next.push(succ);
                }
            }
        }
        frontier = next;
        if frontier.is_empty() {
            break;
        }
    }
    // Sort candidates by RPO position (smallest enclosing SESE region first).
    candidates.sort_by_key(|&b| a.rpo_pos[b]);

    // Also allow stepping entry_b back 0..=1 single-pred blocks if the header is entered
    // after a small walk-setup block that saves EXEC.
    let mut entry_cands = vec![lp.header];
    let ext_preds: Vec<usize> = a.prog.blocks[lp.header]
        .preds
        .iter()
        .copied()
        .filter(|&q| !lp.members[q] && a.rpo_pos[q] != usize::MAX)
        .collect();
    if ext_preds.len() == 1 {
        let p = ext_preds[0];
        if a.prog.blocks[p].exit == Exit::Jump(lp.header) {
            entry_cands.push(p);
        }
    }

    for &entry_b in &entry_cands {
        for &exit_b in &candidates {
            if let Some(in_walk) = check_sese_walk(a, entry_b, exit_b, required_bvhs) {
                return Some(WalkAnchor {
                    entry_b,
                    exit_b,
                    in_walk,
                    top_bvh: required_bvhs[0],
                    bottom_bvh: required_bvhs.get(1).copied(),
                });
            }
        }
    }
    None
}

/// Discovers all disjoint BVH walk anchors in `prog`.
fn discover_walks(a: &Analysis<'_>) -> Vec<WalkAnchor> {
    let mut bvh64 = Vec::new();
    let mut bvh32 = Vec::new();
    for (b, blk) in a.prog.blocks.iter().enumerate() {
        if a.rpo_pos[b] == usize::MAX {
            continue;
        }
        for (i, inst) in blk.insts.iter().enumerate() {
            match inst.name() {
                "image_bvh64_intersect_ray" => bvh64.push((b, i)),
                "image_bvh_intersect_ray" => bvh32.push((b, i)),
                _ => {}
            }
        }
    }

    let mut anchors = Vec::new();

    // 64-bit walks: each `image_bvh64_intersect_ray` anchors its innermost natural loop.
    for &coord in &bvh64 {
        for lp in &a.loops {
            if lp.members[coord.0]
                && let Some(anchor) = find_walk_exit(a, lp, &[coord])
            {
                anchors.push(anchor);
                break;
            }
        }
    }

    // 32-bit split walks: pair each bottom-level `image_bvh_intersect_ray` with its
    // enclosing top-level `image_bvh_intersect_ray` sharing the same outer natural loop.
    let mut used_bvh32: HashSet<(usize, usize)> = HashSet::new();
    for lp in &a.loops {
        let inside: Vec<(usize, usize)> = bvh32
            .iter()
            .copied()
            .filter(|&(b, _)| lp.members[b] && !used_bvh32.contains(&(b, 0)))
            .collect();
        let unowned: Vec<(usize, usize)> = inside
            .into_iter()
            .filter(|c| !used_bvh32.contains(c))
            .collect();
        if unowned.len() == 2 {
            // Top-level test executes earlier in RPO / shallower loop depth than bottom-level.
            let depth = |blk: usize| a.loops.iter().filter(|l| l.members[blk]).count();
            let (mut c0, mut c1) = (unowned[0], unowned[1]);
            if (depth(c1.0), a.rpo_pos[c1.0], c1.1) < (depth(c0.0), a.rpo_pos[c0.0], c0.1) {
                std::mem::swap(&mut c0, &mut c1);
            }
            if let Some(anchor) = find_walk_exit(a, lp, &[c0, c1]) {
                used_bvh32.insert(c0);
                used_bvh32.insert(c1);
                anchors.push(anchor);
            }
        }
    }

    // Order walks deterministically by entry byte offset.
    anchors.sort_by_key(|w| a.prog.blocks[w.entry_b].offset);
    anchors
}

/// Traces backward through SSA def-use from the walk's TLAS base register to find the
/// unique `s_load_dwordx4` from a 32-byte-aligned `RootType::Table` or `RootType::ResourceHeap` slot,
/// returning `(view_byte_offset, is_heap_tlas)`.
fn find_tlas_view_load(a: &Analysis<'_>, anchor: &WalkAnchor) -> Option<(usize, bool)> {
    let bvh_inst = a.inst(anchor.top_bvh);
    let mut work: Vec<Value> = Vec::new();
    match (&bvh_inst.fields, anchor.bottom_bvh) {
        (Fields::Image { addr, .. }, None) => {
            // In `bvh64`, `addr[0..2]` is `v_add_co_u32(v_lshlrev_b64(5, v_tlas_base), v_node)`.
            // Seed directly from `v_tlas_base` (the input to `v_lshlrev_b64 ..., 5, ...`) so we
            // never pull unrelated views through `v_node` or carry/predicate masks!
            let mut seeded_base = false;
            if let Some(r0) = addr.iter().flat_map(operand_regs).next()
                && let Some(v0) = bvh_inst.read(r0)
                && let Some(&add_c) = a.val_def.get(&v0)
            {
                let add_inst = a.inst(add_c);
                for &(ar, av) in &add_inst.reads {
                    if matches!(ar, Reg::V(_))
                        && let Some(&sh_c) = a.val_def.get(&av)
                        && a.inst(sh_c).name() == "v_lshlrev_b64"
                        && let Fields::Valu(sv) = &a.inst(sh_c).fields
                        && sv.src.first().and_then(decode_int_const) == Some(5)
                        && let Some(op_base) = sv.src.get(1)
                    {
                        for br in operand_regs(op_base) {
                            if let Some(bv) = a.inst(sh_c).read(br) {
                                work.push(bv);
                                seeded_base = true;
                            }
                        }
                    }
                }
            }
            if !seeded_base {
                for r in addr.iter().flat_map(operand_regs).take(2) {
                    if let Some(v) = bvh_inst.read(r) {
                        work.push(v);
                    }
                }
            }
        }
        (Fields::Image { rsrc, .. }, Some(_)) => {
            for r in operand_regs(rsrc).into_iter().take(2) {
                if let Some(v) = bvh_inst.read(r) {
                    work.push(v);
                }
            }
        }
        _ => return None,
    }

    let is_tlas_view_load = |coord: (usize, usize)| -> bool {
        let inst = a.inst(coord);
        if inst.name() != "s_load_dwordx4" {
            return false;
        }
        let Some(addr) = a.scalar_addr.get(&coord) else {
            return false;
        };
        let Some(rp) = a.native.layout.get(addr.param) else {
            return false;
        };
        addr.offset.is_multiple_of(32)
            && ((rp.root == RootType::Table && addr.dynamic.is_none())
                || rp.root == RootType::ResourceHeap)
    };

    let is_vcc_reg = |r: Reg| -> bool {
        matches!(r, Reg::S(c) if c == ir::VCC || (a.prog.wave64 && c == ir::VCC + 1))
    };

    let mut seen: HashSet<Value> = work.iter().copied().collect();
    let mut found: Vec<(usize, usize)> = Vec::new();
    while let Some(v) = work.pop() {
        if let Some(&(pb, pi)) = a.phi_def.get(&v) {
            let blk = &a.prog.blocks[pb];
            let phi = &blk.phis[pi];
            // At the walk header `entry_b`, follow ONLY incoming edges from outside `in_walk`
            // (the initial TLAS base entering the walk, not back-edge BLAS updates!).
            let outside_only = pb == anchor.entry_b;
            for (edge_k, &arg) in phi.args.iter().enumerate() {
                if outside_only && blk.preds.get(edge_k).is_some_and(|&p| anchor.in_walk[p]) {
                    continue;
                }
                if seen.insert(arg) {
                    work.push(arg);
                }
            }
            continue;
        }
        let Some(&coord) = a.val_def.get(&v) else {
            continue;
        };
        let inst = a.inst(coord);
        if is_tlas_view_load(coord) {
            if !found.contains(&coord) {
                found.push(coord);
            }
            continue;
        }
        // Only walk back through ALU/copy DATA operands (never through predicate/carry masks!).
        let data_regs: Vec<Reg> = match &inst.fields {
            Fields::Valu(_) if inst.name().starts_with("v_cmp") => continue,
            Fields::Valu(vv)
                if matches!(
                    inst.name(),
                    "v_cndmask_b32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32"
                ) =>
            {
                vv.src.iter().take(2).flat_map(operand_regs).collect()
            }
            Fields::Valu(vv) => vv.src.iter().flat_map(operand_regs).collect(),
            Fields::Sop { .. }
                if inst.name().starts_with("s_cmp") || inst.name().starts_with("s_bitcmp") =>
            {
                continue;
            }
            Fields::Sop { src, .. } => src.iter().flat_map(operand_regs).collect(),
            _ => continue,
        };
        for &(r, rv) in &inst.reads {
            if data_regs.contains(&r)
                && !is_exec_reg(r, a.prog.wave64)
                && !is_vcc_reg(r)
                && !matches!(r, Reg::Scc)
                && seen.insert(rv)
            {
                work.push(rv);
            }
        }
    }

    // Prefer a view load that dominates `entry_b` (and closest to `entry_b`).
    found.sort_by_key(|&(b, i)| {
        let dom = a.dominates(b, anchor.entry_b);
        (!dom, std::cmp::Reverse(a.rpo_pos[b]), std::cmp::Reverse(i))
    });
    found.first().map(|&c| {
        let is_heap = a
            .scalar_addr
            .get(&c)
            .and_then(|addr| a.native.layout.get(addr.param))
            .is_some_and(|rp| rp.root == RootType::ResourceHeap);
        (a.inst(c).machine.offset, is_heap)
    })
}

/// Extracts `[tmax, ox, oy, oz, dx, dy, dz]` from the primary `image_bvh*` instruction.
fn extract_ray_vgprs(a: &Analysis<'_>, anchor: &WalkAnchor) -> Option<[u8; 7]> {
    let inst = a.inst(anchor.top_bvh);
    let Fields::Image { addr, .. } = &inst.fields else {
        return None;
    };
    let node_dwords = if anchor.bottom_bvh.is_some() { 1 } else { 2 };
    let vgprs: Vec<u8> = addr
        .iter()
        .flat_map(operand_regs)
        .filter_map(|r| if let Reg::V(v) = r { Some(v) } else { None })
        .collect();
    if vgprs.len() != node_dwords + 10 {
        return None;
    }
    vgprs[node_dwords..node_dwords + 7].try_into().ok()
}

/// Information recovered from a walk's triangle intersection / commit path.
struct TriangleInfo {
    tmin: Tmin,
    accept_first_hit: bool,
    /// Candidate `t` VGPR value computed in the triangle path (`v_mul_legacy_f32 t, rcp, num`).
    cand_t_vgpr: Option<u8>,
    /// Candidate `HitKind` VGPR (`0xfe`/`0xff` before optional CCW XOR).
    cand_hk_vgpr: Option<u8>,
    /// Candidate CCW XOR VGPR (`v_bfe_u32 ..., 1, 1`) if inline facing body XORs it inside C..J.
    cand_ccw_vgpr: Option<u8>,
    /// Candidate barycentrics `(bary_i_vgpr, bary_j_vgpr)`.
    cand_bary_vgprs: Option<(u8, u8)>,
    /// Candidate triangle pointer VGPR (`Hit`), and committed triangle pointer VGPR (`out_hit`).
    cand_hit_vgpr: Option<u8>,
    out_hit_vgpr: Option<u8>,
    /// Candidate instance pointer register (`Reg::V` for bvh64, `Reg::S` or `Reg::V` for bvh32)
    /// and committed instance pointer VGPR (`out_inst`).
    cand_inst_reg: Option<Reg>,
    out_inst_vgpr: Option<u8>,
    /// Committed `HitKind`, `BaryI`, `BaryJ` VGPRs updated on commit.
    out_hk_vgpr: Option<u8>,
    out_bary_i: Option<u8>,
    out_bary_j: Option<u8>,
    /// Whether the triangle path has an opacity check (`v_and_or_b32 ..., 1, v_inst_op`).
    has_opacity_test: bool,
    /// Unmodified lane flags consumed by the opacity check, with SSA identity.
    dynamic_opacity: Option<(u8, Value)>,
    /// Detected candidate body `(c_coord, j_coord, decision_vgpr, commit_rule)`.
    body_span: Option<RawBodySpan>,
}

struct RawBodySpan {
    c_coord: (usize, usize),
    j_coord: (usize, usize),
    decision: u8,
    commit: Commit,
    /// Blocks in `[C..J)`.
    block_mask: Vec<bool>,
}

/// Traces `dst` from a triangle commit `v_cndmask_b32` through phis and post-commit copies
/// (`v_mov_b32 v_out, v_tmp` in the join block right after commit) to find the walk's
/// persistent committed VGPR.
fn chase_commit_dest(
    a: &Analysis<'_>,
    in_walk: &[bool],
    commit_b: usize,
    commit_i: usize,
    init_reg: u8,
) -> u8 {
    let Some(start_val) = a.prog.blocks[commit_b].insts[commit_i].write(Reg::V(init_reg)) else {
        return init_reg;
    };
    // Follow direct uses AND 1-hop phi merges (`bb_after` restoring EXEC before `v_mov_b32 v_out, v_tmp`).
    let mut cur_reg = init_reg;
    let mut frontier: Vec<Value> = vec![start_val];
    let mut seen: HashSet<Value> = HashSet::from([start_val]);
    for _step in 0..4 {
        let mut expanded: Vec<Value> = Vec::new();
        for &v in &frontier {
            if let Some(puses) = a.phi_uses.get(&v) {
                for &(pb, pi) in puses {
                    if in_walk[pb] {
                        let pv = a.prog.blocks[pb].phis[pi].value;
                        if seen.insert(pv) {
                            expanded.push(pv);
                        }
                    }
                }
            }
        }
        frontier.extend(expanded);
        let mut moved = None;
        'outer: for &v in &frontier {
            if let Some(uses) = a.val_uses.get(&v) {
                for &(ub, ui) in uses {
                    if !in_walk[ub] {
                        continue;
                    }
                    let uinst = &a.prog.blocks[ub].insts[ui];
                    if uinst.name() == "v_mov_b32"
                        && let Fields::Valu(vv) = &uinst.fields
                        && is_plain_valu(vv)
                        && matches!(vv.src.first(), Some(Operand::Vector { reg, dwords: 1 }) if *reg == cur_reg)
                        && let Some(Operand::Vector {
                            reg: dst,
                            dwords: 1,
                        }) = vv.dst
                        && let Some(nv) = uinst.write(Reg::V(dst))
                    {
                        moved = Some((dst, nv));
                        break 'outer;
                    }
                }
            }
        }
        if let Some((dst, nv)) = moved {
            cur_reg = dst;
            frontier = vec![nv];
            seen.insert(nv);
        } else {
            break;
        }
    }
    cur_reg
}

/// Computes all blocks in `[c_coord .. j_coord)` and verifies it is a valid single-entry
/// body region inside `in_walk` without cycles back to `C`.
fn compute_body_mask(
    prog: &Program,
    in_walk: &[bool],
    entry_b: usize,
    c_coord: (usize, usize),
    j_coord: (usize, usize),
) -> Option<Vec<bool>> {
    if !in_walk[c_coord.0] || !in_walk[j_coord.0] || c_coord.0 == entry_b || j_coord.0 == entry_b {
        return None;
    }
    let mut mask = vec![false; prog.blocks.len()];
    mask[c_coord.0] = true;
    if c_coord.0 == j_coord.0 {
        if j_coord.1 <= c_coord.1 {
            return None;
        }
        return Some(mask);
    }
    let mut work: Vec<usize> = prog.blocks[c_coord.0].exit.successors().to_vec();
    while let Some(cur) = work.pop() {
        if cur == c_coord.0 {
            return None;
        }
        if !mask[cur] {
            mask[cur] = true;
            if cur != j_coord.0 {
                work.extend(prog.blocks[cur].exit.successors());
            }
        }
    }
    if !mask[j_coord.0] {
        return None;
    }
    for (b, blk) in prog.blocks.iter().enumerate() {
        if !mask[b] {
            continue;
        }
        if !in_walk[b] {
            return None;
        }
        if b != c_coord.0 && blk.preds.iter().any(|&q| !mask[q]) {
            return None;
        }
    }
    Some(mask)
}

/// Checks if a VGPR `v` is initialized to `0` on entry to the walk (before `entry_b` or
/// in a walk-entry init before the loop) or is a persistent committed register (`v_old`
/// carried around the walk loop).
fn is_walk_written_vgpr(prog: &Program, in_walk: &[bool], v: u8) -> bool {
    prog.blocks
        .iter()
        .enumerate()
        .any(|(b, blk)| in_walk[b] && blk.insts.iter().any(|i| i.write(Reg::V(v)).is_some()))
}

/// A dynamic opacity test can feed both the lane cull mask and a later
/// non-opaque-only callback. Follow the comparison's SSA value, since the
/// triangle tests in between also use scalar masks.
fn nonopaque_exec_branch(
    a: &Analysis<'_>,
    in_walk: &[bool],
    opaque: Value,
) -> Option<(usize, usize)> {
    for &(b, i) in a.val_uses.get(&opaque)? {
        let xor = a.inst((b, i));
        if !in_walk[b]
            || xor.name() != "s_xor_b32"
            || !matches!(&xor.fields, Fields::Sop { src, .. }
                if src.iter().any(|o| decode_int_const(o) == Some(u32::MAX))
                    && src.iter().any(|o| matches!(o, Operand::Scalar { code, dwords: 1 }
                        if xor.read(Reg::S(*code)) == Some(opaque))))
        {
            continue;
        }
        let Some(&(dst @ Reg::S(_), negated)) = xor.writes.first() else {
            continue;
        };
        let insts = &a.prog.blocks[b].insts;
        // Unrelated HitKind and pointer moves can be scheduled before the save.
        if let [.., save, branch] = insts.as_slice()
            && save.name() == "s_and_saveexec_b32"
            && save.read(dst) == Some(negated)
            && branch.name() == "s_cbranch_execz"
            && i < insts.len() - 2
            && insts[i + 1..insts.len() - 2]
                .iter()
                .all(|op| op.write(Reg::S(EXEC)).is_none())
        {
            return Some((b, insts.len() - 2));
        }
    }
    None
}

/// Recovers triangle intersection math, `t_min`, `AcceptFirstHit`, opacity test,
/// optional candidate body `(C, J, decision, commit)`, and committed/candidate registers.
fn analyze_triangle_and_body(
    a: &Analysis<'_>,
    anchor: &WalkAnchor,
    ray: [u8; 7],
) -> Option<TriangleInfo> {
    let prog = a.prog;
    let in_walk = &anchor.in_walk;
    let tmax_v = ray[0];

    // 1. Find the triangle `rcp` + `t = rcp * num` (`v_rcp_f32` followed by `v_mul_legacy_f32`
    //    whose result is compared against `tmax_v`).
    let mut t_def_coord: Option<(usize, usize)> = None;
    let mut rcp_val: Option<Value> = None;
    let mut cand_t_vgpr: Option<u8> = None;
    let mut tmin = Tmin::Const(0.0);

    for &b in &a.rpo {
        if !in_walk[b] {
            continue;
        }
        for inst in prog.blocks[b].insts.iter() {
            if inst.name() == "v_rcp_f32"
                && let Some(&(_, rv)) = inst.writes.first()
            {
                // Look for `v_mul_legacy_f32` / `v_mul_f32` whose result is compared with `tmax_v`.
                if let Some(uses) = a.val_uses.get(&rv) {
                    for &(mb, mi) in uses {
                        if !in_walk[mb] {
                            continue;
                        }
                        let minst = &prog.blocks[mb].insts[mi];
                        if matches!(minst.name(), "v_mul_legacy_f32" | "v_mul_f32")
                            && let Some(&(Reg::V(tv), t_ssa)) = minst.writes.first()
                        {
                            // Check if `t_ssa` is compared against `tmax_v` via `v_cmp_lt_f32`/`v_cmp_ge_f32`.
                            let cmp_tmax = a.val_uses.get(&t_ssa).is_some_and(|tuses| {
                                tuses.iter().any(|&(cb, ci)| {
                                    if !in_walk[cb] {
                                        return false;
                                    }
                                    let cinst = &prog.blocks[cb].insts[ci];
                                    matches!(
                                        cinst.name(),
                                        "v_cmp_lt_f32"
                                            | "v_cmp_ge_f32"
                                            | "v_cmp_gt_f32"
                                            | "v_cmp_le_f32"
                                    ) && cinst.read(Reg::V(tmax_v)).is_some()
                                })
                            });
                            if cmp_tmax {
                                t_def_coord = Some((mb, mi));
                                rcp_val = Some(rv);
                                cand_t_vgpr = Some(tv);
                            }
                        }
                    }
                }
            }
        }
    }

    // Check `t_min` compare on `t_ssa`.
    if let Some((tb, ti)) = t_def_coord
        && let Some(&(_, t_ssa)) = prog.blocks[tb].insts[ti].writes.first()
        && let Some(tuses) = a.val_uses.get(&t_ssa)
    {
        for &(cb, ci) in tuses {
            if !in_walk[cb] {
                continue;
            }
            let cinst = &prog.blocks[cb].insts[ci];
            if !matches!(
                cinst.name(),
                "v_cmp_ge_f32" | "v_cmp_lt_f32" | "v_cmp_gt_f32" | "v_cmp_le_f32"
            ) {
                continue;
            }
            let Fields::Valu(cv) = &cinst.fields else {
                continue;
            };
            let other = match cv.src.as_slice() {
                [Operand::Vector { reg: r0, .. }, rhs] if Some(*r0) == cand_t_vgpr => rhs,
                [lhs, Operand::Vector { reg: r1, .. }] if Some(*r1) == cand_t_vgpr => lhs,
                _ => continue,
            };
            if let Operand::Vector { reg: ov, dwords: 1 } = *other
                && ov != tmax_v
                && !is_walk_written_vgpr(prog, in_walk, ov)
            {
                tmin = Tmin::Reg {
                    reg: ov,
                    test: cinst.machine.offset,
                };
                break;
            }
        }
    }

    // Find candidate barycentrics (`v_mul_legacy_f32` of `rcp_val` other than `t_def_coord`).
    // In RDNA2 `image_bvh*_intersect_ray`:
    //   dest[0] = num_t, dest[1] = denom, dest[2] = num_i, dest[3] = num_j!
    let mut cand_bary_i: Option<u8> = None;
    let mut cand_bary_j: Option<u8> = None;
    let bvh_tri_inst = a.inst(anchor.bottom_bvh.unwrap_or(anchor.top_bvh));
    let (bvh_i_v, bvh_j_v) = match &bvh_tri_inst.fields {
        Fields::Image { data, .. } => {
            let ds = operand_regs(data);
            let vi = ds.get(2).and_then(|r| match *r {
                Reg::V(v) => Some(v),
                _ => None,
            });
            let vj = ds.get(3).and_then(|r| match *r {
                Reg::V(v) => Some(v),
                _ => None,
            });
            (vi, vj)
        }
        _ => (None, None),
    };
    if let Some(rv) = rcp_val
        && let Some(uses) = a.val_uses.get(&rv)
    {
        for &(mb, mi) in uses {
            if !in_walk[mb] || Some((mb, mi)) == t_def_coord {
                continue;
            }
            let minst = &prog.blocks[mb].insts[mi];
            if matches!(minst.name(), "v_mul_legacy_f32" | "v_mul_f32")
                && let Some(&(Reg::V(dv), _)) = minst.writes.first()
            {
                // Trace the non-rcp operand back to bvh dest[2] (I) or dest[3] (J).
                let Fields::Valu(mv) = &minst.fields else {
                    continue;
                };
                let other_v = mv.src.iter().find_map(|op| match *op {
                    Operand::Vector { reg, dwords: 1 } if minst.read(Reg::V(reg)) != Some(rv) => {
                        Some(reg)
                    }
                    _ => None,
                });
                if let Some(ov) = other_v {
                    // Check if ov comes from bvh_i_v or bvh_j_v (directly or via v_mov_b32).
                    let origin_is = |target: Option<u8>| -> bool {
                        let Some(tv) = target else { return false };
                        if ov == tv {
                            return true;
                        }
                        minst.read(Reg::V(ov)).is_some_and(|sv| {
                            a.val_def.get(&sv).is_some_and(|&dc| {
                                let di = a.inst(dc);
                                di.name() == "v_mov_b32" && di.read(Reg::V(tv)).is_some()
                            })
                        })
                    };
                    if origin_is(bvh_i_v) {
                        cand_bary_i = Some(dv);
                    } else if origin_is(bvh_j_v) {
                        cand_bary_j = Some(dv);
                    }
                }
            }
        }
    }
    let cand_bary_vgprs = match (cand_bary_i, cand_bary_j) {
        (Some(bi), Some(bj)) => Some((bi, bj)),
        _ => None,
    };

    // 2. Find `HitKind` (`0xfe`/`0xff`) and optional `ccw` XOR (`v_bfe_u32 ..., 1, 1`).
    let mut cand_hk_vgpr: Option<u8> = None;
    let mut cand_hk_coord: Option<(usize, usize)> = None;
    let mut cand_ccw_vgpr: Option<u8> = None;
    let mut hk_xor_coord: Option<(usize, usize)> = None;
    for &b in &a.rpo {
        if !in_walk[b] {
            continue;
        }
        for (i, inst) in prog.blocks[b].insts.iter().enumerate() {
            if inst.name() == "v_cndmask_b32"
                && let Fields::Valu(v) = &inst.fields
                && let Some(Operand::Vector {
                    reg: dst,
                    dwords: 1,
                }) = v.dst
            {
                let has_ff = v
                    .src
                    .iter()
                    .take(2)
                    .any(|op| decode_int_const(op) == Some(0xff));
                let has_fe = v.src.iter().take(2).any(|op| {
                    decode_int_const(op) == Some(0xfe)
                        || matches!(*op, Operand::Vector { reg, dwords: 1 } if inst.read(Reg::V(reg)).is_some_and(|sv| {
                            a.val_def.get(&sv).is_some_and(|&dc| {
                                let di = a.inst(dc);
                                di.name() == "v_mov_b32" && matches!(&di.fields, Fields::Valu(mv) if mv.src.first().and_then(decode_int_const) == Some(0xfe))
                            })
                        }))
                });
                if has_ff && has_fe {
                    cand_hk_vgpr = Some(dst);
                    cand_hk_coord = Some((b, i));
                    // Look for `v_xor_b32 v_dst, v_ccw, v_hk` immediately downstream.
                    if let Some(hk_val) = inst.write(Reg::V(dst))
                        && let Some(uses) = a.val_uses.get(&hk_val)
                    {
                        for &(xb, xi) in uses {
                            if !in_walk[xb] {
                                continue;
                            }
                            let xinst = &prog.blocks[xb].insts[xi];
                            if xinst.name() == "v_xor_b32"
                                && let Fields::Valu(xv) = &xinst.fields
                                && let Some(Operand::Vector {
                                    reg: xdst,
                                    dwords: 1,
                                }) = xv.dst
                            {
                                let ccw = xv.src.iter().find_map(|op| match *op {
                                    Operand::Vector { reg, dwords: 1 } if reg != dst => Some(reg),
                                    _ => None,
                                });
                                cand_hk_vgpr = Some(xdst);
                                hk_xor_coord = Some((xb, xi));
                                cand_ccw_vgpr = ccw;
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Detect opacity test (`v_and_or_b32 v_op, v_tri_flags, 1, v_inst_op`) & opacity branch.
    let mut has_opacity_test = false;
    let mut dynamic_opacity: Option<(u8, Value)> = None;
    let mut opacity_branch_coord: Option<(usize, usize)> = None;
    for &b in &a.rpo {
        if !in_walk[b] {
            continue;
        }
        for inst in prog.blocks[b].insts.iter() {
            if inst.name() == "v_and_or_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.get(1).and_then(decode_int_const) == Some(1)
                && let Some(Operand::Vector {
                    reg: op_dst,
                    dwords: 1,
                }) = v.dst
                && let Some(op_val) = inst.write(Reg::V(op_dst))
            {
                // Verify src[2] comes from `v_bfe_u32 ..., 4, 2` (instance opacity flags in state word!).
                let from_bfe42 = matches!(v.src.get(2), Some(Operand::Vector { reg, dwords: 1 }) if inst.read(Reg::V(*reg)).is_some_and(|sv| {
                    a.val_def.get(&sv).is_some_and(|&dc| {
                        let di = a.inst(dc);
                        di.name() == "v_bfe_u32" && matches!(&di.fields, Fields::Valu(bv) if bv.src.get(1).and_then(decode_int_const) == Some(4) && bv.src.get(2).and_then(decode_int_const) == Some(2))
                    })
                }));
                if !from_bfe42 {
                    continue;
                }
                has_opacity_test = true;
                if let Some(uses) = a.val_uses.get(&op_val) {
                    for &(ub, ui) in uses {
                        if !in_walk[ub] {
                            continue;
                        }
                        let uinst = &prog.blocks[ub].insts[ui];
                        if uinst.name() == "v_cmpx_ne_u32"
                            && matches!(&uinst.fields, Fields::Valu(uv) if uv.src.iter().any(|o| decode_int_const(o) == Some(1)))
                        {
                            opacity_branch_coord = Some((ub, ui));
                        } else if uinst.name() == "v_cmp_eq_u32"
                            && matches!(&uinst.fields, Fields::Valu(uv) if uv.src.iter().any(|o| decode_int_const(o) == Some(1)))
                        {
                            // Check `b0f71128` dynamic opacity cull: `v_cndmask_b32 vY, 0x80, 0, vcc; v_and_b32 vZ, vY, v_dyn`.
                            if let Some(&(_, cv)) = uinst.writes.first()
                                && let Some(cuses) = a.val_uses.get(&cv)
                            {
                                if let Some(branch) = nonopaque_exec_branch(a, in_walk, cv) {
                                    opacity_branch_coord = Some(branch);
                                }
                                for &(sb, si) in cuses {
                                    let sinst = &prog.blocks[sb].insts[si];
                                    if sinst.name() == "v_cndmask_b32"
                                        && matches!(&sinst.fields, Fields::Valu(sv) if sv.src.iter().take(2).any(|o| decode_int_const(o) == Some(0x80)))
                                        && let Some(&(_, mv)) = sinst.writes.first()
                                        && let Some(muses) = a.val_uses.get(&mv)
                                    {
                                        for &(ab, ai) in muses {
                                            let ainst = &prog.blocks[ab].insts[ai];
                                            if ainst.name() == "v_and_b32"
                                                && let Fields::Valu(av) = &ainst.fields
                                            {
                                                for op in &av.src {
                                                    if let Operand::Vector { reg, dwords: 1 } = *op
                                                        && ainst.read(Reg::V(reg)) != Some(mv)
                                                        && !is_walk_written_vgpr(prog, in_walk, reg)
                                                    {
                                                        dynamic_opacity =
                                                            Some((reg, ainst.read(Reg::V(reg))?));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Identify the candidate body entered under the non-opaque EXEC mask.
    let mut body_span: Option<RawBodySpan> = None;
    let mut commit_block_and_mask: Option<(usize, usize, Reg, bool)> = None;

    if let Some((ob, oi)) = opacity_branch_coord {
        let blk = &prog.blocks[ob];
        let ends_with_execz =
            oi + 1 < blk.insts.len() && blk.insts[oi + 1].name() == "s_cbranch_execz";

        if ends_with_execz {
            // Multi-block candidate body: `C` is the `not_taken` successor of `ob`!
            if let Exit::Branch {
                taken: after_b,
                not_taken: c_blk,
            } = blk.exit
            {
                let c_coord = (c_blk, 0);
                // Find the rejoin block `j_blk`: predecessor of `after_b` other than `ob`.
                let j_blk = prog.blocks[after_b]
                    .preds
                    .iter()
                    .copied()
                    .find(|&p| p != ob && in_walk[p]);
                if let Some(jb) = j_blk {
                    // Find the commit `v_cmp_eq_u32` / `v_cmp_ne_u32` + `v_cndmask_b32` at the end of `jb`.
                    if let Some((j_i, dec_v, commit_rule, mask_reg, commit_on_true)) =
                        find_body_rejoin_in_block(a, jb, 0, c_coord, in_walk, anchor.entry_b)
                        && let Some(bmask) =
                            compute_body_mask(prog, in_walk, anchor.entry_b, c_coord, (jb, j_i))
                    {
                        body_span = Some(RawBodySpan {
                            c_coord,
                            j_coord: (jb, j_i),
                            decision: dec_v,
                            commit: commit_rule,
                            block_mask: bmask,
                        });
                        commit_block_and_mask = Some((jb, j_i, mask_reg, commit_on_true));
                    }
                }
            }
        } else {
            // Single-block inline facing body inside `ob` right after `v_cmpx_ne_u32`!
            // `C` starts immediately after `cand_hk_coord` (`0xfe`/`0xff` `v_cndmask_b32`).
            let c_start_i = match cand_hk_coord {
                Some((hb, hi)) if hb == ob && hi > oi => hi + 1,
                _ => oi + 1,
            };
            let c_coord = (ob, c_start_i);
            if let Some((j_i, dec_v, commit_rule, mask_reg, commit_on_true)) =
                find_body_rejoin_in_block(a, ob, c_start_i, c_coord, in_walk, anchor.entry_b)
                && let Some(bmask) =
                    compute_body_mask(prog, in_walk, anchor.entry_b, c_coord, (ob, j_i))
            {
                // For inline facing body, `cand_hk_vgpr` before `hk_xor_coord` is the input HitKind!
                if let (Some((hb, hi)), Some((xb, xi))) = (cand_hk_coord, hk_xor_coord)
                    && hb == ob
                    && xb == ob
                    && hi < c_start_i
                    && xi >= c_start_i
                    && xi < j_i
                    && let Some(&(Reg::V(pre_hk), _)) = prog.blocks[hb].insts[hi].writes.first()
                {
                    cand_hk_vgpr = Some(pre_hk);
                }
                body_span = Some(RawBodySpan {
                    c_coord,
                    j_coord: (ob, j_i),
                    decision: dec_v,
                    commit: commit_rule,
                    block_mask: bmask,
                });
                commit_block_and_mask = Some((ob, j_i, mask_reg, commit_on_true));
            }
        }
    }

    // A dynamic opacity cull without an alpha callback is also a valid
    // walk. Never silently use that form if a sampling body went unmatched.
    if body_span.is_none()
        && a.rpo.iter().any(|&b| {
            in_walk[b]
                && prog.blocks[b]
                    .insts
                    .iter()
                    .any(|i| i.name().starts_with("image_sample"))
        })
    {
        return None;
    }

    // 5. Inspect all commit selects (at `J` for candidate bodies, or in the triangle commit block
    //    for opaque walks) to extract:
    //    - `accept_first_hit` (`v_cndmask_b32 v_act, 3, 0, mask` or `0, 3`)
    //    - `cand_hit_vgpr`, `out_hit_vgpr`
    //    - `cand_inst_reg`, `out_inst_vgpr`
    //    - `out_hk_vgpr`, `out_bary_vgprs`
    let mut accept_first_hit = false;
    let mut cand_hit_vgpr: Option<u8> = None;
    let mut out_hit_vgpr: Option<u8> = None;
    let mut cand_inst_reg: Option<Reg> = None;
    let mut out_inst_vgpr: Option<u8> = None;
    let mut out_hk_vgpr: Option<u8> = None;
    let mut out_bary_i: Option<u8> = None;
    let mut out_bary_j: Option<u8> = None;

    if let Some((jb, ji, mask_reg, commit_on_true)) = commit_block_and_mask {
        // Scan commit `v_cndmask_b32` cluster at/after `(jb, ji)`.
        let mut commit_selects: Vec<(usize, u8, u8, Reg)> = Vec::new();
        for idx in ji..prog.blocks[jb].insts.len() {
            let inst = &prog.blocks[jb].insts[idx];
            if inst.name() != "v_cndmask_b32" {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else {
                continue;
            };
            if !is_plain_valu(v) {
                continue;
            }
            let sel_mask = match v.src.get(2) {
                Some(Operand::Scalar { code, .. }) => Reg::S(*code),
                _ => Reg::S(ir::VCC),
            };
            if sel_mask != mask_reg {
                continue;
            }
            // Check `v_cndmask_b32 v_act, 3, 0, mask` (AcceptFirstHit sets walk action to 0 on commit!).
            let c0 = decode_int_const(&v.src[0]);
            let c1 = decode_int_const(&v.src[1]);
            if (commit_on_true && c0 == Some(3) && c1 == Some(0))
                || (!commit_on_true && c0 == Some(0) && c1 == Some(3))
            {
                accept_first_hit = true;
                continue;
            }
            let Some(Operand::Vector {
                reg: dst,
                dwords: 1,
            }) = v.dst
            else {
                continue;
            };
            let (old_op, cand_op) = if commit_on_true {
                (&v.src[0], &v.src[1])
            } else {
                (&v.src[1], &v.src[0])
            };
            let Operand::Vector {
                reg: old_v,
                dwords: 1,
            } = *old_op
            else {
                continue;
            };
            let cand_reg = match *cand_op {
                Operand::Vector { reg, dwords: 1 } => Reg::V(reg),
                Operand::Scalar { code, dwords: 1 } if code < 128 => Reg::S(code),
                _ => continue,
            };
            let out_v = chase_commit_dest(a, in_walk, jb, idx, dst);
            commit_selects.push((idx, out_v, old_v, cand_reg));
        }

        // Classify each commit select!
        let mut ptr_selects: Vec<(u8, u8, Reg)> = Vec::new();
        for (_idx, out_v, old_v, cand_reg) in commit_selects {
            if cand_t_vgpr.is_some_and(|tv| cand_reg == Reg::V(tv)) || out_v == tmax_v {
                // Committed `t` (always updates `tmax_v`).
                continue;
            }
            if cand_hk_vgpr.is_some_and(|hv| cand_reg == Reg::V(hv)) {
                out_hk_vgpr = Some(out_v);
                continue;
            }
            if let Some((bi, bj)) = cand_bary_vgprs {
                if cand_reg == Reg::V(bi) {
                    out_bary_i = Some(out_v);
                    continue;
                }
                if cand_reg == Reg::V(bj) {
                    out_bary_j = Some(out_v);
                    continue;
                }
            }
            ptr_selects.push((out_v, old_v, cand_reg));
        }

        // Distinguish `Hit` (triangle pointer) vs `Instance` (instance pointer) among `ptr_selects`!
        classify_hit_and_inst_selects(
            a,
            anchor,
            &ptr_selects,
            &mut cand_hit_vgpr,
            &mut out_hit_vgpr,
            &mut cand_inst_reg,
            &mut out_inst_vgpr,
        );
    } else if let Some((tb, ti)) = t_def_coord {
        // Opaque (body-less) walk: find commit block directly downstream of `t_def_coord`!
        analyze_opaque_commits(
            a,
            anchor,
            ray,
            tb,
            ti,
            cand_t_vgpr,
            cand_hk_vgpr,
            cand_bary_vgprs,
            &mut accept_first_hit,
            &mut out_hit_vgpr,
            &mut out_inst_vgpr,
            &mut out_hk_vgpr,
            &mut out_bary_i,
            &mut out_bary_j,
        );
    }

    Some(TriangleInfo {
        tmin,
        accept_first_hit,
        cand_t_vgpr,
        cand_hk_vgpr,
        cand_ccw_vgpr,
        cand_bary_vgprs,
        cand_hit_vgpr,
        out_hit_vgpr,
        cand_inst_reg,
        out_inst_vgpr,
        out_hk_vgpr,
        out_bary_i,
        out_bary_j,
        has_opacity_test,
        dynamic_opacity,
        body_span,
    })
}

/// Finds `(j_inst_idx, decision_vgpr, Commit, mask_reg, commit_on_true)` in block `jb`
/// starting from `min_i`.
fn find_body_rejoin_in_block(
    a: &Analysis<'_>,
    jb: usize,
    min_i: usize,
    c_coord: (usize, usize),
    in_walk: &[bool],
    entry_b: usize,
) -> Option<(usize, u8, Commit, Reg, bool)> {
    let insts = &a.prog.blocks[jb].insts;
    // Scan from the end of `jb` backwards for `v_cmp_eq_u32`/`v_cmp_ne_u32` of a VGPR against a
    // constant whose mask feeds at least one `v_cndmask_b32` selecting a candidate pointer or `t`!
    for cmp_i in (min_i..insts.len()).rev() {
        let cmp_inst = &insts[cmp_i];
        let is_eq = match cmp_inst.name() {
            "v_cmp_eq_u32" | "v_cmp_eq_i32" => true,
            "v_cmp_ne_u32" | "v_cmp_ne_i32" => false,
            _ => continue,
        };
        let Fields::Valu(cv) = &cmp_inst.fields else {
            continue;
        };
        if !is_plain_valu(cv) {
            continue;
        }
        let (dec_v, imm_val) = match cv.src.as_slice() {
            [Operand::Vector { reg, dwords: 1 }, rhs] => (*reg, decode_int_const(rhs)?),
            [lhs, Operand::Vector { reg, dwords: 1 }] => (*reg, decode_int_const(lhs)?),
            _ => continue,
        };
        let Some(&(mask_reg @ Reg::S(_), mask_val)) = cmp_inst.writes.first() else {
            continue;
        };
        // Find all `v_cndmask_b32` after `cmp_i` reading `mask_val`.
        let mut cnd_indices = Vec::new();
        for idx in (cmp_i + 1)..insts.len() {
            let si = &insts[idx];
            if si.name() == "v_cndmask_b32" && si.read(mask_reg) == Some(mask_val) {
                cnd_indices.push(idx);
            }
        }
        if cnd_indices.is_empty() {
            continue;
        }
        // Check polarity: if a `v_cndmask_b32` does `v_cndmask_b32 v_dst, v_old, v_cand, mask`
        // where `v_dst` is copied into `v_old` (or `v_dst == v_old`), `cand` is selected when `mask`
        // is TRUE; conversely if `v_dst == v_src0` or `v_src1` is copied to `v_dst`?
        // In RDNA2 facing bodies:
        //   01ca4: v_cmp_eq_u32 vcc, 0xfe, v47
        //   01cac: v_cndmask_b32 v25, v25, v48, vcc   <-- body-state update (front-face min t)!
        //   01cb0: v_cndmask_b32 v48, v26, v28, vcc   <-- commit select (`v28` is old hit, `v26` is cand on FALSE!)
        //   01cb4: v_cndmask_b32 v43, v43, v24, vcc   <-- commit select (`v24` is old tmax, `v43` is cand on FALSE!)
        //   01cb8: s_mov_b64 exec, s[6:7]
        //   01cbc: v_mov_b32 v24, v43
        //   01cc0: v_mov_b32 v28, v48
        // Notice: `v25` is updated IN-PLACE (`dst == src0`), whereas commit selects either:
        //   - in multi-block bodies (`imm == 0xFFFF_FFFF` / `-1`): `src0` is `v_old` (chased `dst == src0`!), `src1` is `v_cand` -> `commit_on_true = true`!
        //   - in facing bodies (`imm == 0xFE`): `v25` update is `v_cndmask_b32 v25, v25, v48, mask` (`v48` came from `v_min_f32 v48, v25, v_t`), while the NEXT selects (`01cb0`, `01cb4`) have `chased(dst) == src1` (`v28`, `v24`) -> `commit_on_true = false`!
        // Let's detect the exact first commit select & polarity directly from `chased(dst)` vs `src0`/`src1`!
        let mut first_commit_idx = None;
        let mut commit_on_true = true;
        for &idx in &cnd_indices {
            let si = &insts[idx];
            let Fields::Valu(sv) = &si.fields else {
                continue;
            };
            // Check `3, 0` (AcceptFirstHit action select).
            let c0 = decode_int_const(&sv.src[0]);
            let c1 = decode_int_const(&sv.src[1]);
            if c0 == Some(3) && c1 == Some(0) {
                first_commit_idx = first_commit_idx.or(Some(idx));
                commit_on_true = true;
                continue;
            }
            if c0 == Some(0) && c1 == Some(3) {
                first_commit_idx = first_commit_idx.or(Some(idx));
                commit_on_true = false;
                continue;
            }
            let Some(Operand::Vector {
                reg: dst,
                dwords: 1,
            }) = sv.dst
            else {
                continue;
            };
            // Skip front-face running `v_min_f32` update (`v_cndmask_b32 v25, v25, v_min_res, mask`).
            if matches!(sv.src[0], Operand::Vector { reg: r0, dwords: 1 } if r0 == dst)
                && matches!(sv.src[1], Operand::Vector { reg: r1, dwords: 1 } if si.read(Reg::V(r1)).is_some_and(|rv| {
                    a.val_def.get(&rv).is_some_and(|&dc| a.inst(dc).name() == "v_min_f32")
                }))
            {
                continue;
            }
            let chased = chase_commit_dest(a, in_walk, jb, idx, dst);
            let s0_matches =
                matches!(sv.src[0], Operand::Vector { reg: r0, dwords: 1 } if r0 == chased);
            let s1_matches =
                matches!(sv.src[1], Operand::Vector { reg: r1, dwords: 1 } if r1 == chased);
            if s0_matches && !s1_matches {
                first_commit_idx = first_commit_idx.or(Some(idx));
                commit_on_true = true;
            } else if s1_matches && !s0_matches {
                first_commit_idx = first_commit_idx.or(Some(idx));
                commit_on_true = false;
            }
        }
        let Some(commit_idx) = first_commit_idx else {
            continue;
        };
        // If there are body-state instructions between `cmp_i` and `commit_idx` (e.g. `01cac`),
        // place `J` at `commit_idx` so those instructions remain inside the body; otherwise
        // place `J` right at `cmp_i` (matching `table.rs` cleanly!).
        let has_intervening = ((cmp_i + 1)..commit_idx).any(|k| {
            let op = insts[k].name();
            op != "s_nop"
        });
        let j_i = if has_intervening { commit_idx } else { cmp_i };
        // Ensure `C..J` is non-empty and writes `dec_v`.
        if let Some(bmask) = compute_body_mask(a.prog, in_walk, entry_b, c_coord, (jb, j_i)) {
            let body_writes_dec = a.prog.blocks.iter().enumerate().any(|(b, blk)| {
                if !bmask[b] {
                    return false;
                }
                let lo = if b == c_coord.0 { c_coord.1 } else { 0 };
                let hi = if b == jb { j_i } else { blk.insts.len() };
                blk.insts[lo..hi.max(lo)]
                    .iter()
                    .any(|ins| ins.write(Reg::V(dec_v)).is_some())
            });
            if !body_writes_dec {
                continue;
            }
            let commit_rule = if is_eq == commit_on_true {
                Commit::Eq(imm_val)
            } else {
                Commit::Ne(imm_val)
            };
            return Some((j_i, dec_v, commit_rule, mask_reg, commit_on_true));
        }
    }
    None
}

/// Distinguishes `Hit` (triangle node pointer) from `Instance` (instance node pointer) among
/// commit pointer selects `(out_v, old_v, cand_reg)`.
fn classify_hit_and_inst_selects(
    a: &Analysis<'_>,
    anchor: &WalkAnchor,
    ptr_selects: &[(u8, u8, Reg)],
    cand_hit_vgpr: &mut Option<u8>,
    out_hit_vgpr: &mut Option<u8>,
    cand_inst_reg: &mut Option<Reg>,
    out_inst_vgpr: &mut Option<u8>,
) {
    if ptr_selects.is_empty() {
        return;
    }
    // Check which candidate register is a `Reg::S` (in `bvh32`, instance pointer is an SGPR!)
    // or which `out_v` is tested with `& 4` / `!= 0` or feeds `+60` (`Base`) / `+112` (`InstanceIndex`).
    let tri_bvh = a.inst(anchor.bottom_bvh.unwrap_or(anchor.top_bvh));
    let tri_node_v: Option<u8> = match &tri_bvh.fields {
        Fields::Image { addr, .. } => addr.iter().flat_map(operand_regs).find_map(|r| match r {
            Reg::V(v) => Some(v),
            _ => None,
        }),
        _ => None,
    };

    // In `bvh64`, the candidate triangle pointer is the VGPR popped from the BVH node
    // (`addr[0]` or a `v_mov` copy of it; its bits 0..3 hold node type `0..3` for triangles,
    // while instance pointers come from node type `5` / `6`, AND instance pointers feed
    // `+48/+52/+60/+112` loads in the body/post-walk!).
    let score_is_instance = |out_v: u8, cand_reg: Reg| -> i32 {
        let mut score = 0i32;
        if matches!(cand_reg, Reg::S(_)) {
            score += 200; // bvh32 scalar instance pointer!
        }
        // Restrict scoring strictly to SSA values defined inside THIS walk (`anchor.in_walk`),
        // eliminating cross-site register number collisions!
        let cand_vals = walk_reg_defs(a.prog, &anchor.in_walk, None, &[cand_reg]);
        let out_vals = walk_reg_defs(a.prog, &anchor.in_walk, None, &[Reg::V(out_v)]);

        for (b, blk) in a.prog.blocks.iter().enumerate() {
            for inst in &blk.insts {
                if inst.name() == "v_and_b32"
                    && matches!(&inst.fields, Fields::Valu(v) if v.src.iter().any(|o| decode_int_const(o) == Some(4)))
                    && !anchor.in_walk[b]
                    && inst
                        .read(Reg::V(out_v))
                        .is_some_and(|sv| value_traces_to_set(a, sv, &out_vals, 4))
                {
                    score -= 100; // Triangle Hit pointer is tested with `& 4`!
                }
                if inst.name() == "v_and_b32"
                    && matches!(&inst.fields, Fields::Valu(v) if v.src.iter().any(|o| decode_int_const(o) == Some(7)))
                    && anchor.in_walk[b]
                    && inst
                        .read(cand_reg)
                        .is_some_and(|sv| value_traces_to_set(a, sv, &cand_vals, 4))
                {
                    score -= 80; // Triangle node kind `& 7` for primitive offset 52/56!
                }
                // Check `+60` (`Base`, instance-only!), `+112` (`InstanceIndex`, instance-only!),
                // and `+52` (`Contribution`, when NOT derived from a `global_load_dword` Base!).
                if inst.name() == "v_or_b32"
                    && let Fields::Valu(v) = &inst.fields
                    && let Some(imm) = v.src.iter().find_map(decode_int_const)
                    && matches!(imm, 52 | 60 | 112)
                {
                    let bonus = if matches!(imm, 60 | 112) { 200 } else { 80 };
                    let target_vals = if anchor.in_walk[b] {
                        &cand_vals
                    } else {
                        &out_vals
                    };
                    if addr_traces_to_vals(a, inst, target_vals) {
                        score += bonus;
                    }
                }
                if let Some(tnv) = tri_node_v
                    && inst.name() == "v_mov_b32"
                    && inst.write(cand_reg).is_some()
                    && inst.read(Reg::V(tnv)).is_some()
                    && anchor.in_walk[b]
                {
                    score -= 20;
                }
            }
        }
        score
    };

    if ptr_selects.len() == 1 {
        let (out_v, _, cand_r) = ptr_selects[0];
        if let Reg::V(cv) = cand_r {
            *cand_hit_vgpr = Some(cv);
            *out_hit_vgpr = Some(out_v);
        }
        return;
    }

    // Score all pointer selects: lowest score = `Hit` (triangle pointer), highest = `Instance`.
    let mut scored: Vec<(i32, u8, u8, Reg)> = ptr_selects
        .iter()
        .map(|&(ov, old_v, cr)| (score_is_instance(ov, cr), ov, old_v, cr))
        .collect();
    scored.sort_by_key(|&(sc, ov, _, _)| (sc, ov));

    // Lowest score with a VGPR cand_reg is `Hit`.
    if let Some(&(_, ov, _, Reg::V(cv))) =
        scored.iter().find(|&&(_, _, _, r)| matches!(r, Reg::V(_)))
    {
        *cand_hit_vgpr = Some(cv);
        *out_hit_vgpr = Some(ov);
        if let Some(&(_, iov, _, icr)) = scored.iter().rev().find(|&&(_, o, _, _)| o != ov) {
            *cand_inst_reg = Some(icr);
            *out_inst_vgpr = Some(iov);
        }
    }
}

/// Checks if `val` traces backward through phis / plain `v_mov` within `max_hops` to `targets`.
fn value_traces_to_set(
    a: &Analysis<'_>,
    start: Value,
    targets: &HashSet<Value>,
    max_hops: usize,
) -> bool {
    let mut work = vec![start];
    let mut seen = HashSet::from([start]);
    for _ in 0..max_hops {
        let mut next = Vec::new();
        for v in work {
            if targets.contains(&v) {
                return true;
            }
            if let Some(&(pb, pi)) = a.phi_def.get(&v) {
                for &arg in &a.prog.blocks[pb].phis[pi].args {
                    if seen.insert(arg) {
                        next.push(arg);
                    }
                }
                continue;
            }
            if let Some(&dc) = a.val_def.get(&v) {
                let def = a.inst(dc);
                if matches!(def.name(), "v_mov_b32" | "s_mov_b32") {
                    for &(_, rv) in &def.reads {
                        if seen.insert(rv) {
                            next.push(rv);
                        }
                    }
                }
            }
        }
        if next.is_empty() {
            break;
        }
        work = next;
    }
    false
}

/// True if `inst` at `(b, i)` is followed in the same block by an `s_andn2_b*`
/// EXEC flip (inline if/else), so its destination VGPR's prior lane value
/// survives intact into the else arm.
fn is_before_exec_flip(prog: &Program, b: usize, i: usize) -> bool {
    prog.blocks[b].insts[i + 1..].iter().any(|ni| {
        ni.name().starts_with("s_andn2_b")
            && ni.writes.iter().any(|&(r, _)| is_exec_reg(r, prog.wave64))
    })
}

fn is_float_alu_op(op: &str) -> bool {
    op.ends_with("_f32") || op.ends_with("_f16") || op.ends_with("_f64")
}

/// Checks if a `v_or_b32` / `v_add_co_u32` address op traces backward through ALU + phis
/// (WITHOUT crossing a `global_load_dword` `Base` load!) to an SSA value in `targets`.
fn addr_traces_to_vals(a: &Analysis<'_>, inst: &Inst, targets: &HashSet<Value>) -> bool {
    let ops = ir::operand_reads(a.prog, inst);
    let mut work: Vec<Value> = inst
        .reads
        .iter()
        .filter(|&&(r, _)| {
            ops.contains(&r) && matches!(r, Reg::V(_) | Reg::S(_)) && !is_exec_reg(r, a.prog.wave64)
        })
        .map(|&(_, v)| v)
        .collect();
    let mut seen: HashSet<Value> = work.iter().copied().collect();
    for _hop in 0..16 {
        let mut next = Vec::new();
        for v in work {
            if targets.contains(&v) {
                return true;
            }
            if let Some(&(pb, pi)) = a.phi_def.get(&v) {
                for &arg in &a.prog.blocks[pb].phis[pi].args {
                    if seen.insert(arg) {
                        next.push(arg);
                    }
                }
                continue;
            }
            let Some(&coord) = a.val_def.get(&v) else {
                continue;
            };
            let def = a.inst(coord);
            let op = def.name();
            if matches!(def.fields, Fields::Valu(_) | Fields::Sop { .. })
                && !op.starts_with("v_cmp")
                && !op.starts_with("s_cmp")
                && !op.starts_with("s_bitcmp")
            {
                let dops = ir::operand_reads(a.prog, def);
                let preserve = matches!(def.fields, Fields::Valu(_))
                    && is_before_exec_flip(a.prog, coord.0, coord.1);
                let float_op = is_float_alu_op(op);
                for &(r, rv) in &def.reads {
                    let is_operand = !float_op && dops.contains(&r);
                    let is_preserved = preserve && def.write(r) == Some(v);
                    if (is_operand || is_preserved)
                        && matches!(r, Reg::V(_) | Reg::S(_))
                        && !is_exec_reg(r, a.prog.wave64)
                        && seen.insert(rv)
                    {
                        next.push(rv);
                    }
                }
            }
        }
        if next.is_empty() {
            break;
        }
        work = next;
    }
    false
}

/// Checks if a `v_or_b32` / `v_add_co_u32` address op traces back within 6 hops to `reg`.
fn addr_or_traces_to_reg(a: &Analysis<'_>, inst: &Inst, target_reg: Reg) -> bool {
    let mut work: Vec<Value> = inst
        .reads
        .iter()
        .filter(|&&(r, _)| matches!(r, Reg::V(_) | Reg::S(_)) && !is_exec_reg(r, a.prog.wave64))
        .map(|&(_, v)| v)
        .collect();
    let mut seen: HashSet<Value> = work.iter().copied().collect();
    for _hop in 0..8 {
        let mut next = Vec::new();
        for v in work {
            let Some(&coord) = a.val_def.get(&v) else {
                continue;
            };
            let def = a.inst(coord);
            if def.writes.iter().any(|&(r, w)| w == v && r == target_reg) {
                return true;
            }
            if def.reads.iter().any(|&(r, _)| r == target_reg)
                && matches!(
                    def.name(),
                    "v_lshrrev_b32" | "s_lshr_b32" | "v_mov_b32" | "s_mov_b32"
                )
            {
                return true;
            }
            if matches!(def.fields, Fields::Valu(_) | Fields::Sop { .. }) {
                for &(r, rv) in &def.reads {
                    if matches!(r, Reg::V(_) | Reg::S(_))
                        && !is_exec_reg(r, a.prog.wave64)
                        && seen.insert(rv)
                    {
                        next.push(rv);
                    }
                }
            }
        }
        if next.is_empty() {
            break;
        }
        work = next;
    }
    false
}

/// Recovers committed registers and `accept_first_hit` for opaque (body-less) walks.
#[allow(clippy::too_many_arguments)]
fn analyze_opaque_commits(
    a: &Analysis<'_>,
    anchor: &WalkAnchor,
    ray: [u8; 7],
    tb: usize,
    ti: usize,
    cand_t_vgpr: Option<u8>,
    cand_hk_vgpr: Option<u8>,
    cand_bary_vgprs: Option<(u8, u8)>,
    accept_first_hit: &mut bool,
    out_hit_vgpr: &mut Option<u8>,
    out_inst_vgpr: &mut Option<u8>,
    out_hk_vgpr: &mut Option<u8>,
    out_bary_i: &mut Option<u8>,
    out_bary_j: &mut Option<u8>,
) {
    let prog = a.prog;
    let in_walk = &anchor.in_walk;
    let tmax_v = ray[0];

    // Two opaque commit forms exist in RDNA2:
    // Form 1 (select-based, e.g. `b0f71128`, `51ada146`, `5f13c955`, `f607780a`, `0873f80d`):
    //   In `tb` right after `t < tmax` compare:
    //   `v_cndmask_b32 v_act, 3, 0, vcc` (optional AcceptFirstHit)
    //   `v_cndmask_b32 v_out_hit, v_out_hit, v_cand_hit, vcc`
    //   `v_cndmask_b32 v_out_inst, v_out_inst, s_cand_inst, vcc`
    //   `v_cndmask_b32 tmax_v, tmax_v, cand_t_vgpr, vcc`
    // Form 2 (EXEC-predicated block, e.g. `c44697c4`, `645f9200`, `4e816e1e`, `02737aba`, `32ed072b`, `559d9f01`, `47c46db3`):
    //   `tb` ends with `s_and_saveexec_b32/64` + `s_cbranch_execz` jumping over a commit block `cb`!
    //   Inside `cb` (predicated by the `t`/`cull` pass):
    //   `v_mov_b32 tmax_v, cand_t_vgpr`
    //   `v_mov_b32 v_out_hit, v_cand_hit`
    //   `v_mov_b32 v_out_inst, v_cand_inst` (or `s_cand_inst`)
    //   `v_mov_b32 v_act, 0` (AcceptFirstHit!)
    //   plus `HitKind` (`0xfe`/`0xff`) and `BaryI`/`BaryJ` writes!

    let mut ptr_selects: Vec<(u8, u8, Reg)> = Vec::new();
    let tb_insts = &prog.blocks[tb].insts;

    // Check Form 1 in `tb` after `ti` (`v_cndmask_b32` selects) AND inline Form 2
    // (`s_and_saveexec_b32/64` followed directly by `v_mov_b32` in the same block `tb`!).
    let mut saveexec_idx: Option<usize> = None;
    for idx in (ti + 1)..tb_insts.len() {
        let inst = &tb_insts[idx];
        if inst.name().contains("saveexec") && saveexec_idx.is_none() {
            saveexec_idx = Some(idx);
            continue;
        }
        if inst.name() != "v_cndmask_b32" {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else {
            continue;
        };
        if !is_plain_valu(v) {
            continue;
        }
        let c0 = decode_int_const(&v.src[0]);
        let c1 = decode_int_const(&v.src[1]);
        if (c0 == Some(3) && c1 == Some(0)) || (c0 == Some(0) && c1 == Some(3)) {
            *accept_first_hit = true;
            continue;
        }
        let Some(Operand::Vector {
            reg: dst,
            dwords: 1,
        }) = v.dst
        else {
            continue;
        };
        let reg_of = |op: &Operand| match *op {
            Operand::Vector { reg, dwords: 1 } => Some(Reg::V(reg)),
            Operand::Scalar { code, dwords: 1 } if code < 128 => Some(Reg::S(code)),
            _ => None,
        };
        let (Some(s0), Some(s1)) = (reg_of(&v.src[0]), reg_of(&v.src[1])) else {
            continue;
        };
        if s0 == s1 {
            continue;
        }
        let out_v = chase_commit_dest(a, in_walk, tb, idx, dst);
        let (old_v, cand_r) = if s0 == Reg::V(out_v) || s0 == Reg::V(dst) {
            (out_v, s1)
        } else if s1 == Reg::V(out_v) || s1 == Reg::V(dst) {
            (out_v, s0)
        } else {
            continue;
        };
        if cand_t_vgpr.is_some_and(|tv| cand_r == Reg::V(tv)) || out_v == tmax_v {
            continue;
        }
        if cand_hk_vgpr.is_some_and(|hv| cand_r == Reg::V(hv)) {
            *out_hk_vgpr = Some(out_v);
            continue;
        }
        if let Some((bi, bj)) = cand_bary_vgprs {
            if cand_r == Reg::V(bi) {
                *out_bary_i = Some(out_v);
                continue;
            }
            if cand_r == Reg::V(bj) {
                *out_bary_j = Some(out_v);
                continue;
            }
        }
        ptr_selects.push((out_v, old_v, cand_r));
    }

    // Check Form 2: `v_mov_b32` writes either inline after `s_and_saveexec` in `tb`,
    // OR in the `not_taken` commit block of `tb` (when `tb` branches via `s_cbranch_execz`).
    let mut scan_mov_commit = |blk_id: usize, start_i: usize, out_ptrs: &mut Vec<(u8, u8, Reg)>| {
        for (idx, inst) in prog.blocks[blk_id].insts.iter().enumerate().skip(start_i) {
            if inst.name() == "v_mov_b32"
                && let Fields::Valu(v) = &inst.fields
                && is_plain_valu(v)
                && let Some(Operand::Vector {
                    reg: dst,
                    dwords: 1,
                }) = v.dst
            {
                let out_v = chase_commit_dest(a, in_walk, blk_id, idx, dst);
                if let Some(0) = v.src.first().and_then(decode_int_const) {
                    let is_action = prog.blocks.iter().enumerate().any(|(b, blk)| {
                        in_walk[b]
                            && blk.insts.iter().any(|ci| {
                                matches!(ci.name(), "v_cmp_ne_u32" | "v_cmp_eq_u32")
                                    && matches!(&ci.fields, Fields::Valu(cv) if cv.src.iter().any(|o| decode_int_const(o) == Some(3)) && ci.read(Reg::V(out_v)).is_some())
                            })
                    });
                    if is_action {
                        *accept_first_hit = true;
                    }
                    continue;
                }
                let src_reg = match v.src.first() {
                    Some(Operand::Vector { reg, dwords: 1 }) => Reg::V(*reg),
                    Some(Operand::Scalar { code, dwords: 1 }) if *code < 128 => Reg::S(*code),
                    _ => continue,
                };
                if cand_t_vgpr.is_some_and(|tv| src_reg == Reg::V(tv)) || out_v == tmax_v {
                    continue;
                }
                if cand_hk_vgpr.is_some_and(|hv| src_reg == Reg::V(hv)) {
                    *out_hk_vgpr = Some(out_v);
                    continue;
                }
                if let Some((bi, bj)) = cand_bary_vgprs {
                    if src_reg == Reg::V(bi) {
                        *out_bary_i = Some(out_v);
                        continue;
                    }
                    if src_reg == Reg::V(bj) {
                        *out_bary_j = Some(out_v);
                        continue;
                    }
                }
                out_ptrs.push((out_v, out_v, src_reg));
            }
        }
    };
    if ptr_selects.is_empty() {
        if let Some(se_i) = saveexec_idx {
            scan_mov_commit(tb, se_i + 1, &mut ptr_selects);
        }
        if ptr_selects.is_empty()
            && let Exit::Branch { not_taken: cb, .. } = prog.blocks[tb].exit
            && in_walk[cb]
        {
            scan_mov_commit(cb, 0, &mut ptr_selects);
        }
        if out_hk_vgpr.is_none()
            && let Some(hv) = cand_hk_vgpr
        {
            *out_hk_vgpr = Some(hv);
        }
        if let Some((bi, bj)) = cand_bary_vgprs {
            if out_bary_i.is_none() {
                *out_bary_i = Some(bi);
            }
            if out_bary_j.is_none() {
                *out_bary_j = Some(bj);
            }
        }
    }

    // Filter out non-pointer `v_mov_b32` (like `v_mov_b32 v_tmp, lit(0xfe)` or `v_mov_b32` of
    // temporaries never live at `exit_b`) before classifying `Hit` vs `Instance`!
    let live_at_exit = compute_post_walk_live_vgprs(a, anchor.exit_b);
    let live_ptrs: Vec<(u8, u8, Reg)> = ptr_selects
        .into_iter()
        .filter(|&(ov, _, _)| live_at_exit.contains(&ov))
        .collect();

    let mut dummy_cand_hit = None;
    let mut dummy_cand_inst = None;
    classify_hit_and_inst_selects(
        a,
        anchor,
        &live_ptrs,
        &mut dummy_cand_hit,
        out_hit_vgpr,
        &mut dummy_cand_inst,
        out_inst_vgpr,
    );
}

/// Collects every VGPR that has at least one operand read in any block reachable from `exit_b`.
/// Unlike a naive non-EXEC-aware kill analysis, this never falsely drops outputs written under
/// narrowed `EXEC` masks downstream of `exit_b`.
fn compute_post_walk_reachable_reads(a: &Analysis<'_>, exit_b: usize) -> HashSet<u8> {
    let mut visited = vec![false; a.prog.blocks.len()];
    let mut stack = vec![exit_b];
    visited[exit_b] = true;
    let mut reads = HashSet::new();
    while let Some(b) = stack.pop() {
        for inst in &a.prog.blocks[b].insts {
            for r in ir::operand_reads(a.prog, inst) {
                if let Reg::V(v) = r {
                    reads.insert(v);
                }
            }
        }
        for succ in a.prog.blocks[b].exit.successors() {
            if !visited[succ] {
                visited[succ] = true;
                stack.push(succ);
            }
        }
    }
    reads
}

/// Backward VGPR liveness at `exit_b` ignoring reads inside other walk anchors
/// (which will be replaced by host ray-query markers, e.g. downstream walks whose
/// `Candidate` op supplies `CommittedHitKind` fresh rather than reading an upstream walk's VGPR).
fn compute_post_walk_live_outside_walks(
    a: &Analysis<'_>,
    anchors: &[WalkAnchor],
    exit_b: usize,
) -> HashSet<u8> {
    let n = a.prog.blocks.len();
    let in_any_walk = |b: usize| anchors.iter().any(|w| w.in_walk[b]);
    let mut live_in: Vec<HashSet<u8>> = vec![HashSet::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in a.rpo.iter().rev() {
            if let Some(w) = anchors.iter().find(|w| w.entry_b == b) {
                // Across another walk, pass through post-walk liveness (conservative for
                // registers preserved across it; skips internal dead reads inside the walk).
                let cur = live_in[w.exit_b].clone();
                if cur != live_in[b] {
                    live_in[b] = cur;
                    changed = true;
                }
                continue;
            }
            if in_any_walk(b) {
                continue;
            }
            let mut cur = HashSet::new();
            for succ in a.prog.blocks[b].exit.successors() {
                cur.extend(live_in[succ].iter().copied());
            }
            for inst in a.prog.blocks[b].insts.iter().rev() {
                let ops = ir::operand_reads(a.prog, inst);
                for &(r, _) in &inst.writes {
                    if let Reg::V(v) = r
                        && !ops.contains(&r)
                    {
                        cur.remove(&v);
                    }
                }
                for r in ops {
                    if let Reg::V(v) = r {
                        cur.insert(v);
                    }
                }
            }
            if cur != live_in[b] {
                live_in[b] = cur;
                changed = true;
            }
        }
    }
    live_in[exit_b].clone()
}

/// Standard backward liveness of VGPRs starting from `exit_b` through the rest of the CFG.
fn compute_post_walk_live_vgprs(a: &Analysis<'_>, exit_b: usize) -> HashSet<u8> {
    let n = a.prog.blocks.len();
    let mut live_in: Vec<HashSet<u8>> = vec![HashSet::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in a.rpo.iter().rev() {
            let mut cur = HashSet::new();
            for succ in a.prog.blocks[b].exit.successors() {
                cur.extend(live_in[succ].iter().copied());
            }
            for inst in a.prog.blocks[b].insts.iter().rev() {
                let ops = ir::operand_reads(a.prog, inst);
                for &(r, _) in &inst.writes {
                    if let Reg::V(v) = r {
                        // Conservative: only kill if not also an operand read.
                        if !ops.contains(&r) {
                            cur.remove(&v);
                        }
                    }
                }
                for r in ops {
                    if let Reg::V(v) = r {
                        cur.insert(v);
                    }
                }
            }
            if cur != live_in[b] {
                live_in[b] = cur;
                changed = true;
            }
        }
    }
    live_in[exit_b].clone()
}

/// Recovers `(FlagsSpec, commit_all_candidates)` from the walk's cull multiplier,
/// opacity force bits, dynamic flags VGPR, and `TriangleInfo`.
fn analyze_flags(
    a: &Analysis<'_>,
    anchor: &WalkAnchor,
    tri: &TriangleInfo,
) -> Option<(FlagsSpec, bool)> {
    let prog = a.prog;
    let in_walk = &anchor.in_walk;

    let mut static_flags = 0u32;
    let mut dynamic_flags: Option<ValSrc> = None;
    let mut cull_word = None;
    let mut force_opaque = false;
    let mut force_non_opaque = false;

    let extract_dyn_static_bits = |fv: u8, fv_ssa: Value| -> u32 {
        let Some(&fc) = a.val_def.get(&fv_ssa) else {
            let _ = fv;
            return 0;
        };
        let fi = a.inst(fc);
        match (fi.name(), &fi.fields) {
            ("v_or_b32", Fields::Valu(fv_f)) => {
                let mut bits = fv_f.src.iter().find_map(decode_int_const).unwrap_or(0);
                // Also inspect the other operand if it's `v_cndmask_b32 v, C0, C1, _`.
                for op in &fv_f.src {
                    if let Operand::Vector { reg, dwords: 1 } = *op
                        && let Some(sv) = fi.read(Reg::V(reg))
                        && let Some(&sc) = a.val_def.get(&sv)
                        && a.inst(sc).name() == "v_cndmask_b32"
                        && let Fields::Valu(sv_f) = &a.inst(sc).fields
                        && let (Some(c0), Some(c1)) = (
                            sv_f.src.first().and_then(decode_int_const),
                            sv_f.src.get(1).and_then(decode_int_const),
                        )
                    {
                        bits |= c0 & c1;
                    }
                }
                bits
            }
            ("v_cndmask_b32", Fields::Valu(fv_f)) => {
                if let (Some(c0), Some(c1)) = (
                    fv_f.src.first().and_then(decode_int_const),
                    fv_f.src.get(1).and_then(decode_int_const),
                ) {
                    c0 & c1
                } else {
                    0
                }
            }
            _ => 0,
        }
    };

    let mut inspect_cull_mul = |mul_ssa: Value| {
        let Some(&mc) = a.val_def.get(&mul_ssa) else {
            return;
        };
        let minst = a.inst(mc);
        if minst.name() != "v_mul_i32_i24" {
            return;
        }
        let Fields::Valu(mv) = &minst.fields else {
            return;
        };
        for op in &mv.src {
            if let Some(c) = decode_int_const(op) {
                match c {
                    0 => {}
                    1 => static_flags |= RF_CULL_BACK,
                    0xFFFF_FFFF => static_flags |= RF_CULL_FRONT,
                    _ => {}
                }
            } else if let Operand::Vector { reg: cv, dwords: 1 } = *op
                && let Some(mut cur_ssa) = minst.read(Reg::V(cv))
            {
                // Walk 0..=2 hops across `v_max_i32 v, -1, v` clamp to `v_bfe_i32 v_cull, v_flags, 4, 2`!
                for _ in 0..3 {
                    let Some(&bc) = a.val_def.get(&cur_ssa) else {
                        break;
                    };
                    let binst = a.inst(bc);
                    if binst.name() == "v_bfe_i32"
                        && let Fields::Valu(bv) = &binst.fields
                        && bv.src.get(1).and_then(decode_int_const) == Some(4)
                        && bv.src.get(2).and_then(decode_int_const) == Some(2)
                        && let Some(Operand::Vector { reg: fv, dwords: 1 }) = bv.src.first()
                        && !is_walk_written_vgpr(prog, in_walk, *fv)
                    {
                        dynamic_flags = Some(ValSrc::Vgpr(*fv));
                        if let Some(fv_ssa) = binst.read(Reg::V(*fv)) {
                            cull_word = Some(fv_ssa);
                            static_flags |= extract_dyn_static_bits(*fv, fv_ssa);
                        }
                        break;
                    }
                    if binst.name() == "v_max_i32"
                        && let Fields::Valu(xv) = &binst.fields
                        && let Some(Operand::Vector { reg: nv, dwords: 1 }) = xv
                            .src
                            .iter()
                            .find(|o| matches!(o, Operand::Vector { dwords: 1, .. }))
                        && let Some(nssa) = binst.read(Reg::V(*nv))
                    {
                        cur_ssa = nssa;
                        continue;
                    }
                    break;
                }
            }
        }
    };

    // 1. Scan for the cull-multiplier & state-word construction sequence:
    //    Fused (`bvh64`):
    //      `v_mul_i32_i24 vX, CULL_SRC, vY` -> `v_and_or_b32 vX, vX, 3, OP_SRC` -> `v_lshlrev_b32 vX, 2, vX`
    //    Unfused (`bvh32`):
    //      `v_mul_i32_i24 vX, CULL_SRC, vY` -> `v_and_b32 vX, 3, vX` -> `v_or_b32 vX, OP_SRC, vX` -> `v_lshlrev_b32 vX, 2, vX`.
    for &b in &a.rpo {
        if !in_walk[b] {
            continue;
        }
        let insts = &prog.blocks[b].insts;
        for (i, inst) in insts.iter().enumerate() {
            let Fields::Valu(v) = &inst.fields else {
                continue;
            };
            let Some(Operand::Vector {
                reg: dst,
                dwords: 1,
            }) = v.dst
            else {
                continue;
            };
            let shifts_by_2 = insts[i + 1..(i + 8).min(insts.len())].iter().any(|ni| {
                ni.name() == "v_lshlrev_b32"
                    && matches!(&ni.fields, Fields::Valu(nv) if nv.src.first().and_then(decode_int_const) == Some(2) && ni.read(Reg::V(dst)).is_some())
            });
            if !shifts_by_2 {
                continue;
            }
            if inst.name() == "v_and_or_b32" && v.src.get(1).and_then(decode_int_const) == Some(3) {
                match v.src.get(2).and_then(decode_int_const) {
                    Some(4) => force_opaque = true,
                    Some(8) => force_non_opaque = true,
                    _ => {}
                }
                if let Some(Operand::Vector { reg: sr, dwords: 1 }) = v.src.first()
                    && let Some(sv) = inst.read(Reg::V(*sr))
                {
                    inspect_cull_mul(sv);
                }
            } else if inst.name() == "v_or_b32" && v.src.len() == 2 {
                // Unfused `bvh32` sequence: one operand is `v_and_b32 ..., 3, v_mul`, the other is `OP_SRC`.
                for &(and_slot, op_slot) in &[(0usize, 1usize), (1usize, 0usize)] {
                    let Operand::Vector { reg: ar, dwords: 1 } = v.src[and_slot] else {
                        continue;
                    };
                    let Some(av) = inst.read(Reg::V(ar)) else {
                        continue;
                    };
                    let Some(&ac) = a.val_def.get(&av) else {
                        continue;
                    };
                    let ainst = a.inst(ac);
                    if ainst.name() == "v_and_b32"
                        && let Fields::Valu(avf) = &ainst.fields
                        && avf.src.iter().any(|o| decode_int_const(o) == Some(3))
                    {
                        match decode_int_const(&v.src[op_slot]) {
                            Some(4) => force_opaque = true,
                            Some(8) => force_non_opaque = true,
                            _ => {}
                        }
                        if let Some(Operand::Vector { reg: mr, dwords: 1 }) = avf
                            .src
                            .iter()
                            .find(|o| matches!(o, Operand::Vector { dwords: 1, .. }))
                            && let Some(mv) = ainst.read(Reg::V(*mr))
                        {
                            inspect_cull_mul(mv);
                        }
                        break;
                    }
                }
            }
        }
    }

    // The face-cull extraction consumes the whole flags word. The opacity
    // test may consume its lane-varying operand before an OR with constant
    // flags. Require the same SSA value and no change to either opacity bit.
    if tri.body_span.is_some()
        && let Some((_, opacity)) = tri.dynamic_opacity
    {
        let word = cull_word?;
        if word != opacity {
            let def = a.inst(*a.val_def.get(&word)?);
            if def.name() != "v_or_b32"
                || !matches!(&def.fields, Fields::Valu(v) if is_plain_valu(v)
                    && v.src.iter().any(|o| decode_int_const(o).is_some_and(|k| k & 0xc0 == 0))
                    && v.src.iter().any(|o| matches!(o, Operand::Vector { reg, dwords: 1 }
                        if def.read(Reg::V(*reg)) == Some(opacity))))
            {
                return None;
            }
        }
    }

    // Fallback: if dynamic opacity VGPR (`v14` in `b0f71128`) was found without a matching
    // `v_bfe_i32` cull extraction, use it as the dynamic flags VGPR and recover its static bits.
    if dynamic_flags.is_none()
        && let Some((dv, _)) = tri.dynamic_opacity
    {
        dynamic_flags = Some(ValSrc::Vgpr(dv));
        // Find any read of `dv` in walk to extract guaranteed static bits from its def.
        'dv_find: for &b in &a.rpo {
            if !in_walk[b] {
                continue;
            }
            for inst in &prog.blocks[b].insts {
                if let Some(dssa) = inst.read(Reg::V(dv)) {
                    static_flags |= extract_dyn_static_bits(dv, dssa);
                    break 'dv_find;
                }
            }
        }
    }

    if tri.accept_first_hit {
        static_flags |= RF_ACCEPT_FIRST_HIT;
    }

    let mut commit_all_candidates = false;
    if dynamic_flags.is_some() {
        // Dynamic flags shader (e.g. `b0f71128`): if no candidate body and dynamic opacity
        // test exists, non-opaque triangles must be committed inside `Proceed()` on lanes
        // without `CULL_NON_OPAQUE` (`0x80`).
        if tri.body_span.is_none() && tri.dynamic_opacity.is_some() {
            commit_all_candidates = true;
        }
    } else if force_non_opaque {
        static_flags |= RF_FORCE_NON_OPAQUE;
    } else if force_opaque || !tri.has_opacity_test {
        static_flags |= RF_FORCE_OPAQUE;
    } else if tri.body_span.is_none() {
        static_flags |= RF_CULL_NON_OPAQUE;
    }

    Some((
        FlagsSpec {
            static_flags,
            dynamic: dynamic_flags,
        },
        commit_all_candidates,
    ))
}

/// Recovers the 8-bit instance inclusion mask (`ValSrc::Const` or dynamic `ValSrc::Sgpr`/`Vgpr`).
fn analyze_mask(a: &Analysis<'_>, anchor: &WalkAnchor) -> Option<ValSrc> {
    let prog = a.prog;
    let in_walk = &anchor.in_walk;

    // Find the instance header `+48` load inside `in_walk`:
    //   - `bvh64`: `global_load_dwordx4 v[a:a+3]` (or `global_load_dword`) where addr has `| 48` or `offset:48`
    //   - `bvh32`: `s_load_dwordx4 s[a:a+3]` or `s_load_dword s_a` at offset `0x30` (48) or `s_or_b32 base, 48`!
    let mut inst_w48_work: Vec<Value> = Vec::new();
    for &b in &a.rpo {
        if !in_walk[b] {
            continue;
        }
        for inst in &prog.blocks[b].insts {
            let op = inst.name();
            if op.starts_with("global_load_dword")
                && let Fields::Flat { offset, addr, .. } = &inst.fields
            {
                let is_48 = *offset == 48
                    || {
                        addr.as_ref().is_some_and(|op| {
                        operand_regs(op).first().is_some_and(|&r| {
                            inst.read(r).is_some_and(|sv| {
                                a.val_def.get(&sv).is_some_and(|&dc| {
                                    let di = a.inst(dc);
                                    di.name() == "v_or_b32"
                                        && matches!(&di.fields, Fields::Valu(vv) if vv.src.iter().any(|o| decode_int_const(o) == Some(48)))
                                })
                            })
                        })
                    })
                    };
                if is_48 && let Some(&(_, w0)) = inst.writes.first() {
                    inst_w48_work.push(w0);
                }
            } else if op.starts_with("s_load_dword")
                && let Fields::Smem { base, offset, .. } = &inst.fields
            {
                let mut is_48 = *offset == 48;
                if !is_48
                    && let Some(&r0) = operand_regs(base).first()
                    && let Some(start_v) = inst.read(r0)
                {
                    let mut bfs = vec![start_v];
                    let mut seen_bfs = HashSet::from([start_v]);
                    for _hop in 0..6 {
                        let mut next = Vec::new();
                        for cur_v in bfs {
                            if let Some(&(pb, pi)) = a.phi_def.get(&cur_v) {
                                for &arg in &prog.blocks[pb].phis[pi].args {
                                    if seen_bfs.insert(arg) {
                                        next.push(arg);
                                    }
                                }
                                continue;
                            }
                            let Some(&dc) = a.val_def.get(&cur_v) else {
                                continue;
                            };
                            let di = a.inst(dc);
                            match (di.name(), &di.fields) {
                                (
                                    "s_or_b32" | "s_add_u32" | "s_add_i32",
                                    Fields::Sop { src, .. },
                                ) if src.iter().any(|o| decode_int_const(o) == Some(48)) => {
                                    is_48 = true;
                                    break;
                                }
                                (
                                    "v_or_b32" | "v_add_nc_u32" | "v_add_co_u32",
                                    Fields::Valu(vv),
                                ) if vv.src.iter().any(|o| decode_int_const(o) == Some(48)) => {
                                    is_48 = true;
                                    break;
                                }
                                (
                                    "v_readfirstlane_b32"
                                    | "v_mov_b32"
                                    | "s_mov_b32"
                                    | "v_cndmask_b32",
                                    _,
                                ) => {
                                    let ops = ir::operand_reads(prog, di);
                                    for &(rr, rv) in &di.reads {
                                        if ops.contains(&rr)
                                            && matches!(rr, Reg::V(_) | Reg::S(_))
                                            && !is_exec_reg(rr, prog.wave64)
                                            && seen_bfs.insert(rv)
                                        {
                                            next.push(rv);
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        if is_48 || next.is_empty() {
                            break;
                        }
                        bfs = next;
                    }
                }
                if is_48 && let Some(&(_, w0)) = inst.writes.first() {
                    inst_w48_work.push(w0);
                }
            }
        }
    }

    // Propagate `inst_w48` forward through phis and plain `v_mov_b32`/`s_mov_b32` inside `in_walk`!
    let mut inst_w48_vals: Vec<Value> = Vec::new();
    let mut seen_w48: HashSet<Value> = inst_w48_work.iter().copied().collect();
    while let Some(v) = inst_w48_work.pop() {
        inst_w48_vals.push(v);
        if let Some(puses) = a.phi_uses.get(&v) {
            for &(pb, pi) in puses {
                if in_walk[pb] {
                    let pv = prog.blocks[pb].phis[pi].value;
                    if seen_w48.insert(pv) {
                        inst_w48_work.push(pv);
                    }
                }
            }
        }
        if let Some(uses) = a.val_uses.get(&v) {
            for &(ub, ui) in uses {
                if !in_walk[ub] {
                    continue;
                }
                let uinst = &prog.blocks[ub].insts[ui];
                if matches!(uinst.name(), "v_mov_b32" | "s_mov_b32")
                    && let Some(&(_, wv)) = uinst.writes.first()
                    && seen_w48.insert(wv)
                {
                    inst_w48_work.push(wv);
                }
            }
        }
    }

    // Inspect direct uses of `inst_w48_vals` inside `in_walk` for mask tests!
    for w48 in inst_w48_vals {
        let Some(uses) = a.val_uses.get(&w48) else {
            continue;
        };
        for &(ub, ui) in uses {
            if !in_walk[ub] {
                continue;
            }
            let uinst = &prog.blocks[ub].insts[ui];
            let op = uinst.name();
            match &uinst.fields {
                Fields::Valu(v) => {
                    // 1. `v_and_b32 v_dst, lit(MASK << 24), v_w48` or `v_and_b32 v_dst, s_shifted, v_w48`
                    if op == "v_and_b32" {
                        for sop in &v.src {
                            if let Some(imm) = decode_int_const(sop)
                                && imm != 0
                                && (imm & 0x00FF_FFFF) == 0
                            {
                                return Some(ValSrc::Const(imm >> 24));
                            }
                            // Dynamic mask shifted `<< 24` into `sop`!
                            if let Some(dyn_src) = trace_shifted_24_mask(a, uinst, sop, in_walk) {
                                return Some(dyn_src);
                            }
                        }
                    }
                    // 2. `v_cmp_lt_u32 0x3fffffff, w48` / `v_cmp_gt_u32 w48, 0x3fffffff` => 0xC0
                    //    `v_cmp_lt_u32 0x00ffffff, w48` / `v_cmp_gt_u32 w48, 0x00ffffff` => 0xFF
                    if matches!(op, "v_cmp_lt_u32" | "v_cmp_gt_u32") {
                        for sop in &v.src {
                            match resolve_int_const(a, uinst, sop) {
                                Some(0x3FFF_FFFF) => return Some(ValSrc::Const(0xC0)),
                                Some(0x00FF_FFFF) => return Some(ValSrc::Const(0xFF)),
                                _ => {}
                            }
                        }
                    }
                    // 3. `v_cmp_gt_i32 0, w48` / `v_cmp_lt_i32 w48, 0` => bit 31 => 0x80
                    if matches!(op, "v_cmp_gt_i32" | "v_cmp_lt_i32")
                        && v.src.iter().any(|o| decode_int_const(o) == Some(0))
                    {
                        return Some(ValSrc::Const(0x80));
                    }
                    // 4. `v_lshrrev_b32 dst, SH, w48` (`SH in 24..=31`) => single bit `1 << (SH - 24)`
                    if op == "v_lshrrev_b32"
                        && let Some(sh @ 24..=31) = v.src.first().and_then(decode_int_const)
                    {
                        return Some(ValSrc::Const(1u32 << (sh - 24)));
                    }
                }
                Fields::Sop { src, .. } => {
                    if op == "s_and_b32" {
                        for sop in src {
                            if let Some(imm) = decode_int_const(sop)
                                && imm != 0
                                && (imm & 0x00FF_FFFF) == 0
                            {
                                return Some(ValSrc::Const(imm >> 24));
                            }
                            if let Some(dyn_src) = trace_shifted_24_mask(a, uinst, sop, in_walk) {
                                return Some(dyn_src);
                            }
                        }
                    }
                    if matches!(op, "s_cmp_lt_u32" | "s_cmp_gt_u32") {
                        for sop in src {
                            match resolve_int_const(a, uinst, sop) {
                                Some(0x3FFF_FFFF) => return Some(ValSrc::Const(0xC0)),
                                Some(0x00FF_FFFF) => return Some(ValSrc::Const(0xFF)),
                                _ => {}
                            }
                        }
                    }
                    if op == "s_cmp_lt_i32" && src.iter().any(|o| decode_int_const(o) == Some(0)) {
                        return Some(ValSrc::Const(0x80));
                    }
                    if op == "s_lshr_b32"
                        && let Some(sh @ 24..=31) = src.get(1).and_then(decode_int_const)
                    {
                        return Some(ValSrc::Const(1u32 << (sh - 24)));
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Resolves an operand to a constant u32 either directly or through 1-hop `s_mov`/`v_mov`/`s_brev`/`s_not`.
fn resolve_int_const(a: &Analysis<'_>, inst: &Inst, op: &Operand) -> Option<u32> {
    if let Some(c) = decode_int_const(op) {
        return Some(c);
    }
    let reg = match *op {
        Operand::Scalar { code, dwords: 1 } if code < 106 => Reg::S(code),
        Operand::Vector { reg, dwords: 1 } => Reg::V(reg),
        _ => return None,
    };
    let sv = inst.read(reg)?;
    let &dc = a.val_def.get(&sv)?;
    let def = a.inst(dc);
    match (def.name(), &def.fields) {
        ("s_mov_b32", Fields::Sop { src, .. }) => src.first().and_then(decode_int_const),
        ("s_brev_b32", Fields::Sop { src, .. }) => src
            .first()
            .and_then(decode_int_const)
            .map(u32::reverse_bits),
        ("s_not_b32", Fields::Sop { src, .. }) => {
            src.first().and_then(decode_int_const).map(|v| !v)
        }
        ("v_mov_b32", Fields::Valu(v)) => v.src.first().and_then(decode_int_const),
        _ => None,
    }
}

/// Checks if `sop` is produced by `s_lshl_b32 dst, src, 24` or `v_lshlrev_b32 dst, 24, src`
/// and resolves `src` to an entry-available `ValSrc::Sgpr` / `ValSrc::Vgpr`.
fn trace_shifted_24_mask(
    a: &Analysis<'_>,
    inst: &Inst,
    sop: &Operand,
    in_walk: &[bool],
) -> Option<ValSrc> {
    let reg = match *sop {
        Operand::Scalar { code, dwords: 1 } if code < 106 => Reg::S(code),
        Operand::Vector { reg, dwords: 1 } => Reg::V(reg),
        _ => return None,
    };
    let sv = inst.read(reg)?;
    let &dc = a.val_def.get(&sv)?;
    let def = a.inst(dc);
    match (def.name(), &def.fields) {
        ("s_lshl_b32", Fields::Sop { src, .. })
            if src.get(1).and_then(decode_int_const) == Some(24) =>
        {
            if let Some(Operand::Scalar { code, dwords: 1 }) = src.first() {
                // Ensure SGPR isn't overwritten in walk (or trace back to entry-live SGPR).
                let written = a.prog.blocks.iter().enumerate().any(|(b, blk)| {
                    in_walk[b] && blk.insts.iter().any(|i| i.write(Reg::S(*code)).is_some())
                });
                if !written {
                    return Some(ValSrc::Sgpr(*code));
                }
            }
        }
        ("v_lshlrev_b32", Fields::Valu(v))
            if v.src.first().and_then(decode_int_const) == Some(24) =>
        {
            if let Some(Operand::Vector { reg: vr, dwords: 1 }) = v.src.get(1)
                && !is_walk_written_vgpr(a.prog, in_walk, *vr)
            {
                return Some(ValSrc::Vgpr(*vr));
            }
        }
        _ => {}
    }
    None
}

/// Recovered iteration/pass-cap info from the walk.
struct CapInfo {
    limit: Option<ValSrc>,
    cap_flag_vgpr: Option<u8>,
    count_vgpr: Option<u8>,
}

fn analyze_pass_cap(a: &Analysis<'_>, anchor: &WalkAnchor) -> CapInfo {
    let prog = a.prog;
    let in_walk = &anchor.in_walk;
    let mut limit: Option<ValSrc> = None;
    let mut cap_flag_vgpr: Option<u8> = None;
    let mut count_vgpr: Option<u8> = None;

    let sgpr_written_in_walk = |s: u8| -> bool {
        prog.blocks
            .iter()
            .enumerate()
            .any(|(b, blk)| in_walk[b] && blk.insts.iter().any(|i| i.write(Reg::S(s)).is_some()))
    };

    // 1. Scalar wave pass counter (`s_add_i32/u32 s_cnt, s_cnt, 1` or `s_addk_i32 s_cnt, 1`):
    for &b in &a.rpo {
        if !in_walk[b] {
            continue;
        }
        for inst in &prog.blocks[b].insts {
            let op = inst.name();
            let is_s_inc = match (op, &inst.fields) {
                ("s_add_i32" | "s_add_u32", Fields::Sop { src, .. }) => {
                    src.iter().any(|o| decode_int_const(o) == Some(1))
                }
                ("s_addk_i32", Fields::Sop { imm: Some(1), .. }) => true,
                _ => false,
            };
            if !is_s_inc {
                continue;
            }
            let Some(&(Reg::S(cnt_s), cnt_val)) = inst.writes.first() else {
                continue;
            };
            // Check uses of `cnt_val` for a cap compare (`s_cmp_*` / `s_cmpk_*`) or copy to VGPR!
            let Some(uses) = a.val_uses.get(&cnt_val) else {
                continue;
            };
            let mut found_cap = false;
            for &(ub, ui) in uses {
                if !in_walk[ub] {
                    continue;
                }
                let uinst = &prog.blocks[ub].insts[ui];
                let uop = uinst.name();
                if let Fields::Sop { src, imm, .. } = &uinst.fields {
                    // `s_cmp_eq_u32 s_cnt, -1` (`0xFFFF_FFFF`): unlimited loop sentinel that still
                    // emits a `cap_flag` VGPR (`0` / `-1` -> `Meaning::Zero`!).
                    let is_unlimited_eq = uop == "s_cmp_eq_u32"
                        && src.iter().any(|o| decode_int_const(o) == Some(u32::MAX));
                    let parsed = match uop {
                        "s_cmp_le_u32" | "s_cmp_lt_u32" | "s_cmp_ge_u32" | "s_cmp_gt_u32" => {
                            match src.as_slice() {
                                [Operand::Scalar { code: c0, .. }, rhs] if *c0 == cnt_s => {
                                    if let Some(k) = decode_int_const(rhs) {
                                        let lim = if uop == "s_cmp_gt_u32" {
                                            k.saturating_add(1)
                                        } else {
                                            k
                                        };
                                        Some(ValSrc::Const(lim))
                                    } else if let Operand::Scalar {
                                        code: lim_s,
                                        dwords: 1,
                                    } = *rhs
                                        && !sgpr_written_in_walk(lim_s)
                                    {
                                        Some(ValSrc::Sgpr(lim_s))
                                    } else {
                                        None
                                    }
                                }
                                [lhs, Operand::Scalar { code: c1, .. }] if *c1 == cnt_s => {
                                    if let Some(k) = decode_int_const(lhs) {
                                        let lim = if uop == "s_cmp_lt_u32" {
                                            k.saturating_add(1)
                                        } else {
                                            k
                                        };
                                        Some(ValSrc::Const(lim))
                                    } else if let Operand::Scalar {
                                        code: lim_s,
                                        dwords: 1,
                                    } = *lhs
                                        && !sgpr_written_in_walk(lim_s)
                                    {
                                        Some(ValSrc::Sgpr(lim_s))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            }
                        }
                        "s_cmpk_gt_u32" | "s_cmpk_ge_u32" | "s_cmpk_lt_u32" | "s_cmpk_le_u32" => {
                            imm.map(|im| {
                                let k = u32::from(im);
                                let lim = if uop == "s_cmpk_gt_u32" || uop == "s_cmpk_le_u32" {
                                    k.saturating_add(1)
                                } else {
                                    k
                                };
                                ValSrc::Const(lim)
                            })
                        }
                        _ => None,
                    };
                    let is_real_cap = parsed.is_some_and(|lim| match lim {
                        ValSrc::Sgpr(_) | ValSrc::Vgpr(_) => true,
                        ValSrc::Const(k) => k >= 0x100,
                    });
                    if is_real_cap || is_unlimited_eq {
                        if is_real_cap {
                            limit = parsed;
                        }
                        found_cap = true;
                        let live = compute_post_walk_reachable_reads(a, anchor.exit_b);
                        // Pattern 1 (in the SAME block `ub` right after `s_cmp_*`):
                        //   `s_cselect_b32 sX, 1, 0; v_and_b32 vCap, sX, 1; v_cmp_eq_u32 mask, 1, vCap; v_cndmask_b32 vCap, 0, -1, mask`
                        let ub_insts = &prog.blocks[ub].insts;
                        for ci in &ub_insts[(ui + 1)..(ui + 14).min(ub_insts.len())] {
                            if ci.name() == "v_cndmask_b32"
                                && let Fields::Valu(cv) = &ci.fields
                                && decode_int_const(&cv.src[0]) == Some(0)
                                && decode_int_const(&cv.src[1]) == Some(u32::MAX)
                                && let Some(Operand::Vector {
                                    reg: cap_v,
                                    dwords: 1,
                                }) = cv.dst
                                && live.contains(&cap_v)
                            {
                                cap_flag_vgpr = Some(cap_v);
                                break;
                            }
                        }
                        // Pattern 2 (in a successor branch of `ub`): `v_mov_b32 v_cap, -1`
                        if cap_flag_vgpr.is_none()
                            && let Exit::Branch { taken, not_taken } = prog.blocks[ub].exit
                        {
                            for succ in [taken, not_taken] {
                                if !in_walk[succ] {
                                    continue;
                                }
                                for ci in &prog.blocks[succ].insts {
                                    if ci.name() == "v_mov_b32"
                                        && let Fields::Valu(cv) = &ci.fields
                                        && cv.src.first().and_then(decode_int_const)
                                            == Some(u32::MAX)
                                        && let Some(Operand::Vector {
                                            reg: cap_v,
                                            dwords: 1,
                                        }) = cv.dst
                                        && live.contains(&cap_v)
                                    {
                                        cap_flag_vgpr = Some(cap_v);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if found_cap {
                // Also check if `cnt_val` (or its loop phi) is moved to a VGPR live at `exit_b`
                // (`v_mov_b32 v_cnt, s_cnt`, e.g. `be59cd59` sites 2 & 3!).
                let live = compute_post_walk_reachable_reads(a, anchor.exit_b);
                for &(ub, ui) in uses {
                    if !in_walk[ub] {
                        continue;
                    }
                    let uinst = &prog.blocks[ub].insts[ui];
                    if uinst.name() == "v_mov_b32"
                        && let Fields::Valu(v) = &uinst.fields
                        && let Some(Operand::Vector { reg: cv, dwords: 1 }) = v.dst
                        && live.contains(&cv)
                    {
                        count_vgpr = Some(cv);
                    }
                }
            }
        }
    }

    // 2. Per-lane VGPR pass counter (`v_add_nc_u32 v_cnt, 1, v_cnt` compared against
    //    `0xFFFE..=0xFFFF` OR an entry-live SGPR like `v_cmp_le_u32 s47, v20`):
    if limit.is_none() {
        let mut inc_vgprs: HashSet<u8> = HashSet::new();
        for &b in &a.rpo {
            if !in_walk[b] {
                continue;
            }
            for inst in &prog.blocks[b].insts {
                if inst.name() == "v_add_nc_u32"
                    && let Fields::Valu(v) = &inst.fields
                    && let Some(Operand::Vector {
                        reg: dst,
                        dwords: 1,
                    }) = v.dst
                    && v.src.iter().any(|o| decode_int_const(o) == Some(1))
                    && v.src
                        .iter()
                        .any(|o| matches!(*o, Operand::Vector { reg, dwords: 1 } if reg == dst))
                {
                    inc_vgprs.insert(dst);
                }
            }
        }
        for &b in &a.rpo {
            if !in_walk[b] {
                continue;
            }
            for inst in &prog.blocks[b].insts {
                let op = inst.name();
                if !matches!(
                    op,
                    "v_cmp_gt_u32" | "v_cmp_lt_u32" | "v_cmp_ge_u32" | "v_cmp_le_u32"
                ) {
                    continue;
                }
                let Fields::Valu(v) = &inst.fields else {
                    continue;
                };
                match v.src.as_slice() {
                    [lhs, Operand::Vector { reg: cv, dwords: 1 }] if inc_vgprs.contains(cv) => {
                        if let Some(k @ 0xFFFE..=0xFFFF) = decode_int_const(lhs) {
                            let lim = if op == "v_cmp_lt_u32" || k == 0xFFFE {
                                0xFFFF
                            } else {
                                k
                            };
                            limit = Some(ValSrc::Const(lim));
                            count_vgpr = Some(*cv);
                        } else if let Operand::Scalar {
                            code: lim_s,
                            dwords: 1,
                        } = *lhs
                            && lim_s < 106
                            && !sgpr_written_in_walk(lim_s)
                        {
                            limit = Some(ValSrc::Sgpr(lim_s));
                            count_vgpr = Some(*cv);
                        }
                    }
                    [Operand::Vector { reg: cv, dwords: 1 }, rhs] if inc_vgprs.contains(cv) => {
                        if let Some(k @ 0xFFFE..=0xFFFF) = decode_int_const(rhs) {
                            let lim = if op == "v_cmp_gt_u32" || k == 0xFFFE {
                                0xFFFF
                            } else {
                                k
                            };
                            limit = Some(ValSrc::Const(lim));
                            count_vgpr = Some(*cv);
                        } else if let Operand::Scalar {
                            code: lim_s,
                            dwords: 1,
                        } = *rhs
                            && lim_s < 106
                            && !sgpr_written_in_walk(lim_s)
                        {
                            limit = Some(ValSrc::Sgpr(lim_s));
                            count_vgpr = Some(*cv);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    CapInfo {
        limit,
        cap_flag_vgpr,
        count_vgpr,
    }
}

/// Classifies a `global_load_dword` instruction's BVH structure [`Field`] from its
/// address computation (`+48`, `+52`, `+60`, `+112`, or triangle `+48`/`+52/+56`).
fn classify_bvh_field_load(
    a: &Analysis<'_>,
    load_coord: (usize, usize),
    hit_vals: &HashSet<Value>,
    inst_vals: &HashSet<Value>,
    base_vals: &HashSet<Value>,
) -> Option<Field> {
    let inst = a.inst(load_coord);
    if inst.name() != "global_load_dword" {
        return None;
    }
    let Fields::Flat { addr, offset, .. } = &inst.fields else {
        return None;
    };
    let addr_regs = addr.as_ref().map(operand_regs).unwrap_or_default();
    let seed_vals: Vec<Value> = addr_regs.iter().filter_map(|&r| inst.read(r)).collect();

    // Backward BFS (bounded depth) collecting OR/ADD byte offsets and provenance tags.
    let mut from_hit = false;
    let mut from_inst = false;
    let mut from_base = false;
    let mut byte_offs: Vec<u32> = Vec::new();
    let mut has_tri_prim_sel = false;
    if *offset > 0 {
        byte_offs.push(*offset as u32);
    }

    let mut work = seed_vals;
    let mut seen: HashSet<Value> = work.iter().copied().collect();
    while let Some(v) = work.pop() {
        if hit_vals.contains(&v) {
            from_hit = true;
            continue;
        }
        if inst_vals.contains(&v) {
            from_inst = true;
            continue;
        }
        if base_vals.contains(&v) {
            from_base = true;
            continue;
        }
        if let Some(&(pb, pi)) = a.phi_def.get(&v) {
            for &arg in &a.prog.blocks[pb].phis[pi].args {
                if seen.insert(arg) {
                    work.push(arg);
                }
            }
            continue;
        }
        let Some(&dc) = a.val_def.get(&v) else {
            continue;
        };
        let def = a.inst(dc);
        let op = def.name();
        match &def.fields {
            Fields::Valu(vv) => {
                if matches!(op, "v_or_b32" | "v_add_nc_u32" | "v_add_co_u32") {
                    for sop in &vv.src {
                        if let Some(k) = decode_int_const(sop)
                            && matches!(k, 48 | 52 | 56 | 60 | 112)
                        {
                            byte_offs.push(k);
                        }
                    }
                } else if (op == "v_cndmask_b32"
                    && vv
                        .src
                        .iter()
                        .take(2)
                        .any(|o| decode_int_const(o) == Some(52)))
                    || (op == "v_lshl_add_u32"
                        && vv.src.get(2).and_then(decode_int_const) == Some(52))
                {
                    has_tri_prim_sel = true;
                }
                if !op.starts_with("v_cmp") {
                    let ops = ir::operand_reads(a.prog, def);
                    // Step across a miss-branch `v_mov_b32 v_dst, -1` immediately preceding
                    // `s_andn2_b32/64 exec` (e.g. `36f04a4e` `0x1078..0x109c` `InstanceIndex`!).
                    let flip_mov = op == "v_mov_b32"
                        && vv.src.first().and_then(decode_int_const) == Some(u32::MAX)
                        && a.prog.blocks[dc.0].insts[dc.1 + 1..].iter().any(|ni| {
                            ni.name().starts_with("s_andn2_b")
                                && ni
                                    .writes
                                    .iter()
                                    .any(|&(r, _)| is_exec_reg(r, a.prog.wave64))
                        });
                    for &(r, rv) in &def.reads {
                        if (ops.contains(&r) || flip_mov)
                            && matches!(r, Reg::V(_) | Reg::S(_))
                            && !is_exec_reg(r, a.prog.wave64)
                            && seen.insert(rv)
                        {
                            work.push(rv);
                        }
                    }
                }
            }
            Fields::Sop { src, .. } => {
                if matches!(op, "s_or_b32" | "s_add_u32" | "s_add_i32") {
                    for sop in src {
                        if let Some(k) = decode_int_const(sop)
                            && matches!(k, 48 | 52 | 56 | 60 | 112)
                        {
                            byte_offs.push(k);
                        }
                    }
                }
                if !op.starts_with("s_cmp") && !op.starts_with("s_bitcmp") {
                    let ops = ir::operand_reads(a.prog, def);
                    for &(r, rv) in &def.reads {
                        if ops.contains(&r)
                            && matches!(r, Reg::S(_))
                            && !is_exec_reg(r, a.prog.wave64)
                            && seen.insert(rv)
                        {
                            work.push(rv);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if from_hit || from_base {
        if has_tri_prim_sel || byte_offs.contains(&52) || byte_offs.contains(&56) {
            return Some(Field::Primitive);
        }
        if byte_offs.contains(&48) {
            return Some(Field::Geometry);
        }
    }
    if from_inst {
        if byte_offs.contains(&112) {
            return Some(Field::InstanceIndex);
        }
        if byte_offs.contains(&60) || byte_offs.contains(&56) {
            return Some(Field::Base);
        }
        if byte_offs.contains(&52) {
            return Some(Field::Contribution);
        }
        if byte_offs.contains(&48) {
            return Some(Field::InstanceId);
        }
    }
    None
}

/// Collects all SSA values defined inside `in_walk` (excluding `body_mask` if present) for `regs`.
fn walk_reg_defs(
    prog: &Program,
    in_walk: &[bool],
    body: Option<&RawBodySpan>,
    regs: &[Reg],
) -> HashSet<Value> {
    let mut vals = HashSet::new();
    let in_body = |b: usize, i: usize| -> bool {
        body.is_some_and(|rb| {
            rb.block_mask[b]
                && (b != rb.c_coord.0 || i >= rb.c_coord.1)
                && (b != rb.j_coord.0 || i < rb.j_coord.1)
        })
    };
    let body_owns_phis =
        |b: usize| -> bool { body.is_some_and(|rb| rb.block_mask[b] && b != rb.c_coord.0) };
    for (b, blk) in prog.blocks.iter().enumerate() {
        if !in_walk[b] {
            continue;
        }
        if !body_owns_phis(b) {
            for phi in &blk.phis {
                if regs.contains(&phi.reg) {
                    vals.insert(phi.value);
                }
            }
        }
        for (i, inst) in blk.insts.iter().enumerate() {
            if !in_body(b, i) {
                for &(r, v) in &inst.writes {
                    if regs.contains(&r) {
                        vals.insert(v);
                    }
                }
            }
        }
    }
    vals
}

/// Builds the full [`Body`] descriptor for a walk with a detected `RawBodySpan`:
/// - discovers all walk-defined registers live-in to `C` (including `bvh32` scalar instance/offset regs!)
/// - classifies all candidate `global_load_dword` field loads inside `[C..J)`
/// - discovers all bare non-waterfall `v_readfirstlane_b32` (`descalarized_reads`) and dynamic
///   `s_load_*` (`nonuniform_loads`) inside `[C..J)`.
fn build_candidate_body(
    a: &Analysis<'_>,
    anchor: &WalkAnchor,
    tri: &TriangleInfo,
    raw: &RawBodySpan,
) -> Result<Body, String> {
    let prog = a.prog;
    let in_walk = &anchor.in_walk;
    let in_body = |b: usize, i: usize| -> bool {
        raw.block_mask[b]
            && (b != raw.c_coord.0 || i >= raw.c_coord.1)
            && (b != raw.j_coord.0 || i < raw.j_coord.1)
    };

    // 1. Find walk-defined registers (excluding body instructions).
    let mut walk_defs: HashSet<Reg> = HashSet::new();
    for (b, blk) in prog.blocks.iter().enumerate() {
        if !in_walk[b] {
            continue;
        }
        for (i, inst) in blk.insts.iter().enumerate() {
            if !in_body(b, i) {
                for &(r, _) in &inst.writes {
                    if !is_exec_reg(r, prog.wave64) && !matches!(r, Reg::Scc) {
                        walk_defs.insert(r);
                    }
                }
            }
        }
    }

    // 2. Find registers read inside `[C..J)` before being written inside `[C..J)`.
    let n = prog.blocks.len();
    let mut body_live_in: Vec<HashSet<Reg>> = vec![HashSet::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in a.rpo.iter().rev() {
            if !raw.block_mask[b] {
                continue;
            }
            let lo = if b == raw.c_coord.0 { raw.c_coord.1 } else { 0 };
            let hi = if b == raw.j_coord.0 {
                raw.j_coord.1
            } else {
                prog.blocks[b].insts.len()
            };
            let mut cur = HashSet::new();
            if b != raw.j_coord.0 {
                for succ in prog.blocks[b].exit.successors() {
                    if raw.block_mask[succ] {
                        cur.extend(body_live_in[succ].iter().copied());
                    }
                }
            }
            for i in (lo..hi).rev() {
                let inst = &prog.blocks[b].insts[i];
                let ops = ir::operand_reads(prog, inst);
                for &(r, _) in &inst.writes {
                    if !ops.contains(&r) {
                        cur.remove(&r);
                    }
                }
                for r in ops {
                    if !is_exec_reg(r, prog.wave64) && !matches!(r, Reg::Scc) {
                        cur.insert(r);
                    }
                }
            }
            if cur != body_live_in[b] {
                body_live_in[b] = cur;
                changed = true;
            }
        }
    }

    let mut needed_at_c: Vec<Reg> = body_live_in[raw.c_coord.0]
        .iter()
        .copied()
        .filter(|r| walk_defs.contains(r))
        .collect();
    needed_at_c.sort();

    // Ensure the candidate Hit pointer is always included (required by `sites.rs:2056`).
    let hit_v = tri
        .cand_hit_vgpr
        .ok_or_else(|| "missing cand_hit_vgpr".to_string())?;
    if !needed_at_c.contains(&Reg::V(hit_v)) {
        needed_at_c.push(Reg::V(hit_v));
    }

    // 3. Map every needed walk-defined register at `C` to its `Meaning`, hoisting any
    //    pure same-block VALU instruction scheduled immediately before `C` (e.g. `v_min_f32`
    //    hoisted above `HitKind`'s `v_cndmask_b32` in `3adb6fc8`/`306e8053`) into `prelude`!
    let mut prelude_indices: Vec<usize> = Vec::new();
    let mut work_needed: Vec<Reg> = needed_at_c;
    let mut processed: HashSet<Reg> = HashSet::new();
    let mut candidates: Vec<(Reg, Meaning)> = Vec::new();
    let mut idx = 0;
    while idx < work_needed.len() {
        let reg = work_needed[idx];
        idx += 1;
        if !processed.insert(reg) {
            continue;
        }
        if reg == Reg::V(hit_v) {
            candidates.push((reg, Meaning::Hit));
        } else if tri.cand_inst_reg == Some(reg) {
            candidates.push((reg, Meaning::Instance));
        } else if tri.cand_t_vgpr.is_some_and(|tv| reg == Reg::V(tv)) {
            candidates.push((reg, Meaning::T));
        } else if tri.cand_hk_vgpr.is_some_and(|hv| reg == Reg::V(hv)) {
            candidates.push((reg, Meaning::HitKind));
        } else if tri.out_hk_vgpr.is_some_and(|hv| reg == Reg::V(hv)) {
            candidates.push((reg, Meaning::CommittedHitKind));
        } else if tri.cand_ccw_vgpr.is_some_and(|cv| reg == Reg::V(cv)) {
            candidates.push((reg, Meaning::Zero));
        } else if let Some((bi, _)) = tri.cand_bary_vgprs
            && reg == Reg::V(bi)
        {
            candidates.push((reg, Meaning::BaryI));
        } else if let Some((_, bj)) = tri.cand_bary_vgprs
            && reg == Reg::V(bj)
        {
            candidates.push((reg, Meaning::BaryJ));
        } else if let Reg::S(s) = reg {
            if let Some(k) = find_walk_scalar_const(a, in_walk, raw, s) {
                candidates.push((reg, Meaning::Const(k)));
            } else {
                candidates.push((reg, Meaning::Instance));
            }
        } else if let Some(m) = infer_extra_cand_vgpr(a, in_walk, raw, reg, tri) {
            candidates.push((reg, m));
        } else if let Some(p_idx) = find_hoisted_prelude_inst(a, raw, reg, &prelude_indices) {
            prelude_indices.push(p_idx);
            let p_inst = &prog.blocks[raw.c_coord.0].insts[p_idx];
            for r in ir::operand_reads(prog, p_inst) {
                if !is_exec_reg(r, prog.wave64) && !matches!(r, Reg::Scc) && walk_defs.contains(&r)
                {
                    work_needed.push(r);
                }
            }
        } else {
            return Err(format!("unknown walk-defined live-in {reg:?}"));
        }
    }
    prelude_indices.sort_unstable();
    let prelude: Vec<usize> = prelude_indices
        .iter()
        .map(|&pi| prog.blocks[raw.c_coord.0].insts[pi].machine.offset)
        .collect();

    // 4. Discover all candidate `global_load_dword` field loads inside `[C..J)` (iteratively so
    //    `Base` loads seed downstream `Geometry`/`Primitive` loads!).
    let hit_vals = walk_reg_defs(prog, in_walk, Some(raw), &[Reg::V(hit_v)]);
    let inst_regs: Vec<Reg> = candidates
        .iter()
        .filter_map(|&(r, m)| (m == Meaning::Instance).then_some(r))
        .collect();
    let inst_vals = walk_reg_defs(prog, in_walk, Some(raw), &inst_regs);

    let mut body_loads: Vec<(usize, Field)> = Vec::new();
    let mut base_vals: HashSet<Value> = HashSet::new();
    let mut seen_loads: HashSet<usize> = HashSet::new();
    let mut changed_loads = true;
    while changed_loads {
        changed_loads = false;
        for &b in &a.rpo {
            if !raw.block_mask[b] {
                continue;
            }
            for (i, inst) in prog.blocks[b].insts.iter().enumerate() {
                if !in_body(b, i) || seen_loads.contains(&inst.machine.offset) {
                    continue;
                }
                if let Some(fld) =
                    classify_bvh_field_load(a, (b, i), &hit_vals, &inst_vals, &base_vals)
                {
                    seen_loads.insert(inst.machine.offset);
                    body_loads.push((inst.machine.offset, fld));
                    if fld == Field::Base
                        && let Some(&(_, wv)) = inst.writes.first()
                    {
                        base_vals.insert(wv);
                    }
                    changed_loads = true;
                }
            }
        }
    }

    // 5. Discover bare non-waterfall `v_readfirstlane_b32` (`descalarized_reads`) and
    //    dynamic `s_load_*` (`nonuniform_loads`) inside `[C..J)`.
    let wf_reads: HashSet<Value> = a
        .tracked
        .as_ref()
        .map(|t| t.waterfall.reads.iter().copied().collect())
        .unwrap_or_default();
    let wf_loads: HashSet<(usize, usize)> = a
        .tracked
        .as_ref()
        .map(|t| t.waterfall.loads.iter().copied().collect())
        .unwrap_or_default();

    let mut descalarized_reads = Vec::new();
    let mut nonuniform_loads = Vec::new();
    for &b in &a.rpo {
        if !raw.block_mask[b] {
            continue;
        }
        for (i, inst) in prog.blocks[b].insts.iter().enumerate() {
            if !in_body(b, i) {
                continue;
            }
            let op = inst.name();
            if op == "v_readfirstlane_b32" {
                let is_wf = inst.writes.iter().any(|&(_, v)| wf_reads.contains(&v));
                if !is_wf {
                    descalarized_reads.push(inst.machine.offset);
                }
            } else if op.starts_with("s_load_")
                && let Some(addr) = a.scalar_addr.get(&(b, i))
                && addr.param != resource::MEMORY
                && addr.dynamic.is_some()
                && !wf_loads.contains(&(b, i))
            {
                nonuniform_loads.push(inst.machine.offset);
            }
        }
    }

    Ok(Body {
        c: prog.blocks[raw.c_coord.0].insts[raw.c_coord.1]
            .machine
            .offset,
        j: prog.blocks[raw.j_coord.0].insts[raw.j_coord.1]
            .machine
            .offset,
        decision: raw.decision,
        commit: raw.commit,
        abort_on_commit: tri.accept_first_hit,
        prelude,
        candidates,
        loads: body_loads,
        descalarized_reads,
        nonuniform_loads,
    })
}

/// Finds a pure VALU instruction in `raw.c_coord.0` immediately before `C` that defines `reg`
/// and is independent of intervening instructions before `C` (safe to sink into `Body::prelude`).
fn find_hoisted_prelude_inst(
    a: &Analysis<'_>,
    raw: &RawBodySpan,
    reg: Reg,
    existing_prelude: &[usize],
) -> Option<usize> {
    let Reg::V(_) = reg else { return None };
    let (cb, ci) = raw.c_coord;
    let insts = &a.prog.blocks[cb].insts;
    let p_idx = (0..ci).rev().find(|&k| insts[k].write(reg).is_some())?;
    if existing_prelude.contains(&p_idx) {
        return None;
    }
    let p_inst = &insts[p_idx];
    if !matches!(&p_inst.fields, Fields::Valu(v) if is_plain_valu(v))
        || p_inst.name().starts_with("v_cmp")
        || p_inst.name().starts_with("v_read")
        || p_inst.name().starts_with("v_write")
        || p_inst.name().contains("mac_")
        || p_inst.writes.iter().any(|&(r, _)| !matches!(r, Reg::V(_)))
    {
        return None;
    }
    let p_reads = ir::operand_reads(a.prog, p_inst);
    for mid in (p_idx + 1)..ci {
        if existing_prelude.contains(&mid) {
            continue;
        }
        let m_inst = &insts[mid];
        let m_reads = ir::operand_reads(a.prog, m_inst);
        if p_inst.writes.iter().any(|&(r, _)| m_reads.contains(&r)) {
            return None;
        }
        if m_inst.writes.iter().any(|&(r, _)| p_reads.contains(&r)) {
            return None;
        }
    }
    Some(p_idx)
}

/// Checks if scalar register `s` is defined as a compile-time integer constant inside the walk
/// reaching `C` (e.g. `s_mov_b32 s1, 0xff`).
fn find_walk_scalar_const(
    a: &Analysis<'_>,
    in_walk: &[bool],
    raw: &RawBodySpan,
    s: u8,
) -> Option<u32> {
    let in_body = |b: usize, i: usize| -> bool {
        raw.block_mask[b]
            && (b != raw.c_coord.0 || i >= raw.c_coord.1)
            && (b != raw.j_coord.0 || i < raw.j_coord.1)
    };
    let mut found = None;
    for (b, blk) in a.prog.blocks.iter().enumerate() {
        if !in_walk[b] {
            continue;
        }
        for (i, inst) in blk.insts.iter().enumerate() {
            if in_body(b, i) {
                continue;
            }
            if inst.write(Reg::S(s)).is_some() {
                if inst.name() == "s_mov_b32"
                    && let Fields::Sop { src, .. } = &inst.fields
                    && let Some(k) = src.first().and_then(decode_int_const)
                {
                    if found.is_some_and(|prev| prev != k) {
                        return None;
                    }
                    found = Some(k);
                } else {
                    return None;
                }
            }
        }
    }
    found
}

/// Attempts to map an extra walk-defined VGPR live-in to `C` (e.g. a `v_mov_b32` copy of
/// `cand_hit`, `cand_inst`, `cand_t`, or `0`).
fn infer_extra_cand_vgpr(
    a: &Analysis<'_>,
    in_walk: &[bool],
    raw: &RawBodySpan,
    reg: Reg,
    tri: &TriangleInfo,
) -> Option<Meaning> {
    let Reg::V(v) = reg else { return None };
    // Look at the first use of `reg` inside the body to find its incoming SSA value.
    for &b in &a.rpo {
        if !raw.block_mask[b] {
            continue;
        }
        let lo = if b == raw.c_coord.0 { raw.c_coord.1 } else { 0 };
        let hi = if b == raw.j_coord.0 {
            raw.j_coord.1
        } else {
            a.prog.blocks[b].insts.len()
        };
        for inst in &a.prog.blocks[b].insts[lo..hi] {
            if let Some(sv) = inst.read(Reg::V(v))
                && let Some(&dc) = a.val_def.get(&sv)
                && in_walk[dc.0]
            {
                let def = a.inst(dc);
                if def.name() == "v_mov_b32"
                    && let Fields::Valu(vv) = &def.fields
                {
                    if let Some(0) = vv.src.first().and_then(decode_int_const) {
                        return Some(Meaning::Zero);
                    }
                    if let Some(Operand::Scalar { code, dwords: 1 }) = vv.src.first()
                        && tri.cand_inst_reg == Some(Reg::S(*code))
                    {
                        return Some(Meaning::Instance);
                    }
                    if let Some(Operand::Vector {
                        reg: src_v,
                        dwords: 1,
                    }) = vv.src.first()
                    {
                        if tri.cand_inst_reg == Some(Reg::V(*src_v)) {
                            return Some(Meaning::Instance);
                        }
                        if tri.cand_t_vgpr == Some(*src_v) {
                            return Some(Meaning::T);
                        }
                        if tri.cand_hk_vgpr == Some(*src_v) {
                            return Some(Meaning::HitKind);
                        }
                    }
                }
                if def.name() == "v_bfe_u32"
                    && let Fields::Valu(vv) = &def.fields
                    && vv.src.get(1).and_then(decode_int_const) == Some(1)
                    && vv.src.get(2).and_then(decode_int_const) == Some(1)
                {
                    return Some(Meaning::Zero);
                }
            }
        }
    }
    // Check if `reg` feeds an instance field address (`| 48`, `| 52`, `| 60`, `| 112`) inside `[C..J)`!
    for &b in &a.rpo {
        if !raw.block_mask[b] {
            continue;
        }
        let lo = if b == raw.c_coord.0 { raw.c_coord.1 } else { 0 };
        let hi = if b == raw.j_coord.0 {
            raw.j_coord.1
        } else {
            a.prog.blocks[b].insts.len()
        };
        for inst in &a.prog.blocks[b].insts[lo..hi] {
            if inst.name() == "v_or_b32"
                && let Fields::Valu(vv) = &inst.fields
                && let Some(imm) = vv.src.iter().find_map(decode_int_const)
                && matches!(imm, 48 | 52 | 60 | 112)
                && addr_or_traces_to_reg(a, inst, reg)
            {
                return Some(Meaning::Instance);
            }
        }
    }
    None
}

/// Verify a lane split on a merged hit. The continuation runs only after
/// a near hit, and the far query only after a miss in the merged state.
/// Both pointer registers must be merged from precisely these walks
/// or an explicit zero on a bypass edge.
fn verify_walk_chain(
    a: &Analysis<'_>,
    anchors: &[WalkAnchor],
    sites: &[Site],
    members: [usize; 3],
    hit: Reg,
    instance: Reg,
    loads: &BTreeMap<usize, (usize, usize, Vec<usize>, Field)>,
) -> Result<(), &'static str> {
    let [n, c, f] = members;
    let (near, cont, far) = (&sites[n], &sites[c], &sites[f]);
    if near.view != cont.view
        || near.view == far.view
        || near.ray[4..] != cont.ray[4..]
        || near.ray[1..] != far.ray[1..]
        || near.mask != cont.mask
        || near.flags != cont.flags
        || !matches!(far.flags.dynamic, Some(ValSrc::Vgpr(_)))
        || members
            .iter()
            .any(|&k| sites[k].bottom.is_none() || sites[k].body.is_none())
    {
        return Err("inconsistent continuation or far ray");
    }

    let guard = |k: usize, name: &str| {
        let entry = anchors[k].entry_b;
        let mut b = entry;
        while a.idom[b] != b && a.idom[b] != usize::MAX {
            b = a.idom[b];
            let blk = &a.prog.blocks[b];
            if let Exit::Branch { taken, not_taken } = blk.exit
                && let [.., cmp, branch] = blk.insts.as_slice()
                && branch.name() == "s_cbranch_execz"
                && cmp.name() == name
                && blk
                    .phis
                    .iter()
                    .any(|p| p.reg == hit && cmp.read(hit) == Some(p.value))
                && matches!(&cmp.fields, Fields::Valu(v) if is_plain_valu(v)
                    && v.src.iter().any(|op| decode_int_const(op) == Some(0)))
                && a.dominates(not_taken, entry)
            {
                return Some((b, taken));
            }
        }
        None
    };
    let (first, skip) = guard(c, "v_cmpx_ne_u32").ok_or("missing near hit guard")?;
    let (second, join) = guard(f, "v_cmpx_eq_u32").ok_or("missing far miss guard")?;
    if skip != second {
        return Err("continuation does not rejoin at far guard");
    }

    let merged = |b: usize, reg: Reg, expected: &[usize]| -> Option<Value> {
        let value = a.prog.blocks[b].phis.iter().find(|p| p.reg == reg)?.value;
        let mut work = vec![value];
        let mut seen = HashSet::new();
        let mut sources = BTreeSet::new();
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            let &(block, idx) = a.phi_def.get(&v).or_else(|| a.val_def.get(&v))?;
            let phi = a
                .phi_def
                .contains_key(&v)
                .then(|| &a.prog.blocks[block].phis[idx]);
            let same_reg = match phi {
                Some(p) => p.reg == reg,
                None => a.inst((block, idx)).write(reg) == Some(v),
            };
            if !same_reg {
                return None;
            }
            if let Some(k) = anchors.iter().position(|w| w.in_walk[block]) {
                sources.insert(k);
            } else if let Some(p) = phi {
                work.extend(&p.args);
            } else {
                let mov = a.inst((block, idx));
                if mov.name() != "v_mov_b32"
                    || !matches!(&mov.fields, Fields::Valu(v) if is_plain_valu(v)
                        && resolve_int_const(a, mov, v.src.first()?) == Some(0))
                {
                    return None;
                }
            }
        }
        sources
            .into_iter()
            .eq(expected.iter().copied())
            .then_some(value)
    };
    let pointers = |b, ks: &[usize]| Some((merged(b, hit, ks)?, merged(b, instance, ks)?));
    let early = pointers(first, &[n]).ok_or("ambiguous near pointers")?;
    pointers(second, &[n, c]).ok_or("ambiguous continuation pointers")?;
    let late = pointers(join, &members).ok_or("ambiguous final pointers")?;
    for (b, i, owners, field) in loads.values() {
        let (h, inst) = if owners == &members {
            late
        } else if owners == &[n] {
            early
        } else if owners.iter().any(|k| members.contains(k)) {
            return Err("overlapping owner sets");
        } else {
            continue;
        };
        let source = match field {
            Field::Geometry | Field::Primitive => h,
            _ => inst,
        };
        if !addr_traces_to_vals(a, a.inst((*b, *i)), &HashSet::from([source])) {
            return Err("load does not use the merged pointer");
        }
    }
    Ok(())
}

/// Forward plain taint through ALU ops outside all walks to discover pre-entry TLAS root
/// loads (`header +48`) and post-walk committed field loads + paired sites.
fn attach_roots_committed_loads_and_pairs(
    a: &Analysis<'_>,
    anchors: &[WalkAnchor],
    sites: &mut [Site],
    raw_bodies: &[Option<RawBodySpan>],
    pos_gadgets: &[super::positions_gadget::PositionGadget],
) -> Result<(), String> {
    let prog = a.prog;
    let in_any_walk = |b: usize| anchors.iter().any(|w| w.in_walk[b]);
    let in_any_pos_span = |b: usize, i: usize| {
        pos_gadgets
            .iter()
            .any(|g| g.block == b && g.span.contains(&i))
    };

    // 1. Pre-entry root loads (`global_load_dword` / `s_load_dword` outside all walks
    //    tainted by each site's `view` `s_load_dwordx4` and NOT tainted by committed pointers).
    let mut committed_ptr_vals: Vec<HashSet<Value>> = Vec::with_capacity(sites.len());
    let mut committed_hit_vals: Vec<HashSet<Value>> = Vec::with_capacity(sites.len());
    let mut committed_inst_vals: Vec<HashSet<Value>> = Vec::with_capacity(sites.len());

    for (k, (anchor, site)) in anchors.iter().zip(sites.iter()).enumerate() {
        let hit_regs: Vec<Reg> = site
            .outputs
            .iter()
            .filter_map(|&(v, m)| (m == Meaning::Hit).then_some(Reg::V(v)))
            .collect();
        let inst_regs: Vec<Reg> = site
            .outputs
            .iter()
            .filter_map(|&(v, m)| (m == Meaning::Instance).then_some(Reg::V(v)))
            .collect();
        let hv = walk_reg_defs(prog, &anchor.in_walk, raw_bodies[k].as_ref(), &hit_regs);
        let iv = walk_reg_defs(prog, &anchor.in_walk, raw_bodies[k].as_ref(), &inst_regs);
        let mut both = hv.clone();
        both.extend(iv.iter().copied());
        committed_hit_vals.push(hv);
        committed_inst_vals.push(iv);
        committed_ptr_vals.push(both);
    }

    let propagate_outside = |seeds: &HashSet<Value>| -> HashSet<Value> {
        let mut taint = seeds.clone();
        // Visit only dependent SSA edges. Re-scanning the entire shader for every
        // newly discovered base pointer is prohibitive on repeated walks.
        let mut work: Vec<_> = seeds.iter().copied().collect();
        while let Some(value) = work.pop() {
            for &(b, pi) in a.phi_uses.get(&value).into_iter().flatten() {
                if !in_any_walk(b) && a.rpo_pos[b] != usize::MAX {
                    let v = prog.blocks[b].phis[pi].value;
                    if taint.insert(v) {
                        work.push(v);
                    }
                }
            }
            for &(b, i) in a.val_uses.get(&value).into_iter().flatten() {
                if in_any_walk(b) || a.rpo_pos[b] == usize::MAX {
                    continue;
                }
                let inst = a.inst((b, i));
                let op = inst.name();
                if !matches!(inst.fields, Fields::Valu(_) | Fields::Sop { .. })
                    || op.starts_with("v_cmp")
                    || op.starts_with("s_cmp")
                    || op.starts_with("s_bitcmp")
                {
                    continue;
                }
                let ops = ir::operand_reads(prog, inst);
                let preserve =
                    matches!(inst.fields, Fields::Valu(_)) && is_before_exec_flip(prog, b, i);
                let float_op = is_float_alu_op(op);
                for &(r, v) in &inst.reads {
                    if v != value || is_exec_reg(r, prog.wave64) || matches!(r, Reg::Scc) {
                        continue;
                    }
                    if !float_op && ops.contains(&r) {
                        for &(_, w) in &inst.writes {
                            if taint.insert(w) {
                                work.push(w);
                            }
                        }
                    } else if preserve
                        && let Some(w) = inst.write(r)
                        && taint.insert(w)
                    {
                        work.push(w);
                    }
                }
            }
        }
        taint
    };

    // Per-site committed pointer taint outside walks.
    let site_ptr_taint: Vec<HashSet<Value>> =
        committed_ptr_vals.iter().map(propagate_outside).collect();
    let mut site_base_vals: Vec<HashSet<Value>> = vec![HashSet::new(); sites.len()];

    let mut base_taint = vec![HashSet::new(); sites.len()];

    // Discover all post-walk `global_load_dword` loads tainted by committed pointers.
    let mut committed_load_owners: BTreeMap<usize, (usize, usize, Vec<usize>, Field)> =
        BTreeMap::new();
    let mut found_new_base = true;
    while found_new_base {
        found_new_base = false;
        for &b in &a.rpo {
            if in_any_walk(b) {
                continue;
            }
            for (i, inst) in prog.blocks[b].insts.iter().enumerate() {
                if in_any_pos_span(b, i)
                    || inst.name() != "global_load_dword"
                    || committed_load_owners.contains_key(&inst.machine.offset)
                {
                    continue;
                }
                let ops = ir::operand_reads(prog, inst);
                // Separate direct pointer provenance from BLAS base provenance.
                // A base must not hide a different hit source in the same address.
                let tainted = |values: &[HashSet<Value>]| -> Vec<usize> {
                    (0..sites.len())
                        .filter(|&k| {
                            inst.reads
                                .iter()
                                .any(|&(r, v)| ops.contains(&r) && values[k].contains(&v))
                        })
                        .collect()
                };
                let direct = tainted(&site_ptr_taint);
                let bases = tainted(&base_taint);
                if !bases.is_empty() && !direct.is_empty() && bases != direct {
                    return Err(format!(
                        "conflicting base and hit sources at {:#x}",
                        inst.machine.offset
                    ));
                }
                let owners = if bases.is_empty() { direct } else { bases };
                if owners.is_empty() {
                    continue;
                }
                // Merge hit/inst/base seeds across `owners` to classify the field!
                let mut hv = HashSet::new();
                let mut iv = HashSet::new();
                let mut bv = HashSet::new();
                for &k in &owners {
                    hv.extend(&committed_hit_vals[k]);
                    iv.extend(&committed_inst_vals[k]);
                    bv.extend(&site_base_vals[k]);
                }
                if let Some(fld) = classify_bvh_field_load(a, (b, i), &hv, &iv, &bv) {
                    if fld == Field::Base
                        && let Some(&(_, wv)) = inst.writes.first()
                    {
                        for &k in &owners {
                            if site_base_vals[k].insert(wv) {
                                base_taint[k] = propagate_outside(&site_base_vals[k]);
                                found_new_base = true;
                            }
                        }
                    }
                    committed_load_owners.insert(inst.machine.offset, (b, i, owners, fld));
                }
            }
        }
    }

    // An owner set is a candidate until the output roles, merge and all
    // participating loads agree. Never choose an owner by physical proximity.
    let mut linked = BTreeSet::new();
    for (&off, &(b, i, ref owners, fld)) in &committed_load_owners {
        let head = owners[0];
        // Check both pointer sources in a symmetric pair. A shared base
        // dependency alone cannot establish ownership of a triangle field.
        if owners.len() == 2 {
            let seeds = match fld {
                Field::Geometry | Field::Primitive => &committed_hit_vals,
                _ => &committed_inst_vals,
            };
            if !owners
                .iter()
                .all(|&k| addr_traces_to_vals(a, a.inst((b, i)), &seeds[k]))
            {
                return Err(format!("unproven paired load at {off:#x}"));
            }
        }
        if owners.len() > 1 && linked.insert(owners) {
            if owners.iter().any(|&k| sites[k].pair.is_some()) {
                return Err(format!("conflicting committed owners at {off:#x}"));
            }
            match *owners.as_slice() {
                [left, right] => {
                    sites[left].pair = Some(right);
                    sites[right].pair = Some(left);
                }
                [n, c, f] => {
                    let shared = |role| {
                        let reg = |k: usize| {
                            sites[k]
                                .outputs
                                .iter()
                                .find_map(|&(v, m)| (m == role).then_some(Reg::V(v)))
                        };
                        let r = reg(head)?;
                        owners.iter().all(|&k| reg(k) == Some(r)).then_some(r)
                    };
                    let (Some(hit), Some(instance)) =
                        (shared(Meaning::Hit), shared(Meaning::Instance))
                    else {
                        return Err(format!("inconsistent committed pointers at {off:#x}"));
                    };
                    verify_walk_chain(
                        a,
                        anchors,
                        sites,
                        [n, c, f],
                        hit,
                        instance,
                        &committed_load_owners,
                    )
                    .map_err(|why| format!("committed load {off:#x}: {why}"))?;
                    for &k in owners {
                        sites[k].pair = Some(head);
                    }
                }
                _ => return Err(format!("unsupported committed owner set at {off:#x}")),
            }
        }
        sites[head].loads.push((off, fld));
    }

    // Now find pre-entry `RootPtr` loads (`global_load_dword` / `s_load_dword` outside all walks
    // tainted by each site's `view` `s_load_dwordx4` and NOT in `committed_load_owners`).
    let mut assigned_roots: HashSet<usize> = HashSet::new();
    let mut view_taints: HashMap<usize, HashSet<Value>> = HashMap::new();
    for s in sites.iter() {
        view_taints.entry(s.view).or_insert_with(|| {
            let seeds: HashSet<Value> = prog
                .blocks
                .iter()
                .flat_map(|blk| blk.insts.iter())
                .find(|inst| inst.machine.offset == s.view)
                .map(|inst| inst.writes.iter().map(|&(_, v)| v).collect())
                .unwrap_or_default();
            propagate_outside(&seeds)
        });
    }

    for &b in &a.rpo {
        if in_any_walk(b) {
            continue;
        }
        for (i, inst) in prog.blocks[b].insts.iter().enumerate() {
            if in_any_pos_span(b, i) || !matches!(inst.name(), "global_load_dword" | "s_load_dword")
            {
                continue;
            }
            let off = inst.machine.offset;
            if committed_load_owners.contains_key(&off) || assigned_roots.contains(&off) {
                continue;
            }
            let ops = ir::operand_reads(prog, inst);
            // Find sites whose `view` taints this load!
            let matching_sites: Vec<usize> = (0..sites.len())
                .filter(|&k| {
                    view_taints.get(&sites[k].view).is_some_and(|vt| {
                        inst.reads
                            .iter()
                            .any(|&(r, v)| ops.contains(&r) && vt.contains(&v))
                    })
                })
                .collect();
            if matching_sites.is_empty() {
                continue;
            }
            // Pick the site whose `entry_b` is dominated by (or closest after) `b`.
            let chosen = matching_sites
                .iter()
                .copied()
                .min_by_key(|&k| {
                    let dom = a.dominates(b, anchors[k].entry_b);
                    let dist = a.rpo_pos[anchors[k].entry_b]
                        .checked_sub(a.rpo_pos[b])
                        .unwrap_or(usize::MAX);
                    (!dom, dist, k)
                })
                .unwrap_or(matching_sites[0]);
            sites[chosen].roots.push(off);
            assigned_roots.insert(off);
        }
    }
    Ok(())
}

/// Detects `559d9f01`-style post-walk LDS read of bytes `2036..2051` (dwords `509..=512`)
/// immediately below a post-walk `ds_write_b16 offset:2052` after removing a `bvh32` walk's
/// `ds_* offset:1028` bottom-level LDS ring.
fn detect_lds_init(a: &Analysis<'_>, anchors: &[WalkAnchor]) -> Option<LdsInit> {
    let in_any_walk = |b: usize| anchors.iter().any(|w| w.in_walk[b]);
    let walk_wrote_1028 = anchors.iter().any(|w| {
        w.bottom_bvh.is_some()
            && a.prog.blocks.iter().enumerate().any(|(b, blk)| {
                w.in_walk[b]
                    && blk.insts.iter().any(|inst| {
                        matches!(
                            &inst.fields,
                            Fields::Ds { offset0, offset1, .. }
                                if ((u32::from(*offset1) << 8) | u32::from(*offset0)) == 1028
                        ) && (inst.name().starts_with("ds_write")
                            || inst.name() == "ds_wrxchg_rtn_b32")
                    })
            })
    });
    if !walk_wrote_1028 {
        return None;
    }
    let mut has_read_2036_2050 = false;
    let mut has_write_2052 = false;
    for (b, blk) in a.prog.blocks.iter().enumerate() {
        if in_any_walk(b) {
            continue;
        }
        for inst in &blk.insts {
            if let Fields::Ds {
                offset0, offset1, ..
            } = &inst.fields
            {
                let off = (u32::from(*offset1) << 8) | u32::from(*offset0);
                if inst.name() == "ds_read_u16" && (2036..2052).contains(&off) {
                    has_read_2036_2050 = true;
                } else if inst.name() == "ds_write_b16" && off == 2052 {
                    has_write_2052 = true;
                }
            }
        }
    }
    (has_read_2036_2050 && has_write_2052).then_some(LdsInit {
        start_dword: 509,
        count_dwords: 4,
        value: 0x7C00_7C00,
    })
}

/// Automatically recognizes all inline ray-tracing BVH walks in `prog`.
pub(crate) fn recognize(native: &NativeProgram, prog: &Program) -> Option<Recognized> {
    recognize_diagnosed(native, prog).ok()
}

/// Automatically recognizes all inline ray-tracing BVH walks in `prog`, returning
/// a diagnostic reason on failure.
pub(crate) fn recognize_diagnosed(
    native: &NativeProgram,
    prog: &Program,
) -> Result<Recognized, String> {
    let pos_gadgets = super::positions_gadget::recognize(prog)
        .map_err(|e| format!("positions_gadget::recognize failed: {e}"))?;
    let a = Analysis::build(native, prog);
    let anchors = discover_walks(&a);
    if anchors.is_empty() {
        return Err("discover_walks found 0 walk anchors".into());
    }

    let mut sites = Vec::with_capacity(anchors.len());
    let mut raw_bodies = Vec::with_capacity(anchors.len());

    for (idx, anchor) in anchors.iter().enumerate() {
        let e_off = prog.blocks[anchor.entry_b].offset;
        let x_off = prog.blocks[anchor.exit_b].offset;
        let ray = extract_ray_vgprs(&a, anchor).ok_or_else(|| {
            format!("site {idx} (E={e_off:#x} X={x_off:#x}): extract_ray_vgprs failed")
        })?;
        let (view, heap_tlas) = find_tlas_view_load(&a, anchor).ok_or_else(|| {
            format!("site {idx} (E={e_off:#x} X={x_off:#x}): find_tlas_view_load failed")
        })?;
        let tri = analyze_triangle_and_body(&a, anchor, ray).ok_or_else(|| {
            format!("site {idx} (E={e_off:#x} X={x_off:#x}): analyze_triangle_and_body failed")
        })?;
        let (flags, commit_all_candidates) = analyze_flags(&a, anchor, &tri)
            .ok_or_else(|| format!("site {idx}: inconsistent dynamic cull and opacity flags"))?;
        let mask = analyze_mask(&a, anchor).ok_or_else(|| {
            format!("site {idx} (E={e_off:#x} X={x_off:#x}): analyze_mask failed")
        })?;
        let cap = analyze_pass_cap(&a, anchor);

        let body = match &tri.body_span {
            Some(raw) => Some(build_candidate_body(&a, anchor, &tri, raw).map_err(|reason| {
                format!(
                    "site {idx} (E={e_off:#x} X={x_off:#x} C={:#x} J={:#x}): build_candidate_body failed: {reason} (cand_hit={:?} cand_inst={:?})",
                    prog.blocks[raw.c_coord.0].insts[raw.c_coord.1].machine.offset,
                    prog.blocks[raw.j_coord.0].insts[raw.j_coord.1].machine.offset,
                    tri.cand_hit_vgpr,
                    tri.cand_inst_reg,
                )
            })?),
            None => None,
        };

        let pass_cap = if (body.is_some() || commit_all_candidates) && cap.limit.is_some() {
            cap.limit.map(|limit| PassCap { limit })
        } else {
            None
        };

        // Build committed outputs list using EXEC-safe reachable reads so narrowed-EXEC
        // overwrites after `exit_b` never falsely drop committed outputs (`HitKind`, `Bary`, `Count`).
        let live_at_exit = compute_post_walk_reachable_reads(&a, anchor.exit_b);
        let strict_live_at_exit = compute_post_walk_live_outside_walks(&a, &anchors, anchor.exit_b);
        let out_hit = tri.out_hit_vgpr.ok_or_else(|| {
            format!(
                "site {idx} (E={e_off:#x} X={x_off:#x}): out_hit_vgpr is None (has_body={} cand_t={:?})",
                body.is_some(),
                tri.cand_t_vgpr
            )
        })?;
        let mut outputs: Vec<(u8, Meaning)> = vec![(out_hit, Meaning::Hit)];
        let mut push_out = |v: u8, m: Meaning| {
            if !outputs.iter().any(|&(r, _)| r == v) {
                outputs.push((v, m));
            }
        };
        if let Some(iv) = tri.out_inst_vgpr
            && live_at_exit.contains(&iv)
        {
            push_out(iv, Meaning::Instance);
        }
        if live_at_exit.contains(&ray[0]) && is_walk_written_vgpr(prog, &anchor.in_walk, ray[0]) {
            push_out(ray[0], Meaning::CommittedTOrEntry);
        }
        if let Some(hv) = tri.out_hk_vgpr
            && live_at_exit.contains(&hv)
        {
            let used_as_cand_comm_hk = body.as_ref().is_some_and(|cb| {
                cb.candidates
                    .iter()
                    .any(|&(r, m)| r == Reg::V(hv) && m == Meaning::CommittedHitKind)
            });
            if !used_as_cand_comm_hk || strict_live_at_exit.contains(&hv) {
                push_out(hv, Meaning::HitKind);
            }
        }
        if let Some(bi) = tri.out_bary_i
            && live_at_exit.contains(&bi)
        {
            push_out(bi, Meaning::BaryI);
        }
        if let Some(bj) = tri.out_bary_j
            && live_at_exit.contains(&bj)
        {
            push_out(bj, Meaning::BaryJ);
        }
        if let Some(cap_v) = cap.cap_flag_vgpr
            && live_at_exit.contains(&cap_v)
        {
            let role = if pass_cap.is_some() {
                Meaning::CapFlag
            } else {
                Meaning::Zero
            };
            push_out(cap_v, role);
        }
        if let Some(cnt_v) = cap.count_vgpr
            && live_at_exit.contains(&cnt_v)
        {
            let role = if pass_cap.is_some() {
                Meaning::Count
            } else {
                Meaning::Zero
            };
            push_out(cnt_v, role);
        }

        sites.push(Site {
            entry: prog.blocks[anchor.entry_b].offset,
            exit: prog.blocks[anchor.exit_b].offset,
            test: a.inst(anchor.top_bvh).machine.offset,
            bottom: anchor.bottom_bvh.map(|c| a.inst(c).machine.offset),
            ray,
            view,
            roots: Vec::new(),
            flags,
            mask,
            tmin: tri.tmin,
            pass_cap,
            commit_all_candidates,
            outputs,
            loads: Vec::new(),
            body,
            pair: None,
            pos_bank: None,
            heap_tlas,
        });
        raw_bodies.push(tri.body_span);
    }

    attach_roots_committed_loads_and_pairs(&a, &anchors, &mut sites, &raw_bodies, &pos_gadgets)?;
    let lds_init = detect_lds_init(&a, &anchors);

    Ok(Recognized {
        sites,
        lds_init,
        pos_gadgets,
    })
}

#[cfg(test)]
mod recon_tests {
    use std::path::Path;

    use crate::dxbc::Container;
    use crate::emit::{self, by_hash, extract_stage_program, sites};
    use crate::spill;

    const ORACLE_HASHES: &[&str] = &[
        "f607780aa8e502d0",
        "0873f80dd84a3c5c",
        "32ed072b9f845048",
        "36f04a4ed0ad1d9b",
        "3592426e3e9142d8",
        "b58eb3ca6ee46427",
        "f22a76fcb967ee59",
    ];

    const STAGE_B1_HASHES: &[&str] = &[
        // F1b (7)
        "f76abe011ea678b3",
        "d5f6125b52723fc9",
        "0f9382de73901605",
        "ca91c1392fd098a4",
        "9ac4b1d124bf5473",
        "3adb6fc86da11a5b",
        "306e8053bb5c7b83",
        // F1c (5)
        "a1b20bc47e3c9597",
        "e8c962358d862e3f",
        "afeea48bbb9913ad",
        "17829ac71aab4e8d",
        "b0f711280e298008",
        // F1d (4)
        "c44697c4f620d86e",
        "645f920002a6a43f",
        "be1e7049f0bd75d0",
        "47c46db387f30d7e",
        // F1e (3)
        "3d121c93c7f9a057",
        "a74a0746279f960d",
        "aeb93e0888250bd3",
        // F1f (4)
        "559d9f0184e15fe3",
        "4e816e1ef600ddcf",
        "5f13c9550dc4ab39",
        "51ada146938b49a2",
        // F1g (3)
        "02737aba304c298a",
        "be59cd593738e557",
        "caf96a3229145fa6",
    ];

    const STAGE_B2_HASHES: &[&str] = &[
        "e9c39e7efe3c508d",
        "881646f629ed5b13",
        "fb515ca95d694c18",
        "534b3645dd344ab2",
        "43ce3255529b200a",
        "b1e1f8b58b12a8bb",
        "c2d3fdeffa839418",
        "a96bb7e19625fc8d",
        "ffd9788ba9fec033",
        "a41f0b553a07e79d",
        "9ad3577822ed8af2",
        "9701445db7a7e2f9",
        "693d1d787d4a22eb",
        "22f3f0f74693bff9",
        "d50c03da6d935d87",
        "f656e96a62bb116b",
        "7ec122fc9eedf367",
        "221925bf9ed4e06e",
        "1250dc0656b3c091",
        "813783478ebb80e6",
    ];

    const STAGE_B3A_HASHES: &[&str] = &[
        "08e50a381bf0a55d",
        "0fa0a1fcb90a8d21",
        "41d9434155880e8a",
        "381ef16494cc782d",
        "8e5d070d8d4793ea",
        "6d7fe7745ab9c6d8",
    ];

    fn load_oracles_from_created_bin(
        bin_path: &Path,
    ) -> std::collections::HashMap<String, Vec<u8>> {
        let want: std::collections::HashSet<&str> = ORACLE_HASHES.iter().copied().collect();
        let bytes = std::fs::read(bin_path).expect("read created-shaders.bin");
        assert!(
            bytes.starts_with(b"VICPSHD1"),
            "bad created-shaders.bin magic"
        );
        let mut rest = &bytes[8..];
        let mut found = std::collections::HashMap::new();
        while let Some((hdr, after_hdr)) = rest.split_at_checked(4) {
            let len = u32::from_le_bytes(hdr.try_into().unwrap()) as usize;
            let Some((slice, tail)) = after_hdr.split_at_checked(len) else {
                break;
            };
            rest = tail;
            let hash = blake3::hash(slice).to_hex()[..16].to_owned();
            if want.contains(hash.as_str()) {
                found.insert(hash, slice.to_vec());
            }
        }
        found
    }

    fn max_vgpr_of_ir(prog: &crate::ir::Program) -> u8 {
        let mut hi = 0u8;
        for blk in &prog.blocks {
            for phi in &blk.phis {
                if let crate::ir::Reg::V(v) = phi.reg {
                    hi = hi.max(v);
                }
            }
            for inst in &blk.insts {
                for &(r, _) in inst.reads.iter().chain(inst.writes.iter()) {
                    if let crate::ir::Reg::V(v) = r {
                        hi = hi.max(v);
                    }
                }
            }
        }
        hi
    }

    fn count_bare_readfirstlane_in_callbacks(
        native: &crate::NativeProgram,
        prog: &crate::ir::Program,
    ) -> usize {
        use std::collections::VecDeque;
        let descal: std::collections::HashSet<usize> = prog
            .ray_sites
            .as_ref()
            .map(|a| a.descalarized_reads.iter().copied().collect())
            .unwrap_or_default();
        let wf_reads: std::collections::HashSet<crate::ir::Value> =
            crate::structure::structure(prog)
                .ok()
                .and_then(|st| {
                    crate::resource::track(prog, &native.layout, native.stage, Some(&st)).ok()
                })
                .map(|t| t.waterfall.reads.iter().copied().collect())
                .unwrap_or_default();
        let mut cand_blocks = Vec::new();
        let mut commit_blocks = std::collections::HashSet::new();
        for (bi, blk) in prog.blocks.iter().enumerate() {
            for inst in &blk.insts {
                if let Some(syn) = sites::Synthetic::of(&inst.machine) {
                    match syn.kind {
                        sites::Kind::Candidate => cand_blocks.push(bi),
                        sites::Kind::Commit => {
                            commit_blocks.insert(bi);
                        }
                        _ => {}
                    }
                }
            }
        }
        let mut in_cb = vec![false; prog.blocks.len()];
        let mut q = VecDeque::new();
        for b in cand_blocks {
            if !in_cb[b] {
                in_cb[b] = true;
                q.push_back(b);
            }
        }
        while let Some(b) = q.pop_front() {
            if commit_blocks.contains(&b) {
                continue;
            }
            for succ in prog.blocks[b].exit.successors() {
                if !in_cb[succ] {
                    in_cb[succ] = true;
                    q.push_back(succ);
                }
            }
        }
        let mut bad = 0usize;
        for (bi, blk) in prog.blocks.iter().enumerate() {
            if !in_cb[bi] {
                continue;
            }
            for inst in &blk.insts {
                let is_wf = inst.writes.iter().any(|&(_, v)| wf_reads.contains(&v));
                if inst.name().starts_with("v_readfirstlane")
                    && !descal.contains(&inst.machine.offset)
                    && !is_wf
                {
                    bad += 1;
                }
            }
        }
        bad
    }

    /// Disassembles validated DXIL via `dxc.exe -dumpbin` and proves:
    /// 1. Every committed-triangle getter (op 188/189/192/194/207..=212/215) is strictly
    ///    guarded on all incoming CFG paths by `CommittedStatus(q) == 1`.
    /// 2. Zero `@dx.op.waveReadLaneFirst` calls appear inside any `rayQuery_Proceed` loop SCC.
    fn audit_dxil_guards_and_callbacks(
        dxc_exe: &Path,
        dxil_bytes: &[u8],
        tag: &str,
    ) -> Result<(usize, usize), String> {
        use std::collections::{HashMap, HashSet, VecDeque};

        let tmp = std::env::temp_dir().join(format!(
            "pegasus_b2_audit_{}_{}.dxil",
            std::process::id(),
            tag.replace(['/', '\\', ':'], "_")
        ));
        std::fs::write(&tmp, dxil_bytes).map_err(|e| format!("write tmp dxil: {e}"))?;
        let out = std::process::Command::new(dxc_exe)
            .arg("-dumpbin")
            .arg(&tmp)
            .output()
            .map_err(|e| format!("run dxc -dumpbin: {e}"))?;
        let _ = std::fs::remove_file(&tmp);
        if !out.status.success() {
            return Err(format!(
                "dxc -dumpbin failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let ir = String::from_utf8_lossy(&out.stdout);

        #[derive(Clone, Copy)]
        enum Ev {
            Reset(u32),
            Proceed(u32),
            Status(u32, usize),
            Getter(u32, u32),
        }
        #[derive(Default)]
        struct Blk {
            evs: Vec<Ev>,
            has_wave_first: bool,
            edges: Vec<(String, Option<usize>)>, // (target_label, status_id proven == 1)
        }

        let mut blks: Vec<Blk> = Vec::new();
        let mut lbl_to_idx: HashMap<String, usize> = HashMap::new();
        let mut q_id: HashMap<String, u32> = HashMap::new();
        let mut status_names: HashMap<String, usize> = HashMap::new();
        let mut cmps: HashMap<String, (usize, bool)> = HashMap::new();
        let mut in_fn = false;
        let mut traces = 0usize;
        let mut getters = 0usize;

        let parse_lbl = |s: &str| -> Option<String> {
            s.trim()
                .strip_prefix("label %")
                .and_then(|t| t.split_whitespace().next())
                .map(|t| t.trim_end_matches([',', ']']).to_owned())
        };

        let mut lines = ir.lines().peekable();
        while let Some(raw_line) = lines.next() {
            let trimmed = raw_line.trim();
            if trimmed.starts_with("define ") {
                in_fn = true;
                blks.push(Blk::default());
                continue;
            }
            if !in_fn {
                continue;
            }
            let code = trimmed.split(';').next().unwrap().trim();
            if code == "}" {
                in_fn = false;
                continue;
            }
            let maybe_lbl = trimmed
                .strip_prefix("; <label>:")
                .and_then(|s| s.split_whitespace().next())
                .map(|s| s.trim_end_matches(':').to_owned())
                .or_else(|| code.strip_suffix(':').map(str::to_owned));
            if let Some(name) = maybe_lbl {
                if !(blks.len() == 1
                    && lbl_to_idx.is_empty()
                    && blks[0].evs.is_empty()
                    && blks[0].edges.is_empty())
                {
                    blks.push(Blk::default());
                }
                lbl_to_idx.insert(name, blks.len() - 1);
                continue;
            }
            if code.is_empty() {
                continue;
            }
            let b = blks.last_mut().unwrap();
            let (dst, rhs) = code.split_once(" = ").unwrap_or(("", code));
            if rhs.contains("@dx.op.waveReadLaneFirst") {
                b.has_wave_first = true;
            } else if rhs.contains("@dx.op.allocateRayQuery") || rhs.contains("@dx.op.rayQuery") {
                if let Some((_, rest)) = rhs.split_once("@dx.op.")
                    && let Some((func, args_part)) = rest.split_once('(')
                    && let Some((args_str, _)) = args_part.split_once(')')
                {
                    let mut it = args_str.split(", ");
                    if let Some(op) = it
                        .next()
                        .and_then(|a| a.strip_prefix("i32 "))
                        .and_then(|n| n.parse::<u32>().ok())
                    {
                        if func == "allocateRayQuery" && op == 178 {
                            let id = q_id.len() as u32;
                            q_id.insert(dst.to_owned(), id);
                            b.evs.push(Ev::Reset(id));
                        } else if let Some(qname) = it.next().and_then(|a| a.strip_prefix("i32 "))
                            && let Some(&qid) = q_id.get(qname)
                        {
                            match op {
                                179 => {
                                    traces += 1;
                                    b.evs.push(Ev::Reset(qid));
                                }
                                180 => {
                                    b.evs.push(Ev::Proceed(qid));
                                    b.evs.push(Ev::Reset(qid));
                                }
                                181..=183 => b.evs.push(Ev::Reset(qid)),
                                184 => {
                                    let sid = status_names.len();
                                    status_names.insert(dst.to_owned(), sid);
                                    b.evs.push(Ev::Status(qid, sid));
                                }
                                188 | 189 | 192 | 194 | 207..=212 | 215 => {
                                    getters += 1;
                                    b.evs.push(Ev::Getter(qid, op));
                                }
                                _ => {}
                            }
                        }
                    }
                }
            } else if let Some(rest) = rhs
                .strip_prefix("icmp eq i32 ")
                .map(|r| (r, true))
                .or_else(|| rhs.strip_prefix("icmp ne i32 ").map(|r| (r, false)))
            {
                let (expr, pos) = rest;
                let mut pair = expr.split(", ");
                if let (Some(a), Some(c)) = (pair.next(), pair.next()) {
                    let sname = match (a, c) {
                        (s, "1") | ("1", s) if s.starts_with('%') => Some(s),
                        _ => None,
                    };
                    if let Some(s) = sname
                        && let Some(&sid) = status_names.get(s)
                    {
                        cmps.insert(dst.to_owned(), (sid, pos));
                    }
                }
            } else if let Some(br) = rhs.strip_prefix("br ") {
                let mut sp = br.split(", ");
                if let Some(first) = sp.next() {
                    if let Some(pred) = first.strip_prefix("i1 ") {
                        for is_true in [true, false] {
                            if let Some(lbl) = sp.next().and_then(parse_lbl) {
                                let proven = cmps
                                    .get(pred)
                                    .filter(|&&(_, pos)| pos == is_true)
                                    .map(|&(sid, _)| sid);
                                b.edges.push((lbl, proven));
                            }
                        }
                    } else if let Some(lbl) = parse_lbl(first) {
                        b.edges.push((lbl, None));
                    }
                }
            } else if let Some(sw) = rhs.strip_prefix("switch ")
                && let Some((ty, rest)) = sw.split_once(", ")
            {
                let sid = ty
                    .strip_prefix("i32 ")
                    .and_then(|s| status_names.get(s).copied());
                if let Some(lbl) = parse_lbl(rest) {
                    b.edges.push((lbl, None));
                }
                for row in lines.by_ref() {
                    let r = row.split(';').next().unwrap().trim();
                    if r.starts_with(']') {
                        break;
                    }
                    if let Some((val, dest)) = r.split_once(", ")
                        && let Some(lbl) = parse_lbl(dest)
                    {
                        b.edges
                            .push((lbl, (val == "i32 1").then_some(sid).flatten()));
                    }
                }
            }
        }

        if traces == 0 {
            return Err("DXIL has zero TraceRayInline calls".into());
        }

        // 1. Forward must-analysis proving every committed-triangle getter is guarded by status == 1.
        // Fact set at block entry: Option<HashSet<u32>> (None = unvisited / top, Some = proven qids).
        let n = blks.len();
        let mut entry_proven: Vec<Option<HashSet<u32>>> = vec![None; n];
        let mut entry_status: Vec<Option<HashMap<usize, u32>>> = vec![None; n];
        entry_proven[0] = Some(HashSet::new());
        entry_status[0] = Some(HashMap::new());
        let mut wl: VecDeque<usize> = VecDeque::from([0]);
        while let Some(bi) = wl.pop_front() {
            let mut prov = entry_proven[bi].clone().unwrap();
            let mut stat = entry_status[bi].clone().unwrap();
            for &ev in &blks[bi].evs {
                match ev {
                    Ev::Reset(q) | Ev::Proceed(q) => {
                        prov.remove(&q);
                        stat.retain(|_, &mut v| v != q);
                    }
                    Ev::Status(q, sid) => {
                        stat.insert(sid, q);
                    }
                    Ev::Getter(_, _) => {}
                }
            }
            for (lbl, edge_sid) in &blks[bi].edges {
                let Some(&succ) = lbl_to_idx.get(lbl) else {
                    continue;
                };
                let mut out_p = prov.clone();
                if let Some(sid) = edge_sid
                    && let Some(&q) = stat.get(sid)
                {
                    out_p.insert(q);
                }
                let changed_p = match &mut entry_proven[succ] {
                    None => {
                        entry_proven[succ] = Some(out_p);
                        true
                    }
                    Some(cur) => {
                        let before = cur.len();
                        cur.retain(|q| out_p.contains(q));
                        cur.len() != before
                    }
                };
                let changed_s = match &mut entry_status[succ] {
                    None => {
                        entry_status[succ] = Some(stat.clone());
                        true
                    }
                    Some(cur) => {
                        let before = cur.len();
                        cur.retain(|k, v| stat.get(k) == Some(v));
                        cur.len() != before
                    }
                };
                if changed_p || changed_s {
                    wl.push_back(succ);
                }
            }
        }
        for (bi, blk) in blks.iter().enumerate() {
            let Some(mut prov) = entry_proven[bi].clone() else {
                continue;
            };
            for &ev in &blk.evs {
                match ev {
                    Ev::Reset(q) | Ev::Proceed(q) => {
                        prov.remove(&q);
                    }
                    Ev::Status(_, _) => {}
                    Ev::Getter(q, op) => {
                        if !prov.contains(&q) {
                            return Err(format!(
                                "unguarded committed-triangle getter op={op} for q={q} in block {bi}"
                            ));
                        }
                    }
                }
            }
        }

        // 2. Verify zero `@dx.op.waveReadLaneFirst` inside any `Proceed` loop SCC.
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut rev: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (bi, blk) in blks.iter().enumerate() {
            for (lbl, _) in &blk.edges {
                if let Some(&succ) = lbl_to_idx.get(lbl) {
                    adj[bi].push(succ);
                    rev[succ].push(bi);
                }
            }
        }
        let is_cut = |bi: usize, q: u32| -> bool {
            blks[bi].evs.iter().any(|&ev| match ev {
                Ev::Reset(rq) | Ev::Status(rq, _) => rq == q,
                Ev::Proceed(_) | Ev::Getter(_, _) => false,
            }) && !blks[bi]
                .evs
                .iter()
                .any(|&ev| matches!(ev, Ev::Proceed(pq) if pq == q))
        };
        for (bi, blk) in blks.iter().enumerate() {
            for &ev in &blk.evs {
                let Ev::Proceed(q) = ev else {
                    continue;
                };
                // Forward reach from bi without crossing cuts for q
                let mut fwd = vec![false; n];
                let mut qf = VecDeque::from([bi]);
                fwd[bi] = true;
                while let Some(u) = qf.pop_front() {
                    for &v in &adj[u] {
                        if !fwd[v] && (v == bi || !is_cut(v, q)) {
                            fwd[v] = true;
                            qf.push_back(v);
                        }
                    }
                }
                // Backward reach to bi within fwd
                let mut bwd = vec![false; n];
                let mut qb = VecDeque::from([bi]);
                bwd[bi] = true;
                while let Some(u) = qb.pop_front() {
                    for &p in &rev[u] {
                        if fwd[p] && !bwd[p] {
                            bwd[p] = true;
                            qb.push_back(p);
                        }
                    }
                }
                for (ci, &in_scc) in bwd.iter().enumerate() {
                    if in_scc && blks[ci].has_wave_first {
                        return Err(format!(
                            "bare waveReadLaneFirst inside Proceed(q={q}) callback block {ci}"
                        ));
                    }
                }
            }
        }

        Ok((traces, getters))
    }

    #[test]
    #[ignore = "Stage B-1 + B-2 + B-3a full 59-shader fail-closed corpus verification"]
    fn verify_oracle_and_stage_b1_corpus() {
        let Some(cdxil_dir) = std::env::var_os("PEGASUS_B2_CDXIL_DIR")
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from)
        else {
            eprintln!("skipping verify_oracle_and_stage_b1_corpus: PEGASUS_B2_CDXIL_DIR unset");
            return;
        };
        let oracle_dir = std::env::var_os("PEGASUS_B2_ORACLE_DIR")
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from);
        let created_bin = std::env::var_os("PEGASUS_CORPUS_BIN")
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from);
        let dump_oracle_dir = std::env::var("PEGASUS_B2_DUMP_ORACLE_DIR")
            .ok()
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from);
        let dump_dxil_dir = std::env::var("PEGASUS_B2_DUMP_DXIL_DIR")
            .ok()
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from);

        let val_path = crate::emit::validator::Validator::default_path()
            .expect("dxil.dll default_path must resolve for fail-closed validation");
        let dxc_exe = val_path
            .parent()
            .expect("dxil.dll parent dir")
            .join("dxc.exe");
        assert!(dxc_exe.exists(), "dxc.exe must exist next to dxil.dll");
        let mut validator = crate::emit::validator::Validator::load(Some(&val_path))
            .expect("dxil.dll must load fail-closed");

        let all_oracles_on_disk = oracle_dir.as_ref().is_some_and(|dir| {
            ORACLE_HASHES
                .iter()
                .all(|h| dir.join(format!("{h}.cdxil")).exists())
        });
        let created_oracles = if all_oracles_on_disk {
            std::collections::HashMap::new()
        } else if let Some(bin) = created_bin.as_deref() {
            load_oracles_from_created_bin(bin)
        } else {
            eprintln!(
                "skipping verify_oracle_and_stage_b1_corpus: set PEGASUS_B2_ORACLE_DIR or PEGASUS_CORPUS_BIN"
            );
            return;
        };

        let mut validated_w32 = 0usize;
        let mut validated_w64 = 0usize;
        let mut total_oracle_sites = 0usize;
        let mut total_b1_sites = 0usize;
        let mut total_b2_sites = 0usize;
        let mut total_b3a_sites = 0usize;
        let mut total_b3a_gadgets = 0usize;
        let mut total_b3a_matrix_loads = 0usize;
        let mut max_b2_vgpr = 0u8;
        let mut max_b3a_vgpr = 0u8;
        let mut total_b2_guarded_w32 = 0usize;
        let mut total_b2_guarded_w64 = 0usize;
        let mut total_b3a_guarded_w32 = 0usize;
        let mut total_b3a_guarded_w64 = 0usize;

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Kind {
            Oracle,
            StageB1,
            StageB2,
            StageB3a,
        }

        let mut check_one = |label: &str,
                             hash_hex: &str,
                             kind: Kind,
                             bytes: &[u8]|
         -> Result<(), String> {
            let dxbc = Container::parse(bytes).map_err(|e| format!("parse: {e}"))?;
            let native = extract_stage_program(&dxbc).map_err(|e| format!("extract: {e}"))?;
            let prog = spill::build(&native).map_err(|e| format!("ir: {e}"))?;

            let rec = super::recognize_diagnosed(&native, &prog)?;
            let plan = sites::validate_sites(
                0,
                rec.sites.clone(),
                rec.lds_init.clone(),
                rec.pos_gadgets.clone(),
                &native,
                &prog,
            )
            .map_err(|e| format!("BDD audit failed: {e}"))?;
            let rewritten =
                sites::apply(&plan, &prog).map_err(|e| format!("rewrite failed: {e}"))?;

            let max_v = max_vgpr_of_ir(&rewritten);
            match kind {
                Kind::Oracle => total_oracle_sites += rec.sites.len(),
                Kind::StageB1 => total_b1_sites += rec.sites.len(),
                Kind::StageB2 => {
                    total_b2_sites += rec.sites.len();
                    max_b2_vgpr = max_b2_vgpr.max(max_v);
                    if max_v > 184 {
                        return Err(format!("Stage B-2 max VGPR v{max_v} exceeds v184 ceiling"));
                    }
                    let bad_rfl = count_bare_readfirstlane_in_callbacks(&native, &rewritten);
                    if bad_rfl > 0 {
                        return Err(format!(
                            "Stage B-2 rewritten IR has {bad_rfl} bare v_readfirstlane in callbacks"
                        ));
                    }
                }
                Kind::StageB3a => {
                    total_b3a_sites += rec.sites.len();
                    total_b3a_gadgets += rec.pos_gadgets.len();
                    total_b3a_matrix_loads += rec.pos_gadgets.len() * 3;
                    max_b3a_vgpr = max_b3a_vgpr.max(max_v);
                    if rec.pos_gadgets.is_empty() {
                        return Err("Stage B-3a recognized 0 position gadgets".into());
                    }
                    let bad_rfl = count_bare_readfirstlane_in_callbacks(&native, &rewritten);
                    if bad_rfl > 0 {
                        return Err(format!(
                            "Stage B-3a rewritten IR has {bad_rfl} bare v_readfirstlane in callbacks"
                        ));
                    }
                }
            }

            // Oracle semantic check against `table.rs`!
            if kind == Kind::Oracle {
                let h = u64::from_str_radix(hash_hex, 16).unwrap();
                let base_ord = sites::program(h)
                    .map(|_| {
                        let mut ord = 0u32;
                        for idx in 0..sites::PROGRAMS {
                            if sites::program_hash(idx) == Some(h) {
                                break;
                            }
                            ord += (0..sites::sites_listed())
                                .filter(|&s| {
                                    sites::counter_site(s).is_some_and(|(o, _, _, _)| {
                                        Some(o) == sites::program_hash(idx)
                                    })
                                })
                                .count() as u32;
                        }
                        ord
                    })
                    .unwrap_or(0);
                for (k, auto_s) in rec.sites.iter().enumerate() {
                    if let Some(cat_s) = sites::site(base_ord + k as u32)
                        && (auto_s.entry != cat_s.entry
                            || auto_s.exit != cat_s.exit
                            || auto_s.test != cat_s.test
                            || auto_s.bottom != cat_s.bottom
                            || auto_s.ray != cat_s.ray
                            || auto_s.view != cat_s.view
                            || auto_s.flags.static_flags != cat_s.flags.static_flags
                            || auto_s.mask != cat_s.mask
                            || auto_s.tmin != cat_s.tmin
                            || auto_s.loads.len() != cat_s.loads.len()
                            || auto_s
                                .body
                                .as_ref()
                                .map(|b| (b.decision, b.commit, b.loads.len()))
                                != cat_s
                                    .body
                                    .as_ref()
                                    .map(|b| (b.decision, b.commit, b.loads.len())))
                    {
                        return Err(format!(
                            "ORACLE DIFF {label}[{k}]: auto(E={:#x},X={:#x},view={:#x},flags={:#x},mask={:?},tmin={:?},loads={},body={:?}) != cat(E={:#x},X={:#x},view={:#x},flags={:#x},mask={:?},tmin={:?},loads={},body={:?})",
                            auto_s.entry,
                            auto_s.exit,
                            auto_s.view,
                            auto_s.flags.static_flags,
                            auto_s.mask,
                            auto_s.tmin,
                            auto_s.loads.len(),
                            auto_s.body.as_ref().map(|b| (
                                b.c,
                                b.j,
                                b.decision,
                                b.commit,
                                b.loads.len()
                            )),
                            cat_s.entry,
                            cat_s.exit,
                            cat_s.view,
                            cat_s.flags.static_flags,
                            cat_s.mask,
                            cat_s.tmin,
                            cat_s.loads.len(),
                            cat_s.body.as_ref().map(|b| (
                                b.c,
                                b.j,
                                b.decision,
                                b.commit,
                                b.loads.len()
                            )),
                        ));
                    }
                }
            }

            // Emit & fail-closed validate BOTH production `emit::translate` AND `emit::translate_ir`
            // on BOTH Wave32 NVIDIA AND Wave64 AMD!
            let mut lds_w32 = 0u32;
            let mut srvs_w32 = Vec::new();
            let mut uavs_w32 = Vec::new();
            let mut meet_w32 = [0u32; 2];
            for &(is_nv, max_wave, tag, prof_dir) in &[
                (true, 32u32, "NV-W32", "w32"),
                (false, 64u32, "AMD-W64", "w64"),
            ] {
                emit::set_host_nvidia(is_nv);
                emit::set_host_max_wave(max_wave);
                let mut prod_host = emit::translate(bytes)
                    .map_err(|e| format!("{tag} prod emit::translate failed: {e}"))?;
                let prod_has_rtas = prod_host
                    .root_srvs
                    .iter()
                    .any(|&slot| sites::is_rtas_slot(slot));
                if !prod_has_rtas {
                    return Err(format!(
                        "{tag} prod emit::translate fell back to software walk (root_srvs={:?})",
                        prod_host.root_srvs
                    ));
                }
                let prod_has_mem_srv = prod_host.root_srvs.contains(&254);
                let prod_has_mem_uav = prod_host.root_uavs.contains(&253);
                if prod_has_mem_srv || prod_has_mem_uav {
                    return Err(format!(
                        "{tag} unexpected title-memory binding after BVH substitution: t254={prod_has_mem_srv}, u253={prod_has_mem_uav}"
                    ));
                }

                // Dead-LDS compaction + positions-pool binding invariants across all 59 shaders!
                match kind {
                    Kind::Oracle | Kind::StageB2 => {
                        if prod_host.lds_allocated_bytes != 0 {
                            return Err(format!(
                                "{tag} expected 0 B LDS, got {} B",
                                prod_host.lds_allocated_bytes
                            ));
                        }
                    }
                    Kind::StageB3a => {
                        let expected_pos_views = if rec.sites.len() == 3 { 1usize } else { 2usize };
                        let has_pool = prod_host.root_uavs.contains(&254);
                        let pos_uavs: Vec<u8> = prod_host
                            .root_uavs
                            .iter()
                            .copied()
                            .filter(|&slot| sites::is_rtas_slot(slot))
                            .collect();
                        if !has_pool
                            || pos_uavs.len() != expected_pos_views
                            || !pos_uavs.iter().all(|s| prod_host.root_srvs.contains(s))
                        {
                            return Err(format!(
                                "{tag} Stage B-3a positions root UAV mismatch: uavs={:?} srvs={:?} (expected u254 + {expected_pos_views} matching u248+k)",
                                prod_host.root_uavs, prod_host.root_srvs
                            ));
                        }
                    }
                    Kind::StageB1 => {
                        if hash_hex == "559d9f0184e15fe3" {
                            if rec.lds_init.is_none() {
                                return Err("559d9f01 missing lds_init".into());
                            }
                        } else if hash_hex == "b0f711280e298008" {
                            if prod_host.lds_allocated_bytes > 2560 {
                                return Err(format!(
                                    "{tag} b0f71128 LDS regressed: {} B (expected <= 2560 B)",
                                    prod_host.lds_allocated_bytes
                                ));
                            }
                        } else if hash_hex == "4e816e1ef600ddcf" {
                            if prod_host.lds_allocated_bytes > 16 {
                                return Err(format!(
                                    "{tag} 4e816e1e dead-LDS compaction regressed: {} B (expected <= 16 B)",
                                    prod_host.lds_allocated_bytes
                                ));
                            }
                        } else if native.wave64 {
                            if prod_host.lds_allocated_bytes > 12
                                || prod_host.lds_meetings != [0, 0]
                            {
                                return Err(format!(
                                    "{tag} Wave64 dead-LDS compaction regressed: lds={} B, lds_meet={:?} (expected <= 12 B, [0, 0])",
                                    prod_host.lds_allocated_bytes, prod_host.lds_meetings
                                ));
                            }
                        } else if prod_host.lds_allocated_bytes != 0 {
                            return Err(format!(
                                "{tag} Wave32 dead-LDS compaction regressed: lds={} B (expected 0 B)",
                                prod_host.lds_allocated_bytes
                            ));
                        }
                    }
                }

                // Compare production path vs explicit rewritten IR path (non-oracle exact match)
                let mut ir_host = emit::translate_ir(&dxbc, &native, &rewritten)
                    .map_err(|e| format!("{tag} ir emit failed: {e}"))?;
                if kind != Kind::Oracle && prod_host.dxil != ir_host.dxil {
                    return Err(format!("{tag} prod vs ir DXIL mismatch"));
                }

                // Optionally dump production DXIL before validation mutates hash/part
                if let Some(root) = &dump_dxil_dir {
                    let fam = match kind {
                        Kind::Oracle => "oracle",
                        Kind::StageB1 => "b1",
                        Kind::StageB2 => "b2",
                        Kind::StageB3a => "f2",
                    };
                    let dir = root.join(fam).join(prof_dir);
                    std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir dump: {e}"))?;
                    std::fs::write(dir.join(format!("{hash_hex}.dxil")), &prod_host.dxil)
                        .map_err(|e| format!("write dump: {e}"))?;
                }

                // Fail-closed dxil.dll validation on production DXIL
                validator
                    .validate(&mut prod_host.dxil)
                    .map_err(|e| format!("{tag} prod dxil.dll failed: {e:?}"))?;
                if kind == Kind::Oracle {
                    validator
                        .validate(&mut ir_host.dxil)
                        .map_err(|e| format!("{tag} oracle auto-ir dxil.dll failed: {e:?}"))?;
                }

                // Independent DXIL CFG guard + callback audit on Stage B-2 and B-3a shaders
                if matches!(kind, Kind::StageB2 | Kind::StageB3a) {
                    let (tr, gd) = audit_dxil_guards_and_callbacks(
                        &dxc_exe,
                        &prod_host.dxil,
                        &format!("{hash_hex}_{prof_dir}"),
                    )?;
                    if tr != rec.sites.len() {
                        return Err(format!(
                            "{tag} DXIL trace count {tr} != recognized sites {}",
                            rec.sites.len()
                        ));
                    }
                    match (kind, max_wave) {
                        (Kind::StageB2, 32) => total_b2_guarded_w32 += gd,
                        (Kind::StageB2, _) => total_b2_guarded_w64 += gd,
                        (Kind::StageB3a, 32) => total_b3a_guarded_w32 += gd,
                        (Kind::StageB3a, _) => total_b3a_guarded_w64 += gd,
                        _ => {}
                    }
                }

                if max_wave == 32 {
                    validated_w32 += 1;
                    lds_w32 = prod_host.lds_allocated_bytes;
                    srvs_w32 = prod_host.root_srvs.clone();
                    uavs_w32 = prod_host.root_uavs.clone();
                    meet_w32 = prod_host.lds_meetings;
                } else {
                    validated_w64 += 1;
                }
            }
            emit::set_host_nvidia(true);
            emit::set_host_max_wave(32);

            eprintln!(
                "PASS {label}: sites={} gadgets={} max_v=v{max_v} w64={} lds={lds_w32}B srvs={srvs_w32:?} uavs={uavs_w32:?} lds_meet={meet_w32:?} lds_init={}",
                rec.sites.len(),
                rec.pos_gadgets.len(),
                native.wave64,
                rec.lds_init.is_some(),
            );
            Ok(())
        };

        let mut failures = Vec::new();
        eprintln!("=== ORACLE GATE #1 (7 table.rs shaders) ===");
        for h in ORACLE_HASHES {
            let p = oracle_dir
                .as_ref()
                .map(|dir| dir.join(format!("{h}.cdxil")));
            let bytes = if let Some(path) = p.filter(|path| path.exists()) {
                std::fs::read(&path).expect("read oracle cdxil")
            } else {
                let b = created_oracles
                    .get(*h)
                    .unwrap_or_else(|| panic!("missing oracle {h} in created-shaders.bin"))
                    .clone();
                if let Some(dir) = &dump_oracle_dir {
                    std::fs::create_dir_all(dir).expect("mkdir dump_oracle_dir");
                    std::fs::write(dir.join(format!("{h}.cdxil")), &b).expect("write oracle cdxil");
                }
                b
            };
            if let Err(e) = check_one(&format!("oracle/{h}"), h, Kind::Oracle, &bytes) {
                eprintln!("FAIL oracle/{h}: {e}");
                failures.push(format!("oracle/{h}: {e}"));
            }
        }
        eprintln!("=== STAGE B-1 CORPUS (26 F1b-F1g shaders) ===");
        for h in STAGE_B1_HASHES {
            let p = cdxil_dir.join(format!("{h}.cdxil"));
            let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
            if let Err(e) = check_one(&format!("b1/{h}"), h, Kind::StageB1, &bytes) {
                eprintln!("FAIL b1/{h}: {e}");
                failures.push(format!("b1/{h}: {e}"));
            }
        }
        eprintln!("=== STAGE B-2 CORPUS (20 F1a RTShadowTrace32* shaders) ===");
        for h in STAGE_B2_HASHES {
            let p = cdxil_dir.join(format!("{h}.cdxil"));
            let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
            if let Err(e) = check_one(&format!("b2/{h}"), h, Kind::StageB2, &bytes) {
                eprintln!("FAIL b2/{h}: {e}");
                failures.push(format!("b2/{h}: {e}"));
            }
        }
        eprintln!("=== STAGE B-3a CORPUS (6 Family 2 positions RaytraceVBuffer_* shaders) ===");
        for h in STAGE_B3A_HASHES {
            let p = cdxil_dir.join(format!("{h}.cdxil"));
            let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
            if let Err(e) = check_one(&format!("b3a/{h}"), h, Kind::StageB3a, &bytes) {
                eprintln!("FAIL b3a/{h}: {e}");
                failures.push(format!("b3a/{h}: {e}"));
            }
        }
        let _ = by_hash::hash;
        let expected = ORACLE_HASHES.len()
            + STAGE_B1_HASHES.len()
            + STAGE_B2_HASHES.len()
            + STAGE_B3A_HASHES.len();
        let total_sites = total_oracle_sites + total_b1_sites + total_b2_sites + total_b3a_sites;
        eprintln!(
            "SUMMARY: validated_w32={validated_w32}/{expected}, validated_w64={validated_w64}/{expected}, sites={total_sites} (oracle={total_oracle_sites}, b1={total_b1_sites}, b2={total_b2_sites}, b3a={total_b3a_sites}), b3a_gadgets={total_b3a_gadgets}, b3a_matrix_loads={total_b3a_matrix_loads}, max_b2_vgpr=v{max_b2_vgpr}, max_b3a_vgpr=v{max_b3a_vgpr}, b2_guarded=(w32:{total_b2_guarded_w32}, w64:{total_b2_guarded_w64}), b3a_guarded=(w32:{total_b3a_guarded_w32}, w64:{total_b3a_guarded_w64}), failures={}",
            failures.len()
        );
        assert_eq!(total_oracle_sites, 31, "expected 31 oracle sites");
        assert_eq!(total_b1_sites, 68, "expected 68 Stage B-1 sites");
        assert_eq!(total_b2_sites, 256, "expected 256 Stage B-2 sites");
        assert_eq!(total_b3a_sites, 30, "expected 30 Stage B-3a sites");
        assert_eq!(total_b3a_gadgets, 18, "expected 18 Stage B-3a gadgets");
        assert_eq!(
            total_b3a_matrix_loads, 54,
            "expected 54 Stage B-3a matrix loads"
        );
        assert_eq!(total_sites, 385, "expected 385 total sites");
        assert!(max_b2_vgpr <= 184, "max B-2 VGPR v{max_b2_vgpr} > v184");
        assert!(
            failures.is_empty() && validated_w32 == expected && validated_w64 == expected,
            "{} failures (w32={validated_w32}/{expected} w64={validated_w64}/{expected}):\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    #[test]
    fn bvh_auto_decodes_s_brev_and_inline_constants_and_rejects_non_bvh_program() {
        use crate::native::{ComputeIo, HwStage, NativeProgram, StageIo};

        // Program with zero `image_bvh*` instructions (`s_brev_b32 s0, -4; s_endpgm`):
        // `s_brev_b32` encoding: SOP1 `0xBE80_0000 | (dst << 16) | (op=0x0B << 8) | src0(0xC4 = -4)`.
        const S_BREV_B32_S0_NEG4: u32 = 0xBE80_0BC4;
        const S_ENDPGM: u32 = 0xBF81_0000;
        let code: Vec<u8> = [S_BREV_B32_S0_NEG4, S_ENDPGM]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [32, 1, 1],
            }),
            code,
        };
        let prog = crate::ir::build(&native.code, false, native.vgprs).expect("IR build");
        let analysis = super::Analysis::build(&native, &prog);
        let brev_inst = &prog.blocks[0].insts[0];
        assert_eq!(brev_inst.name(), "s_brev_b32");
        assert_eq!(
            super::decode_int_const(&crate::gfx10::Operand::Const(0xC4)),
            Some((-4i32) as u32)
        );
        assert_eq!(
            ((-4i32) as u32).reverse_bits(),
            0x3FFF_FFFF,
            "s_brev_b32 -4 must decode to 0x3FFF_FFFF mask-compare sentinel"
        );
        // Zero BVH instructions -> `recognize` returns `None`, `recognize_diagnosed` returns `Err`.
        assert!(super::recognize(&native, &prog).is_none());
        assert!(super::recognize_diagnosed(&native, &prog).is_err());
        let _ = analysis;
    }

    #[test]
    fn vcmpx_ne_zero_synthetic_encoding_writes_exec() {
        // VOPC `v_cmpx_ne_u32 exec_lo, 0, v7` (op=0xD5, src0=128 inline const 0, vsrc1=7).
        const V_CMPX_NE_U32_0_V7: u32 = 0x7C00_0000 | (0xD5 << 17) | (7 << 9) | 128;
        let machine = crate::gfx10::Instruction {
            offset: 0x100,
            encoding: crate::gfx10::Encoding::Vopc,
            opcode: 0xD5,
            words: vec![V_CMPX_NE_U32_0_V7],
        };
        let inst = crate::ir::inst_of(machine, false, 16)
            .expect("decode must succeed")
            .expect("instruction must not be dropped");
        assert_eq!(inst.name(), "v_cmpx_ne_u32");
        assert!(
            inst.writes
                .iter()
                .any(|&(r, _)| r == crate::ir::Reg::S(crate::ir::EXEC)),
            "v_cmpx_ne_u32 must write EXEC: {:?}",
            inst.writes
        );
        assert!(
            inst.reads.iter().any(|&(r, _)| r == crate::ir::Reg::V(7)),
            "v_cmpx_ne_u32 must read V(7): {:?}",
            inst.reads
        );
    }

    #[test]
    fn bdd_rejects_undescalarized_bare_readfirstlane_in_candidate_body() {
        use crate::emit::sites::{
            Body, Commit, FlagsSpec, Meaning, Site, Tmin, ValSrc, validate_sites,
        };
        use crate::ir::Reg;
        use crate::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};

        // Construct a minimal Wave32 CS program with:
        // - block 0 (0x00): TLAS `s_load_dwordx4 s[0:3], s[4:5], 0` + jump to walk entry (0x10)
        // - block 1 (0x10, E): `image_bvh64_intersect_ray` placeholder + bare `v_readfirstlane_b32 s10, v1`
        //   inside candidate body [C=0x10..J=0x18) + `v_mov_b32 v2, 1` commit decision
        // - block 2 (0x1c, X): `s_endpgm`.
        // Verify BDD rejects when `0x10` (`v_readfirstlane_b32`) is NOT in `descalarized_reads`!
        const S_MOV_S5_ZERO: u32 = 0xBE85_0380;
        const S_LOAD_DWORDX4_S0_S4: [u32; 2] = [0xF408_0002, 0xFA00_0000];
        const V_READFIRSTLANE_S10_V1: u32 = 0x7E14_0501; // VOP1 op=0x02 (`v_readfirstlane_b32` dst=s10, src0=v1)
        const V_MOV_V2_ONE: u32 = 0x7E04_0281;
        const S_BRANCH_0: u32 = 0xBF82_0000;
        const S_ENDPGM: u32 = 0xBF81_0000;

        let words = [
            S_MOV_S5_ZERO,           // 0x00
            S_LOAD_DWORDX4_S0_S4[0], // 0x04
            S_LOAD_DWORDX4_S0_S4[1], // 0x08
            S_BRANCH_0,              // 0x0c -> block 1 at 0x10
            V_READFIRSTLANE_S10_V1,  // 0x10 (C: bare non-waterfall v_readfirstlane_b32!)
            V_MOV_V2_ONE,            // 0x14
            S_BRANCH_0,              // 0x18 (J) -> block 2 at 0x1c
            S_ENDPGM,                // 0x1c (X)
        ];
        let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 16,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            }],
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [32, 1, 1],
            }),
            code,
        };
        let prog = crate::ir::build(&native.code, false, native.vgprs).expect("IR build");
        assert_eq!(prog.blocks[1].insts[0].name(), "v_readfirstlane_b32");

        let site = Site {
            entry: 0x10,
            exit: 0x1c,
            test: 0x10,
            bottom: None,
            ray: [0, 1, 2, 3, 4, 5, 6],
            view: 0x04,
            roots: Vec::new(),
            flags: FlagsSpec::fixed(0),
            mask: ValSrc::Const(0xFF),
            tmin: Tmin::Const(0.0),
            pass_cap: None,
            commit_all_candidates: false,
            outputs: vec![(2, Meaning::CommittedTOrEntry)],
            loads: Vec::new(),
            body: Some(Body {
                c: 0x10,
                j: 0x18,
                decision: 2,
                commit: Commit::Ne(0),
                abort_on_commit: false,
                prelude: Vec::new(),
                candidates: vec![(Reg::V(1), Meaning::Hit)],
                loads: Vec::new(),
                descalarized_reads: Vec::new(), // Intentionally OMITTED!
                nonuniform_loads: Vec::new(),
            }),
            pair: None,
            pos_bank: None,
            heap_tlas: false,
        };
        let res = validate_sites(0, vec![site], None, Vec::new(), &native, &prog);
        assert!(
            res.is_err(),
            "BDD audit MUST reject candidate body containing un-de-scalarized bare v_readfirstlane_b32"
        );
    }

    const LOCAL_SHADOW_HASHES: &[&str] = &[
        "002e93a6cc2aa355",
        "07c93bfb77fecebb",
        "0e64f14fae060d04",
        "96ccb14ef981fd85",
        "dbdbf36298727135",
    ];

    fn load_hashes_from_created_bin(
        bin_path: &Path,
        hashes: &[&str],
    ) -> std::collections::HashMap<String, Vec<u8>> {
        let want: std::collections::HashSet<&str> = hashes.iter().copied().collect();
        let bytes = std::fs::read(bin_path).expect("read created-shaders.bin");
        assert!(
            bytes.starts_with(b"VICPSHD1"),
            "bad created-shaders.bin magic"
        );
        let mut rest = &bytes[8..];
        let mut found = std::collections::HashMap::new();
        while let Some((hdr, after_hdr)) = rest.split_at_checked(4) {
            let len = u32::from_le_bytes(hdr.try_into().unwrap()) as usize;
            let Some((slice, tail)) = after_hdr.split_at_checked(len) else {
                break;
            };
            rest = tail;
            let hash = blake3::hash(slice).to_hex()[..16].to_owned();
            if want.contains(hash.as_str()) {
                found.insert(hash, slice.to_vec());
            }
        }
        found
    }

    #[test]
    #[ignore = "Pass 37 G1b 5 local-shadow RT shaders corpus + 6-profile dxil.dll verification"]
    fn verify_local_shadow_5_corpus() {
        let bin = std::env::var_os("PEGASUS_CORPUS_BIN")
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from)
            .expect("set PEGASUS_CORPUS_BIN");
        let dump_dir = std::env::var_os("PEGASUS_P37_DUMP_DIR")
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from);
        let found = load_hashes_from_created_bin(&bin, LOCAL_SHADOW_HASHES);
        assert_eq!(
            found.len(),
            LOCAL_SHADOW_HASHES.len(),
            "missing local-shadow shaders in {}",
            bin.display()
        );

        let val_path = crate::emit::validator::Validator::default_path()
            .expect("dxil.dll default_path must resolve");
        let dxc_exe = val_path
            .parent()
            .expect("dxil.dll parent dir")
            .join("dxc.exe");
        assert!(dxc_exe.exists(), "dxc.exe must exist next to dxil.dll");
        let mut validator =
            crate::emit::validator::Validator::load(Some(&val_path)).expect("dxil.dll must load");

        const PROFILES: &[(&str, u32, u32, bool, u32, u32)] = &[
            ("nv-1m-w32", 32, 32, true, 999_999, 999_996),
            ("amd-2m-w64", 32, 64, false, 2_097_151, 2_097_148),
            ("intel-1m-w8", 8, 32, false, 999_999, 999_996),
            ("intel-2m-w8", 8, 32, false, 2_097_151, 2_097_148),
            ("intel-1m-w16", 16, 32, false, 999_999, 999_996),
            ("intel-2m-w16", 16, 32, false, 2_097_151, 2_097_148),
        ];

        let mut total_validated = 0usize;
        for &h in LOCAL_SHADOW_HASHES {
            let bytes = &found[h];
            if let Some(dir) = &dump_dir {
                std::fs::create_dir_all(dir).expect("mkdir dump_dir");
                std::fs::write(dir.join(format!("{h}.cdxil")), bytes).expect("write cdxil");
            }
            let dxbc = Container::parse(bytes).expect("parse dxbc");
            let native = extract_stage_program(&dxbc).expect("extract native");
            let prog = spill::build(&native).expect("build ir");
            let rec = super::recognize_diagnosed(&native, &prog)
                .unwrap_or_else(|e| panic!("{h}: recognize failed: {e}"));
            assert!(
                rec.sites.iter().any(|s| s.heap_tlas) && rec.sites.iter().any(|s| !s.heap_tlas),
                "{h}: expected both heap_tlas and static-table TLAS sites"
            );
            let plan =
                sites::validate_sites(0, rec.sites, rec.lds_init, rec.pos_gadgets, &native, &prog)
                    .unwrap_or_else(|e| panic!("{h}: validate_sites failed: {e}"));

            for &(label, min_w, max_w, is_nv, heap_lim, title_lim) in PROFILES {
                emit::set_host_min_wave(min_w);
                emit::set_host_max_wave(max_w);
                emit::set_host_nvidia(is_nv);
                emit::set_view_heap_limit(heap_lim);
                emit::set_view_title_limit(title_lim);

                let mut host = emit::translate(bytes)
                    .unwrap_or_else(|e| panic!("{h} [{label}]: translate failed: {e}"));
                assert!(
                    host.uses_heap_rtas,
                    "{h} [{label}]: uses_heap_rtas must be true"
                );
                assert!(
                    host.root_srvs.contains(&sites::SLOT_RTAS),
                    "{h} [{label}]: missing SLOT_RTAS (t248)"
                );
                assert!(
                    host.root_srvs.contains(&emit::SLOT_SHIFTS),
                    "{h} [{label}]: missing SLOT_SHIFTS (t253)"
                );
                assert!(
                    !host.root_srvs.contains(&emit::SLOT_MEMORY),
                    "{h} [{label}]: must not fall back to SLOT_MEMORY (t254)"
                );
                validator
                    .validate(&mut host.dxil)
                    .unwrap_or_else(|e| panic!("{h} [{label}]: dxil.dll rejected: {e:?}"));
                total_validated += 1;

                if label == "nv-1m-w32" {
                    let (guarded_ops, proceed_loops) = audit_dxil_guards_and_callbacks(
                        &dxc_exe,
                        &host.dxil,
                        &format!("{h}_{label}"),
                    )
                    .unwrap_or_else(|e| panic!("{h} [{label}]: DXIL guard audit failed: {e}"));
                    let samp_hex: Vec<String> = host
                        .samplers
                        .iter()
                        .map(|w| format!("{:08x} {:08x} {:08x} {:08x}", w[0], w[1], w[2], w[3]))
                        .collect();
                    let mut base = emit::translate_baseline(bytes).unwrap_or_else(|e| {
                        panic!("{h} [{label}]: baseline translate failed: {e}")
                    });
                    assert!(
                        base.uses_heap_rtas,
                        "{h} [{label}]: baseline uses_heap_rtas must be true"
                    );
                    validator.validate(&mut base.dxil).unwrap_or_else(|e| {
                        panic!("{h} [{label}]: baseline dxil.dll rejected: {e:?}")
                    });
                    eprintln!(
                        "PASS {h}: sites={} dxil={}B baseline={}B srvs={:?} promoted={} guarded_ops={guarded_ops} proceed_loops={proceed_loops} samplers={samp_hex:?}",
                        plan.len(),
                        host.dxil.len(),
                        base.dxil.len(),
                        host.root_srvs,
                        host.promoted.len(),
                    );
                }
            }
        }
        emit::set_host_min_wave(32);
        emit::set_host_max_wave(32);
        emit::set_host_nvidia(false);
        emit::set_view_heap_limit(0);
        emit::set_view_title_limit(0);
        assert_eq!(total_validated, LOCAL_SHADOW_HASHES.len() * PROFILES.len());
        eprintln!(
            "ALL 5 LOCAL-SHADOW SHADERS PASSED: {total_validated}/{} dxil.dll validations + guard audit + baseline!",
            LOCAL_SHADOW_HASHES.len() * PROFILES.len()
        );
    }
}
