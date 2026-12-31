//! Clean-room PegasusVI Hair Index Search Tuning (`hair_search`, `TUNING_HAIR_SEARCH`).
//!
//! Replaces monotonic ascending 1,024-step linear hair-strand index scans
//! (`while (i < count && table[i] < target) i += 1`) with a **Wave32 + Wave64
//! portable two-stage search**:
//!
//! 1. **Wave-parallel coarse bracket**: when the full wave is active and shares
//!    a uniform search key (`WaveActiveAllTrue`), all `W` lanes (`32` on NVIDIA,
//!    `64` on AMD, queried dynamically via `dx.op.waveGetLaneCount` / `waveGetLaneIndex`)
//!    probe `stride = span >> log2(W)` apart in parallel (`init + stride * lane`),
//!    and a single `WaveActiveBallot` + `countbits(x) + countbits(y)` collapses
//!    a 1,024-entry table into `[lo, hi)` of width `<= 32` (Wave32) or `<= 16` (Wave64)
//!    in **1 memory transaction**.
//! 2. **Exact binary search**: narrows `[lo, hi)` in `ceil(log2(hi - lo))` iterations
//!    (`5` steps Wave32 / `4` steps Wave64 uniform; `10` steps divergent fallback),
//!    producing the **bit-exact** first index `i in [init, count]` where
//!    `!(table[i] < target)`.
//!
//! Strictly gated by `TUNING_HAIR_SEARCH` and VGPR occupancy guard (`<= MAX_TUNING_VGPRS`).

use super::super::bitcode::compiler61::C61Dom;
use super::super::bitcode::{
    Attr, Bin, Cast, FastMap, Module, Op, Term, TypeDef, V, for_each_operand, opt, pred,
    rewrite_operands, successors,
};
use super::super::shader::{Shader, flags};
use super::{MAX_TUNING_VGPRS, NaturalLoop, find_natural_loops, loop_defined_insts};

/// Known retail RAGE hair strand-search compute hashes (`0` allows structural match in tests).
const HAIR_SEARCH_HASHES: &[u64] = &[];

/// Minimum static trip count (when `count` is a constant) required before replacing a linear scan.
const MIN_STATIC_TRIP_COUNT: u32 = 32;

/// Matched linear ascending search loop descriptor.
struct LinearSearchLoop {
    preheader: usize,
    header: usize,
    exit_blk: usize,
    members: Vec<bool>,
    idx_phi: u32,
    init_val: V,
    count_val: V,
    bound_pred: u8,
    /// Pure ordered instructions inside the loop computing `probe_cmp(idx_phi)`.
    probe_cone: Vec<u32>,
    /// Final `i1` comparison instruction: `true` means "continue scanning (`table[idx] < target`)".
    probe_cond: u32,
    /// Whether `probe_cond` needs negation so `true` means "less than target / keep scanning".
    invert_probe: bool,
    /// Loop-invariant search key operand compared against the table load.
    target_val: V,
}

/// Checks if `id` is a pure read-only table load (`rawBufferLoad`/`bufferLoad`/`Load`).
fn is_table_read(m: &Module, id: u32) -> bool {
    match &m.insts[id as usize].op {
        Op::Load(_) => true,
        Op::Call(fid, _) => {
            let name = m.funcs[*fid as usize].name.as_str();
            name.starts_with("dx.op.rawBufferLoad.") || name.starts_with("dx.op.bufferLoad.")
        }
        _ => false,
    }
}

/// Extracts `(idx_phi, init_val, step_inst)` for a `+1` induction variable in `header`.
fn find_unit_induction_phi(
    m: &Module,
    lp: &NaturalLoop,
    pre: usize,
    latch: usize,
) -> Option<(u32, V, u32)> {
    for &phi_id in &m.blocks[lp.header].phis {
        if m.types[m.insts[phi_id as usize].ty.0 as usize] != TypeDef::Int(32) {
            continue;
        }
        let Op::Phi(edges) = &m.insts[phi_id as usize].op else {
            continue;
        };
        if edges.len() != 2 {
            continue;
        }
        let mut init_v = None;
        let mut back_v = None;
        for &(v, b) in edges {
            if b == pre {
                init_v = Some(v);
            } else if b == latch {
                back_v = Some(v);
            }
        }
        let (Some(init), Some(V::Inst(step_id))) = (init_v, back_v) else {
            continue;
        };
        if let Op::Bin(Bin::Add, a, b) = m.insts[step_id as usize].op {
            let is_plus_one = (a == V::Inst(phi_id) && m.int_k(b).is_some_and(|(_, k)| k == 1))
                || (b == V::Inst(phi_id) && m.int_k(a).is_some_and(|(_, k)| k == 1));
            if is_plus_one {
                return Some((phi_id, init, step_id));
            }
        }
    }
    None
}

/// Recognizes `idx < count` (unsigned `IULT` or signed `SLT`) or `count > idx`.
fn match_upper_bound(m: &Module, cond: V, idx_phi: u32, loop_defs: &[bool]) -> Option<(V, u8)> {
    let V::Inst(cid) = cond else { return None };
    let Op::Cmp(code, a, b) = m.insts[cid as usize].op else {
        return None;
    };
    let is_inv = |v: V| -> bool {
        !matches!(v, V::Inst(id) if (id as usize) < loop_defs.len() && loop_defs[id as usize])
    };
    if a == V::Inst(idx_phi) && is_inv(b) && matches!(code, pred::IULT | pred::SLT) {
        return Some((b, code));
    }
    if b == V::Inst(idx_phi) && is_inv(a) && matches!(code, pred::IUGT | pred::SGT) {
        let flipped = if code == pred::IUGT {
            pred::IULT
        } else {
            pred::SLT
        };
        return Some((a, flipped));
    }
    None
}

/// Collects the dependency cone of `root_id` restricted to instructions inside `loop_defs`,
/// verifying every instruction is pure/read-only (zero writes/barriers/atomics/phis other
/// than `idx_phi`) and that at least one table read depends on `idx_phi`.
fn collect_probe_cone(
    m: &Module,
    root_id: u32,
    idx_phi: u32,
    loop_defs: &[bool],
    effects: &[opt::Effect],
) -> Option<(Vec<u32>, V)> {
    let Op::Cmp(cmp_code, lhs, rhs) = m.insts[root_id as usize].op else {
        return None;
    };
    // Require a monotone ordering comparison (not equality-only).
    let is_order_cmp = matches!(
        cmp_code,
        pred::IULT
            | pred::IULE
            | pred::IUGT
            | pred::IUGE
            | pred::SLT
            | pred::SLE
            | pred::SGT
            | pred::SGE
            | pred::OLT
            | pred::OLE
            | pred::OGT
            | pred::OGE
            | pred::ULT
            | pred::ULE
            | pred::UGT
            | pred::UGE
    );
    if !is_order_cmp {
        return None;
    }

    let in_loop = |v: V| -> bool {
        matches!(v, V::Inst(id) if (id as usize) < loop_defs.len() && loop_defs[id as usize])
    };
    // Exactly one side of the compare must be loop-invariant (the search `target`),
    // and the other side must come from inside the loop (the loaded table entry).
    let target_val = match (in_loop(lhs), in_loop(rhs)) {
        (true, false) => rhs,
        (false, true) => lhs,
        _ => return None,
    };
    // Target must be 32-bit int or float so wave-uniform check can bitcast cleanly.
    let target_ty = &m.types[m.type_of(target_val).0 as usize];
    if !matches!(target_ty, TypeDef::Int(32) | TypeDef::Float) {
        return None;
    }

    let mut visited = FastMap::default();
    let mut order = Vec::new();
    let mut stack: Vec<(u32, bool)> = vec![(root_id, false)];
    let mut has_table_load = false;
    let mut uses_idx = false;

    while let Some((id, post)) = stack.pop() {
        if post {
            order.push(id);
            continue;
        }
        if visited.contains_key(&id) {
            continue;
        }
        visited.insert(id, ());
        if id == idx_phi {
            uses_idx = true;
            continue;
        }
        if !loop_defs[id as usize] {
            continue;
        }
        if matches!(m.insts[id as usize].op, Op::Phi(_)) {
            return None;
        }
        let eff = m.class(id, |fid| effects[fid]);
        if !matches!(eff, opt::Effect::Pure | opt::Effect::Reads) {
            return None;
        }
        if is_table_read(m, id) {
            has_table_load = true;
        }
        stack.push((id, true));
        let mut deps = Vec::new();
        for_each_operand(&m.insts[id as usize].op, |v| {
            if let V::Inst(src) = v {
                if src == idx_phi {
                    uses_idx = true;
                } else if (src as usize) < loop_defs.len() && loop_defs[src as usize] {
                    deps.push(src);
                }
            }
        });
        for src in deps.into_iter().rev() {
            if !visited.contains_key(&src) {
                stack.push((src, false));
            }
        }
    }

    if !has_table_load || !uses_idx || order.len() > 24 {
        return None;
    }
    Some((order, target_val))
}

/// Inspects natural loops in `m` to locate a 1,024-step (or dynamic large-count) linear
/// ascending search loop eligible for wave-parallel + binary search lowering.
fn detect_linear_search(m: &Module) -> Option<LinearSearchLoop> {
    let effects = m.effects();
    let loops = find_natural_loops(m);

    for lp in loops {
        let Some(pre) = lp.preheader else { continue };
        if lp.latches.len() != 1 || lp.exit_blocks.len() != 1 {
            continue;
        }
        let latch = lp.latches[0];
        let exit_blk = lp.exit_blocks[0];
        let loop_defs = loop_defined_insts(m, &lp.members);

        // Reject any loop containing writes, atomics, stores, or barriers.
        let mut has_side_effects = false;
        let mut member_count = 0usize;
        for (bi, &in_l) in lp.members.iter().enumerate() {
            if !in_l {
                continue;
            }
            member_count += 1;
            for &id in &m.blocks[bi].body {
                let eff = m.class(id, |fid| effects[fid]);
                if matches!(eff, opt::Effect::Writes | opt::Effect::Lanes) {
                    has_side_effects = true;
                    break;
                }
            }
            if has_side_effects {
                break;
            }
        }
        if has_side_effects || member_count > 3 {
            continue;
        }

        // Only single-induction-phi loops (pure index search).
        if m.blocks[lp.header].phis.len() != 1 {
            continue;
        }
        let Some((idx_phi, init_val, _step_id)) = find_unit_induction_phi(m, &lp, pre, latch)
        else {
            continue;
        };

        // Ensure no other instruction defined inside the loop escapes to outside blocks
        // except `idx_phi` itself.
        let mut escapes_other = false;
        for (bi, blk) in m.blocks.iter().enumerate() {
            if lp.members[bi] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&m.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && (src as usize) < loop_defs.len()
                        && loop_defs[src as usize]
                        && src != idx_phi
                    {
                        escapes_other = true;
                    }
                });
            }
            if let Some(Term::CondBr(c, ..)) = blk.term
                && let V::Inst(src) = c
                && (src as usize) < loop_defs.len()
                && loop_defs[src as usize]
                && src != idx_phi
            {
                escapes_other = true;
            }
        }
        if escapes_other {
            continue;
        }

        // Match either:
        // Pattern A (2-block short-circuit):
        //   header: CondBr(idx < count, probe_blk, exit_blk)
        //   probe_blk (== latch): CondBr(table[idx] < target, header, exit_blk)
        // Pattern B (1-block combined):
        //   header (== latch): CondBr((idx < count) & (table[idx] < target), header, exit_blk)
        let Some(Term::CondBr(h_cond, h_t, h_f)) = m.blocks[lp.header].term else {
            continue;
        };

        // Pattern A: short-circuit header -> probe_blk -> header.
        if lp.header != latch && h_t == latch && h_f == exit_blk {
            let Some((count_val, bound_pred)) = match_upper_bound(m, h_cond, idx_phi, &loop_defs)
            else {
                continue;
            };
            if let Some((_, k)) = m.int_k(count_val)
                && (k as u32) < MIN_STATIC_TRIP_COUNT
            {
                continue;
            }
            let Some(Term::CondBr(p_cond, p_t, p_f)) = m.blocks[latch].term else {
                continue;
            };
            let (probe_cond, invert_probe) = if p_t == lp.header && p_f == exit_blk {
                let V::Inst(pid) = p_cond else { continue };
                (pid, false)
            } else if p_f == lp.header && p_t == exit_blk {
                let V::Inst(pid) = p_cond else { continue };
                (pid, true)
            } else {
                continue;
            };
            let Some((probe_cone, target_val)) =
                collect_probe_cone(m, probe_cond, idx_phi, &loop_defs, &effects)
            else {
                continue;
            };
            return Some(LinearSearchLoop {
                preheader: pre,
                header: lp.header,
                exit_blk,
                members: lp.members,
                idx_phi,
                init_val,
                count_val,
                bound_pred,
                probe_cone,
                probe_cond,
                invert_probe,
                target_val,
            });
        }

        // Pattern B: single-block loop header == latch with `cond = bound & probe`.
        if lp.header == latch && h_t == lp.header && h_f == exit_blk {
            let V::Inst(and_id) = h_cond else { continue };
            let Op::Bin(Bin::And, c_a, c_b) = m.insts[and_id as usize].op else {
                continue;
            };
            let matched = if let Some(b_info) = match_upper_bound(m, c_a, idx_phi, &loop_defs) {
                Some((b_info, c_b))
            } else {
                match_upper_bound(m, c_b, idx_phi, &loop_defs).map(|b_info| (b_info, c_a))
            };
            let Some(((count_val, bound_pred), probe_v)) = matched else {
                continue;
            };
            if let Some((_, k)) = m.int_k(count_val)
                && (k as u32) < MIN_STATIC_TRIP_COUNT
            {
                continue;
            }
            let V::Inst(probe_cond) = probe_v else {
                continue;
            };
            let Some((probe_cone, target_val)) =
                collect_probe_cone(m, probe_cond, idx_phi, &loop_defs, &effects)
            else {
                continue;
            };
            return Some(LinearSearchLoop {
                preheader: pre,
                header: lp.header,
                exit_blk,
                members: lp.members,
                idx_phi,
                init_val,
                count_val,
                bound_pred,
                probe_cone,
                probe_cond,
                invert_probe: false,
                target_val,
            });
        }
    }
    None
}

/// Clones `probe_cone` into `blk`, replacing `idx_phi` with `probe_idx`, and returns the
/// `i1` value indicating "element at `probe_idx` is still strictly before target (keep searching)".
fn emit_cloned_probe(m: &mut Module, blk: usize, plan: &LinearSearchLoop, probe_idx: V) -> V {
    let mut map: FastMap<u32, V> = FastMap::default();
    map.insert(plan.idx_phi, probe_idx);

    for &orig_id in &plan.probe_cone {
        let mut cloned = m.insts[orig_id as usize].clone();
        rewrite_operands(&mut cloned.op, |v| match v {
            V::Inst(src) => map.get(&src).copied().unwrap_or(v),
            _ => v,
        });
        let new_id = m.insts.len() as u32;
        m.insts.push(cloned);
        m.blocks[blk].body.push(new_id);
        map.insert(orig_id, V::Inst(new_id));
    }

    let raw_cond = map[&plan.probe_cond];
    if plan.invert_probe {
        let k_true = m.bool(true);
        m.bin(blk, Bin::Xor, raw_cond, k_true)
    } else {
        raw_cond
    }
}

/// Applies the wave-parallel coarse + binary hair index search tuning.
pub(crate) fn apply(shader: &mut Shader, prog_hash: u64) -> bool {
    if shader.threads.is_none() || shader.mesh.is_some() {
        return false;
    }
    // Strictly fail-closed on unverified retail hashes (`prog_hash != 0`) so arbitrary
    // unsorted compute linear scans across GTA VI are NEVER converted to binary search!
    if prog_hash != 0 && !HAIR_SEARCH_HASHES.contains(&prog_hash) {
        return false;
    }
    if shader.m.estimate_peak_vgprs() > MAX_TUNING_VGPRS {
        return false;
    }

    let Some(plan) = detect_linear_search(&shader.m) else {
        return false;
    };

    let m = &mut shader.m;
    let ty_i1 = m.int(1);
    let ty_i32 = m.int(32);
    let ty_i4 = m.named_struct("dx.types.fouri32", vec![ty_i32, ty_i32, ty_i32, ty_i32]);

    // Declare Wave32+Wave64 portable DXIL intrinsics.
    let fn_lane_idx = V::Func(m.declare_dx_op("waveGetLaneIndex", Attr::ReadOnly, ty_i32, &[]));
    let fn_lane_cnt = V::Func(m.declare_dx_op("waveGetLaneCount", Attr::ReadNone, ty_i32, &[]));
    let fn_first_i32 =
        V::Func(m.declare_dx_op("waveReadLaneFirst.i32", Attr::NoUnwind, ty_i32, &[ty_i32]));
    let fn_all_true = V::Func(m.declare_dx_op("waveAllTrue", Attr::NoUnwind, ty_i1, &[ty_i1]));
    let fn_ballot = V::Func(m.declare_dx_op("waveActiveBallot", Attr::NoUnwind, ty_i4, &[ty_i1]));
    let fn_unary_bits =
        V::Func(m.declare_dx_op("unaryBits.i32", Attr::ReadNone, ty_i32, &[ty_i32]));

    let c_0 = m.i32(0);
    let c_1 = m.i32(1);
    let c_true = m.bool(true);
    let op_countbits = m.i32(31);
    let op_firstbit_lo = m.i32(32);
    let op_lane_idx = m.i32(111);
    let op_lane_cnt = m.i32(112);
    let op_all_true = m.i32(114);
    let op_ballot = m.i32(116);
    let op_first_i32 = m.i32(118);

    // Create 6 clean structured blocks:
    // pre -> b_entry -> b_coarse -> (b_coop_probe -> b_bs_hdr) | b_bs_hdr -> b_bs_body <-> b_bs_hdr -> b_done -> exit_blk
    let b_entry = m.new_block();
    let b_coarse = m.new_block();
    let b_coop_probe = m.new_block();
    let b_bs_hdr = m.new_block();
    let b_bs_body = m.new_block();
    let b_done = m.new_block();

    // 1. b_entry: guard `init < count`.
    let has_items = m.cmp(b_entry, plan.bound_pred, plan.init_val, plan.count_val);
    let span = m.bin(b_entry, Bin::Sub, plan.count_val, plan.init_val);
    m.terminate(b_entry, Term::CondBr(has_items, b_coarse, b_done));

    // 2. b_coarse: check full-wave + wave-uniform `(target, init, count, probe invariants)`
    //    + `span >= wave_cnt`, wrapped in `WaveAllTrue` so ALL lanes enter `b_coop_probe`
    //    together or fall back to `b_bs_hdr` together (never diverging around `WaveActiveBallot`!).
    let lane = m.call(b_coarse, fn_lane_idx, vec![op_lane_idx]);
    let wave_cnt = m.call(b_coarse, fn_lane_cnt, vec![op_lane_cnt]);
    let log2_w = m.call(b_coarse, fn_unary_bits, vec![op_firstbit_lo, wave_cnt]);

    let active_b = m.call(b_coarse, fn_ballot, vec![op_ballot, c_true]);
    let act_x = m.extract(b_coarse, active_b, 0);
    let act_y = m.extract(b_coarse, active_b, 1);
    let act_cx = m.call(b_coarse, fn_unary_bits, vec![op_countbits, act_x]);
    let act_cy = m.call(b_coarse, fn_unary_bits, vec![op_countbits, act_y]);
    let act_total = m.bin(b_coarse, Bin::Add, act_cx, act_cy);
    let full_wave = m.cmp(b_coarse, pred::EQ, act_total, wave_cnt);

    // Collect every dynamic loop-invariant 32-bit operand (`target`, `init`, `count`, plus any
    // non-constant external operand consumed by `probe_cone` such as table base offset) and
    // verify wave-uniformity via `WaveReadLaneFirst` + `Cmp(EQ)`.
    let mut uniform_vals: Vec<V> = vec![plan.target_val, plan.init_val, plan.count_val];
    let mut probe_has_non_scalar_inv = false;
    for &cid in &plan.probe_cone {
        for_each_operand(&m.insts[cid as usize].op, |v| {
            if let V::Inst(src) = v
                && src != plan.idx_phi
                && !plan.probe_cone.contains(&src)
            {
                match m.types[m.type_of(v).0 as usize] {
                    TypeDef::Int(32) | TypeDef::Float => {
                        if !uniform_vals.contains(&v) {
                            uniform_vals.push(v);
                        }
                    }
                    // Resource handles are uniform handles from SRV bindings; skip.
                    TypeDef::Struct(..) | TypeDef::Ptr(..) => {}
                    _ => probe_has_non_scalar_inv = true,
                }
            }
        });
    }

    let mut lane_ok = full_wave;
    if probe_has_non_scalar_inv {
        lane_ok = m.bool(false);
    } else {
        for val in uniform_vals {
            if matches!(val, V::Const(_)) {
                continue;
            }
            let as_i32 = if m.types[m.type_of(val).0 as usize] == TypeDef::Float {
                m.cast(b_coarse, Cast::Bitcast, val, ty_i32)
            } else {
                val
            };
            let first = m.call(b_coarse, fn_first_i32, vec![op_first_i32, as_i32]);
            let eq = m.cmp(b_coarse, pred::EQ, as_i32, first);
            lane_ok = m.bin(b_coarse, Bin::And, lane_ok, eq);
        }
        let ge_pred = if plan.bound_pred == pred::SLT {
            pred::SGE
        } else {
            pred::IUGE
        };
        let big_enough = m.cmp(b_coarse, ge_pred, span, wave_cnt);
        lane_ok = m.bin(b_coarse, Bin::And, lane_ok, big_enough);
    }
    // Wrap in `WaveAllTrue` so the coarse-probe branch is 100% wave-uniform!
    let can_coop = m.call(b_coarse, fn_all_true, vec![op_all_true, lane_ok]);
    m.terminate(b_coarse, Term::CondBr(can_coop, b_coop_probe, b_bs_hdr));

    // 3. b_coop_probe: 1 parallel probe per lane across Wave32 or Wave64.
    let stride = m.bin(b_coop_probe, Bin::LShr, span, log2_w);
    let lane_off = m.bin(b_coop_probe, Bin::Mul, stride, lane);
    let probe_idx = m.bin(b_coop_probe, Bin::Add, plan.init_val, lane_off);
    let coarse_less = emit_cloned_probe(m, b_coop_probe, &plan, probe_idx);

    let less_b = m.call(b_coop_probe, fn_ballot, vec![op_ballot, coarse_less]);
    let less_x = m.extract(b_coop_probe, less_b, 0);
    let less_y = m.extract(b_coop_probe, less_b, 1);
    let less_cx = m.call(b_coop_probe, fn_unary_bits, vec![op_countbits, less_x]);
    let less_cy = m.call(b_coop_probe, fn_unary_bits, vec![op_countbits, less_y]);
    let k_hi = m.bin(b_coop_probe, Bin::Add, less_cx, less_cy);

    let k_is_zero = m.cmp(b_coop_probe, pred::EQ, k_hi, c_0);
    let k_is_full = m.cmp(b_coop_probe, pred::EQ, k_hi, wave_cnt);
    let k_minus_1 = m.bin(b_coop_probe, Bin::Sub, k_hi, c_1);
    let lo_step = m.bin(b_coop_probe, Bin::Mul, stride, k_minus_1);
    let lo_base = m.bin(b_coop_probe, Bin::Add, plan.init_val, lo_step);
    let lo_next_start = m.bin(b_coop_probe, Bin::Add, lo_base, c_1);
    let lo_coop = m.select(b_coop_probe, k_is_zero, plan.init_val, lo_next_start);

    let hi_step = m.bin(b_coop_probe, Bin::Mul, stride, k_hi);
    let hi_cand = m.bin(b_coop_probe, Bin::Add, plan.init_val, hi_step);
    let hi_coop = m.select(b_coop_probe, k_is_full, plan.count_val, hi_cand);
    m.terminate(b_coop_probe, Term::Br(b_bs_hdr));

    // 4. b_bs_hdr: binary search loop header `while (lo < hi)` matching signedness of original bound!
    let lo_phi = m.phi(b_bs_hdr, ty_i32);
    let hi_phi = m.phi(b_bs_hdr, ty_i32);
    let more = m.cmp(b_bs_hdr, plan.bound_pred, lo_phi, hi_phi);
    m.terminate(b_bs_hdr, Term::CondBr(more, b_bs_body, b_done));

    // 5. b_bs_body: single binary-search probe at `mid = lo + ((hi - lo) >> 1)`.
    let diff = m.bin(b_bs_body, Bin::Sub, hi_phi, lo_phi);
    let half = m.bin(b_bs_body, Bin::LShr, diff, c_1);
    let mid = m.bin(b_bs_body, Bin::Add, lo_phi, half);
    let mid_less = emit_cloned_probe(m, b_bs_body, &plan, mid);
    let mid_plus_1 = m.bin(b_bs_body, Bin::Add, mid, c_1);
    let lo_next = m.select(b_bs_body, mid_less, mid_plus_1, lo_phi);
    let hi_next = m.select(b_bs_body, mid_less, hi_phi, mid);
    m.terminate(b_bs_body, Term::Br(b_bs_hdr));

    // Wire binary-search Phis.
    m.set_phi(
        lo_phi,
        vec![
            (plan.init_val, b_coarse),
            (lo_coop, b_coop_probe),
            (lo_next, b_bs_body),
        ],
    );
    m.set_phi(
        hi_phi,
        vec![
            (plan.count_val, b_coarse),
            (hi_coop, b_coop_probe),
            (hi_next, b_bs_body),
        ],
    );

    // 6. b_done: merge early-empty `init_val` and converged `lo_phi`, branch to `exit_blk`.
    let res_idx = m.phi(b_done, ty_i32);
    m.set_phi(res_idx, vec![(plan.init_val, b_entry), (lo_phi, b_bs_hdr)]);
    m.terminate(b_done, Term::Br(plan.exit_blk));

    // Redirect preheader from old linear header to `b_entry`.
    m.blocks[plan.preheader].term = Some(Term::Br(b_entry));

    // Update exit_blk phis and external uses of `plan.idx_phi`.
    for &phi_id in &m.blocks[plan.exit_blk].phis {
        if let Op::Phi(edges) = &mut m.insts[phi_id as usize].op {
            let mut had_loop_edge = false;
            edges.retain(|&(_, pred_b)| {
                if pred_b < plan.members.len() && plan.members[pred_b] {
                    had_loop_edge = true;
                    false
                } else {
                    true
                }
            });
            if had_loop_edge {
                edges.push((res_idx, b_done));
            }
        }
    }
    let old_idx = V::Inst(plan.idx_phi);
    for (bi, blk) in m.blocks.iter().enumerate() {
        if bi < plan.members.len() && plan.members[bi] {
            continue;
        }
        for &id in blk.phis.iter().chain(&blk.body) {
            rewrite_operands(&mut m.insts[id as usize].op, |v| {
                if v == old_idx { res_idx } else { v }
            });
        }
    }
    // Check terminator of external blocks as well.
    for (bi, blk) in m.blocks.iter_mut().enumerate() {
        if bi < plan.members.len() && plan.members[bi] {
            continue;
        }
        if let Some(Term::CondBr(c, ..)) = &mut blk.term
            && *c == old_idx
        {
            *c = res_idx;
        }
    }

    // Check dominance / sanity: original header is now unreachable and cleaned up by DCE.
    let _ = C61Dom::build(m);
    let _ = successors(m.blocks[plan.header].term);

    shader.flags |= flags::WAVE_OPS;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Bin, Term, pred};
    use crate::emit::shader::Shader;
    use crate::emit::validator::Validator;
    use crate::emit::{
        DG_ALL, DG_CROSS_VENDOR, FIX_ALL, TUNING_HAIR_SEARCH, set_host_max_wave, set_host_nvidia,
        set_view_heap_limit, with_corrections_opt, with_driver_guards, with_tuning_opt,
    };

    fn build_linear_hair_search_shader() -> Shader {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        let srv = sh.root_srv_handle(0);
        let uav = sh.root_uav_handle(1);

        let b_pre = sh.entry;
        let b_hdr = sh.m.new_block();
        let b_probe = sh.m.new_block();
        let b_exit = sh.m.new_block();

        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let c4 = sh.m.i32(4);
        let c1024 = sh.m.i32(1024);
        let mask1 = sh.m.i8(1);
        let undef_i = sh.m.undef(sh.t.i32);
        let ty_res_i32 = sh.m.named_struct(
            "dx.types.ResRet.i32",
            vec![sh.t.i32, sh.t.i32, sh.t.i32, sh.t.i32, sh.t.i32],
        );

        // Read search target from root SRV offset 4096.
        let c4096 = sh.m.i32(4096);
        let t_load = sh.op(
            b_pre,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            ty_res_i32,
            139,
            &[srv, c4096, undef_i, mask1, c4],
        );
        let target = sh.m.extract(b_pre, t_load, 0);
        sh.m.terminate(b_pre, Term::Br(b_hdr));

        // Linear scan: while (i < 1024 && table[i] < target) i += 1
        let idx = sh.m.phi(b_hdr, sh.t.i32);
        let in_range = sh.m.cmp(b_hdr, pred::IULT, idx, c1024);
        sh.m.terminate(b_hdr, Term::CondBr(in_range, b_probe, b_exit));

        let c2 = sh.m.i32(2);
        let byte_off = sh.m.bin(b_probe, Bin::Shl, idx, c2);
        let elem_load = sh.op(
            b_probe,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            ty_res_i32,
            139,
            &[srv, byte_off, undef_i, mask1, c4],
        );
        let elem = sh.m.extract(b_probe, elem_load, 0);
        let keep_going = sh.m.cmp(b_probe, pred::IULT, elem, target);
        let next_idx = sh.m.bin(b_probe, Bin::Add, idx, c1);
        sh.m.terminate(b_probe, Term::CondBr(keep_going, b_hdr, b_exit));

        sh.m.set_phi(idx, vec![(c0, b_pre), (next_idx, b_probe)]);

        let found = sh.m.phi(b_exit, sh.t.i32);
        sh.m.set_phi(found, vec![(idx, b_hdr), (idx, b_probe)]);
        sh.op(
            b_exit,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[
                uav, c0, undef_i, found, undef_i, undef_i, undef_i, mask1, c4,
            ],
        );
        sh.m.terminate(b_exit, Term::Ret);
        sh
    }

    #[test]
    fn hair_search_rejects_unverified_retail_hash() {
        let mut sh = build_linear_hair_search_shader();
        assert!(
            !apply(&mut sh, 0x1234_5678_9ABC_DEF0),
            "hair_search must fail closed on unverified retail hashes"
        );
    }

    #[test]
    fn hair_search_rewrites_linear_scan_to_wave_coarse_plus_binary_and_validates_dual_host() {
        let _host_guard = crate::emit::EmitHostTestGuard::lock();
        let mut sh = build_linear_hair_search_shader();
        assert!(
            apply(&mut sh, 0),
            "hair_search must match 1024-step linear scan"
        );
        assert!(
            sh.m.funcs
                .iter()
                .any(|f| f.name == "dx.op.waveActiveBallot"),
            "must emit WaveActiveBallot for coarse wave-parallel bracketing"
        );
        assert!(
            sh.m.funcs
                .iter()
                .any(|f| f.name == "dx.op.waveGetLaneCount"),
            "must query waveGetLaneCount dynamically for Wave32+Wave64 portability"
        );

        let Some(val_path) = Validator::default_path() else {
            return;
        };
        let mut val = Validator::load(Some(&val_path)).expect("load dxil.dll");
        for (tag, is_nv, wave, heap, guards) in [
            ("NV_W32_1M", true, 32u32, 999_999u32, DG_ALL),
            ("AMD_W64_2M", false, 64u32, 2_097_151u32, DG_CROSS_VENDOR),
        ] {
            set_host_nvidia(is_nv);
            set_host_max_wave(wave);
            set_view_heap_limit(heap);
            let mut dxil = with_tuning_opt(TUNING_HAIR_SEARCH, || {
                with_driver_guards(guards, || {
                    with_corrections_opt(FIX_ALL, || build_linear_hair_search_shader().finish())
                })
            });
            val.validate(&mut dxil)
                .unwrap_or_else(|e| panic!("{tag} hair_search DXIL failed: {e:?}"));
        }
    }
}
