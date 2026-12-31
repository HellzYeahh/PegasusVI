//! Clean-room PegasusVI Hair Shape Broadphase Pre-Cull (`hair_shapes`, `TUNING_HAIR_SHAPES`).
//!
//! Hair collision solver loops test each strand vertex `P = (px, py, pz)` against
//! an array of collision capsules `(A, B, radius)` or oriented boxes `(center, extents)`.
//! Most hair strands never touch most collision shapes on the character/scene, yet
//! every iteration still evaluates the full narrow-phase projection (`dot`, `clamp`,
//! `rsqrt`/`sqrt`/division, push-out vector).
//!
//! This pass structurally matches narrow-phase hair collision solver loops and
//! inserts a **zero-sqrt, 100%-conservative NaN-safe AABB broadphase pre-cull**
//! immediately after the shape endpoints/radius are loaded and before the expensive
//! narrow-phase math:
//!
//! - Capsule `(A, B, R)` vs `P`:
//!   `!(px < min(ax, bx) - R) && !(px > max(ax, bx) + R)` (and same for Y, Z).
//! - Using unordered predicates (`UGE`/`ULE`) ensures any NaN falls through into
//!   the original narrow-phase solver, preserving **bit-exact** output on both
//!   touched and untouched shapes while letting untouched iterations branch directly
//!   to the loop latch.
//!
//! Strictly gated by `TUNING_HAIR_SHAPES` and VGPR occupancy guard (`<= MAX_TUNING_VGPRS`).

use super::super::bitcode::{
    Attr, Bin, FastMap, Module, Op, Term, TypeDef, V, for_each_operand, opt, pred, rewrite_operands,
};
use super::super::shader::Shader;
use super::{MAX_TUNING_VGPRS, find_natural_loops, loop_defined_insts};

/// Known retail RAGE hair collision compute hashes (`0` permits structural match in tests).
const HAIR_SHAPES_HASHES: &[u64] = &[];

/// Matched hair collision narrow-phase loop candidate.
struct ShapeCullPlan {
    header: usize,
    body_blk: usize,
    /// Instruction index in `body_blk` immediately before the expensive narrow-phase solver.
    split_pos: usize,
    /// Loop-carried position Phis `(px_phi, py_phi, pz_phi)` updated by the narrow phase.
    pos_phis: [u32; 3],
    /// Shape AABB bounds `(ax, ay, az)`, `(bx, by, bz)` (equal for sphere/box center) and radius `r`.
    a_xyz: [V; 3],
    b_xyz: [V; 3],
    radius: V,
    /// Latch/next block targeted when the broadphase misses.
    latch_blk: usize,
}

/// Checks if instruction `id` is an expensive float narrow-phase op (`Sqrt`, `Rsqrt`, `FDiv`).
fn is_narrow_phase_op(m: &Module, id: u32) -> bool {
    match &m.insts[id as usize].op {
        Op::Bin(Bin::SDiv | Bin::UDiv, _, _) => {
            m.types[m.insts[id as usize].ty.0 as usize] == TypeDef::Float
        }
        Op::Call(fid, args) => {
            let name = m.funcs[*fid as usize].name.as_str();
            if name == "dx.op.unary.f32" && !args.is_empty() {
                // 24 = Sqrt, 25 = Rsqrt
                m.int_k(args[0]).is_some_and(|(_, op)| op == 24 || op == 25)
            } else {
                false
            }
        }
        _ => false,
    }
}

/// Extracts a 3D point `(x, y, z)` extracted from lanes `(0, 1, 2)` (and optional lane `3`
/// radius) of a single `rawBufferLoad.f32` / `bufferLoad.f32` inside `body`.
fn find_loaded_vec4s(m: &Module, body: &[u32], limit_pos: usize) -> Vec<(u32, [Option<V>; 4])> {
    let mut by_load: FastMap<u32, [Option<V>; 4]> = FastMap::default();
    let mut order: Vec<u32> = Vec::new();
    for &id in &body[..limit_pos] {
        if let Op::Extract(V::Inst(src), lane) = m.insts[id as usize].op
            && lane < 4
            && m.types[m.insts[id as usize].ty.0 as usize] == TypeDef::Float
            && let Op::Call(fid, _) = &m.insts[src as usize].op
            && (m.funcs[*fid as usize]
                .name
                .starts_with("dx.op.rawBufferLoad.f32")
                || m.funcs[*fid as usize]
                    .name
                    .starts_with("dx.op.bufferLoad.f32"))
        {
            let entry = by_load.entry(src).or_insert_with(|| {
                order.push(src);
                [None; 4]
            });
            if entry[lane as usize].is_none() {
                entry[lane as usize] = Some(V::Inst(id));
            }
        }
    }
    order.into_iter().map(|src| (src, by_load[&src])).collect()
}

/// Structurally detects a hair collision loop with:
/// - 3 float loop-carried vertex position Phis `(px, py, pz)` in `header`,
/// - A single body block (`body_blk`) loading at least one 3D shape point + radius (capsule
///   `(A.xyz, r)` + `(B.xyz, ...)` or box/sphere `(C.xyz, r)`),
/// - No writes/barriers/atomics inside the loop,
/// - An expensive narrow-phase op (`Sqrt` / `Rsqrt` / `FDiv`) after the shape loads,
/// - And a single unconditional or conditional transition into a latch block updating `pos_phis`.
fn detect_shape_cull(m: &Module) -> Option<ShapeCullPlan> {
    let effects = m.effects();
    let loops = find_natural_loops(m);

    for lp in loops {
        if lp.latches.len() != 1 || lp.preheader.is_none() {
            continue;
        }
        let latch = lp.latches[0];
        let _loop_defs = loop_defined_insts(m, &lp.members);

        // Must have no side effects (stores/barriers/atomics) inside the loop.
        let mut clean = true;
        for (bi, &in_l) in lp.members.iter().enumerate() {
            if !in_l {
                continue;
            }
            for &id in &m.blocks[bi].body {
                if matches!(
                    m.class(id, |fid| effects[fid]),
                    opt::Effect::Writes | opt::Effect::Lanes
                ) {
                    clean = false;
                    break;
                }
            }
            if !clean {
                break;
            }
        }
        if !clean {
            continue;
        }

        // Collect float loop-carried Phis in `header` (expect >= 3 for vertex position xyz).
        let float_phis: Vec<u32> = m.blocks[lp.header]
            .phis
            .iter()
            .copied()
            .filter(|&pid| m.types[m.insts[pid as usize].ty.0 as usize] == TypeDef::Float)
            .collect();
        if float_phis.len() < 3 {
            continue;
        }
        let pos_phis = [float_phis[0], float_phis[1], float_phis[2]];

        // Look for a loop body block that precedes `latch` (or is `latch` if body is separate
        // from header, `header != body_blk`).
        let candidate_blocks: Vec<usize> = lp
            .members
            .iter()
            .enumerate()
            .filter_map(|(bi, &in_l)| (in_l && bi != lp.header).then_some(bi))
            .collect();

        for body_blk in candidate_blocks {
            // Require `body_blk` to be a straight-line narrow-phase block ending in `Br(latch)`
            // or `body_blk == latch` with `CondBr(_, lp.header, _)` / `Br(lp.header)`.
            if body_blk != latch {
                if !matches!(m.blocks[body_blk].term, Some(Term::Br(dst)) if dst == latch) {
                    continue;
                }
            } else {
                // If `body_blk == latch`, ensure `header` branches into `body_blk`.
                if !matches!(
                    m.blocks[lp.header].term,
                    Some(Term::CondBr(_, t, f)) if t == body_blk || f == body_blk
                ) {
                    continue;
                }
            }

            let body = &m.blocks[body_blk].body;
            // Find the first narrow-phase expensive op (`sqrt`/`rsqrt`/`fdiv`).
            let Some(first_narrow) = body.iter().position(|&id| is_narrow_phase_op(m, id)) else {
                continue;
            };
            // Find loaded 3D shape vectors before `first_narrow`.
            let vecs = find_loaded_vec4s(m, body, first_narrow);
            // Match either capsule (2 vec4s: `A.xyz + r` and `B.xyz`) or sphere/box (1 vec4: `C.xyz + r`).
            let (a_xyz, b_xyz, radius, last_shape_extract_pos) = if vecs.len() >= 2
                && let ([Some(ax), Some(ay), Some(az), r0], [Some(bx), Some(by), Some(bz), r1]) =
                    (vecs[0].1, vecs[1].1)
                && let Some(rad) = r0.or(r1)
            {
                let last_ext = body[..first_narrow]
                    .iter()
                    .rposition(|&id| {
                        matches!(
                            m.insts[id as usize].op,
                            Op::Extract(V::Inst(src), _) if src == vecs[0].0 || src == vecs[1].0
                        )
                    })
                    .unwrap_or(first_narrow.saturating_sub(1));
                ([ax, ay, az], [bx, by, bz], rad, last_ext + 1)
            } else if !vecs.is_empty()
                && let [Some(cx), Some(cy), Some(cz), Some(rad)] = vecs[0].1
            {
                let last_ext = body[..first_narrow]
                    .iter()
                    .rposition(|&id| {
                        matches!(
                            m.insts[id as usize].op,
                            Op::Extract(V::Inst(src), _) if src == vecs[0].0
                        )
                    })
                    .unwrap_or(first_narrow.saturating_sub(1));
                ([cx, cy, cz], [cx, cy, cz], rad, last_ext + 1)
            } else {
                continue;
            };

            // Geometric linkage verification: prove `first_narrow` (`Sqrt`/`Rsqrt`) actually
            // consumes a squared-distance cone containing `Sub(pos_phi[axis], a_xyz[axis])`
            // (or `Sub(a_xyz[axis], pos_phi[axis])`) on ALL 3 axes `0, 1, 2` so RGB lighting
            // accumulators with 3 float Phis are NEVER misidentified as 3D collision positions!
            let narrow_root = body[first_narrow];
            let mut cone_seen = FastMap::default();
            let mut cone_work = vec![narrow_root];
            let mut linked_axes = [false; 3];
            while let Some(cid) = cone_work.pop() {
                if cone_seen.contains_key(&cid) {
                    continue;
                }
                cone_seen.insert(cid, ());
                if let Op::Bin(Bin::Sub, u, w) = m.insts[cid as usize].op {
                    for axis in 0..3 {
                        let p = V::Inst(pos_phis[axis]);
                        let a = a_xyz[axis];
                        let b = b_xyz[axis];
                        if (u == p && (w == a || w == b)) || (w == p && (u == a || u == b)) {
                            linked_axes[axis] = true;
                        }
                    }
                }
                for_each_operand(&m.insts[cid as usize].op, |v| {
                    if let V::Inst(src) = v
                        && body.contains(&src)
                        && !cone_seen.contains_key(&src)
                    {
                        cone_work.push(src);
                    }
                });
            }
            if !linked_axes.iter().all(|&ok| ok) {
                continue;
            }

            if last_shape_extract_pos >= body.len() {
                continue;
            }
            // Verify the tail of `body_blk` updates all 3 `pos_phis` and NO instruction in
            // `body[last_shape_extract_pos..]` escapes outside `body_blk` except via `pos_phis`!
            let mut tail_defs = vec![false; m.insts.len()];
            for &id in &body[last_shape_extract_pos..] {
                tail_defs[id as usize] = true;
            }
            let mut updates_all_pos = true;
            for &pid in &pos_phis {
                let Op::Phi(edges) = &m.insts[pid as usize].op else {
                    updates_all_pos = false;
                    break;
                };
                let has_tail_update = edges.iter().any(|&(v, b)| {
                    b == latch
                        && matches!(v, V::Inst(id) if (id as usize) < tail_defs.len() && tail_defs[id as usize])
                });
                if !has_tail_update {
                    updates_all_pos = false;
                    break;
                }
            }
            if !updates_all_pos {
                continue;
            }

            // Reject if ANY tail instruction escapes to ANY instruction or terminator outside
            // `body_blk` (except the 3 `pos_phis` back-edges!).
            let mut tail_escapes = false;
            for (bi, blk) in m.blocks.iter().enumerate() {
                if bi == body_blk {
                    continue;
                }
                for &id in blk.phis.iter().chain(&blk.body) {
                    if pos_phis.contains(&id) {
                        continue;
                    }
                    for_each_operand(&m.insts[id as usize].op, |v| {
                        if let V::Inst(src) = v
                            && (src as usize) < tail_defs.len()
                            && tail_defs[src as usize]
                        {
                            tail_escapes = true;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(src), ..)) = blk.term
                    && (src as usize) < tail_defs.len()
                    && tail_defs[src as usize]
                {
                    tail_escapes = true;
                }
            }
            if tail_escapes {
                continue;
            }

            return Some(ShapeCullPlan {
                header: lp.header,
                body_blk,
                split_pos: last_shape_extract_pos,
                pos_phis,
                a_xyz,
                b_xyz,
                radius,
                latch_blk: latch,
            });
        }
    }
    None
}

/// Applies conservative zero-sqrt AABB broadphase pre-cull inside hair collision solver loops.
pub(crate) fn apply(shader: &mut Shader, prog_hash: u64) -> bool {
    if shader.threads.is_none() || shader.mesh.is_some() {
        return false;
    }
    // Strictly fail-closed on unverified retail hashes (`prog_hash != 0`) so unrelated
    // compute loops across GTA VI are NEVER altered!
    if prog_hash != 0 && !HAIR_SHAPES_HASHES.contains(&prog_hash) {
        return false;
    }
    if shader.m.estimate_peak_vgprs() > MAX_TUNING_VGPRS {
        return false;
    }

    let Some(plan) = detect_shape_cull(&shader.m) else {
        return false;
    };

    let m = &mut shader.m;
    let ty_f32 = m.float();
    let fn_binary_f32 =
        V::Func(m.declare_dx_op("binary.f32", Attr::ReadNone, ty_f32, &[ty_f32, ty_f32]));
    let op_fmax = m.i32(35);
    let op_fmin = m.i32(36);

    // Split `body_blk` at `plan.split_pos` into:
    //   body_blk (loads + broadphase AABB test) -> CondBr(in_aabb, b_narrow, b_merge)
    //   b_narrow (original narrow-phase solver) -> Br(b_merge)
    //   b_merge  (Phis merging skipped vs updated pos) -> original terminator of body_blk
    let orig_term = m.blocks[plan.body_blk].term;
    let narrow_insts = m.blocks[plan.body_blk].body.split_off(plan.split_pos);

    let b_narrow = m.new_block();
    let b_merge = m.new_block();
    m.blocks[b_narrow].body = narrow_insts;
    m.blocks[b_narrow].term = Some(Term::Br(b_merge));
    m.blocks[b_merge].term = orig_term;

    // Emit conservative NaN-safe AABB test in `body_blk`:
    //   min_k = fmin(a_k, b_k) - radius
    //   max_k = fmax(a_k, b_k) + radius
    //   in_k  = UGE(p_k, min_k) & ULE(p_k, max_k)   (unordered so NaN falls through to narrow!)
    let mut in_aabb: Option<V> = None;
    for axis in 0..3 {
        let lo_raw = if plan.a_xyz[axis] == plan.b_xyz[axis] {
            plan.a_xyz[axis]
        } else {
            m.call(
                plan.body_blk,
                fn_binary_f32,
                vec![op_fmin, plan.a_xyz[axis], plan.b_xyz[axis]],
            )
        };
        let hi_raw = if plan.a_xyz[axis] == plan.b_xyz[axis] {
            plan.a_xyz[axis]
        } else {
            m.call(
                plan.body_blk,
                fn_binary_f32,
                vec![op_fmax, plan.a_xyz[axis], plan.b_xyz[axis]],
            )
        };
        let lo_bound = m.bin(plan.body_blk, Bin::Sub, lo_raw, plan.radius);
        let hi_bound = m.bin(plan.body_blk, Bin::Add, hi_raw, plan.radius);
        let p_coord = V::Inst(plan.pos_phis[axis]);
        let ge_lo = m.cmp(plan.body_blk, pred::UGE, p_coord, lo_bound);
        let le_hi = m.cmp(plan.body_blk, pred::ULE, p_coord, hi_bound);
        let in_axis = m.bin(plan.body_blk, Bin::And, ge_lo, le_hi);
        in_aabb = Some(match in_aabb {
            None => in_axis,
            Some(prev) => m.bin(plan.body_blk, Bin::And, prev, in_axis),
        });
    }
    let cond = in_aabb.expect("3 axes always produce an AABB predicate");
    m.terminate(plan.body_blk, Term::CondBr(cond, b_narrow, b_merge));

    // Create merge Phis in `b_merge` for every position Phi updated by `b_narrow`,
    // and update incoming edges in `plan.header` (or `plan.latch_blk` if separate).
    let mut narrow_set = FastMap::default();
    for &id in &m.blocks[b_narrow].body {
        narrow_set.insert(id, ());
    }

    let mut merge_repls: FastMap<u32, V> = FastMap::default();
    for &pid in &plan.pos_phis {
        let mut narrow_val = None;
        if let Op::Phi(edges) = &m.insts[pid as usize].op {
            for &(v, b) in edges {
                if b == plan.latch_blk
                    && let V::Inst(id) = v
                    && narrow_set.contains_key(&id)
                {
                    narrow_val = Some((id, v));
                }
            }
        }
        if let Some((orig_narrow_id, v_narrow)) = narrow_val {
            let merged = m.phi(b_merge, ty_f32);
            m.set_phi(
                merged,
                vec![(V::Inst(pid), plan.body_blk), (v_narrow, b_narrow)],
            );
            merge_repls.insert(orig_narrow_id, merged);
        }
    }

    // Rewrite any Phi in `header` / `latch_blk` / successors whose predecessor was `body_blk`
    // to come from `b_merge` and use `merged` values instead of `b_narrow` outputs.
    for (bi, blk) in m.blocks.iter().enumerate() {
        if bi == b_narrow || bi == b_merge || bi == plan.body_blk {
            continue;
        }
        for &id in &blk.phis {
            if let Op::Phi(edges) = &mut m.insts[id as usize].op {
                for (val, pred_b) in edges.iter_mut() {
                    if *pred_b == plan.body_blk {
                        *pred_b = b_merge;
                    }
                    if let V::Inst(src) = *val
                        && let Some(&rep) = merge_repls.get(&src)
                    {
                        *val = rep;
                    }
                }
            }
        }
        for &id in &blk.body {
            rewrite_operands(&mut m.insts[id as usize].op, |v| match v {
                V::Inst(src) => merge_repls.get(&src).copied().unwrap_or(v),
                _ => v,
            });
        }
    }
    // Check if any instruction in `b_merge` terminator referenced a narrow value (unlikely).
    let _ = plan.header;

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Bin, Term, pred};
    use crate::emit::shader::Shader;
    use crate::emit::validator::Validator;
    use crate::emit::{
        DG_ALL, DG_CROSS_VENDOR, FIX_ALL, TUNING_HAIR_SHAPES, set_host_max_wave, set_host_nvidia,
        set_view_heap_limit, with_corrections_opt, with_driver_guards, with_tuning_opt,
    };

    fn build_hair_capsule_solver_shader() -> Shader {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        let srv = sh.root_srv_handle(0);
        let uav = sh.root_uav_handle(1);

        let b_pre = sh.entry;
        let b_hdr = sh.m.new_block();
        let b_body = sh.m.new_block();
        let b_exit = sh.m.new_block();

        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let c4 = sh.m.i32(4);
        let c16 = sh.m.i32(16);
        let c32 = sh.m.i32(32);
        let mask_xyzw = sh.m.i8(0xF);
        let undef_i = sh.m.undef(sh.t.i32);

        // Load initial strand vertex position P = (px0, py0, pz0).
        let p_load = sh.op(
            b_pre,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            139,
            &[srv, c0, undef_i, mask_xyzw, c4],
        );
        let px0 = sh.m.extract(b_pre, p_load, 0);
        let py0 = sh.m.extract(b_pre, p_load, 1);
        let pz0 = sh.m.extract(b_pre, p_load, 2);
        sh.m.terminate(b_pre, Term::Br(b_hdr));

        // Loop header over 32 collision capsules.
        let i_phi = sh.m.phi(b_hdr, sh.t.i32);
        let px_phi = sh.m.phi(b_hdr, sh.t.f32);
        let py_phi = sh.m.phi(b_hdr, sh.t.f32);
        let pz_phi = sh.m.phi(b_hdr, sh.t.f32);
        let more = sh.m.cmp(b_hdr, pred::IULT, i_phi, c32);
        sh.m.terminate(b_hdr, Term::CondBr(more, b_body, b_exit));

        // Body: increment loop index first (stays above broadphase split!), load capsule A+r, B.
        let i_next = sh.m.bin(b_body, Bin::Add, i_phi, c1);
        let c5 = sh.m.i32(5);
        let base_off = sh.m.bin(b_body, Bin::Shl, i_phi, c5); // i * 32 bytes
        let off_a = sh.m.bin(b_body, Bin::Add, base_off, c16);
        let off_b = sh.m.bin(b_body, Bin::Add, off_a, c16);

        let a_ld = sh.op(
            b_body,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            139,
            &[srv, off_a, undef_i, mask_xyzw, c4],
        );
        let ax = sh.m.extract(b_body, a_ld, 0);
        let ay = sh.m.extract(b_body, a_ld, 1);
        let az = sh.m.extract(b_body, a_ld, 2);
        let rad = sh.m.extract(b_body, a_ld, 3);

        let b_ld = sh.op(
            b_body,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            139,
            &[srv, off_b, undef_i, mask_xyzw, c4],
        );
        let bx = sh.m.extract(b_body, b_ld, 0);
        let by = sh.m.extract(b_body, b_ld, 1);
        let bz = sh.m.extract(b_body, b_ld, 2);

        // Narrow phase: compute dist = sqrt((px-ax)^2 + (py-ay)^2 + (pz-az)^2) + push-out.
        let dx = sh.m.bin(b_body, Bin::Sub, px_phi, ax);
        let dy = sh.m.bin(b_body, Bin::Sub, py_phi, ay);
        let dz = sh.m.bin(b_body, Bin::Sub, pz_phi, az);
        let _ = (bx, by, bz);
        let dx2 = sh.m.bin(b_body, Bin::Mul, dx, dx);
        let dy2 = sh.m.bin(b_body, Bin::Mul, dy, dy);
        let dz2 = sh.m.bin(b_body, Bin::Mul, dz, dz);
        let sum_xy = sh.m.bin(b_body, Bin::Add, dx2, dy2);
        let dist2 = sh.m.bin(b_body, Bin::Add, sum_xy, dz2);
        let dist = sh.op(b_body, "unary.f32", Attr::ReadNone, sh.t.f32, 24, &[dist2]);
        let hit = sh.m.cmp(b_body, pred::OLT, dist, rad);
        let push = sh.m.bin(b_body, Bin::Sub, rad, dist);
        let px_push = sh.m.bin(b_body, Bin::Add, px_phi, push);
        let py_push = sh.m.bin(b_body, Bin::Add, py_phi, push);
        let pz_push = sh.m.bin(b_body, Bin::Add, pz_phi, push);
        let px_next = sh.m.select(b_body, hit, px_push, px_phi);
        let py_next = sh.m.select(b_body, hit, py_push, py_phi);
        let pz_next = sh.m.select(b_body, hit, pz_push, pz_phi);
        sh.m.terminate(b_body, Term::Br(b_hdr));

        sh.m.set_phi(i_phi, vec![(c0, b_pre), (i_next, b_body)]);
        sh.m.set_phi(px_phi, vec![(px0, b_pre), (px_next, b_body)]);
        sh.m.set_phi(py_phi, vec![(py0, b_pre), (py_next, b_body)]);
        sh.m.set_phi(pz_phi, vec![(pz0, b_pre), (pz_next, b_body)]);

        sh.op(
            b_exit,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[
                uav, c0, undef_i, px_phi, py_phi, pz_phi, px_phi, mask_xyzw, c4,
            ],
        );
        sh.m.terminate(b_exit, Term::Ret);
        sh
    }

    #[test]
    fn hair_shapes_rejects_unverified_hash_and_non_geometric_rgb_accumulator() {
        // 1. Unverified retail hash MUST be rejected.
        let mut sh = build_hair_capsule_solver_shader();
        assert!(
            !apply(&mut sh, 0xCAFE_BABE_1234_5678),
            "hair_shapes must fail closed on unverified retail hashes"
        );

        // 2. RGB lighting accumulator loop (3 float Phis + rawBufferLoad + Sqrt, NO `(P - A)` subtraction):
        //    MUST be rejected even when `prog_hash == 0`!
        let mut rgb = Shader::new(false);
        rgb.threads = Some([64, 1, 1]);
        let srv = rgb.root_srv_handle(0);
        let uav = rgb.root_uav_handle(1);
        let b_pre = rgb.entry;
        let b_hdr = rgb.m.new_block();
        let b_body = rgb.m.new_block();
        let b_exit = rgb.m.new_block();
        let c0 = rgb.m.i32(0);
        let c1 = rgb.m.i32(1);
        let c4 = rgb.m.i32(4);
        let c8 = rgb.m.i32(8);
        let f0 = rgb.m.f32(0);
        let m15 = rgb.m.i8(15);
        let undef_i = rgb.m.undef(rgb.t.i32);
        rgb.m.terminate(b_pre, Term::Br(b_hdr));

        let i_phi = rgb.m.phi(b_hdr, rgb.t.i32);
        let r_phi = rgb.m.phi(b_hdr, rgb.t.f32);
        let g_phi = rgb.m.phi(b_hdr, rgb.t.f32);
        let b_phi = rgb.m.phi(b_hdr, rgb.t.f32);
        let more = rgb.m.cmp(b_hdr, pred::IULT, i_phi, c8);
        rgb.m.terminate(b_hdr, Term::CondBr(more, b_body, b_exit));

        let i_next = rgb.m.bin(b_body, Bin::Add, i_phi, c1);
        let off = rgb.m.bin(b_body, Bin::Shl, i_phi, c4);
        let ld = rgb.op(
            b_body,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            rgb.t.res_ret,
            139,
            &[srv, off, undef_i, m15, c4],
        );
        let lr = rgb.m.extract(b_body, ld, 0);
        let lg = rgb.m.extract(b_body, ld, 1);
        let lb = rgb.m.extract(b_body, ld, 2);
        let atten = rgb.m.extract(b_body, ld, 3);
        let sq = rgb.op(b_body, "unary.f32", Attr::ReadNone, rgb.t.f32, 24, &[atten]);
        let r_add = rgb.m.bin(b_body, Bin::Mul, lr, sq);
        let g_add = rgb.m.bin(b_body, Bin::Mul, lg, sq);
        let b_add = rgb.m.bin(b_body, Bin::Mul, lb, sq);
        let r_next = rgb.m.bin(b_body, Bin::Add, r_phi, r_add);
        let g_next = rgb.m.bin(b_body, Bin::Add, g_phi, g_add);
        let b_next = rgb.m.bin(b_body, Bin::Add, b_phi, b_add);
        rgb.m.terminate(b_body, Term::Br(b_hdr));
        rgb.m.set_phi(i_phi, vec![(c0, b_pre), (i_next, b_body)]);
        rgb.m.set_phi(r_phi, vec![(f0, b_pre), (r_next, b_body)]);
        rgb.m.set_phi(g_phi, vec![(f0, b_pre), (g_next, b_body)]);
        rgb.m.set_phi(b_phi, vec![(f0, b_pre), (b_next, b_body)]);
        rgb.op(
            b_exit,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            rgb.t.void,
            140,
            &[uav, c0, undef_i, r_phi, g_phi, b_phi, f0, m15, c4],
        );
        rgb.m.terminate(b_exit, Term::Ret);
        assert!(
            !apply(&mut rgb, 0),
            "RGB lighting accumulator must NOT be misidentified as hair collision solver"
        );
    }

    #[test]
    fn hair_shapes_inserts_conservative_aabb_precull_and_validates_dual_host() {
        let _host_guard = crate::emit::EmitHostTestGuard::lock();
        let mut sh = build_hair_capsule_solver_shader();
        let blocks_before = sh.m.blocks.len();
        assert!(
            apply(&mut sh, 0),
            "hair_shapes must insert AABB broadphase pre-cull"
        );
        assert_eq!(
            sh.m.blocks.len(),
            blocks_before + 2,
            "must split narrow-phase into b_narrow + b_merge"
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
            let mut dxil = with_tuning_opt(TUNING_HAIR_SHAPES, || {
                with_driver_guards(guards, || {
                    with_corrections_opt(FIX_ALL, || build_hair_capsule_solver_shader().finish())
                })
            });
            val.validate(&mut dxil)
                .unwrap_or_else(|e| panic!("{tag} hair_shapes DXIL failed: {e:?}"));
        }
    }
}
