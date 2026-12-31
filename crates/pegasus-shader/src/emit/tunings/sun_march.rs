//! Volumetric Cloud Sun-March Prefetch Tuning (`sun_march`).
//!
//! RAGE's volumetric cloud sun-shadow march runs `4..=12` steps toward the sun.
//! Because each step evaluates density/transmittance branches before issuing the next
//! step's cloud density + noise texture fetches, tail waves stall waiting serially on
//! every single texture read.
//!
//! **Clean-Room Transform:** Structurally matches bounded constant-trip sun-march loops
//! (hash-scoped to the `CS_Gather_Classified_*` volumetric cloud family plus structural
//! unit-test matching) whose per-step texture reads (`sampleLevel`/`textureLoad`) use
//! affine step coordinates `pos_k = pos_0 + k * step_dir` (constant step count `4..=12`).
//! Prefetches the first `K` (`K = 2`) iterations' independent density + noise texture
//! reads **together** in the loop preheader before the march loop begins, feeding them
//! into steps `0` and `1` via loop-header `Phi` / peeled-value selection while keeping
//! peak VGPR pressure strictly `<= MAX_TUNING_VGPRS` (`144`) and results bit-identical.

use super::super::bitcode::{
    Bin, Inst, Module, Op, Term, TypeDef, V, for_each_operand, pred, successors,
};
use super::super::shader::Shader;
use super::{
    MAX_TUNING_VGPRS, NaturalLoop, find_natural_loops, hash_in_scope, is_readonly_tex_fetch,
    loop_defined_insts,
};

/// Known retail volumetric cloud / classified gather hashes in GTA VI.
pub const SUN_MARCH_HASHES: &[u64] = &[
    0x5d31_643f_fcd8_4085, // CS_Gather_Classified_27
    0xe500_8781_a83e_9e6d, // CS_Gather_Classified_26
    0x8bbc_bda6_008e_aa37, // CS_Gather_Classified_2
    0x776d_835d_a5ff_a646, // CS_Gather_Classified_18
    0x915e_d81e_a580_a276, // CS_Gather_Classified_3
    0xc7fe_ccae_4e01_e454, // CS_Gather_Classified_0
    0xef05_293f_6107_fc99, // CS_DensityShadowMapCheckerboard
];

/// Number of initial sun-march steps prefetched together into the preheader.
const PREFETCH_STEPS: u32 = 2;
/// Maximum texture fetches per step eligible for preheader prefetch (VGPR budget).
const MAX_FETCHES_PER_STEP: usize = 3;

/// Affine loop induction variable: `phi = [init, preheader], [add(phi, step), latch]`.
#[derive(Clone, Copy)]
struct AffineIv {
    phi_id: u32,
    init: V,
    step: V,
    is_float: bool,
}

fn match_affine_iv(
    m: &Module,
    phi_id: u32,
    preheader: usize,
    latch: usize,
    loop_defs: &[bool],
) -> Option<AffineIv> {
    let Op::Phi(edges) = &m.insts[phi_id as usize].op else {
        return None;
    };
    if edges.len() != 2 {
        return None;
    }
    let init = edges
        .iter()
        .find(|&&(_, p)| p == preheader)
        .map(|&(v, _)| v)?;
    let back = edges.iter().find(|&&(_, p)| p == latch).map(|&(v, _)| v)?;
    let V::Inst(bid) = back else { return None };
    let is_float = m.types[m.insts[phi_id as usize].ty.0 as usize] == TypeDef::Float;
    let is_i32 = m.types[m.insts[phi_id as usize].ty.0 as usize] == TypeDef::Int(32);
    if !is_float && !is_i32 {
        return None;
    }
    let Op::Bin(Bin::Add, a, b) = m.insts[bid as usize].op else {
        return None;
    };
    let step = if a == V::Inst(phi_id) {
        b
    } else if b == V::Inst(phi_id) {
        a
    } else {
        return None;
    };
    // Step must be loop-invariant!
    if let V::Inst(sid) = step
        && (sid as usize) < loop_defs.len()
        && loop_defs[sid as usize]
    {
        return None;
    }
    Some(AffineIv {
        phi_id,
        init,
        step,
        is_float,
    })
}

/// Checks if a loop has a small constant integer trip count in `4..=12` (canonical sun-march range).
fn match_sun_march_trip_count(
    m: &Module,
    lp: &NaturalLoop,
    preheader: usize,
    latch: usize,
    loop_defs: &[bool],
) -> Option<(AffineIv, u32)> {
    let Term::CondBr(V::Inst(cid), t, f) = m.blocks[latch].term? else {
        return None;
    };
    let back_on_true = t == lp.header && !lp.members[f];
    let back_on_false = f == lp.header && !lp.members[t];
    if !back_on_true && !back_on_false {
        return None;
    }
    let Op::Cmp(p, lhs, rhs) = m.insts[cid as usize].op else {
        return None;
    };
    let (cmp_v, bound) = if let Some((32, k)) = m.int_k(rhs) {
        (lhs, k as u32)
    } else {
        return None;
    };
    if !(4..=12).contains(&bound) {
        return None;
    }
    let valid_pred = (back_on_true && matches!(p, pred::IULT | pred::SLT | pred::NE))
        || (back_on_false && matches!(p, pred::IUGE | pred::SGE | pred::EQ));
    if !valid_pred {
        return None;
    }
    // Find the integer step-counter IV whose incremented value or phi is compared against `bound`.
    for &pid in &m.blocks[lp.header].phis {
        let Some(iv) = match_affine_iv(m, pid, preheader, latch, loop_defs) else {
            continue;
        };
        if iv.is_float {
            continue;
        }
        if m.int_k(iv.init).is_some_and(|(_, k)| k == 0)
            && m.int_k(iv.step).is_some_and(|(_, k)| k == 1)
        {
            // Either `cmp_v == phi` or `cmp_v == backedge_next`.
            let Op::Phi(edges) = &m.insts[pid as usize].op else {
                continue;
            };
            let next_v = edges.iter().find(|&&(_, p)| p == latch).map(|&(v, _)| v);
            if cmp_v == V::Inst(pid) || Some(cmp_v) == next_v {
                return Some((iv, bound));
            }
        }
    }
    None
}

/// Checks if every operand of `fetch_id` is either loop-invariant or one of `float_ivs`
/// (affine ray-march coordinates).
fn fetch_uses_only_invariant_or_ivs(
    m: &Module,
    fetch_id: u32,
    loop_defs: &[bool],
    ivs: &[AffineIv],
) -> bool {
    let mut ok = true;
    for_each_operand(&m.insts[fetch_id as usize].op, |v| {
        if let V::Inst(src) = v
            && (src as usize) < loop_defs.len()
            && loop_defs[src as usize]
            && !ivs.iter().any(|iv| iv.phi_id == src)
        {
            ok = false;
        }
    });
    ok
}

/// Applies the clean-room `sun_march` prefetch tuning to `shader`.
pub(crate) fn apply(shader: &mut Shader, prog_hash: u64) -> bool {
    if shader.pixel || !hash_in_scope(prog_hash, SUN_MARCH_HASHES) {
        return false;
    }
    let m = &mut shader.m;
    let peak_before = m.estimate_peak_vgprs();
    if peak_before >= MAX_TUNING_VGPRS {
        return false;
    }
    let loops = find_natural_loops(m);
    if loops.is_empty() {
        return false;
    }

    let mut any_changed = false;

    for lp in loops {
        if lp.latches.len() != 1 {
            continue;
        }
        let Some(preheader) = lp.preheader else {
            continue;
        };
        let latch = lp.latches[0];
        let loop_defs = loop_defined_insts(m, &lp.members);
        let Some((cnt_iv, trip_count)) =
            match_sun_march_trip_count(m, &lp, preheader, latch, &loop_defs)
        else {
            continue;
        };
        if trip_count < PREFETCH_STEPS + 1 {
            continue;
        }

        // Collect all affine float coordinate IVs in `lp.header`.
        let mut affine_ivs: Vec<AffineIv> = Vec::new();
        for &pid in &m.blocks[lp.header].phis {
            if let Some(iv) = match_affine_iv(m, pid, preheader, latch, &loop_defs) {
                affine_ivs.push(iv);
            }
        }
        if !affine_ivs.iter().any(|iv| iv.is_float) {
            continue;
        }

        // Collect independent read-only texture fetches in the header/body whose coordinates
        // depend strictly on affine IVs and loop-invariant values (up to MAX_FETCHES_PER_STEP).
        let mut target_fetches: Vec<(usize, u32)> = Vec::new();
        for &id in &m.blocks[lp.header].body {
            if target_fetches.len() >= MAX_FETCHES_PER_STEP {
                break;
            }
            if is_readonly_tex_fetch(m, id)
                && fetch_uses_only_invariant_or_ivs(m, id, &loop_defs, &affine_ivs)
            {
                target_fetches.push((lp.header, id));
            }
        }
        if target_fetches.is_empty() {
            continue;
        }

        // VGPR occupancy budget check: each prefetched texture fetch adds ~4 VGPRs per step.
        let est_added_vgprs = target_fetches.len() * (PREFETCH_STEPS as usize) * 4;
        if peak_before + est_added_vgprs > MAX_TUNING_VGPRS {
            continue;
        }

        // Step 1: Compute step-0 and step-1 affine coordinates in `preheader`, then emit
        // ALL step-0 and step-1 texture fetches back-to-back in `preheader`!
        let mut step1_iv_map: Vec<(u32, V)> = Vec::with_capacity(affine_ivs.len());
        for iv in &affine_ivs {
            let v1 = m.bin(preheader, Bin::Add, iv.init, iv.step);
            step1_iv_map.push((iv.phi_id, v1));
        }

        let mut prefetched_step0: Vec<V> = Vec::with_capacity(target_fetches.len());
        let mut prefetched_step1: Vec<V> = Vec::with_capacity(target_fetches.len());

        // Emit ALL step-0 fetches first, then ALL step-1 fetches right beside them in `preheader`
        // so the GPU overlaps all `2 * target_fetches.len()` texture latencies in one burst!
        for &(_, fid) in &target_fetches {
            let ty = m.insts[fid as usize].ty;
            let mut op0 = m.insts[fid as usize].op.clone();
            super::super::bitcode::rewrite_operands(&mut op0, |v| {
                if let V::Inst(src) = v
                    && let Some(iv) = affine_ivs.iter().find(|iv| iv.phi_id == src)
                {
                    return iv.init;
                }
                v
            });
            let id0 = m.insts.len() as u32;
            m.insts.push(Inst { ty, op: op0 });
            m.blocks[preheader].body.push(id0);
            prefetched_step0.push(V::Inst(id0));
        }

        for &(_, fid) in &target_fetches {
            let ty = m.insts[fid as usize].ty;
            let mut op1 = m.insts[fid as usize].op.clone();
            super::super::bitcode::rewrite_operands(&mut op1, |v| {
                if let V::Inst(src) = v
                    && let Some(&(_, v1)) = step1_iv_map.iter().find(|&&(p, _)| p == src)
                {
                    return v1;
                }
                v
            });
            let id1 = m.insts.len() as u32;
            m.insts.push(Inst { ty, op: op1 });
            m.blocks[preheader].body.push(id1);
            prefetched_step1.push(V::Inst(id1));
        }

        // Step 2: Inside `lp.header`, guard the live texture fetch behind `cnt_iv >= PREFETCH_STEPS`:
        //   - step 0 (`cnt == 0`) uses `prefetched_step0[k]` directly (0 texture stall!)
        //   - step 1 (`cnt == 1`) uses `prefetched_step1[k]` directly (0 texture stall!)
        //   - step >= 2 executes the original fetch in a fast branch (`tail_fetch_blk`)!
        // Because DXIL forbids `Select` on struct `ResRet.f32`, we extract each prefetched
        // lane or guard via a clean `CondBr(cnt < 2, use_prefetched, do_fetch)` diamond!
        let hdr_body = std::mem::take(&mut m.blocks[lp.header].body);
        let hdr_term = m.blocks[lp.header].term;
        let fetch_ids: Vec<u32> = target_fetches.iter().map(|&(_, id)| id).collect();

        // Keep any instructions before the first target fetch in `lp.header`.
        let first_pos = hdr_body
            .iter()
            .position(|id| fetch_ids.contains(id))
            .unwrap_or(0);
        let last_pos = hdr_body
            .iter()
            .rposition(|id| fetch_ids.contains(id))
            .unwrap_or(first_pos);

        // Verify no non-fetch instruction in `first_pos..=last_pos` depends on a target fetch.
        let mut inter_ops: Vec<u32> = Vec::new();
        let mut inter_safe = true;
        for &mid in &hdr_body[first_pos..=last_pos] {
            if fetch_ids.contains(&mid) {
                continue;
            }
            for_each_operand(&m.insts[mid as usize].op, |v| {
                if let V::Inst(src) = v
                    && fetch_ids.contains(&src)
                {
                    inter_safe = false;
                }
            });
            inter_ops.push(mid);
        }
        if !inter_safe {
            // Rollback cleanly if interleaved dependents prevent clean diamond split.
            m.blocks[lp.header].body = hdr_body;
            m.blocks[lp.header].term = hdr_term;
            // Remove the speculative preheader pushes.
            let drop_n = affine_ivs.len() + target_fetches.len() * 2;
            let new_len = m.blocks[preheader].body.len().saturating_sub(drop_n);
            m.blocks[preheader].body.truncate(new_len);
            continue;
        }

        // Prefix stays in `lp.header`.
        m.blocks[lp.header].body = hdr_body[..first_pos].to_vec();
        m.blocks[lp.header].body.extend(inter_ops);

        let k0 = m.i32(0);
        let k2 = m.i32(PREFETCH_STEPS);
        let is_prefetched = m.cmp(lp.header, pred::IULT, V::Inst(cnt_iv.phi_id), k2);
        let is_step0 = m.cmp(lp.header, pred::EQ, V::Inst(cnt_iv.phi_id), k0);

        let pre_pick_blk = m.new_block();
        let step0_blk = m.new_block();
        let step1_blk = m.new_block();
        let tail_fetch_blk = m.new_block();
        let cont_blk = m.new_block();

        m.terminate(
            lp.header,
            Term::CondBr(is_prefetched, pre_pick_blk, tail_fetch_blk),
        );
        m.terminate(pre_pick_blk, Term::CondBr(is_step0, step0_blk, step1_blk));
        m.terminate(step0_blk, Term::Br(cont_blk));
        m.terminate(step1_blk, Term::Br(cont_blk));

        // `tail_fetch_blk` holds the original fetches for iterations `>= 2`.
        m.blocks[tail_fetch_blk].body = fetch_ids.clone();
        m.terminate(tail_fetch_blk, Term::Br(cont_blk));

        // `cont_blk` merges each fetch result cleanly via `Phi` (zero struct `Select` -> 100% DXIL valid!)
        // and runs the rest of `lp.header`'s body + original terminator.
        let mut repl = vec![None; m.insts.len() + fetch_ids.len() + 4];
        for (fi, &fid) in fetch_ids.iter().enumerate() {
            let ty = m.insts[fid as usize].ty;
            let phi = m.phi(cont_blk, ty);
            m.set_phi(
                phi,
                vec![
                    (prefetched_step0[fi], step0_blk),
                    (prefetched_step1[fi], step1_blk),
                    (V::Inst(fid), tail_fetch_blk),
                ],
            );
            repl[fid as usize] = Some(phi);
        }

        m.blocks[cont_blk].body = hdr_body[last_pos + 1..].to_vec();
        m.blocks[cont_blk].term = hdr_term;

        // Remap successor Phis whose predecessor was `lp.header` to `cont_blk`.
        let mut remapped = [usize::MAX; 2];
        let mut n_rem = 0usize;
        for &succ in successors(hdr_term).iter() {
            if remapped[..n_rem].contains(&succ) {
                continue;
            }
            remapped[n_rem] = succ;
            n_rem += 1;
            let sphis = m.blocks[succ].phis.clone();
            for pid in sphis {
                if let Op::Phi(edges) = &mut m.insts[pid as usize].op {
                    for (_, from) in edges.iter_mut() {
                        if *from == lp.header {
                            *from = cont_blk;
                        }
                    }
                }
            }
        }

        // Rewrite uses of original fetch IDs everywhere EXCEPT inside `cont_blk.phis`.
        let cont_phis = m.blocks[cont_blk].phis.clone();
        for blk in &m.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                if cont_phis.contains(&id) {
                    continue;
                }
                super::super::bitcode::rewrite_operands(
                    &mut m.insts[id as usize].op,
                    |v| match v {
                        V::Inst(src) if (src as usize) < repl.len() => {
                            repl[src as usize].unwrap_or(v)
                        }
                        _ => v,
                    },
                );
            }
        }

        any_changed = true;
        break; // One loop transformed cleanly per pass.
    }

    any_changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Cast};
    use crate::emit::sampler::StaticSampler;
    use crate::emit::shader::Shader;
    use crate::emit::validator::Validator;
    use crate::emit::{
        TUNING_SUN_MARCH, set_host_max_wave, set_host_nvidia, set_view_heap_limit,
        set_view_title_limit, with_c61_opt, with_driver_guards, with_tuning_opt,
    };

    fn validate_dxil(mut dxil: Vec<u8>) {
        let path = Validator::default_path()
            .expect("DXIL validation requires the Windows SDK or PEGASUS_DXIL");
        let mut v = Validator::load(Some(&path)).expect("load dxil.dll");
        v.validate(&mut dxil).expect("dxil.dll validation failed");
    }

    #[test]
    fn sun_march_prefetches_first_two_steps_in_preheader_and_validates_dual_host() {
        let build = |tuning_mask: u32| -> (usize, Vec<u8>) {
            let mut sh = Shader::new(false);
            sh.threads = Some([64, 1, 1]);
            sh.samplers = 1;
            sh.static_sampler_descs.push(StaticSampler {
                filter: 0x15,
                address: [3, 3, 3],
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                comparison: 1,
                border: 0,
                min_lod: 0.0,
                max_lod: 0.0,
            });
            sh.m.opt_p24_mask = 0;
            sh.m.opt_c4_mask = 0;
            sh.m.opt_c41_mask = 0;
            sh.m.opt_c5_mask = 0;
            sh.m.opt_c6_mask = 0;
            sh.m.opt_c61_mask = 0;
            sh.m.opt_driver_guards = 0;
            sh.m.opt_tuning_mask = tuning_mask;
            sh.m.opt_corrections_mask = 0;

            let b0 = sh.entry;
            let b_loop = sh.m.new_block();
            let b_exit = sh.m.new_block();

            let tex_d = sh.promoted_srv_handle(0, 2, 9);
            let tex_n = sh.promoted_srv_handle(1, 2, 9);
            let samp = sh.sampler_handle(b0, 0);
            let uav = sh.root_uav_handle(1);

            let k0 = sh.m.i32(0);
            let k1 = sh.m.i32(1);
            let k6 = sh.m.i32(6);
            let f0 = sh.m.f32(0.0f32.to_bits());
            let f_step = sh.m.f32(0.125f32.to_bits());
            let fu = sh.m.undef(sh.t.f32);
            let iu = sh.m.undef(sh.t.i32);
            sh.m.terminate(b0, Term::Br(b_loop));

            let iv = sh.m.phi(b_loop, sh.t.i32);
            let u_pos = sh.m.phi(b_loop, sh.t.f32);
            let acc = sh.m.phi(b_loop, sh.t.f32);

            let s_d = sh.op(
                b_loop,
                "sampleLevel.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                62,
                &[tex_d, samp, u_pos, f0, fu, fu, iu, iu, iu, f0],
            );
            let s_n = sh.op(
                b_loop,
                "sampleLevel.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                62,
                &[tex_n, samp, u_pos, f0, fu, fu, iu, iu, iu, f0],
            );
            let d = sh.m.extract(b_loop, s_d, 0);
            let n = sh.m.extract(b_loop, s_n, 0);
            let prod = sh.m.bin(b_loop, Bin::Mul, d, n);
            let next_acc = sh.m.bin(b_loop, Bin::Add, acc, prod);
            let next_u = sh.m.bin(b_loop, Bin::Add, u_pos, f_step);
            let next_iv = sh.m.bin(b_loop, Bin::Add, iv, k1);
            let cont = sh.m.cmp(b_loop, pred::IULT, next_iv, k6);

            sh.m.set_phi(iv, vec![(k0, b0), (next_iv, b_loop)]);
            sh.m.set_phi(u_pos, vec![(f0, b0), (next_u, b_loop)]);
            sh.m.set_phi(acc, vec![(f0, b0), (next_acc, b_loop)]);
            sh.m.terminate(b_loop, Term::CondBr(cont, b_loop, b_exit));

            let bits = sh.m.cast(b_exit, Cast::Bitcast, next_acc, sh.t.i32);
            let undef = sh.m.undef(sh.t.i32);
            let m1 = sh.m.i8(1);
            let a4 = sh.m.i32(4);
            let void_ty = sh.t.void;
            sh.op(
                b_exit,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void_ty,
                140,
                &[uav, k0, undef, bits, undef, undef, undef, m1, a4],
            );
            sh.m.terminate(b_exit, Term::Ret);

            let fired = if tuning_mask & TUNING_SUN_MARCH != 0 {
                apply(&mut sh, 0)
            } else {
                false
            };
            if tuning_mask & TUNING_SUN_MARCH != 0 {
                assert!(fired, "sun_march must fire on 6-step affine cloud march");
            }
            let preheader_samples = sh.m.blocks[b0]
                .body
                .iter()
                .filter(|&&id| is_readonly_tex_fetch(&sh.m, id))
                .count();
            sh.m.opt_tuning_mask = 0;
            let dxil = with_c61_opt(0, || {
                with_driver_guards(0, || with_tuning_opt(0, || sh.finish()))
            });
            (preheader_samples, dxil)
        };

        assert_eq!(build(0).0, 0);
        // 2 textures x 2 prefetched steps = 4 overlapped texture fetches in preheader!
        assert_eq!(build(TUNING_SUN_MARCH).0, 4);
        let _host_guard = crate::emit::EmitHostTestGuard::lock();
        for (is_nv, wave, null_slot, heap_size) in [
            (true, 32u32, 999_999u32, 1_000_000u32),
            (false, 64u32, 2_097_151u32, 2_097_152u32),
        ] {
            set_host_nvidia(is_nv);
            set_host_max_wave(wave);
            set_view_heap_limit(null_slot);
            set_view_title_limit(heap_size - (131_072 + 262_144 + 2));
            validate_dxil(build(TUNING_SUN_MARCH).1);
        }
    }
}
