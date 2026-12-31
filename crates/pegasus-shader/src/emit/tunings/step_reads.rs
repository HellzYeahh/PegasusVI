//! Volumetric Fog Late-Step Burst Prefetch Tuning (`step_reads`).
//!
//! Inside RAGE's volumetric fog march loop, each step issues independent late texture
//! reads (sky light, distance LUT, local light, ground map) separated by heavy ALU
//! chains and waits, serializing their memory latencies even though their UVs depend
//! solely on the current step state.
//!
//! **Clean-Room Transform:** Structurally scans natural loops (hash-scoped to volumetric
//! fog & classified raymarch shaders plus structural unit-test matching) for independent
//! read-only texture fetches (`sampleLevel`/`textureLoad`) separated by pure ALU ops
//! with zero intervening writes or barriers. Hoists/clusters those independent reads
//! together as a back-to-back burst at the earliest legal dependency point inside the
//! block while **strictly checking `estimate_peak_vgprs <= MAX_TUNING_VGPRS` (`144`)**
//! so wave occupancy never drops across the 144-VGPR cliff!

use super::super::bitcode::compiler6::is_barrier_call;
use super::super::bitcode::{Module, Op, V, for_each_operand, opt};
use super::super::shader::Shader;
use super::{MAX_TUNING_VGPRS, find_natural_loops, hash_in_scope, is_readonly_tex_fetch};

/// Known retail volumetric fog / raymarched local-light gather hashes in GTA VI.
pub const STEP_READS_HASHES: &[u64] = &[
    0x5d31_643f_fcd8_4085, // CS_Gather_Classified_27
    0xe500_8781_a83e_9e6d, // CS_Gather_Classified_26
    0x8bbc_bda6_008e_aa37, // CS_Gather_Classified_2
    0x776d_835d_a5ff_a646, // CS_Gather_Classified_18
    0x915e_d81e_a580_a276, // CS_Gather_Classified_3
    0xc7fe_ccae_4e01_e454, // CS_Gather_Classified_0
    0x13f1_8b27_1bfd_aca6, // CS_GatherRaymarchedLocalLightsClassified28
    0x5dc3_b259_8662_2949, // CS_TV_Tiled
    0x6f22_5b64_1c5b_0708, // TV_Tiled_LocalLights
    0x6871_d6e4_b3ac_9a10, // CS_TransmissionVolumetrics
    0xa101_79ab_7eda_0dc3, // CS_TransmissionVolumetrics_VolumePortalsOnly
];

/// Maximum number of late-step texture fetches clustered into one burst per block.
const MAX_BURST_READS: usize = 6;

/// Checks if instruction `id` is a write or barrier blocking upward fetch movement.
#[inline]
fn blocks_fetch_motion(m: &Module, id: u32, effects: &[opt::Effect]) -> bool {
    match m.insts[id as usize].op {
        Op::Call(fid, _) if is_barrier_call(m, fid) => true,
        _ => m.class(id, |f| effects[f]) == opt::Effect::Writes,
    }
}

/// Applies VGPR-bounded late-step burst prefetching inside volumetric fog loops.
pub(crate) fn apply(shader: &mut Shader, prog_hash: u64) -> bool {
    if shader.pixel || !hash_in_scope(prog_hash, STEP_READS_HASHES) {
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
    let effects = m.effects();
    let mut visited_blks = vec![false; m.blocks.len()];
    let mut any_changed = false;

    for lp in &loops {
        for (bi, &in_l) in lp.members.iter().enumerate() {
            if !in_l || visited_blks[bi] {
                continue;
            }
            visited_blks[bi] = true;

            let body = &m.blocks[bi].body;
            if body.len() < 4 {
                continue;
            }

            // Partition `bi` into barrier/write-free segments and cluster independent
            // read-only texture fetches in each segment to their earliest dependency point.
            let mut seg_start = 0usize;
            let mut new_body: Vec<u32> = Vec::with_capacity(body.len());
            let mut blk_changed = false;

            while seg_start < body.len() {
                let mut seg_end = seg_start;
                while seg_end < body.len() && !blocks_fetch_motion(m, body[seg_end], &effects) {
                    seg_end += 1;
                }
                let seg = &body[seg_start..seg_end];

                // Locate all read-only texture fetches in `seg`.
                let fetch_positions: Vec<usize> = seg
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, &id)| is_readonly_tex_fetch(m, id).then_some(idx))
                    .collect();

                if fetch_positions.len() >= 2 {
                    // Build local position map inside `seg`.
                    let mut seg_pos = super::super::bitcode::FastMap::default();
                    for (idx, &id) in seg.iter().enumerate() {
                        seg_pos.insert(id, idx);
                    }

                    // Anchor at the first texture fetch in `seg` and hoist every subsequent
                    // independent texture fetch (whose operands are all defined before anchor)
                    // immediately after the anchor to issue them as one overlapping burst!
                    let anchor_idx = fetch_positions[0];
                    let mut burst_hoist: Vec<usize> = Vec::new();
                    let mut est_vgprs = peak_before;

                    for &fpos in &fetch_positions[1..] {
                        if burst_hoist.len() >= MAX_BURST_READS {
                            break;
                        }
                        if fpos <= anchor_idx + 1 + burst_hoist.len() {
                            continue;
                        }
                        // Strictly enforce the 144-VGPR occupancy cliff!
                        if est_vgprs + 4 > MAX_TUNING_VGPRS {
                            break;
                        }
                        let fid = seg[fpos];
                        let mut deps_before_anchor = true;
                        for_each_operand(&m.insts[fid as usize].op, |v| {
                            if let V::Inst(src) = v
                                && let Some(&dp) = seg_pos.get(&src)
                                && dp >= anchor_idx
                            {
                                deps_before_anchor = false;
                            }
                        });
                        if deps_before_anchor {
                            burst_hoist.push(fpos);
                            est_vgprs += 4;
                        }
                    }

                    if !burst_hoist.is_empty() {
                        for (idx, &id) in seg.iter().enumerate() {
                            if burst_hoist.contains(&idx) {
                                continue;
                            }
                            new_body.push(id);
                            if idx == anchor_idx {
                                for &hp in &burst_hoist {
                                    new_body.push(seg[hp]);
                                }
                            }
                        }
                        blk_changed = true;
                    } else {
                        new_body.extend_from_slice(seg);
                    }
                } else {
                    new_body.extend_from_slice(seg);
                }

                if seg_end < body.len() {
                    new_body.push(body[seg_end]);
                    seg_start = seg_end + 1;
                } else {
                    break;
                }
            }

            if blk_changed {
                let saved = std::mem::replace(&mut m.blocks[bi].body, new_body);
                // Re-verify exact post-transform peak VGPRs <= 144; rollback if cliff exceeded!
                if m.estimate_peak_vgprs() > MAX_TUNING_VGPRS {
                    m.blocks[bi].body = saved;
                } else {
                    any_changed = true;
                }
            }
        }
    }

    any_changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Bin, Cast, Term, pred};
    use crate::emit::sampler::StaticSampler;
    use crate::emit::shader::Shader;
    use crate::emit::validator::Validator;
    use crate::emit::{
        TUNING_STEP_READS, set_host_max_wave, set_host_nvidia, set_view_heap_limit,
        set_view_title_limit, with_c61_opt, with_driver_guards, with_tuning_opt,
    };

    fn validate_dxil(mut dxil: Vec<u8>) {
        let path = Validator::default_path()
            .expect("DXIL validation requires the Windows SDK or PEGASUS_DXIL");
        let mut v = Validator::load(Some(&path)).expect("load dxil.dll");
        v.validate(&mut dxil).expect("dxil.dll validation failed");
    }

    #[test]
    fn step_reads_clusters_independent_fog_fetches_and_respects_vgpr_cliff() {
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

            let t_sky = sh.promoted_srv_handle(0, 2, 9);
            let t_lut = sh.promoted_srv_handle(1, 2, 9);
            let t_gnd = sh.promoted_srv_handle(2, 2, 9);
            let samp = sh.sampler_handle(b0, 0);
            let uav = sh.root_uav_handle(1);

            let k0 = sh.m.i32(0);
            let k1 = sh.m.i32(1);
            let k8 = sh.m.i32(8);
            let f0 = sh.m.f32(0.0f32.to_bits());
            let f_step = sh.m.f32(0.1f32.to_bits());
            let fu = sh.m.undef(sh.t.f32);
            let iu = sh.m.undef(sh.t.i32);
            sh.m.terminate(b0, Term::Br(b_loop));

            let iv = sh.m.phi(b_loop, sh.t.i32);
            let u = sh.m.phi(b_loop, sh.t.f32);
            let acc = sh.m.phi(b_loop, sh.t.f32);

            // Fetch 1 (sky light), followed by ALU chain, then Fetch 2 (LUT), ALU, Fetch 3 (ground).
            let s1 = sh.op(
                b_loop,
                "sampleLevel.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                62,
                &[t_sky, samp, u, f0, fu, fu, iu, iu, iu, f0],
            );
            let r1 = sh.m.extract(b_loop, s1, 0);
            let a1 = sh.m.bin(b_loop, Bin::Mul, r1, f_step);
            let a2 = sh.m.bin(b_loop, Bin::Add, acc, a1);

            let s2 = sh.op(
                b_loop,
                "sampleLevel.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                62,
                &[t_lut, samp, u, f0, fu, fu, iu, iu, iu, f0],
            );
            let r2 = sh.m.extract(b_loop, s2, 0);
            let a3 = sh.m.bin(b_loop, Bin::Mul, r2, f_step);
            let a4 = sh.m.bin(b_loop, Bin::Add, a2, a3);

            let s3 = sh.op(
                b_loop,
                "sampleLevel.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                62,
                &[t_gnd, samp, u, f0, fu, fu, iu, iu, iu, f0],
            );
            let r3 = sh.m.extract(b_loop, s3, 0);
            let next_acc = sh.m.bin(b_loop, Bin::Add, a4, r3);
            let next_u = sh.m.bin(b_loop, Bin::Add, u, f_step);
            let next_iv = sh.m.bin(b_loop, Bin::Add, iv, k1);
            let cont = sh.m.cmp(b_loop, pred::IULT, next_iv, k8);

            sh.m.set_phi(iv, vec![(k0, b0), (next_iv, b_loop)]);
            sh.m.set_phi(u, vec![(f0, b0), (next_u, b_loop)]);
            sh.m.set_phi(acc, vec![(f0, b0), (next_acc, b_loop)]);
            sh.m.terminate(b_loop, Term::CondBr(cont, b_loop, b_exit));

            let bits = sh.m.cast(b_exit, Cast::Bitcast, next_acc, sh.t.i32);
            let undef = sh.m.undef(sh.t.i32);
            let m1 = sh.m.i8(1);
            let a4_b = sh.m.i32(4);
            let void_ty = sh.t.void;
            sh.op(
                b_exit,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void_ty,
                140,
                &[uav, k0, undef, bits, undef, undef, undef, m1, a4_b],
            );
            sh.m.terminate(b_exit, Term::Ret);

            if tuning_mask & TUNING_STEP_READS != 0 {
                assert!(apply(&mut sh, 0));
                assert!(sh.m.estimate_peak_vgprs() <= MAX_TUNING_VGPRS);
            }
            // Measure max index span between first and last texture fetch in `b_loop`.
            let fpos: Vec<usize> = sh.m.blocks[b_loop]
                .body
                .iter()
                .enumerate()
                .filter_map(|(i, &id)| is_readonly_tex_fetch(&sh.m, id).then_some(i))
                .collect();
            let span = fpos.last().copied().unwrap_or(0) - fpos.first().copied().unwrap_or(0);
            sh.m.opt_tuning_mask = 0;
            let dxil = with_c61_opt(0, || {
                with_driver_guards(0, || with_tuning_opt(0, || sh.finish()))
            });
            (span, dxil)
        };

        assert!(build(0).0 >= 6, "unoptimized fetches are separated by ALU");
        assert_eq!(
            build(TUNING_STEP_READS).0,
            2,
            "all 3 independent fog fetches must sit back-to-back (span == 2)"
        );
        let _host_guard = crate::emit::EmitHostTestGuard::lock();
        for (is_nv, wave, null_slot, heap_size) in [
            (true, 32u32, 999_999u32, 1_000_000u32),
            (false, 64u32, 2_097_151u32, 2_097_152u32),
        ] {
            set_host_nvidia(is_nv);
            set_host_max_wave(wave);
            set_view_heap_limit(null_slot);
            set_view_title_limit(heap_size - (131_072 + 262_144 + 2));
            validate_dxil(build(TUNING_STEP_READS).1);
        }
    }
}
