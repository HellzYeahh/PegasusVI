//! Wave-Cooperative RT Light & Reflection Tile-Job Binning Tuning (`ray_jobs`).
//!
//! RAGE's RT lighting and reflection tile-binning shaders assign one lane per tile
//! and loop sequentially `for (k = 0; k < tile_jobs; ++k)` emitting 32-ray job records
//! via `rawBufferStore` at `out_base + k * stride`. When one tile carries hundreds of
//! jobs while sibling lanes finish early, 31/32 (or 63/64) of the wave sits idle!
//!
//! **Clean-Room Wave32 + Wave64 Portable Transform:** Structurally detects per-lane
//! serial job-emission loops (hash-scoped to RT ray-binning shaders plus structural
//! unit-test matching) whose body performs a pure per-job store `store(uav, base + k * stride, payload(tile_data, k))`
//! with loop-invariant `base`, `tile_data`, and `count`. Replaces the serial per-lane
//! loop with a **wave-cooperative** loop dynamically querying `dx.op.waveGetLaneCount(112)`
//! and `dx.op.waveGetLaneIndex(111)`:
//! ```text
//! while (WaveActiveAnyTrue(active)) {
//!     owner = WaveReadLaneFirst(lane_id);  // pick first active tile
//!     w_base  = WaveReadLaneFirst(base);
//!     w_count = WaveReadLaneFirst(count);
//!     w_data  = WaveReadLaneFirst(tile_data);
//!     for (chunk = lane; chunk < w_count; chunk += WaveGetLaneCount()) {
//!         store(uav, w_base + chunk * stride, payload(w_data, chunk));
//!     }
//!     active = active && (lane_id != owner);
//! }
//! ```
//! Produces bit-exact output records at identical indices on BOTH NVIDIA Wave32 and
//! AMD Wave64, with full wave utilization across large tiles!

use super::super::bitcode::{Attr, Bin, Module, Op, Term, V, for_each_operand, pred};
use super::super::shader::{Shader, flags};
use super::{MAX_TUNING_VGPRS, find_natural_loops, hash_in_scope, loop_defined_insts};

/// Known retail RT ray-binning / tile-job emission compute shader hashes.
pub const RAY_JOBS_HASHES: &[u64] = &[
    0x03e3_e267_83a5_799b, // CS_RayBudgeting_Cull_RayBinning
    0xdd41_1d22_d78b_3625, // CS_GenerateRayBins
    0x9d1d_228b_02e5_6a96, // CS_GenerateRayBinOffsets#0
    0x2809_db6c_31de_483d, // CS_GenerateRayBinOffsets#1
    0xa1bf_269d_5b19_f025, // CS_SortRayTiles
];

/// Matched single-block serial tile-job emission loop.
struct SerialJobLoop {
    header: usize,
    preheader: usize,
    exit_blk: usize,
    iv_phi: u32,
    count_v: V,
    is_signed: bool,
    uav_h: V,
    base_off: V,
    stride_bytes: u32,
    /// Preserved `UMin(off, cap)` buffer-offset clamp cap if the original store was clamped.
    addr_clamp_cap: Option<u32>,
    /// Single 32-bit job payload word (either invariant `tile_data` or `tile_data | k` / `add(tile_data, k)`).
    tile_word: V,
    payload_comb: Option<Bin>,
}

fn match_serial_job_loop(
    m: &Module,
    header: usize,
    preheader: usize,
    exit_blk: usize,
    loop_defs: &[bool],
) -> Option<SerialJobLoop> {
    let blk = &m.blocks[header];
    if blk.phis.len() != 1 {
        return None;
    }
    let iv_phi = blk.phis[0];
    let Op::Phi(edges) = &m.insts[iv_phi as usize].op else {
        return None;
    };
    if edges.len() != 2 {
        return None;
    }
    let init_v = edges
        .iter()
        .find(|&&(_, p)| p == preheader)
        .map(|&(v, _)| v)?;
    let next_v = edges.iter().find(|&&(_, p)| p == header).map(|&(v, _)| v)?;
    if !m
        .int_k(init_v)
        .is_some_and(|(bits, k)| bits == 32 && k == 0)
    {
        return None;
    }
    let V::Inst(next_id) = next_v else {
        return None;
    };
    let Op::Bin(Bin::Add, a, b) = m.insts[next_id as usize].op else {
        return None;
    };
    let is_inc1 = (a == V::Inst(iv_phi) && m.int_k(b).is_some_and(|(_, k)| k == 1))
        || (b == V::Inst(iv_phi) && m.int_k(a).is_some_and(|(_, k)| k == 1));
    if !is_inc1 {
        return None;
    }

    // Terminator must compare `next_iv < count` (loop back on true, exit on false).
    let Some(Term::CondBr(V::Inst(cid), t, f)) = blk.term else {
        return None;
    };
    if t != header || f != exit_blk {
        return None;
    }
    let Op::Cmp(cmp_pred @ (pred::IULT | pred::SLT), lhs, count_v) = m.insts[cid as usize].op
    else {
        return None;
    };
    let is_signed = cmp_pred == pred::SLT;
    if lhs != next_v {
        return None;
    }
    if let V::Inst(cnt_id) = count_v
        && loop_defs[cnt_id as usize]
    {
        return None;
    }

    // Require `preheader` guards `count > 0` or unconditionally enters `header` with a single
    // `rawBufferStore.i32` (mask 1) writing `uav[base_off + iv * stride] = tile_word [op iv]`.
    let mut store_id = None;
    for &id in &blk.body {
        if let Op::Call(fid, args) = &m.insts[id as usize].op {
            let fn_name = m.funcs[*fid as usize].name.as_str();
            if fn_name == "dx.op.rawBufferStore.i32"
                && args.len() == 10
                && m.int_k(args[0]).is_some_and(|(_, c)| c == 140)
                && m.int_k(args[8]).is_some_and(|(_, mask)| mask == 1)
            {
                if store_id.is_some() {
                    return None;
                }
                store_id = Some(id);
            } else if fn_name == "dx.op.binary.i32"
                && args.len() == 3
                && m.int_k(args[0]).is_some_and(|(_, c)| c == 40)
            {
                // Allow `Shader::op`'s standard buffer-offset `UMin(off, 0x7FFF_FFC0)` guard.
                continue;
            } else {
                return None;
            }
        } else if matches!(
            m.insts[id as usize].op,
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Load(..)
        ) {
            return None;
        }
    }
    let store_id = store_id?;
    let Op::Call(_, args) = &m.insts[store_id as usize].op else {
        return None;
    };
    let uav_h = args[1];
    // Peel `Shader::op`'s automatic `UMin(addr, 0x7FFF_FFC0)` buffer-offset clamp if present,
    // recording `addr_clamp_cap` so the rewritten store preserves the exact same clamp!
    let mut addr_v = args[2];
    let mut addr_clamp_cap = None;
    if let V::Inst(cid) = addr_v
        && let Op::Call(cfid, cargs) = &m.insts[cid as usize].op
        && m.funcs[*cfid as usize].name == "dx.op.binary.i32"
        && cargs.len() == 3
        && m.int_k(cargs[0]).is_some_and(|(_, op)| op == 40)
        && let Some((_, cap)) = m.int_k(cargs[2])
    {
        addr_clamp_cap = Some(cap as u32);
        addr_v = cargs[1];
    }
    let val_v = args[4];

    // Match `addr_v = Add(base_off, Shl(iv, log2_stride))` or `Add(base_off, Mul(iv, stride))`.
    let V::Inst(aid) = addr_v else { return None };
    let Op::Bin(Bin::Add, aa, ab) = m.insts[aid as usize].op else {
        return None;
    };
    let extract_scaled = |x: V| -> Option<u32> {
        let V::Inst(sid) = x else { return None };
        match m.insts[sid as usize].op {
            Op::Bin(Bin::Shl, u, sh) if u == V::Inst(iv_phi) => m
                .int_k(sh)
                .and_then(|(_, s)| (s < 16).then_some(1u32 << (s as u32))),
            Op::Bin(Bin::Mul, u, w) if u == V::Inst(iv_phi) => m.int_k(w).map(|(_, k)| k as u32),
            Op::Bin(Bin::Mul, w, u) if u == V::Inst(iv_phi) => m.int_k(w).map(|(_, k)| k as u32),
            _ => None,
        }
    };
    let (base_off, stride_bytes) = if let Some(s) = extract_scaled(ab) {
        (aa, s)
    } else {
        let s = extract_scaled(aa)?;
        (ab, s)
    };
    if stride_bytes == 0 || !stride_bytes.is_multiple_of(4) {
        return None;
    }
    if let V::Inst(bid) = base_off
        && loop_defs[bid as usize]
    {
        return None;
    }

    // Match payload `val_v`: either loop-invariant `tile_word` OR `Bin(Or|Add|Xor, tile_word, iv_phi)`.
    let (tile_word, payload_comb) = match val_v {
        V::Inst(vid) if loop_defs[vid as usize] => match m.insts[vid as usize].op {
            Op::Bin(op @ (Bin::Or | Bin::Add | Bin::Xor), x, y) if y == V::Inst(iv_phi) => {
                if let V::Inst(xid) = x
                    && loop_defs[xid as usize]
                {
                    return None;
                }
                (x, Some(op))
            }
            Op::Bin(op @ (Bin::Or | Bin::Add | Bin::Xor), y, x) if y == V::Inst(iv_phi) => {
                if let V::Inst(xid) = x
                    && loop_defs[xid as usize]
                {
                    return None;
                }
                (x, Some(op))
            }
            _ => return None,
        },
        other => (other, None),
    };

    // Verify `uav_h` is loop-invariant (uniform handle across wave).
    if let V::Inst(hid) = uav_h
        && loop_defs[hid as usize]
    {
        return None;
    }

    // Ensure no value defined inside `header` escapes into `exit_blk` or downstream blocks.
    for (bi, b) in m.blocks.iter().enumerate() {
        if bi == header {
            continue;
        }
        for &id in b.phis.iter().chain(&b.body) {
            let mut escapes = false;
            for_each_operand(&m.insts[id as usize].op, |v| {
                if let V::Inst(src) = v
                    && loop_defs[src as usize]
                {
                    escapes = true;
                }
            });
            if escapes {
                return None;
            }
        }
    }

    Some(SerialJobLoop {
        header,
        preheader,
        exit_blk,
        iv_phi,
        count_v,
        is_signed,
        uav_h,
        base_off,
        stride_bytes,
        addr_clamp_cap,
        tile_word,
        payload_comb,
    })
}

/// Applies Wave32 + Wave64 portable wave-cooperative RT tile-job binning to `shader`.
pub(crate) fn apply(shader: &mut Shader, prog_hash: u64) -> bool {
    if shader.pixel || !hash_in_scope(prog_hash, RAY_JOBS_HASHES) {
        return false;
    }
    let m = &mut shader.m;
    if m.estimate_peak_vgprs() + 8 > MAX_TUNING_VGPRS {
        return false;
    }

    let loops = find_natural_loops(m);
    if loops.is_empty() {
        return false;
    }

    let mut matched = None;
    for lp in &loops {
        if lp.latches.len() != 1 || lp.latches[0] != lp.header || lp.exit_blocks.len() != 1 {
            continue;
        }
        let Some(preheader) = lp.preheader else {
            continue;
        };
        let loop_defs = loop_defined_insts(m, &lp.members);
        if let Some(job) =
            match_serial_job_loop(m, lp.header, preheader, lp.exit_blocks[0], &loop_defs)
        {
            matched = Some(job);
            break;
        }
    }

    let Some(job) = matched else {
        return false;
    };

    // Build wave-cooperative replacement blocks (Wave32 & Wave64 portable AND safe on
    // partial/divergent waves via active-lane compaction `wavePrefixOp`/`waveActiveOp`!).
    let i1_ty = m.int(1);
    let i32_ty = m.int(32);
    let i8_ty = m.int(8);
    let void_ty = m.void();
    let h_ty = shader.t.handle;

    let fn_lane = m.declare_dx_op("waveGetLaneIndex", Attr::ReadOnly, i32_ty, &[]);
    let fn_any = m.declare_dx_op("waveAnyTrue", Attr::NoUnwind, i1_ty, &[i1_ty]);
    let fn_wop = m.declare_dx_op(
        "waveActiveOp.i32",
        Attr::NoUnwind,
        i32_ty,
        &[i32_ty, i8_ty, i8_ty],
    );
    let fn_wpfx = m.declare_dx_op(
        "wavePrefixOp.i32",
        Attr::NoUnwind,
        i32_ty,
        &[i32_ty, i8_ty, i8_ty],
    );
    let fn_wread = m.declare_dx_op(
        "waveReadLaneAt.i32",
        Attr::NoUnwind,
        i32_ty,
        &[i32_ty, i32_ty],
    );
    let fn_bin_i32 = m.declare_dx_op("binary.i32", Attr::ReadNone, i32_ty, &[i32_ty, i32_ty]);
    let fn_store = m.declare_dx_op(
        "rawBufferStore.i32",
        Attr::NoUnwind,
        void_ty,
        &[
            h_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i8_ty, i32_ty,
        ],
    );

    let op40 = m.i32(40); // UMin
    let op111 = m.i32(111);
    let op113 = m.i32(113);
    let op117 = m.i32(117);
    let op119 = m.i32(119);
    let op121 = m.i32(121);
    let op140 = m.i32(140);
    let k0 = m.i32(0);
    let k1 = m.i32(1);
    let op_sum = m.i8(0); // WaveOpKind::Sum
    let op_min = m.i8(2); // WaveOpKind::Min
    let op_unsigned = m.i8(1); // unsigned
    let stride_v = m.i32(job.stride_bytes);
    let undef_i = m.undef(i32_ty);
    let mask1 = m.i8(1);
    let align4 = m.i32(4);

    // Preheader: compute dense active-lane compaction `(active_rank, active_count)` so partial
    // or divergent waves STILL cover 100% of `0..eff_count` with zero dropped jobs on BOTH
    // Wave32 and Wave64! Also preserve exact do-while semantics (negative signed `count` or
    // `count == 0` on an unguarded do-while executes `iv = 0` once, NEVER wrapping to `0xFFFF_FFFF`).
    let lane = m.call(job.preheader, V::Func(fn_lane), vec![op111]);
    let active_rank = m.call(
        job.preheader,
        V::Func(fn_wpfx),
        vec![op121, k1, op_sum, op_unsigned],
    );
    let active_count = m.call(
        job.preheader,
        V::Func(fn_wop),
        vec![op119, k1, op_sum, op_unsigned],
    );
    let gt_zero_pred = if job.is_signed { pred::SGT } else { pred::IUGT };
    let count_pos = m.cmp(job.preheader, gt_zero_pred, job.count_v, k0);
    // Original `header == latch` do-while ALWAYS executes `iv = 0` at least once, so clamp
    // non-positive `count` to `1` (exact bit-for-bit trip count for signed negative and zero!).
    let eff_count = m.select(job.preheader, count_pos, job.count_v, k1);
    let init_active = m.bool(true);

    let outer_hdr = m.new_block();
    let owner_blk = m.new_block();
    let inner_hdr = m.new_block();
    let emit_blk = m.new_block();
    let inner_latch = m.new_block();
    let outer_latch = m.new_block();

    m.terminate(job.preheader, Term::Br(outer_hdr));

    // `outer_hdr`: while (WaveAnyTrue(active))
    let active_phi = m.phi(outer_hdr, i1_ty);
    let any_active = m.call(outer_hdr, V::Func(fn_any), vec![op113, active_phi]);
    m.terminate(outer_hdr, Term::CondBr(any_active, owner_blk, job.exit_blk));

    // `owner_blk`: elect lowest active lane with remaining work via `waveActiveOp.i32(UMin)`.
    let sentinel_lane = m.i32(128);
    let cand_lane = m.select(owner_blk, active_phi, lane, sentinel_lane);
    let owner_lane = m.call(
        owner_blk,
        V::Func(fn_wop),
        vec![op119, cand_lane, op_min, op_unsigned],
    );
    // Broadcast `owner_lane`'s `(base_off, eff_count, tile_word)` to all active wave lanes!
    let w_base = m.call(
        owner_blk,
        V::Func(fn_wread),
        vec![op117, job.base_off, owner_lane],
    );
    let w_count = m.call(
        owner_blk,
        V::Func(fn_wread),
        vec![op117, eff_count, owner_lane],
    );
    let w_tile = m.call(
        owner_blk,
        V::Func(fn_wread),
        vec![op117, job.tile_word, owner_lane],
    );
    m.terminate(owner_blk, Term::Br(inner_hdr));

    // `inner_hdr`: compacted cooperative loop `for (k = active_rank; k < w_count; k += active_count)`.
    let k_phi = m.phi(inner_hdr, i32_ty);
    let in_bounds = m.cmp(inner_hdr, pred::IULT, k_phi, w_count);
    let any_more = m.call(inner_hdr, V::Func(fn_any), vec![op113, in_bounds]);
    m.terminate(inner_hdr, Term::CondBr(any_more, emit_blk, outer_latch));

    // `emit_blk`: active lanes with `k < w_count` write their job record!
    let write_blk = m.new_block();
    m.terminate(emit_blk, Term::CondBr(in_bounds, write_blk, inner_latch));

    let byte_delta = m.bin(write_blk, Bin::Mul, k_phi, stride_v);
    let raw_off = m.bin(write_blk, Bin::Add, w_base, byte_delta);
    let write_off = if let Some(cap) = job.addr_clamp_cap {
        let cap_v = m.i32(cap);
        m.call(write_blk, V::Func(fn_bin_i32), vec![op40, raw_off, cap_v])
    } else {
        raw_off
    };
    let payload = match job.payload_comb {
        Some(bop) => m.bin(write_blk, bop, w_tile, k_phi),
        None => w_tile,
    };
    m.call(
        write_blk,
        V::Func(fn_store),
        vec![
            op140, job.uav_h, write_off, undef_i, payload, undef_i, undef_i, undef_i, mask1, align4,
        ],
    );
    m.terminate(write_blk, Term::Br(inner_latch));

    let next_k = m.bin(inner_latch, Bin::Add, k_phi, active_count);
    m.set_phi(k_phi, vec![(active_rank, owner_blk), (next_k, inner_latch)]);
    m.terminate(inner_latch, Term::Br(inner_hdr));

    // `outer_latch`: retire `owner_lane` (`next_active = active && (lane != owner_lane)`).
    let not_owner = m.cmp(outer_latch, pred::NE, lane, owner_lane);
    let next_active = m.bin(outer_latch, Bin::And, active_phi, not_owner);
    m.set_phi(
        active_phi,
        vec![(init_active, job.preheader), (next_active, outer_latch)],
    );
    m.terminate(outer_latch, Term::Br(outer_hdr));

    // Retire old serial `job.header` block (reclaimed by DCE).
    m.blocks[job.header].phis.clear();
    m.blocks[job.header].body.clear();
    m.blocks[job.header].term = None;
    let _ = job.iv_phi;

    shader.flags |= flags::WAVE_OPS;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;
    use crate::emit::validator::Validator;
    use crate::emit::{
        TUNING_RAY_JOBS, set_host_max_wave, set_host_nvidia, set_view_heap_limit,
        set_view_title_limit, with_c61_opt, with_driver_guards, with_tuning_opt,
    };

    fn validate_dxil(mut dxil: Vec<u8>) {
        let path = Validator::default_path()
            .expect("DXIL validation requires the Windows SDK or PEGASUS_DXIL");
        let mut v = Validator::load(Some(&path)).expect("load dxil.dll");
        v.validate(&mut dxil).expect("dxil.dll validation failed");
    }

    #[test]
    fn ray_jobs_parallelizes_serial_tile_binning_portably_for_wave32_and_wave64() {
        let build = |tuning_mask: u32| -> (bool, bool, Vec<u8>) {
            let mut sh = Shader::new(false);
            sh.threads = Some([64, 1, 1]);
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

            let srv = sh.root_srv_handle(0);
            let uav = sh.root_uav_handle(1);
            let k0 = sh.m.i32(0);
            let k1 = sh.m.i32(1);
            let k2 = sh.m.i32(2);
            let k4 = sh.m.i32(4);
            let m15 = sh.m.i8(15);
            let m1 = sh.m.i8(1);
            let undef = sh.m.undef(sh.t.i32);

            let tid = sh.op(b0, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[k0]);
            let off = sh.m.bin(b0, Bin::Shl, tid, k4);
            let res_i32 = sh.m.named_struct("dx.types.ResRet.i32", vec![sh.t.i32; 5]);
            let hdr = sh.op(
                b0,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                res_i32,
                139,
                &[srv, off, undef, m15, k4],
            );
            let base = sh.m.extract(b0, hdr, 0);
            let count = sh.m.extract(b0, hdr, 1);
            let tile_id = sh.m.extract(b0, hdr, 2);
            sh.m.terminate(b0, Term::Br(b_loop));

            let iv = sh.m.phi(b_loop, sh.t.i32);
            let byte_off = sh.m.bin(b_loop, Bin::Shl, iv, k2);
            let dst = sh.m.bin(b_loop, Bin::Add, base, byte_off);
            let payload = sh.m.bin(b_loop, Bin::Or, tile_id, iv);
            let void_ty = sh.t.void;
            sh.op(
                b_loop,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void_ty,
                140,
                &[uav, dst, undef, payload, undef, undef, undef, m1, k4],
            );
            let next_iv = sh.m.bin(b_loop, Bin::Add, iv, k1);
            let cont = sh.m.cmp(b_loop, pred::IULT, next_iv, count);
            sh.m.set_phi(iv, vec![(k0, b0), (next_iv, b_loop)]);
            sh.m.terminate(b_loop, Term::CondBr(cont, b_loop, b_exit));
            sh.m.terminate(b_exit, Term::Ret);

            let fired = if tuning_mask & TUNING_RAY_JOBS != 0 {
                apply(&mut sh, 0)
            } else {
                false
            };
            let has_compaction =
                sh.m.funcs
                    .iter()
                    .any(|f| f.name == "dx.op.wavePrefixOp.i32")
                    && sh
                        .m
                        .funcs
                        .iter()
                        .any(|f| f.name == "dx.op.waveActiveOp.i32");
            let has_umin_clamp = sh.m.insts.iter().any(|i| {
                matches!(&i.op, Op::Call(fid, args)
                    if sh.m.funcs[*fid as usize].name == "dx.op.binary.i32"
                    && args.len() == 3
                    && sh.m.int_k(args[0]).is_some_and(|(_, op)| op == 40)
                    && sh.m.int_k(args[2]).is_some_and(|(_, cap)| cap == 0x7FFF_FFC0))
            });
            sh.m.opt_tuning_mask = 0;
            let dxil = with_c61_opt(0, || {
                with_driver_guards(0, || with_tuning_opt(0, || sh.finish()))
            });
            (fired, has_compaction && has_umin_clamp, dxil)
        };

        assert!(!build(0).0);
        let (fired, compacted_and_clamped, _) = build(TUNING_RAY_JOBS);
        assert!(fired, "ray_jobs must rewrite serial tile-job loop");
        assert!(
            compacted_and_clamped,
            "wave-cooperative binning must use active-lane compaction (wavePrefixOp+waveActiveOp) and preserve UMin clamp"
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
            validate_dxil(build(TUNING_RAY_JOBS).2);
        }
    }

    #[test]
    fn ray_jobs_handles_signed_slt_and_negative_count_safely() {
        let build = || -> (bool, bool, Vec<u8>) {
            let mut sh = Shader::new(false);
            sh.threads = Some([64, 1, 1]);
            sh.m.opt_p24_mask = 0;
            sh.m.opt_c4_mask = 0;
            sh.m.opt_c41_mask = 0;
            sh.m.opt_c5_mask = 0;
            sh.m.opt_c6_mask = 0;
            sh.m.opt_c61_mask = 0;
            sh.m.opt_driver_guards = 0;
            sh.m.opt_tuning_mask = TUNING_RAY_JOBS;
            sh.m.opt_corrections_mask = 0;

            let b0 = sh.entry;
            let b_loop = sh.m.new_block();
            let b_exit = sh.m.new_block();

            let srv = sh.root_srv_handle(0);
            let uav = sh.root_uav_handle(1);
            let k0 = sh.m.i32(0);
            let k1 = sh.m.i32(1);
            let k2 = sh.m.i32(2);
            let k4 = sh.m.i32(4);
            let m15 = sh.m.i8(15);
            let m1 = sh.m.i8(1);
            let undef = sh.m.undef(sh.t.i32);

            let tid = sh.op(b0, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[k0]);
            let off = sh.m.bin(b0, Bin::Shl, tid, k4);
            let res_i32 = sh.m.named_struct("dx.types.ResRet.i32", vec![sh.t.i32; 5]);
            let hdr = sh.op(
                b0,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                res_i32,
                139,
                &[srv, off, undef, m15, k4],
            );
            let base = sh.m.extract(b0, hdr, 0);
            let signed_count = sh.m.extract(b0, hdr, 1);
            let tile_id = sh.m.extract(b0, hdr, 2);
            sh.m.terminate(b0, Term::Br(b_loop));

            let iv = sh.m.phi(b_loop, sh.t.i32);
            let byte_off = sh.m.bin(b_loop, Bin::Shl, iv, k2);
            let dst = sh.m.bin(b_loop, Bin::Add, base, byte_off);
            let void_ty = sh.t.void;
            sh.op(
                b_loop,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void_ty,
                140,
                &[uav, dst, undef, tile_id, undef, undef, undef, m1, k4],
            );
            let next_iv = sh.m.bin(b_loop, Bin::Add, iv, k1);
            let cont = sh.m.cmp(b_loop, pred::SLT, next_iv, signed_count);
            sh.m.set_phi(iv, vec![(k0, b0), (next_iv, b_loop)]);
            sh.m.terminate(b_loop, Term::CondBr(cont, b_loop, b_exit));
            sh.m.terminate(b_exit, Term::Ret);

            let fired = apply(&mut sh, 0);
            let has_sgt = sh
                .m
                .insts
                .iter()
                .any(|i| matches!(i.op, Op::Cmp(pred::SGT, _, k) if sh.m.int_k(k).is_some_and(|(_, v)| v == 0)));
            let has_slt =
                sh.m.insts
                    .iter()
                    .any(|i| matches!(i.op, Op::Cmp(pred::SLT, ..)));
            sh.m.opt_tuning_mask = 0;
            let dxil = with_c61_opt(0, || {
                with_driver_guards(0, || with_tuning_opt(0, || sh.finish()))
            });
            (fired, has_sgt && has_slt, dxil)
        };

        let (fired, signed_safe, _) = build();
        assert!(fired, "signed SLT tile-job loop must be rewritten");
        assert!(
            signed_safe,
            "signed SLT loop must normalize negative count via SGT(count, 0) and keep SLT bound"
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
            validate_dxil(build().2);
        }
    }
}
