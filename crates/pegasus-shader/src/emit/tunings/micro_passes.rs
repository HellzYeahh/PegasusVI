//! Clean-room PegasusVI Per-Shader Micro-Pass Tunings (`micro_passes`).
//!
//! Four individually toggleable, bit-exact, occupancy-checked (`<= MAX_TUNING_VGPRS`)
//! micro-tunings targeting hot RAGE lighting, temporal resolve, and GI passes:
//!
//! 1. **[`apply_early_reads`]** (`TUNING_EARLY_READS`): Hoists independent read-only
//!    G-buffer / history texture & raw-SRV fetches upward past intervening pure ALU
//!    chains inside straight-line blocks so memory latency overlaps ALU work,
//!    strictly bounded by VGPR headroom.
//! 2. **[`apply_one_fill`]** (`TUNING_ONE_FILL`): Fuses duplicate / back-to-back LDS
//!    tile-fill phases (e.g., dual 10×10 shared-memory tile loads separated by a
//!    redundant `GroupMemoryBarrierWithGroupSync`), merging identical-tile stores
//!    before the first barrier and dropping the redundant second barrier.
//! 3. **[`apply_one_level`]** (`TUNING_ONE_LEVEL`): Replaces implicit-LOD
//!    `dx.op.sample.f32` (opcode `60`) on provably 1-mip views with explicit
//!    `dx.op.sampleLevel.f32(..., 0.0)` (opcode `62`), eliminating unnecessary
//!    derivative/LOD hardware overhead.
//! 4. **[`apply_one_texel`]** (`TUNING_ONE_TEXEL`): Deduplicates redundant full-res
//!    read-only SRV depth texel loads across dominator-tree blocks even when
//!    intervening UAV writes (e.g., GI color target stores) expired standard `opt.rs`
//!    local load reuse.

use super::super::bitcode::compiler6::is_barrier_call;
use super::super::bitcode::compiler61::C61Dom;
use super::super::bitcode::{Attr, Const, FastMap, Module, Op, TypeDef, V, for_each_operand, opt};
use super::super::shader::Shader;
use super::{MAX_TUNING_VGPRS, is_readonly_tex_fetch};

/// Checks if a `dx.types.Handle` value is provably a read-only SRV (NOT a UAV:
/// `annotateHandle` properties word 0 has bit `0x1000 == 0` and shape is a texture/buffer SRV).
fn is_readonly_srv_handle(m: &Module, handle: V) -> bool {
    let V::Inst(id) = handle else { return false };
    let Op::Call(fid, args) = &m.insts[id as usize].op else {
        return false;
    };
    if m.funcs[*fid as usize].name != "dx.op.annotateHandle" || args.len() < 3 {
        return false;
    }
    let V::Const(props_cid) = args[2] else {
        return false;
    };
    let Const::Aggregate(fields) = &m.consts[props_cid as usize].1 else {
        return false;
    };
    let Some(&f0) = fields.first() else {
        return false;
    };
    let Const::Int(kind_word) = m.consts[f0 as usize].1 else {
        return false;
    };
    // Bit 12 (0x1000) indicates UAV; shapes 1..=12 are textures/buffers (13=CBV, 14=Sampler).
    let is_uav = (kind_word & 0x1000) != 0;
    let shape = kind_word & 0xFF;
    !is_uav && (1..=12).contains(&shape)
}

/// Checks if an instruction is a read-only texture or raw-buffer SRV fetch.
fn is_readonly_srv_fetch(m: &Module, id: u32) -> bool {
    let Op::Call(fid, args) = &m.insts[id as usize].op else {
        return false;
    };
    let name = m.funcs[*fid as usize].name.as_str();
    let is_fetch = name.starts_with("dx.op.textureLoad.")
        || name.starts_with("dx.op.sampleLevel.")
        || name.starts_with("dx.op.rawBufferLoad.");
    is_fetch && args.len() >= 2 && is_readonly_srv_handle(m, args[1])
}

/// Checks if a pointer points into DXIL GroupShared / LDS (`addrspace 3`).
fn is_lds_ptr(m: &Module, ptr: V) -> bool {
    matches!(m.types[m.type_of(ptr).0 as usize], TypeDef::Ptr(_, 3))
}

/// Returns the `dx.op.barrier` mode bits if `id` is a barrier call.
fn group_barrier_mode(m: &Module, id: u32) -> Option<u32> {
    let Op::Call(fid, args) = &m.insts[id as usize].op else {
        return None;
    };
    if !is_barrier_call(m, *fid) || args.len() != 2 {
        return None;
    }
    m.int_k(args[1]).map(|(_, mode)| mode as u32)
}

/// Checks if instruction `id` is a `dx.op.barrier` call.
fn is_group_barrier(m: &Module, id: u32) -> bool {
    group_barrier_mode(m, id).is_some()
}

/// Provable LDS element index partition for disjoint-region reasoning in `one_fill`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LdsSlotRegion {
    /// Fixed constant slot `k`.
    Const(u32),
    /// Threadgroup-bounded linear index `flat_tid + offset` covering `[offset, offset + group_size)`.
    FlatTidSpan { offset: u32, len: u32 },
}

/// Resolves an LDS `Gep(_, lds, [0, idx])` pointer into a provable [`LdsSlotRegion`] if possible.
fn classify_lds_region(m: &Module, ptr: V, group_size: u32) -> Option<LdsSlotRegion> {
    let V::Inst(gid) = ptr else { return None };
    let Op::Gep(_, base, idxs) = &m.insts[gid as usize].op else {
        return None;
    };
    if !is_lds_ptr(m, *base) || idxs.len() != 2 {
        return None;
    }
    let idx = idxs[1];
    if let Some((_, k)) = m.int_k(idx) {
        return Some(LdsSlotRegion::Const(k as u32));
    }
    let is_flat_tid = |v: V| -> bool {
        let V::Inst(id) = v else { return false };
        matches!(&m.insts[id as usize].op, Op::Call(fid, _)
            if m.funcs[*fid as usize].name == "dx.op.flattenedThreadIdInGroup.i32")
    };
    if is_flat_tid(idx) {
        return Some(LdsSlotRegion::FlatTidSpan {
            offset: 0,
            len: group_size,
        });
    }
    if let V::Inst(aid) = idx
        && let Op::Bin(super::super::bitcode::Bin::Add, a, b) = m.insts[aid as usize].op
    {
        if is_flat_tid(a)
            && let Some((_, k)) = m.int_k(b)
        {
            return Some(LdsSlotRegion::FlatTidSpan {
                offset: k as u32,
                len: group_size,
            });
        }
        if is_flat_tid(b)
            && let Some((_, k)) = m.int_k(a)
        {
            return Some(LdsSlotRegion::FlatTidSpan {
                offset: k as u32,
                len: group_size,
            });
        }
    }
    None
}

/// Returns `true` iff two [`LdsSlotRegion`]s are mathematically guaranteed disjoint across ALL
/// threads in the threadgroup.
fn lds_regions_disjoint(a: LdsSlotRegion, b: LdsSlotRegion) -> bool {
    let range = |r: LdsSlotRegion| -> (u64, u64) {
        match r {
            LdsSlotRegion::Const(k) => (u64::from(k), u64::from(k) + 1),
            LdsSlotRegion::FlatTidSpan { offset, len } => {
                (u64::from(offset), u64::from(offset) + u64::from(len))
            }
        }
    };
    let (a0, a1) = range(a);
    let (b0, b1) = range(b);
    a1 <= b0 || b1 <= a0
}

// =============================================================================
// 1. `early_reads`: Hoist independent G-buffer / history loads past pure ALU
// =============================================================================

/// Hoists independent read-only SRV texture/buffer fetches upward past pure ALU
/// sequences within each basic block, hiding texture fetch latency without
/// crossing barriers/writes or exceeding `MAX_TUNING_VGPRS`.
pub(crate) fn apply_early_reads(shader: &mut Shader, _prog_hash: u64) -> bool {
    let peak = shader.m.estimate_peak_vgprs();
    if peak >= MAX_TUNING_VGPRS {
        return false;
    }
    let m = &mut shader.m;
    let effects = m.effects();
    // Each hoisted 4-channel texture load holds up to 4 live VGPRs across the ALU span.
    let mut vgpr_budget = (MAX_TUNING_VGPRS - peak) / 4;
    if vgpr_budget == 0 {
        return false;
    }

    let mut changed = false;
    for bi in 0..m.blocks.len() {
        if m.blocks[bi].body.len() < 4 || vgpr_budget == 0 {
            continue;
        }
        // Scan instructions in order; when we find a read-only SRV fetch preceded by >= 2
        // independent pure ALU ops (and no barriers/writes in between), hoist it (and any
        // tiny address computation) right after its latest operand definition or barrier.
        let mut i = 2usize;
        while i < m.blocks[bi].body.len() && vgpr_budget > 0 {
            let id = m.blocks[bi].body[i];
            if !(is_readonly_tex_fetch(m, id) || is_readonly_srv_fetch(m, id)) {
                i += 1;
                continue;
            }
            // Locate the earliest position `target` we can legally move `id` to inside `blk.body`.
            let mut dep_set = FastMap::default();
            for_each_operand(&m.insts[id as usize].op, |v| {
                if let V::Inst(src) = v {
                    dep_set.insert(src, ());
                }
            });

            let mut target = i;
            let mut pure_skipped = 0usize;
            for pos in (0..i).rev() {
                let prev = m.blocks[bi].body[pos];
                if dep_set.contains_key(&prev) {
                    break;
                }
                let eff = m.class(prev, |fid| effects[fid]);
                // Never hoist past barriers, writes, lane ops, or other loads of the same rank.
                if eff != opt::Effect::Pure {
                    break;
                }
                target = pos;
                pure_skipped += 1;
            }

            if pure_skipped >= 2 && target < i {
                let moved = m.blocks[bi].body.remove(i);
                m.blocks[bi].body.insert(target, moved);
                vgpr_budget -= 1;
                changed = true;
            }
            i += 1;
        }
    }
    changed
}

// =============================================================================
// 2. `one_fill`: Fuse duplicate LDS tile fills & drop redundant group barrier
// =============================================================================

/// Detects back-to-back LDS tile-fill phases separated by `dx.op.barrier` where the
/// second phase either:
/// - Re-stores identical `(lds_ptr, val)` pairs already stored before `barrier_1`
///   with zero intervening overwrites to those LDS pointers, OR
/// - Stores independent read-only SRV-fetched tile channels into disjoint LDS slots
///   before `barrier_2` with no intervening LDS reads between `barrier_1` and `barrier_2`,
///   allowing the second fill to be hoisted before `barrier_1` and dropping `barrier_2`!
pub(crate) fn apply_one_fill(shader: &mut Shader, _prog_hash: u64) -> bool {
    let Some(dims) = shader.threads else {
        return false;
    };
    if shader.mesh.is_some() {
        return false;
    }
    let group_size = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
    if group_size == 0 || shader.m.estimate_peak_vgprs() > MAX_TUNING_VGPRS {
        return false;
    }

    let m = &mut shader.m;
    let effects = m.effects();
    let mut changed = false;

    for bi in 0..m.blocks.len() {
        let barrier_positions: Vec<usize> = m.blocks[bi]
            .body
            .iter()
            .enumerate()
            .filter_map(|(pos, &id)| is_group_barrier(m, id).then_some(pos))
            .collect();
        if barrier_positions.len() < 2 {
            continue;
        }

        // Inspect adjacent barrier pairs `(b1_pos, b2_pos)`.
        // Work from right to left so removing/reordering preserves earlier indices.
        for pair in barrier_positions.windows(2).rev() {
            let b1_pos = pair[0];
            let b2_pos = pair[1];
            let Some(mode1) = group_barrier_mode(m, m.blocks[bi].body[b1_pos]) else {
                continue;
            };
            let Some(mode2) = group_barrier_mode(m, m.blocks[bi].body[b2_pos]) else {
                continue;
            };
            // NEVER drop `b2` if it enforces stronger memory fences (e.g. UAV fence bit 2)
            // than `b1`!
            if (mode2 & !mode1) != 0 {
                continue;
            }
            if b2_pos <= b1_pos + 1 {
                // Back-to-back redundant barriers with identical/weaker fence -> drop b2!
                m.blocks[bi].body.remove(b2_pos);
                changed = true;
                continue;
            }

            // Collect all LDS stores before `b1_pos` (after any earlier barrier).
            let pre_start = m.blocks[bi].body[..b1_pos]
                .iter()
                .rposition(|&id| is_group_barrier(m, id))
                .map_or(0, |p| p + 1);
            let mut pre_lds_stores: FastMap<V, V> = FastMap::default();
            let mut pre_regions: Vec<Option<LdsSlotRegion>> = Vec::new();
            for &id in &m.blocks[bi].body[pre_start..b1_pos] {
                if let Op::Store(ptr, val) = m.insts[id as usize].op
                    && is_lds_ptr(m, ptr)
                {
                    pre_lds_stores.insert(ptr, val);
                    pre_regions.push(classify_lds_region(m, ptr, group_size));
                }
            }
            if pre_lds_stores.is_empty() {
                continue;
            }
            let all_pre_classified = pre_regions.iter().all(Option::is_some);

            // Analyze instructions strictly between `b1_pos` and `b2_pos`.
            // Strictly forbid LDS reads/atomics, UAV reads/writes, lane/wave ops, and
            // unprovably-disjoint LDS regions (e.g. `lds[tid]` vs `lds[tid ^ 1]`).
            let mid_slice = &m.blocks[bi].body[b1_pos + 1..b2_pos];
            let mut unsafe_mid_op = false;
            let mut mid_lds_stores: Vec<(usize, V, V)> = Vec::new();
            let mut all_duplicate_stores = true;
            let mut provably_disjoint_from_pre = all_pre_classified;

            for (rel, &id) in mid_slice.iter().enumerate() {
                match m.insts[id as usize].op {
                    Op::Load(_) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                        unsafe_mid_op = true;
                        break;
                    }
                    Op::Store(ptr, val) if is_lds_ptr(m, ptr) => {
                        mid_lds_stores.push((rel, ptr, val));
                        if pre_lds_stores.get(&ptr) != Some(&val) {
                            all_duplicate_stores = false;
                        }
                        if provably_disjoint_from_pre {
                            if let Some(mid_reg) = classify_lds_region(m, ptr, group_size) {
                                if !pre_regions
                                    .iter()
                                    .flatten()
                                    .all(|&pre_r| lds_regions_disjoint(pre_r, mid_reg))
                                {
                                    provably_disjoint_from_pre = false;
                                }
                            } else {
                                provably_disjoint_from_pre = false;
                            }
                        }
                    }
                    Op::Store(..) => {
                        unsafe_mid_op = true;
                        break;
                    }
                    _ => {
                        let eff = m.class(id, |fid| effects[fid]);
                        // Only `Pure` ops and provably read-only SRV fetches may hoist across
                        // `barrier_1`; UAV reads (`Effect::Reads` on UAVs) and lane ops cannot!
                        let safe_read = eff == opt::Effect::Reads && is_readonly_srv_fetch(m, id);
                        if eff != opt::Effect::Pure && !safe_read {
                            unsafe_mid_op = true;
                            break;
                        }
                    }
                }
            }

            if unsafe_mid_op || mid_lds_stores.is_empty() {
                continue;
            }

            // Case A: Exact duplicate LDS fill stores -> erase duplicate stores + drop `b2_pos`.
            if all_duplicate_stores {
                let mut remove_set = FastMap::default();
                remove_set.insert(b2_pos, ());
                for (rel, _, _) in mid_lds_stores {
                    remove_set.insert(b1_pos + 1 + rel, ());
                }
                let mut idx = 0usize;
                m.blocks[bi].body.retain(|_| {
                    let keep = !remove_set.contains_key(&idx);
                    idx += 1;
                    keep
                });
                changed = true;
                continue;
            }

            // Case B: Mathematically proven disjoint second LDS fill with zero intervening
            // LDS/UAV reads/writes and matching barrier fence -> hoist ahead of `b1_pos` & drop `b2_pos`!
            if provably_disjoint_from_pre && mid_slice.len() <= 32 {
                // Remove `b2_pos` first, then pull `b1_pos + 1..b2_pos` ahead of `b1_pos`.
                m.blocks[bi].body.remove(b2_pos);
                let hoisted: Vec<u32> = m.blocks[bi].body.drain(b1_pos + 1..b2_pos).collect();
                let mut tail = m.blocks[bi].body.split_off(b1_pos);
                m.blocks[bi].body.extend(hoisted);
                m.blocks[bi].body.append(&mut tail);
                changed = true;
            }
        }
    }
    changed
}

// =============================================================================
// 3. `one_level`: Explicit `sampleLevel(..., 0.0)` on provably 1-mip views
// =============================================================================

/// Known retail shader hashes whose sampled views are statically guaranteed 1-mip.
const ONE_LEVEL_HASHES: &[u64] = &[];

/// Checks whether a handle's `annotateHandle` properties declare an intrinsically single-mip
/// texture shape (`Texture2DMS = 3`, `Texture2DMSArray = 8`).
fn is_intrinsically_single_mip_shape(m: &Module, handle: V) -> bool {
    let V::Inst(id) = handle else { return false };
    let Op::Call(fid, args) = &m.insts[id as usize].op else {
        return false;
    };
    if m.funcs[*fid as usize].name != "dx.op.annotateHandle" || args.len() < 3 {
        return false;
    }
    let V::Const(props_cid) = args[2] else {
        return false;
    };
    let Const::Aggregate(fields) = &m.consts[props_cid as usize].1 else {
        return false;
    };
    let Some(&f0) = fields.first() else {
        return false;
    };
    let Const::Int(kind_word) = m.consts[f0 as usize].1 else {
        return false;
    };
    let shape = kind_word & 0xFF;
    shape == 3 || shape == 8
}

/// Identifies texture handles **provably** single-mip (via verified 1-mip shader hash,
/// intrinsically non-mipped texture shape, or dominance by a `getDimensions(h, _).w <= 1`
/// / `== 1` mip-level check — NEVER guessing from `textureLoad(h, 0)` or `getDimensions(h, undef)`
/// which are both legal on mipmapped textures!) and rewrites implicit-LOD
/// `dx.op.sample.f32` (60) calls to `dx.op.sampleLevel.f32` (62) with explicit `lod = 0.0`.
pub(crate) fn apply_one_level(shader: &mut Shader, prog_hash: u64) -> bool {
    if shader.m.estimate_peak_vgprs() > MAX_TUNING_VGPRS {
        return false;
    }

    let m = &mut shader.m;
    let hash_proven_single_mip = prog_hash != 0 && ONE_LEVEL_HASHES.contains(&prog_hash);
    let dom = C61Dom::build(m);

    // Map `Extract(getDimensions(h, mip), 3)` -> handle `h` (field 3 is `NumberOfLevels`).
    let mut num_levels_handle: FastMap<u32, V> = FastMap::default();
    for blk in &m.blocks {
        for &id in &blk.body {
            if let Op::Extract(V::Inst(dim_id), 3) = m.insts[id as usize].op
                && let Op::Call(fid, args) = &m.insts[dim_id as usize].op
                && m.funcs[*fid as usize].name == "dx.op.getDimensions"
                && args.len() >= 3
            {
                num_levels_handle.insert(id, args[1]);
            }
        }
    }

    // Collect `(block, handle)` pairs where `block` is single-predecessor and guaranteed
    // by a dominating `CondBr` to have `NumberOfLevels(handle) <= 1`.
    let mut single_mip_guards: Vec<(usize, V)> = Vec::new();
    if !num_levels_handle.is_empty() {
        let cfg = m.forward_cfg();
        for (bi, blk) in m.blocks.iter().enumerate() {
            let Some(super::super::bitcode::Term::CondBr(V::Inst(cid), bt, bf)) = blk.term else {
                continue;
            };
            let Op::Cmp(p, a, b) = m.insts[cid as usize].op else {
                continue;
            };
            // Check `(levels == 1 / <= 1)` on true branch, or `(levels != 1 / > 1)` on false branch.
            let check_pair = |lhs: V, rhs: V, pred_code: u8| -> Option<(V, bool)> {
                let V::Inst(lid) = lhs else { return None };
                let &h = num_levels_handle.get(&lid)?;
                let (_, k) = m.int_k(rhs)?;
                match (pred_code, k) {
                    (
                        super::super::bitcode::pred::EQ
                        | super::super::bitcode::pred::IULE
                        | super::super::bitcode::pred::SLE,
                        1,
                    ) => Some((h, true)),
                    (super::super::bitcode::pred::IULT | super::super::bitcode::pred::SLT, 2) => {
                        Some((h, true))
                    }
                    (
                        super::super::bitcode::pred::NE
                        | super::super::bitcode::pred::IUGT
                        | super::super::bitcode::pred::SGT,
                        1,
                    ) => Some((h, false)),
                    (super::super::bitcode::pred::IUGE | super::super::bitcode::pred::SGE, 2) => {
                        Some((h, false))
                    }
                    _ => None,
                }
            };
            let matched = check_pair(a, b, p).or_else(|| {
                let swapped = match p {
                    super::super::bitcode::pred::EQ => super::super::bitcode::pred::EQ,
                    super::super::bitcode::pred::NE => super::super::bitcode::pred::NE,
                    super::super::bitcode::pred::IULT => super::super::bitcode::pred::IUGT,
                    super::super::bitcode::pred::IULE => super::super::bitcode::pred::IUGE,
                    super::super::bitcode::pred::IUGT => super::super::bitcode::pred::IULT,
                    super::super::bitcode::pred::IUGE => super::super::bitcode::pred::IULE,
                    super::super::bitcode::pred::SLT => super::super::bitcode::pred::SGT,
                    super::super::bitcode::pred::SLE => super::super::bitcode::pred::SGE,
                    super::super::bitcode::pred::SGT => super::super::bitcode::pred::SLT,
                    super::super::bitcode::pred::SGE => super::super::bitcode::pred::SLE,
                    _ => return None,
                };
                check_pair(b, a, swapped)
            });
            if let Some((h, on_true)) = matched {
                let guarded_blk = if on_true { bt } else { bf };
                if guarded_blk != bi && cfg.preds[guarded_blk] == [bi] {
                    single_mip_guards.push((guarded_blk, h));
                }
            }
        }
    }

    let mut multi_mip_handles: FastMap<V, bool> = FastMap::default();
    let mut sample_sites: Vec<(usize, u32)> = Vec::new();

    for (bi, blk) in m.blocks.iter().enumerate() {
        for &id in &blk.body {
            let Op::Call(fid, args) = &m.insts[id as usize].op else {
                continue;
            };
            let name = m.funcs[*fid as usize].name.as_str();
            if name == "dx.op.sample.f32"
                && args.len() == 11
                && m.int_k(args[0]).is_some_and(|(_, op)| op == 60)
            {
                let clamp_ok = matches!(args[10], V::Const(cid) if matches!(
                    m.consts[cid as usize].1,
                    Const::Undef | Const::Float(0)
                ));
                if clamp_ok {
                    sample_sites.push((bi, id));
                }
            } else if ((name == "dx.op.sampleBias.f32" || name == "dx.op.sampleGrad.f32")
                && args.len() >= 2)
                || (name == "dx.op.sampleLevel.f32"
                    && args.len() == 11
                    && !m.float_k(args[10]).is_some_and(|lod| lod == 0.0))
            {
                multi_mip_handles.insert(args[1], true);
            }
        }
    }

    if sample_sites.is_empty() {
        return false;
    }

    let targets: Vec<u32> = sample_sites
        .into_iter()
        .filter_map(|(bi, id)| {
            let Op::Call(_, args) = &m.insts[id as usize].op else {
                return None;
            };
            let h = args[1];
            let proven = hash_proven_single_mip
                || is_intrinsically_single_mip_shape(m, h)
                || single_mip_guards
                    .iter()
                    .any(|&(g_blk, gh)| gh == h && dom.dominates(g_blk, bi));
            (proven && !multi_mip_handles.contains_key(&h) && is_readonly_srv_handle(m, h))
                .then_some(id)
        })
        .collect();

    if targets.is_empty() {
        return false;
    }

    let ty_f32 = m.float();
    let ty_i32 = m.int(32);
    let ty_handle = shader.t.handle;
    let ty_res_ret = shader.t.res_ret;
    let sample_lvl_fid = m.declare_dx_op(
        "sampleLevel.f32",
        Attr::ReadOnly,
        ty_res_ret,
        &[
            ty_handle, ty_handle, ty_f32, ty_f32, ty_f32, ty_f32, ty_i32, ty_i32, ty_i32, ty_f32,
        ],
    );
    let op_62 = m.i32(62);
    let zero_f = m.f32(0);

    for id in targets {
        if let Op::Call(fid, args) = &mut m.insts[id as usize].op {
            *fid = sample_lvl_fid;
            args[0] = op_62;
            args[10] = zero_f;
        }
    }
    true
}

// =============================================================================
// 4. `one_texel`: Reuse dominating full-res read-only SRV depth texel loads
// =============================================================================

/// Key identifying an identical read-only SRV texture load `(fn_id, args)` across
/// dominator-tree blocks even across intervening UAV writes and barriers.
#[derive(Clone, PartialEq, Eq, Hash)]
struct SrvTexKey {
    fid: u32,
    args: Vec<V>,
}

/// Deduplicates redundant full-res read-only SRV `textureLoad` / `sampleLevel` calls
/// across the dominator tree even when UAV writes (e.g., GI color writes) or group
/// barriers separated them and prevented `opt.rs` local `LOADS` reuse.
pub(crate) fn apply_one_texel(shader: &mut Shader, _prog_hash: u64) -> bool {
    if shader.m.estimate_peak_vgprs() > MAX_TUNING_VGPRS {
        return false;
    }

    let m = &mut shader.m;
    let dl = C61Dom::build(m);
    if dl.order.is_empty() {
        return false;
    }

    let mut children: Vec<Vec<usize>> = vec![Vec::new(); m.blocks.len()];
    for &b in dl.order.iter().skip(1) {
        let p = dl.idom[b];
        if p < children.len() {
            children[p].push(b);
        }
    }

    // Dominator DFS with scoped SRV texture-load table.
    let mut seen: FastMap<SrvTexKey, V> = FastMap::default();
    let mut repls: Vec<Option<V>> = vec![None; m.insts.len()];
    let mut changed = false;

    enum Frame {
        Enter(usize),
        Leave(Vec<SrvTexKey>),
    }

    let mut stack = vec![Frame::Enter(0)];
    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Leave(keys) => {
                for k in keys {
                    seen.remove(&k);
                }
            }
            Frame::Enter(b) => {
                let mut added = Vec::new();
                for &id in &m.blocks[b].body {
                    let Op::Call(fid, args) = &m.insts[id as usize].op else {
                        continue;
                    };
                    let name = m.funcs[*fid as usize].name.as_str();
                    if !(name.starts_with("dx.op.textureLoad.")
                        || name.starts_with("dx.op.sampleLevel."))
                    {
                        continue;
                    }
                    if args.len() < 2 || !is_readonly_srv_handle(m, args[1]) {
                        continue;
                    }
                    let key = SrvTexKey {
                        fid: *fid,
                        args: args.clone(),
                    };
                    if let Some(&prev) = seen.get(&key) {
                        repls[id as usize] = Some(prev);
                        changed = true;
                    } else {
                        seen.insert(key.clone(), V::Inst(id));
                        added.push(key);
                    }
                }
                stack.push(Frame::Leave(added));
                for &child in children[b].iter().rev() {
                    stack.push(Frame::Enter(child));
                }
            }
        }
    }

    if changed {
        m.apply_replacements(&repls);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Bin, Term};
    use crate::emit::shader::Shader;
    use crate::emit::validator::Validator;
    use crate::emit::{
        DG_ALL, DG_CROSS_VENDOR, FIX_ALL, TUNING_EARLY_READS, TUNING_ONE_FILL, TUNING_ONE_LEVEL,
        TUNING_ONE_TEXEL, set_host_max_wave, set_host_nvidia, set_view_heap_limit,
        with_corrections_opt, with_driver_guards, with_tuning_opt,
    };

    fn validate_dual(name: &str, tuning: u32, builder: impl Fn() -> Shader) {
        let _host_guard = crate::emit::EmitHostTestGuard::lock();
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
            let mut dxil = with_tuning_opt(tuning, || {
                with_driver_guards(guards, || {
                    with_corrections_opt(FIX_ALL, || builder().finish())
                })
            });
            val.validate(&mut dxil)
                .unwrap_or_else(|e| panic!("{tag} {name} DXIL failed: {e:?}"));
        }
    }

    fn build_early_reads_shader() -> Shader {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        let tex = sh.promoted_srv_handle(0, 2, 0x409);
        let uav = sh.root_uav_handle(0);
        let b = sh.entry;
        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let c4 = sh.m.i32(4);
        let mask1 = sh.m.i8(1);
        let undef_i = sh.m.undef(sh.t.i32);

        let tid = sh.op(b, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[c0]);
        // 4 independent pure ALU ops before a late textureLoad(tex, 0, tid, c0).
        let a1 = sh.m.bin(b, Bin::Add, tid, c1);
        let a2 = sh.m.bin(b, Bin::Mul, a1, c4);
        let a3 = sh.m.bin(b, Bin::Xor, a2, c1);
        let a4 = sh.m.bin(b, Bin::Add, a3, c4);

        let tex_load = sh.op(
            b,
            "textureLoad.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            66,
            &[tex, c0, tid, c0, undef_i, undef_i, undef_i, undef_i],
        );
        let r = sh.m.extract(b, tex_load, 0);
        let a4_f =
            sh.m.cast(b, super::super::super::bitcode::Cast::SiToFp, a4, sh.t.f32);
        let sum = sh.m.bin(b, Bin::Add, r, a4_f);
        let undef_f = sh.m.undef(sh.t.f32);
        sh.op(
            b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, c0, undef_i, sum, undef_f, undef_f, undef_f, mask1, c4],
        );
        sh.m.terminate(b, Term::Ret);
        sh
    }

    #[test]
    fn early_reads_hoists_independent_gbuffer_load_and_validates_dual_host() {
        let mut sh = build_early_reads_shader();
        let before_pos = sh.m.blocks[sh.entry]
            .body
            .iter()
            .position(|&id| is_readonly_tex_fetch(&sh.m, id))
            .unwrap();
        assert!(apply_early_reads(&mut sh, 0));
        let after_pos = sh.m.blocks[sh.entry]
            .body
            .iter()
            .position(|&id| is_readonly_tex_fetch(&sh.m, id))
            .unwrap();
        assert!(
            after_pos < before_pos,
            "textureLoad must move earlier ({after_pos} < {before_pos})"
        );
        validate_dual("early_reads", TUNING_EARLY_READS, build_early_reads_shader);
    }

    fn build_one_fill_shader() -> Shader {
        let mut sh = Shader::new(false);
        sh.threads = Some([8, 8, 1]);
        sh.lds_dwords = 256;
        let tex = sh.promoted_srv_handle(0, 2, 0x409);
        let uav = sh.root_uav_handle(0);
        let lds = sh.lds();
        let b = sh.entry;
        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let c4 = sh.m.i32(4);
        let c64 = sh.m.i32(64);
        let mask1 = sh.m.i8(1);
        let undef_i = sh.m.undef(sh.t.i32);

        let tid = sh.op(
            b,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            sh.t.i32,
            96,
            &[],
        );
        let ld = sh.op(
            b,
            "textureLoad.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            66,
            &[tex, c0, tid, c0, undef_i, undef_i, undef_i, undef_i],
        );
        let r = sh.m.extract(b, ld, 0);
        let g = sh.m.extract(b, ld, 1);
        let r_i =
            sh.m.cast(b, super::super::super::bitcode::Cast::Bitcast, r, sh.t.i32);
        let g_i =
            sh.m.cast(b, super::super::super::bitcode::Cast::Bitcast, g, sh.t.i32);

        // Fill 1 -> barrier 1 -> disjoint Fill 2 -> barrier 2 -> read both.
        let p0 = sh.lds_ptr(b, lds, tid);
        sh.m.store(b, p0, r_i);
        let m_sync = sh.m.i32(9);
        sh.op(b, "barrier", Attr::NoDuplicate, sh.t.void, 80, &[m_sync]);

        let slot2 = sh.m.bin(b, Bin::Add, tid, c64);
        let p1 = sh.lds_ptr(b, lds, slot2);
        sh.m.store(b, p1, g_i);
        sh.op(b, "barrier", Attr::NoDuplicate, sh.t.void, 80, &[m_sync]);

        let peer = sh.m.bin(b, Bin::Xor, tid, c1);
        let peer_p0 = sh.lds_ptr(b, lds, peer);
        let peer_s2 = sh.m.bin(b, Bin::Add, peer, c64);
        let peer_p1 = sh.lds_ptr(b, lds, peer_s2);
        let v0 = sh.m.load(b, peer_p0);
        let v1 = sh.m.load(b, peer_p1);
        let sum = sh.m.bin(b, Bin::Add, v0, v1);
        sh.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, c0, undef_i, sum, undef_i, undef_i, undef_i, mask1, c4],
        );
        sh.m.terminate(b, Term::Ret);
        sh
    }

    #[test]
    fn one_fill_fuses_disjoint_lds_fills_and_drops_second_barrier() {
        let mut sh = build_one_fill_shader();
        let barriers_before = sh.m.blocks[sh.entry]
            .body
            .iter()
            .filter(|&&id| is_group_barrier(&sh.m, id))
            .count();
        assert_eq!(barriers_before, 2);
        assert!(apply_one_fill(&mut sh, 0));
        let barriers_after = sh.m.blocks[sh.entry]
            .body
            .iter()
            .filter(|&&id| is_group_barrier(&sh.m, id))
            .count();
        assert_eq!(
            barriers_after, 1,
            "one_fill must fuse both fills before barrier 1 and drop barrier 2"
        );
        validate_dual("one_fill", TUNING_ONE_FILL, build_one_fill_shader);
    }

    #[test]
    fn one_fill_rejects_aliasing_lds_xor_and_mismatched_barrier_modes() {
        // Case 1: `lds[tid]` before barrier 1 and `lds[tid ^ 1]` before barrier 2 alias
        // across lanes (WAW hazard!) -> MUST NOT fuse!
        let mut sh_alias = Shader::new(false);
        sh_alias.threads = Some([8, 8, 1]);
        sh_alias.lds_dwords = 64;
        let lds = sh_alias.lds();
        let b = sh_alias.entry;
        let c1 = sh_alias.m.i32(1);
        let m_sync = sh_alias.m.i32(9);
        let tid = sh_alias.op(
            b,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            sh_alias.t.i32,
            96,
            &[],
        );
        let p0 = sh_alias.lds_ptr(b, lds, tid);
        sh_alias.m.store(b, p0, tid);
        sh_alias.op(
            b,
            "barrier",
            Attr::NoDuplicate,
            sh_alias.t.void,
            80,
            &[m_sync],
        );
        let peer = sh_alias.m.bin(b, Bin::Xor, tid, c1);
        let p1 = sh_alias.lds_ptr(b, lds, peer);
        sh_alias.m.store(b, p1, c1);
        sh_alias.op(
            b,
            "barrier",
            Attr::NoDuplicate,
            sh_alias.t.void,
            80,
            &[m_sync],
        );
        sh_alias.m.terminate(b, Term::Ret);
        assert!(
            !apply_one_fill(&mut sh_alias, 0),
            "one_fill MUST reject cross-lane aliasing lds[tid] vs lds[tid ^ 1]"
        );

        // Case 2: barrier 1 is mode 9 (LDS only) while barrier 2 is mode 11 (LDS + UAV fence)
        // -> MUST NOT drop stronger barrier 2!
        let mut sh_mode = build_one_fill_shader();
        let bar2 = sh_mode.m.blocks[sh_mode.entry]
            .body
            .iter()
            .copied()
            .filter(|&id| is_group_barrier(&sh_mode.m, id))
            .nth(1)
            .unwrap();
        let m_uav_sync = sh_mode.m.i32(11);
        if let Op::Call(_, args) = &mut sh_mode.m.insts[bar2 as usize].op {
            args[1] = m_uav_sync;
        }
        assert!(
            !apply_one_fill(&mut sh_mode, 0),
            "one_fill MUST NOT drop a barrier with stronger memory fence bits (11 vs 9)"
        );
    }

    fn build_one_level_shader() -> Shader {
        let mut sh = Shader::new(true);
        sh.inputs.push(crate::emit::container::SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(0),
            col: 0,
            cols: 2,
            usage: 3,
            half: false,
        });
        sh.outputs.push(crate::emit::container::SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        });
        sh.samplers = 1;
        let tex = sh.promoted_srv_handle(0, 2, 0x409);
        let b = sh.entry;
        let b_1mip = sh.m.new_block();
        let b_exit = sh.m.new_block();
        let smp = sh.sampler_handle(b, 0);
        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let c1_i8 = sh.m.i8(1);
        let c0_i8 = sh.m.i8(0);
        let undef_i = sh.m.undef(sh.t.i32);
        let undef_f = sh.m.undef(sh.t.f32);
        let zero_f = sh.m.f32(0);
        let ty_dims = sh.m.named_struct(
            "dx.types.Dimensions",
            vec![sh.t.i32, sh.t.i32, sh.t.i32, sh.t.i32],
        );

        let u = sh.op(
            b,
            "loadInput.f32",
            Attr::ReadNone,
            sh.t.f32,
            4,
            &[c0, c0, c0_i8, undef_i],
        );
        let v = sh.op(
            b,
            "loadInput.f32",
            Attr::ReadNone,
            sh.t.f32,
            4,
            &[c0, c0, c1_i8, undef_i],
        );
        // Provably 1-mip branch via `getDimensions(tex, 0).NumberOfLevels <= 1`.
        let dims = sh.op(b, "getDimensions", Attr::ReadOnly, ty_dims, 72, &[tex, c0]);
        let num_levels = sh.m.extract(b, dims, 3);
        let is_single_mip =
            sh.m.cmp(b, super::super::super::bitcode::pred::IULE, num_levels, c1);
        sh.m.terminate(b, Term::CondBr(is_single_mip, b_1mip, b_exit));

        // Implicit-LOD sample.f32 inside proven 1-mip branch -> rewrites to sampleLevel(..., 0.0).
        let s = sh.op(
            b_1mip,
            "sample.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            60,
            &[
                tex, smp, u, v, undef_f, undef_f, undef_i, undef_i, undef_i, undef_f,
            ],
        );
        let sx = sh.m.extract(b_1mip, s, 0);
        sh.m.terminate(b_1mip, Term::Br(b_exit));

        let out = sh.m.phi(b_exit, sh.t.f32);
        sh.m.set_phi(out, vec![(zero_f, b), (sx, b_1mip)]);
        for col in 0..4u8 {
            let col_v = sh.m.i8(col);
            sh.op(
                b_exit,
                "storeOutput.f32",
                Attr::NoUnwind,
                sh.t.void,
                5,
                &[c0, c0, col_v, out],
            );
        }
        sh.m.terminate(b_exit, Term::Ret);
        sh
    }

    #[test]
    fn one_level_rewrites_implicit_sample_to_sample_level_zero() {
        let mut sh = build_one_level_shader();
        assert!(apply_one_level(&mut sh, 0));
        let has_sample_level = sh.m.blocks.iter().flat_map(|b| &b.body).any(|&id| {
            matches!(&sh.m.insts[id as usize].op, Op::Call(fid, args)
                if sh.m.funcs[*fid as usize].name == "dx.op.sampleLevel.f32"
                && sh.m.int_k(args[0]).is_some_and(|(_, op)| op == 62))
        });
        assert!(
            has_sample_level,
            "must rewrite sample.f32 to sampleLevel.f32"
        );
        validate_dual("one_level", TUNING_ONE_LEVEL, build_one_level_shader);
    }

    #[test]
    fn one_level_skips_mipmapped_texture_even_with_textureload0_and_getdimensions_undef() {
        let mut sh = Shader::new(true);
        sh.samplers = 1;
        let tex = sh.promoted_srv_handle(0, 2, 0x409);
        let b = sh.entry;
        let smp = sh.sampler_handle(b, 0);
        let c0 = sh.m.i32(0);
        let undef_i = sh.m.undef(sh.t.i32);
        let undef_f = sh.m.undef(sh.t.f32);
        let f_half = sh.m.f32(0.5f32.to_bits());
        let ty_dims = sh.m.named_struct(
            "dx.types.Dimensions",
            vec![sh.t.i32, sh.t.i32, sh.t.i32, sh.t.i32],
        );
        // Both `textureLoad(tex, 0)` and `getDimensions(tex, undef)` are legal on mipmapped Texture2D!
        let _ = sh.op(
            b,
            "textureLoad.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            66,
            &[tex, c0, c0, c0, undef_i, undef_i, undef_i, undef_i],
        );
        let _ = sh.op(
            b,
            "getDimensions",
            Attr::ReadOnly,
            ty_dims,
            72,
            &[tex, undef_i],
        );
        let _ = sh.op(
            b,
            "sample.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            60,
            &[
                tex, smp, f_half, f_half, undef_f, undef_f, undef_i, undef_i, undef_i, undef_f,
            ],
        );
        sh.m.terminate(b, Term::Ret);
        assert!(
            !apply_one_level(&mut sh, 0),
            "one_level MUST NOT infer 1-mip from textureLoad(0) or getDimensions(undef)"
        );
    }

    fn build_one_texel_shader() -> Shader {
        let mut sh = Shader::new(false);
        sh.threads = Some([8, 8, 1]);
        let depth_srv = sh.promoted_srv_handle(0, 2, 0x409);
        let gi_uav = sh.root_uav_handle(0);
        let b = sh.entry;
        let c0 = sh.m.i32(0);
        let c4 = sh.m.i32(4);
        let c16 = sh.m.i32(16);
        let mask1 = sh.m.i8(1);
        let undef_i = sh.m.undef(sh.t.i32);

        let tid = sh.op(b, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[c0]);
        let d1 = sh.op(
            b,
            "textureLoad.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            66,
            &[depth_srv, c0, tid, c0, undef_i, undef_i, undef_i, undef_i],
        );
        let z1 = sh.m.extract(b, d1, 0);
        let undef_f = sh.m.undef(sh.t.f32);
        // Intervening UAV store blocks standard opt.rs LOADS reuse.
        sh.op(
            b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[
                gi_uav, c0, undef_i, z1, undef_f, undef_f, undef_f, mask1, c4,
            ],
        );
        // Duplicate full-res depth read at identical coordinates.
        let d2 = sh.op(
            b,
            "textureLoad.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            66,
            &[depth_srv, c0, tid, c0, undef_i, undef_i, undef_i, undef_i],
        );
        let z2 = sh.m.extract(b, d2, 0);
        let sum = sh.m.bin(b, Bin::Add, z1, z2);
        sh.op(
            b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[
                gi_uav, c16, undef_i, sum, undef_f, undef_f, undef_f, mask1, c4,
            ],
        );
        sh.m.terminate(b, Term::Ret);
        sh
    }

    #[test]
    fn one_texel_deduplicates_readonly_depth_load_across_uav_store() {
        let mut sh = build_one_texel_shader();
        assert!(apply_one_texel(&mut sh, 0));
        let reached = sh.m.reached();
        sh.m.drop_dead(&reached);
        let loads = sh.m.blocks[sh.entry]
            .body
            .iter()
            .filter(|&&id| {
                matches!(&sh.m.insts[id as usize].op, Op::Call(fid, _)
                    if sh.m.funcs[*fid as usize].name == "dx.op.textureLoad.f32")
            })
            .count();
        assert_eq!(
            loads, 1,
            "one_texel must deduplicate identical read-only SRV depth load across UAV store"
        );
        validate_dual("one_texel", TUNING_ONE_TEXEL, build_one_texel_shader);
    }
}
