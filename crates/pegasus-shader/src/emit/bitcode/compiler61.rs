//! Clean-room PegasusVI Compiler 6.1 Structured SSA DXIL IR Optimizer (`compiler61`).
//!
//! Net-new general compiler passes layered cleanly atop Compiler 6.0 (`compiler6.rs`)
//! and independently toggleable via `PEGASUS_C61_MASK` (`C61_*`, default [`C61_ALL`];
//! `0` disables all passes cleanly for surgical A/B benchmarking):
//!
//! - **Pass C61-1 (`C61_ANSWERS`, `0x01`)**: Lowers constant small-domain `Select`,
//!   `Or`-of-`EQ`, and cascaded `CondBr` switch trees (`>= 3` arms on the same `i32`
//!   discriminant) into branchless bitmask shifts `(CONST_MASK >> (idx & mask)) & 1`
//!   (and 2-bit / 4-bit packed constant lookup tables when `domain * width <= 32`).
//! - **Pass C61-2 (`C61_SHARED_RAYS`, `0x02`)**: Exact backward CFG liveness and
//!   interference-graph coloring over `dx.op.allocateRayQuery` handles (opcode 178),
//!   reusing one hoisted entry-block `RayQuery` local across strictly non-overlapping
//!   trace lifetimes (cutting VGPR and hardware traversal-stack pressure on both
//!   NVIDIA and AMD RADV).
//! - **Pass C61-3 (`C61_LATE_LINES`, `0x04`)**: Occupancy-aware bottom-up pure-math
//!   sinking across branches and loops to the LCA of uses whenever live VGPR span
//!   shrinks (`new_live_operands <= 1`) while strictly enforcing
//!   `loop_depth[target] <= loop_depth[def]` so LICM never regresses, plus
//!   intra-block sinking past high-latency memory/ray/barrier stalls.
//! - **Pass C61-4 (`C61_AGAIN`, `0x08`)**: Fuses consecutive identical-condition
//!   `if (cond) { A } ... if (cond) { B }` blocks (1-sided and 2-sided diamonds,
//!   including negated `Xor(cond, true)`) when bounded intervening ops can legally
//!   move before `head1` or after `merge2` without raising register pressure.
//! - **Pass C61-5 (`C61_FOLDS`, `0x10`)**: Lowers octahedral normal unfold
//!   `x >= 0 ? -t : t` / `x >= 0 ? t : -t` select-and-negate idioms into branchless
//!   sign-bit mask + XOR.
//! - **Pass C61-6 (`C61_EDGES`, `0x20`)**: Folds `normalize(0)` guard epsilons
//!   (`FMax(dot, eps)` / `FAdd(dot, eps)` / clamped `Select` feeding `rsqrt`/`sqrt`)
//!   directly into the innermost `dot(v, v)` `FMad(z, z, eps)`.
//! - **Pass C61-7 (`C61_LEAST_TEXEL`, `0x40`)**: Replaces 4-texel min-only depth
//!   gathers (`textureGather.f32` + 3x `FMin` across lanes `0..4`) with a single
//!   `sampleLevel.f32(..., 0.0)` read using a synthesized minimum-reduction static
//!   sampler (`D3D12_FILTER_MINIMUM_MIN_MAG_LINEAR_MIP_POINT = 0x114`) when supported.

use super::compiler6::{is_barrier_call, is_c6_pure_alu_call};
use super::{
    Attr, Bin, Cast, Const, FastMap, Inst, Module, Op, Term, Ty, TypeDef, V, for_each_operand, opt,
    pred, rewrite_operands, successors,
};
use crate::emit::sampler::StaticSampler;
use crate::emit::shader::Shader;
use crate::emit::{
    C61_AGAIN, C61_ANSWERS, C61_EDGES, C61_FOLDS, C61_LATE_LINES, C61_LEAST_TEXEL, C61_SHARED_RAYS,
};

/// Maximum intervening instructions in `merge1.body` eligible to move during `C61_AGAIN`.
const MAX_C61_AGAIN_BETWEEN: usize = 12;
/// Maximum `merge1.phis` bridged during `C61_AGAIN` fusion.
const MAX_C61_AGAIN_PHIS: usize = 16;
/// Maximum combined instruction count of fused arms in `C61_AGAIN`.
const MAX_C61_AGAIN_COMBINED: usize = 160;
/// Maximum number of `RayQuery` locals colored by exact bitset liveness (`C61_SHARED_RAYS`).
const MAX_C61_RAY_QUERIES: usize = 64;
/// Maximum live VGPRs permitted before `C61_AGAIN` refuses to fuse blocks.
const MAX_C61_AGAIN_VGPRS: usize = 256;

/// Lightweight dominance + natural loop-depth view for Compiler 6.1 passes.
pub(in crate::emit) struct C61Dom {
    pub(in crate::emit) order: Vec<usize>,
    pub(in crate::emit) idom: Vec<usize>,
    pub(in crate::emit) preds: Vec<Vec<usize>>,
    pub(in crate::emit) tin: Vec<u32>,
    pub(in crate::emit) tout: Vec<u32>,
    pub(in crate::emit) depth: Vec<u32>,
    pub(in crate::emit) loop_depth: Vec<u32>,
}

impl C61Dom {
    pub(in crate::emit) fn build(m: &Module) -> Self {
        let nb = m.blocks.len();
        let tree = m.dominator_tree();
        let mut tin = vec![0u32; nb];
        let mut tout = vec![0u32; nb];
        let mut depth = vec![0u32; nb];
        if nb > 0 && !tree.order.is_empty() {
            let mut timer = 0u32;
            let mut dfs: Vec<(usize, bool)> = vec![(0, false)];
            while let Some((u, leaving)) = dfs.pop() {
                if leaving {
                    tout[u] = timer;
                } else {
                    timer += 1;
                    tin[u] = timer;
                    dfs.push((u, true));
                    for &c in tree.children[u].iter().rev() {
                        depth[c] = depth[u] + 1;
                        dfs.push((c, false));
                    }
                }
            }
        }
        let dom = |a: usize, b: usize| -> bool {
            a < nb && b < nb && tin[a] != 0 && tin[b] != 0 && tin[a] <= tin[b] && tout[b] <= tout[a]
        };

        let mut loop_headers: Vec<(usize, Vec<bool>)> = Vec::new();
        for &latch in &tree.order {
            for &hdr in successors(m.blocks[latch].term).iter() {
                if dom(hdr, latch) {
                    let mut members = vec![false; nb];
                    members[hdr] = true;
                    let mut work = Vec::new();
                    if !members[latch] {
                        members[latch] = true;
                        work.push(latch);
                    }
                    while let Some(u) = work.pop() {
                        for &p in &tree.preds[u] {
                            if !members[p] {
                                members[p] = true;
                                work.push(p);
                            }
                        }
                    }
                    if let Some((_, existing)) = loop_headers.iter_mut().find(|(h, _)| *h == hdr) {
                        for (e, mem) in existing.iter_mut().zip(members) {
                            *e |= mem;
                        }
                    } else {
                        loop_headers.push((hdr, members));
                    }
                }
            }
        }
        let mut loop_depth = vec![0u32; nb];
        for (_, members) in &loop_headers {
            for (bi, &in_l) in members.iter().enumerate() {
                if in_l {
                    loop_depth[bi] += 1;
                }
            }
        }
        Self {
            order: tree.order,
            idom: tree.idom,
            preds: tree.preds,
            tin,
            tout,
            depth,
            loop_depth,
        }
    }

    #[inline]
    pub(in crate::emit) fn dominates(&self, a: usize, b: usize) -> bool {
        let nb = self.tin.len();
        a < nb
            && b < nb
            && self.tin[a] != 0
            && self.tin[b] != 0
            && self.tin[a] <= self.tin[b]
            && self.tout[b] <= self.tout[a]
    }

    #[inline]
    pub(in crate::emit) fn lca(&self, mut a: usize, mut b: usize) -> usize {
        while self.depth[a] > self.depth[b] {
            let next = self.idom[a];
            if next == a || next == usize::MAX {
                break;
            }
            a = next;
        }
        while self.depth[b] > self.depth[a] {
            let next = self.idom[b];
            if next == b || next == usize::MAX {
                break;
            }
            b = next;
        }
        while a != b {
            let na = self.idom[a];
            let nb = self.idom[b];
            if na == a || nb == b || na == usize::MAX || nb == usize::MAX {
                return 0;
            }
            a = na;
            b = nb;
        }
        a
    }
}

/// Returns the approximate VGPR cost (in 32-bit scalar registers) of a DXIL type.
#[inline]
pub(in crate::emit) fn vgpr_weight_of_type(m: &Module, ty: Ty) -> usize {
    match &m.types[ty.0 as usize] {
        TypeDef::Void | TypeDef::Int(1) | TypeDef::Ptr(_, _) | TypeDef::Func(_, _) => 0,
        TypeDef::Int(64) | TypeDef::Double => 2,
        TypeDef::Int(_) | TypeDef::Half | TypeDef::Float => 1,
        TypeDef::Struct(Some(name), _)
            if name == "dx.types.Handle"
                || name == "dx.types.ResourceProperties"
                || name == "dx.types.ResBind" =>
        {
            0
        }
        TypeDef::Struct(_, fields) => fields.len().min(4),
        TypeDef::Array(n, _) | TypeDef::Vector(n, _) => (*n as usize).min(4),
    }
}

#[inline]
fn is_long_latency_inst(m: &Module, id: u32) -> bool {
    match &m.insts[id as usize].op {
        Op::Call(fid, _) => {
            let s = m.funcs[*fid as usize].name.as_str();
            s.starts_with("dx.op.sample")
                || s.starts_with("dx.op.textureLoad")
                || s.starts_with("dx.op.textureGather")
                || s.starts_with("dx.op.rawBufferLoad")
                || s.starts_with("dx.op.bufferLoad")
                || s.starts_with("dx.op.rayQuery_")
                || is_barrier_call(m, *fid)
        }
        Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
        _ => false,
    }
}

#[inline]
fn is_pure_sinkable_math(m: &Module, id: u32) -> bool {
    match &m.insts[id as usize].op {
        Op::Bin(op, ..) => !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem),
        Op::Cast(..) | Op::Cmp(..) | Op::Select(..) => true,
        Op::Call(fid, args) => is_c6_pure_alu_call(m, *fid, args),
        _ => false,
    }
}

#[inline]
fn is_negated_f32(m: &Module, v: V, base: V) -> bool {
    let V::Inst(id) = v else { return false };
    match m.insts[id as usize].op {
        Op::Bin(Bin::Sub, lhs, rhs) => rhs == base && m.float_k(lhs) == Some(0.0),
        Op::Cast(Cast::Bitcast, V::Inst(xid)) => {
            if let Op::Bin(Bin::Xor, a, b) = m.insts[xid as usize].op {
                let (other, mask) = match (m.int_k(b), m.int_k(a)) {
                    (Some((32, k)), _) => (a, k as u32),
                    (_, Some((32, k))) => (b, k as u32),
                    _ => return false,
                };
                if mask != 0x8000_0000 {
                    return false;
                }
                matches!(other, V::Inst(bid) if matches!(m.insts[bid as usize].op, Op::Cast(Cast::Bitcast, src) if src == base))
            } else {
                false
            }
        }
        _ => false,
    }
}

#[inline]
fn is_i1_not(m: &Module, v: V) -> Option<V> {
    let V::Inst(id) = v else { return None };
    if let Op::Bin(Bin::Xor, a, b) = m.insts[id as usize].op {
        if m.int_k(b).is_some_and(|(w, k)| w == 1 && k == 1) {
            return Some(a);
        }
        if m.int_k(a).is_some_and(|(w, k)| w == 1 && k == 1) {
            return Some(b);
        }
    }
    None
}

/// Checks if `v` is `icmp eq idx, K` (returning `(idx, K)`).
fn match_icmp_eq_const_i32(m: &Module, v: V) -> Option<(V, u32)> {
    let V::Inst(id) = v else { return None };
    let Op::Cmp(pred::EQ, lhs, rhs) = m.insts[id as usize].op else {
        return None;
    };
    if let Some((32, k)) = m.int_k(rhs)
        && m.int_bits_of(m.type_of(lhs)) == Some(32)
    {
        return Some((lhs, k as u32));
    }
    if let Some((32, k)) = m.int_k(lhs)
        && m.int_bits_of(m.type_of(rhs)) == Some(32)
    {
        return Some((rhs, k as u32));
    }
    None
}

/// Walks an `Or`-tree of `icmp eq idx, k_i` (`k_i < 32`) returning `(idx, mask, count)`
/// and tracking the exact count of single-use instructions (`dead_ops`) that will become dead.
#[allow(clippy::too_many_arguments)]
fn collect_or_eq_chain(
    m: &Module,
    root: V,
    is_root: bool,
    parent_dead: bool,
    uses: &[u32],
    target_idx: &mut Option<V>,
    mask: &mut u32,
    count: &mut u32,
    dead_ops: &mut usize,
    depth: u8,
) -> bool {
    if depth == 0 {
        return false;
    }
    let V::Inst(id) = root else { return false };
    let node_dead = is_root || (parent_dead && uses[id as usize] == 1);
    if let Some((idx, k)) = match_icmp_eq_const_i32(m, root) {
        if k >= 32 {
            return false;
        }
        if let Some(prev) = *target_idx {
            if prev != idx {
                return false;
            }
        } else {
            *target_idx = Some(idx);
        }
        if (*mask & (1u32 << k)) == 0 {
            *mask |= 1u32 << k;
            *count += 1;
        }
        if node_dead {
            *dead_ops += 1;
        }
        return true;
    }
    let Op::Bin(Bin::Or, a, b) = m.insts[id as usize].op else {
        return false;
    };
    if node_dead {
        *dead_ops += 1;
    }
    collect_or_eq_chain(
        m,
        a,
        false,
        node_dead,
        uses,
        target_idx,
        mask,
        count,
        dead_ops,
        depth - 1,
    ) && collect_or_eq_chain(
        m,
        b,
        false,
        node_dead,
        uses,
        target_idx,
        mask,
        count,
        dead_ops,
        depth - 1,
    )
}

/// Minimum bit-width `W in {1, 2, 4}` needed to represent `max_val` (`None` if `> 15`).
#[inline]
fn packed_bit_width(max_val: u32) -> Option<u32> {
    if max_val <= 1 {
        Some(1)
    } else if max_val <= 3 {
        Some(2)
    } else if max_val <= 15 {
        Some(4)
    } else {
        None
    }
}

/// Checks if a `Select` chain maps small-domain `idx == k_i` comparisons to small constants.
struct SelectSwitchChain {
    idx: V,
    arms: Vec<(u32, u32)>,
    default_val: u32,
    bit_width: u32,
    domain: u32,
    dead_ops: usize,
}

fn match_select_switch_chain(m: &Module, root_id: u32, uses: &[u32]) -> Option<SelectSwitchChain> {
    let ty = m.insts[root_id as usize].ty;
    let is_i1 = m.int_bits_of(ty) == Some(1);
    let is_i32 = m.int_bits_of(ty) == Some(32);
    if !is_i1 && !is_i32 {
        return None;
    }

    let mut cur = V::Inst(root_id);
    let mut target_idx: Option<V> = None;
    let mut arms: Vec<(u32, u32)> = Vec::new();
    let mut max_key = 0u32;
    let mut max_val = 0u32;
    let mut dead_ops = 0usize;

    for step in 0..32 {
        let V::Inst(id) = cur else { break };
        if step > 0 && uses[id as usize] != 1 {
            return None;
        }
        let Op::Select(cond, t, f) = m.insts[id as usize].op else {
            break;
        };
        let (idx, k) = match_icmp_eq_const_i32(m, cond)?;
        if k >= 32 {
            return None;
        }
        if let Some(prev) = target_idx {
            if prev != idx {
                return None;
            }
        } else {
            target_idx = Some(idx);
        }
        let (_, tv) = m.int_k(t)?;
        let tv32 = tv as u32;
        dead_ops += 1; // this Select dies
        if let V::Inst(cid) = cond
            && uses[cid as usize] == 1
        {
            dead_ops += 1; // single-use icmp dies too
        }
        if arms.iter().all(|&(ek, _)| ek != k) {
            arms.push((k, tv32));
            max_key = max_key.max(k);
            max_val = max_val.max(tv32);
        }
        cur = f;
    }

    if arms.len() < 3 {
        return None;
    }
    let (_, def_raw) = m.int_k(cur)?;
    let default_val = def_raw as u32;
    max_val = max_val.max(default_val);

    let bit_width = if is_i1 { 1 } else { packed_bit_width(max_val)? };
    let max_domain = 32 / bit_width;
    if max_key >= max_domain {
        return None;
    }
    let domain = (max_key + 1).next_power_of_two().min(max_domain);
    Some(SelectSwitchChain {
        idx: target_idx?,
        arms,
        default_val,
        bit_width,
        domain,
        dead_ops,
    })
}

/// Checks whether a float `v` is a sum-of-squares tree (`dot(v, v)`), returning the
/// leaf `Mul(z, z)` instruction ID if present (when `dot_v` is an Add/FMad chain)
/// or `Some(Dot3/Dot2/Dot4)` components.
enum DotSquares {
    /// Innermost single-use `Mul(z, z)` inside an `Add`/`FMad` sum-of-squares chain.
    LeafMul(u32, V),
    /// Direct `dx.op.dot{2,3,4}.f32(v..., v...)` call.
    DotCall(Vec<V>),
}

fn match_dot_self_squares(m: &Module, v: V, uses: &[u32], depth: u8) -> Option<DotSquares> {
    if depth == 0 {
        return None;
    }
    let V::Inst(id) = v else { return None };
    if uses[id as usize] != 1 {
        return None;
    }
    match &m.insts[id as usize].op {
        Op::Bin(Bin::Mul, a, b)
            if a == b && m.types[m.insts[id as usize].ty.0 as usize] == TypeDef::Float =>
        {
            Some(DotSquares::LeafMul(id, *a))
        }
        Op::Bin(Bin::Add, a, b)
            if m.types[m.insts[id as usize].ty.0 as usize] == TypeDef::Float =>
        {
            // Both sides must be non-negative squares or sums of squares.
            let left = match_dot_self_squares(m, *a, uses, depth - 1)?;
            let right = match_dot_self_squares(m, *b, uses, depth - 1)?;
            match (right, left) {
                (DotSquares::LeafMul(mid, z), _) | (_, DotSquares::LeafMul(mid, z)) => {
                    Some(DotSquares::LeafMul(mid, z))
                }
                _ => None,
            }
        }
        Op::Call(fid, args) => {
            let name = m.funcs[*fid as usize].name.as_str();
            let code = args.first().and_then(|&c| m.int_k(c)).map(|(_, k)| k);
            // `dx.op.tertiary.f32(46, x, x, acc)` (`FMad(x, x, acc)`)
            if name == "dx.op.tertiary.f32"
                && code == Some(46)
                && args.len() == 4
                && args[1] == args[2]
            {
                return match_dot_self_squares(m, args[3], uses, depth - 1);
            }
            // `dx.op.dot2.f32` (54), `dx.op.dot3.f32` (55), `dx.op.dot4.f32` (56)
            if matches!(
                (name, code, args.len()),
                ("dx.op.dot2.f32", Some(54), 5)
                    | ("dx.op.dot3.f32", Some(55), 7)
                    | ("dx.op.dot4.f32", Some(56), 9)
            ) {
                let n = (args.len() - 1) / 2;
                let a = &args[1..1 + n];
                let b = &args[1 + n..1 + 2 * n];
                if a == b {
                    return Some(DotSquares::DotCall(a.to_vec()));
                }
            }
            None
        }
        _ => None,
    }
}

impl Module {
    /// Estimates peak live 32-bit VGPR pressure across all reachable blocks via exact
    /// reverse-RPO bitset liveness. Shared by Compiler 6.1 and `emit::tunings`.
    pub(in crate::emit) fn estimate_peak_vgprs(&self) -> usize {
        let nb = self.blocks.len();
        let n = self.insts.len();
        if nb == 0 || n == 0 {
            return 0;
        }
        let cfg = self.forward_cfg();
        if cfg.rpo.is_empty() {
            return 0;
        }
        let weights: Vec<usize> = (0..n)
            .map(|i| vgpr_weight_of_type(self, self.insts[i].ty))
            .collect();
        let words = n.div_ceil(64);
        let mut live_in = vec![vec![0u64; words]; nb];
        let mut live_out = vec![vec![0u64; words]; nb];

        // Precompute per-block upward-exposed uses and defs (excluding Phis).
        let mut blk_use = vec![vec![0u64; words]; nb];
        let mut blk_def = vec![vec![0u64; words]; nb];
        for &bi in &cfg.rpo {
            let b = &self.blocks[bi];
            for &id in &b.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        let s = src as usize;
                        if weights[s] > 0 && (blk_def[bi][s >> 6] & (1u64 << (s & 63))) == 0 {
                            blk_use[bi][s >> 6] |= 1u64 << (s & 63);
                        }
                    }
                });
                let d = id as usize;
                if weights[d] > 0 {
                    blk_def[bi][d >> 6] |= 1u64 << (d & 63);
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = b.term {
                let s = c as usize;
                if weights[s] > 0 && (blk_def[bi][s >> 6] & (1u64 << (s & 63))) == 0 {
                    blk_use[bi][s >> 6] |= 1u64 << (s & 63);
                }
            }
            for &p in &b.phis {
                let d = p as usize;
                if weights[d] > 0 {
                    blk_def[bi][d >> 6] |= 1u64 << (d & 63);
                }
            }
        }

        // Phi-edge uses attributed to predecessor block's `live_out`.
        let mut phi_out_uses: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for &bi in &cfg.rpo {
            for &pid in &self.blocks[bi].phis {
                if let Op::Phi(edges) = &self.insts[pid as usize].op {
                    for &(val, pred_blk) in edges {
                        if let V::Inst(src) = val
                            && weights[src as usize] > 0
                            && pred_blk < nb
                        {
                            phi_out_uses[pred_blk].push(src as usize);
                        }
                    }
                }
            }
        }

        for _ in 0..16 {
            let mut changed = false;
            for &bi in cfg.rpo.iter().rev() {
                for w in 0..words {
                    let mut out_w = 0u64;
                    for &succ in successors(self.blocks[bi].term).iter() {
                        out_w |= live_in[succ][w];
                    }
                    if out_w != live_out[bi][w] {
                        live_out[bi][w] = out_w;
                        changed = true;
                    }
                }
                for &src in &phi_out_uses[bi] {
                    let bit = 1u64 << (src & 63);
                    if (live_out[bi][src >> 6] & bit) == 0 {
                        live_out[bi][src >> 6] |= bit;
                        changed = true;
                    }
                }
                for w in 0..words {
                    let in_w = blk_use[bi][w] | (live_out[bi][w] & !blk_def[bi][w]);
                    if in_w != live_in[bi][w] {
                        live_in[bi][w] = in_w;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let mut peak = 0usize;
        let mut cur = vec![0u64; words];
        for &bi in &cfg.rpo {
            cur.copy_from_slice(&live_out[bi]);
            let mut cur_vgprs = 0usize;
            for (w_idx, &bits) in cur.iter().enumerate() {
                let mut m = bits;
                while m != 0 {
                    let tz = m.trailing_zeros() as usize;
                    cur_vgprs += weights[w_idx * 64 + tz];
                    m &= m - 1;
                }
            }
            peak = peak.max(cur_vgprs);
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term {
                let s = c as usize;
                let bit = 1u64 << (s & 63);
                if weights[s] > 0 && (cur[s >> 6] & bit) == 0 {
                    cur[s >> 6] |= bit;
                    cur_vgprs += weights[s];
                    peak = peak.max(cur_vgprs);
                }
            }
            for &id in self.blocks[bi].body.iter().rev() {
                let d = id as usize;
                let dbit = 1u64 << (d & 63);
                if weights[d] > 0 && (cur[d >> 6] & dbit) != 0 {
                    cur[d >> 6] &= !dbit;
                    cur_vgprs = cur_vgprs.saturating_sub(weights[d]);
                }
                for_each_operand(&self.insts[d].op, |v| {
                    if let V::Inst(src) = v {
                        let s = src as usize;
                        let sbit = 1u64 << (s & 63);
                        if weights[s] > 0 && (cur[s >> 6] & sbit) == 0 {
                            cur[s >> 6] |= sbit;
                            cur_vgprs += weights[s];
                        }
                    }
                });
                peak = peak.max(cur_vgprs);
            }
        }
        peak
    }

    /// Runs per-round Compiler 6.1 passes inside `Module::optimise`.
    pub(crate) fn c61_optimise_round(&mut self, passes: u32) -> bool {
        let mask = self.opt_c61_mask;
        if mask == 0 {
            return false;
        }
        let mut changed = false;
        if passes & opt::FOLD != 0 {
            if mask & C61_ANSWERS != 0 {
                changed |= self.c61_answers();
            }
            if mask & C61_FOLDS != 0 {
                changed |= self.c61_folds();
            }
            if mask & C61_EDGES != 0 {
                changed |= self.c61_edges();
            }
        }
        if passes & (opt::FOLD | opt::REUSE) != 0 && mask & C61_AGAIN != 0 {
            changed |= self.c61_again();
        }
        changed
    }

    /// Runs post-DCE Compiler 6.1 passes (`shared_rays` & `late_lines`).
    pub(crate) fn c61_optimise_post_dce(&mut self, passes: u32) -> bool {
        let mask = self.opt_c61_mask;
        if mask == 0 || passes & opt::DEAD == 0 {
            return false;
        }
        let mut changed = false;
        if mask & C61_SHARED_RAYS != 0 {
            changed |= self.c61_shared_rays();
        }
        if mask & C61_LATE_LINES != 0 && !self.opt_vgpr_diet_off && !self.opt_is_mesh {
            changed |= self.c61_late_lines();
        }
        changed
    }

    // =========================================================================
    // PASS C61-1 (`answers`): Constant Small-Domain Switch -> Bitmask Shift
    // =========================================================================

    /// Lowers constant small-domain `Or`-of-`EQ`, `Select` chains, and cascaded
    /// side-effect-free `CondBr` switch trees (`>= 3` arms on the same `i32`
    /// discriminant) into branchless bitmask shifts `(CONST_MASK >> idx) & 1`
    /// (or packed 2-bit / 4-bit constant tables when `domain * width <= 32`).
    pub(crate) fn c61_answers(&mut self) -> bool {
        let mut changed = false;
        changed |= self.c61_answers_exprs();
        changed |= self.c61_answers_branch_chains();
        changed
    }

    fn c61_answers_exprs(&mut self) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let dl = C61Dom::build(self);
        if dl.order.is_empty() {
            return false;
        }
        let kz = self.c6_compute_known_zeros(&dl.order);
        let kz_of = |m: &Module, v: V| -> u32 {
            if let Some((bits, k)) = m.int_k(v) {
                if bits <= 32 { !(k as u32) } else { 0 }
            } else if let V::Inst(id) = v {
                kz[id as usize]
            } else {
                0
            }
        };

        let mut uses = vec![0u32; n];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        uses[src as usize] = uses[src as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                uses[c as usize] = uses[c as usize].saturating_add(1);
            }
        }

        let i32_ty = self.int(32);
        let i1_ty = self.int(1);
        let mut inserts: Vec<(usize, u32, u32)> = Vec::new();
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut any_changed = false;

        for &bi in &dl.order {
            let body = self.blocks[bi].body.clone();
            for id in body {
                if repl[id as usize].is_some() {
                    continue;
                }
                let ty = self.insts[id as usize].ty;

                // Pattern A: `Or`-tree of `icmp eq idx, k_i` (`>= 3` distinct keys `< 32`).
                // Strictly cost-gated: only replace when `emitted_ops <= dead_ops_freed`!
                if self.int_bits_of(ty) == Some(1)
                    && matches!(self.insts[id as usize].op, Op::Bin(Bin::Or, _, _))
                {
                    let mut target_idx = None;
                    let mut mask = 0u32;
                    let mut count = 0u32;
                    let mut dead_ops = 0usize;
                    if collect_or_eq_chain(
                        self,
                        V::Inst(id),
                        true,
                        true,
                        &uses,
                        &mut target_idx,
                        &mut mask,
                        &mut count,
                        &mut dead_ops,
                        32,
                    ) && count >= 3
                        && let Some(idx) = target_idx
                    {
                        let proven_in_range = (!kz_of(self, idx)) < 32;
                        let emitted_ops = if proven_in_range { 3usize } else { 6usize };
                        if emitted_ops > dead_ops {
                            continue;
                        }
                        let mask_v = self.i32(mask);
                        let one_v = self.i32(1);
                        let zero_v = self.i32(0);

                        let shift_amt = if proven_in_range {
                            idx
                        } else {
                            let m31 = self.i32(31);
                            let aid = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i32_ty,
                                op: Op::Bin(Bin::And, idx, m31),
                            });
                            inserts.push((bi, id, aid));
                            V::Inst(aid)
                        };
                        let shr_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i32_ty,
                            op: Op::Bin(Bin::LShr, mask_v, shift_amt),
                        });
                        inserts.push((bi, id, shr_id));

                        let bit_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i32_ty,
                            op: Op::Bin(Bin::And, V::Inst(shr_id), one_v),
                        });
                        inserts.push((bi, id, bit_id));

                        let res_v = if proven_in_range {
                            let cmp_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Cmp(pred::NE, V::Inst(bit_id), zero_v),
                            });
                            inserts.push((bi, id, cmp_id));
                            V::Inst(cmp_id)
                        } else {
                            let cmp_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Cmp(pred::NE, V::Inst(bit_id), zero_v),
                            });
                            inserts.push((bi, id, cmp_id));
                            let lim_v = self.i32(32);
                            let lt_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Cmp(pred::IULT, idx, lim_v),
                            });
                            inserts.push((bi, id, lt_id));
                            let and_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::And, V::Inst(lt_id), V::Inst(cmp_id)),
                            });
                            inserts.push((bi, id, and_id));
                            V::Inst(and_id)
                        };

                        repl[id as usize] = Some(res_v);
                        any_changed = true;
                        continue;
                    }
                }

                // Pattern B: `Select` chain mapping `idx == k_i` to packed 1/2/4-bit constants.
                // Strictly cost-gated: only replace when `emitted_ops <= dead_ops_freed`!
                if matches!(self.insts[id as usize].op, Op::Select(..))
                    && let Some(chain) = match_select_switch_chain(self, id, &uses)
                {
                    let is_i1 = self.int_bits_of(ty) == Some(1);
                    let proven_in_domain = (!kz_of(self, chain.idx)) < chain.domain;
                    let emitted_ops = 2usize // LShr + And(mask)
                        + usize::from(!proven_in_domain) * 3 // And(dm) + IULT + Select
                        + usize::from(chain.bit_width > 1) // Shl
                        + usize::from(is_i1); // Cmp(NE, 0)
                    if emitted_ops > chain.dead_ops {
                        continue;
                    }
                    let elem_mask = (1u32 << chain.bit_width) - 1;
                    let mut packed = 0u32;
                    for slot in 0..chain.domain {
                        let v = chain
                            .arms
                            .iter()
                            .find(|&&(k, _)| k == slot)
                            .map_or(chain.default_val, |&(_, v)| v)
                            & elem_mask;
                        packed |= v << (slot * chain.bit_width);
                    }
                    let packed_v = self.i32(packed);
                    let mask_v = self.i32(elem_mask);

                    let clamped_idx = if proven_in_domain {
                        chain.idx
                    } else {
                        let dm = self.i32(chain.domain - 1);
                        let aid = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i32_ty,
                            op: Op::Bin(Bin::And, chain.idx, dm),
                        });
                        inserts.push((bi, id, aid));
                        V::Inst(aid)
                    };
                    let bit_pos = if chain.bit_width == 1 {
                        clamped_idx
                    } else {
                        let sh = self.i32(chain.bit_width.trailing_zeros());
                        let sid = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i32_ty,
                            op: Op::Bin(Bin::Shl, clamped_idx, sh),
                        });
                        inserts.push((bi, id, sid));
                        V::Inst(sid)
                    };
                    let shr_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i32_ty,
                        op: Op::Bin(Bin::LShr, packed_v, bit_pos),
                    });
                    inserts.push((bi, id, shr_id));

                    let extracted_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i32_ty,
                        op: Op::Bin(Bin::And, V::Inst(shr_id), mask_v),
                    });
                    inserts.push((bi, id, extracted_id));

                    let raw_res = if is_i1 {
                        let zero_v = self.i32(0);
                        let cmp_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i1_ty,
                            op: Op::Cmp(pred::NE, V::Inst(extracted_id), zero_v),
                        });
                        inserts.push((bi, id, cmp_id));
                        V::Inst(cmp_id)
                    } else {
                        V::Inst(extracted_id)
                    };

                    let final_res = if proven_in_domain {
                        raw_res
                    } else {
                        let lim_v = self.i32(chain.domain);
                        let lt_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i1_ty,
                            op: Op::Cmp(pred::IULT, chain.idx, lim_v),
                        });
                        inserts.push((bi, id, lt_id));
                        let def_v = if is_i1 {
                            self.bool(chain.default_val != 0)
                        } else {
                            self.i32(chain.default_val)
                        };
                        let sel_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty,
                            op: Op::Select(V::Inst(lt_id), raw_res, def_v),
                        });
                        inserts.push((bi, id, sel_id));
                        V::Inst(sel_id)
                    };

                    repl[id as usize] = Some(final_res);
                    any_changed = true;
                }
            }
        }

        if !any_changed {
            return false;
        }
        self.c6_splice_before(inserts);
        repl.resize(self.insts.len(), None);
        self.apply_replacements(&repl);
        true
    }

    /// Pattern C of `C61_ANSWERS`: collapses a cascaded pure `CondBr` switch chain
    /// (`b0 -> b1 -> ... -> b_{m-1} -> merge`, `m >= 3`) testing `idx == k_i` into a
    /// branchless bitmask shift in `b0` followed by `Br(merge)`.
    fn c61_answers_branch_chains(&mut self) -> bool {
        let nb = self.blocks.len();
        if nb < 4 {
            return false;
        }
        let dl = C61Dom::build(self);
        if dl.order.is_empty() {
            return false;
        }
        let kz = self.c6_compute_known_zeros(&dl.order);
        let kz_of = |m: &Module, v: V| -> u32 {
            if let Some((bits, k)) = m.int_k(v) {
                if bits <= 32 { !(k as u32) } else { 0 }
            } else if let V::Inst(id) = v {
                kz[id as usize]
            } else {
                0
            }
        };

        let mut any_changed = false;
        let mut consumed = vec![false; nb];

        for &head in &dl.order {
            if consumed[head] {
                continue;
            }
            let Some(Term::CondBr(cond0, t0, f0)) = self.blocks[head].term else {
                continue;
            };
            let Some((idx, k0)) = match_icmp_eq_const_i32(self, cond0) else {
                continue;
            };
            if k0 >= 32 || t0 == f0 {
                continue;
            }
            // Expect `t0` to be the shared merge block and `f0` the next dispatch block.
            let merge = t0;
            if self.blocks[merge].phis.is_empty() {
                continue;
            }

            // Walk the dispatch chain `head -> b1 -> b2 -> ... -> last -> merge`.
            let mut chain_blks: Vec<(usize, u32)> = vec![(head, k0)];
            let mut cur = f0;
            let mut fallback_blk = None;
            for _ in 0..31 {
                if cur == merge || cur == head || consumed[cur] {
                    break;
                }
                if dl.preds[cur].len() != 1 || !self.blocks[cur].phis.is_empty() {
                    break;
                }
                // Intermediate dispatch block must contain ONLY the `icmp eq idx, k_i` test!
                let Some(Term::CondBr(c, bt, bf)) = self.blocks[cur].term else {
                    break;
                };
                let V::Inst(cid) = c else { break };
                if self.blocks[cur].body != [cid] {
                    break;
                }
                let Some((ci, ki)) = match_icmp_eq_const_i32(self, c) else {
                    break;
                };
                if ci != idx || ki >= 32 || bt != merge {
                    break;
                }
                chain_blks.push((cur, ki));
                if bf == merge {
                    fallback_blk = Some(cur);
                    break;
                }
                cur = bf;
            }

            let Some(last_blk) = fallback_blk else {
                continue;
            };
            if chain_blks.len() < 3 {
                continue;
            }
            // Verify `merge` only receives edges from blocks in `chain_blks`!
            let chain_set: Vec<usize> = chain_blks.iter().map(|&(b, _)| b).collect();
            if dl.preds[merge].iter().any(|p| !chain_set.contains(p)) {
                continue;
            }

            // Verify every Phi in `merge` has small constant values on all chain edges.
            let merge_phis = self.blocks[merge].phis.clone();
            struct PhiPlan {
                phi_id: u32,
                ty: Ty,
                is_i1: bool,
                arms: Vec<(u32, u32)>,
                default_val: u32,
                bit_width: u32,
                domain: u32,
            }
            let mut plans: Vec<PhiPlan> = Vec::new();
            let mut all_ok = true;

            for &pid in &merge_phis {
                let pty = self.insts[pid as usize].ty;
                let is_i1 = self.int_bits_of(pty) == Some(1);
                let is_i32 = self.int_bits_of(pty) == Some(32);
                if !is_i1 && !is_i32 {
                    all_ok = false;
                    break;
                }
                let Op::Phi(edges) = &self.insts[pid as usize].op else {
                    all_ok = false;
                    break;
                };
                // On `last_blk`, both true and false edges enter `merge`. If they supply
                // different values on `last_blk`, `Phi` edges are ambiguous — require agreement
                // on `last_blk` (or 1 distinct value per block) for 100% soundness.
                let mut arms = Vec::new();
                let mut default_val: Option<u32> = None;
                let mut max_key = 0u32;
                let mut max_val = 0u32;
                for &(b, k) in &chain_blks {
                    let matching: Vec<V> = edges
                        .iter()
                        .filter(|&&(_, from)| from == b)
                        .map(|&(v, _)| v)
                        .collect();
                    if matching.is_empty() {
                        all_ok = false;
                        break;
                    }
                    let first_v = matching[0];
                    if !matching.iter().all(|&v| v == first_v) {
                        all_ok = false;
                        break;
                    }
                    let Some((_, kv)) = self.int_k(first_v) else {
                        all_ok = false;
                        break;
                    };
                    let v32 = kv as u32;
                    if b == last_blk {
                        default_val = Some(v32);
                    }
                    arms.push((k, v32));
                    max_key = max_key.max(k);
                    max_val = max_val.max(v32);
                }
                if !all_ok {
                    break;
                }
                let Some(def) = default_val else {
                    all_ok = false;
                    break;
                };
                let Some(bw) = (if is_i1 {
                    Some(1)
                } else {
                    packed_bit_width(max_val)
                }) else {
                    all_ok = false;
                    break;
                };
                let max_dom = 32 / bw;
                if max_key >= max_dom {
                    all_ok = false;
                    break;
                }
                let domain = (max_key + 1).next_power_of_two().min(max_dom);
                plans.push(PhiPlan {
                    phi_id: pid,
                    ty: pty,
                    is_i1,
                    arms,
                    default_val: def,
                    bit_width: bw,
                    domain,
                });
            }

            if !all_ok || plans.is_empty() {
                continue;
            }

            let i32_ty = self.int(32);
            let i1_ty = self.int(1);
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];

            for plan in plans {
                let elem_mask = (1u32 << plan.bit_width) - 1;
                let mut packed = 0u32;
                for slot in 0..plan.domain {
                    let v = plan
                        .arms
                        .iter()
                        .find(|&&(k, _)| k == slot)
                        .map_or(plan.default_val, |&(_, v)| v)
                        & elem_mask;
                    packed |= v << (slot * plan.bit_width);
                }
                let proven = (!kz_of(self, idx)) < plan.domain;
                let packed_v = self.i32(packed);
                let mask_v = self.i32(elem_mask);

                let clamped = if proven {
                    idx
                } else {
                    let dm = self.i32(plan.domain - 1);
                    self.bin(head, Bin::And, idx, dm)
                };
                let bit_pos = if plan.bit_width == 1 {
                    clamped
                } else {
                    let sh = self.i32(plan.bit_width.trailing_zeros());
                    self.bin(head, Bin::Shl, clamped, sh)
                };
                let shr = self.bin(head, Bin::LShr, packed_v, bit_pos);
                let ext = self.bin(head, Bin::And, shr, mask_v);
                let raw = if plan.is_i1 {
                    let z = self.i32(0);
                    self.cmp(head, pred::NE, ext, z)
                } else {
                    ext
                };
                let final_v = if proven {
                    raw
                } else {
                    let lim = self.i32(plan.domain);
                    let lt = self.cmp(head, pred::IULT, idx, lim);
                    let def_v = if plan.is_i1 {
                        self.bool(plan.default_val != 0)
                    } else {
                        self.i32(plan.default_val)
                    };
                    self.select(head, lt, raw, def_v)
                };
                let _ = (i32_ty, i1_ty, plan.ty);
                repl[plan.phi_id as usize] = Some(final_v);
            }

            // Redirect `head -> Br(merge)` and clear dead intermediate dispatch blocks.
            self.blocks[head].term = Some(Term::Br(merge));
            for &(b, _) in &chain_blks[1..] {
                consumed[b] = true;
                self.blocks[b].body.clear();
                self.blocks[b].term = None;
            }
            consumed[head] = true;
            consumed[merge] = true;
            repl.resize(self.insts.len(), None);
            self.apply_replacements(&repl);
            any_changed = true;
        }
        any_changed
    }

    // =========================================================================
    // PASS C61-2 (`shared_rays`): Reuse Single RayQuery Across Non-Overlapping Traces
    // =========================================================================

    /// Reuses a single `dx.op.allocateRayQuery` local across strictly non-overlapping
    /// ray-trace lifetimes proven by backward CFG liveness + graph coloring.
    pub(crate) fn c61_shared_rays(&mut self) -> bool {
        let nb = self.blocks.len();
        let n = self.insts.len();
        if nb == 0 || n == 0 {
            return false;
        }
        let cfg = self.forward_cfg();
        if cfg.rpo.is_empty() {
            return false;
        }

        // Collect all reachable `dx.op.allocateRayQuery` (opcode 178) candidates.
        struct RqInfo {
            inst_id: u32,
            blk: usize,
            alloc_flags: u32,
        }
        let mut rqs: Vec<RqInfo> = Vec::new();
        let mut rq_index: FastMap<u32, usize> = FastMap::default();
        for &bi in &cfg.rpo {
            for &id in &self.blocks[bi].body {
                if let Op::Call(fid, args) = &self.insts[id as usize].op
                    && self.funcs[*fid as usize].name == "dx.op.allocateRayQuery"
                    && args.len() == 2
                    && self.int_k(args[0]).is_some_and(|(_, c)| c == 178)
                    && let Some((_, af)) = self.int_k(args[1])
                {
                    let idx = rqs.len();
                    if idx >= MAX_C61_RAY_QUERIES {
                        break;
                    }
                    rq_index.insert(id, idx);
                    rqs.push(RqInfo {
                        inst_id: id,
                        blk: bi,
                        alloc_flags: af as u32,
                    });
                }
            }
        }
        if rqs.len() < 2 {
            return false;
        }

        // Verify every use of each candidate `rq` is exclusively a `dx.op.rayQuery_*` call
        // as operand 1 (never escaped into a `Phi`, `Select`, or non-RT op).
        let mut escaped = vec![false; rqs.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                let op = &self.insts[id as usize].op;
                if let Op::Call(fid, args) = op
                    && self.funcs[*fid as usize]
                        .name
                        .starts_with("dx.op.rayQuery_")
                {
                    for (ai, &a) in args.iter().enumerate() {
                        if ai != 1
                            && let V::Inst(src) = a
                            && let Some(&ri) = rq_index.get(&src)
                        {
                            escaped[ri] = true;
                        }
                    }
                    continue;
                }
                for_each_operand(op, |v| {
                    if let V::Inst(src) = v
                        && let Some(&ri) = rq_index.get(&src)
                    {
                        escaped[ri] = true;
                    }
                });
            }
        }

        // Backward CFG liveness over the `R <= 64` RayQuery locals:
        // - `rayQuery_TraceRayInline(179, rq, ...)` is a DEF (starts a fresh trace; kills
        //   earlier liveness of `rq` going backward, and interferes with any other live `rq2`).
        // - Every other `rayQuery_*(..., rq, ...)` is a USE of `rq`.
        let mut live_in = vec![0u64; nb];
        let mut live_out = vec![0u64; nb];

        for _ in 0..32 {
            let mut changed = false;
            for &bi in cfg.rpo.iter().rev() {
                let mut out_mask = 0u64;
                for &succ in successors(self.blocks[bi].term).iter() {
                    out_mask |= live_in[succ];
                }
                if out_mask != live_out[bi] {
                    live_out[bi] = out_mask;
                    changed = true;
                }
                let mut cur = out_mask;
                for &id in self.blocks[bi].body.iter().rev() {
                    if let Op::Call(fid, args) = &self.insts[id as usize].op
                        && self.funcs[*fid as usize]
                            .name
                            .starts_with("dx.op.rayQuery_")
                        && let Some(&V::Inst(rq_id)) = args.get(1)
                        && let Some(&ri) = rq_index.get(&rq_id)
                    {
                        let bit = 1u64 << ri;
                        let is_trace = self.funcs[*fid as usize].name
                            == "dx.op.rayQuery_TraceRayInline"
                            && self.int_k(args[0]).is_some_and(|(_, c)| c == 179);
                        if is_trace {
                            cur &= !bit;
                        } else {
                            cur |= bit;
                        }
                    }
                }
                if cur != live_in[bi] {
                    live_in[bi] = cur;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // Build exact symmetric interference bitmatrix.
        let mut interfere = vec![0u64; rqs.len()];
        let all_mask = if rqs.len() == 64 {
            u64::MAX
        } else {
            (1u64 << rqs.len()) - 1
        };
        for (ri, &esc) in escaped.iter().enumerate() {
            if esc || (live_in[0] & (1u64 << ri)) != 0 {
                // Escaped or read before trace: conservatively interfere with all others.
                interfere[ri] = all_mask & !(1u64 << ri);
            }
        }
        let add_pair = |interfere: &mut [u64], a: usize, mask: u64| {
            let mut m = mask & !(1u64 << a);
            interfere[a] |= m;
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                interfere[b] |= 1u64 << a;
                m &= m - 1;
            }
        };

        for &bi in &cfg.rpo {
            let mut cur = live_out[bi];
            // Pairwise interfere everything simultaneously live at block exit.
            let mut m = cur;
            while m != 0 {
                let a = m.trailing_zeros() as usize;
                add_pair(&mut interfere, a, cur);
                m &= m - 1;
            }
            for &id in self.blocks[bi].body.iter().rev() {
                if let Op::Call(fid, args) = &self.insts[id as usize].op
                    && self.funcs[*fid as usize]
                        .name
                        .starts_with("dx.op.rayQuery_")
                    && let Some(&V::Inst(rq_id)) = args.get(1)
                    && let Some(&ri) = rq_index.get(&rq_id)
                {
                    let bit = 1u64 << ri;
                    let is_trace = self.funcs[*fid as usize].name
                        == "dx.op.rayQuery_TraceRayInline"
                        && self.int_k(args[0]).is_some_and(|(_, c)| c == 179);
                    // At BOTH TraceRayInline and any use, `ri` interferes with all other live queries!
                    add_pair(&mut interfere, ri, cur);
                    if is_trace {
                        cur &= !bit;
                    } else {
                        cur |= bit;
                    }
                }
            }
        }

        // Greedy graph coloring (preferring matching `alloc_flags` first).
        let mut color = vec![usize::MAX; rqs.len()];
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for i in 0..rqs.len() {
            if escaped[i] {
                color[i] = groups.len();
                groups.push(vec![i]);
                continue;
            }
            // Prefer a compatible group with identical `alloc_flags`, else any non-interfering group.
            let mut chosen: Option<usize> = None;
            for pass_exact in [true, false] {
                for (gi, members) in groups.iter().enumerate() {
                    if members.iter().any(|&m| escaped[m]) {
                        continue;
                    }
                    if pass_exact && rqs[members[0]].alloc_flags != rqs[i].alloc_flags {
                        continue;
                    }
                    let conflicts = members.iter().any(|&m| (interfere[i] & (1u64 << m)) != 0);
                    if !conflicts {
                        chosen = Some(gi);
                        break;
                    }
                }
                if chosen.is_some() {
                    break;
                }
            }
            if let Some(gi) = chosen {
                color[i] = gi;
                groups[gi].push(i);
            } else {
                color[i] = groups.len();
                groups.push(vec![i]);
            }
        }

        if groups.len() == rqs.len() {
            return false;
        }

        let i32_ty = self.int(32);
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut trace_flag_inserts: Vec<(usize, u32, u32)> = Vec::new();
        let mut moved_leaders: Vec<(usize, u32)> = Vec::new();

        for members in &groups {
            if members.len() < 2 {
                continue;
            }
            let leader_idx = members[0];
            let leader_id = rqs[leader_idx].inst_id;
            let leader_blk = rqs[leader_idx].blk;
            let common_flags = members
                .iter()
                .fold(u32::MAX, |acc, &mi| acc & rqs[mi].alloc_flags);
            let common_v = self.i32(common_flags);

            // Update leader's static `allocateRayQuery` flags to `common_flags`.
            if let Op::Call(_, args) = &mut self.insts[leader_id as usize].op {
                args[1] = common_v;
            }
            // Hoist leader to block 0 so it strictly dominates every member trace site.
            if leader_blk != 0 {
                moved_leaders.push((leader_blk, leader_id));
            }

            // Record per-member extra static flags to OR into `TraceRayInline`'s `args[3]`.
            let mut extra_by_rq: FastMap<u32, u32> = FastMap::default();
            for &mi in members {
                let extra = rqs[mi].alloc_flags & !common_flags;
                if extra != 0 {
                    extra_by_rq.insert(rqs[mi].inst_id, extra);
                }
                if mi != leader_idx {
                    repl[rqs[mi].inst_id as usize] = Some(V::Inst(leader_id));
                }
            }

            if !extra_by_rq.is_empty() {
                for &bi in &cfg.rpo {
                    let body_ids = self.blocks[bi].body.clone();
                    for id in body_ids {
                        let extra_opt = match &self.insts[id as usize].op {
                            Op::Call(fid, args)
                                if self.funcs[*fid as usize].name
                                    == "dx.op.rayQuery_TraceRayInline"
                                    && args.len() >= 4
                                    && self.int_k(args[0]).is_some_and(|(_, c)| c == 179) =>
                            {
                                match args[1] {
                                    V::Inst(rq_id) => {
                                        extra_by_rq.get(&rq_id).copied().map(|ex| (ex, args[3]))
                                    }
                                    _ => None,
                                }
                            }
                            _ => None,
                        };
                        if let Some((extra, cur_flags)) = extra_opt {
                            let new_flags = if let Some((32, k)) = self.int_k(cur_flags) {
                                self.i32((k as u32) | extra)
                            } else {
                                let ex_v = self.i32(extra);
                                let or_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i32_ty,
                                    op: Op::Bin(Bin::Or, cur_flags, ex_v),
                                });
                                trace_flag_inserts.push((bi, id, or_id));
                                V::Inst(or_id)
                            };
                            if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                                args[3] = new_flags;
                            }
                        }
                    }
                }
            }
        }

        // Move hoisted leader `allocateRayQuery` calls to entry block start.
        for (old_blk, leader_id) in moved_leaders {
            self.blocks[old_blk].body.retain(|&id| id != leader_id);
            self.blocks[0].body.insert(0, leader_id);
        }
        self.c6_splice_before(trace_flag_inserts);
        repl.resize(self.insts.len(), None);
        self.apply_replacements(&repl);
        true
    }

    // =========================================================================
    // PASS C61-3 (`late_lines`): Occupancy-Aware Pure-Math Sinking
    // =========================================================================

    /// Bottom-up occupancy-aware sinking of pure side-effect-free ALU instructions
    /// across branches/loops to the LCA of their uses (`loop_depth[lca] <= loop_depth[def]`,
    /// `new_live_operands <= 1`) and intra-block past high-latency stalls.
    pub(crate) fn c61_late_lines(&mut self) -> bool {
        let nb = self.blocks.len();
        let n = self.insts.len();
        if nb == 0 || n == 0 {
            return false;
        }
        let dl = C61Dom::build(self);
        if dl.order.is_empty() {
            return false;
        }

        let mut inst_block = vec![usize::MAX; n];
        let mut uses: Vec<Vec<(usize, u32, bool)>> = vec![Vec::new(); n]; // (use_blk, user_id, is_phi)
        let mut term_uses: Vec<Vec<usize>> = vec![Vec::new(); n];

        for &bi in &dl.order {
            for &p in &self.blocks[bi].phis {
                inst_block[p as usize] = bi;
                if let Op::Phi(edges) = &self.insts[p as usize].op {
                    for &(val, pred_blk) in edges {
                        if let V::Inst(src) = val {
                            uses[src as usize].push((pred_blk, p, true));
                        }
                    }
                }
            }
            for &id in &self.blocks[bi].body {
                inst_block[id as usize] = bi;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        uses[src as usize].push((bi, id, false));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term {
                term_uses[c as usize].push(bi);
            }
        }

        // Compute which VGPR values are already used inside each block (fast occupancy proxy).
        let mut blk_operands: Vec<FastMap<u32, ()>> = vec![FastMap::default(); nb];
        for &bi in &dl.order {
            for &id in &self.blocks[bi].body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        blk_operands[bi].insert(src, ());
                    }
                });
            }
        }

        let mut any_changed = false;

        // Phase A: Cross-block bottom-up LCA sinking (never into a deeper loop!).
        for &def_blk in dl.order.iter().rev() {
            let body_rev: Vec<u32> = self.blocks[def_blk].body.iter().copied().rev().collect();
            for id in body_rev {
                if !is_pure_sinkable_math(self, id) {
                    continue;
                }
                if vgpr_weight_of_type(self, self.insts[id as usize].ty) == 0 {
                    continue;
                }
                let u_list = &uses[id as usize];
                let t_list = &term_uses[id as usize];
                if u_list.is_empty() && t_list.is_empty() {
                    continue;
                }
                let mut lca_blk = None;
                let mut all_valid = true;
                for &(ub, _, _) in u_list {
                    if ub >= nb || dl.tin[ub] == 0 {
                        all_valid = false;
                        break;
                    }
                    lca_blk = Some(match lca_blk {
                        None => ub,
                        Some(cur) => dl.lca(cur, ub),
                    });
                }
                for &tb in t_list {
                    if tb >= nb || dl.tin[tb] == 0 {
                        all_valid = false;
                        break;
                    }
                    lca_blk = Some(match lca_blk {
                        None => tb,
                        Some(cur) => dl.lca(cur, tb),
                    });
                }
                let Some(target) = lca_blk else { continue };
                if !all_valid || target == def_blk || !dl.dominates(def_blk, target) {
                    continue;
                }
                // STRICT LICM GUARD: never sink into a deeper loop than `def_blk`!
                if dl.loop_depth[target] > dl.loop_depth[def_blk] {
                    continue;
                }

                // Occupancy guard: count distinct VGPR operands NOT already live at `target`.
                let mut new_vgpr_ops = 0usize;
                let mut seen_ops = [u32::MAX; 4];
                let mut n_seen = 0usize;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && vgpr_weight_of_type(self, self.insts[src as usize].ty) > 0
                        && !seen_ops[..n_seen].contains(&src)
                    {
                        if n_seen < seen_ops.len() {
                            seen_ops[n_seen] = src;
                            n_seen += 1;
                        }
                        if !blk_operands[target].contains_key(&src) {
                            new_vgpr_ops += 1;
                        }
                    }
                });
                if new_vgpr_ops > 1 {
                    continue;
                }

                // Move `id` from `def_blk` to the start of `target.body`.
                if let Some(pos) = self.blocks[def_blk].body.iter().position(|&x| x == id) {
                    self.blocks[def_blk].body.remove(pos);
                    self.blocks[target].body.insert(0, id);
                    inst_block[id as usize] = target;
                    // Update `uses` of `id`'s operands so bottom-up chain sinking can follow!
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(src) = v {
                            blk_operands[target].insert(src, ());
                            for entry in &mut uses[src as usize] {
                                if !entry.2 && entry.1 == id {
                                    entry.0 = target;
                                }
                            }
                        }
                    });
                    any_changed = true;
                }
            }
        }

        // Phase B: Intra-block sinking of pure ALU across high-latency loads/ray-queries/barriers.
        for &bi in &dl.order {
            let len = self.blocks[bi].body.len();
            if len < 4 {
                continue;
            }
            let mut pos_of: FastMap<u32, usize> = FastMap::default();
            for (idx, &id) in self.blocks[bi].body.iter().enumerate() {
                pos_of.insert(id, idx);
            }
            let mut moved_any_in_blk = false;
            let snapshot: Vec<u32> = self.blocks[bi].body.iter().copied().rev().collect();
            for id in snapshot {
                if !is_pure_sinkable_math(self, id) {
                    continue;
                }
                if vgpr_weight_of_type(self, self.insts[id as usize].ty) == 0 {
                    continue;
                }
                // Only sink intra-block if ALL uses are in `bi` (or term of `bi`).
                let mut first_use_pos = usize::MAX;
                let mut all_in_bi = true;
                for &(ub, uid, is_phi) in &uses[id as usize] {
                    if is_phi || ub != bi {
                        all_in_bi = false;
                        break;
                    }
                    if let Some(&up) = pos_of.get(&uid) {
                        first_use_pos = first_use_pos.min(up);
                    }
                }
                if !all_in_bi {
                    continue;
                }
                if term_uses[id as usize].contains(&bi) {
                    first_use_pos = first_use_pos.min(self.blocks[bi].body.len());
                } else if !term_uses[id as usize].is_empty() {
                    continue;
                }
                let Some(&cur_pos) = pos_of.get(&id) else {
                    continue;
                };
                if first_use_pos == usize::MAX || first_use_pos <= cur_pos + 1 {
                    continue;
                }
                let slice_end = first_use_pos.min(self.blocks[bi].body.len());
                let crosses_stall = self.blocks[bi].body[cur_pos + 1..slice_end]
                    .iter()
                    .any(|&mid| is_long_latency_inst(self, mid));
                if !crosses_stall {
                    continue;
                }
                // Count how many VGPR operands are NOT already used at or after `first_use_pos`.
                let mut new_after_stall = 0usize;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && vgpr_weight_of_type(self, self.insts[src as usize].ty) > 0
                    {
                        let already_live_after =
                            uses[src as usize].iter().any(|&(ub, uid, is_p)| {
                                uid != id
                                    && (is_p
                                        || ub != bi
                                        || pos_of.get(&uid).is_some_and(|&up| up >= slice_end))
                            }) || !term_uses[src as usize].is_empty();
                        if !already_live_after {
                            new_after_stall += 1;
                        }
                    }
                });
                if new_after_stall > 1 {
                    continue;
                }
                self.blocks[bi].body.remove(cur_pos);
                let insert_at = slice_end - 1;
                self.blocks[bi].body.insert(insert_at, id);
                pos_of.clear();
                for (idx, &x) in self.blocks[bi].body.iter().enumerate() {
                    pos_of.insert(x, idx);
                }
                moved_any_in_blk = true;
            }
            any_changed |= moved_any_in_blk;
        }

        any_changed
    }

    // =========================================================================
    // PASS C61-4 (`again`): Consecutive Identical-Condition `if` Fusion
    // =========================================================================

    /// Fuses consecutive conditionals testing the exact same condition `cond`
    /// (`if (cond) { A } [M] if (cond) { B }` -> `if (cond) { A; B }`) when
    /// intervening instructions `M` can safely move before `head1` or after `merge2`
    /// without spiking VGPR pressure.
    pub(crate) fn c61_again(&mut self) -> bool {
        let nb = self.blocks.len();
        if nb < 4 {
            return false;
        }
        if self.estimate_peak_vgprs() > MAX_C61_AGAIN_VGPRS {
            return false;
        }
        let dl = C61Dom::build(self);
        if dl.order.is_empty() {
            return false;
        }
        let effects = self.effects();
        let ro_cat = self.build_readonly_catalog();

        let mut inst_block = vec![usize::MAX; self.insts.len()];
        for &bi in &dl.order {
            for &p in &self.blocks[bi].phis {
                inst_block[p as usize] = bi;
            }
            for &id in &self.blocks[bi].body {
                inst_block[id as usize] = bi;
            }
        }

        let blk_has_write_or_bar = |m: &Module, bi: usize| -> bool {
            m.blocks[bi].body.iter().any(|&id| {
                if let Op::Call(c, _) = m.insts[id as usize].op
                    && is_barrier_call(m, c)
                {
                    return true;
                }
                m.class(id, |f| effects[f]) == opt::Effect::Writes
            })
        };

        let is_movable_pure_or_ro = |m: &Module, id: u32, arm_writes: bool| -> bool {
            match &m.insts[id as usize].op {
                Op::Bin(op, ..) => !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem),
                Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
                Op::Call(fid, args) => {
                    if is_c6_pure_alu_call(m, *fid, args) {
                        return true;
                    }
                    let name = m.funcs[*fid as usize].name.as_str();
                    if name.starts_with("dx.op.cbufferLoadLegacy.") {
                        return true;
                    }
                    !arm_writes && m.is_readonly_buf_load(id, &ro_cat)
                }
                _ => false,
            }
        };

        let mut any_changed = false;
        let mut modified_blks = vec![false; nb];

        for &head1 in &dl.order {
            if modified_blks[head1] {
                continue;
            }
            let Some(Term::CondBr(cond1, raw_t1, raw_f1)) = self.blocks[head1].term else {
                continue;
            };
            if raw_t1 == raw_f1 || raw_t1 == head1 || raw_f1 == head1 {
                continue;
            }

            // Identify shape of conditional 1:
            //   Two-sided:  head1 -> (t1, f1) -> merge1
            //   One-sidedT: head1 -> (t1, merge1) with t1 -> merge1
            //   One-sidedF: head1 -> (merge1, f1) with f1 -> merge1
            let (t1_opt, f1_opt, merge1) =
                match (self.blocks[raw_t1].term, self.blocks[raw_f1].term) {
                    (Some(Term::Br(mt)), Some(Term::Br(mf)))
                        if mt == mf
                            && dl.preds[raw_t1] == [head1]
                            && dl.preds[raw_f1] == [head1]
                            && self.blocks[raw_t1].phis.is_empty()
                            && self.blocks[raw_f1].phis.is_empty() =>
                    {
                        (Some(raw_t1), Some(raw_f1), mt)
                    }
                    (Some(Term::Br(mt)), _)
                        if mt == raw_f1
                            && dl.preds[raw_t1] == [head1]
                            && self.blocks[raw_t1].phis.is_empty() =>
                    {
                        (Some(raw_t1), None, raw_f1)
                    }
                    (_, Some(Term::Br(mf)))
                        if mf == raw_t1
                            && dl.preds[raw_f1] == [head1]
                            && self.blocks[raw_f1].phis.is_empty() =>
                    {
                        (None, Some(raw_f1), raw_t1)
                    }
                    _ => continue,
                };

            if merge1 == head1 || modified_blks[merge1] {
                continue;
            }
            if t1_opt.is_some_and(|b| modified_blks[b]) || f1_opt.is_some_and(|b| modified_blks[b])
            {
                continue;
            }
            // Verify `merge1` has exactly the 2 incoming edges from conditional 1.
            let expected_p1_t = t1_opt.unwrap_or(head1);
            let expected_p1_f = f1_opt.unwrap_or(head1);
            if dl.preds[merge1].len() != 2
                || !dl.preds[merge1].contains(&expected_p1_t)
                || !dl.preds[merge1].contains(&expected_p1_f)
            {
                continue;
            }

            // Inspect conditional 2 at the end of `merge1`.
            let Some(Term::CondBr(cond2, raw_t2, raw_f2)) = self.blocks[merge1].term else {
                continue;
            };
            if raw_t2 == raw_f2 || raw_t2 == merge1 || raw_f2 == merge1 {
                continue;
            }
            let (same_polarity, flipped) = if cond2 == cond1 {
                (true, false)
            } else if is_i1_not(self, cond2) == Some(cond1) || is_i1_not(self, cond1) == Some(cond2)
            {
                (true, true)
            } else if let (V::Inst(c1), V::Inst(c2)) = (cond1, cond2)
                && let (Op::Cmp(p1, a1, b1), Op::Cmp(p2, a2, b2)) = (
                    self.insts[c1 as usize].op.clone(),
                    self.insts[c2 as usize].op.clone(),
                )
                && a1 == a2
                && b1 == b2
            {
                if p1 == p2 {
                    (true, false)
                } else {
                    let int_complement = matches!(
                        (p1, p2),
                        (pred::EQ, pred::NE)
                            | (pred::NE, pred::EQ)
                            | (pred::IULT, pred::IUGE)
                            | (pred::IUGE, pred::IULT)
                            | (pred::IULE, pred::IUGT)
                            | (pred::IUGT, pred::IULE)
                            | (pred::SLT, pred::SGE)
                            | (pred::SGE, pred::SLT)
                            | (pred::SLE, pred::SGT)
                            | (pred::SGT, pred::SLE)
                    );
                    (int_complement, int_complement)
                }
            } else {
                (false, false)
            };
            if !same_polarity {
                continue;
            }
            let (cand_t2, cand_f2) = if flipped {
                (raw_f2, raw_t2)
            } else {
                (raw_t2, raw_f2)
            };

            let (t2_opt, f2_opt, merge2) =
                match (self.blocks[cand_t2].term, self.blocks[cand_f2].term) {
                    (Some(Term::Br(mt)), Some(Term::Br(mf)))
                        if mt == mf
                            && dl.preds[cand_t2] == [merge1]
                            && dl.preds[cand_f2] == [merge1]
                            && self.blocks[cand_t2].phis.is_empty()
                            && self.blocks[cand_f2].phis.is_empty() =>
                    {
                        (Some(cand_t2), Some(cand_f2), mt)
                    }
                    (Some(Term::Br(mt)), _)
                        if mt == cand_f2
                            && dl.preds[cand_t2] == [merge1]
                            && self.blocks[cand_t2].phis.is_empty() =>
                    {
                        (Some(cand_t2), None, cand_f2)
                    }
                    (_, Some(Term::Br(mf)))
                        if mf == cand_t2
                            && dl.preds[cand_f2] == [merge1]
                            && self.blocks[cand_f2].phis.is_empty() =>
                    {
                        (None, Some(cand_f2), cand_t2)
                    }
                    _ => continue,
                };

            if merge2 == merge1
                || merge2 == head1
                || modified_blks[merge2]
                || t2_opt.is_some_and(|b| modified_blks[b])
                || f2_opt.is_some_and(|b| modified_blks[b])
            {
                continue;
            }
            let expected_p2_t = t2_opt.unwrap_or(merge1);
            let expected_p2_f = f2_opt.unwrap_or(merge1);
            if dl.preds[merge2].len() != 2
                || !dl.preds[merge2].contains(&expected_p2_t)
                || !dl.preds[merge2].contains(&expected_p2_f)
            {
                continue;
            }

            // Require at least one matching active arm to merge cleanly (avoid degenerate 1-sided flip without shared arm unless both have matching sides).
            let m_body = &self.blocks[merge1].body;
            let m_phis = &self.blocks[merge1].phis;
            if m_body.len() > MAX_C61_AGAIN_BETWEEN || m_phis.len() > MAX_C61_AGAIN_PHIS {
                continue;
            }
            let combined_insts = t1_opt.map_or(0, |b| self.blocks[b].body.len())
                + f1_opt.map_or(0, |b| self.blocks[b].body.len())
                + t2_opt.map_or(0, |b| self.blocks[b].body.len())
                + f2_opt.map_or(0, |b| self.blocks[b].body.len());
            if combined_insts > MAX_C61_AGAIN_COMBINED {
                continue;
            }

            // Partition intervening `merge1.body` into `hoist_pre` (to end of `head1`)
            // and `sink_post` (to start of `merge2`).
            let arm1_writes = t1_opt.is_some_and(|b| blk_has_write_or_bar(self, b))
                || f1_opt.is_some_and(|b| blk_has_write_or_bar(self, b));
            let arm2_writes = t2_opt.is_some_and(|b| blk_has_write_or_bar(self, b))
                || f2_opt.is_some_and(|b| blk_has_write_or_bar(self, b));

            // Collect values referenced inside `t2`, `f2`, and `merge2.phis`.
            let mut used_in_cond2: FastMap<u32, ()> = FastMap::default();
            for b in [t2_opt, f2_opt].into_iter().flatten() {
                for &id in &self.blocks[b].body {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(src) = v {
                            used_in_cond2.insert(src, ());
                        }
                    });
                }
            }
            for &pid in &self.blocks[merge2].phis {
                for_each_operand(&self.insts[pid as usize].op, |v| {
                    if let V::Inst(src) = v {
                        used_in_cond2.insert(src, ());
                    }
                });
            }

            let mut hoist_pre: Vec<u32> = Vec::new();
            let mut sink_post: Vec<u32> = Vec::new();
            let mut partition_ok = true;
            for &mid in m_body {
                // Skip pure `Xor(cond1, true)` if it was only used to invert `cond2`.
                let mut ops_dom_head1 = true;
                for_each_operand(&self.insts[mid as usize].op, |v| {
                    if let V::Inst(src) = v {
                        let sb = inst_block[src as usize];
                        let in_pre = hoist_pre.contains(&src);
                        if !in_pre && (sb == usize::MAX || !dl.dominates(sb, head1)) {
                            ops_dom_head1 = false;
                        }
                    }
                });
                if ops_dom_head1 && is_movable_pure_or_ro(self, mid, arm1_writes) {
                    hoist_pre.push(mid);
                } else if !used_in_cond2.contains_key(&mid)
                    && is_movable_pure_or_ro(self, mid, arm2_writes)
                {
                    sink_post.push(mid);
                } else {
                    partition_ok = false;
                    break;
                }
            }
            if !partition_ok {
                continue;
            }
            // Ensure no `hoist_pre` depends on any `sink_post` (already enforced by `ops_dom_head1`).

            // Map each `merge1` Phi to its `(true_val, false_val)` arm values.
            let mut phi_arms: FastMap<u32, (V, V)> = FastMap::default();
            let mut phis_ok = true;
            for &pid in m_phis {
                let Op::Phi(edges) = &self.insts[pid as usize].op else {
                    phis_ok = false;
                    break;
                };
                let vt = edges
                    .iter()
                    .find(|&&(_, p)| p == expected_p1_t)
                    .map(|&(v, _)| v);
                let vf = edges
                    .iter()
                    .find(|&&(_, p)| p == expected_p1_f)
                    .map(|&(v, _)| v);
                match (vt, vf) {
                    (Some(a), Some(b)) => {
                        phi_arms.insert(pid, (a, b));
                    }
                    _ => {
                        phis_ok = false;
                        break;
                    }
                }
            }
            if !phis_ok {
                continue;
            }

            // Perform the fusion!
            // 1. Move `hoist_pre` to `head1.body` and `sink_post` to start of `merge2.body`.
            self.blocks[head1].body.extend(hoist_pre.iter().copied());
            for &sid in sink_post.iter().rev() {
                self.blocks[merge2].body.insert(0, sid);
            }

            // 2. Rewrite uses of `merge1.phis` inside `t2` -> `vt`, inside `f2` -> `vf`.
            if let Some(t2) = t2_opt {
                for &id in &self.blocks[t2].body {
                    rewrite_operands(&mut self.insts[id as usize].op, |v| match v {
                        V::Inst(src) => phi_arms.get(&src).map_or(v, |&(vt, _)| vt),
                        _ => v,
                    });
                }
            }
            if let Some(f2) = f2_opt {
                for &id in &self.blocks[f2].body {
                    rewrite_operands(&mut self.insts[id as usize].op, |v| match v {
                        V::Inst(src) => phi_arms.get(&src).map_or(v, |&(_, vf)| vf),
                        _ => v,
                    });
                }
            }

            // 3. Fuse true arm (`t1` + `t2`) and false arm (`f1` + `f2`).
            let final_t_pred = match (t1_opt, t2_opt) {
                (Some(t1), Some(t2)) => {
                    let t2_body = std::mem::take(&mut self.blocks[t2].body);
                    self.blocks[t1].body.extend(t2_body);
                    self.blocks[t1].term = Some(Term::Br(merge2));
                    self.blocks[t2].term = None;
                    t1
                }
                (Some(t1), None) => {
                    self.blocks[t1].term = Some(Term::Br(merge2));
                    t1
                }
                (None, Some(t2)) => {
                    // `head1` directly branches to `t2` on true.
                    t2
                }
                (None, None) => head1,
            };

            let final_f_pred = match (f1_opt, f2_opt) {
                (Some(f1), Some(f2)) => {
                    let f2_body = std::mem::take(&mut self.blocks[f2].body);
                    self.blocks[f1].body.extend(f2_body);
                    self.blocks[f1].term = Some(Term::Br(merge2));
                    self.blocks[f2].term = None;
                    f1
                }
                (Some(f1), None) => {
                    self.blocks[f1].term = Some(Term::Br(merge2));
                    f1
                }
                (None, Some(f2)) => f2,
                (None, None) => head1,
            };

            let next_t_target = t1_opt.or(t2_opt).unwrap_or(merge2);
            let next_f_target = f1_opt.or(f2_opt).unwrap_or(merge2);
            self.blocks[head1].term = Some(Term::CondBr(cond1, next_t_target, next_f_target));

            // 4. Update `merge2.phis` incoming edges and relocate `merge1.phis` into `merge2.phis`.
            let existing_m2_phis = self.blocks[merge2].phis.clone();
            for pid in existing_m2_phis {
                if let Op::Phi(edges) = &mut self.insts[pid as usize].op {
                    for (val, from) in edges.iter_mut() {
                        if *from == expected_p2_t {
                            *from = final_t_pred;
                            if let V::Inst(src) = *val
                                && let Some(&(vt, _)) = phi_arms.get(&src)
                            {
                                *val = vt;
                            }
                        } else if *from == expected_p2_f {
                            *from = final_f_pred;
                            if let V::Inst(src) = *val
                                && let Some(&(_, vf)) = phi_arms.get(&src)
                            {
                                *val = vf;
                            }
                        }
                    }
                }
            }
            let moved_m1_phis = std::mem::take(&mut self.blocks[merge1].phis);
            for pid in moved_m1_phis {
                let (vt, vf) = phi_arms[&pid];
                self.insts[pid as usize].op = Op::Phi(vec![(vt, final_t_pred), (vf, final_f_pred)]);
                self.blocks[merge2].phis.push(pid);
            }

            self.blocks[merge1].body.clear();
            self.blocks[merge1].term = None;

            modified_blks[head1] = true;
            modified_blks[merge1] = true;
            modified_blks[merge2] = true;
            for b in [t1_opt, f1_opt, t2_opt, f2_opt].into_iter().flatten() {
                modified_blks[b] = true;
            }
            any_changed = true;
        }

        any_changed
    }

    // =========================================================================
    // PASS C61-5 (`folds`): Bit-Exact Select Factoring, Simplification & Sign-Bit Folds
    // =========================================================================

    /// Strictly non-expanding / net-reducing `Select` and sign-fold compression (100%
    /// IEEE-754 bit-exact across NVIDIA and AMD):
    /// 1. Canonicalizes `Select(!c, t, f) -> Select(c, f, t)`, collapses redundant nested
    ///    same-condition `Select` trees, and simplifies integer `Select(x == k, k, x) -> x`.
    /// 2. Factors identical pure non-trapping `Bin`, `Cast`, and `dx.op.*` ALU calls
    ///    duplicated across both arms of a `Select` (`Select(c, op(x, a), op(x, b)) ->
    ///    op(x, Select(c, a, b))`), strictly saving `-1` instruction (and halving FMA/SFU
    ///    calls) whenever both arm ops are single-use in the same block.
    /// 3. Folds octahedral sign-bit selects (`x >= 0 ? x : -x -> FAbs(x)` under `nsz`, or
    ///    sign-bit XOR strictly when `emitted_ops < dead_ops`).
    pub(crate) fn c61_folds(&mut self) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let reached = self.reached();
        let mut uses = vec![0u32; n];
        let mut inst_block = vec![usize::MAX; n];
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                inst_block[id as usize] = bi;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        uses[src as usize] = uses[src as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                uses[c as usize] = uses[c as usize].saturating_add(1);
            }
        }

        let is_dxil_selectable = |m: &Module, ty: Ty| -> bool {
            matches!(
                m.types[ty.0 as usize],
                TypeDef::Int(1 | 16 | 32 | 64) | TypeDef::Half | TypeDef::Float | TypeDef::Double
            )
        };
        let is_pure_factor_bin = |m: &Module, op: Bin, ty: Ty| -> bool {
            match op {
                Bin::Add
                | Bin::Sub
                | Bin::Mul
                | Bin::And
                | Bin::Or
                | Bin::Xor
                | Bin::Shl
                | Bin::LShr
                | Bin::AShr => true,
                // Float `SDiv` (FDiv) never traps in IEEE-754 / DXIL; integer div/rem can trap!
                Bin::SDiv => matches!(m.types[ty.0 as usize], TypeDef::Float | TypeDef::Half),
                Bin::UDiv | Bin::URem => false,
            }
        };
        let is_safe_commute_bin = |m: &Module, op: Bin, ty: Ty, a: V, b: V| -> bool {
            match m.types[ty.0 as usize] {
                TypeDef::Int(_) => {
                    matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                }
                TypeDef::Float | TypeDef::Half => {
                    matches!(op, Bin::Add | Bin::Mul)
                        && ((m.fast_math & 0x08 != 0)
                            || m.float_k(a).is_some_and(|f| !f.is_nan())
                            || m.float_k(b).is_some_and(|f| !f.is_nan()))
                }
                _ => false,
            }
        };

        let i32_ty = self.int(32);
        let f32_ty = self.float();
        let nsz = self.fast_math & 0x08 != 0;
        let match_fneg = |m: &Module, consumed: &[bool], v: V| -> Option<(u32, V)> {
            let V::Inst(nid) = v else { return None };
            if consumed[nid as usize] {
                return None;
            }
            if let Op::Bin(Bin::Sub, lhs, rhs) = m.insts[nid as usize].op
                && m.types[m.type_of(rhs).0 as usize] == TypeDef::Float
            {
                let lhs_neg_zero = matches!(
                    lhs,
                    V::Const(ci) if matches!(m.consts[ci as usize].1, Const::Float(0x8000_0000))
                );
                let lhs_pos_zero = matches!(
                    lhs,
                    V::Const(ci) if matches!(m.consts[ci as usize].1, Const::Float(0x0000_0000))
                );
                if lhs_neg_zero || (nsz && lhs_pos_zero) {
                    return Some((nid, rhs));
                }
            }
            None
        };
        let mut inserts: Vec<(usize, u32, u32)> = Vec::new();
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut consumed = vec![false; n];
        let mut any_changed = false;

        for bi in 0..self.blocks.len() {
            if !reached[bi] {
                continue;
            }
            let body = self.blocks[bi].body.clone();
            for id in body {
                if consumed[id as usize] || repl[id as usize].is_some() {
                    continue;
                }
                let ty = self.insts[id as usize].ty;
                let op_clone = self.insts[id as usize].op.clone();

                // 0a. 100% bit-exact integer compare collapses:
                //     - `icmp eq/ne (lshr i32 x, 31), 0/1` -> `icmp sge/slt i32 x, 0` (`-1` op!)
                //     - `icmp eq/ne (ashr i32 x, 31), 0/-1` -> `icmp sge/slt i32 x, 0` (`-1` op!)
                //     - `icmp eq/ne (zext i1 b to i32), 0/1` -> `b` / `!b`
                //     - `icmp eq/ne (select i1 c, i32 k1, i32 k2), k` -> `c` / `!c` / const
                if let Op::Cmp(p @ (pred::EQ | pred::NE), lhs, rhs) = op_clone {
                    let (src_v, kv_opt) = match (self.int_k(rhs), self.int_k(lhs)) {
                        (Some((32, k)), _) => (lhs, Some(k as u32)),
                        (_, Some((32, k))) => (rhs, Some(k as u32)),
                        _ => (lhs, None),
                    };
                    if let (V::Inst(sid), Some(k)) = (src_v, kv_opt)
                        && !consumed[sid as usize]
                        && self.int_bits_of(self.insts[sid as usize].ty) == Some(32)
                    {
                        match self.insts[sid as usize].op {
                            Op::Bin(Bin::LShr, x, sh)
                                if self.int_k(sh) == Some((32, 31))
                                    && self.int_bits_of(self.type_of(x)) == Some(32) =>
                            {
                                let zero_v = self.i32(0);
                                if (p == pred::EQ && k == 0) || (p == pred::NE && k == 1) {
                                    self.insts[id as usize].op = Op::Cmp(pred::SGE, x, zero_v);
                                    any_changed = true;
                                    continue;
                                } else if (p == pred::NE && k == 0) || (p == pred::EQ && k == 1) {
                                    self.insts[id as usize].op = Op::Cmp(pred::SLT, x, zero_v);
                                    any_changed = true;
                                    continue;
                                } else {
                                    repl[id as usize] = Some(self.bool(p == pred::NE));
                                    consumed[id as usize] = true;
                                    any_changed = true;
                                    continue;
                                }
                            }
                            Op::Bin(Bin::AShr, x, sh)
                                if self.int_k(sh) == Some((32, 31))
                                    && self.int_bits_of(self.type_of(x)) == Some(32) =>
                            {
                                let zero_v = self.i32(0);
                                if (p == pred::EQ && k == 0) || (p == pred::NE && k == u32::MAX) {
                                    self.insts[id as usize].op = Op::Cmp(pred::SGE, x, zero_v);
                                    any_changed = true;
                                    continue;
                                } else if (p == pred::NE && k == 0)
                                    || (p == pred::EQ && k == u32::MAX)
                                {
                                    self.insts[id as usize].op = Op::Cmp(pred::SLT, x, zero_v);
                                    any_changed = true;
                                    continue;
                                }
                            }
                            Op::Cast(Cast::ZExt, b)
                                if self.int_bits_of(self.type_of(b)) == Some(1) =>
                            {
                                if (p == pred::EQ && k == 1) || (p == pred::NE && k == 0) {
                                    repl[id as usize] = Some(b);
                                    consumed[id as usize] = true;
                                    any_changed = true;
                                    continue;
                                } else if (p == pred::EQ && k == 0) || (p == pred::NE && k == 1) {
                                    let k_true = self.bool(true);
                                    self.insts[id as usize].op = Op::Bin(Bin::Xor, b, k_true);
                                    any_changed = true;
                                    continue;
                                } else {
                                    repl[id as usize] = Some(self.bool(p == pred::NE));
                                    consumed[id as usize] = true;
                                    any_changed = true;
                                    continue;
                                }
                            }
                            Op::Select(c, t, f) => {
                                if let (Some((32, k1)), Some((32, k2))) =
                                    (self.int_k(t), self.int_k(f))
                                    && k1 != k2
                                {
                                    let k1u = k1 as u32;
                                    let k2u = k2 as u32;
                                    if (p == pred::EQ && k == k1u) || (p == pred::NE && k == k2u) {
                                        repl[id as usize] = Some(c);
                                        consumed[id as usize] = true;
                                        any_changed = true;
                                        continue;
                                    } else if ((p == pred::EQ && k == k2u)
                                        || (p == pred::NE && k == k1u))
                                        && uses[sid as usize] == 1
                                    {
                                        let k_true = self.bool(true);
                                        self.insts[id as usize].op = Op::Bin(Bin::Xor, c, k_true);
                                        any_changed = true;
                                        continue;
                                    } else if k != k1u && k != k2u {
                                        repl[id as usize] = Some(self.bool(p == pred::NE));
                                        consumed[id as usize] = true;
                                        any_changed = true;
                                        continue;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }

                // 0b. Identity bitcast roundtrip: `bitcast(bitcast(x)) -> x` when types match.
                if let Op::Cast(Cast::Bitcast, V::Inst(src)) = op_clone
                    && !consumed[src as usize]
                    && let Op::Cast(Cast::Bitcast, orig) = self.insts[src as usize].op
                    && self.type_of(orig) == ty
                {
                    repl[id as usize] = Some(orig);
                    consumed[id as usize] = true;
                    any_changed = true;
                    continue;
                }

                // 0c. Exact float negation absorption (under `nsz`) & single-use integer constant chains.
                if let Op::Bin(bop, a, b) = op_clone {
                    if self.types[ty.0 as usize] == TypeDef::Float && nsz {
                        match bop {
                            Bin::Sub if self.float_k(a) == Some(0.0) => {
                                if let Some((_, inner)) = match_fneg(self, &consumed, b) {
                                    repl[id as usize] = Some(inner);
                                    consumed[id as usize] = true;
                                    any_changed = true;
                                    continue;
                                }
                            }
                            Bin::Sub => {
                                if let Some((nid, inner)) = match_fneg(self, &consumed, b)
                                    && uses[nid as usize] == 1
                                {
                                    self.insts[id as usize].op = Op::Bin(Bin::Add, a, inner);
                                    any_changed = true;
                                    continue;
                                }
                            }
                            Bin::Add => {
                                if let Some((nid, inner)) = match_fneg(self, &consumed, b)
                                    && uses[nid as usize] == 1
                                {
                                    self.insts[id as usize].op = Op::Bin(Bin::Sub, a, inner);
                                    any_changed = true;
                                    continue;
                                } else if let Some((nid, inner)) = match_fneg(self, &consumed, a)
                                    && uses[nid as usize] == 1
                                {
                                    self.insts[id as usize].op = Op::Bin(Bin::Sub, b, inner);
                                    any_changed = true;
                                    continue;
                                }
                            }
                            Bin::Mul => {
                                if let (Some((_, ia)), Some((_, ib))) = (
                                    match_fneg(self, &consumed, a),
                                    match_fneg(self, &consumed, b),
                                ) {
                                    self.insts[id as usize].op = Op::Bin(Bin::Mul, ia, ib);
                                    any_changed = true;
                                    continue;
                                } else if let Some((nid, ia)) = match_fneg(self, &consumed, a)
                                    && uses[nid as usize] == 1
                                    && let Some(k) = self.float_k(b).filter(|f| f.is_finite())
                                {
                                    let nk = self.f32((-k).to_bits());
                                    self.insts[id as usize].op = Op::Bin(Bin::Mul, ia, nk);
                                    any_changed = true;
                                    continue;
                                } else if let Some((nid, ib)) = match_fneg(self, &consumed, b)
                                    && uses[nid as usize] == 1
                                    && let Some(k) = self.float_k(a).filter(|f| f.is_finite())
                                {
                                    let nk = self.f32((-k).to_bits());
                                    self.insts[id as usize].op = Op::Bin(Bin::Mul, nk, ib);
                                    any_changed = true;
                                    continue;
                                }
                            }
                            _ => {}
                        }
                    } else if self.int_bits_of(ty) == Some(32) {
                        let (inner_v, k2_opt) = match (self.int_k(b), self.int_k(a)) {
                            (Some((32, k)), _) => (a, Some(k as u32)),
                            (_, Some((32, k)))
                                if matches!(bop, Bin::Add | Bin::And | Bin::Or | Bin::Xor) =>
                            {
                                (b, Some(k as u32))
                            }
                            _ => (a, None),
                        };
                        if let (V::Inst(iid), Some(k2)) = (inner_v, k2_opt)
                            && !consumed[iid as usize]
                            && uses[iid as usize] == 1
                            && let Op::Bin(ibop, ia, ib) = self.insts[iid as usize].op
                            && ibop == bop
                        {
                            let (base_opt, k1_opt) = match (self.int_k(ib), self.int_k(ia)) {
                                (Some((32, k)), _) => (Some(ia), Some(k as u32)),
                                (_, Some((32, k)))
                                    if matches!(bop, Bin::Add | Bin::And | Bin::Or | Bin::Xor) =>
                                {
                                    (Some(ib), Some(k as u32))
                                }
                                _ => (None, None),
                            };
                            if let (Some(base), Some(k1)) = (base_opt, k1_opt) {
                                let merged = match bop {
                                    Bin::Add => Some(k1.wrapping_add(k2)),
                                    Bin::And => Some(k1 & k2),
                                    Bin::Or => Some(k1 | k2),
                                    Bin::Xor => Some(k1 ^ k2),
                                    Bin::Shl | Bin::LShr if k1 < 32 && k2 < 32 && k1 + k2 < 32 => {
                                        Some(k1 + k2)
                                    }
                                    _ => None,
                                };
                                if let Some(mk) = merged {
                                    let kv = self.i32(mk);
                                    self.insts[id as usize].op = Op::Bin(bop, base, kv);
                                    any_changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                }

                // 0d. Absorb single-use float negations into `FMad(a, b, c)` under `nsz`.
                if nsz
                    && let Op::Call(fid, mut args) = op_clone
                    && self.funcs[fid as usize].name == "dx.op.tertiary.f32"
                    && args.len() == 4
                    && self.int_k(args[0]).is_some_and(|(_, c)| c == 46)
                {
                    let (a, b) = (args[1], args[2]);
                    if let (Some((_, ia)), Some((_, ib))) = (
                        match_fneg(self, &consumed, a),
                        match_fneg(self, &consumed, b),
                    ) {
                        args[1] = ia;
                        args[2] = ib;
                        self.insts[id as usize].op = Op::Call(fid, args);
                        any_changed = true;
                        continue;
                    } else if let Some((nid, ia)) = match_fneg(self, &consumed, a)
                        && uses[nid as usize] == 1
                        && let Some(k) = self.float_k(b).filter(|f| f.is_finite())
                    {
                        args[1] = ia;
                        args[2] = self.f32((-k).to_bits());
                        self.insts[id as usize].op = Op::Call(fid, args);
                        any_changed = true;
                        continue;
                    } else if let Some((nid, ib)) = match_fneg(self, &consumed, b)
                        && uses[nid as usize] == 1
                        && let Some(k) = self.float_k(a).filter(|f| f.is_finite())
                    {
                        args[1] = self.f32((-k).to_bits());
                        args[2] = ib;
                        self.insts[id as usize].op = Op::Call(fid, args);
                        any_changed = true;
                        continue;
                    }
                }

                let Op::Select(cond, arm_t, arm_f) = self.insts[id as usize].op else {
                    continue;
                };

                // 1a. `Select(c, x, x) -> x`
                if arm_t == arm_f {
                    repl[id as usize] = Some(arm_t);
                    consumed[id as usize] = true;
                    any_changed = true;
                    continue;
                }

                // 1b. `Select(Xor(c, true), t, f) -> Select(c, f, t)` (0 extra ops; frees single-use Xor!)
                if let Some(inner_c) = is_i1_not(self, cond) {
                    self.insts[id as usize].op = Op::Select(inner_c, arm_f, arm_t);
                    any_changed = true;
                    continue;
                }

                // 1c. Redundant nested same-condition `Select` collapse:
                //     `Select(c, Select(c, a, b), d) -> Select(c, a, d)`
                //     `Select(c, a, Select(c, b, d)) -> Select(c, a, d)`
                if let V::Inst(tid) = arm_t
                    && !consumed[tid as usize]
                    && let Op::Select(c2, a, _) = self.insts[tid as usize].op
                    && c2 == cond
                {
                    self.insts[id as usize].op = Op::Select(cond, a, arm_f);
                    any_changed = true;
                    continue;
                }
                if let V::Inst(fid) = arm_f
                    && !consumed[fid as usize]
                    && let Op::Select(c2, _, d) = self.insts[fid as usize].op
                    && c2 == cond
                {
                    self.insts[id as usize].op = Op::Select(cond, arm_t, d);
                    any_changed = true;
                    continue;
                }

                // 1d. Integer identity-guard collapse:
                //     `Select(Cmp(EQ, x, k), k, x) -> x`, `Select(Cmp(NE, x, k), x, k) -> x`
                if matches!(self.types[ty.0 as usize], TypeDef::Int(_))
                    && let V::Inst(cid) = cond
                    && !consumed[cid as usize]
                {
                    match self.insts[cid as usize].op {
                        Op::Cmp(pred::EQ, a, b)
                            if (a == arm_f && b == arm_t) || (a == arm_t && b == arm_f) =>
                        {
                            repl[id as usize] = Some(arm_f);
                            consumed[id as usize] = true;
                            any_changed = true;
                            continue;
                        }
                        Op::Cmp(pred::NE, a, b)
                            if (a == arm_t && b == arm_f) || (a == arm_f && b == arm_t) =>
                        {
                            repl[id as usize] = Some(arm_t);
                            consumed[id as usize] = true;
                            any_changed = true;
                            continue;
                        }
                        _ => {}
                    }
                }

                // 2. 100% Bit-Exact Same-Condition `Select` Operation Factoring (`-1` op per hit!):
                //    Requires both arm ops to be single-use in the same block `bi` so factoring
                //    is strictly dominance-safe and strictly reduces instruction count by 1.
                if let (V::Inst(tid), V::Inst(fid)) = (arm_t, arm_f)
                    && tid != fid
                    && !consumed[tid as usize]
                    && !consumed[fid as usize]
                    && uses[tid as usize] == 1
                    && uses[fid as usize] == 1
                    && inst_block[tid as usize] == bi
                    && inst_block[fid as usize] == bi
                {
                    let t_op = self.insts[tid as usize].op.clone();
                    let f_op = self.insts[fid as usize].op.clone();
                    match (t_op, f_op) {
                        // `Select(c, Bin(op, a1, b1), Bin(op, a2, b2))` sharing one operand!
                        (Op::Bin(op1, a1, b1), Op::Bin(op2, a2, b2))
                            if op1 == op2 && is_pure_factor_bin(self, op1, ty) =>
                        {
                            let comm_t = is_safe_commute_bin(self, op1, ty, a1, b1);
                            let comm_f = is_safe_commute_bin(self, op1, ty, a2, b2);
                            let factored = if a1 == a2 {
                                Some((false, a1, b1, b2))
                            } else if b1 == b2 {
                                Some((true, b1, a1, a2))
                            } else if comm_t && comm_f && a1 == b2 {
                                Some((false, a1, b1, a2))
                            } else if comm_t && comm_f && b1 == a2 {
                                Some((false, b1, a1, b2))
                            } else {
                                None
                            };
                            if let Some((shared_on_rhs, shared, d1, d2)) = factored {
                                let dty = self.type_of(d1);
                                if dty == self.type_of(d2) && is_dxil_selectable(self, dty) {
                                    let sel_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty: dty,
                                        op: Op::Select(cond, d1, d2),
                                    });
                                    inserts.push((bi, id, sel_id));
                                    let new_bin = if shared_on_rhs {
                                        Op::Bin(op1, V::Inst(sel_id), shared)
                                    } else {
                                        Op::Bin(op1, shared, V::Inst(sel_id))
                                    };
                                    self.insts[id as usize].op = new_bin;
                                    consumed[tid as usize] = true;
                                    consumed[fid as usize] = true;
                                    consumed[id as usize] = true;
                                    any_changed = true;
                                    continue;
                                }
                            }
                        }
                        // `Select(c, Cast(k, a), Cast(k, b))` -> `Cast(k, Select(c, a, b))`
                        (Op::Cast(k1, a), Op::Cast(k2, b)) if k1 == k2 => {
                            let dty = self.type_of(a);
                            if dty == self.type_of(b) && is_dxil_selectable(self, dty) {
                                let sel_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: dty,
                                    op: Op::Select(cond, a, b),
                                });
                                inserts.push((bi, id, sel_id));
                                self.insts[id as usize].op = Op::Cast(k1, V::Inst(sel_id));
                                consumed[tid as usize] = true;
                                consumed[fid as usize] = true;
                                consumed[id as usize] = true;
                                any_changed = true;
                                continue;
                            }
                        }
                        // `Select(c, Call(f, args1), Call(f, args2))` on pure ALU differing in 1 arg!
                        (Op::Call(fn1, args1), Op::Call(fn2, args2))
                            if fn1 == fn2
                                && args1.len() == args2.len()
                                && args1.len() >= 2
                                && args1[0] == args2[0]
                                && is_c6_pure_alu_call(self, fn1, &args1) =>
                        {
                            let mut diff_idx: Option<usize> = None;
                            let mut diff_cnt = 0usize;
                            for k in 1..args1.len() {
                                if args1[k] != args2[k] {
                                    diff_idx = Some(k);
                                    diff_cnt += 1;
                                }
                            }
                            if diff_cnt == 1
                                && let Some(k) = diff_idx
                            {
                                let d1 = args1[k];
                                let d2 = args2[k];
                                let dty = self.type_of(d1);
                                if dty == self.type_of(d2) && is_dxil_selectable(self, dty) {
                                    let sel_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty: dty,
                                        op: Op::Select(cond, d1, d2),
                                    });
                                    inserts.push((bi, id, sel_id));
                                    let mut new_args = args1;
                                    new_args[k] = V::Inst(sel_id);
                                    self.insts[id as usize].op = Op::Call(fn1, new_args);
                                    consumed[tid as usize] = true;
                                    consumed[fid as usize] = true;
                                    consumed[id as usize] = true;
                                    any_changed = true;
                                    continue;
                                }
                            }
                        }
                        _ => {}
                    }
                }

                // 3. Octahedral / sign-flip select fold (`x >= 0 ? -t : t` / `x >= 0 ? t : -t`):
                //    Strictly cost-gated so it NEVER inflates a 2-3 op `fcmp+fsub+select` into 7 ops!
                if self.types[ty.0 as usize] != TypeDef::Float {
                    continue;
                }
                let V::Inst(cid) = cond else { continue };
                let Op::Cmp(p, lhs, rhs) = self.insts[cid as usize].op else {
                    continue;
                };
                let norm = if self.float_k(rhs) == Some(0.0) {
                    match p {
                        pred::OGE => Some((lhs, true)),
                        pred::OLT => Some((lhs, false)),
                        _ => None,
                    }
                } else if self.float_k(lhs) == Some(0.0) {
                    match p {
                        pred::OLE => Some((rhs, true)),
                        pred::OGT => Some((rhs, false)),
                        _ => None,
                    }
                } else {
                    None
                };
                let Some((x, true_when_pos)) = norm else {
                    continue;
                };
                if self.types[self.type_of(x).0 as usize] != TypeDef::Float {
                    continue;
                }
                let (base_t, neg_arm, flip_when_pos) = if is_negated_f32(self, arm_t, arm_f) {
                    (arm_f, arm_t, true_when_pos)
                } else if is_negated_f32(self, arm_f, arm_t) {
                    (arm_t, arm_f, !true_when_pos)
                } else {
                    continue;
                };

                // Fast path: `x >= 0 ? x : -x` -> `FAbs(x)` (1 op!) under `nsz` (`fast_math & 0x08`).
                if base_t == x && (self.fast_math & 0x08 != 0) && !flip_when_pos {
                    let fabs_fn =
                        self.declare_dx_op("unary.f32", Attr::ReadNone, f32_ty, &[f32_ty]);
                    let op6 = self.i32(6);
                    self.insts[id as usize].op = Op::Call(fabs_fn, vec![op6, x]);
                    consumed[id as usize] = true;
                    any_changed = true;
                    continue;
                }

                // Exact cost model for sign-bit XOR fold: count ops that actually die vs emitted!
                let mut dead_ops = 1usize; // the Select itself
                if uses[cid as usize] == 1 {
                    dead_ops += 1;
                }
                if let V::Inst(nid) = neg_arm
                    && uses[nid as usize] == 1
                {
                    dead_ops += 1;
                    if let Op::Cast(Cast::Bitcast, V::Inst(xid)) = self.insts[nid as usize].op
                        && uses[xid as usize] == 1
                    {
                        dead_ops += 1;
                        if let Op::Bin(Bin::Xor, a, b) = self.insts[xid as usize].op {
                            let src_v = if self.int_k(b).is_some() { a } else { b };
                            if let V::Inst(bid) = src_v
                                && uses[bid as usize] == 1
                            {
                                dead_ops += 1;
                            }
                        }
                    }
                }
                let nsz = (self.fast_math & 0x08) != 0;
                let peel_i32_bc = |m: &Module, v: V| -> Option<V> {
                    let V::Inst(vid) = v else { return None };
                    if let Op::Cast(Cast::Bitcast, src) = m.insts[vid as usize].op
                        && m.types[m.type_of(src).0 as usize] == TypeDef::Int(32)
                    {
                        Some(src)
                    } else {
                        None
                    }
                };
                let x_i32_existing = if nsz { peel_i32_bc(self, x) } else { None };
                let t_i32_existing = peel_i32_bc(self, base_t);
                let emitted_ops = usize::from(!nsz) // fadd x, +0.0
                    + usize::from(x_i32_existing.is_none()) // bitcast x
                    + 1 // and sign_bit
                    + usize::from(flip_when_pos) // xor sign_bit
                    + usize::from(t_i32_existing.is_none()) // bitcast t
                    + 1 // xor t_bits, mask
                    + 1; // bitcast f32
                if emitted_ops >= dead_ops {
                    continue;
                }

                let sign_bit = self.i32(0x8000_0000);
                let x_bits_v = if let Some(existing) = x_i32_existing {
                    existing
                } else {
                    let x_src = if nsz {
                        x
                    } else {
                        let pos_zero = self.f32(0.0f32.to_bits());
                        let x_canon_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: f32_ty,
                            op: Op::Bin(Bin::Add, x, pos_zero),
                        });
                        inserts.push((bi, id, x_canon_id));
                        V::Inst(x_canon_id)
                    };
                    let x_bits_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i32_ty,
                        op: Op::Cast(Cast::Bitcast, x_src),
                    });
                    inserts.push((bi, id, x_bits_id));
                    V::Inst(x_bits_id)
                };

                let sign_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: i32_ty,
                    op: Op::Bin(Bin::And, x_bits_v, sign_bit),
                });
                inserts.push((bi, id, sign_id));

                let mask_v = if flip_when_pos {
                    let inv_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i32_ty,
                        op: Op::Bin(Bin::Xor, V::Inst(sign_id), sign_bit),
                    });
                    inserts.push((bi, id, inv_id));
                    V::Inst(inv_id)
                } else {
                    V::Inst(sign_id)
                };

                let t_bits_v = if let Some(existing) = t_i32_existing {
                    existing
                } else {
                    let t_bits_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i32_ty,
                        op: Op::Cast(Cast::Bitcast, base_t),
                    });
                    inserts.push((bi, id, t_bits_id));
                    V::Inst(t_bits_id)
                };

                let xor_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: i32_ty,
                    op: Op::Bin(Bin::Xor, t_bits_v, mask_v),
                });
                inserts.push((bi, id, xor_id));

                let out_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: f32_ty,
                    op: Op::Cast(Cast::Bitcast, V::Inst(xor_id)),
                });
                inserts.push((bi, id, out_id));

                repl[id as usize] = Some(V::Inst(out_id));
                consumed[id as usize] = true;
                any_changed = true;
            }
        }

        if any_changed {
            if !inserts.is_empty() {
                self.c6_splice_before(inserts);
            }
            if repl.iter().any(Option::is_some) {
                repl.resize(self.insts.len(), None);
                self.apply_replacements(&repl);
            }
        }
        any_changed |= self.c61_pure_cse();
        any_changed
    }

    /// Dominator-scoped pure CSE cleaning up duplicate `Extract`, `Gep`, `Cmp`, and
    /// bounded-distance pure ALU/Cast/Select/Call instructions exposed by C5/C6/C61.
    /// 100% IEEE-754 bit-exact, zero speculative execution, zero VGPR live-range blowup.
    fn c61_pure_cse(&mut self) -> bool {
        let n = self.insts.len();
        let nb = self.blocks.len();
        if n == 0 || nb == 0 {
            return false;
        }
        let dl = C61Dom::build(self);
        if dl.order.is_empty() {
            return false;
        }

        // Build dominator-tree children adjacency list.
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for &bi in &dl.order {
            if bi != 0 && dl.idom[bi] < nb && dl.idom[bi] != bi {
                children[dl.idom[bi]].push(bi);
            }
        }

        #[derive(Clone, PartialEq, Eq, Hash)]
        enum CseKey {
            Extract(u32, V, u32),
            Gep(u32, u32, V, Vec<V>),
            Cmp(u32, u8, V, V),
            Bin(u32, u8, V, V),
            Cast(u32, u8, V),
            Select(u32, V, V, V),
            PureCall(u32, u32, Vec<V>),
        }

        let nsz = self.fast_math & 0x08 != 0;
        let canonical_cmp = |p: u8, a: V, b: V| -> (u8, V, V) {
            if a <= b {
                return (p, a, b);
            }
            let swapped = match p {
                pred::EQ
                | pred::NE
                | pred::OEQ
                | pred::ONE
                | pred::UEQ
                | pred::UNE
                | pred::ORD
                | pred::UNO => Some(p),
                pred::OGT => Some(pred::OLT),
                pred::OLT => Some(pred::OGT),
                pred::OGE => Some(pred::OLE),
                pred::OLE => Some(pred::OGE),
                pred::UGT => Some(pred::ULT),
                pred::ULT => Some(pred::UGT),
                pred::UGE => Some(pred::ULE),
                pred::ULE => Some(pred::UGE),
                pred::IUGT => Some(pred::IULT),
                pred::IULT => Some(pred::IUGT),
                pred::IUGE => Some(pred::IULE),
                pred::IULE => Some(pred::IUGE),
                pred::SGT => Some(pred::SLT),
                pred::SLT => Some(pred::SGT),
                pred::SGE => Some(pred::SLE),
                pred::SLE => Some(pred::SGE),
                _ => None,
            };
            if let Some(sp) = swapped {
                (sp, b, a)
            } else {
                (p, a, b)
            }
        };

        let make_key = |m: &Module, id: u32| -> Option<(CseKey, bool)> {
            let ty = m.insts[id as usize].ty;
            let ty_id = ty.0;
            match &m.insts[id as usize].op {
                Op::Extract(src, idx) => Some((CseKey::Extract(ty_id, *src, *idx), true)),
                Op::Gep(arr_ty, base, idxs) => {
                    Some((CseKey::Gep(ty_id, arr_ty.0, *base, idxs.clone()), true))
                }
                Op::Cmp(p, a, b) => {
                    let (cp, ca, cb) = canonical_cmp(*p, *a, *b);
                    Some((CseKey::Cmp(ty_id, cp, ca, cb), true))
                }
                Op::Bin(op, a, b) => {
                    let comm = match m.types[ty_id as usize] {
                        TypeDef::Int(_) => {
                            matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                        }
                        TypeDef::Float | TypeDef::Half => {
                            matches!(op, Bin::Add | Bin::Mul)
                                && (nsz
                                    || m.float_k(*a).is_some_and(|f| !f.is_nan())
                                    || m.float_k(*b).is_some_and(|f| !f.is_nan()))
                        }
                        _ => false,
                    };
                    let (ca, cb) = if comm && *a > *b { (*b, *a) } else { (*a, *b) };
                    Some((CseKey::Bin(ty_id, *op as u8, ca, cb), false))
                }
                Op::Cast(k, src) => Some((CseKey::Cast(ty_id, *k as u8, *src), false)),
                Op::Select(c, t, f) => Some((CseKey::Select(ty_id, *c, *t, *f), false)),
                Op::Call(fid, args) if is_c6_pure_alu_call(m, *fid, args) => {
                    let mut cargs = args.clone();
                    if cargs.len() == 3 {
                        let name = m.funcs[*fid as usize].name.as_str();
                        let code = m.int_k(cargs[0]).map(|(_, c)| c);
                        let comm_call = matches!((name, code), ("dx.op.binary.i32", Some(37..=40)))
                            || (nsz && matches!((name, code), ("dx.op.binary.f32", Some(35 | 36))));
                        if comm_call && cargs[1] > cargs[2] {
                            cargs.swap(1, 2);
                        }
                    }
                    Some((CseKey::PureCall(ty_id, *fid, cargs), false))
                }
                _ => None,
            }
        };

        let mut table: FastMap<CseKey, (usize, u32)> = FastMap::default();
        let mut undo: Vec<(CseKey, Option<(usize, u32)>)> = Vec::new();
        let mut scope_marks: Vec<usize> = Vec::new();
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut any_changed = false;

        enum Frame {
            Enter(usize),
            Leave,
        }
        let mut stack = vec![Frame::Enter(0)];
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(bi) => {
                    scope_marks.push(undo.len());
                    stack.push(Frame::Leave);
                    for &child in children[bi].iter().rev() {
                        stack.push(Frame::Enter(child));
                    }
                    for &id in &self.blocks[bi].body {
                        // Resolve operands through already-found replacements before hashing so
                        // chains of identical expressions collapse in a single dominator pass!
                        let mut op_dirty = false;
                        for_each_operand(&self.insts[id as usize].op, |v| {
                            if let V::Inst(src) = v
                                && repl[src as usize].is_some()
                            {
                                op_dirty = true;
                            }
                        });
                        if op_dirty {
                            rewrite_operands(&mut self.insts[id as usize].op, |v| match v {
                                V::Inst(src) => repl[src as usize].unwrap_or(v),
                                _ => v,
                            });
                        }
                        let Some((key, zero_vgpr_cost)) = make_key(self, id) else {
                            continue;
                        };
                        if let Some(&(def_bi, def_id)) = table.get(&key) {
                            let in_scope = zero_vgpr_cost
                                || def_bi == bi
                                || (dl.loop_depth[def_bi] <= dl.loop_depth[bi]
                                    && dl.depth[bi].saturating_sub(dl.depth[def_bi]) <= 3);
                            if in_scope {
                                repl[id as usize] = Some(V::Inst(def_id));
                                any_changed = true;
                                continue;
                            }
                        }
                        let prev = table.insert(key.clone(), (bi, id));
                        undo.push((key, prev));
                    }
                }
                Frame::Leave => {
                    let mark = scope_marks.pop().unwrap_or(0);
                    while undo.len() > mark {
                        let (k, prev) = undo.pop().unwrap();
                        if let Some(p) = prev {
                            table.insert(k, p);
                        } else {
                            table.remove(&k);
                        }
                    }
                }
            }
        }

        if !any_changed {
            return false;
        }
        self.apply_replacements(&repl);
        true
    }

    // =========================================================================
    // PASS C61-6 (`edges`): Fold `normalize(0)` Epsilon Into `dot(v, v)` FMA
    // =========================================================================

    /// Folds `FMax(dot(v, v), eps)` / `FAdd(dot(v, v), eps)` / clamped `Select`
    /// guarding `rsqrt`/`sqrt` (`1e-38 <= eps <= 1e-5`) directly into the innermost
    /// square `FMad(z, z, eps)`.
    pub(crate) fn c61_edges(&mut self) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let reached = self.reached();
        let mut uses = vec![0u32; n];
        let mut inst_block = vec![usize::MAX; n];
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                inst_block[id as usize] = bi;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        uses[src as usize] = uses[src as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                uses[c as usize] = uses[c as usize].saturating_add(1);
            }
        }

        let f32_ty = self.float();
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut inserts: Vec<(usize, u32, u32)> = Vec::new();
        let mut any_changed = false;

        // `FAdd(dot, eps)` is algebraically exact up to `1e-5`; `FMax`/`Select` clamp guards
        // are strictly restricted to tiny zero-guards `<= 1e-12` to avoid radicand distortion.
        let is_add_eps = |v: V, m: &Module| -> Option<f32> {
            let f = m.float_k(v)?;
            (f.is_finite() && (1e-38..=1e-5).contains(&f)).then_some(f)
        };
        let is_clamp_eps = |v: V, m: &Module| -> Option<f32> {
            let f = m.float_k(v)?;
            (f.is_finite() && (1e-38..=1e-12).contains(&f)).then_some(f)
        };

        for bi in 0..self.blocks.len() {
            if !reached[bi] {
                continue;
            }
            let body = self.blocks[bi].body.clone();
            for id in body {
                // Anchor on `dx.op.unary.f32` `Sqrt` (24) or `Rsqrt` (25).
                let guard_id = match &self.insts[id as usize].op {
                    Op::Call(fid, args)
                        if self.funcs[*fid as usize].name == "dx.op.unary.f32"
                            && args.len() == 2
                            && self.int_k(args[0]).is_some_and(|(_, c)| c == 24 || c == 25) =>
                    {
                        match args[1] {
                            V::Inst(gid)
                                if repl[gid as usize].is_none()
                                    && uses[gid as usize] == 1
                                    && inst_block[gid as usize] != usize::MAX =>
                            {
                                gid
                            }
                            _ => continue,
                        }
                    }
                    _ => continue,
                };
                let guard_blk = inst_block[guard_id as usize];

                // Extract `(dot_v, eps_v)` from `FAdd(dot, eps)` (`<=1e-5`) or
                // `FMax(dot, eps)` / `Select(dot > eps, dot, eps)` (`<=1e-12`).
                let pair = match &self.insts[guard_id as usize].op {
                    Op::Call(fid, args)
                        if self.funcs[*fid as usize].name == "dx.op.binary.f32"
                            && args.len() == 3
                            && self.int_k(args[0]).is_some_and(|(_, c)| c == 35) =>
                    {
                        if is_clamp_eps(args[2], self).is_some() {
                            Some((args[1], args[2]))
                        } else if is_clamp_eps(args[1], self).is_some() {
                            Some((args[2], args[1]))
                        } else {
                            None
                        }
                    }
                    Op::Bin(Bin::Add, a, b)
                        if self.types[self.insts[guard_id as usize].ty.0 as usize]
                            == TypeDef::Float =>
                    {
                        if is_add_eps(*b, self).is_some() {
                            Some((*a, *b))
                        } else if is_add_eps(*a, self).is_some() {
                            Some((*b, *a))
                        } else {
                            None
                        }
                    }
                    Op::Select(V::Inst(cid), t, f)
                        if self.types[self.insts[guard_id as usize].ty.0 as usize]
                            == TypeDef::Float =>
                    {
                        match self.insts[*cid as usize].op {
                            Op::Cmp(pred::OGT | pred::OGE, a, b)
                                if a == *t && b == *f && is_clamp_eps(*f, self).is_some() =>
                            {
                                Some((*t, *f))
                            }
                            Op::Cmp(pred::OLT | pred::OLE, a, b)
                                if a == *f && b == *t && is_clamp_eps(*t, self).is_some() =>
                            {
                                Some((*f, *t))
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let Some((dot_v, eps_v)) = pair else { continue };
                let Some(found) = match_dot_self_squares(self, dot_v, &uses, 6) else {
                    continue;
                };

                let fmad_fn = self.declare_dx_op(
                    "tertiary.f32",
                    Attr::ReadNone,
                    f32_ty,
                    &[f32_ty, f32_ty, f32_ty],
                );
                let op46 = self.i32(46);

                match found {
                    DotSquares::LeafMul(mul_id, z) => {
                        // Rewrite the innermost `Mul(z, z)` in place into `FMad(z, z, eps)`!
                        self.insts[mul_id as usize].op = Op::Call(fmad_fn, vec![op46, z, z, eps_v]);
                        repl[guard_id as usize] = Some(dot_v);
                        any_changed = true;
                    }
                    DotSquares::DotCall(comps) if comps.len() >= 2 => {
                        let mut acc = eps_v;
                        for &c in comps.iter().rev() {
                            let fid = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: f32_ty,
                                op: Op::Call(fmad_fn, vec![op46, c, c, acc]),
                            });
                            // Splice into `guard_blk` (the block defining `guard_id`), NEVER `bi`!
                            inserts.push((guard_blk, guard_id, fid));
                            acc = V::Inst(fid);
                        }
                        repl[guard_id as usize] = Some(acc);
                        any_changed = true;
                    }
                    _ => {}
                }
            }
        }

        if !any_changed {
            return false;
        }
        self.c6_splice_before(inserts);
        repl.resize(self.insts.len(), None);
        self.apply_replacements(&repl);
        true
    }
}

// =============================================================================
// PASS C61-7 (`least_texel`): 4-Texel Min-Only Gather -> Minimum-Reduction Read
// =============================================================================

/// Resolves an immediate static sampler handle (`s<slot>, space 0`) back to its slot index.
pub(in crate::emit) fn resolve_static_sampler_slot(m: &Module, mut h: V) -> Option<u32> {
    if let V::Inst(aid) = h
        && let Op::Call(fid, args) = &m.insts[aid as usize].op
        && m.funcs[*fid as usize].name == "dx.op.annotateHandle"
        && let Some(&inner) = args.get(1)
    {
        h = inner;
    }
    let V::Inst(bid) = h else { return None };
    let Op::Call(fid, args) = &m.insts[bid as usize].op else {
        return None;
    };
    if m.funcs[*fid as usize].name != "dx.op.createHandleFromBinding" || args.len() < 4 {
        return None;
    }
    let V::Const(cid) = args[1] else { return None };
    let Const::Aggregate(fields) = &m.consts[cid as usize].1 else {
        return None;
    };
    if fields.len() < 4 {
        return None;
    }
    let reg = m.int_k(V::Const(fields[0]))?.1 as u32;
    let space = m.int_k(V::Const(fields[2]))?.1 as u32;
    let class = m.int_k(V::Const(fields[3]))?.1 as u32;
    // ResourceClass::Sampler == 3, SAMPLER_SPACE == 0.
    (class == 3 && space == 0).then_some(reg)
}

/// Checks whether `root` is a tree of `FMin` (`dx.op.binary.f32(36, ...)`) over exclusively
/// the 4 extracted lanes `{0, 1, 2, 3}` of `gather_id` with zero external uses of leaves/internals.
fn match_gather_min4_tree(
    m: &Module,
    root: u32,
    uses: &[u32],
    gather_id: u32,
) -> Option<(u8, Vec<u32>)> {
    fn walk(
        m: &Module,
        id: u32,
        is_root: bool,
        uses: &[u32],
        gather_id: u32,
        lanes: &mut u8,
        nodes: &mut Vec<u32>,
    ) -> bool {
        if !is_root && uses[id as usize] != 1 {
            return false;
        }
        match &m.insts[id as usize].op {
            Op::Extract(V::Inst(src), lane) if *src == gather_id && *lane < 4 => {
                let bit = 1u8 << (*lane as u8);
                if (*lanes & bit) != 0 {
                    return false;
                }
                *lanes |= bit;
                nodes.push(id);
                true
            }
            Op::Call(fid, args)
                if m.funcs[*fid as usize].name == "dx.op.binary.f32"
                    && args.len() == 3
                    && m.int_k(args[0]).is_some_and(|(_, c)| c == 36) =>
            {
                let (V::Inst(a), V::Inst(b)) = (args[1], args[2]) else {
                    return false;
                };
                if !is_root {
                    nodes.push(id);
                }
                walk(m, a, false, uses, gather_id, lanes, nodes)
                    && walk(m, b, false, uses, gather_id, lanes, nodes)
            }
            _ => false,
        }
    }
    let mut lanes = 0u8;
    let mut nodes = Vec::new();
    if walk(m, root, true, uses, gather_id, &mut lanes, &mut nodes) && lanes == 0xF {
        Some((lanes, nodes))
    } else {
        None
    }
}

impl Shader {
    /// Rewrites 4-texel min-only depth gathers (`textureGather.f32` + 3x `FMin` across lanes
    /// `0..4`) into a single minimum-reduction `sampleLevel.f32(..., 0.0)` read whenever
    /// `C61_LEAST_TEXEL` and `opt_min_filter_supported` are enabled.
    pub(crate) fn c61_least_texel(&mut self) -> bool {
        if self.m.opt_c61_mask & C61_LEAST_TEXEL == 0 || !self.m.opt_min_filter_supported {
            return false;
        }
        let n = self.m.insts.len();
        if n == 0 {
            return false;
        }
        let reached = self.m.reached();
        let mut uses = vec![0u32; n];
        let mut gather_users: FastMap<u32, Vec<u32>> = FastMap::default();
        let mut gather_bad = vec![false; n];

        for blk in &self.m.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                match &self.m.insts[id as usize].op {
                    Op::Extract(V::Inst(src), lane) if *lane < 4 => {
                        uses[*src as usize] = uses[*src as usize].saturating_add(1);
                        gather_users.entry(*src).or_default().push(id);
                    }
                    other => {
                        for_each_operand(other, |v| {
                            if let V::Inst(src) = v {
                                uses[src as usize] = uses[src as usize].saturating_add(1);
                                gather_bad[src as usize] = true;
                            }
                        });
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                uses[c as usize] = uses[c as usize].saturating_add(1);
                gather_bad[c as usize] = true;
            }
        }

        // Find candidate `textureGather.f32` (opcode 73) instructions whose 4 extracts
        // feed a single root `FMin` tree.
        struct RewriteSite {
            blk: usize,
            gather_id: u32,
            root_min_id: u32,
            tex_h: V,
            orig_slot: u32,
            coords: [V; 4],
            off_x: V,
            off_y: V,
            channel: u32,
        }
        let mut sites: Vec<RewriteSite> = Vec::new();

        for (bi, blk) in self.m.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &gid in &blk.body {
                if gather_bad[gid as usize] {
                    continue;
                }
                let Op::Call(fid, args) = &self.m.insts[gid as usize].op else {
                    continue;
                };
                if self.m.funcs[*fid as usize].name != "dx.op.textureGather.f32"
                    || args.len() != 10
                    || !self.m.int_k(args[0]).is_some_and(|(_, c)| c == 73)
                {
                    continue;
                }
                let Some((_, chan)) = self.m.int_k(args[9]) else {
                    continue;
                };
                if chan >= 4 {
                    continue;
                }
                let Some(orig_slot) = resolve_static_sampler_slot(&self.m, args[2]) else {
                    continue;
                };
                if (self.cmp_samplers.checked_shr(orig_slot).unwrap_or(0) & 1) != 0 {
                    continue;
                }
                if (orig_slot as usize) >= self.static_sampler_descs.len() {
                    continue;
                }
                // Check for a `FMin` root in `bi` reducing all 4 extracts of `gid`.
                let Some(exts) = gather_users.get(&gid) else {
                    continue;
                };
                if exts.len() != 4 {
                    continue;
                }
                let root_opt = blk
                    .body
                    .iter()
                    .copied()
                    .find(|&cand| match_gather_min4_tree(&self.m, cand, &uses, gid).is_some());
                let Some(root_min_id) = root_opt else {
                    continue;
                };
                sites.push(RewriteSite {
                    blk: bi,
                    gather_id: gid,
                    root_min_id,
                    tex_h: args[1],
                    orig_slot,
                    coords: [args[3], args[4], args[5], args[6]],
                    off_x: args[7],
                    off_y: args[8],
                    channel: chan as u32,
                });
            }
        }

        if sites.is_empty() {
            return false;
        }

        let mut inserts: Vec<(usize, u32, u32)> = Vec::new();
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut any_changed = false;

        // Deduplicate synthesized minimum-reduction static samplers by `(address, border)`.
        let mut min_sampler_cache: FastMap<([u32; 3], u32), (u32, V)> = FastMap::default();
        let existing_min: Vec<(u32, [u32; 3], u32)> = self
            .static_sampler_descs
            .iter()
            .enumerate()
            .filter_map(|(slot, desc)| {
                // `0x114` = D3D12_FILTER_MINIMUM_MIN_MAG_LINEAR_MIP_POINT.
                (desc.filter == 0x114
                    && desc.mip_lod_bias == 0.0
                    && desc.min_lod == 0.0
                    && desc.max_lod == 0.0)
                    .then_some((slot as u32, desc.address, desc.border))
            })
            .collect();
        // Helper: emit `sampler_handle` and hoist its constant-only instructions to the start of
        // `self.entry` so the handle strictly dominates every `sampleLevel` site (including in block 0).
        let emit_entry_top_sampler = |sh: &mut Shader, slot: u32| -> V {
            let entry = sh.entry;
            let before_len = sh.m.blocks[entry].body.len();
            let h = sh.sampler_handle(entry, slot);
            let added = sh.m.blocks[entry].body.split_off(before_len);
            if !added.is_empty() {
                sh.m.blocks[entry].body.splice(0..0, added);
            }
            h
        };
        for (slot, address, border) in existing_min {
            let h = emit_entry_top_sampler(self, slot);
            min_sampler_cache.insert((address, border), (slot, h));
        }

        let f32_ty = self.t.f32;
        let i32_ty = self.t.i32;
        let h_ty = self.t.handle;
        let res_ty = self.t.res_ret;
        let sl_fn = self.m.declare_dx_op(
            "sampleLevel.f32",
            Attr::ReadOnly,
            res_ty,
            &[
                h_ty, h_ty, f32_ty, f32_ty, f32_ty, f32_ty, i32_ty, i32_ty, i32_ty, f32_ty,
            ],
        );
        let op62 = self.m.i32(62);
        let undef_i32 = self.m.undef(i32_ty);
        let lod0 = self.m.f32(0.0f32.to_bits());

        // Strictly restrict synthesized `0x114` minimum-reduction static samplers to the
        // 2 canonical descriptors already pre-registered in `pegasus-gpu::pipeline::samplers`:
        //   - `[0x114, 3, 3, 3, 0, 1, 1, 0, 0, 0]` (clamp/clamp/clamp, cmp=NEVER, border=0)
        //   - `[0x114, 4, 4, 1, 0, 1, 1, 0, 0, 0]` (border/border/wrap, cmp=NEVER, border=0)
        let is_canonical_min_sampler = |d: StaticSampler| -> bool {
            d.filter == 0x114
                && (d.address == [3, 3, 3] || d.address == [4, 4, 1])
                && d.mip_lod_bias.to_bits() == 0
                && d.max_anisotropy == 1
                && d.comparison == 1
                && d.border == 0
                && d.min_lod.to_bits() == 0
                && d.max_lod.to_bits() == 0
        };

        for site in sites {
            let orig_desc = self.static_sampler_descs[site.orig_slot as usize];
            let cache_key = (orig_desc.address, orig_desc.border);
            let min_samp_h = if let Some(&(_, existing_h)) = min_sampler_cache.get(&cache_key) {
                existing_h
            } else {
                if self.samplers >= 64 {
                    continue;
                }
                let min_desc = StaticSampler {
                    filter: 0x114, // D3D12_FILTER_MINIMUM_MIN_MAG_LINEAR_MIP_POINT
                    address: orig_desc.address,
                    mip_lod_bias: 0.0,
                    max_anisotropy: 1,
                    comparison: orig_desc.comparison,
                    border: orig_desc.border,
                    min_lod: 0.0,
                    max_lod: 0.0,
                };
                if !is_canonical_min_sampler(min_desc) {
                    continue;
                }
                let new_slot = self.samplers;
                self.samplers += 1;
                self.static_sampler_descs.push(min_desc);
                self.added_samplers.push((new_slot as usize, min_desc));
                let h = emit_entry_top_sampler(self, new_slot);
                min_sampler_cache.insert(cache_key, (new_slot, h));
                h
            };

            let sl_id = self.m.insts.len() as u32;
            self.m.insts.push(Inst {
                ty: res_ty,
                op: Op::Call(
                    sl_fn,
                    vec![
                        op62,
                        site.tex_h,
                        min_samp_h,
                        site.coords[0],
                        site.coords[1],
                        site.coords[2],
                        site.coords[3],
                        site.off_x,
                        site.off_y,
                        undef_i32,
                        lod0,
                    ],
                ),
            });
            inserts.push((site.blk, site.gather_id, sl_id));

            let ext_id = self.m.insts.len() as u32;
            self.m.insts.push(Inst {
                ty: f32_ty,
                op: Op::Extract(V::Inst(sl_id), site.channel),
            });
            inserts.push((site.blk, site.gather_id, ext_id));

            repl[site.root_min_id as usize] = Some(V::Inst(ext_id));
            any_changed = true;
        }

        if !any_changed {
            return false;
        }
        self.m.c6_splice_before(inserts);
        repl.resize(self.m.insts.len(), None);
        self.m.apply_replacements(&repl);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Cast, pred};
    use crate::emit::shader::Shader;
    use crate::emit::validator::Validator;
    use crate::emit::{
        C61_AGAIN, C61_ALL, C61_ANSWERS, C61_EDGES, C61_FOLDS, C61_LATE_LINES, C61_LEAST_TEXEL,
        C61_SHARED_RAYS, set_host_max_wave, set_host_nvidia, set_view_heap_limit,
        set_view_title_limit, with_c61_opt, with_driver_guards,
    };

    fn validate_dxil(mut dxil: Vec<u8>) {
        let path = Validator::default_path()
            .expect("DXIL validation requires the Windows SDK or PEGASUS_DXIL");
        let mut validator = Validator::load(Some(&path)).expect("cannot load DXIL validator");
        validator
            .validate(&mut dxil)
            .expect("dxil.dll validation failed");
    }

    fn validate_dual_host(build: impl Fn() -> Vec<u8>) {
        let _host_guard = crate::emit::EmitHostTestGuard::lock();
        for (is_nv, wave, null_slot, heap_size) in [
            (true, 32u32, 999_999u32, 1_000_000u32),
            (false, 64u32, 2_097_151u32, 2_097_152u32),
        ] {
            set_host_nvidia(is_nv);
            set_host_max_wave(wave);
            set_view_heap_limit(null_slot);
            set_view_title_limit(heap_size - (131_072 + 262_144 + 2));
            let dxil = build();
            validate_dxil(dxil);
        }
    }

    fn isolated_c61_cs(c61_mask: u32) -> Shader {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        sh.m.opt_p24_mask = 0;
        sh.m.opt_c4_mask = 0;
        sh.m.opt_c41_mask = 0;
        sh.m.opt_c5_mask = 0;
        sh.m.opt_c6_mask = 0;
        sh.m.opt_c61_mask = c61_mask;
        sh.m.opt_driver_guards = 0;
        sh.m.opt_tuning_mask = 0;
        sh.m.opt_corrections_mask = 0;
        sh
    }

    fn store_uav_i32(sh: &mut Shader, blk: usize, uav: V, off: V, val: V) {
        let undef = sh.m.undef(sh.t.i32);
        let m1 = sh.m.i8(1);
        let a4 = sh.m.i32(4);
        let void_ty = sh.t.void;
        sh.op(
            blk,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void_ty,
            140,
            &[uav, off, undef, val, undef, undef, undef, m1, a4],
        );
    }

    fn count_calls(m: &Module, prefix: &str) -> usize {
        let reached = m.reached();
        m.blocks
            .iter()
            .enumerate()
            .filter(|&(bi, _)| reached[bi])
            .flat_map(|(_, b)| &b.body)
            .filter(|&&id| {
                matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with(prefix))
            })
            .count()
    }

    #[test]
    fn c61_answers_lowers_select_and_or_chains_and_validates_dual_host() {
        let run = |mask: u32| -> (usize, usize, Vec<u8>) {
            let mut sh = isolated_c61_cs(mask);
            let b0 = sh.entry;
            let uav = sh.root_uav_handle(1);
            let k0 = sh.m.i32(0);
            let tid = sh.op(b0, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[k0]);
            let k1 = sh.m.i32(1);
            let k2 = sh.m.i32(2);
            let k3 = sh.m.i32(3);
            let k5 = sh.m.i32(5);
            let k7 = sh.m.i32(7);
            let k11 = sh.m.i32(11);
            // Select chain: idx == 1 -> 2, idx == 3 -> 1, idx == 5 -> 3, else 0.
            let c1 = sh.m.cmp(b0, pred::EQ, tid, k1);
            let c3 = sh.m.cmp(b0, pred::EQ, tid, k3);
            let c5 = sh.m.cmp(b0, pred::EQ, tid, k5);
            let s5 = sh.m.select(b0, c5, k3, k0);
            let s3 = sh.m.select(b0, c3, k1, s5);
            let s1 = sh.m.select(b0, c1, k2, s3);

            // Or-of-EQ boolean chain: idx == 0 || idx == 2 || idx == 7 || idx == 11.
            let b_0 = sh.m.cmp(b0, pred::EQ, tid, k0);
            let b_2 = sh.m.cmp(b0, pred::EQ, tid, k2);
            let b_7 = sh.m.cmp(b0, pred::EQ, tid, k7);
            let b_11 = sh.m.cmp(b0, pred::EQ, tid, k11);
            let o1 = sh.m.bin(b0, Bin::Or, b_0, b_2);
            let o2 = sh.m.bin(b0, Bin::Or, o1, b_7);
            let o3 = sh.m.bin(b0, Bin::Or, o2, b_11);
            let o3_i = sh.m.cast(b0, Cast::ZExt, o3, sh.t.i32);
            let sum = sh.m.bin(b0, Bin::Add, s1, o3_i);
            store_uav_i32(&mut sh, b0, uav, k0, sum);
            sh.m.terminate(b0, Term::Ret);

            sh.m.optimise(opt::FOLD | opt::DEAD);
            let eq_cnt = sh.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| matches!(sh.m.insts[id as usize].op, Op::Cmp(pred::EQ, _, _)))
                .count();
            let lshr_cnt = sh.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| matches!(sh.m.insts[id as usize].op, Op::Bin(Bin::LShr, _, _)))
                .count();
            let dxil = with_c61_opt(mask, || with_driver_guards(0, || sh.finish()));
            (eq_cnt, lshr_cnt, dxil)
        };

        let (eq_off, lshr_off, _) = run(0);
        let (eq_on, lshr_on, _) = run(C61_ANSWERS);
        assert_eq!(eq_off, 7);
        assert_eq!(lshr_off, 0);
        assert_eq!(
            eq_on, 0,
            "all 7 small-domain EQ compares must fold into bitmasks"
        );
        assert_eq!(
            lshr_on, 2,
            "both switch chains must lower to LShr bitmask lookups"
        );
        validate_dual_host(|| run(C61_ANSWERS).2);
    }

    #[test]
    fn c61_shared_rays_reuses_non_overlapping_and_keeps_overlapping_rayqueries() {
        let run = |overlapping: bool, mask: u32| -> (usize, Vec<u8>) {
            let mut sh = isolated_c61_cs(mask);
            let b0 = sh.entry;
            let tlas = sh.rtas_handle(248);
            let uav = sh.root_uav_handle(1);
            let flags1 = sh.m.i32(0x201);
            let flags2 = sh.m.i32(0x204);
            let imask = sh.m.i32(0xFF);
            let f0 = sh.m.f32(0.0f32.to_bits());
            let f1 = sh.m.f32(1.0f32.to_bits());
            let f100 = sh.m.f32(100.0f32.to_bits());
            let void_ty = sh.t.void;
            let i32_ty = sh.t.i32;

            let rq1 = sh.op(
                b0,
                "allocateRayQuery",
                Attr::NoUnwind,
                i32_ty,
                178,
                &[flags1],
            );
            sh.op(
                b0,
                "rayQuery_TraceRayInline",
                Attr::NoUnwind,
                void_ty,
                179,
                &[rq1, tlas, flags1, imask, f0, f0, f0, f0, f0, f0, f1, f100],
            );
            let _ = sh.op(
                b0,
                "rayQuery_Proceed.i1",
                Attr::NoUnwind,
                sh.t.i1,
                180,
                &[rq1],
            );
            let st1_early = if !overlapping {
                Some(sh.op(
                    b0,
                    "rayQuery_StateScalar.i32",
                    Attr::ReadOnly,
                    i32_ty,
                    184,
                    &[rq1],
                ))
            } else {
                None
            };

            let rq2 = sh.op(
                b0,
                "allocateRayQuery",
                Attr::NoUnwind,
                i32_ty,
                178,
                &[flags2],
            );
            sh.op(
                b0,
                "rayQuery_TraceRayInline",
                Attr::NoUnwind,
                void_ty,
                179,
                &[rq2, tlas, flags2, imask, f0, f0, f0, f0, f0, f1, f0, f100],
            );
            let _ = sh.op(
                b0,
                "rayQuery_Proceed.i1",
                Attr::NoUnwind,
                sh.t.i1,
                180,
                &[rq2],
            );
            let st2 = sh.op(
                b0,
                "rayQuery_StateScalar.i32",
                Attr::ReadOnly,
                i32_ty,
                184,
                &[rq2],
            );
            let st1 = st1_early.unwrap_or_else(|| {
                sh.op(
                    b0,
                    "rayQuery_StateScalar.i32",
                    Attr::ReadOnly,
                    i32_ty,
                    184,
                    &[rq1],
                )
            });
            let sum = sh.m.bin(b0, Bin::Add, st1, st2);
            let k0 = sh.m.i32(0);
            store_uav_i32(&mut sh, b0, uav, k0, sum);
            sh.m.terminate(b0, Term::Ret);

            sh.m.optimise(opt::FOLD | opt::DEAD);
            let allocs = count_calls(&sh.m, "dx.op.allocateRayQuery");
            let dxil = with_c61_opt(mask, || with_driver_guards(0, || sh.finish()));
            (allocs, dxil)
        };

        assert_eq!(run(false, 0).0, 2);
        assert_eq!(
            run(false, C61_SHARED_RAYS).0,
            1,
            "non-overlapping RayQueries must collapse to 1 shared local"
        );
        assert_eq!(
            run(true, C61_SHARED_RAYS).0,
            2,
            "overlapping RayQueries MUST remain distinct locals"
        );
        validate_dual_host(|| run(false, C61_SHARED_RAYS).1);
    }

    #[test]
    fn c61_late_lines_sinks_into_branch_without_sinking_into_loop() {
        let mut sh = isolated_c61_cs(C61_LATE_LINES);
        let b0 = sh.entry;
        let b_loop = sh.m.new_block();
        let b_arm = sh.m.new_block();
        let b_exit = sh.m.new_block();

        let uav = sh.root_uav_handle(1);
        let k0 = sh.m.i32(0);
        let k1 = sh.m.i32(1);
        let k4 = sh.m.i32(4);
        let tid = sh.op(b0, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[k0]);
        let k55 = sh.m.i32(0x55);
        let k7 = sh.m.i32(7);
        // Pure op used ONLY in `b_arm` (same loop depth 0) -> MUST sink to `b_arm`!
        let branch_only = sh.m.bin(b0, Bin::Xor, tid, k55);
        // Loop-invariant pure op used inside `b_loop` (depth 1 > 0) -> MUST NOT sink!
        let loop_inv = sh.m.bin(b0, Bin::Add, tid, k7);
        sh.m.terminate(b0, Term::Br(b_loop));

        let iv = sh.m.phi(b_loop, sh.t.i32);
        let acc = sh.m.phi(b_loop, sh.t.i32);
        let next_acc = sh.m.bin(b_loop, Bin::Add, acc, loop_inv);
        let next_iv = sh.m.bin(b_loop, Bin::Add, iv, k1);
        let cont = sh.m.cmp(b_loop, pred::IULT, next_iv, k4);
        sh.m.set_phi(iv, vec![(k0, b0), (next_iv, b_loop)]);
        sh.m.set_phi(acc, vec![(k0, b0), (next_acc, b_loop)]);
        sh.m.terminate(b_loop, Term::CondBr(cont, b_loop, b_arm));

        let out = sh.m.bin(b_arm, Bin::Add, next_acc, branch_only);
        store_uav_i32(&mut sh, b_arm, uav, k0, out);
        sh.m.terminate(b_arm, Term::Br(b_exit));
        sh.m.terminate(b_exit, Term::Ret);

        let V::Inst(branch_id) = branch_only else {
            unreachable!()
        };
        let V::Inst(loop_inv_id) = loop_inv else {
            unreachable!()
        };

        assert!(sh.m.c61_late_lines());
        assert!(
            sh.m.blocks[b_arm].body.contains(&branch_id),
            "pure branch-only op must sink past loop into b_arm"
        );
        assert!(
            sh.m.blocks[b0].body.contains(&loop_inv_id),
            "loop-invariant op MUST NOT sink into deeper loop block b_loop"
        );
        validate_dxil(with_c61_opt(C61_LATE_LINES, || {
            with_driver_guards(0, || sh.finish())
        }));
    }

    #[test]
    fn c61_again_fuses_consecutive_same_condition_blocks_and_validates() {
        let build = |mask: u32| -> (usize, Vec<u8>) {
            let mut sh = isolated_c61_cs(mask);
            let h1 = sh.entry;
            let t1 = sh.m.new_block();
            let m1 = sh.m.new_block();
            let t2 = sh.m.new_block();
            let m2 = sh.m.new_block();

            let uav = sh.root_uav_handle(1);
            let k0 = sh.m.i32(0);
            let k1 = sh.m.i32(1);
            let k4 = sh.m.i32(4);
            let tid = sh.op(h1, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[k0]);
            let bit = sh.m.bin(h1, Bin::And, tid, k1);
            let cond = sh.m.cmp(h1, pred::NE, bit, k0);
            sh.m.terminate(h1, Term::CondBr(cond, t1, m1));

            let a = sh.m.bin(t1, Bin::Add, tid, k1);
            sh.m.terminate(t1, Term::Br(m1));

            let p1 = sh.m.phi(m1, sh.t.i32);
            sh.m.set_phi(p1, vec![(a, t1), (tid, h1)]);
            // Movable pure op between the two `if (cond)` blocks!
            let moved = sh.m.bin(m1, Bin::Shl, tid, k1);
            sh.m.terminate(m1, Term::CondBr(cond, t2, m2));

            let b = sh.m.bin(t2, Bin::Add, p1, moved);
            sh.m.terminate(t2, Term::Br(m2));

            let p2 = sh.m.phi(m2, sh.t.i32);
            sh.m.set_phi(p2, vec![(b, t2), (p1, m1)]);
            store_uav_i32(&mut sh, m2, uav, k4, p2);
            sh.m.terminate(m2, Term::Ret);

            sh.m.optimise(opt::FOLD | opt::REUSE | opt::DEAD);
            let cond_brs =
                sh.m.blocks
                    .iter()
                    .filter(|b| matches!(b.term, Some(Term::CondBr(..))))
                    .count();
            let dxil = with_c61_opt(mask, || with_driver_guards(0, || sh.finish()));
            (cond_brs, dxil)
        };

        assert_eq!(build(0).0, 2);
        assert_eq!(
            build(C61_AGAIN).0,
            1,
            "consecutive identical-condition ifs must fuse into 1 CondBr"
        );
        validate_dual_host(|| build(C61_AGAIN).1);
    }

    #[test]
    fn c61_folds_and_edges_lower_select_factoring_and_normalize_eps_fma() {
        let build = |mask: u32| -> (usize, usize, Vec<u8>) {
            let mut sh = isolated_c61_cs(mask);
            let b0 = sh.entry;
            let srv = sh.root_srv_handle(0);
            let uav = sh.root_uav_handle(1);
            let k0 = sh.m.i32(0);
            let k4 = sh.m.i32(4);
            let undef = sh.m.undef(sh.t.i32);
            let m15 = sh.m.i8(15);
            let ld = sh.op(
                b0,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                139,
                &[srv, k0, undef, m15, k4],
            );
            let x = sh.m.extract(b0, ld, 0);
            let y = sh.m.extract(b0, ld, 1);
            let z = sh.m.extract(b0, ld, 2);
            let t = sh.m.extract(b0, ld, 3);

            // Same-condition factored `Add` + negated condition:
            //   `!(x >= 0) ? (x + y) : (x + t)` -> `x + Select(x >= 0, t, y)` (saves 1 FAdd + 1 Xor!)
            let zf = sh.m.f32(0.0f32.to_bits());
            let k_true = sh.m.bool(true);
            let ge0 = sh.m.cmp(b0, pred::OGE, x, zf);
            let not_ge0 = sh.m.bin(b0, Bin::Xor, ge0, k_true);
            let add_a = sh.m.bin(b0, Bin::Add, x, y);
            let add_b = sh.m.bin(b0, Bin::Add, x, t);
            let nx = sh.m.select(b0, not_ge0, add_a, add_b);

            // Normalize with epsilon: `rsqrt(max(nx*nx + y*y + z*z, 1e-12))`
            let xx = sh.m.bin(b0, Bin::Mul, nx, nx);
            let yy = sh.m.bin(b0, Bin::Mul, y, y);
            let zz = sh.m.bin(b0, Bin::Mul, z, z);
            let d1 = sh.m.bin(b0, Bin::Add, yy, zz);
            let d2 = sh.m.bin(b0, Bin::Add, xx, d1);
            let eps = sh.m.f32(1e-12f32.to_bits());
            let safe_d = sh.op(b0, "binary.f32", Attr::ReadNone, sh.t.f32, 35, &[d2, eps]);
            let inv_len = sh.op(b0, "unary.f32", Attr::ReadNone, sh.t.f32, 25, &[safe_d]);
            let out_f = sh.m.bin(b0, Bin::Mul, nx, inv_len);
            let out_i = sh.m.cast(b0, Cast::Bitcast, out_f, sh.t.i32);
            store_uav_i32(&mut sh, b0, uav, k0, out_i);
            sh.m.terminate(b0, Term::Ret);

            sh.m.optimise(opt::FOLD | opt::DEAD);
            let fmax_cnt = sh.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(&sh.m.insts[id as usize].op, Op::Call(f, a)
                        if sh.m.funcs[*f as usize].name == "dx.op.binary.f32"
                        && sh.m.int_k(a[0]).is_some_and(|(_, c)| c == 35))
                })
                .count();
            let fadd_cnt = sh.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(sh.m.insts[id as usize].op, Op::Bin(Bin::Add, ..))
                        && sh.m.types[sh.m.insts[id as usize].ty.0 as usize] == TypeDef::Float
                })
                .count();
            let dxil = with_c61_opt(mask, || with_driver_guards(0, || sh.finish()));
            (fadd_cnt, fmax_cnt, dxil)
        };

        assert_eq!(build(0).0, 4);
        assert_eq!(build(0).1, 1);
        let (fadd_on, fmax_on, _) = build(C61_FOLDS | C61_EDGES);
        assert_eq!(
            fadd_on, 3,
            "same-condition Select(c, x+y, x+t) must factor into single FAdd(x, Select(c, y, t))"
        );
        assert_eq!(fmax_on, 0, "normalize(0) FMax epsilon must fold into FMad");
        validate_dual_host(|| build(C61_FOLDS | C61_EDGES).2);
    }

    #[test]
    fn c61_folds_rejects_strict_ogt_and_canonicalizes_neg_zero() {
        // 1. Strict `x > 0.0 ? -t : t` MUST NOT fold (wrong at x == +0.0).
        let mut sh_ogt = isolated_c61_cs(C61_FOLDS);
        let b0 = sh_ogt.entry;
        let srv = sh_ogt.root_srv_handle(0);
        let uav = sh_ogt.root_uav_handle(1);
        let k0 = sh_ogt.m.i32(0);
        let k4 = sh_ogt.m.i32(4);
        let undef = sh_ogt.m.undef(sh_ogt.t.i32);
        let m15 = sh_ogt.m.i8(15);
        let ld = sh_ogt.op(
            b0,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            sh_ogt.t.res_ret,
            139,
            &[srv, k0, undef, m15, k4],
        );
        let x = sh_ogt.m.extract(b0, ld, 0);
        let t = sh_ogt.m.extract(b0, ld, 1);
        let zf = sh_ogt.m.f32(0.0f32.to_bits());
        let gt0 = sh_ogt.m.cmp(b0, pred::OGT, x, zf);
        let neg_t = sh_ogt.m.bin(b0, Bin::Sub, zf, t);
        let sel = sh_ogt.m.select(b0, gt0, neg_t, t);
        let sel_i = sh_ogt.m.cast(b0, Cast::Bitcast, sel, sh_ogt.t.i32);
        store_uav_i32(&mut sh_ogt, b0, uav, k0, sel_i);
        sh_ogt.m.terminate(b0, Term::Ret);
        let _ = sh_ogt.m.c61_folds();
        let V::Inst(sel_id) = sel else { unreachable!() };
        assert!(
            matches!(sh_ogt.m.insts[sel_id as usize].op, Op::Select(c, _, _) if c == gt0),
            "strict OGT (x > 0.0) must NOT fold because +0.0 disagrees"
        );
        let has_sign_xor = sh_ogt.m.blocks[0].body.iter().any(|&id| {
            matches!(sh_ogt.m.insts[id as usize].op, Op::Bin(Bin::And | Bin::Xor, _, rhs)
                if sh_ogt.m.int_k(rhs).is_some_and(|(_, k)| k as u32 == 0x8000_0000))
        });
        assert!(!has_sign_xor, "strict OGT must not emit sign-bit XOR fold");

        // 2. Verify scalar bit-exact equivalence across {+0.0, -0.0, +1.0, -1.0} for `x >= 0 ? -t : t`.
        for x_val in [0.0f32, -0.0f32, 1.0f32, -1.0f32] {
            for t_val in [0.25f32, -0.75f32] {
                let expected = if x_val >= 0.0 { -t_val } else { t_val };
                let x_canon = x_val + 0.0f32;
                let sign = x_canon.to_bits() & 0x8000_0000;
                let mask = sign ^ 0x8000_0000;
                let got = f32::from_bits(t_val.to_bits() ^ mask);
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "mismatch for x={x_val} (bits={:#x}), t={t_val}",
                    x_val.to_bits()
                );
            }
        }
    }

    #[test]
    fn c61_edges_handles_cross_block_dot_and_rejects_large_fmax_epsilon() {
        // 1. Cross-block DotCall (`b0` defines `dot3` + `FAdd(dot, 1e-6)`, `b1` runs `rsqrt`):
        //    MUST splice FMads into `b0` (zero dangling instructions) and pass dual-host dxil.dll!
        let build_cross_block = || -> Vec<u8> {
            let mut sh = isolated_c61_cs(C61_EDGES);
            let b0 = sh.entry;
            let b1 = sh.m.new_block();
            let srv = sh.root_srv_handle(0);
            let uav = sh.root_uav_handle(1);
            let k0 = sh.m.i32(0);
            let k4 = sh.m.i32(4);
            let undef = sh.m.undef(sh.t.i32);
            let m15 = sh.m.i8(15);
            let ld = sh.op(
                b0,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                139,
                &[srv, k0, undef, m15, k4],
            );
            let x = sh.m.extract(b0, ld, 0);
            let y = sh.m.extract(b0, ld, 1);
            let z = sh.m.extract(b0, ld, 2);
            let dot = sh.op(
                b0,
                "dot3.f32",
                Attr::ReadNone,
                sh.t.f32,
                55,
                &[x, y, z, x, y, z],
            );
            let eps = sh.m.f32(1e-6f32.to_bits());
            let safe_d = sh.m.bin(b0, Bin::Add, dot, eps);
            sh.m.terminate(b0, Term::Br(b1));

            let inv = sh.op(b1, "unary.f32", Attr::ReadNone, sh.t.f32, 25, &[safe_d]);
            let inv_i = sh.m.cast(b1, Cast::Bitcast, inv, sh.t.i32);
            store_uav_i32(&mut sh, b1, uav, k0, inv_i);
            sh.m.terminate(b1, Term::Ret);

            assert!(
                sh.m.c61_edges(),
                "cross-block FAdd(dot3, 1e-6) must fold cleanly"
            );
            sh.m.opt_c61_mask = 0;
            with_c61_opt(0, || with_driver_guards(0, || sh.finish()))
        };
        validate_dual_host(build_cross_block);

        // 2. `FMax(dot, 1e-5)` MUST be rejected (1e-5 > 1e-12 clamp error ceiling).
        let mut sh_big = isolated_c61_cs(C61_EDGES);
        let b0 = sh_big.entry;
        let srv = sh_big.root_srv_handle(0);
        let uav = sh_big.root_uav_handle(1);
        let k0 = sh_big.m.i32(0);
        let k4 = sh_big.m.i32(4);
        let undef = sh_big.m.undef(sh_big.t.i32);
        let m15 = sh_big.m.i8(15);
        let ld = sh_big.op(
            b0,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            sh_big.t.res_ret,
            139,
            &[srv, k0, undef, m15, k4],
        );
        let x = sh_big.m.extract(b0, ld, 0);
        let y = sh_big.m.extract(b0, ld, 1);
        let xx = sh_big.m.bin(b0, Bin::Mul, x, x);
        let yy = sh_big.m.bin(b0, Bin::Mul, y, y);
        let dot = sh_big.m.bin(b0, Bin::Add, xx, yy);
        let big_eps = sh_big.m.f32(1e-5f32.to_bits());
        let safe_d = sh_big.op(
            b0,
            "binary.f32",
            Attr::ReadNone,
            sh_big.t.f32,
            35,
            &[dot, big_eps],
        );
        let inv = sh_big.op(b0, "unary.f32", Attr::ReadNone, sh_big.t.f32, 25, &[safe_d]);
        let inv_i = sh_big.m.cast(b0, Cast::Bitcast, inv, sh_big.t.i32);
        store_uav_i32(&mut sh_big, b0, uav, k0, inv_i);
        sh_big.m.terminate(b0, Term::Ret);
        assert!(
            !sh_big.m.c61_edges(),
            "FMax(dot, 1e-5) must NOT fold to dot + 1e-5"
        );
    }

    #[test]
    fn c61_least_texel_replaces_min4_gather_with_minimum_reduction_sampler() {
        let build = |mask: u32| -> (usize, usize, u32, Vec<u8>) {
            let mut sh = isolated_c61_cs(mask);
            sh.m.opt_min_filter_supported = true;
            sh.samplers = 1;
            let point_clamp = StaticSampler {
                filter: 0x00,
                address: [3, 3, 3],
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                comparison: 1,
                border: 0,
                min_lod: 0.0,
                max_lod: 0.0,
            };
            sh.static_sampler_descs.push(point_clamp);

            let b0 = sh.entry;
            let tex = sh.promoted_srv_handle(0, 2, 9); // Texture2D<float4>
            let samp = sh.sampler_handle(b0, 0);
            let uav = sh.root_uav_handle(1);
            let k0 = sh.m.i32(0);
            let f_half = sh.m.f32(0.5f32.to_bits());
            let fu = sh.m.undef(sh.t.f32);
            let res_ty = sh.t.res_ret;
            let g = sh.op(
                b0,
                "textureGather.f32",
                Attr::ReadOnly,
                res_ty,
                73,
                &[tex, samp, f_half, f_half, fu, fu, k0, k0, k0],
            );
            let r0 = sh.m.extract(b0, g, 0);
            let r1 = sh.m.extract(b0, g, 1);
            let r2 = sh.m.extract(b0, g, 2);
            let r3 = sh.m.extract(b0, g, 3);
            let f32_ty = sh.t.f32;
            let m01 = sh.op(b0, "binary.f32", Attr::ReadNone, f32_ty, 36, &[r0, r1]);
            let m23 = sh.op(b0, "binary.f32", Attr::ReadNone, f32_ty, 36, &[r2, r3]);
            let m_all = sh.op(b0, "binary.f32", Attr::ReadNone, f32_ty, 36, &[m01, m23]);
            let bits = sh.m.cast(b0, Cast::Bitcast, m_all, sh.t.i32);
            store_uav_i32(&mut sh, b0, uav, k0, bits);
            sh.m.terminate(b0, Term::Ret);

            let did_rewrite = sh.c61_least_texel();
            if mask & C61_LEAST_TEXEL != 0 {
                assert!(did_rewrite);
            } else {
                assert!(!did_rewrite);
            }
            let reached = sh.m.reached();
            sh.m.drop_dead(&reached);
            let gathers = count_calls(&sh.m, "dx.op.textureGather");
            let samples = count_calls(&sh.m, "dx.op.sampleLevel");
            let samp_cnt = sh.samplers;
            let dxil = with_c61_opt(mask, || with_driver_guards(0, || sh.finish()));
            (gathers, samples, samp_cnt, dxil)
        };

        assert_eq!(build(0).0, 1);
        assert_eq!(build(0).1, 0);
        let (g_on, s_on, samp_cnt, _) = build(C61_LEAST_TEXEL);
        assert_eq!(g_on, 0, "min-only gather4 must be replaced");
        assert_eq!(
            s_on, 1,
            "replaced with single minimum-reduction sampleLevel"
        );
        assert_eq!(samp_cnt, 2, "minimum-reduction static sampler allocated");
        validate_dual_host(|| build(C61_LEAST_TEXEL).3);
        assert_eq!(with_c61_opt(C61_ALL, crate::emit::c61_opt), C61_ALL);

        // Non-canonical address mode (`[1, 1, 1]` wrap) MUST NOT synthesize an unlisted `0x114` sampler!
        let mut sh_noncanon = isolated_c61_cs(C61_LEAST_TEXEL);
        sh_noncanon.m.opt_min_filter_supported = true;
        sh_noncanon.samplers = 1;
        sh_noncanon.static_sampler_descs.push(StaticSampler {
            filter: 0x00,
            address: [1, 1, 1],
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison: 1,
            border: 0,
            min_lod: 0.0,
            max_lod: 0.0,
        });
        let b0 = sh_noncanon.entry;
        let tex = sh_noncanon.promoted_srv_handle(0, 2, 9);
        let samp = sh_noncanon.sampler_handle(b0, 0);
        let uav = sh_noncanon.root_uav_handle(1);
        let k0 = sh_noncanon.m.i32(0);
        let f_half = sh_noncanon.m.f32(0.5f32.to_bits());
        let fu = sh_noncanon.m.undef(sh_noncanon.t.f32);
        let res_ty = sh_noncanon.t.res_ret;
        let g = sh_noncanon.op(
            b0,
            "textureGather.f32",
            Attr::ReadOnly,
            res_ty,
            73,
            &[tex, samp, f_half, f_half, fu, fu, k0, k0, k0],
        );
        let r0 = sh_noncanon.m.extract(b0, g, 0);
        let r1 = sh_noncanon.m.extract(b0, g, 1);
        let r2 = sh_noncanon.m.extract(b0, g, 2);
        let r3 = sh_noncanon.m.extract(b0, g, 3);
        let f32_ty = sh_noncanon.t.f32;
        let m01 = sh_noncanon.op(b0, "binary.f32", Attr::ReadNone, f32_ty, 36, &[r0, r1]);
        let m23 = sh_noncanon.op(b0, "binary.f32", Attr::ReadNone, f32_ty, 36, &[r2, r3]);
        let m_all = sh_noncanon.op(b0, "binary.f32", Attr::ReadNone, f32_ty, 36, &[m01, m23]);
        let bits = sh_noncanon
            .m
            .cast(b0, Cast::Bitcast, m_all, sh_noncanon.t.i32);
        store_uav_i32(&mut sh_noncanon, b0, uav, k0, bits);
        sh_noncanon.m.terminate(b0, Term::Ret);
        assert!(
            !sh_noncanon.c61_least_texel(),
            "non-canonical [1,1,1] static sampler must NOT be synthesized by C61_LEAST_TEXEL"
        );
        assert_eq!(sh_noncanon.samplers, 1);
    }

    #[test]
    fn c61_folds_sign_shift_cmp_fneg_and_pure_cse_validate_dual_host() {
        let build = || -> (usize, usize, usize, Vec<u8>) {
            let mut sh = isolated_c61_cs(C61_FOLDS);
            sh.m.fast_math = 0x08; // nsz
            let b0 = sh.entry;
            let srv = sh.root_srv_handle(0);
            let uav = sh.root_uav_handle(1);
            let k0 = sh.m.i32(0);
            let k4 = sh.m.i32(4);
            let k31 = sh.m.i32(31);
            let undef = sh.m.undef(sh.t.i32);
            let m15 = sh.m.i8(15);

            let res_i_ty = sh.m.named_struct("dx.types.ResRet.i32", vec![sh.t.i32; 5]);
            let ld_i = sh.op(
                b0,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                res_i_ty,
                139,
                &[srv, k0, undef, m15, k4],
            );
            let x_i = sh.m.extract(b0, ld_i, 0);
            // Pattern 1: `(x >> 31) != 0` -> `icmp slt x, 0` (eliminates `lshr`!).
            let sign_shr = sh.m.bin(b0, Bin::LShr, x_i, k31);
            let is_neg = sh.m.cmp(b0, pred::NE, sign_shr, k0);
            // Pattern 2: duplicate `extract(ld_i, 0)` + `fadd(a, fsub(0.0, b))` -> `fsub(a, b)` + CSE!
            let x_i_dup = sh.m.extract(b0, ld_i, 0);
            let y_i = sh.m.extract(b0, ld_i, 1);
            let af = sh.m.cast(b0, Cast::Bitcast, x_i_dup, sh.t.f32);
            let bf = sh.m.cast(b0, Cast::Bitcast, y_i, sh.t.f32);
            let zf = sh.m.f32(0.0f32.to_bits());
            let neg_b = sh.m.bin(b0, Bin::Sub, zf, bf);
            let sum = sh.m.bin(b0, Bin::Add, af, neg_b);
            let sum_i = sh.m.cast(b0, Cast::Bitcast, sum, sh.t.i32);
            let out_i = sh.m.select(b0, is_neg, sum_i, x_i);
            store_uav_i32(&mut sh, b0, uav, k0, out_i);
            sh.m.terminate(b0, Term::Ret);

            assert!(sh.m.c61_folds());
            let reached = sh.m.reached();
            sh.m.drop_dead(&reached);
            let lshrs = sh.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| matches!(sh.m.insts[id as usize].op, Op::Bin(Bin::LShr, ..)))
                .count();
            let slts = sh.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| matches!(sh.m.insts[id as usize].op, Op::Cmp(pred::SLT, ..)))
                .count();
            let ext0s = sh.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| matches!(sh.m.insts[id as usize].op, Op::Extract(s, 0) if s == ld_i))
                .count();
            sh.m.opt_c61_mask = 0;
            let dxil = with_c61_opt(0, || with_driver_guards(0, || sh.finish()));
            (lshrs, slts, ext0s, dxil)
        };

        let (lshrs, slts, ext0s, _) = build();
        assert_eq!(lshrs, 0, "(x >> 31) != 0 must eliminate lshr");
        assert_eq!(slts, 1, "(x >> 31) != 0 must fold to icmp slt x, 0");
        assert_eq!(
            ext0s, 1,
            "c61_pure_cse must deduplicate identical extractvalue"
        );
        validate_dual_host(|| build().3);
    }
}
