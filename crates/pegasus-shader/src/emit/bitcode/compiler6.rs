//! Clean-room PegasusVI Compiler 6.0 Structured SSA DXIL IR Optimizer (`compiler6`).
//!
//! Modular, vendor-neutral, IEEE-754 & memory-model sound optimization passes
//! gated by `PEGASUS_C6_OPT` (`C6_*`, default all-ON; `0` disables all):
//! - **Pass C6-1 (`C6_LOAD4_COALESCE`, `0x01`)**: Coalesces adjacent same-base
//!   32-bit `rawBufferLoad.{f32,i32}` scalar loads (`+0/+4/+8/+12`, including
//!   cross-type `.f32`/`.i32` via pure `Bitcast` and alignment-proven non-wrapping
//!   `Add`/`Or` offsets) into wider `mask = 3/7/15` vector loads within a basic
//!   block with zero intervening aliasing stores or barriers, and unifies same-row
//!   `cbufferLoadLegacy.{f32,i32}` calls within a block.
//! - **Pass C6-2 (`C6_ARM_HOIST_SINK`, `0x02`)**: Bounded hoisting of identical
//!   pure / read-only CBV & SRV loads duplicated across both arms of structured
//!   `if/else` diamonds above the branch (pressure-capped), and post-merge
//!   sinking of identical single-use tail pure ops (`<= 1` differing operand slot
//!   so Phi/VGPR pressure never increases).
//! - **Pass C6-3 (`C6_REDUNDANT_RELOAD`, `0x04`)**: Dominator and intra-block
//!   elimination of redundant read-only CBV (`cbufferLoadLegacy`, including
//!   cross-type `.f32`/`.i32`) and read-only raw-SRV (`rawBufferLoad`, including
//!   sub-mask and lane-shifted slice subsumption) loads whenever exact path
//!   analysis proves no intervening aliasing UAV store or barrier can invalidate
//!   the source.
//! - **Pass C6-4 (`C6_DEAD_DESC_MASK`, `0x08`)**: Monotone-upward known-zero-bit
//!   dataflow stripping provably redundant bit-masks (`& mask`) on descriptor
//!   indices and table offsets whose cleared bits are already zero or subsumed by
//!   downstream shifts, masks, or heap-limit `UMin` clamps.

use super::{
    Attr, Bin, Cast, Const, FastMap, Inst, Module, Op, Term, Ty, TypeDef, V, for_each_operand, opt,
    rewrite_operands, successors,
};
use crate::emit::shader::CONSTANTS_REACH;
use crate::emit::{C6_ARM_HOIST_SINK, C6_DEAD_DESC_MASK, C6_LOAD4_COALESCE, C6_REDUNDANT_RELOAD};

/// Maximum intra-block instruction window for `C6_LOAD4_COALESCE` to keep live ranges tight.
const MAX_C6_COALESCE_WINDOW: usize = 64;
/// Maximum hoisted instructions per structured `if/else` diamond (`C6_ARM_HOIST_SINK`).
const MAX_C6_DIAMOND_HOIST: usize = 6;
/// Maximum sunk tail pure instructions per structured `if/else` diamond (`C6_ARM_HOIST_SINK`).
const MAX_C6_DIAMOND_SINK: usize = 8;
/// Maximum combined instruction count of both diamond arms eligible for hoisting.
const MAX_C6_DIAMOND_ARM_INSTS: usize = 256;
/// Maximum head-block live-out register count permitting diamond hoisting.
const MAX_C6_DIAMOND_HEAD_LIVE: usize = 96;
/// Maximum dominator-tree path instruction distance for cross-block reload elimination.
const MAX_C6_RELOAD_DOM_DIST: usize = 256;
/// Maximum intra-block instruction distance for redundant reload elimination.
const MAX_C6_RELOAD_LOCAL_DIST: usize = 128;
/// Maximum intermediate blocks inspected when proving a dominator path write/barrier-free.
const MAX_C6_PATH_VISIT_BLOCKS: usize = 32;
/// Maximum byte offset for pure-constant raw buffer coalescing (`MAX_BYTE` clamp ceiling).
const MAX_C6_CONST_RAW_END: u32 = 0x7FFF_FFC0;

/// Compact dominance + loop-depth view shared across Compiler 6.0 passes.
struct C6Dom {
    order: Vec<usize>,
    idom: Vec<usize>,
    children: Vec<Vec<usize>>,
    preds: Vec<Vec<usize>>,
    tin: Vec<u32>,
    tout: Vec<u32>,
    loop_depth: Vec<u32>,
}

impl C6Dom {
    fn build(m: &Module) -> Self {
        let nb = m.blocks.len();
        let tree = m.dominator_tree();
        let mut tin = vec![0u32; nb];
        let mut tout = vec![0u32; nb];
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
            children: tree.children,
            preds: tree.preds,
            tin,
            tout,
            loop_depth,
        }
    }

    #[inline]
    fn dominates(&self, a: usize, b: usize) -> bool {
        let nb = self.tin.len();
        a < nb
            && b < nb
            && self.tin[a] != 0
            && self.tin[b] != 0
            && self.tin[a] <= self.tin[b]
            && self.tout[b] <= self.tout[a]
    }

    /// Dominator-tree instruction distance from `anc` down to `pos` in `bi`.
    /// Rejects paths that cross into a deeper loop than `anc`.
    fn dom_path_dist(&self, m: &Module, anc: usize, bi: usize, pos: usize) -> Option<usize> {
        if anc == bi {
            return Some(0);
        }
        if !self.dominates(anc, bi) {
            return None;
        }
        let anc_ld = self.loop_depth[anc];
        let mut d = pos;
        let mut cur = self.idom[bi];
        let mut hops = 0usize;
        while cur != anc {
            if cur >= self.idom.len() || hops >= 512 {
                return None;
            }
            if self.loop_depth[cur] > anc_ld {
                return None;
            }
            d = d.saturating_add(m.blocks[cur].body.len());
            let next = self.idom[cur];
            if next == cur {
                return None;
            }
            cur = next;
            hops += 1;
        }
        Some(d)
    }
}

/// Returns a bitmask of bits strictly above the highest set bit of `upper`.
#[inline]
fn upper_zero_mask_from_bound(upper: u32) -> u32 {
    if upper == 0 {
        u32::MAX
    } else {
        let cover = u32::MAX >> upper.leading_zeros();
        !cover
    }
}

#[inline]
fn is_int_comm(op: Bin, ty: &TypeDef) -> bool {
    matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
        && matches!(ty, TypeDef::Int(_))
}

#[inline]
pub(in crate::emit) fn is_barrier_call(m: &Module, callee: u32) -> bool {
    let decl = &m.funcs[callee as usize];
    decl.attr == Some(Attr::NoDuplicate) || decl.name.starts_with("dx.op.barrier")
}

/// Checks if a `dx.op.annotateHandle` / `createHandleFromBinding` handle is a UAV
/// (`props.0 & 0x1000 != 0` or `res_class == 1`). Unknown/unannotated handles return `true`
/// (fail-closed conservative aliasing).
fn handle_is_uav_or_unknown(m: &Module, handle: V) -> bool {
    let V::Inst(hid) = handle else {
        return true;
    };
    let Op::Call(callee, args) = &m.insts[hid as usize].op else {
        return true;
    };
    let name = m.funcs[*callee as usize].name.as_str();
    if name == "dx.op.annotateHandle" {
        if let Some(&V::Const(prop_cid)) = args.get(2)
            && let Const::Aggregate(fields) = &m.consts[prop_cid as usize].1
            && let Some(&f0) = fields.first()
            && let Const::Int(kind_word) = m.consts[f0 as usize].1
        {
            return (kind_word as u32 & 0x1000) != 0;
        }
        return true;
    }
    if name == "dx.op.createHandleFromBinding" {
        if let Some(&V::Const(bind_cid)) = args.get(1)
            && let Const::Aggregate(fields) = &m.consts[bind_cid as usize].1
            && let Some(&f3) = fields.get(3)
            && let Const::Int(res_class) = m.consts[f3 as usize].1
        {
            // ResourceClass: 0 = SRV, 1 = UAV, 2 = CBV, 3 = Sampler.
            return res_class == 1;
        }
        return true;
    }
    true
}

/// Whitelist of strictly lane-pure, memory-free, derivative-free DXIL calls safe to
/// hoist above or sink below structured `if/else` diamonds.
pub(in crate::emit) fn is_c6_pure_alu_call(m: &Module, callee: u32, args: &[V]) -> bool {
    // Every whitelisted overload takes a literal i32 opcode, including the
    // non-unary families. No other argument in these families is an immarg.
    let Some((32, code)) = args.first().and_then(|&v| m.int_k(v)) else {
        return false;
    };
    let name = m.funcs[callee as usize].name.as_str();
    match name {
        "dx.op.unary.f32" | "dx.op.unary.f16" | "dx.op.unary.i32" => {
            // Strictly exclude quad derivatives (opcodes 83..=86).
            !(83..=86).contains(&code)
        }
        "dx.op.binary.f32"
        | "dx.op.binary.f16"
        | "dx.op.binary.i32"
        | "dx.op.binary.i16"
        | "dx.op.binary.i64"
        | "dx.op.tertiary.f32"
        | "dx.op.tertiary.f16"
        | "dx.op.tertiary.i32"
        | "dx.op.unaryBits.i32"
        | "dx.op.unaryBits.i64"
        | "dx.op.dot2.f32"
        | "dx.op.dot3.f32"
        | "dx.op.dot4.f32"
        | "dx.op.dot2.f16"
        | "dx.op.dot3.f16"
        | "dx.op.dot4.f16"
        | "dx.op.legacyF16ToF32"
        | "dx.op.legacyF32ToF16" => true,
        _ => name.starts_with("dx.op.isSpecialFloat."),
    }
}

/// Canonical structural key for pure / read-only instructions hoisted across diamond arms.
#[derive(Clone, PartialEq, Eq, Hash)]
enum HoistKey {
    Bin(u8, Ty, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(Ty, V, V, V),
    Extract(Ty, V, u32),
    Call(u32, Vec<V>),
}

impl Module {
    /// Runs per-round Compiler 6.0 passes inside `Module::optimise`.
    pub(crate) fn c6_optimise_round(&mut self, passes: u32) -> bool {
        let mask = self.opt_c6_mask;
        if mask == 0 {
            return false;
        }
        let mut changed = false;
        if passes & opt::FOLD != 0 {
            if mask & C6_DEAD_DESC_MASK != 0 {
                changed |= self.c6_strip_dead_desc_masks();
            }
            if mask & C6_LOAD4_COALESCE != 0 {
                changed |= self.c6_coalesce_scalar_loads();
            }
        }
        if passes & (opt::REUSE | opt::FIXED | opt::LOADS) != 0 {
            if mask & C6_REDUNDANT_RELOAD != 0 {
                changed |= self.c6_elim_redundant_reloads();
            }
            if mask & C6_ARM_HOIST_SINK != 0 {
                changed |= self.c6_hoist_sink_diamond_arms();
            }
        }
        changed
    }

    /// Runs final CFG-preserving post-DCE Compiler 6.0 passes once DCE and CFG
    /// simplification expose newly adjacent loads and clean descriptor index chains.
    pub(crate) fn c6_optimise_post_dce(&mut self, passes: u32) -> bool {
        let mask = self.opt_c6_mask;
        if mask == 0 || passes & opt::DEAD == 0 || passes & opt::FOLD == 0 {
            return false;
        }
        let mut changed = false;
        if mask & C6_DEAD_DESC_MASK != 0 {
            changed |= self.c6_strip_dead_desc_masks();
        }
        if mask & C6_LOAD4_COALESCE != 0 {
            changed |= self.c6_coalesce_scalar_loads();
        }
        changed
    }

    /// Computes sound monotone-upward 32-bit known-zero-bit masks (`1` at bit `k`
    /// guarantees bit `k` is ALWAYS `0` at runtime).
    ///
    /// Starting at `0` (nothing known zero) and monotonically growing upward ensures
    /// soundness at every iteration on arbitrary reducible and irreducible CFGs.
    pub(in crate::emit) fn c6_compute_known_zeros(&self, order: &[usize]) -> Vec<u32> {
        let n = self.insts.len();
        let mut kz = vec![0u32; n];
        if n == 0 || order.is_empty() {
            return kz;
        }
        let shifts_fn = self.shifts_func_ids();

        let kz_of = |v: V, kz: &[u32]| -> u32 {
            if let Some((bits, k)) = self.int_k(v) {
                if bits <= 32 {
                    return !(k as u32);
                }
                return 0;
            }
            match v {
                V::Inst(id) => kz[id as usize],
                _ => 0,
            }
        };

        for _ in 0..6 {
            let mut grew = false;
            for &bi in order {
                for &id in self.blocks[bi].phis.iter().chain(&self.blocks[bi].body) {
                    if self.int_bits_of(self.insts[id as usize].ty) != Some(32) {
                        continue;
                    }
                    let next = match &self.insts[id as usize].op {
                        Op::Bin(Bin::And, a, b) => kz_of(*a, &kz) | kz_of(*b, &kz),
                        Op::Bin(Bin::Or, a, b) | Op::Bin(Bin::Xor, a, b) => {
                            kz_of(*a, &kz) & kz_of(*b, &kz)
                        }
                        Op::Bin(Bin::Shl, a, b) => match self.int_k(*b) {
                            Some((_, 0)) => kz_of(*a, &kz),
                            Some((_, s)) if s < 32 => {
                                let s = s as u32;
                                (kz_of(*a, &kz) << s) | ((1u32 << s) - 1)
                            }
                            _ => 0,
                        },
                        Op::Bin(Bin::LShr, a, b) => match self.int_k(*b) {
                            Some((_, 0)) => kz_of(*a, &kz),
                            Some((_, s)) if s < 32 => {
                                let s = s as u32;
                                (kz_of(*a, &kz) >> s) | !((1u32 << (32 - s)) - 1)
                            }
                            _ => 0,
                        },
                        Op::Bin(Bin::Add, a, b) => {
                            let ka = kz_of(*a, &kz);
                            let kb = kz_of(*b, &kz);
                            let tz = ka.trailing_ones().min(kb.trailing_ones());
                            let low_zeros = if tz >= 32 {
                                u32::MAX
                            } else if tz == 0 {
                                0
                            } else {
                                (1u32 << tz) - 1
                            };
                            let max_a = !ka;
                            let max_b = !kb;
                            let high_zeros = max_a
                                .checked_add(max_b)
                                .map_or(0, upper_zero_mask_from_bound);
                            low_zeros | high_zeros
                        }
                        Op::Bin(Bin::Mul, a, b) => {
                            let ka = kz_of(*a, &kz);
                            let kb = kz_of(*b, &kz);
                            let tz = ka.trailing_ones().saturating_add(kb.trailing_ones());
                            let low_zeros = if tz >= 32 {
                                u32::MAX
                            } else if tz == 0 {
                                0
                            } else {
                                (1u32 << tz) - 1
                            };
                            let max_a = !ka;
                            let max_b = !kb;
                            let high_zeros = max_a
                                .checked_mul(max_b)
                                .map_or(0, upper_zero_mask_from_bound);
                            low_zeros | high_zeros
                        }
                        Op::Bin(Bin::UDiv, a, b) => match self.int_k(*b) {
                            Some((_, kb)) if kb > 0 && kb <= u64::from(u32::MAX) => {
                                let ub = (!kz_of(*a, &kz)) / (kb as u32);
                                upper_zero_mask_from_bound(ub)
                            }
                            _ => 0,
                        },
                        Op::Bin(Bin::URem, a, b) => match self.int_k(*b) {
                            Some((_, kb)) if kb > 0 && kb <= u64::from(u32::MAX) => {
                                let ub = (!kz_of(*a, &kz)).min((kb as u32) - 1);
                                upper_zero_mask_from_bound(ub)
                            }
                            _ => 0,
                        },
                        Op::Cast(Cast::ZExt, src) => match self.int_bits_of(self.type_of(*src)) {
                            Some(bits) if bits < 32 => {
                                let hi = !((1u32 << bits) - 1);
                                let low_mask = (1u32 << bits) - 1;
                                let src_kz = if let Some((_, k)) = self.int_k(*src) {
                                    (!(k as u32)) & low_mask
                                } else {
                                    0
                                };
                                hi | src_kz
                            }
                            _ => 0,
                        },
                        Op::Cast(Cast::Bitcast, _) => {
                            if shifts_fn
                                .is_some_and(|sf| self.is_slot_shifts_value(id, sf).is_some())
                            {
                                // `t253` entries are strictly `{0, 4, 8, 12, 0x80}`.
                                !0x0000_008Cu32
                            } else {
                                0
                            }
                        }
                        Op::Extract(V::Inst(src), 0) => {
                            if shifts_fn.is_some_and(|sf| self.is_slot_shifts_load(*src, sf)) {
                                !0x0000_008Cu32
                            } else {
                                0
                            }
                        }
                        Op::Select(_, t, f) => kz_of(*t, &kz) & kz_of(*f, &kz),
                        Op::Phi(edges) => {
                            let mut any = false;
                            let mut acc = u32::MAX;
                            for &(val, _) in edges {
                                if val == V::Inst(id) {
                                    continue;
                                }
                                any = true;
                                acc &= kz_of(val, &kz);
                            }
                            if any { acc } else { 0 }
                        }
                        Op::Call(f, args) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            let code = args.first().and_then(|&c| self.int_k(c)).map(|k| k.1);
                            match (name, code) {
                                // UMin(40): bounded above by min(ub(a), ub(b)).
                                ("dx.op.binary.i32", Some(40)) if args.len() == 3 => {
                                    let ub = (!kz_of(args[1], &kz)).min(!kz_of(args[2], &kz));
                                    upper_zero_mask_from_bound(ub)
                                }
                                // UMax(39): bounded above by max(ub(a), ub(b)).
                                ("dx.op.binary.i32", Some(39)) if args.len() == 3 => {
                                    let ub = (!kz_of(args[1], &kz)).max(!kz_of(args[2], &kz));
                                    upper_zero_mask_from_bound(ub)
                                }
                                // Ubfe(52): width is `args[1] & 31`.
                                ("dx.op.tertiary.i32", Some(52)) if args.len() == 4 => {
                                    match self.int_k(args[1]) {
                                        Some((_, w)) => {
                                            let w = (w as u32) & 31;
                                            if w == 0 { u32::MAX } else { !((1u32 << w) - 1) }
                                        }
                                        None => 0,
                                    }
                                }
                                // Countbits(31) <= 32.
                                ("dx.op.unaryBits.i32", Some(31)) => upper_zero_mask_from_bound(32),
                                // D3D12 thread-group size <= 1024 (index <= 1023).
                                ("dx.op.threadIdInGroup", Some(95))
                                | ("dx.op.threadIdInGroup.i32", Some(95))
                                | ("dx.op.flattenedThreadIdInGroup.i32", Some(96)) => {
                                    upper_zero_mask_from_bound(1023)
                                }
                                // Wave32/Wave64 lane index <= 63.
                                ("dx.op.waveGetLaneIndex", Some(111))
                                | ("dx.op.waveGetLaneIndex.i32", Some(111)) => {
                                    upper_zero_mask_from_bound(63)
                                }
                                _ => 0,
                            }
                        }
                        _ => 0,
                    };
                    let merged = kz[id as usize] | next;
                    if merged != kz[id as usize] {
                        kz[id as usize] = merged;
                        grew = true;
                    }
                }
            }
            if !grew {
                break;
            }
        }
        kz
    }

    /// Decomposes a 32-bit byte offset `v` into `(base_opt, const_off, base_kz)` by peeling
    /// provably non-wrapping `Add(..., K)` and disjoint `Or(..., K)` chains.
    fn c6_decompose_offset(&self, mut v: V, kz: &[u32]) -> (Option<V>, u32, u32) {
        let kz_of = |x: V| -> u32 {
            if let Some((bits, k)) = self.int_k(x) {
                if bits <= 32 { !(k as u32) } else { 0 }
            } else if let V::Inst(id) = x {
                kz[id as usize]
            } else {
                0
            }
        };

        let mut const_off = 0u32;
        for _ in 0..6 {
            if let Some((32, k)) = self.int_k(v) {
                if let Some(sum) = const_off.checked_add(k as u32) {
                    return (None, sum, u32::MAX);
                }
                break;
            }
            let V::Inst(id) = v else {
                break;
            };
            match &self.insts[id as usize].op {
                // Peel provably redundant `UMin(inner, limit)` emitted by `buffer_coord_clamp`
                // whenever `inner` is mathematically proven `<= limit`.
                Op::Call(f, args)
                    if args.len() == 3
                        && self.funcs[*f as usize].name == "dx.op.binary.i32"
                        && self.int_k(args[0]).is_some_and(|(_, code)| code == 40) =>
                {
                    let unwrapped = match (self.int_k(args[2]), self.int_k(args[1])) {
                        (Some((32, lim)), _) if (!kz_of(args[1])) <= (lim as u32) => Some(args[1]),
                        (_, Some((32, lim))) if (!kz_of(args[2])) <= (lim as u32) => Some(args[2]),
                        _ => None,
                    };
                    if let Some(inner) = unwrapped {
                        v = inner;
                        continue;
                    }
                    break;
                }
                &Op::Bin(Bin::Add, a, b) => {
                    let (inner, k) = match (self.int_k(b), self.int_k(a)) {
                        (Some((32, kb)), _) => (a, kb as u32),
                        (_, Some((32, ka))) => (b, ka as u32),
                        _ => break,
                    };
                    let ikz = kz_of(inner);
                    let tz = ikz.trailing_ones();
                    let aligned_nowrap = tz >= 32 || (tz > 0 && k < (1u32 << tz));
                    let bounded_nowrap = (!ikz).checked_add(k).is_some();
                    if !(aligned_nowrap || bounded_nowrap) {
                        break;
                    }
                    let Some(sum) = const_off.checked_add(k) else {
                        break;
                    };
                    const_off = sum;
                    v = inner;
                }
                &Op::Bin(Bin::Or, a, b) => {
                    let (inner, k) = match (self.int_k(b), self.int_k(a)) {
                        (Some((32, kb)), _) => (a, kb as u32),
                        (_, Some((32, ka))) => (b, ka as u32),
                        _ => break,
                    };
                    let ikz = kz_of(inner);
                    // `inner | k == inner + k` with zero carry iff every 1-bit of `k` is known 0 in `inner`.
                    if (ikz & k) != k {
                        break;
                    }
                    let Some(sum) = const_off.checked_add(k) else {
                        break;
                    };
                    const_off = sum;
                    v = inner;
                }
                _ => break,
            }
        }
        (Some(v), const_off, kz_of(v))
    }

    /// Checks whether a vector load covering `[start_off .. end_off)` from `(base_opt, base_kz)`
    /// is mathematically guaranteed never to wrap in 32-bit unsigned arithmetic.
    #[inline]
    fn c6_span_nonwrapping(base_opt: Option<V>, base_kz: u32, end_off: u32) -> bool {
        if end_off == 0 {
            return false;
        }
        if base_opt.is_none() {
            return end_off <= MAX_C6_CONST_RAW_END;
        }
        if (!base_kz).checked_add(end_off).is_some() {
            return true;
        }
        // If `base` has `tz` trailing zero bits (`base & ((1<<tz)-1) == 0`), then
        // `base + (end_off - 1)` cannot carry past bit `tz - 1` whenever `end_off <= (1 << tz)`.
        let tz = base_kz.trailing_ones();
        tz >= 32 || (tz > 0 && end_off <= (1u32 << tz))
    }

    /// Splices queued `(block_idx, anchor_inst_id, new_inst_id)` insertions immediately
    /// before `anchor_inst_id` in O(block_len).
    pub(in crate::emit) fn c6_splice_before(&mut self, inserts: Vec<(usize, u32, u32)>) {
        if inserts.is_empty() {
            return;
        }
        let mut by_block: FastMap<usize, Vec<(u32, u32)>> = FastMap::default();
        for (bi, anchor, new_id) in inserts {
            by_block.entry(bi).or_default().push((anchor, new_id));
        }
        for (bi, items) in by_block {
            let old_body = std::mem::take(&mut self.blocks[bi].body);
            let mut new_body = Vec::with_capacity(old_body.len() + items.len());
            for inst_id in old_body {
                for &(anchor, new_id) in &items {
                    if anchor == inst_id {
                        new_body.push(new_id);
                    }
                }
                new_body.push(inst_id);
            }
            self.blocks[bi].body = new_body;
        }
    }

    // =========================================================================
    // PASS C6-1: Vendor-Neutral Raw-Buffer Load4 & Same-Row CBV Coalescing
    // =========================================================================

    /// Coalesces adjacent same-base 32-bit `rawBufferLoad.{f32,i32}` scalar loads
    /// (`+0/+4/+8/+12`, including cross-type `.f32`/`.i32`) within a basic block
    /// (zero intervening aliasing stores or barriers) into wider `mask = 3/7/15`
    /// loads, and unifies same-row `cbufferLoadLegacy.{f32,i32}` calls within a block.
    pub(crate) fn c6_coalesce_scalar_loads(&mut self) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let mut is_raw32 = vec![false; self.funcs.len()];
        let mut is_cbuf32 = vec![false; self.funcs.len()];
        let mut any_raw = false;
        let mut any_cbuf = false;
        for (fid, decl) in self.funcs.iter().enumerate() {
            match decl.name.as_str() {
                "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32" => {
                    is_raw32[fid] = true;
                    any_raw = true;
                }
                "dx.op.cbufferLoadLegacy.f32" | "dx.op.cbufferLoadLegacy.i32" => {
                    is_cbuf32[fid] = true;
                    any_cbuf = true;
                }
                _ => {}
            }
        }
        if !any_raw && !any_cbuf {
            return false;
        }

        let dl = C6Dom::build(self);
        if dl.order.is_empty() {
            return false;
        }
        let kz = self.c6_compute_known_zeros(&dl.order);
        let reached = self.reached();
        let effects = self.effects();
        let ro_cat = self.build_readonly_catalog();

        // Map all instructions and verify data-lane-only extracts (lanes 0..4) across ALL blocks.
        let mut inst_block = vec![usize::MAX; n];
        let mut inst_pos = vec![0usize; n];
        let mut is_phi = vec![false; n];
        let mut load_extracts: FastMap<u32, Vec<(u32, u32)>> = FastMap::default();
        let mut load_unsafe = vec![false; n];

        for (bi, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                inst_block[p as usize] = bi;
                is_phi[p as usize] = true;
            }
            for (pos, &id) in blk.body.iter().enumerate() {
                inst_block[id as usize] = bi;
                inst_pos[id as usize] = pos;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                match &self.insts[id as usize].op {
                    Op::Extract(V::Inst(src), lane) if *lane < 4 => {
                        load_extracts.entry(*src).or_default().push((id, *lane));
                    }
                    other => {
                        for_each_operand(other, |v| {
                            if let V::Inst(src) = v {
                                load_unsafe[src as usize] = true;
                            }
                        });
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                load_unsafe[c as usize] = true;
            }
        }

        let lane_ty_of_ret = |m: &Module, load_id: u32| -> Option<Ty> {
            match &m.types[m.insts[load_id as usize].ty.0 as usize] {
                TypeDef::Struct(_, fields) => fields.first().copied(),
                _ => None,
            }
        };

        let mut any_changed = false;
        let mut insert_before: Vec<(usize, u32, u32)> = Vec::new();
        let mut extract_rewrites: Vec<(u32, u32, u32, Option<Ty>)> = Vec::new();
        let mut direct_repl: Vec<Option<V>> = vec![None; n];
        let mut dead_loads = vec![false; n];

        // --- Part A: Raw-buffer Load2/Load3/Load4 coalescing within each block ---
        if any_raw {
            #[derive(Clone)]
            struct RawItem {
                pos: usize,
                id: u32,
                fn_id: u32,
                const_off: u32,
                lanes: u32,
                align: u32,
                raw_off: V,
            }

            for &bi in &dl.order {
                let mut groups: FastMap<((u32, u32), V, Option<V>), (u32, Vec<RawItem>)> =
                    FastMap::default();
                let mut mut_epoch = 0u32;
                let mut barrier_epoch = 0u32;

                for (pos, &id) in self.blocks[bi].body.iter().enumerate() {
                    if let Op::Call(callee, _) = self.insts[id as usize].op
                        && is_barrier_call(self, callee)
                    {
                        mut_epoch += 1;
                        barrier_epoch += 1;
                        continue;
                    }
                    if self.class(id, |f| effects[f]) == opt::Effect::Writes {
                        mut_epoch += 1;
                        continue;
                    }
                    if load_unsafe[id as usize] {
                        continue;
                    }
                    let Op::Call(f, args) = &self.insts[id as usize].op else {
                        continue;
                    };
                    if !is_raw32[*f as usize] || args.len() != 6 {
                        continue;
                    }
                    if self.int_k(args[0]).is_none_or(|(_, c)| c != 139) {
                        continue;
                    }
                    if !matches!(
                        args[3],
                        V::Const(ci) if matches!(self.consts[ci as usize].1, Const::Undef)
                    ) {
                        continue;
                    }
                    let Some((_, mask_raw)) = self.int_k(args[4]) else {
                        continue;
                    };
                    let lanes = match mask_raw {
                        1 => 1u32,
                        3 => 2,
                        7 => 3,
                        15 => 4,
                        _ => continue,
                    };
                    let align = self.int_k(args[5]).map_or(4, |(_, a)| (a as u32).max(1));
                    let (base_opt, const_off, base_kz) = self.c6_decompose_offset(args[2], &kz);
                    let epoch_key = if self.is_readonly_buf_load(id, &ro_cat) {
                        (u32::MAX, barrier_epoch)
                    } else {
                        (mut_epoch, barrier_epoch)
                    };
                    let entry = groups
                        .entry((epoch_key, args[1], base_opt))
                        .or_insert_with(|| (base_kz, Vec::new()));
                    entry.1.push(RawItem {
                        pos,
                        id,
                        fn_id: *f,
                        const_off,
                        lanes,
                        align,
                        raw_off: args[2],
                    });
                }

                let mut ordered: Vec<(Option<V>, u32, Vec<RawItem>)> = groups
                    .into_iter()
                    .filter(|(_, (_, v))| v.len() >= 2)
                    .map(|((_, _, base_opt), (bkz, v))| (base_opt, bkz, v))
                    .collect();
                ordered.sort_by_key(|(_, _, v)| v[0].pos);

                for (base_opt, base_kz, mut cands) in ordered {
                    cands.sort_by_key(|c| (c.const_off, c.pos));
                    let mut used = vec![false; cands.len()];

                    for i in 0..cands.len() {
                        if used[i] {
                            continue;
                        }
                        let start_off = cands[i].const_off;
                        let Some(init_end) = start_off.checked_add(cands[i].lanes * 4) else {
                            continue;
                        };
                        let mut cluster: Vec<usize> = vec![i];
                        let mut min_pos = cands[i].pos;
                        let mut max_pos = cands[i].pos;
                        let mut end_off = init_end;
                        let mut live_bits: u8 = ((1u8 << cands[i].lanes) - 1) & 0xF;

                        for j in (i + 1)..cands.len() {
                            if used[j] {
                                continue;
                            }
                            let cj = &cands[j];
                            let delta = cj.const_off - start_off;
                            if delta % 4 != 0 {
                                continue;
                            }
                            let lane_delta = delta / 4;
                            let Some(cand_end) = cj.const_off.checked_add(cj.lanes * 4) else {
                                continue;
                            };
                            let total_span = cand_end - start_off;
                            if total_span > 16 {
                                continue;
                            }
                            let next_end = end_off.max(cand_end);
                            if !Self::c6_span_nonwrapping(base_opt, base_kz, next_end) {
                                continue;
                            }
                            let new_min = min_pos.min(cj.pos);
                            let new_max = max_pos.max(cj.pos);
                            if new_max - new_min > MAX_C6_COALESCE_WINDOW {
                                continue;
                            }
                            let add_bits = (((1u8 << cj.lanes) - 1) << lane_delta) & 0xF;
                            let next_bits = live_bits | add_bits;
                            let total_lanes = (total_span / 4) as u8;
                            let holes = total_lanes.saturating_sub(next_bits.count_ones() as u8);
                            if holes > 1 {
                                continue;
                            }
                            cluster.push(j);
                            min_pos = new_min;
                            max_pos = new_max;
                            end_off = next_end;
                            live_bits = next_bits;
                        }

                        if cluster.len() < 2 {
                            continue;
                        }
                        if !Self::c6_span_nonwrapping(base_opt, base_kz, end_off) {
                            continue;
                        }

                        let leader_idx = *cluster
                            .iter()
                            .min_by_key(|&&idx| cands[idx].pos)
                            .expect("non-empty cluster");
                        let leader_id = cands[leader_idx].id;
                        let leader_fn = cands[leader_idx].fn_id;
                        let leader_pos = cands[leader_idx].pos;
                        let Some(leader_lane_ty) = lane_ty_of_ret(self, leader_id) else {
                            continue;
                        };
                        let dominates_leader = |v: V| -> bool {
                            match v {
                                V::Inst(oid) => {
                                    inst_block[oid as usize] != bi
                                        || is_phi[oid as usize]
                                        || inst_pos[oid as usize] < leader_pos
                                }
                                _ => true,
                            }
                        };

                        let min_off_val = if let Some(existing) = cluster
                            .iter()
                            .find(|&&idx| {
                                cands[idx].const_off == start_off
                                    && dominates_leader(cands[idx].raw_off)
                            })
                            .map(|&idx| cands[idx].raw_off)
                        {
                            existing
                        } else if let Some(base_v) = base_opt {
                            if !dominates_leader(base_v) {
                                continue;
                            }
                            if start_off == 0 {
                                base_v
                            } else {
                                let i32_ty = self.int(32);
                                let k_v = self.i32(start_off);
                                let add_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i32_ty,
                                    op: Op::Bin(Bin::Add, base_v, k_v),
                                });
                                insert_before.push((bi, leader_id, add_id));
                                V::Inst(add_id)
                            }
                        } else {
                            self.i32(start_off)
                        };

                        let total_lanes = ((end_off - start_off) / 4) as u8;
                        let new_mask = (1u8 << total_lanes) - 1;
                        let min_align = cluster
                            .iter()
                            .map(|&idx| cands[idx].align)
                            .min()
                            .unwrap_or(4)
                            .min(4);
                        let mask_v = self.i8(new_mask);
                        let align_v = self.i32(min_align);

                        if let Op::Call(_, args) = &mut self.insts[leader_id as usize].op {
                            args[2] = min_off_val;
                            args[4] = mask_v;
                            args[5] = align_v;
                        }

                        for &idx in &cluster {
                            used[idx] = true;
                            let cid = cands[idx].id;
                            let lane_delta = (cands[idx].const_off - start_off) / 4;
                            let cross_ty =
                                (cands[idx].fn_id != leader_fn).then_some(leader_lane_ty);
                            if cid != leader_id {
                                dead_loads[cid as usize] = true;
                            }
                            if let Some(exts) = load_extracts.get(&cid) {
                                for &(ext_id, old_lane) in exts {
                                    if cid != leader_id || lane_delta != 0 {
                                        extract_rewrites.push((
                                            ext_id,
                                            leader_id,
                                            old_lane + lane_delta,
                                            cross_ty,
                                        ));
                                    }
                                }
                            }
                        }
                        any_changed = true;
                    }
                }
            }
        }

        // --- Part B: Same-block `cbufferLoadLegacy.{f32,i32}` same-row unification ---
        if any_cbuf {
            for &bi in &dl.order {
                let mut seen: FastMap<(V, V), Vec<(usize, u32, u32)>> = FastMap::default();
                for (pos, &id) in self.blocks[bi].body.iter().enumerate() {
                    let Op::Call(f, args) = &self.insts[id as usize].op else {
                        continue;
                    };
                    if !is_cbuf32[*f as usize] || args.len() != 3 {
                        continue;
                    }
                    if self.int_k(args[0]).is_none_or(|(_, c)| c != 59) {
                        continue;
                    }
                    let key = (args[1], args[2]);
                    let entries = seen.entry(key).or_default();
                    let found = entries.iter().rev().find_map(|&(p_pos, p_id, p_fn)| {
                        (pos - p_pos <= MAX_C6_COALESCE_WINDOW).then_some((p_id, p_fn))
                    });
                    if let Some((leader_id, leader_fn)) = found {
                        if leader_fn == *f {
                            direct_repl[id as usize] = Some(V::Inst(leader_id));
                            any_changed = true;
                            continue;
                        }
                        if !load_unsafe[id as usize]
                            && let Some(leader_lane_ty) = lane_ty_of_ret(self, leader_id)
                        {
                            dead_loads[id as usize] = true;
                            if let Some(exts) = load_extracts.get(&id) {
                                for &(ext_id, old_lane) in exts {
                                    extract_rewrites.push((
                                        ext_id,
                                        leader_id,
                                        old_lane,
                                        Some(leader_lane_ty),
                                    ));
                                }
                            }
                            any_changed = true;
                            continue;
                        }
                    }
                    entries.push((pos, id, *f));
                }
            }
        }

        if !any_changed {
            return false;
        }

        for (ext_id, leader_id, new_lane, cross_ty) in extract_rewrites {
            if let Some(leader_lane_ty) = cross_ty {
                let ext_blk = inst_block[ext_id as usize];
                if ext_blk == usize::MAX {
                    continue;
                }
                let raw_ext_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: leader_lane_ty,
                    op: Op::Extract(V::Inst(leader_id), new_lane),
                });
                insert_before.push((ext_blk, ext_id, raw_ext_id));
                self.insts[ext_id as usize].op = Op::Cast(Cast::Bitcast, V::Inst(raw_ext_id));
            } else {
                self.insts[ext_id as usize].op = Op::Extract(V::Inst(leader_id), new_lane);
            }
        }
        self.c6_splice_before(insert_before);
        for (bi, blk) in self.blocks.iter_mut().enumerate() {
            if reached[bi] {
                blk.body
                    .retain(|&id| (id as usize) >= dead_loads.len() || !dead_loads[id as usize]);
            }
        }
        if direct_repl.iter().any(Option::is_some) {
            direct_repl.resize(self.insts.len(), None);
            self.apply_replacements(&direct_repl);
        }
        true
    }

    // =========================================================================
    // PASS C6-2: Structured `if/else` Diamond Arm Hoisting & Post-Merge Sinking
    // =========================================================================

    /// Hoists identical pure / read-only CBV & SRV loads duplicated across both
    /// arms of structured `if/else` diamonds above the branch (pressure-bounded),
    /// and sinks identical single-use tail pure ops post-merge (`<= 1` differing
    /// operand slot so Phi / register pressure never rises).
    pub(crate) fn c6_hoist_sink_diamond_arms(&mut self) -> bool {
        let nb = self.blocks.len();
        if nb < 3 || self.insts.is_empty() {
            return false;
        }
        let mut any_changed = false;
        any_changed |= self.c6_hoist_diamond_arms();
        any_changed |= self.c6_sink_diamond_tails();
        any_changed
    }

    fn c6_hoist_diamond_arms(&mut self) -> bool {
        let n = self.insts.len();
        let nb = self.blocks.len();
        let dl = C6Dom::build(self);
        if dl.order.is_empty() {
            return false;
        }
        let effects = self.effects();
        let ro_cat = self.build_readonly_catalog();
        let get_dim_handles = self.find_get_dimensions_handles();
        let shifts_fn = self.shifts_func_ids();

        let mut is_cbuf_fn = vec![false; self.funcs.len()];
        let mut is_raw32_fn = vec![false; self.funcs.len()];
        let mut is_heap_handle_fn = vec![false; self.funcs.len()];
        let mut is_bind_handle_fn = vec![false; self.funcs.len()];
        let mut is_annotate_handle_fn = vec![false; self.funcs.len()];
        for (fid, decl) in self.funcs.iter().enumerate() {
            let s = decl.name.as_str();
            if s.starts_with("dx.op.cbufferLoadLegacy.") {
                is_cbuf_fn[fid] = true;
            } else if s == "dx.op.rawBufferLoad.f32" || s == "dx.op.rawBufferLoad.i32" {
                is_raw32_fn[fid] = true;
            } else if s == "dx.op.createHandleFromHeap" {
                is_heap_handle_fn[fid] = true;
            } else if s == "dx.op.createHandleFromBinding" {
                is_bind_handle_fn[fid] = true;
            } else if s == "dx.op.annotateHandle" {
                is_annotate_handle_fn[fid] = true;
            }
        }

        let mut inst_block = vec![usize::MAX; n];
        for &bi in &dl.order {
            for &p in &self.blocks[bi].phis {
                inst_block[p as usize] = bi;
            }
            for &id in &self.blocks[bi].body {
                inst_block[id as usize] = bi;
            }
        }

        // Approximate live-out count of `head` by counting distinct values defined before `head`
        // (or in `head`) that are used outside `head`. Fast O(N) guard against pressure spikes.
        let mut blk_live_est = vec![0usize; nb];
        for &bi in &dl.order {
            let mut seen_outside: FastMap<u32, ()> = FastMap::default();
            for &id in self.blocks[bi].phis.iter().chain(&self.blocks[bi].body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        let sb = inst_block[src as usize];
                        if sb != bi && sb != usize::MAX {
                            seen_outside.insert(src, ());
                        }
                    }
                });
            }
            blk_live_est[bi] = seen_outside.len();
        }

        let mut diamonds: Vec<(usize, usize, usize)> = Vec::new();
        for &head in &dl.order {
            let Some(Term::CondBr(_, arm_t, arm_f)) = self.blocks[head].term else {
                continue;
            };
            if arm_t == arm_f || arm_t == head || arm_f == head {
                continue;
            }
            if dl.preds[arm_t].len() != 1
                || dl.preds[arm_t][0] != head
                || dl.preds[arm_f].len() != 1
                || dl.preds[arm_f][0] != head
            {
                continue;
            }
            if !self.blocks[arm_t].phis.is_empty() || !self.blocks[arm_f].phis.is_empty() {
                continue;
            }
            let arm_size = self.blocks[arm_t].body.len() + self.blocks[arm_f].body.len();
            if arm_size == 0 || arm_size > MAX_C6_DIAMOND_ARM_INSTS {
                continue;
            }
            if blk_live_est[arm_t].max(blk_live_est[arm_f]) >= MAX_C6_DIAMOND_HEAD_LIVE {
                continue;
            }
            diamonds.push((head, arm_t, arm_f));
        }

        if diamonds.is_empty() {
            return false;
        }

        let is_hoistable = |m: &Module, id: u32, saw_write_or_barrier: bool| -> bool {
            if saw_write_or_barrier || get_dim_handles[id as usize] {
                return false;
            }
            match &m.insts[id as usize].op {
                // Never hoist trapping integer division/remainder across a guarding branch.
                Op::Bin(op, ..) => !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem),
                Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
                Op::Call(f, args) => {
                    if is_cbuf_fn[*f as usize]
                        || is_annotate_handle_fn[*f as usize]
                        || is_c6_pure_alu_call(m, *f, args)
                    {
                        return true;
                    }
                    // Never hoist a dynamic `nonUniformIndex = false` handle across a
                    // divergence-splitting branch (`args[3]` is `nonUniformIndex` in DXIL
                    // `createHandleFromHeap(218, idx, sampler, nonUniform)` and
                    // `createHandleFromBinding(217, bind, idx, nonUniform)`).
                    if is_heap_handle_fn[*f as usize] {
                        return args.len() >= 4
                            && (m.int_k(args[1]).is_some()
                                || m.int_k(args[3]).is_some_and(|(_, nu)| nu != 0));
                    }
                    if is_bind_handle_fn[*f as usize] {
                        return args.len() >= 4
                            && (m.int_k(args[2]).is_some()
                                || m.int_k(args[3]).is_some_and(|(_, nu)| nu != 0));
                    }
                    if is_raw32_fn[*f as usize]
                        && m.is_readonly_buf_load(id, &ro_cat)
                        && !shifts_fn.is_some_and(|sf| m.is_slot_shifts_load(id, sf))
                    {
                        return true;
                    }
                    false
                }
                _ => false,
            }
        };

        let hoist_key = |m: &Module, id: u32| -> Option<HoistKey> {
            let inst = &m.insts[id as usize];
            match &inst.op {
                Op::Bin(op, a, b) => {
                    let (lhs, rhs) = if is_int_comm(*op, &m.types[inst.ty.0 as usize]) && *b < *a {
                        (*b, *a)
                    } else {
                        (*a, *b)
                    };
                    Some(HoistKey::Bin(*op as u8, inst.ty, lhs, rhs))
                }
                Op::Cast(op, src) => Some(HoistKey::Cast(*op as u8, inst.ty, *src)),
                Op::Cmp(p, a, b) => Some(HoistKey::Cmp(*p, *a, *b)),
                Op::Select(c, t, f) => Some(HoistKey::Select(inst.ty, *c, *t, *f)),
                Op::Extract(agg, lane) => Some(HoistKey::Extract(inst.ty, *agg, *lane)),
                Op::Call(f, args) => Some(HoistKey::Call(*f, args.clone())),
                _ => None,
            }
        };

        let mut any_changed = false;
        let mut repl: Vec<Option<V>> = vec![None; n];

        for (head, arm_t, arm_f) in diamonds {
            let mut hoisted = 0usize;
            for _micro in 0..3 {
                if hoisted >= MAX_C6_DIAMOND_HOIST {
                    break;
                }
                // Build map of hoistable instructions in `arm_f` whose operands dominate `head`.
                let mut f_map: FastMap<HoistKey, Vec<u32>> = FastMap::default();
                let mut saw_f_write = false;
                for &fid in &self.blocks[arm_f].body {
                    if repl[fid as usize].is_some() {
                        continue;
                    }
                    let is_wb = match self.insts[fid as usize].op {
                        Op::Call(c, _) if is_barrier_call(self, c) => true,
                        _ => self.class(fid, |f| effects[f]) == opt::Effect::Writes,
                    };
                    if is_wb {
                        saw_f_write = true;
                        continue;
                    }
                    if !is_hoistable(self, fid, saw_f_write) {
                        continue;
                    }
                    let mut ops_dom = true;
                    for_each_operand(&self.insts[fid as usize].op, |v| {
                        if let V::Inst(oid) = v {
                            let ob = inst_block[oid as usize];
                            if ob == usize::MAX || !dl.dominates(ob, head) {
                                ops_dom = false;
                            }
                        }
                    });
                    if !ops_dom {
                        continue;
                    }
                    if let Some(k) = hoist_key(self, fid) {
                        f_map.entry(k).or_default().push(fid);
                    }
                }
                if f_map.is_empty() {
                    break;
                }

                let mut matched_pairs: Vec<(u32, u32)> = Vec::new();
                let mut saw_t_write = false;
                for &tid in &self.blocks[arm_t].body {
                    if hoisted + matched_pairs.len() >= MAX_C6_DIAMOND_HOIST {
                        break;
                    }
                    if repl[tid as usize].is_some() {
                        continue;
                    }
                    let is_wb = match self.insts[tid as usize].op {
                        Op::Call(c, _) if is_barrier_call(self, c) => true,
                        _ => self.class(tid, |f| effects[f]) == opt::Effect::Writes,
                    };
                    if is_wb {
                        saw_t_write = true;
                        continue;
                    }
                    if !is_hoistable(self, tid, saw_t_write) {
                        continue;
                    }
                    let mut ops_dom = true;
                    for_each_operand(&self.insts[tid as usize].op, |v| {
                        if let V::Inst(oid) = v {
                            let ob = inst_block[oid as usize];
                            if ob == usize::MAX || !dl.dominates(ob, head) {
                                ops_dom = false;
                            }
                        }
                    });
                    if !ops_dom {
                        continue;
                    }
                    let Some(k) = hoist_key(self, tid) else {
                        continue;
                    };
                    if let Some(list) = f_map.get_mut(&k)
                        && !list.is_empty()
                    {
                        let fid = list.remove(0);
                        matched_pairs.push((tid, fid));
                    }
                }
                if matched_pairs.is_empty() {
                    break;
                }

                let mut moved_t: Vec<u32> = Vec::with_capacity(matched_pairs.len());
                let mut removed_f: Vec<u32> = Vec::with_capacity(matched_pairs.len());
                for (tid, fid) in matched_pairs {
                    moved_t.push(tid);
                    removed_f.push(fid);
                    repl[fid as usize] = Some(V::Inst(tid));
                    inst_block[tid as usize] = head;
                    hoisted += 1;
                }
                self.blocks[arm_t].body.retain(|id| !moved_t.contains(id));
                self.blocks[arm_f].body.retain(|id| !removed_f.contains(id));
                self.blocks[head].body.extend(moved_t);

                // Immediately rewrite operands in `arm_f` so chained extracts/ops match on next micro-pass.
                for &fid in &self.blocks[arm_f].body {
                    rewrite_operands(&mut self.insts[fid as usize].op, |v| match v {
                        V::Inst(src) => repl[src as usize].unwrap_or(v),
                        _ => v,
                    });
                }
                any_changed = true;
            }
        }

        if any_changed {
            self.apply_replacements(&repl);
        }
        any_changed
    }

    /// Sinks identical single-use pure tail ops from both arms of a structured 2-arm
    /// diamond `(head -> arm_t, arm_f -> merge)` to the start of `merge.body`, strictly
    /// requiring `<= 1` differing operand slot so Phi / VGPR count never increases.
    fn c6_sink_diamond_tails(&mut self) -> bool {
        let dl = C6Dom::build(self);
        if dl.order.is_empty() {
            return false;
        }
        let mut diamonds: Vec<(usize, usize, usize, usize)> = Vec::new();
        for &head in &dl.order {
            let Some(Term::CondBr(_, arm_t, arm_f)) = self.blocks[head].term else {
                continue;
            };
            if arm_t == arm_f || arm_t == head || arm_f == head {
                continue;
            }
            if dl.preds[arm_t].len() != 1
                || dl.preds[arm_t][0] != head
                || dl.preds[arm_f].len() != 1
                || dl.preds[arm_f][0] != head
            {
                continue;
            }
            let (Some(Term::Br(m_t)), Some(Term::Br(m_f))) =
                (self.blocks[arm_t].term, self.blocks[arm_f].term)
            else {
                continue;
            };
            if m_t != m_f || m_t == head || m_t == arm_t || m_t == arm_f {
                continue;
            }
            let merge = m_t;
            if dl.preds[merge].len() != 2
                || !dl.preds[merge].contains(&arm_t)
                || !dl.preds[merge].contains(&arm_f)
            {
                continue;
            }
            if self.blocks[merge].phis.is_empty() {
                continue;
            }
            diamonds.push((head, arm_t, arm_f, merge));
        }

        if diamonds.is_empty() {
            return false;
        }

        let mut any_changed = false;

        for (head, arm_t, arm_f, merge) in diamonds {
            let mut sunk_count = 0usize;
            for _round in 0..4 {
                if sunk_count >= MAX_C6_DIAMOND_SINK {
                    break;
                }
                let cur_n = self.insts.len();
                let mut inst_block = vec![usize::MAX; cur_n];
                let mut is_phi = vec![false; cur_n];
                let mut uses = vec![0u32; cur_n];
                for (bi, blk) in self.blocks.iter().enumerate() {
                    for &p in &blk.phis {
                        inst_block[p as usize] = bi;
                        is_phi[p as usize] = true;
                    }
                    for &id in &blk.body {
                        inst_block[id as usize] = bi;
                    }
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

                let mut round_sunk = false;
                let merge_phis = self.blocks[merge].phis.clone();
                for phi_id in merge_phis {
                    if sunk_count >= MAX_C6_DIAMOND_SINK {
                        break;
                    }
                    let Op::Phi(edges) = &self.insts[phi_id as usize].op else {
                        continue;
                    };
                    if edges.len() != 2 {
                        continue;
                    }
                    let (mut vt, mut vf) = (None, None);
                    for &(val, from) in edges {
                        if from == arm_t {
                            vt = Some(val);
                        } else if from == arm_f {
                            vf = Some(val);
                        }
                    }
                    let (Some(V::Inst(id_t)), Some(V::Inst(id_f))) = (vt, vf) else {
                        continue;
                    };
                    if id_t == id_f
                        || is_phi[id_t as usize]
                        || is_phi[id_f as usize]
                        || inst_block[id_t as usize] != arm_t
                        || inst_block[id_f as usize] != arm_f
                        || uses[id_t as usize] != 1
                        || uses[id_f as usize] != 1
                    {
                        continue;
                    }
                    let ty = self.insts[phi_id as usize].ty;
                    if self.insts[id_t as usize].ty != ty || self.insts[id_f as usize].ty != ty {
                        continue;
                    }

                    // Extract aligned `(operand_t, operand_f)` pairs if both instructions share
                    // an identical sinkable pure opcode.
                    enum SinkShape {
                        Bin(Bin),
                        Cast(Cast),
                        Cmp(u8),
                        Select,
                        Call(u32),
                    }
                    let matched: Option<(SinkShape, Vec<(V, V)>)> =
                        match (&self.insts[id_t as usize].op, &self.insts[id_f as usize].op) {
                            (Op::Bin(op1, a1, b1), Op::Bin(op2, a2, b2))
                                if op1 == op2
                                    && !matches!(op1, Bin::UDiv | Bin::SDiv | Bin::URem) =>
                            {
                                let mut pairs = vec![(*a1, *a2), (*b1, *b2)];
                                let diffs = pairs.iter().filter(|(x, y)| x != y).count();
                                if diffs > 1 && is_int_comm(*op1, &self.types[ty.0 as usize]) {
                                    let swapped = vec![(*a1, *b2), (*b1, *a2)];
                                    if swapped.iter().filter(|(x, y)| x != y).count() <= 1 {
                                        pairs = swapped;
                                    }
                                }
                                Some((SinkShape::Bin(*op1), pairs))
                            }
                            (Op::Cast(c1, a1), Op::Cast(c2, a2))
                                if c1 == c2 && self.type_of(*a1) == self.type_of(*a2) =>
                            {
                                Some((SinkShape::Cast(*c1), vec![(*a1, *a2)]))
                            }
                            (Op::Cmp(p1, a1, b1), Op::Cmp(p2, a2, b2))
                                if p1 == p2
                                    && self.type_of(*a1) == self.type_of(*a2)
                                    && self.type_of(*b1) == self.type_of(*b2) =>
                            {
                                Some((SinkShape::Cmp(*p1), vec![(*a1, *a2), (*b1, *b2)]))
                            }
                            (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2))
                                if self.type_of(*t1) == self.type_of(*t2) =>
                            {
                                Some((SinkShape::Select, vec![(*c1, *c2), (*t1, *t2), (*f1, *f2)]))
                            }
                            (Op::Call(f1, args1), Op::Call(f2, args2))
                                if f1 == f2
                                && args1.len() == args2.len()
                                // The shared declaration alone does not identify the
                                // operation (e.g. sqrt vs rsqrt). Never phi the opcode.
                                && is_c6_pure_alu_call(self, *f1, args1)
                                && is_c6_pure_alu_call(self, *f2, args2)
                                && args1.first() == args2.first()
                                && args1
                                    .iter()
                                    .zip(args2.iter())
                                    .all(|(x, y)| self.type_of(*x) == self.type_of(*y)) =>
                            {
                                Some((
                                    SinkShape::Call(*f1),
                                    args1.iter().copied().zip(args2.iter().copied()).collect(),
                                ))
                            }
                            _ => None,
                        };
                    let Some((shape, pairs)) = matched else {
                        continue;
                    };

                    // Strict pressure guard: at most 1 differing operand slot!
                    let diff_count = pairs.iter().filter(|(x, y)| x != y).count();
                    if diff_count > 1 {
                        continue;
                    }

                    // Validate SSA dominance for every operand pair.
                    let mut operands_ok = true;
                    for &(ot, of) in &pairs {
                        if self.type_of(ot) != self.type_of(of) {
                            operands_ok = false;
                            break;
                        }
                        if ot == of {
                            if let V::Inst(oid) = ot {
                                let ob = inst_block[oid as usize];
                                if ob == usize::MAX || !dl.dominates(ob, head) {
                                    operands_ok = false;
                                    break;
                                }
                            }
                        } else {
                            if let V::Inst(oid) = ot
                                && (inst_block[oid as usize] == usize::MAX
                                    || inst_block[oid as usize] == arm_f
                                    || !dl.dominates(inst_block[oid as usize], arm_t))
                            {
                                operands_ok = false;
                                break;
                            }
                            if let V::Inst(oid) = of
                                && (inst_block[oid as usize] == usize::MAX
                                    || inst_block[oid as usize] == arm_t
                                    || !dl.dominates(inst_block[oid as usize], arm_f))
                            {
                                operands_ok = false;
                                break;
                            }
                        }
                    }
                    if !operands_ok {
                        continue;
                    }

                    // Resolve merged operands (reusing an existing Phi if already present).
                    let mut resolved_ops: Vec<V> = Vec::with_capacity(pairs.len());
                    for &(ot, of) in &pairs {
                        if ot == of {
                            resolved_ops.push(ot);
                            continue;
                        }
                        let existing_phi = self.blocks[merge].phis.iter().copied().find(|&pid| {
                            pid != phi_id
                                && matches!(
                                    &self.insts[pid as usize].op,
                                    Op::Phi(es)
                                        if es.len() == 2
                                            && ((es[0] == (ot, arm_t) && es[1] == (of, arm_f))
                                                || (es[0] == (of, arm_f) && es[1] == (ot, arm_t)))
                                )
                        });
                        if let Some(ep) = existing_phi {
                            resolved_ops.push(V::Inst(ep));
                        } else {
                            let pty = self.type_of(ot);
                            let np = self.phi(merge, pty);
                            self.set_phi(np, vec![(ot, arm_t), (of, arm_f)]);
                            resolved_ops.push(np);
                        }
                    }

                    let new_op = match shape {
                        SinkShape::Bin(bop) => Op::Bin(bop, resolved_ops[0], resolved_ops[1]),
                        SinkShape::Cast(cop) => Op::Cast(cop, resolved_ops[0]),
                        SinkShape::Cmp(p) => Op::Cmp(p, resolved_ops[0], resolved_ops[1]),
                        SinkShape::Select => {
                            Op::Select(resolved_ops[0], resolved_ops[1], resolved_ops[2])
                        }
                        SinkShape::Call(fid) => Op::Call(fid, resolved_ops),
                    };

                    let new_id = self.insts.len() as u32;
                    self.insts.push(Inst { ty, op: new_op });
                    self.blocks[merge].body.insert(0, new_id);
                    self.blocks[arm_t].body.retain(|&x| x != id_t);
                    self.blocks[arm_f].body.retain(|&x| x != id_f);

                    let mut repl = vec![None; self.insts.len()];
                    repl[phi_id as usize] = Some(V::Inst(new_id));
                    self.apply_replacements(&repl);

                    sunk_count += 1;
                    round_sunk = true;
                    any_changed = true;
                    break;
                }
                if !round_sunk {
                    break;
                }
            }
        }

        any_changed
    }

    // =========================================================================
    // PASS C6-3: Dominator & Intra-Block Redundant Read-Only Reload Elimination
    // =========================================================================

    /// Eliminates redundant read-only CBV (`cbufferLoadLegacy.{f32,i32}`, including
    /// cross-type `.f32`/`.i32` via `Bitcast`) and read-only raw-SRV (`rawBufferLoad.{f32,i32}`,
    /// including sub-mask and lane-shifted slice subsumption) loads when exact path
    /// analysis proves no intervening aliasing UAV store or barrier can invalidate the source.
    pub(crate) fn c6_elim_redundant_reloads(&mut self) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let mut is_cbuf32 = vec![false; self.funcs.len()];
        let mut is_raw32 = vec![false; self.funcs.len()];
        let mut any_target = false;
        for (fid, decl) in self.funcs.iter().enumerate() {
            match decl.name.as_str() {
                "dx.op.cbufferLoadLegacy.f32" | "dx.op.cbufferLoadLegacy.i32" => {
                    is_cbuf32[fid] = true;
                    any_target = true;
                }
                "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32" => {
                    is_raw32[fid] = true;
                    any_target = true;
                }
                _ => {}
            }
        }
        if !any_target {
            return false;
        }

        let dl = C6Dom::build(self);
        if dl.order.is_empty() {
            return false;
        }
        let kz = self.c6_compute_known_zeros(&dl.order);
        let reached = self.reached();
        let effects = self.effects();
        let ro_cat = self.build_readonly_catalog();
        let nb = self.blocks.len();

        // Precompute per-instruction write/barrier status and per-block summaries.
        let mut inst_is_write = vec![false; n];
        let mut inst_is_barrier = vec![false; n];
        let mut blk_has_write = vec![false; nb];
        let mut blk_has_barrier = vec![false; nb];
        let mut inst_block = vec![usize::MAX; n];
        let mut load_extracts: FastMap<u32, Vec<(u32, u32)>> = FastMap::default();
        let mut load_unsafe = vec![false; n];

        for (bi, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                inst_block[p as usize] = bi;
            }
            for &id in &blk.body {
                inst_block[id as usize] = bi;
                if let Op::Call(c, _) = self.insts[id as usize].op
                    && is_barrier_call(self, c)
                {
                    inst_is_barrier[id as usize] = true;
                    inst_is_write[id as usize] = true;
                    blk_has_barrier[bi] = true;
                    blk_has_write[bi] = true;
                } else if self.class(id, |f| effects[f]) == opt::Effect::Writes {
                    inst_is_write[id as usize] = true;
                    blk_has_write[bi] = true;
                }
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                match &self.insts[id as usize].op {
                    Op::Extract(V::Inst(src), lane) if *lane < 4 => {
                        load_extracts.entry(*src).or_default().push((id, *lane));
                    }
                    other => {
                        for_each_operand(other, |v| {
                            if let V::Inst(src) = v {
                                load_unsafe[src as usize] = true;
                            }
                        });
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                load_unsafe[c as usize] = true;
            }
        }

        // Exact backward path check: returns `true` iff NO block/instruction on ANY path
        // from `(dom_blk, dom_pos)` to `(cur_blk, cur_pos)` hits a forbidden marker.
        let path_clear = |dom_blk: usize,
                          dom_pos: usize,
                          cur_blk: usize,
                          cur_pos: usize,
                          inst_bad: &[bool],
                          blk_bad: &[bool]|
         -> bool {
            if dom_blk == cur_blk {
                return !self.blocks[dom_blk].body[dom_pos + 1..cur_pos]
                    .iter()
                    .any(|&x| inst_bad[x as usize]);
            }
            if self.blocks[dom_blk].body[dom_pos + 1..]
                .iter()
                .any(|&x| inst_bad[x as usize])
            {
                return false;
            }
            if self.blocks[cur_blk].body[..cur_pos]
                .iter()
                .any(|&x| inst_bad[x as usize])
            {
                return false;
            }
            let mut visited: Vec<usize> = Vec::with_capacity(8);
            let mut work: Vec<usize> = Vec::with_capacity(8);
            for &p in &dl.preds[cur_blk] {
                if p != dom_blk && !visited.contains(&p) {
                    visited.push(p);
                    work.push(p);
                }
            }
            while let Some(u) = work.pop() {
                if visited.len() > MAX_C6_PATH_VISIT_BLOCKS
                    || u == cur_blk
                    || !dl.dominates(dom_blk, u)
                    || blk_bad[u]
                {
                    return false;
                }
                for &p in &dl.preds[u] {
                    if p != dom_blk && !visited.contains(&p) {
                        visited.push(p);
                        work.push(p);
                    }
                }
            }
            true
        };

        let lane_ty_of_ret = |m: &Module, load_id: u32| -> Option<Ty> {
            match &m.types[m.insts[load_id as usize].ty.0 as usize] {
                TypeDef::Struct(_, fields) => fields.first().copied(),
                _ => None,
            }
        };

        struct DomCbufEntry {
            id: u32,
            fn_id: u32,
            blk: usize,
            pos: usize,
        }
        struct DomRawEntry {
            id: u32,
            fn_id: u32,
            const_off: u32,
            mask: u8,
            blk: usize,
            pos: usize,
        }

        let mut dom_cbufs: FastMap<(V, V), Vec<DomCbufEntry>> = FastMap::default();
        let mut cbuf_trail: Vec<(V, V)> = Vec::new();
        let mut dom_raws: FastMap<(V, Option<V>), Vec<DomRawEntry>> = FastMap::default();
        let mut raw_trail: Vec<(V, Option<V>)> = Vec::new();

        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut dead_loads = vec![false; n];
        let mut extract_rewrites: Vec<(u32, u32, u32, Option<Ty>)> = Vec::new();
        let mut any_changed = false;

        let mut b = dl.order[0];
        let mut siblings: Vec<(usize, usize, usize)> = Vec::new();
        loop {
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                let Op::Call(fid, args) = &self.insts[id as usize].op else {
                    continue;
                };
                if is_cbuf32[*fid as usize]
                    && args.len() == 3
                    && self.int_k(args[0]).is_some_and(|(_, c)| c == 59)
                {
                    let key = (args[1], args[2]);
                    let matched = dom_cbufs.get(&key).and_then(|list| {
                        list.iter().rev().find_map(|e| {
                            let dist_ok = if e.blk == b {
                                pos - e.pos <= MAX_C6_RELOAD_LOCAL_DIST
                            } else {
                                dl.loop_depth[e.blk] == dl.loop_depth[b]
                                    && dl
                                        .dom_path_dist(self, e.blk, b, pos)
                                        .is_some_and(|d| d <= MAX_C6_RELOAD_DOM_DIST)
                            };
                            dist_ok.then_some((e.id, e.fn_id))
                        })
                    });
                    if let Some((dom_id, dom_fn)) = matched {
                        if dom_fn == *fid {
                            repl[id as usize] = Some(V::Inst(dom_id));
                            any_changed = true;
                            continue;
                        }
                        if !load_unsafe[id as usize]
                            && let Some(dom_lane_ty) = lane_ty_of_ret(self, dom_id)
                        {
                            dead_loads[id as usize] = true;
                            if let Some(exts) = load_extracts.get(&id) {
                                for &(ext_id, lane) in exts {
                                    extract_rewrites.push((
                                        ext_id,
                                        dom_id,
                                        lane,
                                        Some(dom_lane_ty),
                                    ));
                                }
                            }
                            any_changed = true;
                            continue;
                        }
                    }
                    dom_cbufs.entry(key).or_default().push(DomCbufEntry {
                        id,
                        fn_id: *fid,
                        blk: b,
                        pos,
                    });
                    cbuf_trail.push(key);
                    continue;
                }

                if is_raw32[*fid as usize]
                    && args.len() == 6
                    && self.int_k(args[0]).is_some_and(|(_, c)| c == 139)
                    && matches!(
                        args[3],
                        V::Const(ci) if matches!(self.consts[ci as usize].1, Const::Undef)
                    )
                    && let Some((_, mask_raw)) = self.int_k(args[4])
                {
                    // Strictly read-only SRV handles only (never UAVs).
                    if handle_is_uav_or_unknown(self, args[1]) {
                        continue;
                    }
                    let cur_mask = mask_raw as u8;
                    if !matches!(cur_mask, 1 | 3 | 7 | 15) {
                        continue;
                    }
                    let is_host_imm = self.is_host_table_handle(args[1], &ro_cat);
                    let (base_opt, const_off, _) = self.c6_decompose_offset(args[2], &kz);
                    let key = (args[1], base_opt);

                    let matched = dom_raws.get(&key).and_then(|list| {
                        list.iter().rev().find_map(|e| {
                            let dist_ok = if e.blk == b {
                                pos - e.pos <= MAX_C6_RELOAD_LOCAL_DIST
                            } else {
                                dl.loop_depth[e.blk] == dl.loop_depth[b]
                                    && dl
                                        .dom_path_dist(self, e.blk, b, pos)
                                        .is_some_and(|d| d <= MAX_C6_RELOAD_DOM_DIST)
                            };
                            if !dist_ok || const_off < e.const_off {
                                return None;
                            }
                            let delta = const_off - e.const_off;
                            if delta % 4 != 0 {
                                return None;
                            }
                            let lane_delta = delta / 4;
                            if lane_delta >= 4 {
                                return None;
                            }
                            let shifted = u16::from(cur_mask) << lane_delta;
                            if shifted > 0xF || (shifted as u8 & e.mask) != shifted as u8 {
                                return None;
                            }
                            // Sparse residency status (`Extract(load, 4)`) depends on exact mask
                            // footprint; never let a wider-mask or shifted load satisfy it.
                            if load_unsafe[id as usize]
                                && (lane_delta != 0 || e.fn_id != *fid || e.mask != cur_mask)
                            {
                                return None;
                            }
                            let clear = if is_host_imm {
                                path_clear(e.blk, e.pos, b, pos, &inst_is_barrier, &blk_has_barrier)
                            } else {
                                path_clear(e.blk, e.pos, b, pos, &inst_is_write, &blk_has_write)
                            };
                            clear.then_some((e.id, e.fn_id, e.mask, lane_delta))
                        })
                    });

                    if let Some((dom_id, dom_fn, dom_mask, lane_delta)) = matched {
                        if lane_delta == 0
                            && dom_fn == *fid
                            && (!load_unsafe[id as usize] || cur_mask == dom_mask)
                        {
                            repl[id as usize] = Some(V::Inst(dom_id));
                            any_changed = true;
                            continue;
                        }
                        if !load_unsafe[id as usize]
                            && let Some(dom_lane_ty) = lane_ty_of_ret(self, dom_id)
                        {
                            let cross_ty = (dom_fn != *fid).then_some(dom_lane_ty);
                            dead_loads[id as usize] = true;
                            if let Some(exts) = load_extracts.get(&id) {
                                for &(ext_id, lane) in exts {
                                    extract_rewrites.push((
                                        ext_id,
                                        dom_id,
                                        lane + lane_delta,
                                        cross_ty,
                                    ));
                                }
                            }
                            any_changed = true;
                            continue;
                        }
                    }

                    dom_raws.entry(key).or_default().push(DomRawEntry {
                        id,
                        fn_id: *fid,
                        const_off,
                        mask: cur_mask,
                        blk: b,
                        pos,
                    });
                    raw_trail.push(key);
                }
            }

            if let Some((&first, rest)) = dl.children[b].split_first() {
                let cm = cbuf_trail.len();
                let rm = raw_trail.len();
                siblings.extend(rest.iter().rev().map(|&next| (next, cm, rm)));
                b = first;
            } else if let Some((next, cm, rm)) = siblings.pop() {
                for key in cbuf_trail.drain(cm..).rev() {
                    if let Some(list) = dom_cbufs.get_mut(&key) {
                        list.pop();
                    }
                }
                for key in raw_trail.drain(rm..).rev() {
                    if let Some(list) = dom_raws.get_mut(&key) {
                        list.pop();
                    }
                }
                b = next;
            } else {
                break;
            }
        }

        if !any_changed {
            return false;
        }

        let mut insert_before: Vec<(usize, u32, u32)> = Vec::new();
        for (ext_id, dom_id, new_lane, cross_ty) in extract_rewrites {
            if let Some(dom_lane_ty) = cross_ty {
                let ext_blk = inst_block[ext_id as usize];
                if ext_blk == usize::MAX {
                    continue;
                }
                let raw_ext_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: dom_lane_ty,
                    op: Op::Extract(V::Inst(dom_id), new_lane),
                });
                insert_before.push((ext_blk, ext_id, raw_ext_id));
                self.insts[ext_id as usize].op = Op::Cast(Cast::Bitcast, V::Inst(raw_ext_id));
            } else {
                self.insts[ext_id as usize].op = Op::Extract(V::Inst(dom_id), new_lane);
            }
        }
        self.c6_splice_before(insert_before);
        for (bi, blk) in self.blocks.iter_mut().enumerate() {
            if reached[bi] {
                blk.body
                    .retain(|&id| (id as usize) >= dead_loads.len() || !dead_loads[id as usize]);
            }
        }
        if repl.iter().any(Option::is_some) {
            repl.resize(self.insts.len(), None);
            self.apply_replacements(&repl);
        }
        true
    }

    // =========================================================================
    // PASS C6-4: Dead Descriptor-Index Bit-Mask & Subsumed Clamp Stripping
    // =========================================================================

    /// Strips provably redundant 32-bit `& mask` ops whose cleared bits are already
    /// proven zero (arbitrary masks including alignment masks `& !3`/`& !15` and
    /// descriptor-index upper-bit masks), strips masks subsumed by downstream
    /// shifts/masks/ors, and elides `UMin` clamps feeding `createHandleFromHeap`
    /// when the input's upper bound is already `<= limit`.
    pub(crate) fn c6_strip_dead_desc_masks(&mut self) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let dl = C6Dom::build(self);
        if dl.order.is_empty() {
            return false;
        }
        let kz = self.c6_compute_known_zeros(&dl.order);

        // Identify values consumed directly by `dx.op.createHandleFromHeap` as index arg.
        let mut feeds_heap_handle = vec![false; n];
        for &bi in &dl.order {
            for &id in &self.blocks[bi].body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    && let Some(&V::Inst(idx_id)) = args.get(1)
                {
                    feeds_heap_handle[idx_id as usize] = true;
                }
            }
        }

        let kz_of = |m: &Module, kz: &[u32], v: V| -> u32 {
            if let Some((bits, k)) = m.int_k(v) {
                if bits <= 32 { !(k as u32) } else { 0 }
            } else if let V::Inst(id) = v {
                kz[id as usize]
            } else {
                0
            }
        };

        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut changed = false;

        for &bi in &dl.order {
            let body = self.blocks[bi].body.clone();
            for id in body {
                let ty = self.insts[id as usize].ty;
                if self.int_bits_of(ty) != Some(32) {
                    continue;
                }
                match self.insts[id as usize].op.clone() {
                    Op::Bin(Bin::And, a, b) => {
                        let (x, m) = match (self.int_k(b), self.int_k(a)) {
                            (Some((32, mb)), _) => (a, mb as u32),
                            (_, Some((32, ma))) => (b, ma as u32),
                            _ => continue,
                        };
                        // 1. Every bit cleared by `m` is already proven 0 in `x`!
                        if (kz_of(self, &kz, x) | m) == u32::MAX {
                            repl[id as usize] = Some(x);
                            changed = true;
                            continue;
                        }
                        // 2. Nested `And(And(inner, m1), m2)` where `m2` subsumes `m1` (`m1 & m2 == m2`).
                        if let V::Inst(xid) = x
                            && let Op::Bin(Bin::And, inner, m1v) = self.insts[xid as usize].op
                            && let Some((32, m1)) = self.int_k(m1v)
                            && ((m1 as u32) & m) == m
                        {
                            let mv = self.i32(m);
                            self.insts[id as usize].op = Op::Bin(Bin::And, inner, mv);
                            changed = true;
                        }
                    }
                    Op::Bin(Bin::Shl, V::Inst(aid), sv) => {
                        if let Some((32, s)) = self.int_k(sv)
                            && s > 0
                            && s < 32
                            && let Op::Bin(Bin::And, x, mv) = self.insts[aid as usize].op
                        {
                            let inner_m = match (self.int_k(mv), self.int_k(x)) {
                                (Some((32, m)), _) => Some((x, m as u32)),
                                (_, Some((32, m))) => Some((mv, m as u32)),
                                _ => None,
                            };
                            // Bits cleared by `m` are all shifted out the top by `<< s`.
                            if let Some((base, m)) = inner_m
                                && ((!m) & (u32::MAX >> (s as u32))) == 0
                            {
                                self.insts[id as usize].op = Op::Bin(Bin::Shl, base, sv);
                                changed = true;
                            }
                        }
                    }
                    Op::Bin(Bin::LShr, V::Inst(aid), sv) => {
                        if let Some((32, s)) = self.int_k(sv)
                            && s > 0
                            && s < 32
                            && let Op::Bin(Bin::And, x, mv) = self.insts[aid as usize].op
                        {
                            let inner_m = match (self.int_k(mv), self.int_k(x)) {
                                (Some((32, m)), _) => Some((x, m as u32)),
                                (_, Some((32, m))) => Some((mv, m as u32)),
                                _ => None,
                            };
                            // Bits cleared by `m` are all shifted out the bottom by `>> s`.
                            if let Some((base, m)) = inner_m
                                && ((!m) & (u32::MAX << (s as u32))) == 0
                            {
                                self.insts[id as usize].op = Op::Bin(Bin::LShr, base, sv);
                                changed = true;
                            }
                        }
                    }
                    Op::Bin(Bin::Or, a, b) => {
                        let (other, k) = match (self.int_k(b), self.int_k(a)) {
                            (Some((32, kb)), _) => (a, kb as u32),
                            (_, Some((32, ka))) => (b, ka as u32),
                            _ => continue,
                        };
                        if let V::Inst(oid) = other
                            && let Op::Bin(Bin::And, x, mv) = self.insts[oid as usize].op
                        {
                            let inner_m = match (self.int_k(mv), self.int_k(x)) {
                                (Some((32, m)), _) => Some((x, m as u32)),
                                (_, Some((32, m))) => Some((mv, m as u32)),
                                _ => None,
                            };
                            // Every bit cleared by `m` is immediately set to 1 by `| k`.
                            if let Some((base, m)) = inner_m
                                && ((!m) & (!k)) == 0
                            {
                                let kv = self.i32(k);
                                self.insts[id as usize].op = Op::Bin(Bin::Or, base, kv);
                                changed = true;
                            }
                        }
                    }
                    Op::Call(f, ref args)
                        if (self.opt_umin_bounds || feeds_heap_handle[id as usize])
                            && args.len() == 3
                            && self.funcs[f as usize].name == "dx.op.binary.i32"
                            && self.int_k(args[0]).is_some_and(|(_, code)| code == 40) =>
                    {
                        let (a, b) = (args[1], args[2]);
                        if let Some((32, limit)) = self.int_k(b)
                            && (!kz_of(self, &kz, a)) <= (limit as u32)
                        {
                            repl[id as usize] = Some(a);
                            changed = true;
                        } else if let Some((32, limit)) = self.int_k(a)
                            && (!kz_of(self, &kz, b)) <= (limit as u32)
                        {
                            repl[id as usize] = Some(b);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        if repl.iter().any(Option::is_some) {
            self.apply_replacements(&repl);
        }
        // Keep `CONSTANTS_REACH` referenced cleanly if used for future inline heap-offset bounds.
        let _ = CONSTANTS_REACH;
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Cast, pred};
    use crate::emit::shader::Shader;
    use crate::emit::validator::Validator;
    use crate::emit::{
        C6_ALL, C6_ARM_HOIST_SINK, C6_DEAD_DESC_MASK, C6_LOAD4_COALESCE, C6_REDUNDANT_RELOAD,
        with_c6_opt,
    };

    fn validate_dxil(mut dxil: Vec<u8>) {
        let path = Validator::default_path()
            .expect("DXIL validation requires the Windows SDK or PEGASUS_DXIL");
        let mut validator = Validator::load(Some(&path)).expect("cannot load DXIL validator");
        validator
            .validate(&mut dxil)
            .expect("dxil.dll validation failed");
    }

    fn count_op_calls(m: &Module, prefix: &str) -> usize {
        let reached = m.reached();
        let mut count = 0usize;
        for (bi, blk) in m.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                if let Op::Call(f, _) = m.insts[id as usize].op
                    && m.funcs[f as usize].name.starts_with(prefix)
                {
                    count += 1;
                }
            }
        }
        count
    }

    fn count_bin_ops(m: &Module, target: Bin) -> usize {
        let reached = m.reached();
        let mut count = 0usize;
        for (bi, blk) in m.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                if matches!(m.insts[id as usize].op, Op::Bin(op, _, _) if op == target) {
                    count += 1;
                }
            }
        }
        count
    }

    fn res_ret_i32(sh: &mut Shader) -> Ty {
        let i = sh.t.i32;
        sh.m.named_struct("dx.types.ResRet.i32", vec![i, i, i, i, i])
    }

    fn cbuf_ret_f32(sh: &mut Shader) -> Ty {
        let f = sh.t.f32;
        sh.m.named_struct("dx.types.CBufRet.f32", vec![f, f, f, f])
    }

    fn raw_load_scalar(sh: &mut Shader, blk: usize, h: V, off: V, is_float: bool) -> V {
        let undef = sh.m.undef(sh.t.i32);
        let m1 = sh.m.i8(1);
        let a4 = sh.m.i32(4);
        let (name, ret) = if is_float {
            ("rawBufferLoad.f32", sh.t.res_ret)
        } else {
            let ret = res_ret_i32(sh);
            ("rawBufferLoad.i32", ret)
        };
        let ld = sh.op(
            blk,
            name,
            Attr::ReadOnly,
            ret,
            139,
            &[h, off, undef, m1, a4],
        );
        sh.m.extract(blk, ld, 0)
    }

    fn raw_store_scalar_i32(sh: &mut Shader, blk: usize, h: V, off: V, val: V) {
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
            &[h, off, undef, val, undef, undef, undef, m1, a4],
        );
    }

    fn emit_barrier(sh: &mut Shader, blk: usize) {
        let mode = sh.m.i32(3); // threadgroup sync + UAV device memory fence
        let void_ty = sh.t.void;
        sh.op(blk, "barrier", Attr::NoDuplicate, void_ty, 80, &[mode]);
    }

    fn isolated_compute_shader(c6_mask: u32) -> Shader {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        sh.m.opt_p24_mask = 0;
        sh.m.opt_c4_mask = 0;
        sh.m.opt_c41_mask = 0;
        sh.m.opt_c5_mask = 0;
        sh.m.opt_c6_mask = c6_mask;
        sh.m.opt_wide_raw_loads = false;
        sh
    }

    #[test]
    fn c6_load4_coalesce_merges_aligned_dynamic_base_and_cross_type_and_validates() {
        let mut sh = isolated_compute_shader(C6_LOAD4_COALESCE);
        let b0 = sh.entry;
        let srv = sh.root_srv_handle(0);
        let uav = sh.root_uav_handle(1);
        let tid = sh.op(
            b0,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            sh.t.i32,
            96,
            &[],
        );
        let sh4 = sh.m.i32(4);
        let base = sh.m.bin(b0, Bin::Shl, tid, sh4); // bounded <= 1023*16 and low 4 bits zero!
        let k4 = sh.m.i32(4);
        let k8 = sh.m.i32(8);
        let k12 = sh.m.i32(12);
        let off1 = sh.m.bin(b0, Bin::Add, base, k4);
        let off2 = sh.m.bin(b0, Bin::Or, base, k8);
        let off3 = sh.m.bin(b0, Bin::Add, base, k12);

        // Mix `.i32` and `.f32` loads on +0/+4/+8/+12!
        let v0 = raw_load_scalar(&mut sh, b0, srv, base, false);
        let v1_f = raw_load_scalar(&mut sh, b0, srv, off1, true);
        let v1 = sh.m.cast(b0, Cast::Bitcast, v1_f, sh.t.i32);
        let v2 = raw_load_scalar(&mut sh, b0, srv, off2, false);
        let v3 = raw_load_scalar(&mut sh, b0, srv, off3, false);

        let s01 = sh.m.bin(b0, Bin::Add, v0, v1);
        let s23 = sh.m.bin(b0, Bin::Add, v2, v3);
        let sum = sh.m.bin(b0, Bin::Add, s01, s23);
        raw_store_scalar_i32(&mut sh, b0, uav, base, sum);
        sh.m.terminate(b0, Term::Ret);

        assert_eq!(count_op_calls(&sh.m, "dx.op.rawBufferLoad."), 4);
        sh.m.optimise(opt::FOLD | opt::DEAD);
        assert_eq!(
            count_op_calls(&sh.m, "dx.op.rawBufferLoad."),
            1,
            "4 adjacent aligned raw loads (+0/+4/+8/+12, incl. cross-type) must coalesce into 1 Load4"
        );
        validate_dxil(sh.finish());
    }

    #[test]
    fn c6_load4_coalesce_blocks_across_store_barrier_and_unbounded_wrapping_base() {
        // Negative guard 1: intervening UAV store prevents coalescing.
        let mut sh_store = isolated_compute_shader(C6_LOAD4_COALESCE);
        let b0 = sh_store.entry;
        let srv = sh_store.root_srv_handle(0);
        let uav = sh_store.root_uav_handle(1);
        let k0 = sh_store.m.i32(0);
        let k4 = sh_store.m.i32(4);
        let a = raw_load_scalar(&mut sh_store, b0, srv, k0, false);
        raw_store_scalar_i32(&mut sh_store, b0, uav, k4, a);
        let b = raw_load_scalar(&mut sh_store, b0, srv, k4, false);
        let s = sh_store.m.bin(b0, Bin::Add, a, b);
        raw_store_scalar_i32(&mut sh_store, b0, uav, k0, s);
        sh_store.m.terminate(b0, Term::Ret);

        sh_store.m.optimise(opt::FOLD | opt::DEAD);
        assert_eq!(
            count_op_calls(&sh_store.m, "dx.op.rawBufferLoad."),
            2,
            "intervening UAV store MUST block raw load coalescing"
        );
        validate_dxil(sh_store.finish());

        // Negative guard 2: intervening barrier prevents coalescing even without buffer stores.
        let mut sh_bar = isolated_compute_shader(C6_LOAD4_COALESCE);
        let b0 = sh_bar.entry;
        let srv = sh_bar.root_srv_handle(0);
        let uav = sh_bar.root_uav_handle(1);
        let k0 = sh_bar.m.i32(0);
        let k4 = sh_bar.m.i32(4);
        let a = raw_load_scalar(&mut sh_bar, b0, srv, k0, false);
        emit_barrier(&mut sh_bar, b0);
        let b = raw_load_scalar(&mut sh_bar, b0, srv, k4, false);
        let s = sh_bar.m.bin(b0, Bin::Add, a, b);
        raw_store_scalar_i32(&mut sh_bar, b0, uav, k0, s);
        sh_bar.m.terminate(b0, Term::Ret);

        sh_bar.m.optimise(opt::FOLD | opt::DEAD);
        assert_eq!(
            count_op_calls(&sh_bar.m, "dx.op.rawBufferLoad."),
            2,
            "intervening barrier MUST block raw load coalescing"
        );
        validate_dxil(sh_bar.finish());

        // Negative guard 3: arbitrary unaligned dynamic base `tid` could wrap on `tid + 4`.
        let mut sh_wrap = isolated_compute_shader(C6_LOAD4_COALESCE);
        let b0 = sh_wrap.entry;
        let srv = sh_wrap.root_srv_handle(0);
        let uav = sh_wrap.root_uav_handle(1);
        let k0 = sh_wrap.m.i32(0);
        let k4 = sh_wrap.m.i32(4);
        let dyn_base = raw_load_scalar(&mut sh_wrap, b0, srv, k0, false);
        let dyn_plus4 = sh_wrap.m.bin(b0, Bin::Add, dyn_base, k4);
        let x0 = raw_load_scalar(&mut sh_wrap, b0, srv, dyn_base, false);
        let x1 = raw_load_scalar(&mut sh_wrap, b0, srv, dyn_plus4, false);
        let sum = sh_wrap.m.bin(b0, Bin::Add, x0, x1);
        raw_store_scalar_i32(&mut sh_wrap, b0, uav, k0, sum);
        sh_wrap.m.terminate(b0, Term::Ret);

        sh_wrap.m.optimise(opt::FOLD | opt::DEAD);
        assert_eq!(
            count_op_calls(&sh_wrap.m, "dx.op.rawBufferLoad."),
            3,
            "unbounded unaligned dynamic base MUST NOT coalesce across potential u32 wrap"
        );
        validate_dxil(sh_wrap.finish());
    }

    #[test]
    fn c6_load4_coalesce_unifies_same_row_cross_type_cbv_loads() {
        let mut sh = isolated_compute_shader(C6_LOAD4_COALESCE);
        let b0 = sh.entry;
        let cbv = sh.root_cbv_handle(0);
        let uav = sh.root_uav_handle(1);
        let row0 = sh.m.i32(0);
        let c_i = sh.op(
            b0,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            sh.t.cbuf_ret,
            59,
            &[cbv, row0],
        );
        let cbuf_f_ty = cbuf_ret_f32(&mut sh);
        let c_f = sh.op(
            b0,
            "cbufferLoadLegacy.f32",
            Attr::ReadOnly,
            cbuf_f_ty,
            59,
            &[cbv, row0],
        );
        let x = sh.m.extract(b0, c_i, 0);
        let yf = sh.m.extract(b0, c_f, 1);
        let y = sh.m.cast(b0, Cast::Bitcast, yf, sh.t.i32);
        let sum = sh.m.bin(b0, Bin::Add, x, y);
        raw_store_scalar_i32(&mut sh, b0, uav, row0, sum);
        sh.m.terminate(b0, Term::Ret);

        assert_eq!(count_op_calls(&sh.m, "dx.op.cbufferLoadLegacy."), 2);
        sh.m.optimise(opt::FOLD | opt::DEAD);
        assert_eq!(
            count_op_calls(&sh.m, "dx.op.cbufferLoadLegacy."),
            1,
            "same-row f32/i32 cbufferLoadLegacy calls must coalesce to 1 load"
        );
        validate_dxil(sh.finish());
    }

    #[test]
    fn c6_sink_preserves_unary_opcode_and_only_merges_data() {
        for (left, right, sink) in [(24, 25, false), (25, 24, false), (24, 24, true)] {
            let mut sh = isolated_compute_shader(C6_ARM_HOIST_SINK);
            let head = sh.entry;
            let t = sh.m.new_block();
            let f = sh.m.new_block();
            let merge = sh.m.new_block();
            let uav = sh.root_uav_handle(1);
            let zero = sh.m.i32(0);
            let tid = sh.op(head, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[zero]);
            let cond = sh.m.cmp(head, pred::NE, tid, zero);
            let x = sh.m.cast(head, Cast::Bitcast, tid, sh.t.f32);
            let y = if sink {
                sh.m.bin(head, Bin::Add, x, x)
            } else {
                x
            };
            sh.m.terminate(head, Term::CondBr(cond, t, f));
            let a = sh.op(t, "unary.f32", Attr::ReadNone, sh.t.f32, left, &[x]);
            let b = sh.op(f, "unary.f32", Attr::ReadNone, sh.t.f32, right, &[y]);
            sh.m.terminate(t, Term::Br(merge));
            sh.m.terminate(f, Term::Br(merge));
            let phi = sh.m.phi(merge, sh.t.f32);
            sh.m.set_phi(phi, vec![(a, t), (b, f)]);
            let bits = sh.m.cast(merge, Cast::Bitcast, phi, sh.t.i32);
            raw_store_scalar_i32(&mut sh, merge, uav, zero, bits);
            sh.m.terminate(merge, Term::Ret);

            assert_eq!(
                sh.m.c6_sink_diamond_tails(),
                sink,
                "opcodes {left}, {right}"
            );
            assert_eq!(
                count_op_calls(&sh.m, "dx.op.unary."),
                if sink { 1 } else { 2 }
            );
            validate_dxil(sh.finish());
        }
    }

    #[test]
    fn c6_pure_calls_require_a_literal_opcode_even_for_binary_ops() {
        let mut sh = isolated_compute_shader(C6_ARM_HOIST_SINK);
        let zero = sh.m.i32(0);
        let tid = sh.op(
            sh.entry,
            "threadId.i32",
            Attr::ReadNone,
            sh.t.i32,
            93,
            &[zero],
        );
        let V::Inst(id) = sh.op(
            sh.entry,
            "binary.i32",
            Attr::ReadNone,
            sh.t.i32,
            38,
            &[tid, zero],
        ) else {
            unreachable!()
        };
        let Op::Call(callee, args) = &sh.m.insts[id as usize].op else {
            unreachable!()
        };
        assert!(is_c6_pure_alu_call(&sh.m, *callee, args));
        assert!(!is_c6_pure_alu_call(&sh.m, *callee, &[tid, tid, zero]));
        assert!(!is_c6_pure_alu_call(&sh.m, *callee, &[]));
    }

    #[test]
    fn c6_arm_hoist_sink_hoists_diamond_cbv_and_sinks_tail_op_without_phi_growth() {
        let mut sh = isolated_compute_shader(C6_ARM_HOIST_SINK);
        let b0 = sh.entry;
        let b_t = sh.m.new_block();
        let b_f = sh.m.new_block();
        let b_m = sh.m.new_block();

        let cbv = sh.root_cbv_handle(0);
        let uav = sh.root_uav_handle(1);
        let k0 = sh.m.i32(0);
        let k1 = sh.m.i32(1);
        let k7 = sh.m.i32(7);
        let tid = sh.op(b0, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[k0]);
        let bit0 = sh.m.bin(b0, Bin::And, tid, k1);
        let cond = sh.m.cmp(b0, pred::NE, bit0, k0);
        sh.m.terminate(b0, Term::CondBr(cond, b_t, b_f));

        // Arm T: identical CBV load + unique add + identical tail mul-by-k7.
        let ct = sh.op(
            b_t,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            sh.t.cbuf_ret,
            59,
            &[cbv, k0],
        );
        let xt = sh.m.extract(b_t, ct, 0);
        let yt = sh.m.bin(b_t, Bin::Add, xt, tid);
        let tail_t = sh.m.bin(b_t, Bin::Mul, yt, k7);
        sh.m.terminate(b_t, Term::Br(b_m));

        // Arm F: identical CBV load + different sub + identical tail mul-by-k7.
        let cf = sh.op(
            b_f,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            sh.t.cbuf_ret,
            59,
            &[cbv, k0],
        );
        let xf = sh.m.extract(b_f, cf, 0);
        let yf = sh.m.bin(b_f, Bin::Sub, xf, tid);
        let tail_f = sh.m.bin(b_f, Bin::Mul, yf, k7);
        sh.m.terminate(b_f, Term::Br(b_m));

        let phi = sh.m.phi(b_m, sh.t.i32);
        sh.m.set_phi(phi, vec![(tail_t, b_t), (tail_f, b_f)]);
        raw_store_scalar_i32(&mut sh, b_m, uav, k0, phi);
        sh.m.terminate(b_m, Term::Ret);

        assert_eq!(count_op_calls(&sh.m, "dx.op.cbufferLoadLegacy."), 2);
        assert_eq!(count_bin_ops(&sh.m, Bin::Mul), 2);

        sh.m.optimise(opt::REUSE | opt::DEAD);
        assert_eq!(
            count_op_calls(&sh.m, "dx.op.cbufferLoadLegacy."),
            1,
            "duplicated diamond CBV load must hoist to head block"
        );
        assert_eq!(
            count_bin_ops(&sh.m, Bin::Mul),
            1,
            "identical single-diff tail Mul must sink post-merge"
        );
        assert_eq!(
            sh.m.blocks[b_m].phis.len(),
            1,
            "sinking must NEVER increase Phi count in merge block"
        );
        validate_dxil(sh.finish());
    }

    #[test]
    fn c6_arm_hoist_sink_rejects_two_diff_tail_and_float_commutation() {
        // Tail float Sub(a_t, b_t) vs Sub(a_f, b_f) with 2 differing operands must NOT sink.
        let mut sh = isolated_compute_shader(C6_ARM_HOIST_SINK);
        let b0 = sh.entry;
        let b_t = sh.m.new_block();
        let b_f = sh.m.new_block();
        let b_m = sh.m.new_block();

        let cbv = sh.root_cbv_handle(0);
        let uav = sh.root_uav_handle(1);
        let k0 = sh.m.i32(0);
        let k1 = sh.m.i32(1);
        let cbuf_f_ty = cbuf_ret_f32(&mut sh);
        let c = sh.op(
            b0,
            "cbufferLoadLegacy.f32",
            Attr::ReadOnly,
            cbuf_f_ty,
            59,
            &[cbv, k0],
        );
        let f0 = sh.m.extract(b0, c, 0);
        let f1 = sh.m.extract(b0, c, 1);
        let f2 = sh.m.extract(b0, c, 2);
        let f3 = sh.m.extract(b0, c, 3);
        let tid = sh.op(b0, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[k0]);
        let bit0 = sh.m.bin(b0, Bin::And, tid, k1);
        let cond = sh.m.cmp(b0, pred::NE, bit0, k0);
        sh.m.terminate(b0, Term::CondBr(cond, b_t, b_f));

        // 2 differing operands (`f0,f1` vs `f2,f3`) -> sinking would double Phi count!
        let mt = sh.m.bin(b_t, Bin::Add, f0, f1);
        sh.m.terminate(b_t, Term::Br(b_m));
        let mf = sh.m.bin(b_f, Bin::Add, f2, f3);
        sh.m.terminate(b_f, Term::Br(b_m));

        let phi = sh.m.phi(b_m, sh.t.f32);
        sh.m.set_phi(phi, vec![(mt, b_t), (mf, b_f)]);
        let bits = sh.m.cast(b_m, Cast::Bitcast, phi, sh.t.i32);
        raw_store_scalar_i32(&mut sh, b_m, uav, k0, bits);
        sh.m.terminate(b_m, Term::Ret);

        sh.m.optimise(opt::REUSE | opt::DEAD);
        assert_eq!(
            count_bin_ops(&sh.m, Bin::Add),
            2,
            "2-differing-operand tail op must NOT sink (prevents Phi/VGPR growth)"
        );
        assert_eq!(sh.m.blocks[b_m].phis.len(), 1);
        validate_dxil(sh.finish());
    }

    #[test]
    fn c6_arm_hoist_sink_blocks_divergent_non_uniform_false_heap_handle_and_trapping_div_rem() {
        // 1. Dynamic `createHandleFromHeap(idx, sampler=false, nonUniform=false)` MUST NOT hoist
        //    across a divergence-splitting branch (it may only be uniform within each arm).
        let mut sh = isolated_compute_shader(C6_ARM_HOIST_SINK);
        let b0 = sh.entry;
        let b_t = sh.m.new_block();
        let b_f = sh.m.new_block();
        let b_m = sh.m.new_block();
        let uav = sh.root_uav_handle(1);
        let k0 = sh.m.i32(0);
        let k1 = sh.m.i32(1);
        let k4 = sh.m.i32(4);
        let tid = sh.op(b0, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[k0]);
        let bit0 = sh.m.bin(b0, Bin::And, tid, k1);
        let cond = sh.m.cmp(b0, pred::NE, bit0, k0);
        // `dyn_idx` is dynamically uniform inside each arm but divergent across the branch!
        let dyn_idx = sh.m.bin(b0, Bin::And, tid, k1);
        sh.m.terminate(b0, Term::CondBr(cond, b_t, b_f));

        let ht = sh.heap_handle(b_t, dyn_idx, false, false, (0x000B, 0));
        let vt = raw_load_scalar(&mut sh, b_t, ht, k0, false);
        sh.m.terminate(b_t, Term::Br(b_m));

        let hf = sh.heap_handle(b_f, dyn_idx, false, false, (0x000B, 0));
        let vf = raw_load_scalar(&mut sh, b_f, hf, k4, false);
        sh.m.terminate(b_f, Term::Br(b_m));

        let phi = sh.m.phi(b_m, sh.t.i32);
        sh.m.set_phi(phi, vec![(vt, b_t), (vf, b_f)]);
        raw_store_scalar_i32(&mut sh, b_m, uav, k0, phi);
        sh.m.terminate(b_m, Term::Ret);

        assert_eq!(count_op_calls(&sh.m, "dx.op.createHandleFromHeap"), 2);
        sh.m.c6_hoist_sink_diamond_arms();
        assert_eq!(
            count_op_calls(&sh.m, "dx.op.createHandleFromHeap"),
            2,
            "dynamic createHandleFromHeap(nonUniform=false) MUST NOT be hoisted by C6_ARM_HOIST_SINK"
        );
        validate_dxil(sh.finish());

        // 1b. Same dynamic handle WITH `nonUniform=true` IS legally hoistable by C6_ARM_HOIST_SINK.
        let mut sh_nu = isolated_compute_shader(C6_ARM_HOIST_SINK);
        let b0 = sh_nu.entry;
        let b_t = sh_nu.m.new_block();
        let b_f = sh_nu.m.new_block();
        let b_m = sh_nu.m.new_block();
        let uav = sh_nu.root_uav_handle(1);
        let k0 = sh_nu.m.i32(0);
        let k1 = sh_nu.m.i32(1);
        let k4 = sh_nu.m.i32(4);
        let tid = sh_nu.op(b0, "threadId.i32", Attr::ReadNone, sh_nu.t.i32, 93, &[k0]);
        let bit0 = sh_nu.m.bin(b0, Bin::And, tid, k1);
        let cond = sh_nu.m.cmp(b0, pred::NE, bit0, k0);
        let dyn_idx = sh_nu.m.bin(b0, Bin::And, tid, k1);
        sh_nu.m.terminate(b0, Term::CondBr(cond, b_t, b_f));

        let ht = sh_nu.heap_handle(b_t, dyn_idx, false, true, (0x000B, 0));
        let vt = raw_load_scalar(&mut sh_nu, b_t, ht, k0, false);
        sh_nu.m.terminate(b_t, Term::Br(b_m));

        let hf = sh_nu.heap_handle(b_f, dyn_idx, false, true, (0x000B, 0));
        let vf = raw_load_scalar(&mut sh_nu, b_f, hf, k4, false);
        sh_nu.m.terminate(b_f, Term::Br(b_m));

        let phi = sh_nu.m.phi(b_m, sh_nu.t.i32);
        sh_nu.m.set_phi(phi, vec![(vt, b_t), (vf, b_f)]);
        raw_store_scalar_i32(&mut sh_nu, b_m, uav, k0, phi);
        sh_nu.m.terminate(b_m, Term::Ret);

        assert_eq!(count_op_calls(&sh_nu.m, "dx.op.createHandleFromHeap"), 2);
        sh_nu.m.c6_hoist_sink_diamond_arms();
        assert_eq!(
            count_op_calls(&sh_nu.m, "dx.op.createHandleFromHeap"),
            1,
            "createHandleFromHeap(nonUniform=true) is legally hoistable across diamond arms"
        );
        validate_dxil(sh_nu.finish());

        // 2. Trapping integer `UDiv` / `SDiv` / `URem` MUST NOT hoist across a guarding branch.
        let mut sh_div = isolated_compute_shader(C6_ARM_HOIST_SINK);
        let b0 = sh_div.entry;
        let b_t = sh_div.m.new_block();
        let b_f = sh_div.m.new_block();
        let b_m = sh_div.m.new_block();
        let cbv = sh_div.root_cbv_handle(0);
        let uav = sh_div.root_uav_handle(1);
        let k0 = sh_div.m.i32(0);
        let k1 = sh_div.m.i32(1);
        let k4 = sh_div.m.i32(4);
        let k8 = sh_div.m.i32(8);
        let c = sh_div.op(
            b0,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            sh_div.t.cbuf_ret,
            59,
            &[cbv, k0],
        );
        let num = sh_div.m.extract(b0, c, 0);
        let den = sh_div.m.extract(b0, c, 1);
        let tid = sh_div.op(b0, "threadId.i32", Attr::ReadNone, sh_div.t.i32, 93, &[k0]);
        let bit0 = sh_div.m.bin(b0, Bin::And, tid, k1);
        let cond = sh_div.m.cmp(b0, pred::NE, bit0, k0);
        sh_div.m.terminate(b0, Term::CondBr(cond, b_t, b_f));

        let qt_u = sh_div.m.bin(b_t, Bin::UDiv, num, den);
        let qt_s = sh_div.m.bin(b_t, Bin::SDiv, num, den);
        let rt_u = sh_div.m.bin(b_t, Bin::URem, num, den);
        let t_sum = sh_div.m.bin(b_t, Bin::Add, qt_u, qt_s);
        let t_res = sh_div.m.bin(b_t, Bin::Add, t_sum, rt_u);
        raw_store_scalar_i32(&mut sh_div, b_t, uav, k4, t_res);
        sh_div.m.terminate(b_t, Term::Br(b_m));

        let qf_u = sh_div.m.bin(b_f, Bin::UDiv, num, den);
        let qf_s = sh_div.m.bin(b_f, Bin::SDiv, num, den);
        let rf_u = sh_div.m.bin(b_f, Bin::URem, num, den);
        let f_sum = sh_div.m.bin(b_f, Bin::Add, qf_u, qf_s);
        let f_res = sh_div.m.bin(b_f, Bin::Add, f_sum, rf_u);
        raw_store_scalar_i32(&mut sh_div, b_f, uav, k8, f_res);
        sh_div.m.terminate(b_f, Term::Br(b_m));

        sh_div.m.terminate(b_m, Term::Ret);
        sh_div.m.optimise(opt::REUSE | opt::DEAD);
        assert_eq!(
            count_bin_ops(&sh_div.m, Bin::UDiv),
            2,
            "UDiv must not hoist"
        );
        assert_eq!(
            count_bin_ops(&sh_div.m, Bin::SDiv),
            2,
            "SDiv must not hoist"
        );
        assert_eq!(
            count_bin_ops(&sh_div.m, Bin::URem),
            2,
            "URem must not hoist"
        );
        validate_dxil(sh_div.finish());
    }

    #[test]
    fn c6_redundant_reload_preserves_sparse_status_lane4_under_wider_dominator() {
        // Dominating Load4 (`mask = 15`) at +0 MUST NOT replace a dominated Load1 (`mask = 1`)
        // at +0 whose lane-4 sparse residency status is observed (`checkAccessFullyMapped`).
        let mut sh = isolated_compute_shader(C6_REDUNDANT_RELOAD);
        let b0 = sh.entry;
        let b1 = sh.m.new_block();
        let srv = sh.root_srv_handle(0);
        let uav = sh.root_uav_handle(1);
        let k0 = sh.m.i32(0);
        let undef = sh.m.undef(sh.t.i32);
        let m15 = sh.m.i8(15);
        let m1 = sh.m.i8(1);
        let a4 = sh.m.i32(4);
        let ld_ret = res_ret_i32(&mut sh);

        let ld4 = sh.op(
            b0,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            ld_ret,
            139,
            &[srv, k0, undef, m15, a4],
        );
        let v0 = sh.m.extract(b0, ld4, 0);
        sh.m.terminate(b0, Term::Br(b1));

        let ld1 = sh.op(
            b1,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            ld_ret,
            139,
            &[srv, k0, undef, m1, a4],
        );
        let status = sh.m.extract(b1, ld1, 4);
        sh.flags |= crate::emit::shader::flags::TILED_RESOURCES;
        let mapped = sh.op(
            b1,
            "checkAccessFullyMapped.i32",
            Attr::ReadNone,
            sh.t.i1,
            71,
            &[status],
        );
        let mapped_i32 = sh.m.cast(b1, Cast::ZExt, mapped, sh.t.i32);
        let out = sh.m.bin(b1, Bin::Add, v0, mapped_i32);
        raw_store_scalar_i32(&mut sh, b1, uav, k0, out);
        sh.m.terminate(b1, Term::Ret);

        assert_eq!(count_op_calls(&sh.m, "dx.op.rawBufferLoad."), 2);
        sh.m.optimise(opt::REUSE | opt::DEAD);
        assert_eq!(
            count_op_calls(&sh.m, "dx.op.rawBufferLoad."),
            2,
            "wider-mask dominator (mask=15) MUST NOT replace a narrower load (mask=1) with live lane-4 status"
        );
        validate_dxil(sh.finish());

        // Same-mask dominator (`mask = 1` dominating `mask = 1`) at +0 IS safe to eliminate
        // even when lane-4 sparse status is live (identical tile footprint).
        let mut sh_same = isolated_compute_shader(C6_REDUNDANT_RELOAD);
        let b0 = sh_same.entry;
        let b1 = sh_same.m.new_block();
        let srv = sh_same.root_srv_handle(0);
        let uav = sh_same.root_uav_handle(1);
        let k0 = sh_same.m.i32(0);
        let undef = sh_same.m.undef(sh_same.t.i32);
        let m1 = sh_same.m.i8(1);
        let a4 = sh_same.m.i32(4);
        let ld_ret = res_ret_i32(&mut sh_same);
        let d0 = sh_same.op(
            b0,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            ld_ret,
            139,
            &[srv, k0, undef, m1, a4],
        );
        let v0 = sh_same.m.extract(b0, d0, 0);
        sh_same.m.terminate(b0, Term::Br(b1));
        let d1 = sh_same.op(
            b1,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            ld_ret,
            139,
            &[srv, k0, undef, m1, a4],
        );
        let st1 = sh_same.m.extract(b1, d1, 4);
        sh_same.flags |= crate::emit::shader::flags::TILED_RESOURCES;
        let mp1 = sh_same.op(
            b1,
            "checkAccessFullyMapped.i32",
            Attr::ReadNone,
            sh_same.t.i1,
            71,
            &[st1],
        );
        let mp_i32 = sh_same.m.cast(b1, Cast::ZExt, mp1, sh_same.t.i32);
        let out = sh_same.m.bin(b1, Bin::Add, v0, mp_i32);
        raw_store_scalar_i32(&mut sh_same, b1, uav, k0, out);
        sh_same.m.terminate(b1, Term::Ret);
        sh_same.m.optimise(opt::REUSE | opt::DEAD);
        assert_eq!(
            count_op_calls(&sh_same.m, "dx.op.rawBufferLoad."),
            1,
            "exact same-mask dominator (mask=1) safely satisfies live lane-4 status"
        );
        validate_dxil(sh_same.finish());
    }

    #[test]
    fn c6_redundant_reload_eliminates_dominated_lane_slice_and_blocks_on_uav_store_or_barrier() {
        // Positive: Load4 at +0 in entry dominates Load1 at +8 in branch with no store/barrier.
        let mut sh = isolated_compute_shader(C6_REDUNDANT_RELOAD);
        let b0 = sh.entry;
        let b1 = sh.m.new_block();
        let b2 = sh.m.new_block();
        let srv = sh.root_srv_handle(0);
        let uav = sh.root_uav_handle(1);
        let k0 = sh.m.i32(0);
        let k1 = sh.m.i32(1);
        let k8 = sh.m.i32(8);
        let undef = sh.m.undef(sh.t.i32);
        let m15 = sh.m.i8(15);
        let a4 = sh.m.i32(4);
        let ld4_ret = res_ret_i32(&mut sh);
        let ld4 = sh.op(
            b0,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            ld4_ret,
            139,
            &[srv, k0, undef, m15, a4],
        );
        let v0 = sh.m.extract(b0, ld4, 0);
        let tid = sh.op(b0, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[k0]);
        let bit0 = sh.m.bin(b0, Bin::And, tid, k1);
        let cond = sh.m.cmp(b0, pred::NE, bit0, k0);
        sh.m.terminate(b0, Term::CondBr(cond, b1, b2));

        // Dominated reload of lane 2 (+8) as `.f32`!
        let v2_f = raw_load_scalar(&mut sh, b1, srv, k8, true);
        let v2 = sh.m.cast(b1, Cast::Bitcast, v2_f, sh.t.i32);
        let s1 = sh.m.bin(b1, Bin::Add, v0, v2);
        raw_store_scalar_i32(&mut sh, b1, uav, k0, s1);
        sh.m.terminate(b1, Term::Br(b2));
        sh.m.terminate(b2, Term::Ret);

        assert_eq!(count_op_calls(&sh.m, "dx.op.rawBufferLoad."), 2);
        sh.m.optimise(opt::REUSE | opt::DEAD);
        assert_eq!(
            count_op_calls(&sh.m, "dx.op.rawBufferLoad."),
            1,
            "dominated sub-slice cross-type reload must reuse dominating Load4 lane 2"
        );
        validate_dxil(sh.finish());

        // Negative: intervening aliasing UAV store in intermediate block MUST block elimination!
        let mut sh_bad = isolated_compute_shader(C6_REDUNDANT_RELOAD);
        let b0 = sh_bad.entry;
        let b1 = sh_bad.m.new_block();
        let b2 = sh_bad.m.new_block();
        let srv = sh_bad.root_srv_handle(0);
        let uav = sh_bad.root_uav_handle(1);
        let k0 = sh_bad.m.i32(0);
        let k8 = sh_bad.m.i32(8);
        let undef = sh_bad.m.undef(sh_bad.t.i32);
        let m15 = sh_bad.m.i8(15);
        let a4 = sh_bad.m.i32(4);
        let ld4_bad_ret = res_ret_i32(&mut sh_bad);
        let ld4 = sh_bad.op(
            b0,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            ld4_bad_ret,
            139,
            &[srv, k0, undef, m15, a4],
        );
        let v0 = sh_bad.m.extract(b0, ld4, 0);
        sh_bad.m.terminate(b0, Term::Br(b1));

        // Intervening store in b1 before b2!
        raw_store_scalar_i32(&mut sh_bad, b1, uav, k8, v0);
        sh_bad.m.terminate(b1, Term::Br(b2));

        let v2 = raw_load_scalar(&mut sh_bad, b2, srv, k8, false);
        let sum = sh_bad.m.bin(b2, Bin::Add, v0, v2);
        raw_store_scalar_i32(&mut sh_bad, b2, uav, k0, sum);
        sh_bad.m.terminate(b2, Term::Ret);

        sh_bad.m.optimise(opt::REUSE | opt::DEAD);
        assert_eq!(
            count_op_calls(&sh_bad.m, "dx.op.rawBufferLoad."),
            2,
            "intervening UAV store on path MUST prevent redundant reload elimination"
        );
        validate_dxil(sh_bad.finish());
    }

    #[test]
    fn c6_dead_desc_mask_strips_provably_zero_and_subsumed_masks_and_preserves_live_masks() {
        let mut sh = isolated_compute_shader(C6_DEAD_DESC_MASK);
        let b0 = sh.entry;
        let uav = sh.root_uav_handle(1);
        let k0 = sh.m.i32(0);
        let k2 = sh.m.i32(2);
        let tid_g = sh.op(
            b0,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            sh.t.i32,
            96,
            &[],
        );
        // `tid_g <= 1023` (`0x3FF`): `& 0x7FF` is provably dead!
        let m_7ff = sh.m.i32(0x7FF);
        let dead_hi = sh.m.bin(b0, Bin::And, tid_g, m_7ff);
        // `(dead_hi << 2) & !3`: low 2 bits already 0 -> `& !3` is provably dead!
        let shifted = sh.m.bin(b0, Bin::Shl, dead_hi, k2);
        let align_mask = sh.m.i32(!3u32);
        let dead_align = sh.m.bin(b0, Bin::And, shifted, align_mask);
        // `LShr(And(tid_g, !3), 2)` -> `LShr(tid_g, 2)`: low 2 bits shifted out!
        let dyn_tid = sh.op(b0, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[k0]);
        let pre_mask = sh.m.bin(b0, Bin::And, dyn_tid, align_mask);
        let shifted_down = sh.m.bin(b0, Bin::LShr, pre_mask, k2);
        // Live mask on arbitrary `dyn_tid`: `& 0x3FF` MUST stay!
        let m_3ff = sh.m.i32(0x3FF);
        let live_mask = sh.m.bin(b0, Bin::And, dyn_tid, m_3ff);

        let t1 = sh.m.bin(b0, Bin::Add, dead_align, shifted_down);
        let out = sh.m.bin(b0, Bin::Add, t1, live_mask);
        raw_store_scalar_i32(&mut sh, b0, uav, k0, out);
        sh.m.terminate(b0, Term::Ret);

        assert_eq!(count_bin_ops(&sh.m, Bin::And), 4);
        sh.m.optimise(opt::FOLD | opt::DEAD);
        assert_eq!(
            count_bin_ops(&sh.m, Bin::And),
            1,
            "3 dead/subsumed masks must be stripped while preserving the 1 live mask on dyn_tid"
        );
        validate_dxil(sh.finish());
    }

    #[test]
    fn c6_opt_zero_kill_switch_disables_all_compiler6_passes() {
        let mut sh = isolated_compute_shader(0);
        let b0 = sh.entry;
        let srv = sh.root_srv_handle(0);
        let uav = sh.root_uav_handle(1);
        let k0 = sh.m.i32(0);
        let k4 = sh.m.i32(4);
        let a = raw_load_scalar(&mut sh, b0, srv, k0, false);
        let b = raw_load_scalar(&mut sh, b0, srv, k4, false);
        let s = sh.m.bin(b0, Bin::Add, a, b);
        raw_store_scalar_i32(&mut sh, b0, uav, k0, s);
        sh.m.terminate(b0, Term::Ret);

        assert_eq!(with_c6_opt(0, crate::emit::c6_opt), 0);
        assert_eq!(with_c6_opt(C6_ALL, crate::emit::c6_opt), C6_ALL);
        sh.m.optimise(opt::FOLD | opt::DEAD);
        assert_eq!(
            count_op_calls(&sh.m, "dx.op.rawBufferLoad."),
            2,
            "PEGASUS_C6_OPT=0 must disable C6_LOAD4_COALESCE completely"
        );
        validate_dxil(sh.finish());
    }
}
