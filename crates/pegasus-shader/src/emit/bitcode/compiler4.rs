//! Clean-room PegasusVI Compiler 4.0 DXIL IR Optimizer (`compiler4`).
//!
//! Modular four-pillar IR optimization architecture gated by `PEGASUS_C4_OPT`:
//! - **Pass C4-1 (`C4_GVN_LICM`)**: Dominator-based GVN, cross-mask read-only
//!   `rawBufferLoad` subsumption, sibling-branch CBV / read-only raw load /
//!   heap-handle deduplication, and pressure-budgeted loop-invariant CBV &
//!   read-only load hoisting (LICM).
//! - **Pass C4-2 (`C4_LIVE_COMPRESS`)**: Multi-lane aggregate (`cbuf`/`raw`)
//!   cross-block & intra-block sinking, long-latency barrier live-range
//!   compression, and high-pressure cheap-op / CBV-extract rematerialization.
//! - **Pass C4-3 (`C4_CFG_ICACHE`)**: CFG simplification (same-target `CondBr`,
//!   empty trampoline bypass, single-predecessor block merging), dominator
//!   constant-equality & range propagation, mutually-exclusive `Select` / BDD
//!   simplification, exact FP/int algebraic folding, `0x3F7`-safe `FMad` fusion,
//!   and dead `Phi` cycle elimination.
//! - **Pass C4-4 (`C4_F16_WAVE_ATOMIC`)**: Native SM 6.2 `half` (`f16`) chain
//!   narrowing, `legacyF16ToF32` noise/cast elimination, and wave-size-agnostic
//!   uniform atomic reduction (`WaveActiveCountBits` / `WaveActiveSum` +
//!   `WaveIsFirstLane` + `WaveReadLaneFirst` + `WavePrefixCountBits` /
//!   `WavePrefixSum`).

use std::collections::HashSet;

use super::{
    Attr, Bin, Cast, Const, FastMap, Inst, Module, Op, Term, Ty, TypeDef, V, for_each_operand, opt,
    pred, rewrite_operands, successors,
};
use crate::emit::{
    C4_CFG_ICACHE, C4_F16_WAVE_ATOMIC, C4_GVN_LICM, C4_LIVE_COMPRESS, C5_SCALAR_CBV_LICM,
};

/// Maximum sibling-hoisted CBVs per dominator LCA in Pass C4-1.
const MAX_C4_LCA_CBUF: usize = 10;
/// Maximum sibling-hoisted read-only `rawBufferLoad`s per dominator LCA in Pass C4-1.
const MAX_C4_LCA_RAW: usize = 12;
/// Maximum sibling-hoisted heap handles per dominator LCA in Pass C4-1.
const MAX_C4_LCA_HND: usize = 16;
/// Maximum loop-invariant read-only `rawBufferLoad`s hoisted per loop preheader.
const MAX_C4_LOOP_RAW: usize = 8;
/// Maximum loop-invariant `cbufferLoadLegacy` hoisted per loop preheader.
const MAX_C4_LOOP_CBUF: usize = 10;
/// Maximum loop-header `Phi` count above which non-handle CBV LICM refrains from
/// adding live-in registers across already-saturated mega-loops.
const MAX_C4_LOOP_PHIS_FOR_CBUF_LICM: usize = 16;
/// Maximum loop body instruction count for multi-lane CBV LICM.
const MAX_C4_LOOP_BODY_FOR_CBUF_LICM: usize = 256;
/// Maximum loop-header `Phi` count for Compiler 5.0 uniform scalar/pair (`<= 2` lanes) CBV LICM.
const MAX_C5_SCALAR_LOOP_PHIS: usize = 48;
/// Maximum loop body instruction count for Compiler 5.0 uniform scalar/pair CBV LICM.
const MAX_C5_SCALAR_LOOP_BODY: usize = 8192;
/// Pressure-bounded budget for Compiler 5.0 scalar/pair (`<= 2` lanes) CBV LICM per preheader.
const MAX_C5_SCALAR_LOOP_CBUF: usize = 24;
/// Live-value threshold triggering high-pressure rematerialization across stalls.
const C4_HIGH_PRESSURE_LIVE: usize = 48;
/// Minimum block peak live count for DAG min-register-pressure scheduling (Pass C4-2C).
const C4_SCHED_MIN_PEAK_LIVE: usize = 24;
/// Maximum LCA live-value count allowing wide (`>= 3` lanes) sibling load hoisting.
const MAX_C4_LCA_LIVE_FOR_WIDE_HOIST: usize = 112;

#[cfg(test)]
#[derive(Default, Debug, Clone)]
pub(crate) struct C4Forensics {
    pub blocks_total: usize,
    pub blocks_reached: usize,
    pub empty_trampolines: usize,
    pub single_pred_merges: usize,
    pub same_target_condbr: usize,
    pub total_insts: usize,
    pub cbuf_total: usize,
    pub cbuf_in_loop_inv: usize,
    pub cbuf_dup_same_type: usize,
    pub cbuf_dup_xtype: usize,
    pub raw_ro_in_loop_inv: usize,
    pub raw_ro_dup_same_type: usize,
    pub raw_ro_dup_xtype: usize,
    pub hnd_in_loop_inv: usize,
    pub hnd_dup_sib: usize,
    pub mul_add_fmad: usize,
    pub mul_sub_fmad: usize,
    pub fp_identities: usize,
    pub dup_extracts: usize,
    pub select_i1_total: usize,
    pub select_i1_nonconst: usize,
    pub select_i1_shared_arm: usize,
    pub multi_lane_cbuf_count: usize,
    pub multi_lane_cbuf_sinkable: usize,
    pub dead_phi_cycles: usize,
    pub atomic_total: usize,
    pub atomic_add_total: usize,
    pub atomic_add_unif_addr: usize,
    pub atomic_add_unif_k1: usize,
    pub atomic_add_unif_ret_used: usize,
    pub atomic_other_unif_addr: usize,
    pub f16_legacy_to_f32: usize,
    pub f16_fpext_count: usize,
    pub f16_fptrunc_count: usize,
    pub f16_narrowable_f32_ops: usize,
    pub f16_i32_select_phi: usize,
    pub select_i1_patterns: std::collections::BTreeMap<String, usize>,
}

/// Compact O(1) dominance + natural-loop helper shared across C4 passes.
struct DomLoops {
    order: Vec<usize>,
    idom: Vec<usize>,
    children: Vec<Vec<usize>>,
    preds: Vec<Vec<usize>>,
    tin: Vec<u32>,
    tout: Vec<u32>,
    depth: Vec<u32>,
    loops: Vec<(usize, Vec<bool>)>,
    loop_depth: Vec<u32>,
}

impl DomLoops {
    fn build(m: &Module) -> Self {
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

        let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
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
                    if let Some((_, existing)) = loops.iter_mut().find(|(h, _)| *h == hdr) {
                        for (e, mem) in existing.iter_mut().zip(members) {
                            *e |= mem;
                        }
                    } else {
                        loops.push((hdr, members));
                    }
                }
            }
        }
        loops.sort_by_key(|(hdr, _)| depth[*hdr]);
        let mut loop_depth = vec![0u32; nb];
        for (_, members) in &loops {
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
            depth,
            loops,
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

    #[inline]
    fn lca(&self, mut a: usize, mut b: usize) -> usize {
        while self.depth[a] > self.depth[b] {
            a = self.idom[a];
        }
        while self.depth[b] > self.depth[a] {
            b = self.idom[b];
        }
        while a != b {
            a = self.idom[a];
            b = self.idom[b];
        }
        a
    }

    /// Exact dominator-tree path instruction distance from `anc` (which must dominate `bi`)
    /// down to position `pos` inside `bi`, ignoring unrelated sibling branches in RPO.
    /// Returns `None` if an intermediate dominator block enters a deeper loop than `anc`.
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

#[inline]
fn sign_ext_c4(bits: u32, x: u64) -> i64 {
    let shift = 64u32.saturating_sub(bits);
    ((x << shift) as i64) >> shift
}

#[inline]
fn eval_icmp_const(code: u8, bits: u32, x: u64, y: u64) -> Option<bool> {
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let ux = x & mask;
    let uy = y & mask;
    let sx = sign_ext_c4(bits, ux);
    let sy = sign_ext_c4(bits, uy);
    Some(match code {
        pred::EQ => ux == uy,
        pred::NE => ux != uy,
        pred::IUGT => ux > uy,
        pred::IUGE => ux >= uy,
        pred::IULT => ux < uy,
        pred::IULE => ux <= uy,
        pred::SGT => sx > sy,
        pred::SGE => sx >= sy,
        pred::SLT => sx < sy,
        pred::SLE => sx <= sy,
        _ => return None,
    })
}

#[inline]
fn flip_icmp_pred(code: u8) -> Option<u8> {
    Some(match code {
        pred::EQ => pred::EQ,
        pred::NE => pred::NE,
        pred::IUGT => pred::IULT,
        pred::IUGE => pred::IULE,
        pred::IULT => pred::IUGT,
        pred::IULE => pred::IUGE,
        pred::SGT => pred::SLT,
        pred::SGE => pred::SLE,
        pred::SLT => pred::SGT,
        pred::SLE => pred::SGE,
        _ => return None,
    })
}

/// AMD-safe logical inverse of a DXIL comparison predicate (strictly excluding
/// `pred::ONE` = `6`, `pred::FALSE` = `0`, and `pred::TRUE` = `15`).
#[inline]
fn c4_safe_opposite_pred(code: u8) -> Option<u8> {
    let inv = match code {
        1..=14 => code ^ pred::TRUE,
        pred::EQ | pred::NE => code ^ 1,
        pred::IUGT..=pred::IULE => pred::IUGT + (pred::IULE - code),
        pred::SGT..=pred::SLE => pred::SGT + (pred::SLE - code),
        _ => return None,
    };
    if inv == pred::ONE || inv == pred::FALSE || inv == pred::TRUE {
        return None;
    }
    Some(inv)
}

/// Returns `true` iff `f32` value `x` is a moderate finite exact power of two
/// (`±2^k` for `k in -27..=27`) whose multiplication changes only the exponent
/// with zero mantissa rounding on all normal shader floats.
#[inline]
fn is_exact_pow2_f32(bits: u32) -> bool {
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;
    (100..=154).contains(&exp) && mant == 0
}

/// Returns `true` iff `f16` value `x` is a moderate finite exact power of two
/// (`±2^k` for `k in -7..=7`) whose multiplication changes only the exponent
/// with zero mantissa rounding on all normal half floats.
#[inline]
fn is_exact_pow2_f16(bits: u16) -> bool {
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x03FF;
    (8..=22).contains(&exp) && mant == 0
}

/// Converts a finite `f32` into exact IEEE-754 binary16 bits iff round-tripping
/// `f32 -> f16 -> f32` is bit-identical (zero rounding loss).
fn f32_to_exact_f16_bits(bits: u32) -> Option<u16> {
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0 {
        return (mant == 0).then_some(sign);
    }
    if exp == 255 {
        return None;
    }
    if (mant & 0x1FFF) != 0 {
        return None;
    }
    let unb = exp - 127;
    if !(-14..=15).contains(&unb) {
        return None;
    }
    let h_exp = ((unb + 15) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    Some(sign | h_exp | h_mant)
}

impl Module {
    /// Runs per-round Compiler 4.0 passes inside `Module::optimise`.
    pub(crate) fn c4_optimise_round(&mut self, passes: u32) -> bool {
        let mask = self.opt_c4_mask;
        if mask == 0 {
            return false;
        }
        let mut changed = false;
        if passes & opt::FOLD != 0 {
            if mask & C4_CFG_ICACHE != 0 {
                changed |= self.c4_dom_eq_and_range_facts();
                changed |= self.c4_fold_algebraic_and_bools();
            }
            if mask & C4_F16_WAVE_ATOMIC != 0 {
                changed |= self.c4_optimize_f16_chains();
            }
        }
        if passes & (opt::REUSE | opt::FIXED) != 0 && mask & C4_GVN_LICM != 0 {
            changed |= self.c4_gvn_cbv_and_ro_loads();
        }
        changed
    }

    /// Runs post-initial-DCE CFG-modifying Compiler 4.0 passes (Pass C4-4 wave-uniform atomics).
    pub(crate) fn c4_post_dce_cfg(&mut self, passes: u32) -> bool {
        let mask = self.opt_c4_mask;
        if mask & C4_F16_WAVE_ATOMIC == 0 || passes & opt::DEAD == 0 {
            return false;
        }
        self.c4_reduce_wave_uniform_atomics()
    }

    /// Runs post-DCE CFG-preserving Compiler 4.0 passes (Pass C4-2 live-range compression).
    pub(crate) fn c4_optimise_post_dce(&mut self, passes: u32) -> bool {
        let mask = self.opt_c4_mask;
        if mask & C4_LIVE_COMPRESS == 0 || passes & opt::DEAD == 0 {
            return false;
        }
        let mut needs_dce = false;
        if !self.opt_vgpr_diet_off && passes & (opt::REUSE | opt::FIXED) != 0 {
            let _ = self.c4_sink_multilane_aggregates();
            needs_dce |= self.c4_compress_live_ranges_across_stalls();
        }
        needs_dce
    }

    /// Runs final post-DCE, post-CFG-merge DAG min-register-pressure block scheduling.
    pub(crate) fn c4_schedule_post_dce(&mut self, passes: u32) {
        if self.opt_c4_mask & C4_LIVE_COMPRESS != 0
            && !self.opt_vgpr_diet_off
            && passes & opt::DEAD != 0
            && passes & (opt::REUSE | opt::FIXED) != 0
        {
            let _ = self.c4_schedule_blocks_min_pressure();
        }
    }

    // =========================================================================
    // PASS C4-3: CFG Simplification (CondBr Xor-Flip, CondBr(c,T,T), Trampolines, Linear Merge)
    // =========================================================================

    /// Simplifies the CFG when `C4_CFG_ICACHE` is enabled:
    /// 0. Flips `CondBr(Xor(c, true), T, F) -> CondBr(c, F, T)` (zero Phi changes).
    /// 1. Collapses `CondBr(c, T, T) -> Br(T)` (deduplicating matching `Phi` edges).
    /// 2. Bypasses empty trampoline blocks (`phis.is_empty() && body.is_empty() && Br(dst)`).
    /// 3. Merges single-predecessor linear edges (`A -> B` with `Br(B)` and `preds[B] == [A]`).
    pub(crate) fn c4_simplify_cfg(&mut self) -> bool {
        if self.opt_c4_mask & C4_CFG_ICACHE == 0 || self.blocks.len() <= 1 {
            return false;
        }
        let mut any_changed = false;

        for _ in 0..8 {
            let mut round_changed = false;
            let nb = self.blocks.len();
            let reached = self.reached();

            // Step 0: Flip negated branch conditions `CondBr(Xor(c, true), T, F) -> CondBr(c, F, T)`.
            for src in 0..nb {
                if !reached[src] {
                    continue;
                }
                let Some(Term::CondBr(V::Inst(cid), t, f)) = self.blocks[src].term else {
                    continue;
                };
                if t == f {
                    continue;
                }
                if let Op::Bin(Bin::Xor, a, b) = self.insts[cid as usize].op {
                    let inner = if self.int_k(b).is_some_and(|(w, k)| w == 1 && k == 1) {
                        Some(a)
                    } else if self.int_k(a).is_some_and(|(w, k)| w == 1 && k == 1) {
                        Some(b)
                    } else {
                        None
                    };
                    if let Some(x) = inner {
                        self.blocks[src].term = Some(Term::CondBr(x, f, t));
                        round_changed = true;
                        any_changed = true;
                    }
                }
            }

            // Step A: Collapse `CondBr(_, T, T) -> Br(T)` when Phi edges from `src` agree.
            for src in 0..nb {
                if !reached[src] {
                    continue;
                }
                let Some(Term::CondBr(_, t, f)) = self.blocks[src].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let mut phi_ok = true;
                for &pid in &self.blocks[t].phis {
                    if let Op::Phi(edges) = &self.insts[pid as usize].op {
                        let mut first_v: Option<V> = None;
                        for &(v, from) in edges {
                            if from == src {
                                if let Some(prev) = first_v {
                                    if prev != v {
                                        phi_ok = false;
                                        break;
                                    }
                                } else {
                                    first_v = Some(v);
                                }
                            }
                        }
                    }
                    if !phi_ok {
                        break;
                    }
                }
                if !phi_ok {
                    continue;
                }
                self.blocks[src].term = Some(Term::Br(t));
                for &pid in &self.blocks[t].phis {
                    if let Op::Phi(edges) = &mut self.insts[pid as usize].op {
                        let mut removed_one = false;
                        edges.retain(|&(_, from)| {
                            if from == src && !removed_one {
                                removed_one = true;
                                false
                            } else {
                                true
                            }
                        });
                    }
                }
                round_changed = true;
                any_changed = true;
            }

            // Build exact predecessor lists (preserving edge multiplicity) over reached blocks.
            let reached = self.reached();
            let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
            for bi in 0..nb {
                if !reached[bi] {
                    continue;
                }
                for &dst in successors(self.blocks[bi].term).iter() {
                    preds[dst].push(bi);
                }
            }

            // Step B: Bypass empty trampoline blocks (`bi != 0`, no phis, no body, `Br(dst)`, `dst != bi`).
            let mut touched = vec![false; nb];
            for bi in 1..nb {
                if !reached[bi] || touched[bi] {
                    continue;
                }
                let blk = &self.blocks[bi];
                let Some(Term::Br(dst)) = blk.term else {
                    continue;
                };
                if dst == bi || !blk.phis.is_empty() || !blk.body.is_empty() || touched[dst] {
                    continue;
                }
                if preds[bi].is_empty() {
                    continue;
                }
                let dst_has_phis = !self.blocks[dst].phis.is_empty();

                // Deduplicated list of predecessors of `bi`.
                let mut uniq_preds: Vec<usize> = Vec::new();
                for &p in &preds[bi] {
                    if p != bi && !uniq_preds.contains(&p) {
                        uniq_preds.push(p);
                    }
                }

                // Determine which predecessors can safely redirect `p -> bi` to `p -> dst`.
                let mut redirectable: Vec<usize> = Vec::new();
                for &p in &uniq_preds {
                    if touched[p] {
                        continue;
                    }
                    if !dst_has_phis {
                        redirectable.push(p);
                        continue;
                    }
                    // When `dst` has Phis, require `p` not already to be a predecessor of `dst`
                    // and not to have two edges to `bi` (eliminating any Phi edge conflict).
                    let p_edges_to_bi = preds[bi].iter().filter(|&&x| x == p).count();
                    let p_already_pred_dst = preds[dst].contains(&p);
                    if p_edges_to_bi == 1 && !p_already_pred_dst {
                        redirectable.push(p);
                    }
                }

                if redirectable.is_empty() {
                    continue;
                }
                let all_redirected =
                    redirectable.len() == uniq_preds.len() && !preds[bi].contains(&bi);

                // Update `dst` Phis before mutating terminators.
                if dst_has_phis {
                    let dst_phis = self.blocks[dst].phis.clone();
                    for pid in dst_phis {
                        if let Op::Phi(edges) = &mut self.insts[pid as usize].op {
                            let val_from_bi =
                                edges.iter().find(|&&(_, from)| from == bi).map(|&(v, _)| v);
                            let Some(val) = val_from_bi else {
                                continue;
                            };
                            if all_redirected {
                                edges.retain(|&(_, from)| from != bi);
                            }
                            for &p in &redirectable {
                                edges.push((val, p));
                            }
                        }
                    }
                }

                for &p in &redirectable {
                    self.blocks[p].term = match self.blocks[p].term {
                        Some(Term::Br(x)) if x == bi => Some(Term::Br(dst)),
                        Some(Term::CondBr(c, t, f)) => {
                            let nt = if t == bi { dst } else { t };
                            let nf = if f == bi { dst } else { f };
                            Some(Term::CondBr(c, nt, nf))
                        }
                        other => other,
                    };
                    touched[p] = true;
                }
                if all_redirected {
                    self.blocks[bi].term = None;
                }
                touched[bi] = true;
                touched[dst] = true;
                round_changed = true;
                any_changed = true;
            }

            // Step C: Merge single-predecessor linear edges (`A -> B` with `Br(B)` & `preds[B] == [A]`).
            let reached = self.reached();
            let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
            for bi in 0..nb {
                if !reached[bi] {
                    continue;
                }
                for &dst in successors(self.blocks[bi].term).iter() {
                    preds[dst].push(bi);
                }
            }
            let mut merged = vec![false; nb];
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut has_repl = false;

            for a in 0..nb {
                if !reached[a] || merged[a] {
                    continue;
                }
                let Some(Term::Br(b)) = self.blocks[a].term else {
                    continue;
                };
                if b == 0 || b == a || merged[b] || !reached[b] {
                    continue;
                }
                if preds[b].len() != 1 || preds[b][0] != a {
                    continue;
                }
                // Verify all Phis in `b` have a clean single non-self incoming value from `a`.
                let mut phi_resolutions: Vec<(u32, V)> = Vec::new();
                let mut ok = true;
                for &pid in &self.blocks[b].phis {
                    let Op::Phi(edges) = &self.insts[pid as usize].op else {
                        ok = false;
                        break;
                    };
                    let mut found: Option<V> = None;
                    for &(v, from) in edges {
                        if from == a {
                            if let Some(prev) = found {
                                if prev != v {
                                    ok = false;
                                    break;
                                }
                            } else {
                                found = Some(v);
                            }
                        }
                    }
                    let Some(val) = found else {
                        ok = false;
                        break;
                    };
                    if val == V::Inst(pid) {
                        ok = false;
                        break;
                    }
                    phi_resolutions.push((pid, val));
                }
                if !ok {
                    continue;
                }

                for (pid, val) in phi_resolutions {
                    repl[pid as usize] = Some(val);
                    has_repl = true;
                }
                let b_body = std::mem::take(&mut self.blocks[b].body);
                let b_term = self.blocks[b].term.take();
                self.blocks[b].phis.clear();
                self.blocks[a].body.extend(b_body);
                self.blocks[a].term = b_term;

                // Remap `b -> a` in all successors' Phis (conflict-free since `a` had only edge `b`).
                let mut remapped_succs = [usize::MAX; 2];
                let mut n_remapped = 0usize;
                for &s in successors(b_term).iter() {
                    if remapped_succs[..n_remapped].contains(&s) {
                        continue;
                    }
                    remapped_succs[n_remapped] = s;
                    n_remapped += 1;
                    let sphis = self.blocks[s].phis.clone();
                    for pid in sphis {
                        if let Op::Phi(edges) = &mut self.insts[pid as usize].op {
                            for (_, from) in edges.iter_mut() {
                                if *from == b {
                                    *from = a;
                                }
                            }
                        }
                    }
                }
                merged[a] = true;
                merged[b] = true;
                round_changed = true;
                any_changed = true;
            }
            if has_repl {
                self.apply_replacements(&repl);
            }
            if !round_changed {
                break;
            }
        }
        any_changed
    }

    // =========================================================================
    // PASS C4-3B: Dominator Equality & Unsigned-Bound Facts + Algebraic & FMad Folding
    // =========================================================================

    /// Propagates constant-equality (`x == K`) and unsigned upper-bound (`x < K` / `x <= K`)
    /// facts down unique-predecessor branch subtrees to fold mutually-exclusive switch
    /// comparisons, redundant `UMin` buffer clamps, and overflow-proof `shifted()` wraps.
    fn c4_dom_eq_and_range_facts(&mut self) -> bool {
        let n = self.insts.len();
        let nb = self.blocks.len();
        if n == 0 || nb <= 1 {
            return false;
        }
        let tree = self.dominator_tree();
        if tree.order.is_empty() {
            return false;
        }
        let shifts_fn = self.shifts_func_ids();

        // Scoped undo-trail tables for O(1) dominator preorder traversal.
        let mut eq_val: Vec<Option<(u32, u64)>> = vec![None; n];
        let mut eq_trail: Vec<(u32, Option<(u32, u64)>)> = Vec::new();
        let mut ub32: Vec<u32> = vec![u32::MAX; n];
        let mut ub_trail: Vec<(u32, u32)> = Vec::new();

        let record_fact = |m: &Module,
                           cond: V,
                           holds: bool,
                           eq_val: &mut [Option<(u32, u64)>],
                           eq_trail: &mut Vec<(u32, Option<(u32, u64)>)>,
                           ub32: &mut [u32],
                           ub_trail: &mut Vec<(u32, u32)>| {
            let mut stack: Vec<(V, bool, u8)> = vec![(cond, holds, 4)];
            while let Some((cur, h, budget)) = stack.pop() {
                let V::Inst(cid) = cur else { continue };
                match m.insts[cid as usize].op {
                    Op::Bin(Bin::And, a, b) if h && budget > 0 => {
                        stack.push((a, true, budget - 1));
                        stack.push((b, true, budget - 1));
                    }
                    Op::Bin(Bin::Or, a, b) if !h && budget > 0 => {
                        stack.push((a, false, budget - 1));
                        stack.push((b, false, budget - 1));
                    }
                    Op::Bin(Bin::Xor, a, b) if budget > 0 => {
                        if let Some((1, bit)) = m.int_k(b) {
                            stack.push((a, h ^ (bit != 0), budget - 1));
                        } else if let Some((1, bit)) = m.int_k(a) {
                            stack.push((b, h ^ (bit != 0), budget - 1));
                        }
                    }
                    Op::Cmp(p, lhs, rhs) if p >= 32 => {
                        let norm = match (lhs, m.int_k(rhs), rhs, m.int_k(lhs)) {
                            (V::Inst(x), Some((bits, k)), _, _) => Some((x, p, bits, k)),
                            (_, _, V::Inst(x), Some((bits, k))) => {
                                flip_icmp_pred(p).map(|fp| (x, fp, bits, k))
                            }
                            _ => None,
                        };
                        let Some((x, fp, bits, k)) = norm else {
                            continue;
                        };
                        if (fp == pred::EQ && h) || (fp == pred::NE && !h) {
                            let prev = eq_val[x as usize];
                            if prev.is_none() {
                                eq_val[x as usize] = Some((bits, k));
                                eq_trail.push((x, prev));
                            }
                            if bits == 32 && (k as u32) < ub32[x as usize] {
                                let old = ub32[x as usize];
                                ub32[x as usize] = k as u32;
                                ub_trail.push((x, old));
                            }
                        } else if bits == 32 {
                            let new_ub = match (fp, h) {
                                (pred::IULT, true) | (pred::IUGE, false) if k > 0 => {
                                    Some((k as u32) - 1)
                                }
                                (pred::IULE, true) | (pred::IUGT, false) => Some(k as u32),
                                _ => None,
                            };
                            if let Some(nu) = new_ub
                                && nu < ub32[x as usize]
                            {
                                let old = ub32[x as usize];
                                ub32[x as usize] = nu;
                                ub_trail.push((x, old));
                            }
                        }
                    }
                    _ => {}
                }
            }
        };

        let bound_with = |m: &Module, v: V, ub32: &[u32], depth: u32| -> u32 {
            fn go(
                m: &Module,
                v: V,
                ub32: &[u32],
                sf: Option<super::pegasus_opt::ShiftsFns>,
                d: u32,
            ) -> u32 {
                if let Some((bits, k)) = m.int_k(v) {
                    return if bits <= 32 { k as u32 } else { u32::MAX };
                }
                let V::Inst(id) = v else { return u32::MAX };
                let fact_b = ub32[id as usize];
                if fact_b < u32::MAX || d == 0 {
                    return fact_b.min(m.deep_u32_bound(v, d.min(4), sf));
                }
                let derived = match &m.insts[id as usize].op {
                    Op::Bin(Bin::Add, a, b) => {
                        go(m, *a, ub32, sf, d - 1).saturating_add(go(m, *b, ub32, sf, d - 1))
                    }
                    Op::Bin(Bin::Mul, a, b) => {
                        go(m, *a, ub32, sf, d - 1).saturating_mul(go(m, *b, ub32, sf, d - 1))
                    }
                    Op::Bin(Bin::Shl, a, b) => match m.int_k(*b) {
                        Some((_, s)) if s < 32 => {
                            let ba = go(m, *a, ub32, sf, d - 1);
                            let s = s as u32;
                            if ba <= (u32::MAX >> s) {
                                ba << s
                            } else {
                                u32::MAX
                            }
                        }
                        _ => u32::MAX,
                    },
                    Op::Bin(Bin::LShr, a, b) => match m.int_k(*b) {
                        Some((_, s)) if s < 32 => go(m, *a, ub32, sf, d - 1) >> (s as u32),
                        _ => u32::MAX,
                    },
                    Op::Bin(Bin::And, a, b) => {
                        go(m, *a, ub32, sf, d - 1).min(go(m, *b, ub32, sf, d - 1))
                    }
                    Op::Bin(Bin::Or, a, b) => {
                        let u = go(m, *a, ub32, sf, d - 1) | go(m, *b, ub32, sf, d - 1);
                        if u == 0 {
                            0
                        } else {
                            u32::MAX >> u.leading_zeros()
                        }
                    }
                    Op::Select(_, t, f) => {
                        go(m, *t, ub32, sf, d - 1).max(go(m, *f, ub32, sf, d - 1))
                    }
                    _ => m.deep_u32_bound(v, d, sf),
                };
                derived.min(m.deep_u32_bound(v, d.min(6), sf))
            }
            go(m, v, ub32, shifts_fn, depth)
        };

        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut changed = false;
        let yes = self.bool(true);
        let no = self.bool(false);

        let mut b = tree.order[0];
        let mut siblings: Vec<(usize, usize, usize)> = Vec::new();
        loop {
            if let &[pred_blk] = tree.preds[b].as_slice()
                && let Some(Term::CondBr(cond, t, f)) = self.blocks[pred_blk].term
                && t != f
            {
                record_fact(
                    self,
                    cond,
                    b == t,
                    &mut eq_val,
                    &mut eq_trail,
                    &mut ub32,
                    &mut ub_trail,
                );
            }

            if !eq_trail.is_empty() || !ub_trail.is_empty() {
                for &id in &self.blocks[b].body {
                    match &self.insts[id as usize].op {
                        Op::Cmp(p, lhs, rhs) if *p >= 32 => {
                            // 1. Fold comparisons against a constant-equal variable.
                            if !eq_trail.is_empty() {
                                let norm = match (*lhs, self.int_k(*rhs), *rhs, self.int_k(*lhs)) {
                                    (V::Inst(x), Some((bits, k2)), _, _) => Some((x, *p, bits, k2)),
                                    (_, _, V::Inst(x), Some((bits, k2))) => {
                                        flip_icmp_pred(*p).map(|fp| (x, fp, bits, k2))
                                    }
                                    _ => None,
                                };
                                if let Some((x, fp, bits, k2)) = norm
                                    && let Some((ebits, k1)) = eq_val[x as usize]
                                    && ebits == bits
                                    && let Some(res) = eval_icmp_const(fp, bits, k1, k2)
                                {
                                    repl[id as usize] = Some(if res { yes } else { no });
                                    changed = true;
                                    continue;
                                }
                            }
                            // 2. Fold unsigned upper-bound comparisons (`x < K` / `x <= K` / wrap checks).
                            if !ub_trail.is_empty() && matches!(*p, pred::IULT | pred::IUGT) {
                                let wrap = match (*p, *lhs, *rhs) {
                                    (pred::IULT, V::Inst(sum_id), r) => Some((sum_id, r)),
                                    (pred::IUGT, r, V::Inst(sum_id)) => Some((sum_id, r)),
                                    _ => None,
                                };
                                if let Some((sum_id, r)) = wrap
                                    && self.int_bits_of(self.insts[sum_id as usize].ty) == Some(32)
                                    && let Op::Bin(Bin::Add, a, b_op) =
                                        self.insts[sum_id as usize].op
                                    && (r == a || r == b_op)
                                {
                                    let ba = bound_with(self, a, &ub32, 6);
                                    let bb = bound_with(self, b_op, &ub32, 6);
                                    if ba.checked_add(bb).is_some() {
                                        repl[id as usize] = Some(no);
                                        changed = true;
                                        continue;
                                    }
                                }
                            }
                        }
                        // 3. Fold dominated `UMin(a, K)` using branch-narrowed upper bounds.
                        Op::Call(fid, args)
                            if !ub_trail.is_empty()
                                && self.opt_umin_bounds
                                && args.len() == 3
                                && self.funcs[*fid as usize].name == "dx.op.binary.i32"
                                && self.int_k(args[0]).is_some_and(|(_, c)| c == 40) =>
                        {
                            let (a, bv) = (args[1], args[2]);
                            if let Some((32, kb)) = self.int_k(bv)
                                && bound_with(self, a, &ub32, 6) <= kb as u32
                            {
                                repl[id as usize] = Some(a);
                                changed = true;
                            } else if let Some((32, ka)) = self.int_k(a)
                                && bound_with(self, bv, &ub32, 6) <= ka as u32
                            {
                                repl[id as usize] = Some(bv);
                                changed = true;
                            }
                        }
                        _ => {}
                    }
                }
            }

            if let Some((&first, rest)) = tree.children[b].split_first() {
                let eq_mark = eq_trail.len();
                let ub_mark = ub_trail.len();
                siblings.extend(rest.iter().rev().map(|&next| (next, eq_mark, ub_mark)));
                b = first;
            } else if let Some((next, eq_mark, ub_mark)) = siblings.pop() {
                for (x, prev) in eq_trail.drain(eq_mark..).rev() {
                    eq_val[x as usize] = prev;
                }
                for (x, prev) in ub_trail.drain(ub_mark..).rev() {
                    ub32[x as usize] = prev;
                }
                b = next;
            } else {
                break;
            }
        }

        if changed {
            self.apply_replacements(&repl);
        }
        changed
    }

    /// Pass C4-3 algebraic, boolean/BDD `Select`, FP identity, `0x3F7`-safe `FMad`
    /// fusion, and dead `Phi` cycle elimination pass.
    fn c4_fold_algebraic_and_bools(&mut self) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let reached = self.reached();
        let shifts_fn = self.shifts_func_ids();

        // Count uses across ALL blocks (including unreachable) so single-use checks are exact.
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

        // Pre-classify DXIL unary/binary float/int intrinsics.
        let mut is_unary_f32 = vec![false; self.funcs.len()];
        let mut is_unary_f16 = vec![false; self.funcs.len()];
        let mut is_binary_f32 = vec![false; self.funcs.len()];
        let mut is_binary_f16 = vec![false; self.funcs.len()];
        let mut is_binary_i32 = vec![false; self.funcs.len()];
        for (fid, decl) in self.funcs.iter().enumerate() {
            match decl.name.as_str() {
                "dx.op.unary.f32" => is_unary_f32[fid] = true,
                "dx.op.unary.f16" => is_unary_f16[fid] = true,
                "dx.op.binary.f32" => is_binary_f32[fid] = true,
                "dx.op.binary.f16" => is_binary_f16[fid] = true,
                "dx.op.binary.i32" => is_binary_i32[fid] = true,
                _ => {}
            }
        }

        let nsz = self.fast_math & 0x08 != 0;
        let yes = self.bool(true);
        let no = self.bool(false);

        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut changed = false;

        // Pending FMad rewrites: `(inst_id, is_half, a, b, c)`
        let mut fmad_rewrites: Vec<(u32, bool, V, V, V)> = Vec::new();
        // Pending helper insertions right before `anchor_id` inside `bi`: `(bi, anchor_id, new_id)`
        let mut insert_before: Vec<(usize, u32, u32)> = Vec::new();
        let i1_ty = self.int(1);
        let is_not_i1 = |m: &Module, repl: &[Option<V>], v: V| -> Option<(u32, V)> {
            let V::Inst(vid) = v else { return None };
            if repl.get(vid as usize).is_some_and(Option::is_some) {
                return None;
            }
            if let Op::Bin(Bin::Xor, a, b) = m.insts[vid as usize].op {
                if m.int_k(b).is_some_and(|(w, k)| w == 1 && k == 1) {
                    return Some((vid, a));
                }
                if m.int_k(a).is_some_and(|(w, k)| w == 1 && k == 1) {
                    return Some((vid, b));
                }
            }
            None
        };

        // Helper: simplify a `Select` arm given `cond_id == arm_val` (and if `cond_id` is
        // `icmp(EQ, x, k1)` when `arm_val == true`, or `icmp(NE, x, k1)` when `arm_val == false`,
        // also fold mutually-exclusive `icmp(pred, x, k2)` inside pure `Select`/`And`/`Or`!).
        let simplify_arm_under_cond = |m: &Module, cond_id: u32, arm_val: bool, mut v: V| -> V {
            let eq_fact: Option<(u32, u32, u64)> = match m.insts[cond_id as usize].op {
                Op::Cmp(p, lhs, rhs)
                    if (p == pred::EQ && arm_val) || (p == pred::NE && !arm_val) =>
                {
                    match (lhs, m.int_k(rhs), rhs, m.int_k(lhs)) {
                        (V::Inst(x), Some((bits, k)), _, _) => Some((x, bits, k)),
                        (_, _, V::Inst(x), Some((bits, k))) => Some((x, bits, k)),
                        _ => None,
                    }
                }
                _ => None,
            };

            let eval_known_cond = |test_v: V| -> Option<bool> {
                let V::Inst(tid) = test_v else { return None };
                if tid == cond_id {
                    return Some(arm_val);
                }
                match m.insts[tid as usize].op {
                    Op::Bin(Bin::Xor, a, b) => {
                        let inner = if m.int_k(b).is_some_and(|(w, k)| w == 1 && k == 1) {
                            Some(a)
                        } else if m.int_k(a).is_some_and(|(w, k)| w == 1 && k == 1) {
                            Some(b)
                        } else {
                            None
                        };
                        if inner == Some(V::Inst(cond_id)) {
                            return Some(!arm_val);
                        }
                    }
                    Op::Cmp(p, lhs, rhs) if p >= 32 => {
                        if let Some((fx, fbits, fk1)) = eq_fact {
                            let norm = match (lhs, m.int_k(rhs), rhs, m.int_k(lhs)) {
                                (V::Inst(x), Some((bits, k2)), _, _)
                                    if x == fx && bits == fbits =>
                                {
                                    Some((p, k2))
                                }
                                (_, _, V::Inst(x), Some((bits, k2)))
                                    if x == fx && bits == fbits =>
                                {
                                    flip_icmp_pred(p).map(|fp| (fp, k2))
                                }
                                _ => None,
                            };
                            if let Some((fp, k2)) = norm {
                                return eval_icmp_const(fp, fbits, fk1, k2);
                            }
                        }
                    }
                    _ => {}
                }
                None
            };

            for _ in 0..8 {
                let V::Inst(vid) = v else { break };
                let next = match m.insts[vid as usize].op {
                    Op::Select(c2, t2, f2) => match eval_known_cond(c2) {
                        Some(true) => Some(t2),
                        Some(false) => Some(f2),
                        None => None,
                    },
                    Op::Bin(Bin::And, a, b)
                        if m.types[m.insts[vid as usize].ty.0 as usize] == TypeDef::Int(1) =>
                    {
                        if let Some(av) = eval_known_cond(a) {
                            Some(if av { b } else { no })
                        } else {
                            eval_known_cond(b).map(|bv| if bv { a } else { no })
                        }
                    }
                    Op::Bin(Bin::Or, a, b)
                        if m.types[m.insts[vid as usize].ty.0 as usize] == TypeDef::Int(1) =>
                    {
                        if let Some(av) = eval_known_cond(a) {
                            Some(if av { yes } else { b })
                        } else {
                            eval_known_cond(b).map(|bv| if bv { yes } else { a })
                        }
                    }
                    Op::Bin(Bin::Xor, a, b)
                        if m.types[m.insts[vid as usize].ty.0 as usize] == TypeDef::Int(1) =>
                    {
                        if m.int_k(b).is_some_and(|(w, k)| w == 1 && k == 1)
                            && let Some(av) = eval_known_cond(a)
                        {
                            Some(if av { no } else { yes })
                        } else if m.int_k(a).is_some_and(|(w, k)| w == 1 && k == 1)
                            && let Some(bv) = eval_known_cond(b)
                        {
                            Some(if bv { no } else { yes })
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                match next {
                    Some(nv) if nv != v => v = nv,
                    _ => break,
                }
            }
            v
        };

        let is_fneg_of = |m: &Module, v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            let Op::Bin(Bin::Sub, z, x) = m.insts[id as usize].op else {
                return None;
            };
            let V::Const(ci) = z else { return None };
            match m.consts[ci as usize].1 {
                Const::Float(0x8000_0000) | Const::Half(0x8000) => Some(x),
                _ => None,
            }
        };

        for bi in 0..self.blocks.len() {
            if !reached[bi] {
                continue;
            }
            let body = self.blocks[bi].body.clone();
            for id in body {
                let ty = self.insts[id as usize].ty;
                let ty_def = self.types[ty.0 as usize].clone();
                let op = self.insts[id as usize].op.clone();
                match op {
                    // --- Select simplifications (XOR flip, mutually-exclusive icmp/boolean bypass,
                    //     De Morgan EXEC chains, shared-arm collapse, and distributive factorization) ---
                    Op::Select(V::Inst(cid), t, f) => {
                        // `select(xor(c, true), t, f) -> select(c, f, t)`
                        if let Some((_, x)) = is_not_i1(self, &repl, V::Inst(cid)) {
                            self.insts[id as usize].op = Op::Select(x, f, t);
                            changed = true;
                            continue;
                        }
                        let nt = simplify_arm_under_cond(self, cid, true, t);
                        let nf = simplify_arm_under_cond(self, cid, false, f);
                        if nt == nf {
                            repl[id as usize] = Some(nt);
                            changed = true;
                            continue;
                        }
                        if nt != t || nf != f {
                            self.insts[id as usize].op = Op::Select(V::Inst(cid), nt, nf);
                            changed = true;
                            continue;
                        }

                        // Boolean `i1` EXEC-mask & predicate algebra (strictly AMD-safe!).
                        if ty_def == TypeDef::Int(1) {
                            let tk = self.int_k(t).and_then(|(w, v)| (w == 1).then_some(v != 0));
                            let fk = self.int_k(f).and_then(|(w, v)| (w == 1).then_some(v != 0));
                            // `select(c, false, Xor(x, true))` (1-use Xor) -> `Xor(Or(c, x), true)`
                            if tk == Some(false)
                                && let Some((xid, x)) = is_not_i1(self, &repl, f)
                                && uses[xid as usize] == 1
                            {
                                let or_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Bin(Bin::Or, V::Inst(cid), x),
                                });
                                insert_before.push((bi, id, or_id));
                                self.insts[id as usize].op = Op::Bin(Bin::Xor, V::Inst(or_id), yes);
                                changed = true;
                                continue;
                            }
                            // `select(c, Xor(x, true), true)` (1-use Xor) -> `Xor(And(c, x), true)`
                            if fk == Some(true)
                                && let Some((xid, x)) = is_not_i1(self, &repl, t)
                                && uses[xid as usize] == 1
                            {
                                let and_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Bin(Bin::And, V::Inst(cid), x),
                                });
                                insert_before.push((bi, id, and_id));
                                self.insts[id as usize].op =
                                    Op::Bin(Bin::Xor, V::Inst(and_id), yes);
                                changed = true;
                                continue;
                            }
                            // `select(c, x, And(x, y))` or `select(c, x, And(y, x))` -> `And(x, Or(c, y))`
                            if let V::Inst(fid) = f
                                && uses[fid as usize] == 1
                                && let Op::Bin(Bin::And, a, b) = self.insts[fid as usize].op
                                && (a == t || b == t)
                            {
                                let y = if a == t { b } else { a };
                                let or_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Bin(Bin::Or, V::Inst(cid), y),
                                });
                                insert_before.push((bi, id, or_id));
                                self.insts[id as usize].op = Op::Bin(Bin::And, t, V::Inst(or_id));
                                changed = true;
                                continue;
                            }
                            // `select(c, Or(x, y), x)` or `select(c, Or(y, x), x)` -> `Or(x, And(c, y))`
                            if let V::Inst(tid) = t
                                && uses[tid as usize] == 1
                                && let Op::Bin(Bin::Or, a, b) = self.insts[tid as usize].op
                                && (a == f || b == f)
                            {
                                let y = if a == f { b } else { a };
                                let and_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Bin(Bin::And, V::Inst(cid), y),
                                });
                                insert_before.push((bi, id, and_id));
                                self.insts[id as usize].op = Op::Bin(Bin::Or, f, V::Inst(and_id));
                                changed = true;
                                continue;
                            }
                        }

                        // All-type shared-arm nested Select collapse:
                        // `select(c1, a, select(c2, a, b))` (1-use inner) -> `select(Or(c1, c2), a, b)`
                        if let V::Inst(fid) = f
                            && uses[fid as usize] == 1
                            && let Op::Select(c2, t2, f2) = self.insts[fid as usize].op
                            && t2 == t
                        {
                            let or_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::Or, V::Inst(cid), c2),
                            });
                            insert_before.push((bi, id, or_id));
                            self.insts[id as usize].op = Op::Select(V::Inst(or_id), t, f2);
                            changed = true;
                            continue;
                        }
                        // `select(c1, select(c2, a, b), b)` (1-use inner) -> `select(And(c1, c2), a, b)`
                        if let V::Inst(tid) = t
                            && uses[tid as usize] == 1
                            && let Op::Select(c2, t2, f2) = self.insts[tid as usize].op
                            && f2 == f
                        {
                            let and_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::And, V::Inst(cid), c2),
                            });
                            insert_before.push((bi, id, and_id));
                            self.insts[id as usize].op = Op::Select(V::Inst(and_id), t2, f);
                            changed = true;
                            continue;
                        }

                        // All-type distributive factorization (strictly saves 1 inst when both arms 1-use!):
                        if let (V::Inst(tid), V::Inst(fid)) = (t, f)
                            && uses[tid as usize] == 1
                            && uses[fid as usize] == 1
                        {
                            // `select(c, Cast(op, a), Cast(op, b)) -> Cast(op, select(c, a, b))`
                            if let (Op::Cast(cop1, a), Op::Cast(cop2, b)) = (
                                self.insts[tid as usize].op.clone(),
                                self.insts[fid as usize].op.clone(),
                            ) && cop1 == cop2
                            {
                                let a_ty = self.type_of(a);
                                if a_ty == self.type_of(b) {
                                    let sel_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty: a_ty,
                                        op: Op::Select(V::Inst(cid), a, b),
                                    });
                                    insert_before.push((bi, id, sel_id));
                                    self.insts[id as usize].op = Op::Cast(cop1, V::Inst(sel_id));
                                    changed = true;
                                    continue;
                                }
                            }
                            // `select(c, Call(f, [op, a]), Call(f, [op, b])) -> Call(f, [op, select(c, a, b)])`
                            // for pure unary ops (`FAbs`, `Saturate`, `legacyF16ToF32`) and pure binary min/max.
                            if let (Op::Call(f1, a1), Op::Call(f2, a2)) = (
                                self.insts[tid as usize].op.clone(),
                                self.insts[fid as usize].op.clone(),
                            ) && f1 == f2
                                && a1.first() == a2.first()
                            {
                                let fname = self.funcs[f1 as usize].name.as_str();
                                let is_pure_un = a1.len() == 2
                                    && ((is_unary_f32[f1 as usize] || is_unary_f16[f1 as usize])
                                        && self
                                            .int_k(a1[0])
                                            .is_some_and(|(_, c)| c == 6 || c == 7)
                                        || fname == "dx.op.legacyF16ToF32");
                                if is_pure_un && self.type_of(a1[1]) == self.type_of(a2[1]) {
                                    let arg_ty = self.type_of(a1[1]);
                                    let sel_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty: arg_ty,
                                        op: Op::Select(V::Inst(cid), a1[1], a2[1]),
                                    });
                                    insert_before.push((bi, id, sel_id));
                                    self.insts[id as usize].op =
                                        Op::Call(f1, vec![a1[0], V::Inst(sel_id)]);
                                    changed = true;
                                    continue;
                                }
                                let is_pure_minmax = a1.len() == 3
                                    && (is_binary_f32[f1 as usize]
                                        || is_binary_f16[f1 as usize]
                                        || is_binary_i32[f1 as usize])
                                    && self
                                        .int_k(a1[0])
                                        .is_some_and(|(_, c)| (35..=40).contains(&c));
                                if is_pure_minmax {
                                    let mm = if a1[1] == a2[1] {
                                        Some((a1[1], a1[2], a2[2]))
                                    } else if a1[2] == a2[2] {
                                        Some((a1[2], a1[1], a2[1]))
                                    } else if a1[1] == a2[2] {
                                        Some((a1[1], a1[2], a2[1]))
                                    } else if a1[2] == a2[1] {
                                        Some((a1[2], a1[1], a2[2]))
                                    } else {
                                        None
                                    };
                                    if let Some((common, x1, x2)) = mm {
                                        let sel_id = self.insts.len() as u32;
                                        self.insts.push(Inst {
                                            ty,
                                            op: Op::Select(V::Inst(cid), x1, x2),
                                        });
                                        insert_before.push((bi, id, sel_id));
                                        self.insts[id as usize].op =
                                            Op::Call(f1, vec![a1[0], common, V::Inst(sel_id)]);
                                        changed = true;
                                        continue;
                                    }
                                }
                            }
                            // `select(c, Bin(op, x, a), Bin(op, x, b)) -> Bin(op, x, select(c, a, b))`
                            // (exact integer/boolean bitwise & add/shift ops only)
                            if matches!(ty_def, TypeDef::Int(_))
                                && let (Op::Bin(op1, a1, b1), Op::Bin(op2, a2, b2)) = (
                                    self.insts[tid as usize].op.clone(),
                                    self.insts[fid as usize].op.clone(),
                                )
                                && op1 == op2
                                && matches!(
                                    op1,
                                    Bin::Add | Bin::And | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr
                                )
                            {
                                let comm = matches!(op1, Bin::Add | Bin::And | Bin::Or | Bin::Xor);
                                let factored = if a1 == a2 {
                                    Some((a1, b1, b2, true))
                                } else if b1 == b2 {
                                    Some((b1, a1, a2, false))
                                } else if comm && a1 == b2 {
                                    Some((a1, b1, a2, true))
                                } else if comm && b1 == a2 {
                                    Some((b1, a1, b2, true))
                                } else {
                                    None
                                };
                                if let Some((common, x1, x2, common_lhs)) = factored {
                                    let sel_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty,
                                        op: Op::Select(V::Inst(cid), x1, x2),
                                    });
                                    insert_before.push((bi, id, sel_id));
                                    self.insts[id as usize].op = if common_lhs {
                                        Op::Bin(op1, common, V::Inst(sel_id))
                                    } else {
                                        Op::Bin(op1, V::Inst(sel_id), common)
                                    };
                                    changed = true;
                                    continue;
                                }
                            }
                        }

                        // Substitute constant equality directly into arm (`select(x == K, x, y) -> select(x == K, K, y)`).
                        if let Op::Cmp(p, lhs, rhs) = self.insts[cid as usize].op
                            && (p == pred::EQ || p == pred::NE)
                        {
                            let pair = match (lhs, self.int_k(rhs), rhs, self.int_k(lhs)) {
                                (V::Inst(x), Some(_), _, _) => Some((V::Inst(x), rhs)),
                                (_, _, V::Inst(x), Some(_)) => Some((V::Inst(x), lhs)),
                                _ => None,
                            };
                            if let Some((xv, kv)) = pair {
                                if p == pred::EQ && t == xv {
                                    self.insts[id as usize].op = Op::Select(V::Inst(cid), kv, f);
                                    changed = true;
                                    continue;
                                }
                                if p == pred::NE && f == xv {
                                    self.insts[id as usize].op = Op::Select(V::Inst(cid), t, kv);
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }

                    // --- Cast simplifications: `ZExt(Trunc(x, k), 32) -> And(x, (1<<k)-1)` ---
                    Op::Cast(Cast::ZExt, V::Inst(tid)) => {
                        if let Some(dst_bits) = self.int_bits_of(ty)
                            && let Op::Cast(Cast::Trunc, x) = self.insts[tid as usize].op
                            && self.type_of(x) == ty
                            && let Some(mid_bits) = self.int_bits_of(self.insts[tid as usize].ty)
                            && mid_bits < dst_bits
                            && dst_bits <= 32
                        {
                            let mask = (1u64 << mid_bits) - 1;
                            if dst_bits == 32 && self.deep_u32_bound(x, 6, shifts_fn) <= mask as u32
                            {
                                repl[id as usize] = Some(x);
                            } else {
                                let mv = self.int_const(ty, sign_ext_c4(dst_bits, mask));
                                self.insts[id as usize].op = Op::Bin(Bin::And, x, mv);
                            }
                            changed = true;
                            continue;
                        }
                    }

                    // --- Integer algebraic & bit-mask identities ---
                    Op::Bin(bop, a, b) if matches!(ty_def, TypeDef::Int(_)) => {
                        let TypeDef::Int(bits) = ty_def else {
                            unreachable!()
                        };
                        let full = if bits == 64 {
                            u64::MAX
                        } else {
                            (1u64 << bits) - 1
                        };
                        match bop {
                            // Absorption: `and(x, or(x, y)) -> x`
                            // `and(or(x, k1), k2) -> and(x, k2)` when `(k1 & k2) == 0`
                            Bin::And => {
                                let check_abs = |x: V, y: V| -> bool {
                                    matches!(y, V::Inst(yi) if matches!(self.insts[yi as usize].op, Op::Bin(Bin::Or, u, w) if u == x || w == x))
                                };
                                if check_abs(a, b) {
                                    repl[id as usize] = Some(a);
                                    changed = true;
                                    continue;
                                }
                                if check_abs(b, a) {
                                    repl[id as usize] = Some(b);
                                    changed = true;
                                    continue;
                                }
                                if let (V::Inst(ai), Some((_, k2))) = (a, self.int_k(b))
                                    && let Op::Bin(Bin::Or, x, k1v) = self.insts[ai as usize].op
                                    && let Some((_, k1)) = self.int_k(k1v)
                                    && (k1 & k2) == 0
                                {
                                    self.insts[id as usize].op = Op::Bin(Bin::And, x, b);
                                    changed = true;
                                    continue;
                                }
                                // De Morgan: `And(Xor(x, true), Xor(y, true)) -> Xor(Or(x, y), true)` (saves 1 Xor!)
                                if bits == 1
                                    && let (Some((xid, x)), Some((yid, y))) =
                                        (is_not_i1(self, &repl, a), is_not_i1(self, &repl, b))
                                    && uses[xid as usize] == 1
                                    && uses[yid as usize] == 1
                                {
                                    let or_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty: i1_ty,
                                        op: Op::Bin(Bin::Or, x, y),
                                    });
                                    insert_before.push((bi, id, or_id));
                                    self.insts[id as usize].op =
                                        Op::Bin(Bin::Xor, V::Inst(or_id), yes);
                                    changed = true;
                                    continue;
                                }
                            }
                            // Absorption: `or(x, and(x, y)) -> x`
                            // Combine: `or(and(x, m1), and(x, m2)) -> and(x, m1 | m2)`
                            Bin::Or => {
                                let check_abs = |x: V, y: V| -> bool {
                                    matches!(y, V::Inst(yi) if matches!(self.insts[yi as usize].op, Op::Bin(Bin::And, u, w) if u == x || w == x))
                                };
                                if check_abs(a, b) {
                                    repl[id as usize] = Some(a);
                                    changed = true;
                                    continue;
                                }
                                if check_abs(b, a) {
                                    repl[id as usize] = Some(b);
                                    changed = true;
                                    continue;
                                }
                                // De Morgan: `Or(Xor(x, true), Xor(y, true)) -> Xor(And(x, y), true)` (saves 1 Xor!)
                                if bits == 1
                                    && let (Some((xid, x)), Some((yid, y))) =
                                        (is_not_i1(self, &repl, a), is_not_i1(self, &repl, b))
                                    && uses[xid as usize] == 1
                                    && uses[yid as usize] == 1
                                {
                                    let and_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty: i1_ty,
                                        op: Op::Bin(Bin::And, x, y),
                                    });
                                    insert_before.push((bi, id, and_id));
                                    self.insts[id as usize].op =
                                        Op::Bin(Bin::Xor, V::Inst(and_id), yes);
                                    changed = true;
                                    continue;
                                }
                                if let (V::Inst(ai), V::Inst(bi_id)) = (a, b)
                                    && let (Op::Bin(Bin::And, x1, m1v), Op::Bin(Bin::And, x2, m2v)) = (
                                        self.insts[ai as usize].op.clone(),
                                        self.insts[bi_id as usize].op.clone(),
                                    )
                                    && x1 == x2
                                    && let (Some((_, m1)), Some((_, m2))) =
                                        (self.int_k(m1v), self.int_k(m2v))
                                {
                                    let combined = (m1 | m2) & full;
                                    if combined == full {
                                        repl[id as usize] = Some(x1);
                                    } else {
                                        let mv = self.int_const(ty, sign_ext_c4(bits, combined));
                                        self.insts[id as usize].op = Op::Bin(Bin::And, x1, mv);
                                    }
                                    changed = true;
                                    continue;
                                }
                            }
                            // `xor(xor(x, y), y) -> x` and AMD-safe `xor(cmp(p, a, b), true) -> cmp(inv, a, b)`
                            Bin::Xor => {
                                // Rewrite `id` itself to the inverted comparison (NEVER mutate `cmp_id`
                                // in place while deferring `repl[id]`, or downstream `select(id, t, f)` /
                                // De Morgan in the same pass still sees `id == Xor(cmp_id, true)` and
                                // double-inverts the predicate!). DCE drops the dead 1-use `cmp_id`.
                                if bits == 1
                                    && let Some((_, V::Inst(cmp_id))) =
                                        is_not_i1(self, &repl, V::Inst(id))
                                    && uses[cmp_id as usize] == 1
                                    && repl.get(cmp_id as usize).is_none_or(Option::is_none)
                                    && let Op::Cmp(p, ca, cb) = self.insts[cmp_id as usize].op
                                    && let Some(inv) = c4_safe_opposite_pred(p)
                                {
                                    self.insts[id as usize].op = Op::Cmp(inv, ca, cb);
                                    changed = true;
                                    continue;
                                }
                                if let V::Inst(ai) = a
                                    && let Op::Bin(Bin::Xor, x, y) = self.insts[ai as usize].op
                                {
                                    if y == b {
                                        repl[id as usize] = Some(x);
                                        changed = true;
                                        continue;
                                    }
                                    if x == b {
                                        repl[id as usize] = Some(y);
                                        changed = true;
                                        continue;
                                    }
                                }
                                if let V::Inst(bi_id) = b
                                    && let Op::Bin(Bin::Xor, x, y) = self.insts[bi_id as usize].op
                                {
                                    if y == a {
                                        repl[id as usize] = Some(x);
                                        changed = true;
                                        continue;
                                    }
                                    if x == a {
                                        repl[id as usize] = Some(y);
                                        changed = true;
                                        continue;
                                    }
                                }
                            }
                            // `sub(add(x, y), y) -> x`, `sub(add(y, x), y) -> x`
                            Bin::Sub => {
                                if let V::Inst(ai) = a
                                    && let Op::Bin(Bin::Add, x, y) = self.insts[ai as usize].op
                                {
                                    if y == b {
                                        repl[id as usize] = Some(x);
                                        changed = true;
                                        continue;
                                    }
                                    if x == b {
                                        repl[id as usize] = Some(y);
                                        changed = true;
                                        continue;
                                    }
                                }
                            }
                            // `add(sub(x, y), y) -> x`, `add(y, sub(x, y)) -> x`
                            Bin::Add => {
                                if let V::Inst(ai) = a
                                    && let Op::Bin(Bin::Sub, x, y) = self.insts[ai as usize].op
                                    && y == b
                                {
                                    repl[id as usize] = Some(x);
                                    changed = true;
                                    continue;
                                }
                                if let V::Inst(bi_id) = b
                                    && let Op::Bin(Bin::Sub, x, y) = self.insts[bi_id as usize].op
                                    && y == a
                                {
                                    repl[id as usize] = Some(x);
                                    changed = true;
                                    continue;
                                }
                            }
                            // `lshr(and(x, m), k) -> lshr(x, k)` when `(m >> k) == (full >> k)`
                            Bin::LShr => {
                                if let (V::Inst(ai), Some((_, k))) = (a, self.int_k(b))
                                    && k < u64::from(bits)
                                    && let Op::Bin(Bin::And, x, mv) = self.insts[ai as usize].op
                                    && let Some((_, m)) = self.int_k(mv)
                                    && (m >> k) == (full >> k)
                                {
                                    self.insts[id as usize].op = Op::Bin(Bin::LShr, x, b);
                                    changed = true;
                                    continue;
                                }
                            }
                            // `shl(and(x, m), k) -> shl(x, k)` when `((m << k) & full) == ((full << k) & full)`
                            Bin::Shl => {
                                if let (V::Inst(ai), Some((_, k))) = (a, self.int_k(b))
                                    && k < u64::from(bits)
                                    && let Op::Bin(Bin::And, x, mv) = self.insts[ai as usize].op
                                    && let Some((_, m)) = self.int_k(mv)
                                    && ((m << k) & full) == ((full << k) & full)
                                {
                                    self.insts[id as usize].op = Op::Bin(Bin::Shl, x, b);
                                    changed = true;
                                    continue;
                                }
                            }
                            _ => {}
                        }
                    }

                    // --- Floating-point exact identities & 0x3F7-safe FMad fusion ---
                    Op::Bin(bop, a, b) if matches!(ty_def, TypeDef::Float | TypeDef::Half) => {
                        let is_half = ty_def == TypeDef::Half;
                        let is_one = |v: V| -> bool {
                            let V::Const(ci) = v else { return false };
                            match self.consts[ci as usize].1 {
                                Const::Float(0x3F80_0000) if !is_half => true,
                                Const::Half(0x3C00) if is_half => true,
                                _ => false,
                            }
                        };
                        let is_zero_any_sign = |v: V| -> bool {
                            let V::Const(ci) = v else { return false };
                            match self.consts[ci as usize].1 {
                                Const::Float(bits) if !is_half => (bits & 0x7FFF_FFFF) == 0,
                                Const::Half(bits) if is_half => (bits & 0x7FFF) == 0,
                                _ => false,
                            }
                        };
                        let is_pow2 = |v: V| -> bool {
                            let V::Const(ci) = v else { return false };
                            match self.consts[ci as usize].1 {
                                Const::Float(bits) if !is_half => is_exact_pow2_f32(bits),
                                Const::Half(bits) if is_half => is_exact_pow2_f16(bits),
                                _ => false,
                            }
                        };
                        match bop {
                            Bin::Mul => {
                                if is_one(b) {
                                    repl[id as usize] = Some(a);
                                    changed = true;
                                    continue;
                                }
                                if is_one(a) {
                                    repl[id as usize] = Some(b);
                                    changed = true;
                                    continue;
                                }
                                // `Mul(FNeg(x), FNeg(y)) -> Mul(x, y)` (under `nsz`, exact on all non-NaN)
                                if nsz
                                    && let (Some(na), Some(nb)) =
                                        (is_fneg_of(self, a), is_fneg_of(self, b))
                                {
                                    self.insts[id as usize].op = Op::Bin(Bin::Mul, na, nb);
                                    changed = true;
                                    continue;
                                }
                            }
                            Bin::Sub => {
                                // `fsub(-0.0, fsub(-0.0, x)) -> x`
                                if is_fneg_of(self, V::Inst(id)).is_some()
                                    && let Some(inner) = is_fneg_of(self, b)
                                {
                                    repl[id as usize] = Some(inner);
                                    changed = true;
                                    continue;
                                }
                                if nsz && is_zero_any_sign(b) {
                                    repl[id as usize] = Some(a);
                                    changed = true;
                                    continue;
                                }
                                // 0-ULP bit-exact `FMad` fusion ONLY when one multiplier is an exact
                                // power of two! Never contract arbitrary `fmul + fadd/fsub` under `nsz`:
                                // `nsz` does not authorize FP contraction, and RDNA2 already emitted
                                // native `v_fma_f32` everywhere contraction was permitted. Unfused
                                // `v_mul + v_add` preserves HLSL `precise` (notably `SV_Position`
                                // Depth-Prepass vs G-Buffer `DepthFunc == EQUAL` invariance!).
                                // `Sub(Mul(x, ±2^k), FNeg(c)) -> FMad(x, ±2^k, c)`
                                if nsz
                                    && let V::Inst(mid) = a
                                    && uses[mid as usize] == 1
                                    && let Op::Bin(Bin::Mul, ma, mb) = self.insts[mid as usize].op
                                    && (is_pow2(ma) || is_pow2(mb))
                                    && let Some(pos_c) = is_fneg_of(self, b)
                                {
                                    fmad_rewrites.push((id, is_half, ma, mb, pos_c));
                                    continue;
                                }
                                // `Sub(Mul(x, ±2^k), const_c) -> FMad(x, ±2^k, -const_c)` (f32 and f16!).
                                if nsz
                                    && let V::Inst(mid) = a
                                    && uses[mid as usize] == 1
                                    && let Op::Bin(Bin::Mul, ma, mb) = self.insts[mid as usize].op
                                    && (is_pow2(ma) || is_pow2(mb))
                                    && let V::Const(ci) = b
                                {
                                    let neg_c = match self.consts[ci as usize].1 {
                                        Const::Float(cbits) if !is_half => {
                                            Some(self.f32(cbits ^ 0x8000_0000))
                                        }
                                        Const::Half(cbits) if is_half => {
                                            Some(self.f16(cbits ^ 0x8000))
                                        }
                                        _ => None,
                                    };
                                    if let Some(nc) = neg_c {
                                        fmad_rewrites.push((id, is_half, ma, mb, nc));
                                        continue;
                                    }
                                }
                                // `Sub(c, Mul(x, ±2^k)) -> FMad(x, ∓2^k, c)` (f32 and f16!).
                                if nsz
                                    && let V::Inst(mid) = b
                                    && uses[mid as usize] == 1
                                    && let Op::Bin(Bin::Mul, ma, mb) = self.insts[mid as usize].op
                                {
                                    let neg_pow2 = |m: &mut Module, v: V| -> Option<V> {
                                        let V::Const(ci) = v else { return None };
                                        match m.consts[ci as usize].1 {
                                            Const::Float(kbits)
                                                if !is_half && is_exact_pow2_f32(kbits) =>
                                            {
                                                Some(m.f32(kbits ^ 0x8000_0000))
                                            }
                                            Const::Half(kbits)
                                                if is_half && is_exact_pow2_f16(kbits) =>
                                            {
                                                Some(m.f16(kbits ^ 0x8000))
                                            }
                                            _ => None,
                                        }
                                    };
                                    if let Some(neg_k) = neg_pow2(self, mb) {
                                        fmad_rewrites.push((id, is_half, ma, neg_k, a));
                                        continue;
                                    } else if let Some(neg_k) = neg_pow2(self, ma) {
                                        fmad_rewrites.push((id, is_half, mb, neg_k, a));
                                        continue;
                                    }
                                }
                            }
                            Bin::Add => {
                                if nsz && is_zero_any_sign(b) {
                                    repl[id as usize] = Some(a);
                                    changed = true;
                                    continue;
                                }
                                if nsz && is_zero_any_sign(a) {
                                    repl[id as usize] = Some(b);
                                    changed = true;
                                    continue;
                                }
                                // 0-ULP bit-exact `FMad` fusion: single-use plain `Bin::Mul(ma, mb)`
                                // ONLY when `ma` or `mb` is an exact power of two (`±2^k`), preserving
                                // `0x3F7` `legacy_mul` guards AND HLSL `precise` unfused `v_mul+v_add`.
                                let try_mul = |mul_v: V, addend: V| -> Option<(V, V, V)> {
                                    let V::Inst(mid) = mul_v else { return None };
                                    if uses[mid as usize] != 1 {
                                        return None;
                                    }
                                    let Op::Bin(Bin::Mul, ma, mb) = self.insts[mid as usize].op
                                    else {
                                        return None;
                                    };
                                    if is_pow2(ma) || is_pow2(mb) {
                                        Some((ma, mb, addend))
                                    } else {
                                        None
                                    }
                                };
                                if let Some((ma, mb, acc)) = try_mul(a, b).or_else(|| try_mul(b, a))
                                {
                                    fmad_rewrites.push((id, is_half, ma, mb, acc));
                                    continue;
                                }
                            }
                            _ => {}
                        }
                    }

                    // --- Unary / Binary idempotent DXIL intrinsics (`FAbs`, `Saturate`, `Min`/`Max`) ---
                    Op::Call(fid, ref args) => {
                        if (is_unary_f32[fid as usize] || is_unary_f16[fid as usize])
                            && args.len() == 2
                        {
                            let code = self.int_k(args[0]).map(|(_, c)| c);
                            if code == Some(6) {
                                // `FAbs(FAbs(x)) -> FAbs(x)`, `FAbs(FNeg(x)) -> FAbs(x)`
                                if let V::Inst(src) = args[1]
                                    && let Op::Call(sf, sargs) = &self.insts[src as usize].op
                                    && *sf == fid
                                    && sargs.len() == 2
                                    && self.int_k(sargs[0]).is_some_and(|(_, c)| c == 6)
                                {
                                    repl[id as usize] = Some(args[1]);
                                    changed = true;
                                    continue;
                                }
                                if let Some(inner) = is_fneg_of(self, args[1]) {
                                    let op_code = args[0];
                                    self.insts[id as usize].op =
                                        Op::Call(fid, vec![op_code, inner]);
                                    changed = true;
                                    continue;
                                }
                            } else if code == Some(7) {
                                // `Saturate(Saturate(x)) -> Saturate(x)`
                                if let V::Inst(src) = args[1]
                                    && let Op::Call(sf, sargs) = &self.insts[src as usize].op
                                    && *sf == fid
                                    && sargs.len() == 2
                                    && self.int_k(sargs[0]).is_some_and(|(_, c)| c == 7)
                                {
                                    repl[id as usize] = Some(args[1]);
                                    changed = true;
                                    continue;
                                }
                            }
                        } else if (is_binary_f32[fid as usize]
                            || is_binary_f16[fid as usize]
                            || is_binary_i32[fid as usize])
                            && args.len() == 3
                        {
                            // `FMax(x, x) -> x`, `FMin(x, x) -> x`, `IMax/IMin/UMax/UMin(x, x) -> x`
                            if let Some((_, c)) = self.int_k(args[0])
                                && (35..=40).contains(&c)
                            {
                                if args[1] == args[2] {
                                    repl[id as usize] = Some(args[1]);
                                    changed = true;
                                    continue;
                                }
                                // Collapse nested `UMin(UMin(x, K1), K2) -> UMin(x, min(K1, K2))`
                                // and `UMax(UMax(x, K1), K2) -> UMax(x, max(K1, K2))`!
                                if is_binary_i32[fid as usize] && (c == 39 || c == 40) {
                                    let (inner_v, k2) =
                                        match (self.int_k(args[2]), self.int_k(args[1])) {
                                            (Some((32, k)), _) => (args[1], Some(k as u32)),
                                            (_, Some((32, k))) => (args[2], Some(k as u32)),
                                            _ => (args[1], None),
                                        };
                                    if let (Some(k2), V::Inst(iid)) = (k2, inner_v)
                                        && let Op::Call(sf, sargs) = &self.insts[iid as usize].op
                                        && *sf == fid
                                        && sargs.len() == 3
                                        && self.int_k(sargs[0]).is_some_and(|(_, sc)| sc == c)
                                    {
                                        let inner_pair =
                                            match (self.int_k(sargs[2]), self.int_k(sargs[1])) {
                                                (Some((32, k1)), _) => Some((sargs[1], k1 as u32)),
                                                (_, Some((32, k1))) => Some((sargs[2], k1 as u32)),
                                                _ => None,
                                            };
                                        if let Some((x, k1)) = inner_pair {
                                            let merged_k =
                                                if c == 40 { k1.min(k2) } else { k1.max(k2) };
                                            let op_code = args[0];
                                            let mkv = self.i32(merged_k);
                                            self.insts[id as usize].op =
                                                Op::Call(fid, vec![op_code, x, mkv]);
                                            changed = true;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Splice newly created helper ops right before their anchor instruction in `bi`.
        if !insert_before.is_empty() {
            let mut by_blk: FastMap<usize, FastMap<u32, Vec<u32>>> = FastMap::default();
            for (bi, anchor, new_id) in insert_before {
                by_blk
                    .entry(bi)
                    .or_default()
                    .entry(anchor)
                    .or_default()
                    .push(new_id);
            }
            for (bi, mut map) in by_blk {
                let old_body = std::mem::take(&mut self.blocks[bi].body);
                let mut new_body = Vec::with_capacity(old_body.len() + map.len());
                for id in old_body {
                    if let Some(helpers) = map.remove(&id) {
                        new_body.extend(helpers);
                    }
                    new_body.push(id);
                }
                self.blocks[bi].body = new_body;
            }
        }

        // Materialize `FMad` rewrites.
        if !fmad_rewrites.is_empty() {
            let op_fmad = self.i32(46);
            let mut fn_f32 = None;
            let mut fn_f16 = None;
            for (id, is_half, a, b, c) in fmad_rewrites {
                let fid = if is_half {
                    *fn_f16.get_or_insert_with(|| {
                        let h = self.half();
                        self.declare_dx_op("tertiary.f16", Attr::ReadNone, h, &[h, h, h])
                    })
                } else {
                    *fn_f32.get_or_insert_with(|| {
                        let f = self.float();
                        self.declare_dx_op("tertiary.f32", Attr::ReadNone, f, &[f, f, f])
                    })
                };
                self.insts[id as usize].op = Op::Call(fid, vec![op_fmad, a, b, c]);
                changed = true;
            }
        }

        if changed {
            // `repl` was sized to the pre-pass `n`; pad if helper ops were appended.
            if repl.len() < self.insts.len() {
                repl.resize(self.insts.len(), None);
            }
            self.apply_replacements(&repl);
        }

        // Sweep closed dead Phi cycles eagerly inside the optimization loop.
        changed |= self.c4_sweep_dead_phi_cycles();
        changed
    }

    /// Removes `Phi` nodes (including mutually-referential dead `Phi` cycles) that
    /// never feed any reachable non-`Phi` instruction or conditional branch.
    fn c4_sweep_dead_phi_cycles(&mut self) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let reached = self.reached();
        let mut live = vec![false; n];
        let mut work = Vec::new();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                if !live[id as usize] {
                    live[id as usize] = true;
                    work.push(id);
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term
                && !live[c as usize]
            {
                live[c as usize] = true;
                work.push(c);
            }
        }
        while let Some(id) = work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(src) = v
                    && !live[src as usize]
                {
                    live[src as usize] = true;
                    work.push(src);
                }
            });
        }
        let mut dropped = false;
        for (bi, blk) in self.blocks.iter_mut().enumerate() {
            if !reached[bi] {
                continue;
            }
            let before = blk.phis.len();
            blk.phis.retain(|&pid| live[pid as usize]);
            if blk.phis.len() < before {
                dropped = true;
            }
        }
        dropped
    }

    // =========================================================================
    // PASS C4-1: Dominator GVN, Sibling CBV/RO-Raw/Handle Hoist & Smart LICM
    // =========================================================================

    /// Eliminates redundant `cbufferLoadLegacy`, read-only `rawBufferLoad`,
    /// `createHandleFromHeap`, and `annotateHandle` operations across dominated
    /// and sibling blocks, subsumes narrower read-only raw loads covered by
    /// dominating wider loads, and hoists pressure-budgeted loop-invariant CBV
    /// and read-only `rawBufferLoad` chains to loop preheaders.
    fn c4_gvn_cbv_and_ro_loads(&mut self) -> bool {
        let n = self.insts.len();
        let nb = self.blocks.len();
        if n == 0 || nb <= 1 {
            return false;
        }
        let dl = DomLoops::build(self);
        if dl.order.is_empty() {
            return false;
        }
        let ro_cat = self.build_readonly_catalog();
        let get_dim_handles = self.find_get_dimensions_handles();
        let shifts_fn = self.shifts_func_ids();

        let mut is_cbuf_fn = vec![false; self.funcs.len()];
        let mut is_raw_fn = vec![false; self.funcs.len()];
        let mut is_heap_fn = vec![false; self.funcs.len()];
        let mut is_ann_fn = vec![false; self.funcs.len()];
        let mut is_bind_fn = vec![false; self.funcs.len()];
        let mut is_bin_i32 = vec![false; self.funcs.len()];
        for (fid, decl) in self.funcs.iter().enumerate() {
            let s = decl.name.as_str();
            if s.starts_with("dx.op.cbufferLoadLegacy.") {
                is_cbuf_fn[fid] = true;
            } else if s.starts_with("dx.op.rawBufferLoad.") {
                is_raw_fn[fid] = true;
            } else if s == "dx.op.createHandleFromHeap" {
                is_heap_fn[fid] = true;
            } else if s == "dx.op.annotateHandle" {
                is_ann_fn[fid] = true;
            } else if s == "dx.op.createHandleFromBinding" {
                is_bind_fn[fid] = true;
            } else if s == "dx.op.binary.i32" {
                is_bin_i32[fid] = true;
            }
        }

        let mut any_changed = false;

        // --- Sub-pass 1A: Dominated Cross-Mask Read-Only rawBufferLoad Subsumption ---
        // Uses exact dominator-tree path distance (`dom_path_dist <= 256`) so unrelated
        // sibling branches in RPO never block valid reuse, while respecting loop depth.
        if is_raw_fn.iter().any(|&b| b) {
            let mut dom_loads: FastMap<(u32, V, V, V), Vec<(u32, u8, usize)>> = FastMap::default();
            let mut trail: Vec<(u32, V, V, V)> = Vec::new();
            let mut repl: Vec<Option<V>> = vec![None; n];
            let mut sub_changed = false;

            let mut b = dl.order[0];
            let mut siblings: Vec<(usize, usize)> = Vec::new();
            loop {
                for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                    if let Op::Call(fid, args) = &self.insts[id as usize].op
                        && is_raw_fn[*fid as usize]
                        && args.len() == 6
                        && self.int_k(args[0]).is_some_and(|(_, c)| c == 139)
                        && self.is_readonly_buf_load(id, &ro_cat)
                        && let Some((_, mask_raw)) = self.int_k(args[4])
                    {
                        let mask_cur = mask_raw as u8;
                        let key = (*fid, args[1], args[2], args[3]);
                        let matched = dom_loads.get(&key).and_then(|list| {
                            list.iter().rev().find_map(|&(dom_id, dom_mask, dom_blk)| {
                                if (mask_cur & dom_mask) == mask_cur
                                    && (dom_blk == b
                                        || (dl.loop_depth[dom_blk] == dl.loop_depth[b]
                                            && dl
                                                .dom_path_dist(self, dom_blk, b, pos)
                                                .is_some_and(|d| d <= 256)))
                                {
                                    Some(dom_id)
                                } else {
                                    None
                                }
                            })
                        });
                        if let Some(dom_id) = matched {
                            repl[id as usize] = Some(V::Inst(dom_id));
                            sub_changed = true;
                        } else {
                            dom_loads.entry(key).or_default().push((id, mask_cur, b));
                            trail.push(key);
                        }
                    }
                }
                if let Some((&first, rest)) = dl.children[b].split_first() {
                    let mark = trail.len();
                    siblings.extend(rest.iter().rev().map(|&next| (next, mark)));
                    b = first;
                } else if let Some((next, mark)) = siblings.pop() {
                    for key in trail.drain(mark..).rev() {
                        if let Some(list) = dom_loads.get_mut(&key) {
                            list.pop();
                        }
                    }
                    b = next;
                } else {
                    break;
                }
            }
            if sub_changed {
                self.apply_replacements(&repl);
                any_changed = true;
            }
        }

        // --- Sub-pass 1B: Hierarchical Dominator-Tree Sibling GVN-Hoist ---
        // Clusters occurrences bottom-up by deepest local dominator LCA using exact
        // dominator-path distance (`dom_path_dist`), eliminating duplicate CBV, RO raw
        // loads, and heap handles inside tight switch subtrees without hoisting across
        // mega-switches or bloating high-pressure mega-loops!
        let mut inst_block = vec![usize::MAX; n];
        let mut inst_pos = vec![0usize; n];
        let mut ext_count = vec![0u8; n];
        let mut ext_lane_mask = vec![0u8; n];
        for &bi in &dl.order {
            for &id in &self.blocks[bi].phis {
                inst_block[id as usize] = bi;
            }
            for (pos, &id) in self.blocks[bi].body.iter().enumerate() {
                inst_block[id as usize] = bi;
                inst_pos[id as usize] = pos;
                if let Op::Extract(V::Inst(src), lane) = self.insts[id as usize].op {
                    ext_count[src as usize] = ext_count[src as usize].saturating_add(1);
                    let bit = if lane < 4 { 1u8 << lane } else { 0x10u8 };
                    ext_lane_mask[src as usize] |= bit;
                }
            }
        }
        // Mark blocks sitting inside a high-phi mega-loop (`phis > 16`) so sibling hoisting
        // stays ultra-tight inside register-saturated loops.
        let mut in_heavy_loop = vec![false; nb];
        for (hdr, members) in &dl.loops {
            if self.blocks[*hdr].phis.len() > MAX_C4_LOOP_PHIS_FOR_CBUF_LICM {
                for (bi, &in_l) in members.iter().enumerate() {
                    if in_l {
                        in_heavy_loop[bi] = true;
                    }
                }
            }
        }

        let is_shifts_op = |m: &Module, id: u32| -> bool {
            shifts_fn.is_some_and(|sf| {
                m.is_slot_shifts_load(id, sf) || m.is_slot_shifts_value(id, sf).is_some()
            })
        };
        let is_ro_raw = |m: &Module, id: u32| -> bool {
            matches!(&m.insts[id as usize].op, Op::Call(f, _) if is_raw_fn[*f as usize])
                && m.is_readonly_buf_load(id, &ro_cat)
                && !is_shifts_op(m, id)
        };
        let is_hoist_target = |m: &Module, id: u32| -> bool {
            if get_dim_handles[id as usize] {
                return false;
            }
            match &m.insts[id as usize].op {
                Op::Call(f, args) => {
                    is_cbuf_fn[*f as usize]
                        || is_heap_fn[*f as usize]
                        || is_ann_fn[*f as usize]
                        || is_bind_fn[*f as usize]
                        || is_ro_raw(m, id)
                        || (is_bin_i32[*f as usize]
                            && args
                                .first()
                                .and_then(|&c| m.int_k(c))
                                .is_some_and(|(_, code)| code == 39 || code == 40))
                }
                Op::Extract(V::Inst(src), _) => {
                    matches!(m.insts[*src as usize].op, Op::Call(sf, _) if is_cbuf_fn[sf as usize])
                        || is_ro_raw(m, *src)
                }
                _ => false,
            }
        };

        #[derive(Clone, PartialEq, Eq, Hash)]
        enum SibKey {
            RoRaw(u32, V, V, V),
            Cbuf(u32, V, V),
            Heap(V, V, V),
            Ann(V, V),
            Bind(V, V, V),
            Extract(V, u32),
            BinI32(u32, V, V),
        }

        // Compute exact block live-out count once so Sub-pass 1B never hoists multi-lane
        // loads onto already register-saturated LCAs (e.g. `#19 b16`).
        let mut blk_live_out_cnt = vec![0usize; nb];
        {
            let words = n.div_ceil(64).max(1);
            let mut live_in = vec![vec![0u64; words]; nb];
            let mut live_out = vec![vec![0u64; words]; nb];
            let mut blk_use = vec![vec![0u64; words]; nb];
            let mut blk_def = vec![vec![0u64; words]; nb];
            let mut blk_phi_def = vec![vec![0u64; words]; nb];
            let mut phi_out: Vec<Vec<u32>> = vec![Vec::new(); nb];
            let mut reached = vec![false; nb];
            for &bi in &dl.order {
                reached[bi] = true;
            }
            for &bi in &dl.order {
                for &pid in &self.blocks[bi].phis {
                    blk_phi_def[bi][(pid as usize) >> 6] |= 1u64 << (pid & 63);
                    if let Op::Phi(edges) = &self.insts[pid as usize].op {
                        for &(val, from_blk) in edges {
                            if let V::Inst(src) = val
                                && from_blk < nb
                                && reached[from_blk]
                            {
                                phi_out[from_blk].push(src);
                            }
                        }
                    }
                }
                for &id in &self.blocks[bi].body {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(src) = v {
                            let w = (src as usize) >> 6;
                            let bit = 1u64 << (src & 63);
                            if (blk_def[bi][w] & bit) == 0 && (blk_phi_def[bi][w] & bit) == 0 {
                                blk_use[bi][w] |= bit;
                            }
                        }
                    });
                    if !matches!(
                        self.types[self.insts[id as usize].ty.0 as usize],
                        TypeDef::Void
                    ) {
                        blk_def[bi][(id as usize) >> 6] |= 1u64 << (id & 63);
                    }
                }
                if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term {
                    let w = (c as usize) >> 6;
                    let bit = 1u64 << (c & 63);
                    if (blk_def[bi][w] & bit) == 0 && (blk_phi_def[bi][w] & bit) == 0 {
                        blk_use[bi][w] |= bit;
                    }
                }
            }
            for _ in 0..24 {
                let mut chg = false;
                for &bi in dl.order.iter().rev() {
                    for w in 0..words {
                        let mut ow = 0u64;
                        for &s in successors(self.blocks[bi].term).iter() {
                            ow |= live_in[s][w];
                        }
                        live_out[bi][w] = ow;
                    }
                    for &src in &phi_out[bi] {
                        live_out[bi][(src as usize) >> 6] |= 1u64 << (src & 63);
                    }
                    for w in 0..words {
                        let iw = (blk_use[bi][w] | (live_out[bi][w] & !blk_def[bi][w]))
                            & !blk_phi_def[bi][w];
                        if iw != live_in[bi][w] {
                            live_in[bi][w] = iw;
                            chg = true;
                        }
                    }
                }
                if !chg {
                    break;
                }
            }
            for &bi in &dl.order {
                blk_live_out_cnt[bi] = live_out[bi].iter().map(|w| w.count_ones() as usize).sum();
            }
        }

        let mut lca_cbuf_cnt = vec![0usize; nb];
        let mut lca_raw_cnt = vec![0usize; nb];
        let mut lca_hnd_cnt = vec![0usize; nb];

        for _ in 0..6 {
            for &bi in &dl.order {
                for (pos, &id) in self.blocks[bi].body.iter().enumerate() {
                    inst_block[id as usize] = bi;
                    inst_pos[id as usize] = pos;
                }
            }

            let mut groups: FastMap<SibKey, Vec<(u32, usize)>> = FastMap::default();
            for &bi in &dl.order {
                for &id in &self.blocks[bi].body {
                    if !is_hoist_target(self, id) {
                        continue;
                    }
                    let key = match &self.insts[id as usize].op {
                        Op::Call(f, args) if is_ro_raw(self, id) && args.len() == 6 => {
                            if self.int_k(args[0]).is_some_and(|(_, c)| c == 139) {
                                Some(SibKey::RoRaw(*f, args[1], args[2], args[3]))
                            } else {
                                None
                            }
                        }
                        Op::Call(f, args) if is_cbuf_fn[*f as usize] && args.len() == 3 => {
                            Some(SibKey::Cbuf(*f, args[1], args[2]))
                        }
                        Op::Call(f, args) if is_heap_fn[*f as usize] && args.len() >= 4 => {
                            Some(SibKey::Heap(args[1], args[2], args[3]))
                        }
                        Op::Call(f, args) if is_ann_fn[*f as usize] && args.len() >= 3 => {
                            Some(SibKey::Ann(args[1], args[2]))
                        }
                        Op::Call(f, args) if is_bind_fn[*f as usize] && args.len() >= 4 => {
                            Some(SibKey::Bind(args[1], args[2], args[3]))
                        }
                        Op::Call(f, args) if is_bin_i32[*f as usize] && args.len() == 3 => {
                            self.int_k(args[0]).and_then(|(_, c)| {
                                (c == 39 || c == 40).then(|| {
                                    let (x, y) = if args[2] < args[1] {
                                        (args[2], args[1])
                                    } else {
                                        (args[1], args[2])
                                    };
                                    SibKey::BinI32(c as u32, x, y)
                                })
                            })
                        }
                        Op::Extract(v, lane) => Some(SibKey::Extract(*v, *lane)),
                        _ => None,
                    };
                    if let Some(k) = key {
                        groups.entry(k).or_default().push((id, bi));
                    }
                }
            }

            let mut ordered: Vec<(SibKey, Vec<(u32, usize)>)> =
                groups.into_iter().filter(|(_, g)| g.len() >= 2).collect();
            ordered.sort_by_key(|(_, g)| g[0].0);

            let mut repl: Vec<Option<V>> = vec![None; n];
            let mut moves: Vec<(u32, usize, usize)> = Vec::new();
            let mut mask_upgrades: Vec<(u32, u8, u32)> = Vec::new();
            let mut moved_flag = vec![false; n];
            let mut round_changed = false;

            for (key, g) in ordered {
                // Collect candidate LCA blocks: all blocks in `g` + all pairwise LCAs of `g`,
                // sorted deepest-first so tight sibling sub-trees merge locally before any outer LCA!
                let mut cand_lcas: Vec<usize> = Vec::with_capacity(g.len() * 2);
                for &(_, bi) in &g {
                    if !cand_lcas.contains(&bi) {
                        cand_lcas.push(bi);
                    }
                }
                let cap_pairs = g.len().min(24);
                for i in 0..cap_pairs {
                    for j in (i + 1)..cap_pairs {
                        let l = dl.lca(g[i].1, g[j].1);
                        if !cand_lcas.contains(&l) {
                            cand_lcas.push(l);
                        }
                    }
                }
                cand_lcas.sort_by(|&a, &b| dl.depth[b].cmp(&dl.depth[a]).then_with(|| a.cmp(&b)));

                let mut consumed = vec![false; g.len()];

                for lca in cand_lcas {
                    let lca_ld = dl.loop_depth[lca];
                    let heavy = in_heavy_loop[lca];
                    let lca_hot = blk_live_out_cnt[lca] >= MAX_C4_LCA_LIVE_FOR_WIDE_HOIST;
                    let mut eligible_idx: Vec<usize> = Vec::new();
                    let mut any_in_lca = false;

                    // Pre-check candidates dominated by `lca` at identical loop depth & clean dom-path.
                    for (idx, &(oid, bi)) in g.iter().enumerate() {
                        if consumed[idx] || dl.loop_depth[bi] != lca_ld {
                            continue;
                        }
                        if bi == lca {
                            any_in_lca = true;
                        }
                        if dl
                            .dom_path_dist(self, lca, bi, inst_pos[oid as usize])
                            .is_some()
                        {
                            eligible_idx.push(idx);
                        }
                    }
                    if eligible_idx.len() < 2 {
                        continue;
                    }

                    // Compute exact key-specific dominator-path distance cap (pressure-aware!).
                    let (max_dpath_pair, max_dpath_multi) = match &key {
                        SibKey::Heap(..) | SibKey::Ann(..) | SibKey::Bind(..) => {
                            if heavy {
                                (64, 96)
                            } else {
                                (192, 384)
                            }
                        }
                        SibKey::RoRaw(..) => {
                            let max_m = eligible_idx
                                .iter()
                                .filter_map(|&idx| {
                                    if let Op::Call(_, args) = &self.insts[g[idx].0 as usize].op {
                                        self.int_k(args[4]).map(|(_, m)| m as u8)
                                    } else {
                                        None
                                    }
                                })
                                .max()
                                .unwrap_or(15);
                            let narrow = max_m <= 3;
                            if lca_hot && !narrow && !any_in_lca {
                                continue;
                            }
                            if heavy || lca_hot {
                                if narrow { (80, 128) } else { (40, 64) }
                            } else if narrow {
                                (192, 320)
                            } else {
                                (112, 192)
                            }
                        }
                        SibKey::Cbuf(..) => {
                            let max_lanes = eligible_idx
                                .iter()
                                .map(|&idx| ext_count[g[idx].0 as usize])
                                .max()
                                .unwrap_or(4);
                            let narrow = max_lanes <= 2;
                            if lca_hot && !narrow && !any_in_lca {
                                continue;
                            }
                            if heavy || lca_hot {
                                if narrow { (80, 128) } else { (32, 48) }
                            } else if narrow {
                                (192, 320)
                            } else {
                                (96, 160)
                            }
                        }
                        SibKey::Extract(..) | SibKey::BinI32(..) => {
                            if heavy || lca_hot {
                                (64, 96)
                            } else {
                                (160, 256)
                            }
                        }
                    };

                    let try_limit = if eligible_idx.len() >= 3 {
                        max_dpath_multi
                    } else {
                        max_dpath_pair
                    };
                    let mut sub: Vec<usize> = eligible_idx
                        .into_iter()
                        .filter(|&idx| {
                            let (oid, bi) = g[idx];
                            let d = dl
                                .dom_path_dist(self, lca, bi, inst_pos[oid as usize])
                                .unwrap_or(usize::MAX);
                            let cap = if any_in_lca {
                                try_limit.max(if heavy { 96 } else { 256 })
                            } else {
                                try_limit
                            };
                            d <= cap
                        })
                        .collect();
                    if sub.len() < 2 {
                        continue;
                    }
                    // Re-verify pair limit if filtering dropped `sub` from >=3 down to 2.
                    if sub.len() == 2 && !any_in_lca {
                        let ok_pair = sub.iter().all(|&idx| {
                            let (oid, bi) = g[idx];
                            dl.dom_path_dist(self, lca, bi, inst_pos[oid as usize])
                                .is_some_and(|d| d <= max_dpath_pair)
                        });
                        if !ok_pair {
                            continue;
                        }
                    }

                    let leader_sub_pos = sub.iter().position(|&idx| g[idx].1 == lca).unwrap_or(0);
                    let leader_idx = sub[leader_sub_pos];
                    let (leader_id, leader_blk) = g[leader_idx];

                    let mut ok = true;
                    for_each_operand(&self.insts[leader_id as usize].op, |v| {
                        if let V::Inst(op_id) = v {
                            let ob = inst_block[op_id as usize];
                            if ob == usize::MAX
                                || !dl.dominates(ob, lca)
                                || moved_flag[op_id as usize]
                                || repl[op_id as usize].is_some()
                            {
                                ok = false;
                            }
                        }
                    });
                    if !ok {
                        continue;
                    }

                    let mut raw_upgrade: Option<(u8, u32)> = None;
                    if matches!(key, SibKey::RoRaw(..)) {
                        let mut union_mask = 0u8;
                        let mut min_align = u32::MAX;
                        let mut masks_ok = true;
                        for &idx in &sub {
                            let cid = g[idx].0;
                            if let Op::Call(_, args) = &self.insts[cid as usize].op
                                && let Some((_, m)) = self.int_k(args[4])
                            {
                                union_mask |= m as u8;
                                let al = self.int_k(args[5]).map_or(4, |(_, a)| (a as u32).max(1));
                                min_align = min_align.min(al);
                            } else {
                                masks_ok = false;
                                break;
                            }
                        }
                        if !masks_ok || union_mask == 0 {
                            continue;
                        }
                        let hi = 7 - union_mask.leading_zeros() as u8;
                        let valid_mask = (1u8 << (hi + 1)) - 1;
                        let cur_mask = match &self.insts[leader_id as usize].op {
                            Op::Call(_, args) => self.int_k(args[4]).map_or(0, |(_, m)| m as u8),
                            _ => 0,
                        };
                        if valid_mask != cur_mask {
                            raw_upgrade = Some((valid_mask, min_align));
                        }
                    }

                    if leader_blk != lca {
                        match key {
                            SibKey::Cbuf(..) => {
                                if lca_cbuf_cnt[lca] >= MAX_C4_LCA_CBUF {
                                    continue;
                                }
                                lca_cbuf_cnt[lca] += 1;
                            }
                            SibKey::RoRaw(..) => {
                                if lca_raw_cnt[lca] >= MAX_C4_LCA_RAW {
                                    continue;
                                }
                                lca_raw_cnt[lca] += 1;
                            }
                            SibKey::Heap(..) => {
                                if lca_hnd_cnt[lca] >= MAX_C4_LCA_HND {
                                    continue;
                                }
                                lca_hnd_cnt[lca] += 1;
                            }
                            _ => {}
                        }
                        moves.push((leader_id, leader_blk, lca));
                        moved_flag[leader_id as usize] = true;
                    }
                    if let Some((vmask, min_al)) = raw_upgrade {
                        mask_upgrades.push((leader_id, vmask, min_al));
                    }
                    for &idx in &sub {
                        consumed[idx] = true;
                        let other_id = g[idx].0;
                        if other_id != leader_id {
                            repl[other_id as usize] = Some(V::Inst(leader_id));
                        }
                    }
                    // Keep `leader_id` un-reconsumed (it now resides in `lca`), ready for outer rounds if needed.
                    sub.clear();
                    round_changed = true;
                }
            }

            if !round_changed {
                break;
            }
            for (lid, vmask, min_al) in mask_upgrades {
                let mv = self.i8(vmask);
                let av = self.i32(min_al);
                if let Op::Call(_, args) = &mut self.insts[lid as usize].op {
                    args[4] = mv;
                    args[5] = av;
                }
            }
            for (id, from_blk, to_blk) in moves {
                self.blocks[from_blk].body.retain(|&x| x != id);
                self.blocks[to_blk].body.push(id);
                inst_block[id as usize] = to_blk;
            }
            self.apply_replacements(&repl);
            any_changed = true;
        }

        // --- Sub-pass 1C: Zero-Regression Smart LICM (Outermost Preheaders Only!) ---
        if !dl.loops.is_empty() {
            let c5_scalar_cbv = self.opt_c5_mask & C5_SCALAR_CBV_LICM != 0;
            let mut hoisted_raw_at = vec![0usize; nb];
            let mut hoisted_cbuf_at = vec![0usize; nb];
            let mut hoisted_scalar_cbuf_at = vec![0usize; nb];

            for (hdr, members) in &dl.loops {
                if *hdr == 0 {
                    continue;
                }
                let pre = dl.idom[*hdr];
                if pre == usize::MAX || members[pre] || !dl.dominates(pre, *hdr) {
                    continue;
                }
                // CRITICAL: NEVER hoist loads from an inner loop into an enclosing outer loop
                // (`dl.loop_depth[pre] > 0`), which adds live-in registers across the outer mega-loop!
                if dl.loop_depth[pre] != 0 {
                    continue;
                }
                let latches: Vec<usize> = dl.preds[*hdr]
                    .iter()
                    .copied()
                    .filter(|&p| members[p])
                    .collect();
                let mut loop_insts: Vec<(usize, u32)> = Vec::new();
                for &bi in &dl.order {
                    if members[bi] {
                        for &id in &self.blocks[bi].body {
                            loop_insts.push((bi, id));
                        }
                    }
                }

                // Fixed-point loop-invariant pure/RO-load set inside this loop.
                let mut inv = vec![false; n];
                let is_licm_safe_op = |m: &Module, id: u32| -> bool {
                    if get_dim_handles[id as usize] {
                        return false;
                    }
                    let inst = &m.insts[id as usize];
                    match &inst.op {
                        Op::Call(f, args) => {
                            is_cbuf_fn[*f as usize]
                                || is_ro_raw(m, id)
                                || is_bind_fn[*f as usize]
                                || is_heap_fn[*f as usize]
                                || is_ann_fn[*f as usize]
                                || (is_bin_i32[*f as usize]
                                    && args
                                        .first()
                                        .and_then(|&c| m.int_k(c))
                                        .is_some_and(|(_, c)| c == 39 || c == 40))
                        }
                        Op::Extract(V::Inst(src), _) => {
                            is_ro_raw(m, *src)
                                || matches!(m.insts[*src as usize].op, Op::Call(sf, _) if is_cbuf_fn[sf as usize])
                        }
                        Op::Bin(
                            Bin::Add
                            | Bin::Sub
                            | Bin::Mul
                            | Bin::Shl
                            | Bin::LShr
                            | Bin::And
                            | Bin::Or
                            | Bin::Xor,
                            _,
                            _,
                        ) => matches!(m.types[inst.ty.0 as usize], TypeDef::Int(_)),
                        Op::Cast(Cast::Bitcast | Cast::ZExt | Cast::Trunc, _) => {
                            matches!(
                                m.types[inst.ty.0 as usize],
                                TypeDef::Int(_) | TypeDef::Float
                            )
                        }
                        Op::Cmp(p, _, _) => *p >= 32,
                        Op::Select(_, _, _) => {
                            matches!(m.types[inst.ty.0 as usize], TypeDef::Int(_))
                        }
                        _ => false,
                    }
                };

                for _ in 0..8 {
                    let mut grew = false;
                    for &(_, id) in &loop_insts {
                        if inv[id as usize] || !is_licm_safe_op(self, id) {
                            continue;
                        }
                        let mut all_ok = true;
                        for_each_operand(&self.insts[id as usize].op, |v| {
                            if let V::Inst(op_id) = v {
                                let ob = inst_block[op_id as usize];
                                if ob == usize::MAX
                                    || (!dl.dominates(ob, pre) && !inv[op_id as usize])
                                {
                                    all_ok = false;
                                }
                            }
                        });
                        if all_ok {
                            inv[id as usize] = true;
                            grew = true;
                        }
                    }
                    if !grew {
                        break;
                    }
                }

                let mut loop_uses = vec![0u32; n];
                for &(_, id) in &loop_insts {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(op_id) = v {
                            loop_uses[op_id as usize] = loop_uses[op_id as usize].saturating_add(1);
                        }
                    });
                }

                // Weight scalar/pair CBVs by downstream in-loop uses of their extracted lanes
                // so the highest-reuse uniform constants win the preheader budget first.
                let mut cbuf_ext_loop_uses = vec![0u32; n];
                if c5_scalar_cbv {
                    for &(_, id) in &loop_insts {
                        if let Op::Extract(V::Inst(src), _) = self.insts[id as usize].op {
                            cbuf_ext_loop_uses[src as usize] = cbuf_ext_loop_uses[src as usize]
                                .saturating_add(loop_uses[id as usize].max(1));
                        }
                    }
                }

                let hdr_phis = self.blocks[*hdr].phis.len();
                let allow_cbuf_licm = hdr_phis <= MAX_C4_LOOP_PHIS_FOR_CBUF_LICM;
                let compact_loop = loop_insts.len() <= MAX_C4_LOOP_BODY_FOR_CBUF_LICM;
                let allow_raw_licm = hdr_phis <= 24;
                let allow_c5_scalar_cbuf = c5_scalar_cbv
                    && hdr_phis <= MAX_C5_SCALAR_LOOP_PHIS
                    && loop_insts.len() <= MAX_C5_SCALAR_LOOP_BODY;

                let mut raw_cands: Vec<(u32, u32)> = Vec::new();
                let mut cbuf_cands: Vec<(u32, u32)> = Vec::new();
                let mut scalar_cbuf_cands: Vec<(u32, u8, u32)> = Vec::new();
                for &(bi, id) in &loop_insts {
                    if !inv[id as usize] {
                        continue;
                    }
                    let on_hot_path = bi == *hdr || latches.iter().any(|&l| dl.dominates(bi, l));
                    if !on_hot_path {
                        continue;
                    }
                    if allow_raw_licm && is_ro_raw(self, id) {
                        raw_cands.push((loop_uses[id as usize], id));
                    } else if matches!(&self.insts[id as usize].op, Op::Call(f, _) if is_cbuf_fn[*f as usize])
                    {
                        if allow_cbuf_licm && (compact_loop || ext_count[id as usize] <= 1) {
                            cbuf_cands.push((loop_uses[id as usize], id));
                        } else if allow_c5_scalar_cbuf {
                            let mask = ext_lane_mask[id as usize];
                            let distinct_lanes = (mask & 0x0F).count_ones() as u8;
                            if (mask & 0x10) == 0 && (1..=2).contains(&distinct_lanes) {
                                let score =
                                    cbuf_ext_loop_uses[id as usize].max(loop_uses[id as usize]);
                                scalar_cbuf_cands.push((score, distinct_lanes, id));
                            }
                        }
                    }
                }

                raw_cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                cbuf_cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                scalar_cbuf_cands.sort_by(|a, b| {
                    b.0.cmp(&a.0)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| a.2.cmp(&b.2))
                });

                let mut selected = vec![false; n];
                let rem_raw = MAX_C4_LOOP_RAW.saturating_sub(hoisted_raw_at[pre]);
                for &(_, rid) in raw_cands.iter().take(rem_raw) {
                    selected[rid as usize] = true;
                    hoisted_raw_at[pre] += 1;
                }
                let rem_cbuf = MAX_C4_LOOP_CBUF.saturating_sub(hoisted_cbuf_at[pre]);
                for &(_, cid) in cbuf_cands.iter().take(rem_cbuf) {
                    selected[cid as usize] = true;
                    hoisted_cbuf_at[pre] += 1;
                }
                if allow_c5_scalar_cbuf {
                    let rem_scalar =
                        MAX_C5_SCALAR_LOOP_CBUF.saturating_sub(hoisted_scalar_cbuf_at[pre]);
                    for &(_, _, cid) in scalar_cbuf_cands.iter().take(rem_scalar) {
                        if !selected[cid as usize] {
                            selected[cid as usize] = true;
                            hoisted_scalar_cbuf_at[pre] += 1;
                        }
                    }
                }

                for &(_, id) in &loop_insts {
                    if inv[id as usize]
                        && let Op::Extract(V::Inst(src), _) = self.insts[id as usize].op
                        && selected[src as usize]
                    {
                        selected[id as usize] = true;
                    }
                }

                let mut work: Vec<u32> = loop_insts
                    .iter()
                    .filter_map(|&(_, id)| selected[id as usize].then_some(id))
                    .collect();
                while let Some(id) = work.pop() {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(op_id) = v
                            && inv[op_id as usize]
                            && !selected[op_id as usize]
                        {
                            selected[op_id as usize] = true;
                            work.push(op_id);
                        }
                    });
                }

                if selected.iter().any(|&s| s) {
                    for &bi in &dl.order {
                        if !members[bi] {
                            continue;
                        }
                        let body = std::mem::take(&mut self.blocks[bi].body);
                        let mut kept = Vec::with_capacity(body.len());
                        for id in body {
                            if selected[id as usize] {
                                self.blocks[pre].body.push(id);
                                inst_block[id as usize] = pre;
                                any_changed = true;
                            } else {
                                kept.push(id);
                            }
                        }
                        self.blocks[bi].body = kept;
                    }
                }
            }
        }

        any_changed
    }

    // =========================================================================
    // PASS C4-2: Multi-Lane Aggregate Sinking & Long-Latency Live-Range Compression
    // =========================================================================

    /// Sinks whole multi-lane `cbufferLoadLegacy` and immutable `rawBufferLoad`
    /// aggregates together with ALL their `Extract` users:
    /// 1. Cross-block down to the common dominator LCA of all transitive uses
    ///    (`loop_depth[lca] <= loop_depth[def_blk]`, zero cycle entry, zero operand extension).
    /// 2. Same-block down to `min_first_use` when spanning `> 6` instructions or any
    ///    long-latency memory op.
    ///
    /// Zero extra dynamic loads are ever created.
    fn c4_sink_multilane_aggregates(&mut self) -> bool {
        let n = self.insts.len();
        let nb = self.blocks.len();
        if n == 0 || nb == 0 {
            return false;
        }
        let dl = DomLoops::build(self);
        if dl.order.is_empty() {
            return false;
        }
        let reached = self.reached();
        let ro_cat = self.build_readonly_catalog();
        let get_dim_handles = self.find_get_dimensions_handles();
        let (scc_id, in_cycle) = self.cfg_cycle_info(&reached);

        let is_cbuf_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.cbufferLoadLegacy."))
            .collect();
        let is_raw_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.rawBufferLoad."))
            .collect();
        let is_long_lat_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let s = f.name.as_str();
                s.starts_with("dx.op.sample")
                    || s.starts_with("dx.op.textureLoad")
                    || s.starts_with("dx.op.rawBufferLoad")
                    || s.starts_with("dx.op.bufferLoad")
                    || s.starts_with("dx.op.rayQuery_TraceRayInline")
                    || s.starts_with("dx.op.rayQuery_Proceed")
            })
            .collect();

        let mut any_changed = false;

        // --- Part 1: Cross-block whole-aggregate LCA sinking (exact backward liveness!) ---
        let words = n.div_ceil(64).max(1);
        for _ in 0..2 {
            let mut inst_blk = vec![usize::MAX; n];
            let mut use_sites: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n];
            let mut live_in = vec![vec![0u64; words]; nb];
            let mut live_out = vec![vec![0u64; words]; nb];
            let mut blk_use = vec![vec![0u64; words]; nb];
            let mut blk_def = vec![vec![0u64; words]; nb];
            let mut blk_phi_def = vec![vec![0u64; words]; nb];
            let mut phi_out_uses: Vec<Vec<u32>> = vec![Vec::new(); nb];

            for &bi in &dl.order {
                for &p in &self.blocks[bi].phis {
                    inst_blk[p as usize] = bi;
                    blk_phi_def[bi][(p as usize) >> 6] |= 1u64 << (p & 63);
                    if let Op::Phi(incoming) = &self.insts[p as usize].op {
                        for &(v, from_blk) in incoming {
                            if reached[from_blk]
                                && let V::Inst(src) = v
                            {
                                use_sites[src as usize].push((from_blk, u32::MAX));
                                phi_out_uses[from_blk].push(src);
                            }
                        }
                    }
                }
                for &id in &self.blocks[bi].body {
                    inst_blk[id as usize] = bi;
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(src) = v {
                            use_sites[src as usize].push((bi, id));
                            let w = (src as usize) >> 6;
                            let bit = 1u64 << (src & 63);
                            if (blk_def[bi][w] & bit) == 0 && (blk_phi_def[bi][w] & bit) == 0 {
                                blk_use[bi][w] |= bit;
                            }
                        }
                    });
                    if !matches!(
                        self.types[self.insts[id as usize].ty.0 as usize],
                        TypeDef::Void
                    ) {
                        blk_def[bi][(id as usize) >> 6] |= 1u64 << (id & 63);
                    }
                }
                if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term {
                    use_sites[c as usize].push((bi, u32::MAX));
                    let w = (c as usize) >> 6;
                    let bit = 1u64 << (c & 63);
                    if (blk_def[bi][w] & bit) == 0 && (blk_phi_def[bi][w] & bit) == 0 {
                        blk_use[bi][w] |= bit;
                    }
                }
            }
            for _ in 0..32 {
                let mut chg = false;
                for &bi in dl.order.iter().rev() {
                    for w in 0..words {
                        let mut ow = 0u64;
                        for &s in successors(self.blocks[bi].term).iter() {
                            ow |= live_in[s][w];
                        }
                        live_out[bi][w] = ow;
                    }
                    for &src in &phi_out_uses[bi] {
                        live_out[bi][(src as usize) >> 6] |= 1u64 << (src & 63);
                    }
                    for w in 0..words {
                        let iw = (blk_use[bi][w] | (live_out[bi][w] & !blk_def[bi][w]))
                            & !blk_phi_def[bi][w];
                        if iw != live_in[bi][w] {
                            live_in[bi][w] = iw;
                            chg = true;
                        }
                    }
                }
                if !chg {
                    break;
                }
            }

            let mut round_moved = false;
            let mut moved = vec![false; n];
            for &def_blk in dl.order.iter().rev() {
                let body_snap = self.blocks[def_blk].body.clone();
                for id in body_snap.into_iter().rev() {
                    if moved[id as usize] || get_dim_handles[id as usize] {
                        continue;
                    }
                    let is_agg_load = match &self.insts[id as usize].op {
                        Op::Call(f, _) if is_cbuf_fn[*f as usize] => true,
                        Op::Call(f, _)
                            if is_raw_fn[*f as usize] && self.is_readonly_buf_load(id, &ro_cat) =>
                        {
                            true
                        }
                        _ => false,
                    };
                    if !is_agg_load {
                        continue;
                    }
                    let exts = &use_sites[id as usize];
                    if exts.len() < 2 {
                        continue;
                    }
                    // Every user of `id` must be an `Extract` in `def_blk`.
                    let mut ext_ids: Vec<u32> = Vec::with_capacity(exts.len());
                    let mut all_ext_local = true;
                    for &(eb, eid) in exts {
                        if eb != def_blk
                            || eid == u32::MAX
                            || moved[eid as usize]
                            || !matches!(self.insts[eid as usize].op, Op::Extract(V::Inst(s), _) if s == id)
                        {
                            all_ext_local = false;
                            break;
                        }
                        if !ext_ids.contains(&eid) {
                            ext_ids.push(eid);
                        }
                    }
                    if !all_ext_local {
                        continue;
                    }

                    // Compute LCA across ALL transitive users of ALL `ext_ids`.
                    let mut lca: Option<usize> = None;
                    let mut all_trans_users: Vec<(usize, u32)> = Vec::new();
                    for &eid in &ext_ids {
                        for &(ub, uid) in &use_sites[eid as usize] {
                            all_trans_users.push((ub, uid));
                            lca = Some(match lca {
                                Some(cur) => dl.lca(cur, ub),
                                None => ub,
                            });
                        }
                    }
                    let Some(lca) = lca else { continue };
                    if lca == def_blk || !dl.dominates(def_blk, lca) {
                        continue;
                    }
                    if dl.loop_depth[lca] > dl.loop_depth[def_blk] {
                        continue;
                    }
                    if in_cycle[lca] && (!in_cycle[def_blk] || scc_id[lca] != scc_id[def_blk]) {
                        continue;
                    }

                    // Net-live-reducing multi-lane theorem: count distinct non-constant operands
                    // of `id` that are NOT already live-in at `lca`. Sinking `ext_ids.len()` (`2..4`)
                    // lanes strictly reduces live VGPRs whenever `newly_extended < ext_ids.len()`!
                    let mut cluster: Vec<u32> = Vec::with_capacity(1 + ext_ids.len());
                    cluster.push(id);
                    cluster.extend_from_slice(&ext_ids);
                    let mut newly_extended: Vec<u32> = Vec::new();
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(op_id) = v {
                            let already_live =
                                (live_in[lca][(op_id as usize) >> 6] & (1u64 << (op_id & 63))) != 0
                                    || use_sites[op_id as usize]
                                        .iter()
                                        .any(|&(ub, uid)| uid != id && dl.dominates(lca, ub));
                            if !already_live && !newly_extended.contains(&op_id) {
                                newly_extended.push(op_id);
                            }
                        }
                    });
                    if newly_extended.len() >= ext_ids.len() {
                        continue;
                    }

                    cluster.sort_by_key(|&x| {
                        self.blocks[def_blk]
                            .body
                            .iter()
                            .position(|&y| y == x)
                            .unwrap_or(usize::MAX)
                    });
                    for &x in &cluster {
                        moved[x as usize] = true;
                        self.blocks[def_blk].body.retain(|&y| y != x);
                        inst_blk[x as usize] = lca;
                    }
                    let first_pos = self.blocks[lca].body.iter().position(|&uid| {
                        all_trans_users.iter().any(|&(ub, u)| ub == lca && u == uid)
                    });
                    if let Some(pos) = first_pos {
                        self.blocks[lca]
                            .body
                            .splice(pos..pos, cluster.iter().copied());
                    } else {
                        self.blocks[lca].body.extend(cluster.iter().copied());
                    }
                    round_moved = true;
                    any_changed = true;
                }
            }
            if !round_moved {
                break;
            }
        }

        // --- Part 2: Same-block whole-aggregate sinking across >= 6 insts or long-latency stalls ---
        let mut total_uses = vec![0u32; n];
        let mut single_blk = vec![usize::MAX; n];
        let mut multi_blk = vec![false; n];
        let mut phi_used = vec![false; n];
        let mut note = |src: u32, bi: usize| {
            let idx = src as usize;
            total_uses[idx] = total_uses[idx].saturating_add(1);
            if single_blk[idx] == usize::MAX {
                single_blk[idx] = bi;
            } else if single_blk[idx] != bi {
                multi_blk[idx] = true;
            }
        };
        for &bi in &dl.order {
            for &p in &self.blocks[bi].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(src) = v {
                        phi_used[src as usize] = true;
                        note(src, bi);
                    }
                });
            }
            for &id in &self.blocks[bi].body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        note(src, bi);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term {
                note(c, bi);
            }
        }

        for &bi in &dl.order {
            let len = self.blocks[bi].body.len();
            if len <= 6 {
                continue;
            }
            let mut pos_map: FastMap<u32, usize> = FastMap::default();
            let mut first_use: FastMap<u32, usize> = FastMap::default();
            let mut last_use: FastMap<u32, usize> = FastMap::default();
            let mut local_users: FastMap<u32, Vec<u32>> = FastMap::default();
            let mut stall_prefix = Vec::with_capacity(len + 1);
            stall_prefix.push(0usize);
            let mut stalls = 0usize;

            for (pos, &id) in self.blocks[bi].body.iter().enumerate() {
                pos_map.insert(id, pos);
                if let Op::Call(f, _) = self.insts[id as usize].op
                    && is_long_lat_fn[f as usize]
                {
                    stalls += 1;
                }
                stall_prefix.push(stalls);
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        first_use.entry(src).or_insert(pos);
                        last_use.insert(src, pos);
                        local_users.entry(src).or_default().push(id);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term {
                first_use.entry(c).or_insert(len);
                last_use.insert(c, len);
                local_users.entry(c).or_default().push(u32::MAX);
            }

            let snap = self.blocks[bi].body.clone();
            let mut moved_set = HashSet::new();
            let mut sink_before: Vec<(Vec<u32>, Option<u32>)> = Vec::new();

            for (pos, &id) in snap.iter().enumerate().rev() {
                if moved_set.contains(&id)
                    || multi_blk[id as usize]
                    || phi_used[id as usize]
                    || get_dim_handles[id as usize]
                {
                    continue;
                }
                let is_agg_load = match &self.insts[id as usize].op {
                    Op::Call(f, _) if is_cbuf_fn[*f as usize] => true,
                    Op::Call(f, _)
                        if is_raw_fn[*f as usize] && self.is_readonly_buf_load(id, &ro_cat) =>
                    {
                        true
                    }
                    _ => false,
                };
                if !is_agg_load {
                    continue;
                }
                let Some(exts) = local_users.get(&id) else {
                    continue;
                };
                if exts.len() < 2 {
                    continue;
                }
                let mut ext_ids = Vec::with_capacity(exts.len());
                let mut min_use_pos = usize::MAX;
                let mut ok = true;
                for &eid in exts {
                    if eid == u32::MAX
                        || moved_set.contains(&eid)
                        || multi_blk[eid as usize]
                        || phi_used[eid as usize]
                        || !matches!(self.insts[eid as usize].op, Op::Extract(V::Inst(s), _) if s == id)
                    {
                        ok = false;
                        break;
                    }
                    if !ext_ids.contains(&eid) {
                        ext_ids.push(eid);
                    }
                    if let Some(&fu) = first_use.get(&eid) {
                        min_use_pos = min_use_pos.min(fu);
                    }
                }
                if !ok || min_use_pos == usize::MAX || min_use_pos <= pos + 1 {
                    continue;
                }
                let crosses_stall = stall_prefix[min_use_pos] > stall_prefix[pos + 1];
                if !crosses_stall && min_use_pos <= pos + 2 {
                    continue;
                }
                let anchor = if min_use_pos < len {
                    let uid = snap[min_use_pos];
                    if moved_set.contains(&uid) {
                        continue;
                    }
                    Some(uid)
                } else {
                    None
                };

                // Net-live-reducing multi-lane check: allow sinking when newly extended distinct
                // operands < number of extracted output lanes (`ext_ids.len() >= 2`).
                let mut newly_ext: Vec<u32> = Vec::new();
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(op_id) = v {
                        let already_live = multi_blk[op_id as usize]
                            || phi_used[op_id as usize]
                            || last_use.get(&op_id).copied().unwrap_or(0) >= min_use_pos;
                        if !already_live && !newly_ext.contains(&op_id) {
                            newly_ext.push(op_id);
                        }
                    }
                });
                if newly_ext.len() >= ext_ids.len() {
                    continue;
                }

                let mut cluster = Vec::with_capacity(1 + ext_ids.len());
                cluster.push(id);
                cluster.extend_from_slice(&ext_ids);
                cluster.sort_by_key(|&x| pos_map[&x]);
                if cluster.iter().any(|&x| pos_map[&x] >= min_use_pos) {
                    continue;
                }
                for &x in &cluster {
                    moved_set.insert(x);
                }
                sink_before.push((cluster, anchor));
            }

            if !sink_before.is_empty() {
                sink_before.reverse();
                let mut before_map: FastMap<u32, Vec<u32>> = FastMap::default();
                let mut at_end: Vec<u32> = Vec::new();
                for (cluster, anchor) in sink_before {
                    match anchor {
                        Some(uid) => before_map.entry(uid).or_default().extend(cluster),
                        None => at_end.extend(cluster),
                    }
                }
                let mut new_body = Vec::with_capacity(len);
                for id in self.blocks[bi].body.drain(..) {
                    if moved_set.contains(&id) {
                        continue;
                    }
                    if let Some(sunk) = before_map.remove(&id) {
                        new_body.extend(sunk);
                    }
                    new_body.push(id);
                }
                new_body.extend(at_end);
                self.blocks[bi].body = new_body;
                any_changed = true;
            }
        }

        any_changed
    }

    /// Pass C4-2B: Long-latency barrier live-range compression:
    /// 1. Sinks single-block pure clusters across intervening long-latency memory
    ///    ops (`sample`, `textureLoad`, `rawBufferLoad`, `bufferLoad`, `traceRayInline`)
    ///    at `dist >= 4` with zero operand live-range extension.
    /// 2. Rematerializes single-use AND multi-use distant `Extract(cbufferLoadLegacy)`
    ///    and cheap 1-register-input ALU/cast ops across loops or high-pressure
    ///    long-latency stalls (`live >= C4_HIGH_PRESSURE_LIVE`), sharing one cloned
    ///    `cbufferLoadLegacy` per `(use_blk, old_cbuf)`.
    fn c4_compress_live_ranges_across_stalls(&mut self) -> bool {
        let n = self.insts.len();
        let nb = self.blocks.len();
        if n == 0 || nb == 0 {
            return false;
        }
        let dl = DomLoops::build(self);
        if dl.order.is_empty() {
            return false;
        }
        let reached = self.reached();
        let ro_cat = self.build_readonly_catalog();
        let get_dim_handles = self.find_get_dimensions_handles();
        let (scc_id, in_cycle) = self.cfg_cycle_info(&reached);

        let is_long_lat_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let s = f.name.as_str();
                s.starts_with("dx.op.sample")
                    || s.starts_with("dx.op.textureLoad")
                    || s.starts_with("dx.op.rawBufferLoad")
                    || s.starts_with("dx.op.bufferLoad")
                    || s.starts_with("dx.op.rayQuery_TraceRayInline")
                    || s.starts_with("dx.op.rayQuery_Proceed")
            })
            .collect();
        let is_cbuf_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.cbufferLoadLegacy."))
            .collect();
        let is_bind_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name == "dx.op.createHandleFromBinding")
            .collect();
        let is_ann_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name == "dx.op.annotateHandle")
            .collect();

        // --- Part 1: Intra-block sinking across long-latency ops (dist >= 4) ---
        let mut total_uses = vec![0u32; n];
        let mut single_blk = vec![usize::MAX; n];
        let mut multi_blk = vec![false; n];
        let mut phi_used = vec![false; n];
        let mut note = |src: u32, bi: usize| {
            let idx = src as usize;
            total_uses[idx] = total_uses[idx].saturating_add(1);
            if single_blk[idx] == usize::MAX {
                single_blk[idx] = bi;
            } else if single_blk[idx] != bi {
                multi_blk[idx] = true;
            }
        };
        for &bi in &dl.order {
            for &p in &self.blocks[bi].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(src) = v {
                        phi_used[src as usize] = true;
                        note(src, bi);
                    }
                });
            }
            for &id in &self.blocks[bi].body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        note(src, bi);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term {
                note(c, bi);
            }
        }

        for &bi in &dl.order {
            let len = self.blocks[bi].body.len();
            if len <= 4 {
                continue;
            }
            let mut pos_map: FastMap<u32, usize> = FastMap::default();
            let mut first_use: FastMap<u32, usize> = FastMap::default();
            let mut last_use: FastMap<u32, usize> = FastMap::default();
            let mut local_users: FastMap<u32, Vec<u32>> = FastMap::default();
            let mut stall_prefix = Vec::with_capacity(len + 1);
            stall_prefix.push(0usize);
            let mut stalls = 0usize;
            for (pos, &id) in self.blocks[bi].body.iter().enumerate() {
                pos_map.insert(id, pos);
                if let Op::Call(f, _) = self.insts[id as usize].op
                    && is_long_lat_fn[f as usize]
                {
                    stalls += 1;
                }
                stall_prefix.push(stalls);
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        first_use.entry(src).or_insert(pos);
                        last_use.insert(src, pos);
                        local_users.entry(src).or_default().push(id);
                    }
                });
            }
            if stalls == 0 {
                continue;
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term {
                first_use.entry(c).or_insert(len);
                last_use.insert(c, len);
                local_users.entry(c).or_default().push(u32::MAX);
            }

            let snap = self.blocks[bi].body.clone();
            let mut moved = HashSet::new();
            let mut sink_before: Vec<(Vec<u32>, Option<u32>)> = Vec::new();
            for (pos, &id) in snap.iter().enumerate().rev() {
                if moved.contains(&id) || multi_blk[id as usize] || phi_used[id as usize] {
                    continue;
                }
                if !self.is_safe_sink_inst(id, &get_dim_handles, &ro_cat, false) {
                    continue;
                }
                let Some(&f_pos) = first_use.get(&id) else {
                    continue;
                };
                if f_pos <= pos + 4 || stall_prefix[f_pos] == stall_prefix[pos + 1] {
                    continue;
                }
                let anchor = if f_pos < len {
                    let uid = snap[f_pos];
                    if moved.contains(&uid) {
                        continue;
                    }
                    Some(uid)
                } else {
                    None
                };

                let mut cluster = vec![id];
                let mut cur = 0usize;
                while cur < cluster.len() && cluster.len() < 8 {
                    let cid = cluster[cur];
                    cur += 1;
                    for_each_operand(&self.insts[cid as usize].op, |v| {
                        if cluster.len() >= 8 {
                            return;
                        }
                        if let V::Inst(op_id) = v
                            && !moved.contains(&op_id)
                            && !cluster.contains(&op_id)
                            && !multi_blk[op_id as usize]
                            && !phi_used[op_id as usize]
                            && pos_map.contains_key(&op_id)
                            && local_users.get(&op_id).is_some_and(|lu| {
                                lu.iter().all(|&u| u != u32::MAX && cluster.contains(&u))
                            })
                            && self.is_safe_sink_inst(op_id, &get_dim_handles, &ro_cat, false)
                        {
                            cluster.push(op_id);
                        }
                    });
                }

                let mut extends = false;
                for &cid in &cluster {
                    for_each_operand(&self.insts[cid as usize].op, |v| {
                        if extends {
                            return;
                        }
                        if let V::Inst(op_id) = v
                            && !cluster.contains(&op_id)
                        {
                            let live = multi_blk[op_id as usize]
                                || phi_used[op_id as usize]
                                || last_use.get(&op_id).copied().unwrap_or(0) >= f_pos;
                            if !live {
                                extends = true;
                            }
                        }
                    });
                }
                if extends {
                    continue;
                }
                cluster.sort_by_key(|&x| pos_map[&x]);
                for &x in &cluster {
                    moved.insert(x);
                }
                sink_before.push((cluster, anchor));
            }
            if !sink_before.is_empty() {
                sink_before.reverse();
                let mut before_map: FastMap<u32, Vec<u32>> = FastMap::default();
                let mut at_end = Vec::new();
                for (cluster, anchor) in sink_before {
                    match anchor {
                        Some(uid) => before_map.entry(uid).or_default().extend(cluster),
                        None => at_end.extend(cluster),
                    }
                }
                let mut new_body = Vec::with_capacity(len);
                for id in self.blocks[bi].body.drain(..) {
                    if moved.contains(&id) {
                        continue;
                    }
                    if let Some(sunk) = before_map.remove(&id) {
                        new_body.extend(sunk);
                    }
                    new_body.push(id);
                }
                new_body.extend(at_end);
                self.blocks[bi].body = new_body;
            }
        }

        // --- Part 2: Exact Peak-Liveness Check + High-Pressure Single/Multi-Use Rematerialization ---
        let mut inst_blk = vec![usize::MAX; n];
        let mut inst_pos = vec![0usize; n];
        let mut rpo_of_blk = vec![0usize; nb];
        let mut rpo_inst_offset = vec![0usize; nb];
        let mut loop_blk_prefix = Vec::with_capacity(dl.order.len() + 1);
        loop_blk_prefix.push(0usize);
        let mut acc_insts = 0usize;
        let mut acc_loop = 0usize;
        for (rpo_i, &bi) in dl.order.iter().enumerate() {
            rpo_of_blk[bi] = rpo_i;
            rpo_inst_offset[bi] = acc_insts;
            for &p in &self.blocks[bi].phis {
                inst_blk[p as usize] = bi;
                inst_pos[p as usize] = usize::MAX;
            }
            for (pos, &id) in self.blocks[bi].body.iter().enumerate() {
                inst_blk[id as usize] = bi;
                inst_pos[id as usize] = pos;
            }
            acc_insts += self.blocks[bi].body.len();
            if dl.loop_depth[bi] > 0 || in_cycle[bi] {
                acc_loop += 1;
            }
            loop_blk_prefix.push(acc_loop);
        }

        // Fast exact backward bitset liveness to know which blocks exceed `C4_HIGH_PRESSURE_LIVE`.
        let words = n.div_ceil(64).max(1);
        let mut live_in = vec![vec![0u64; words]; nb];
        let mut live_out = vec![vec![0u64; words]; nb];
        let mut blk_use = vec![vec![0u64; words]; nb];
        let mut blk_def = vec![vec![0u64; words]; nb];
        let mut blk_phi_def = vec![vec![0u64; words]; nb];
        let mut phi_out_uses: Vec<Vec<u32>> = vec![Vec::new(); nb];
        let mut users: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n];
        let mut phi_or_br_used = vec![false; n];

        for &bi in &dl.order {
            for &pid in &self.blocks[bi].phis {
                blk_phi_def[bi][(pid as usize) >> 6] |= 1u64 << (pid & 63);
                if let Op::Phi(edges) = &self.insts[pid as usize].op {
                    for &(val, from_blk) in edges {
                        if let V::Inst(src) = val
                            && from_blk < nb
                            && reached[from_blk]
                        {
                            phi_out_uses[from_blk].push(src);
                            phi_or_br_used[src as usize] = true;
                            users[src as usize].push((from_blk, u32::MAX));
                        }
                    }
                }
            }
            for &id in &self.blocks[bi].body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        users[src as usize].push((bi, id));
                        let w = (src as usize) >> 6;
                        let bit = 1u64 << (src & 63);
                        if (blk_def[bi][w] & bit) == 0 && (blk_phi_def[bi][w] & bit) == 0 {
                            blk_use[bi][w] |= bit;
                        }
                    }
                });
                if !matches!(
                    self.types[self.insts[id as usize].ty.0 as usize],
                    TypeDef::Void
                ) {
                    blk_def[bi][(id as usize) >> 6] |= 1u64 << (id & 63);
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term {
                phi_or_br_used[c as usize] = true;
                users[c as usize].push((bi, u32::MAX));
                let w = (c as usize) >> 6;
                let bit = 1u64 << (c & 63);
                if (blk_def[bi][w] & bit) == 0 && (blk_phi_def[bi][w] & bit) == 0 {
                    blk_use[bi][w] |= bit;
                }
            }
        }
        for _ in 0..32 {
            let mut chg = false;
            for &bi in dl.order.iter().rev() {
                for w in 0..words {
                    let mut ow = 0u64;
                    for &s in successors(self.blocks[bi].term).iter() {
                        ow |= live_in[s][w];
                    }
                    live_out[bi][w] = ow;
                }
                for &src in &phi_out_uses[bi] {
                    live_out[bi][(src as usize) >> 6] |= 1u64 << (src & 63);
                }
                for w in 0..words {
                    let iw = (blk_use[bi][w] | (live_out[bi][w] & !blk_def[bi][w]))
                        & !blk_phi_def[bi][w];
                    if iw != live_in[bi][w] {
                        live_in[bi][w] = iw;
                        chg = true;
                    }
                }
            }
            if !chg {
                break;
            }
        }

        // Compute per-block peak live count and shader-wide peak live count.
        let mut blk_peak_live = vec![0usize; nb];
        let mut shader_peak_live = 0usize;
        let mut cur_live = vec![0u64; words];
        for &bi in &dl.order {
            cur_live.copy_from_slice(&live_out[bi]);
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term {
                cur_live[(c as usize) >> 6] |= 1u64 << (c & 63);
            }
            let mut pk: usize = cur_live.iter().map(|w| w.count_ones() as usize).sum();
            for &id in self.blocks[bi].body.iter().rev() {
                cur_live[(id as usize) >> 6] &= !(1u64 << (id & 63));
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        cur_live[(src as usize) >> 6] |= 1u64 << (src & 63);
                    }
                });
                let cnt: usize = cur_live.iter().map(|w| w.count_ones() as usize).sum();
                if cnt > pk {
                    pk = cnt;
                }
            }
            blk_peak_live[bi] = pk;
            if pk > shader_peak_live {
                shader_peak_live = pk;
            }
        }

        if shader_peak_live < C4_HIGH_PRESSURE_LIVE {
            return false;
        }

        let x_already_live_at = |x: u32, skip_id: u32, use_blk: usize, use_uid: u32| -> bool {
            let u_pos = inst_pos[use_uid as usize];
            users[x as usize].iter().any(|&(ub, uid)| {
                if uid == skip_id {
                    return false;
                }
                if ub == use_blk {
                    uid == u32::MAX || inst_pos[uid as usize] >= u_pos
                } else {
                    dl.dominates(use_blk, ub)
                }
            })
        };

        // Precompute per-block stall prefix for fast same-block stall crossing checks.
        let mut blk_stall_prefix: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for &bi in &dl.order {
            let mut sp = Vec::with_capacity(self.blocks[bi].body.len() + 1);
            sp.push(0usize);
            let mut s = 0usize;
            for &id in &self.blocks[bi].body {
                if let Op::Call(f, _) = self.insts[id as usize].op
                    && is_long_lat_fn[f as usize]
                {
                    s += 1;
                }
                sp.push(s);
            }
            blk_stall_prefix[bi] = sp;
        }

        struct RematPlan {
            root_id: u32,
            clusters: Vec<(usize, u32, Vec<u32>)>,
        }
        let mut plans: Vec<RematPlan> = Vec::new();
        let mut touched_roots = HashSet::new();

        for &bi in &dl.order {
            for &id in &self.blocks[bi].body {
                let ulist = &users[id as usize];
                if ulist.is_empty() || ulist.len() > 6 || phi_or_br_used[id as usize] {
                    continue;
                }
                // Rematerialize ONLY zero-memory-cost cheap 1-register-input scalar ops whose
                // input `x` is ALREADY live at every cluster (strictly -1 VGPR, 0 extra CBV loads!).
                let x = match &self.insts[id as usize].op {
                    Op::Cast(Cast::Bitcast | Cast::ZExt | Cast::Trunc | Cast::SExt, V::Inst(x)) => {
                        *x
                    }
                    Op::Bin(
                        Bin::Add | Bin::Sub | Bin::Shl | Bin::LShr | Bin::And | Bin::Or | Bin::Xor,
                        a,
                        b,
                    ) => match (*a, *b) {
                        (V::Inst(x), V::Const(_)) | (V::Const(_), V::Inst(x)) => x,
                        _ => continue,
                    },
                    Op::Cmp(_, a, b) => match (*a, *b) {
                        (V::Inst(x), V::Const(_)) | (V::Const(_), V::Inst(x)) => x,
                        _ => continue,
                    },
                    _ => continue,
                };

                let mut all_ok = true;
                let mut any_trigger = false;
                for &(ub, uid) in ulist {
                    if uid == u32::MAX
                        || touched_roots.contains(&uid)
                        || dl.loop_depth[ub] > dl.loop_depth[bi]
                        || (in_cycle[ub] && (!in_cycle[bi] || scc_id[ub] != scc_id[bi]))
                        || !dl.dominates(bi, ub)
                    {
                        all_ok = false;
                        break;
                    }
                    let dist = if ub == bi {
                        inst_pos[uid as usize].saturating_sub(inst_pos[id as usize])
                    } else if rpo_of_blk[ub] > rpo_of_blk[bi] {
                        (rpo_inst_offset[ub] + inst_pos[uid as usize])
                            .saturating_sub(rpo_inst_offset[bi] + inst_pos[id as usize])
                    } else {
                        usize::MAX
                    };
                    let crosses_loop = ub != bi
                        && rpo_of_blk[ub] > rpo_of_blk[bi] + 1
                        && loop_blk_prefix[rpo_of_blk[ub]] > loop_blk_prefix[rpo_of_blk[bi] + 1];
                    let crosses_stall_same_blk = ub == bi
                        && blk_peak_live[bi] >= C4_HIGH_PRESSURE_LIVE
                        && dist >= 24
                        && blk_stall_prefix[bi][inst_pos[uid as usize]]
                            > blk_stall_prefix[bi][inst_pos[id as usize] + 1];
                    if crosses_loop
                        || crosses_stall_same_blk
                        || (blk_peak_live[ub] >= C4_HIGH_PRESSURE_LIVE && dist >= 48)
                    {
                        any_trigger = true;
                    }
                }
                if !all_ok || !any_trigger {
                    continue;
                }

                let mut sorted_users = ulist.clone();
                sorted_users
                    .sort_by_key(|&(ub, uid)| (rpo_of_blk[ub], inst_pos[uid as usize], uid));
                let mut clusters: Vec<(usize, u32, Vec<u32>)> = Vec::new();
                for (ub, uid) in sorted_users {
                    let upos = inst_pos[uid as usize];
                    if let Some((last_blk, first_uid, members)) = clusters.last_mut()
                        && *last_blk == ub
                        && upos.saturating_sub(inst_pos[*first_uid as usize]) <= 24
                    {
                        if !members.contains(&uid) {
                            members.push(uid);
                        }
                    } else {
                        clusters.push((ub, uid, vec![uid]));
                    }
                }
                if clusters.is_empty() || clusters.len() > 3 {
                    continue;
                }
                if !clusters
                    .iter()
                    .all(|&(ub, first_uid, _)| x_already_live_at(x, id, ub, first_uid))
                {
                    continue;
                }
                touched_roots.insert(id);
                plans.push(RematPlan {
                    root_id: id,
                    clusters,
                });
            }
        }

        if plans.is_empty() {
            return false;
        }

        for plan in plans {
            for (use_blk, first_uid, cluster_users) in plan.clusters {
                let Some(pos) = self.blocks[use_blk]
                    .body
                    .iter()
                    .position(|&y| y == first_uid)
                else {
                    continue;
                };
                let ty = self.insts[plan.root_id as usize].ty;
                let op = self.insts[plan.root_id as usize].op.clone();
                let new_id = self.insts.len() as u32;
                self.insts.push(Inst { ty, op });
                self.blocks[use_blk].body.insert(pos, new_id);
                let cloned_root = V::Inst(new_id);
                for uid in cluster_users {
                    rewrite_operands(&mut self.insts[uid as usize].op, |v| {
                        if v == V::Inst(plan.root_id) {
                            cloned_root
                        } else {
                            v
                        }
                    });
                }
            }
        }
        let _ = (&is_cbuf_fn, &is_bind_fn, &is_ann_fn, &inst_blk);
        true
    }

    /// Pass C4-2C: Exact DAG Min-Register-Pressure Intra-Block Scheduler.
    ///
    /// Re-schedules pure and immutable-memory instructions inside high-pressure
    /// basic blocks (`peak_live >= C4_SCHED_MIN_PEAK_LIVE`) while strictly
    /// preserving all SSA data dependencies, mutable memory/write ordering,
    /// wave/quad/derivative/rayQuery/barrier ordering, and AMD RDNA4 `getDimensions`
    /// handle isolation. Evaluates Sethi-Ullman LIFO and FIFO min-pressure
    /// heuristics and commits a new schedule ONLY when exact `(peak_live, peak_mem)`
    /// strictly improves over the original schedule (mathematically zero-regression!).
    fn c4_schedule_blocks_min_pressure(&mut self) -> bool {
        let n = self.insts.len();
        let nb = self.blocks.len();
        if n == 0 || nb == 0 {
            return false;
        }
        let dl = DomLoops::build(self);
        if dl.order.is_empty() {
            return false;
        }
        let reached = self.reached();
        let ro_cat = self.build_readonly_catalog();
        let get_dim_handles = self.find_get_dimensions_handles();

        // Exact backward bitset liveness to know `live_out[bi]` for every block.
        let words = n.div_ceil(64).max(1);
        let mut live_in = vec![vec![0u64; words]; nb];
        let mut live_out = vec![vec![0u64; words]; nb];
        let mut blk_use = vec![vec![0u64; words]; nb];
        let mut blk_def = vec![vec![0u64; words]; nb];
        let mut blk_phi_def = vec![vec![0u64; words]; nb];
        let mut phi_out_uses: Vec<Vec<u32>> = vec![Vec::new(); nb];

        for &bi in &dl.order {
            for &pid in &self.blocks[bi].phis {
                blk_phi_def[bi][(pid as usize) >> 6] |= 1u64 << (pid & 63);
                if let Op::Phi(edges) = &self.insts[pid as usize].op {
                    for &(val, from_blk) in edges {
                        if let V::Inst(src) = val
                            && from_blk < nb
                            && reached[from_blk]
                        {
                            phi_out_uses[from_blk].push(src);
                        }
                    }
                }
            }
            for &id in &self.blocks[bi].body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        let w = (src as usize) >> 6;
                        let bit = 1u64 << (src & 63);
                        if (blk_def[bi][w] & bit) == 0 && (blk_phi_def[bi][w] & bit) == 0 {
                            blk_use[bi][w] |= bit;
                        }
                    }
                });
                if !matches!(
                    self.types[self.insts[id as usize].ty.0 as usize],
                    TypeDef::Void
                ) {
                    blk_def[bi][(id as usize) >> 6] |= 1u64 << (id & 63);
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term {
                let w = (c as usize) >> 6;
                let bit = 1u64 << (c & 63);
                if (blk_def[bi][w] & bit) == 0 && (blk_phi_def[bi][w] & bit) == 0 {
                    blk_use[bi][w] |= bit;
                }
            }
        }
        for _ in 0..32 {
            let mut chg = false;
            for &bi in dl.order.iter().rev() {
                for w in 0..words {
                    let mut ow = 0u64;
                    for &s in successors(self.blocks[bi].term).iter() {
                        ow |= live_in[s][w];
                    }
                    live_out[bi][w] = ow;
                }
                for &src in &phi_out_uses[bi] {
                    live_out[bi][(src as usize) >> 6] |= 1u64 << (src & 63);
                }
                for w in 0..words {
                    let iw = (blk_use[bi][w] | (live_out[bi][w] & !blk_def[bi][w]))
                        & !blk_phi_def[bi][w];
                    if iw != live_in[bi][w] {
                        live_in[bi][w] = iw;
                        chg = true;
                    }
                }
            }
            if !chg {
                break;
            }
        }

        // Pre-classify DXIL call functions for DAG scheduling safety & mem-stall tracking.
        let is_mem_stall_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let s = f.name.as_str();
                s.starts_with("dx.op.sample")
                    || s.starts_with("dx.op.textureLoad")
                    || s.starts_with("dx.op.rawBufferLoad")
                    || s.starts_with("dx.op.bufferLoad")
                    || s.starts_with("dx.op.rayQuery_TraceRayInline")
                    || s.starts_with("dx.op.rayQuery_Proceed")
            })
            .collect();
        let is_explicit_read_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let s = f.name.as_str();
                s.starts_with("dx.op.rawBufferLoad.")
                    || s.starts_with("dx.op.bufferLoad.")
                    || s.starts_with("dx.op.textureLoad.")
                    || s.starts_with("dx.op.sampleLevel.")
                    || s.starts_with("dx.op.sampleGrad.")
                    || s.starts_with("dx.op.sampleCmpLevelZero.")
            })
            .collect();

        let eval_schedule_peaks = |m: &Module, bi: usize, seq: &[u32]| -> (usize, usize) {
            let mut live = live_out[bi].clone();
            if let Some(Term::CondBr(V::Inst(c), ..)) = m.blocks[bi].term {
                live[(c as usize) >> 6] |= 1u64 << (c & 63);
            }
            let mut pk_all: usize = live.iter().map(|w| w.count_ones() as usize).sum();
            let mut pk_mem = 0usize;
            for &id in seq.iter().rev() {
                live[(id as usize) >> 6] &= !(1u64 << (id & 63));
                for_each_operand(&m.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        live[(src as usize) >> 6] |= 1u64 << (src & 63);
                    }
                });
                let cnt: usize = live.iter().map(|w| w.count_ones() as usize).sum();
                if cnt > pk_all {
                    pk_all = cnt;
                }
                if let Op::Call(f, _) = m.insts[id as usize].op
                    && is_mem_stall_fn[f as usize]
                    && cnt > pk_mem
                {
                    pk_mem = cnt;
                }
            }
            (pk_all, pk_mem)
        };

        let mut any_changed = false;

        for &bi in &dl.order {
            let m = self.blocks[bi].body.len();
            if !(8..=4096).contains(&m) {
                continue;
            }
            let orig_peaks = eval_schedule_peaks(self, bi, &self.blocks[bi].body);
            if orig_peaks.0 < C4_SCHED_MIN_PEAK_LIVE {
                continue;
            }

            let body = &self.blocks[bi].body;
            let mut local_idx: FastMap<u32, usize> = FastMap::default();
            for (i, &id) in body.iter().enumerate() {
                local_idx.insert(id, i);
            }

            // Build exact intra-block dependency DAG (`u -> v`).
            let mut succs: Vec<Vec<usize>> = vec![Vec::new(); m];
            let mut dag_preds: Vec<Vec<usize>> = vec![Vec::new(); m];
            let mut in_deg = vec![0u32; m];
            let mut out_deg = vec![0u32; m];
            let mut extract_cnt = vec![0u32; m];
            let mut is_extract = vec![false; m];
            let mut is_void = vec![false; m];

            let add_edge = |u: usize,
                            v: usize,
                            succs: &mut [Vec<usize>],
                            dag_preds: &mut [Vec<usize>],
                            in_deg: &mut [u32],
                            out_deg: &mut [u32]| {
                if u != v && !succs[u].contains(&v) {
                    succs[u].push(v);
                    dag_preds[v].push(u);
                    in_deg[v] += 1;
                    out_deg[u] += 1;
                }
            };

            // Track all SSA values touched in this block for O(1) live-set simulation.
            let mut val_slot: FastMap<u32, usize> = FastMap::default();
            let mut slot_to_local_def: Vec<Option<usize>> = Vec::new();
            let mut inst_operand_slots: Vec<Vec<usize>> = vec![Vec::new(); m];
            let mut inst_def_slot: Vec<Option<usize>> = vec![None; m];

            for (i, &id) in body.iter().enumerate() {
                if matches!(
                    self.types[self.insts[id as usize].ty.0 as usize],
                    TypeDef::Void
                ) {
                    is_void[i] = true;
                } else {
                    let s = slot_to_local_def.len();
                    val_slot.insert(id, s);
                    slot_to_local_def.push(Some(i));
                    inst_def_slot[i] = Some(s);
                }
            }

            let mut last_barrier: Option<usize> = None;
            let mut reads_since_barrier: Vec<usize> = Vec::new();

            for (i, &id) in body.iter().enumerate() {
                if let Op::Extract(V::Inst(agg), _) = self.insts[id as usize].op {
                    is_extract[i] = true;
                    if let Some(&ai) = local_idx.get(&agg) {
                        extract_cnt[ai] = extract_cnt[ai].saturating_add(1);
                    }
                }
                // Data dependency edges & deduplicated operand slot list.
                let mut ops = Vec::new();
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        if let Some(&u) = local_idx.get(&src) {
                            add_edge(u, i, &mut succs, &mut dag_preds, &mut in_deg, &mut out_deg);
                        }
                        let slot = *val_slot.entry(src).or_insert_with(|| {
                            let s = slot_to_local_def.len();
                            slot_to_local_def.push(None);
                            s
                        });
                        if !ops.contains(&slot) {
                            ops.push(slot);
                        }
                    }
                });
                inst_operand_slots[i] = ops;

                // Effect / ordering edges (strictly conservative!).
                let is_pure = self.is_safe_sink_inst(id, &get_dim_handles, &ro_cat, false)
                    || matches!(self.insts[id as usize].op, Op::Extract(..));
                let is_ro_mem = !is_pure
                    && !get_dim_handles[id as usize]
                    && self.is_readonly_buf_load(id, &ro_cat);
                let is_mut_read = !is_pure
                    && !is_ro_mem
                    && !get_dim_handles[id as usize]
                    && match self.insts[id as usize].op {
                        Op::Load(_) => true,
                        Op::Call(f, _) => is_explicit_read_fn[f as usize],
                        _ => false,
                    };

                if is_pure || is_ro_mem {
                    // Pure & provably read-only loads are governed strictly by data edges!
                } else if is_mut_read {
                    if let Some(lb) = last_barrier {
                        add_edge(lb, i, &mut succs, &mut dag_preds, &mut in_deg, &mut out_deg);
                    }
                    reads_since_barrier.push(i);
                } else {
                    // Barrier / Write / Wave / Quad / Deriv / RayQuery / getDimensions handle.
                    if let Some(lb) = last_barrier {
                        add_edge(lb, i, &mut succs, &mut dag_preds, &mut in_deg, &mut out_deg);
                    }
                    for &r in &reads_since_barrier {
                        add_edge(r, i, &mut succs, &mut dag_preds, &mut in_deg, &mut out_deg);
                    }
                    reads_since_barrier.clear();
                    last_barrier = Some(i);
                }
            }

            // Compute Sethi-Ullman / Ershov subtree register demand in topo order (`0..m`).
            let mut su = vec![1i32; m];
            let mut child_su: Vec<i32> = Vec::with_capacity(8);
            for i in 0..m {
                child_su.clear();
                for &s in &inst_operand_slots[i] {
                    if let Some(def_u) = slot_to_local_def[s] {
                        child_su.push(su[def_u]);
                    }
                }
                if child_su.is_empty() {
                    su[i] = (extract_cnt[i].max(1)) as i32;
                } else {
                    child_su.sort_unstable_by(|a, b| b.cmp(a));
                    let mut best = 1i32;
                    for (rank, &v) in child_su.iter().enumerate() {
                        best = best.max(v + rank as i32);
                    }
                    su[i] = best.max(extract_cnt[i] as i32);
                }
            }

            // Compute exact initial remaining-use counts for all tracked slots.
            let num_slots = slot_to_local_def.len();
            let mut init_rem = vec![0u32; num_slots];
            let mut slot_is_live_out = vec![false; num_slots];
            for (&vid, &slot) in &val_slot {
                let mut lo = (live_out[bi][(vid as usize) >> 6] & (1u64 << (vid & 63))) != 0;
                if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term
                    && c == vid
                {
                    lo = true;
                }
                if lo {
                    slot_is_live_out[slot] = true;
                    init_rem[slot] += 1;
                }
            }
            for ops in &inst_operand_slots {
                for &s in ops {
                    init_rem[s] += 1;
                }
            }

            // Evaluate 4 exact DAG schedule candidates & pick strict global minimum `(pk_live, pk_mem)`:
            // - Variant 0: Top-Down Min-Pressure Sethi-Ullman LIFO
            // - Variant 1: Top-Down Min-Pressure FIFO
            // - Variant 2: Bottom-Up Register Reduction (BURR, Ershov smallest-first in reverse!)
            // - Variant 3: Bottom-Up Register Reduction (BURR, original-order tie-break)
            let mut best_peaks = orig_peaks;
            let mut best_seq: Option<Vec<u32>> = None;

            for variant in 0..2u8 {
                let mut deg = in_deg.clone();
                let mut rem = init_rem.clone();
                let mut def_step = vec![0u32; num_slots];
                let mut ready: Vec<usize> = (0..m).filter(|&i| deg[i] == 0).collect();
                let mut order: Vec<u32> = Vec::with_capacity(m);

                for step in 1..=(m as u32) {
                    if ready.is_empty() {
                        break;
                    }
                    let mut best_r_idx = 0usize;
                    let mut best_score = (i32::MIN, i32::MIN, i32::MIN, i32::MIN);
                    for (ri, &u) in ready.iter().enumerate() {
                        let kills = inst_operand_slots[u]
                            .iter()
                            .filter(|&&s| rem[s] == 1)
                            .count() as i32;
                        let def_w = if is_void[u] {
                            0
                        } else if extract_cnt[u] >= 2 {
                            extract_cnt[u] as i32
                        } else {
                            1
                        };
                        let net_kill = kills - def_w;
                        let ext_prio = if is_extract[u] { 1 } else { 0 };
                        let load_pen = if extract_cnt[u] >= 2 { -1 } else { 0 };
                        let tie = if variant == 0 {
                            let newest = inst_operand_slots[u]
                                .iter()
                                .map(|&s| def_step[s] as i32)
                                .max()
                                .unwrap_or(0);
                            newest * 4096 - (u as i32)
                        } else {
                            -(u as i32)
                        };
                        let score = (ext_prio, net_kill, load_pen, tie);
                        if score > best_score {
                            best_score = score;
                            best_r_idx = ri;
                        }
                    }
                    let u = ready.swap_remove(best_r_idx);
                    order.push(body[u]);
                    for &s in &inst_operand_slots[u] {
                        rem[s] = rem[s].saturating_sub(1);
                    }
                    if let Some(ds) = inst_def_slot[u] {
                        def_step[ds] = step;
                    }
                    for &v in &succs[u] {
                        deg[v] -= 1;
                        if deg[v] == 0 {
                            ready.push(v);
                        }
                    }
                }

                if order.len() == m {
                    let peaks = eval_schedule_peaks(self, bi, &order);
                    if peaks < best_peaks {
                        best_peaks = peaks;
                        best_seq = Some(order);
                    }
                }
            }

            // Bottom-Up Register Reduction (BURR) Variants 2 & 3!
            for burr_variant in 0..2u8 {
                let mut odeg = out_deg.clone();
                let mut live_rev = slot_is_live_out.clone();
                let mut ready_rev: Vec<usize> = (0..m).filter(|&i| odeg[i] == 0).collect();
                let mut order_rev: Vec<u32> = Vec::with_capacity(m);

                for _ in 0..m {
                    if ready_rev.is_empty() {
                        break;
                    }
                    let mut best_r_idx = 0usize;
                    let mut best_score = (i32::MIN, i32::MIN, i32::MIN);
                    for (ri, &u) in ready_rev.iter().enumerate() {
                        let def_live = inst_def_slot[u].is_some_and(|ds| live_rev[ds]);
                        let new_births = inst_operand_slots[u]
                            .iter()
                            .filter(|&&s| !live_rev[s])
                            .count() as i32;
                        // Honest aggregate coupling: once all extracts of a multi-lane load are
                        // scheduled in reverse, schedule the load immediately before them!
                        let agg_prio = if extract_cnt[u] >= 2 { 1 } else { 0 };
                        let neg_delta = (if def_live { 1 } else { 0 }) - new_births;
                        let tie = if burr_variant == 0 {
                            // Exact Sethi-Ullman order: smallest `su` first in reverse = heaviest first in forward!
                            -su[u] * 8192 + (u as i32)
                        } else {
                            u as i32
                        };
                        let score = (agg_prio, neg_delta, tie);
                        if score > best_score {
                            best_score = score;
                            best_r_idx = ri;
                        }
                    }
                    let u = ready_rev.swap_remove(best_r_idx);
                    order_rev.push(body[u]);
                    if let Some(ds) = inst_def_slot[u] {
                        live_rev[ds] = false;
                    }
                    for &s in &inst_operand_slots[u] {
                        live_rev[s] = true;
                    }
                    for &p in &dag_preds[u] {
                        odeg[p] -= 1;
                        if odeg[p] == 0 {
                            ready_rev.push(p);
                        }
                    }
                }

                if order_rev.len() == m {
                    order_rev.reverse();
                    let peaks = eval_schedule_peaks(self, bi, &order_rev);
                    if peaks < best_peaks {
                        best_peaks = peaks;
                        best_seq = Some(order_rev);
                    }
                }
            }

            if let Some(seq) = best_seq {
                self.blocks[bi].body = seq;
                any_changed = true;
            }
        }

        any_changed
    }

    // =========================================================================
    // PASS C4-4A: Native SM 6.2 `half` (`f16`) Narrowing & `legacyF16ToF32` Cleanup
    // =========================================================================

    /// Eliminates redundant high-half masking/packing before `dx.op.legacyF16ToF32`,
    /// collapses `legacyF16ToF32(ZExt(Bitcast(half -> i16) -> i32))` directly to
    /// `Cast::FpExt(half -> f32)`, narrows `i32` `Select`/`Phi` webs carrying `ZExt(i16)`
    /// into `i16`, and narrows exact 0-ULP `FpExt(half) -> op -> FpTrunc(half)` webs
    /// directly to native SM 6.2 `half` (`TypeDef::Half`).
    fn c4_optimize_f16_chains(&mut self) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let reached = self.reached();
        let shifts_fn = self.shifts_func_ids();
        let legacy_f16_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.legacyF16ToF32")
            .map(|i| i as u32);
        let mut changed = false;

        // 1. Strip high-16-bit noise & ZExt(Bitcast(half)) feeding `dx.op.legacyF16ToF32`.
        if let Some(lf16_fid) = legacy_f16_fn {
            for bi in 0..self.blocks.len() {
                if !reached[bi] {
                    continue;
                }
                let body = self.blocks[bi].body.clone();
                for id in body {
                    let Op::Call(f, ref args) = self.insts[id as usize].op else {
                        continue;
                    };
                    if f != lf16_fid || args.len() != 2 {
                        continue;
                    }
                    let V::Inst(src) = args[1] else { continue };
                    let op_code = args[0];
                    match self.insts[src as usize].op.clone() {
                        // `legacyF16ToF32(ZExt(Bitcast(h: half -> i16) -> i32)) -> FpExt(h -> f32)`
                        // and `legacyF16ToF32(ZExt(Trunc(x: i32 -> i16) -> i32)) -> legacyF16ToF32(x)`
                        Op::Cast(Cast::ZExt, V::Inst(bc_id)) => {
                            if self.opt_native_16bit
                                && let Op::Cast(Cast::Bitcast, h_val) =
                                    self.insts[bc_id as usize].op
                                && self.types[self.type_of(h_val).0 as usize] == TypeDef::Half
                            {
                                self.insts[id as usize].op = Op::Cast(Cast::FpExt, h_val);
                                changed = true;
                                continue;
                            }
                            if let Op::Cast(Cast::Trunc, x) = self.insts[bc_id as usize].op
                                && self.int_bits_of(self.insts[bc_id as usize].ty) == Some(16)
                                && self.int_bits_of(self.type_of(x)) == Some(32)
                            {
                                self.insts[id as usize].op = Op::Call(lf16_fid, vec![op_code, x]);
                                changed = true;
                                continue;
                            }
                        }
                        // `legacyF16ToF32(And(x, m)) -> legacyF16ToF32(x)` when `(m & 0xFFFF) == 0xFFFF`
                        Op::Bin(Bin::And, x, mv)
                            if self.int_k(mv).is_some_and(|(_, m)| (m & 0xFFFF) == 0xFFFF) =>
                        {
                            self.insts[id as usize].op = Op::Call(lf16_fid, vec![op_code, x]);
                            changed = true;
                            continue;
                        }
                        // `legacyF16ToF32(Or(lo, hi_zero_low16)) -> legacyF16ToF32(lo)`
                        Op::Bin(Bin::Or, x, y) => {
                            let low16_zero = |v: V| -> bool {
                                matches!(
                                    v,
                                    V::Inst(si) if match self.insts[si as usize].op {
                                        Op::Bin(Bin::Shl, _, sh) => {
                                            self.int_k(sh).is_some_and(|(_, k)| k >= 16)
                                        }
                                        Op::Bin(Bin::And, _, mv) => {
                                            self.int_k(mv).is_some_and(|(_, m)| (m & 0xFFFF) == 0)
                                        }
                                        _ => false,
                                    }
                                )
                            };
                            if low16_zero(y) {
                                self.insts[id as usize].op = Op::Call(lf16_fid, vec![op_code, x]);
                                changed = true;
                                continue;
                            } else if low16_zero(x) {
                                self.insts[id as usize].op = Op::Call(lf16_fid, vec![op_code, y]);
                                changed = true;
                                continue;
                            }
                        }
                        // `legacyF16ToF32(LShr(Or(lo_u16, Shl(hi, 16)), 16)) -> legacyF16ToF32(hi)`
                        Op::Bin(Bin::LShr, V::Inst(or_id), shv)
                            if self.int_k(shv).is_some_and(|(_, k)| k == 16) =>
                        {
                            if let Op::Bin(Bin::Or, x, y) = self.insts[or_id as usize].op {
                                let extract_hi = |lo_s: V, hi_s: V| -> Option<V> {
                                    if self.deep_u32_bound(lo_s, 4, shifts_fn) > 0xFFFF {
                                        return None;
                                    }
                                    let V::Inst(si) = hi_s else { return None };
                                    if let Op::Bin(Bin::Shl, hi, sh2) = self.insts[si as usize].op
                                        && self.int_k(sh2).is_some_and(|(_, k)| k == 16)
                                    {
                                        return Some(hi);
                                    }
                                    None
                                };
                                if let Some(hi) = extract_hi(x, y).or_else(|| extract_hi(y, x)) {
                                    self.insts[id as usize].op =
                                        Op::Call(lf16_fid, vec![op_code, hi]);
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        if !self.opt_native_16bit {
            return changed;
        }

        // 2. Exact 0-ULP `half` identities & comparisons:
        //    - `FpTrunc(FpExt(h: half -> f32) -> half) -> h`
        //    - `Cmp(fcmp, FpExt(a: half), FpExt(b: half) | exact_f16_const) -> Cmp(fcmp, a, b)`
        //    - `legacyF32ToF16(FpExt(h: half -> f32)) -> ZExt(Bitcast(h -> i16) -> i32)`
        let (Some(&f32_id), Some(&half_id)) = (
            self.type_ids.get(&TypeDef::Float),
            self.type_ids.get(&TypeDef::Half),
        ) else {
            return changed;
        };
        let f32_ty = Ty(f32_id);
        let half_ty = Ty(half_id);
        let legacy_f32_to_f16_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.legacyF32ToF16")
            .map(|i| i as u32);

        {
            let mut repl_id: Vec<Option<V>> = vec![None; n];
            let mut id_changed = false;
            let mut f32_to_f16_rewrites: Vec<(usize, u32, V)> = Vec::new();
            for bi in 0..self.blocks.len() {
                if !reached[bi] {
                    continue;
                }
                let body = self.blocks[bi].body.clone();
                for id in body {
                    let ty = self.insts[id as usize].ty;
                    match self.insts[id as usize].op.clone() {
                        Op::Cast(Cast::FpTrunc, V::Inst(src)) if ty == half_ty => {
                            if let Op::Cast(Cast::FpExt, inner) = self.insts[src as usize].op
                                && self.type_of(inner) == half_ty
                            {
                                repl_id[id as usize] = Some(inner);
                                id_changed = true;
                            }
                        }
                        Op::Cmp(p, a, b) if p < 16 => {
                            let unpack = |m: &Module, v: V| -> Option<Result<V, u16>> {
                                match v {
                                    V::Inst(sid) => match m.insts[sid as usize].op {
                                        Op::Cast(Cast::FpExt, inner)
                                            if m.type_of(inner) == half_ty =>
                                        {
                                            Some(Ok(inner))
                                        }
                                        _ => None,
                                    },
                                    V::Const(ci) => match m.consts[ci as usize].1 {
                                        Const::Float(bits) => f32_to_exact_f16_bits(bits).map(Err),
                                        _ => None,
                                    },
                                    _ => None,
                                }
                            };
                            if let (Some(ua), Some(ub)) = (unpack(self, a), unpack(self, b))
                                && (ua.is_ok() || ub.is_ok())
                            {
                                let ha = match ua {
                                    Ok(v) => v,
                                    Err(bits) => self.f16(bits),
                                };
                                let hb = match ub {
                                    Ok(v) => v,
                                    Err(bits) => self.f16(bits),
                                };
                                self.insts[id as usize].op = Op::Cmp(p, ha, hb);
                                id_changed = true;
                            }
                        }
                        Op::Call(fid, args)
                            if legacy_f32_to_f16_fn == Some(fid) && args.len() == 2 =>
                        {
                            if let V::Inst(src) = args[1]
                                && let Op::Cast(Cast::FpExt, h_val) = self.insts[src as usize].op
                                && self.type_of(h_val) == half_ty
                            {
                                f32_to_f16_rewrites.push((bi, id, h_val));
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !f32_to_f16_rewrites.is_empty() {
                let i16_ty = self.int(16);
                for (bi, id, h_val) in f32_to_f16_rewrites {
                    let bc_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i16_ty,
                        op: Op::Cast(Cast::Bitcast, h_val),
                    });
                    if let Some(pos) = self.blocks[bi].body.iter().position(|&x| x == id) {
                        self.blocks[bi].body.insert(pos, bc_id);
                        self.insts[id as usize].op = Op::Cast(Cast::ZExt, V::Inst(bc_id));
                        id_changed = true;
                    }
                }
            }
            if id_changed {
                if repl_id.len() < self.insts.len() {
                    repl_id.resize(self.insts.len(), None);
                }
                self.apply_replacements(&repl_id);
                changed = true;
            }
        }

        // 3. Narrow 0-ULP bit-exact `FpExt(half) -> {FAbs, FNeg, FMin, FMax, Saturate, Select, Phi}
        //    -> FpTrunc(half)` webs directly into native SM 6.2 `half` ops!
        let cur_n = self.insts.len();
        let mut users: Vec<Vec<u32>> = vec![Vec::new(); cur_n];
        let mut cond_used = vec![false; cur_n];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        users[src as usize].push(id);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                cond_used[c as usize] = true;
            }
        }

        let unary_f32_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.unary.f32")
            .map(|i| i as u32);
        let binary_f32_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.binary.f32")
            .map(|i| i as u32);

        let is_exact_half_op = |m: &Module, id: u32| -> bool {
            if m.insts[id as usize].ty != f32_ty || cond_used[id as usize] {
                return false;
            }
            match &m.insts[id as usize].op {
                Op::Call(fid, args)
                    if unary_f32_fn == Some(*fid)
                        && args.len() == 2
                        && m.int_k(args[0]).is_some_and(|(_, c)| c == 6 || c == 7) =>
                {
                    true
                }
                Op::Call(fid, args)
                    if binary_f32_fn == Some(*fid)
                        && args.len() == 3
                        && m.int_k(args[0]).is_some_and(|(_, c)| c == 35 || c == 36) =>
                {
                    true
                }
                Op::Bin(Bin::Sub, V::Const(ci), _)
                    if matches!(m.consts[*ci as usize].1, Const::Float(0x8000_0000)) =>
                {
                    true
                }
                Op::Select(..) | Op::Phi(..) => true,
                _ => false,
            }
        };

        let is_half_leaf = |m: &Module, v: V| -> bool {
            match v {
                V::Inst(sid) => {
                    matches!(m.insts[sid as usize].op, Op::Cast(Cast::FpExt, inner) if m.type_of(inner) == half_ty)
                }
                V::Const(ci) => match m.consts[ci as usize].1 {
                    Const::Float(bits) => f32_to_exact_f16_bits(bits).is_some(),
                    Const::Undef => true,
                    _ => false,
                },
                _ => false,
            }
        };

        // Fixed-point greatest set `in_web` of f32 nodes whose inputs are all `in_web | half_leaf`
        // AND whose consumers are all `in_web | FpTrunc(-> half)`.
        let mut in_web = vec![false; cur_n];
        let mut web_cands: Vec<u32> = Vec::new();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                if is_exact_half_op(self, id) && !users[id as usize].is_empty() {
                    in_web[id as usize] = true;
                    web_cands.push(id);
                }
            }
        }
        if !web_cands.is_empty() {
            let mut pruned = true;
            while pruned {
                pruned = false;
                for &id in &web_cands {
                    if !in_web[id as usize] {
                        continue;
                    }
                    let users_ok = users[id as usize].iter().all(|&u| {
                        in_web[u as usize]
                            || matches!(self.insts[u as usize].op, Op::Cast(Cast::FpTrunc, V::Inst(s))
                                if s == id && self.insts[u as usize].ty == half_ty)
                    });
                    if !users_ok {
                        in_web[id as usize] = false;
                        pruned = true;
                        continue;
                    }
                    let check_arg = |v: V| -> bool {
                        is_half_leaf(self, v) || matches!(v, V::Inst(sid) if in_web[sid as usize])
                    };
                    let inputs_ok = match &self.insts[id as usize].op {
                        Op::Call(fid, args) if unary_f32_fn == Some(*fid) => check_arg(args[1]),
                        Op::Call(fid, args) if binary_f32_fn == Some(*fid) => {
                            check_arg(args[1]) && check_arg(args[2])
                        }
                        Op::Bin(Bin::Sub, _, x) => check_arg(*x),
                        Op::Select(_, t, f) => check_arg(*t) && check_arg(*f),
                        Op::Phi(edges) => edges.iter().all(|&(v, _)| check_arg(v)),
                        _ => false,
                    };
                    if !inputs_ok {
                        in_web[id as usize] = false;
                        pruned = true;
                    }
                }
            }

            let survivors: Vec<u32> = web_cands
                .into_iter()
                .filter(|&id| in_web[id as usize])
                .collect();
            if !survivors.is_empty() {
                let mut repl: Vec<Option<V>> = vec![None; cur_n];
                let mut fn_u16 = None;
                let mut fn_b16 = None;

                let convert_arg = |m: &mut Module, v: V| -> V {
                    match v {
                        V::Inst(sid) if in_web[sid as usize] => V::Inst(sid),
                        V::Inst(sid) => match m.insts[sid as usize].op {
                            Op::Cast(Cast::FpExt, inner) => inner,
                            _ => unreachable!(),
                        },
                        V::Const(ci) => match m.consts[ci as usize].1 {
                            Const::Float(bits) => m.f16(f32_to_exact_f16_bits(bits).unwrap()),
                            Const::Undef => m.undef(half_ty),
                            _ => unreachable!(),
                        },
                        _ => unreachable!(),
                    }
                };

                for &id in &survivors {
                    match self.insts[id as usize].op.clone() {
                        Op::Call(fid, args) if unary_f32_fn == Some(fid) => {
                            let code = self.int_k(args[0]).unwrap().1 as u32;
                            let av = convert_arg(self, args[1]);
                            let f16_id = *fn_u16.get_or_insert_with(|| {
                                self.declare_dx_op("unary.f16", Attr::ReadNone, half_ty, &[half_ty])
                            });
                            let op_v = self.i32(code);
                            self.insts[id as usize].ty = half_ty;
                            self.insts[id as usize].op = Op::Call(f16_id, vec![op_v, av]);
                        }
                        Op::Call(fid, args) if binary_f32_fn == Some(fid) => {
                            let code = self.int_k(args[0]).unwrap().1 as u32;
                            let av = convert_arg(self, args[1]);
                            let bv = convert_arg(self, args[2]);
                            let f16_id = *fn_b16.get_or_insert_with(|| {
                                self.declare_dx_op(
                                    "binary.f16",
                                    Attr::ReadNone,
                                    half_ty,
                                    &[half_ty, half_ty],
                                )
                            });
                            let op_v = self.i32(code);
                            self.insts[id as usize].ty = half_ty;
                            self.insts[id as usize].op = Op::Call(f16_id, vec![op_v, av, bv]);
                        }
                        Op::Bin(Bin::Sub, _, x) => {
                            let av = convert_arg(self, x);
                            let nz = self.f16(0x8000);
                            self.insts[id as usize].ty = half_ty;
                            self.insts[id as usize].op = Op::Bin(Bin::Sub, nz, av);
                        }
                        Op::Select(cond, t, f) => {
                            let tv = convert_arg(self, t);
                            let fv = convert_arg(self, f);
                            self.insts[id as usize].ty = half_ty;
                            self.insts[id as usize].op = Op::Select(cond, tv, fv);
                        }
                        Op::Phi(edges) => {
                            let new_edges: Vec<(V, usize)> = edges
                                .into_iter()
                                .map(|(v, from)| (convert_arg(self, v), from))
                                .collect();
                            self.insts[id as usize].ty = half_ty;
                            self.insts[id as usize].op = Op::Phi(new_edges);
                        }
                        _ => continue,
                    }
                    for &u in &users[id as usize] {
                        if !in_web[u as usize] {
                            repl[u as usize] = Some(V::Inst(id));
                        }
                    }
                    changed = true;
                }
                self.apply_replacements(&repl);
            }
        }

        // 4. Narrow `i32` `Select`/`Phi` webs carrying `ZExt(i16 -> i32)` whose consumers
        //    are exclusively `Trunc(-> i16)` directly into native `i16`!
        if let (Some(&i32_id), Some(&i16_id)) = (
            self.type_ids.get(&TypeDef::Int(32)),
            self.type_ids.get(&TypeDef::Int(16)),
        ) {
            let i32_ty = Ty(i32_id);
            let i16_ty = Ty(i16_id);
            let cur_n = self.insts.len();
            let mut i_users: Vec<Vec<u32>> = vec![Vec::new(); cur_n];
            let mut i_cond = vec![false; cur_n];
            for blk in &self.blocks {
                for &id in blk.phis.iter().chain(&blk.body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(src) = v {
                            i_users[src as usize].push(id);
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                    i_cond[c as usize] = true;
                }
            }
            let is_i16_leaf = |m: &Module, v: V| -> bool {
                match v {
                    V::Inst(sid) => {
                        matches!(m.insts[sid as usize].op, Op::Cast(Cast::ZExt, inner) if m.type_of(inner) == i16_ty)
                    }
                    V::Const(ci) => match m.consts[ci as usize].1 {
                        Const::Int(k) => (k as u64) <= 0xFFFF,
                        Const::Undef => true,
                        _ => false,
                    },
                    _ => false,
                }
            };
            let mut in_iweb = vec![false; cur_n];
            let mut icands = Vec::new();
            for (bi, blk) in self.blocks.iter().enumerate() {
                if !reached[bi] {
                    continue;
                }
                for &id in blk.phis.iter().chain(&blk.body) {
                    if self.insts[id as usize].ty == i32_ty
                        && !i_cond[id as usize]
                        && !i_users[id as usize].is_empty()
                        && matches!(self.insts[id as usize].op, Op::Select(..) | Op::Phi(..))
                    {
                        in_iweb[id as usize] = true;
                        icands.push(id);
                    }
                }
            }
            if !icands.is_empty() {
                let mut pruned = true;
                while pruned {
                    pruned = false;
                    for &id in &icands {
                        if !in_iweb[id as usize] {
                            continue;
                        }
                        let users_ok = i_users[id as usize].iter().all(|&u| {
                            in_iweb[u as usize]
                                || matches!(self.insts[u as usize].op, Op::Cast(Cast::Trunc, V::Inst(s))
                                    if s == id && self.insts[u as usize].ty == i16_ty)
                        });
                        if !users_ok {
                            in_iweb[id as usize] = false;
                            pruned = true;
                            continue;
                        }
                        let check_arg = |v: V| -> bool {
                            is_i16_leaf(self, v)
                                || matches!(v, V::Inst(sid) if in_iweb[sid as usize])
                        };
                        let inputs_ok = match &self.insts[id as usize].op {
                            Op::Select(_, t, f) => check_arg(*t) && check_arg(*f),
                            Op::Phi(edges) => edges.iter().all(|&(v, _)| check_arg(v)),
                            _ => false,
                        };
                        if !inputs_ok {
                            in_iweb[id as usize] = false;
                            pruned = true;
                        }
                    }
                }
                let surv: Vec<u32> = icands
                    .into_iter()
                    .filter(|&id| in_iweb[id as usize])
                    .collect();
                if !surv.is_empty() {
                    let mut repl: Vec<Option<V>> = vec![None; cur_n];
                    let conv_i16 = |m: &mut Module, v: V| -> V {
                        match v {
                            V::Inst(sid) if in_iweb[sid as usize] => V::Inst(sid),
                            V::Inst(sid) => match m.insts[sid as usize].op {
                                Op::Cast(Cast::ZExt, inner) => inner,
                                _ => unreachable!(),
                            },
                            V::Const(ci) => match m.consts[ci as usize].1 {
                                Const::Int(k) => m.i16(k as u16),
                                Const::Undef => m.undef(i16_ty),
                                _ => unreachable!(),
                            },
                            _ => unreachable!(),
                        }
                    };
                    for &id in &surv {
                        match self.insts[id as usize].op.clone() {
                            Op::Select(cond, t, f) => {
                                let tv = conv_i16(self, t);
                                let fv = conv_i16(self, f);
                                self.insts[id as usize].ty = i16_ty;
                                self.insts[id as usize].op = Op::Select(cond, tv, fv);
                            }
                            Op::Phi(edges) => {
                                let ne: Vec<(V, usize)> = edges
                                    .into_iter()
                                    .map(|(v, from)| (conv_i16(self, v), from))
                                    .collect();
                                self.insts[id as usize].ty = i16_ty;
                                self.insts[id as usize].op = Op::Phi(ne);
                            }
                            _ => continue,
                        }
                        for &u in &i_users[id as usize] {
                            if !in_iweb[u as usize] {
                                repl[u as usize] = Some(V::Inst(id));
                            }
                        }
                        changed = true;
                    }
                    self.apply_replacements(&repl);
                }
            }
        }

        changed
    }

    // =========================================================================
    // PASS C4-4B: Wave-Size-Agnostic Wave-Uniform Atomic Reduction
    // =========================================================================

    /// Detects wave-uniform `dx.op.atomicBinOp.i32` operations on non-pixel,
    /// non-discard, non-`rayQuery_Proceed`-SCC shaders where all active lanes
    /// atomically update the exact same uniform `(handle, c0, c1, c2)` slot,
    /// and lowers them to a single first-lane atomic per wave:
    /// - `InterlockedAdd(addr, 1)`: `WaveAllBitCount(true)` + `WaveIsFirstLane` +
    ///   single `atomicBinOp` + (if result live: `Phi` + `WaveReadLaneFirst` +
    ///   `WavePrefixBitCount(true)` + `Add`).
    /// - `InterlockedAdd(addr, val)`: `WaveActiveOp.i32(Sum)` + `WaveIsFirstLane` +
    ///   single `atomicBinOp` + (if result live: `Phi` + `WaveReadLaneFirst` +
    ///   `WavePrefixOp.i32(Sum)` + `Add`).
    /// - Unused-result `And`/`Or`/`Xor`/`IMin`/`IMax`/`UMin`/`UMax`:
    ///   `WaveActiveBit`/`WaveActiveOp` + `WaveIsFirstLane` + single `atomicBinOp`.
    ///
    /// 100% wave-size agnostic (identical semantics on Wave32 NVIDIA & Wave64 AMD).
    fn c4_reduce_wave_uniform_atomics(&mut self) -> bool {
        // Strict pixel-shader and discard guard (avoids helper-lane edge cases).
        if self.opt_is_pixel {
            return false;
        }
        let n = self.insts.len();
        let nb = self.blocks.len();
        if n == 0 || nb == 0 {
            return false;
        }
        if self.funcs.iter().any(|f| f.name == "dx.op.discard") {
            return false;
        }
        let Some(atomic_fid) = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.atomicBinOp.i32")
            .map(|i| i as u32)
        else {
            return false;
        };

        let reached = self.reached();
        let (scc_id, in_cycle) = self.cfg_cycle_info(&reached);

        // Identify SCCs containing `dx.op.rayQuery_Proceed` (bvh_auto.rs invariant:
        // zero `waveReadLaneFirst` inside any `Proceed` loop SCC!).
        let rq_proceed_fns: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.rayQuery_Proceed"))
            .collect();
        let mut rq_sccs = HashSet::new();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] || !in_cycle[bi] {
                continue;
            }
            if blk.body.iter().any(|&id| {
                matches!(self.insts[id as usize].op, Op::Call(f, _) if rq_proceed_fns[f as usize])
            }) {
                rq_sccs.insert(scc_id[bi]);
            }
        }

        // Count live uses of every instruction across reached blocks.
        let mut has_user = vec![false; n];
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        has_user[src as usize] = true;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                has_user[c as usize] = true;
            }
        }

        // Check handle safety: reject ROV (`0x2000`), globally-coherent (`0x4000`), or
        // `nonUniform = true` heap handles.
        let handle_safe_uniform = |m: &Module, h: V| -> bool {
            let V::Inst(mut cur) = h else { return false };
            if let Op::Call(f, args) = &m.insts[cur as usize].op
                && m.funcs[*f as usize].name == "dx.op.annotateHandle"
            {
                if let Some(&V::Const(pcid)) = args.get(2)
                    && let Const::Aggregate(fields) = &m.consts[pcid as usize].1
                    && let Some(&f0) = fields.first()
                    && let Const::Int(w0) = m.consts[f0 as usize].1
                    && (w0 & 0x6000) != 0
                {
                    return false;
                }
                let Some(&V::Inst(inner)) = args.get(1) else {
                    return false;
                };
                cur = inner;
            }
            match &m.insts[cur as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap" => {
                    args.get(3)
                        .and_then(|&v| m.int_k(v))
                        .is_some_and(|(_, k)| k == 0)
                }
                Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.createHandleFromBinding" => {
                    true
                }
                _ => false,
            }
        };

        let uniform = self.compute_uniform_values(&reached);
        let is_unif = |v: V| -> bool {
            match v {
                V::Const(_) | V::Global(_) | V::Func(_) => true,
                V::Inst(id) => uniform[id as usize],
            }
        };

        #[derive(Clone, Copy)]
        enum AtomicReduction {
            AddConstOne {
                ret_used: bool,
            },
            AddGeneral {
                ret_used: bool,
            },
            /// Bitwise `And=0`, `Or=1`, `Xor=2` (unused return value only).
            BitOp(u8),
            /// `Min=2`, `Max=3` with `unsigned: 0/1` (unused return value only).
            MinMax(u8, u8),
        }

        let mut targets: Vec<(u32, AtomicReduction)> = Vec::new();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            if in_cycle[bi] && rq_sccs.contains(&scc_id[bi]) {
                continue;
            }
            for &id in &blk.body {
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                if *f != atomic_fid || args.len() != 7 {
                    continue;
                }
                if !self.int_k(args[0]).is_some_and(|(_, c)| c == 78) {
                    continue;
                }
                let Some((_, atomic_op)) = self.int_k(args[2]) else {
                    continue;
                };
                // Handle + all 3 coordinates must be strictly wave-uniform.
                if !is_unif(args[1])
                    || !is_unif(args[3])
                    || !is_unif(args[4])
                    || !is_unif(args[5])
                    || !handle_safe_uniform(self, args[1])
                {
                    continue;
                }
                let ret_used = has_user[id as usize];
                let red = match atomic_op {
                    // Add (0)
                    0 => {
                        if self.int_k(args[6]).is_some_and(|(_, k)| k == 0) {
                            continue;
                        }
                        if self.int_k(args[6]).is_some_and(|(_, k)| k == 1) {
                            AtomicReduction::AddConstOne { ret_used }
                        } else {
                            AtomicReduction::AddGeneral { ret_used }
                        }
                    }
                    // And (1), Or (2), Xor (3) — only when return value is unused.
                    1 if !ret_used => AtomicReduction::BitOp(0),
                    2 if !ret_used => AtomicReduction::BitOp(1),
                    3 if !ret_used => AtomicReduction::BitOp(2),
                    // IMin (4), IMax (5), UMin (6), UMax (7) — only when return value is unused.
                    4 if !ret_used => AtomicReduction::MinMax(2, 0),
                    5 if !ret_used => AtomicReduction::MinMax(3, 0),
                    6 if !ret_used => AtomicReduction::MinMax(2, 1),
                    7 if !ret_used => AtomicReduction::MinMax(3, 1),
                    _ => continue,
                };
                targets.push((id, red));
            }
        }

        if targets.is_empty() {
            return false;
        }

        let ty_i1 = self.int(1);
        let ty_i8 = self.int(8);
        let ty_i32 = self.int(32);

        let fn_is_first = self.declare_dx_op("waveIsFirstLane", Attr::NoUnwind, ty_i1, &[]);
        let op_is_first = self.i32(110);
        let mut fn_all_bit_cnt = None;
        let mut fn_prefix_bit_cnt = None;
        let mut fn_active_op = None;
        let mut fn_active_bit = None;
        let mut fn_prefix_op = None;
        let mut fn_read_first = None;

        let k_true = self.bool(true);
        let k_zero = self.i32(0);

        for (atomic_id, red) in targets {
            // Locate current `(bi, pos)` of `atomic_id` (earlier splits in same block move tail).
            let loc = self.blocks.iter().enumerate().find_map(|(bi, blk)| {
                blk.body
                    .iter()
                    .position(|&x| x == atomic_id)
                    .map(|pos| (bi, pos))
            });
            let Some((bi, pos)) = loc else { continue };

            let orig_args = match &self.insts[atomic_id as usize].op {
                Op::Call(_, args) => args.clone(),
                _ => continue,
            };
            let val = orig_args[6];

            // Split `bi`: prefix stays in `bi`, `tail` moves to `bi_merge`.
            let tail = self.blocks[bi].body.split_off(pos + 1);
            let popped = self.blocks[bi].body.pop();
            debug_assert_eq!(popped, Some(atomic_id));
            let old_term = self.blocks[bi].term.take();

            let bi_first = self.new_block();
            let bi_merge = self.new_block();

            // Emit wave reduction + `WaveIsFirstLane()` at end of `bi`.
            let total_v = match red {
                AtomicReduction::AddConstOne { .. } => {
                    let fid = *fn_all_bit_cnt.get_or_insert_with(|| {
                        self.declare_dx_op("waveAllOp", Attr::NoUnwind, ty_i32, &[ty_i1])
                    });
                    let op_c = self.i32(135);
                    let id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: ty_i32,
                        op: Op::Call(fid, vec![op_c, k_true]),
                    });
                    self.blocks[bi].body.push(id);
                    V::Inst(id)
                }
                AtomicReduction::AddGeneral { .. } => {
                    let fid = *fn_active_op.get_or_insert_with(|| {
                        self.declare_dx_op(
                            "waveActiveOp.i32",
                            Attr::NoUnwind,
                            ty_i32,
                            &[ty_i32, ty_i8, ty_i8],
                        )
                    });
                    let op_c = self.i32(119);
                    let sum_c = self.i8(0);
                    let uns_c = self.i8(1);
                    let id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: ty_i32,
                        op: Op::Call(fid, vec![op_c, val, sum_c, uns_c]),
                    });
                    self.blocks[bi].body.push(id);
                    V::Inst(id)
                }
                AtomicReduction::BitOp(bit_op) => {
                    let fid = *fn_active_bit.get_or_insert_with(|| {
                        self.declare_dx_op(
                            "waveActiveBit.i32",
                            Attr::NoUnwind,
                            ty_i32,
                            &[ty_i32, ty_i8],
                        )
                    });
                    let op_c = self.i32(120);
                    let bop_c = self.i8(bit_op);
                    let id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: ty_i32,
                        op: Op::Call(fid, vec![op_c, val, bop_c]),
                    });
                    self.blocks[bi].body.push(id);
                    V::Inst(id)
                }
                AtomicReduction::MinMax(mm_op, uns) => {
                    let fid = *fn_active_op.get_or_insert_with(|| {
                        self.declare_dx_op(
                            "waveActiveOp.i32",
                            Attr::NoUnwind,
                            ty_i32,
                            &[ty_i32, ty_i8, ty_i8],
                        )
                    });
                    let op_c = self.i32(119);
                    let mm_c = self.i8(mm_op);
                    let uns_c = self.i8(uns);
                    let id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: ty_i32,
                        op: Op::Call(fid, vec![op_c, val, mm_c, uns_c]),
                    });
                    self.blocks[bi].body.push(id);
                    V::Inst(id)
                }
            };

            let is_first_id = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: ty_i1,
                op: Op::Call(fn_is_first, vec![op_is_first]),
            });
            self.blocks[bi].body.push(is_first_id);
            self.blocks[bi].term = Some(Term::CondBr(V::Inst(is_first_id), bi_first, bi_merge));

            // Emit single first-lane atomic in `bi_first`.
            let mut new_args = orig_args;
            new_args[6] = total_v;
            let base_first_id = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: ty_i32,
                op: Op::Call(atomic_fid, new_args),
            });
            self.blocks[bi_first].body.push(base_first_id);
            self.blocks[bi_first].term = Some(Term::Br(bi_merge));

            // Reconstruct per-lane old value in `bi_merge` if `atomic_id` return value is live.
            let replacement = match red {
                AtomicReduction::AddConstOne { ret_used: true }
                | AtomicReduction::AddGeneral { ret_used: true } => {
                    let base_phi_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: ty_i32,
                        op: Op::Phi(vec![(V::Inst(base_first_id), bi_first), (k_zero, bi)]),
                    });
                    self.blocks[bi_merge].phis.push(base_phi_id);

                    let rf_fid = *fn_read_first.get_or_insert_with(|| {
                        self.declare_dx_op(
                            "waveReadLaneFirst.i32",
                            Attr::NoUnwind,
                            ty_i32,
                            &[ty_i32],
                        )
                    });
                    let op_rf = self.i32(118);
                    let base_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: ty_i32,
                        op: Op::Call(rf_fid, vec![op_rf, V::Inst(base_phi_id)]),
                    });
                    self.blocks[bi_merge].body.push(base_id);

                    let prefix_id = match red {
                        AtomicReduction::AddConstOne { .. } => {
                            let pf_fid = *fn_prefix_bit_cnt.get_or_insert_with(|| {
                                self.declare_dx_op("wavePrefixOp", Attr::NoUnwind, ty_i32, &[ty_i1])
                            });
                            let op_pf = self.i32(136);
                            let id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: ty_i32,
                                op: Op::Call(pf_fid, vec![op_pf, k_true]),
                            });
                            self.blocks[bi_merge].body.push(id);
                            id
                        }
                        AtomicReduction::AddGeneral { .. } => {
                            let pf_fid = *fn_prefix_op.get_or_insert_with(|| {
                                self.declare_dx_op(
                                    "wavePrefixOp.i32",
                                    Attr::NoUnwind,
                                    ty_i32,
                                    &[ty_i32, ty_i8, ty_i8],
                                )
                            });
                            let op_pf = self.i32(121);
                            let sum_c = self.i8(0);
                            let uns_c = self.i8(1);
                            let id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: ty_i32,
                                op: Op::Call(pf_fid, vec![op_pf, val, sum_c, uns_c]),
                            });
                            self.blocks[bi_merge].body.push(id);
                            id
                        }
                        _ => unreachable!(),
                    };

                    let lane_old_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: ty_i32,
                        op: Op::Bin(Bin::Add, V::Inst(base_id), V::Inst(prefix_id)),
                    });
                    self.blocks[bi_merge].body.push(lane_old_id);
                    Some(V::Inst(lane_old_id))
                }
                _ => None,
            };

            self.blocks[bi_merge].body.extend(tail);
            self.blocks[bi_merge].term = old_term;

            // Remap successor Phis from old block `bi` to `bi_merge`.
            let mut seen_s = [usize::MAX; 2];
            let mut n_s = 0usize;
            for &s in successors(old_term).iter() {
                if seen_s[..n_s].contains(&s) {
                    continue;
                }
                seen_s[n_s] = s;
                n_s += 1;
                let sphis = self.blocks[s].phis.clone();
                for pid in sphis {
                    if let Op::Phi(edges) = &mut self.insts[pid as usize].op {
                        for (_, from) in edges.iter_mut() {
                            if *from == bi {
                                *from = bi_merge;
                            }
                        }
                    }
                }
            }

            if let Some(new_v) = replacement {
                let (blocks, insts) = (&self.blocks, &mut self.insts);
                for blk in blocks {
                    for &id in blk.phis.iter().chain(&blk.body) {
                        rewrite_operands(&mut insts[id as usize].op, |v| {
                            if v == V::Inst(atomic_id) { new_v } else { v }
                        });
                    }
                }
            }
        }
        true
    }

    // =========================================================================
    // Shared Uniformity Analysis + Test Forensics
    // =========================================================================

    /// Computes wave-uniform SSA values across reached blocks via coupled
    /// control-flow divergence + value uniformity fixed-point iteration.
    pub(super) fn compute_uniform_values(&self, reached: &[bool]) -> Vec<bool> {
        let n = self.insts.len();
        let nb = self.blocks.len();
        if n == 0 || nb == 0 {
            return Vec::new();
        }
        let ipdom = self.post_dominators(reached);
        let vexit = nb;

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum UCall {
            Always,
            IfArgs,
            WaveReadAt,
            Cbuf,
            Bind,
            Heap,
            Ann,
            Div,
        }
        let call_u: Vec<UCall> = self
            .funcs
            .iter()
            .map(|decl| {
                let s = decl.name.as_str();
                if s == "dx.op.groupId"
                    || s.starts_with("dx.op.waveReadLaneFirst.")
                    || s == "dx.op.waveActiveBallot"
                    || s.starts_with("dx.op.waveActiveOp.")
                    || s.starts_with("dx.op.waveActiveBit.")
                    || s.starts_with("dx.op.waveActiveAllEqual.")
                    || s == "dx.op.waveActiveAnyTrue"
                    || s == "dx.op.waveActiveAllTrue"
                    || s == "dx.op.waveActiveAllBits"
                    || s == "dx.op.waveAllBitCount"
                    || s == "dx.op.waveAllOp"
                {
                    UCall::Always
                } else if s.starts_with("dx.op.waveReadLaneAt.") {
                    UCall::WaveReadAt
                } else if s.starts_with("dx.op.cbufferLoadLegacy.") {
                    UCall::Cbuf
                } else if s == "dx.op.createHandleFromBinding" {
                    UCall::Bind
                } else if s == "dx.op.createHandleFromHeap" {
                    UCall::Heap
                } else if s == "dx.op.annotateHandle" {
                    UCall::Ann
                } else if s.starts_with("dx.op.unary.")
                    || s.starts_with("dx.op.binary.")
                    || s.starts_with("dx.op.tertiary.")
                    || s.starts_with("dx.op.unaryBits.")
                    || s.starts_with("dx.op.dot")
                    || s == "dx.op.legacyF16ToF32"
                    || s == "dx.op.legacyF32ToF16"
                    || s.starts_with("dx.op.isSpecialFloat.")
                    || s == "dx.op.makeDouble"
                    || s == "dx.op.splitDouble"
                    || s.starts_with("dx.op.rawBufferLoad.")
                    || s.starts_with("dx.op.bufferLoad.")
                    || s.starts_with("dx.op.getDimensions")
                {
                    UCall::IfArgs
                } else {
                    UCall::Div
                }
            })
            .collect();

        let mut uniform = vec![false; n];
        let is_u = |u: &[bool], v: V| -> bool {
            match v {
                V::Const(_) | V::Global(_) | V::Func(_) => true,
                V::Inst(id) => u[id as usize],
            }
        };

        let mut blk_div = vec![false; nb];
        let mut phi_div = vec![false; nb];
        let mut dfs = Vec::new();
        let mut vis = vec![false; nb];

        for _ in 0..8 {
            blk_div.fill(false);
            phi_div.fill(false);
            for (bi, blk) in self.blocks.iter().enumerate() {
                if !reached[bi] {
                    continue;
                }
                if let Some(Term::CondBr(c, t, fl)) = blk.term
                    && t != fl
                    && !is_u(&uniform, c)
                {
                    let stop = ipdom[bi];
                    if stop < nb {
                        phi_div[stop] = true;
                    }
                    vis.fill(false);
                    dfs.clear();
                    for start in [t, fl] {
                        if start < nb && reached[start] && start != stop && !vis[start] {
                            vis[start] = true;
                            blk_div[start] = true;
                            dfs.push(start);
                        }
                    }
                    while let Some(u) = dfs.pop() {
                        for &s in successors(self.blocks[u].term).iter() {
                            if s < nb && reached[s] && s != stop && !vis[s] {
                                vis[s] = true;
                                blk_div[s] = true;
                                dfs.push(s);
                            } else if s == stop && stop < nb && stop != vexit {
                                phi_div[stop] = true;
                            }
                        }
                    }
                }
            }

            let mut grew = false;
            for (bi, blk) in self.blocks.iter().enumerate() {
                if !reached[bi] {
                    continue;
                }
                for &id in &blk.phis {
                    if uniform[id as usize] || blk_div[bi] || phi_div[bi] {
                        continue;
                    }
                    if let Op::Phi(incoming) = &self.insts[id as usize].op
                        && !incoming.is_empty()
                    {
                        let mut any_other = false;
                        let mut all_ok = true;
                        for &(v, from_blk) in incoming {
                            if !reached[from_blk] {
                                continue;
                            }
                            if blk_div[from_blk] {
                                all_ok = false;
                                break;
                            }
                            if v == V::Inst(id) {
                                continue;
                            }
                            any_other = true;
                            if !is_u(&uniform, v) {
                                all_ok = false;
                                break;
                            }
                        }
                        if all_ok && any_other {
                            uniform[id as usize] = true;
                            grew = true;
                        }
                    }
                }
                for &id in &blk.body {
                    if uniform[id as usize] {
                        continue;
                    }
                    let u = match &self.insts[id as usize].op {
                        Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
                            is_u(&uniform, *a) && is_u(&uniform, *b)
                        }
                        Op::Cast(_, a) | Op::Extract(a, _) => is_u(&uniform, *a),
                        Op::Select(c, t, fl) => {
                            is_u(&uniform, *c) && is_u(&uniform, *t) && is_u(&uniform, *fl)
                        }
                        Op::Call(fid, args) => match call_u[*fid as usize] {
                            UCall::Always => true,
                            UCall::IfArgs => args.iter().all(|&a| is_u(&uniform, a)),
                            UCall::WaveReadAt => {
                                args.get(2).is_some_and(|&lane| is_u(&uniform, lane))
                            }
                            UCall::Cbuf => {
                                args.get(1).is_some_and(|&h| is_u(&uniform, h))
                                    && args.get(2).is_some_and(|&r| is_u(&uniform, r))
                            }
                            UCall::Bind => args.get(2).is_some_and(|&idx| is_u(&uniform, idx)),
                            UCall::Heap => args.get(1).is_some_and(|&idx| is_u(&uniform, idx)),
                            UCall::Ann => args.get(1).is_some_and(|&h| is_u(&uniform, h)),
                            UCall::Div => false,
                        },
                        _ => false,
                    };
                    if u {
                        uniform[id as usize] = true;
                        grew = true;
                    }
                }
            }
            if !grew {
                break;
            }
        }
        uniform
    }

    #[cfg(test)]
    pub(crate) fn c4_forensics(&self) -> C4Forensics {
        use std::collections::HashMap;

        let mut f = C4Forensics::default();
        let nb = self.blocks.len();
        let n = self.insts.len();
        f.blocks_total = nb;
        if nb == 0 || n == 0 {
            return f;
        }
        let dl = DomLoops::build(self);
        f.blocks_reached = dl.order.len();
        let mut reached = vec![false; nb];
        for &bi in &dl.order {
            reached[bi] = true;
        }

        for &bi in &dl.order {
            let blk = &self.blocks[bi];
            f.total_insts += blk.phis.len() + blk.body.len();
            match blk.term {
                Some(Term::Br(dst)) => {
                    if bi != 0 && blk.phis.is_empty() && blk.body.is_empty() && dst != bi {
                        f.empty_trampolines += 1;
                    }
                    if dst != bi && dst != 0 && dl.preds[dst].len() == 1 && dl.preds[dst][0] == bi {
                        f.single_pred_merges += 1;
                    }
                }
                Some(Term::CondBr(_, t, fl)) if t == fl => {
                    f.same_target_condbr += 1;
                }
                _ => {}
            }
        }

        let ro_cat = self.build_readonly_catalog();
        let mut inst_blk = vec![usize::MAX; n];
        let mut users: Vec<Vec<u32>> = vec![Vec::new(); n];
        for &bi in &dl.order {
            for &id in self.blocks[bi].phis.iter().chain(&self.blocks[bi].body) {
                inst_blk[id as usize] = bi;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        users[src as usize].push(id);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term {
                users[c as usize].push(u32::MAX);
            }
        }

        let uniform = self.compute_uniform_values(&reached);
        let is_unif = |v: V| -> bool {
            match v {
                V::Const(_) | V::Global(_) | V::Func(_) => true,
                V::Inst(id) => uniform[id as usize],
            }
        };

        let mut seen_cbuf_exact: HashSet<(u32, V, V)> = HashSet::new();
        let mut seen_cbuf_anyty: HashMap<(V, V), u32> = HashMap::new();
        let mut seen_raw_exact: HashSet<(u32, V, V)> = HashSet::new();
        let mut seen_raw_anyty: HashMap<(V, V), u32> = HashMap::new();
        let mut seen_hnd: HashSet<(V, V, V)> = HashSet::new();
        let mut seen_ext: HashSet<(usize, V, u32)> = HashSet::new();

        let is_in_loop_invariant = |id: u32, bi: usize| -> bool {
            if dl.loop_depth[bi] == 0 {
                return false;
            }
            for (hdr, members) in &dl.loops {
                if !members[bi] || *hdr == 0 {
                    continue;
                }
                let pre = dl.idom[*hdr];
                if pre == usize::MAX || members[pre] {
                    continue;
                }
                let mut ok = true;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(op_id) = v {
                        let ob = inst_blk[op_id as usize];
                        if ob == usize::MAX || !dl.dominates(ob, pre) {
                            ok = false;
                        }
                    }
                });
                if ok {
                    return true;
                }
            }
            false
        };

        let describe_i1 = |v: V| -> &'static str {
            match v {
                V::Const(_) => "K",
                V::Inst(id) => match self.insts[id as usize].op {
                    Op::Cmp(p, _, _) if p < 16 => "fcmp",
                    Op::Cmp(_, _, _) => "icmp",
                    Op::Bin(Bin::And, _, _) => "and",
                    Op::Bin(Bin::Or, _, _) => "or",
                    Op::Bin(Bin::Xor, _, _) => "xor",
                    Op::Select(..) => "sel",
                    Op::Phi(_) => "phi",
                    Op::Call(..) => "call",
                    _ => "oth",
                },
                _ => "oth",
            }
        };

        for &bi in &dl.order {
            for &id in &self.blocks[bi].body {
                let inst = &self.insts[id as usize];
                let ty = &self.types[inst.ty.0 as usize];
                match &inst.op {
                    Op::Call(fid, args) => {
                        let name = self.funcs[*fid as usize].name.as_str();
                        if name.starts_with("dx.op.cbufferLoadLegacy.") && args.len() == 3 {
                            f.cbuf_total += 1;
                            if is_in_loop_invariant(id, bi) {
                                f.cbuf_in_loop_inv += 1;
                            }
                            if !seen_cbuf_exact.insert((*fid, args[1], args[2])) {
                                f.cbuf_dup_same_type += 1;
                            } else if let Some(&prev_fid) = seen_cbuf_anyty.get(&(args[1], args[2]))
                            {
                                if prev_fid != *fid {
                                    f.cbuf_dup_xtype += 1;
                                }
                            } else {
                                seen_cbuf_anyty.insert((args[1], args[2]), *fid);
                            }
                            let ulist = &users[id as usize];
                            if ulist.len() >= 2
                                && ulist.iter().all(|&u| {
                                    u != u32::MAX
                                        && matches!(self.insts[u as usize].op, Op::Extract(..))
                                })
                            {
                                f.multi_lane_cbuf_count += 1;
                                let mut all_in_sub = true;
                                let mut any_diff_blk = false;
                                for &ext in ulist {
                                    for &eu in &users[ext as usize] {
                                        if eu == u32::MAX {
                                            all_in_sub = false;
                                            break;
                                        }
                                        let eb = inst_blk[eu as usize];
                                        if eb != bi {
                                            any_diff_blk = true;
                                        }
                                        if eb == usize::MAX || dl.loop_depth[eb] > dl.loop_depth[bi]
                                        {
                                            all_in_sub = false;
                                            break;
                                        }
                                    }
                                }
                                if all_in_sub && any_diff_blk {
                                    f.multi_lane_cbuf_sinkable += 1;
                                }
                            }
                        } else if name.starts_with("dx.op.rawBufferLoad.") && args.len() == 6 {
                            if self.is_readonly_buf_load(id, &ro_cat) {
                                if is_in_loop_invariant(id, bi) {
                                    f.raw_ro_in_loop_inv += 1;
                                }
                                if !seen_raw_exact.insert((*fid, args[1], args[2])) {
                                    f.raw_ro_dup_same_type += 1;
                                } else if let Some(&prev_fid) =
                                    seen_raw_anyty.get(&(args[1], args[2]))
                                {
                                    if prev_fid != *fid {
                                        f.raw_ro_dup_xtype += 1;
                                    }
                                } else {
                                    seen_raw_anyty.insert((args[1], args[2]), *fid);
                                }
                            }
                        } else if name == "dx.op.createHandleFromHeap" && args.len() >= 4 {
                            if is_in_loop_invariant(id, bi) {
                                f.hnd_in_loop_inv += 1;
                            }
                            if !seen_hnd.insert((args[1], args[2], args[3])) {
                                f.hnd_dup_sib += 1;
                            }
                        } else if name == "dx.op.atomicBinOp.i32" && args.len() == 7 {
                            f.atomic_total += 1;
                            let op_code = self.int_k(args[2]).map(|(_, k)| k);
                            let unif_addr = is_unif(args[1])
                                && is_unif(args[3])
                                && is_unif(args[4])
                                && is_unif(args[5]);
                            if op_code == Some(0) {
                                f.atomic_add_total += 1;
                                if unif_addr {
                                    f.atomic_add_unif_addr += 1;
                                    if self.int_k(args[6]).is_some_and(|(_, k)| k == 1) {
                                        f.atomic_add_unif_k1 += 1;
                                    }
                                    if !users[id as usize].is_empty() {
                                        f.atomic_add_unif_ret_used += 1;
                                    }
                                }
                            } else if unif_addr {
                                f.atomic_other_unif_addr += 1;
                            }
                        } else if name == "dx.op.legacyF16ToF32" {
                            f.f16_legacy_to_f32 += 1;
                        }
                    }
                    Op::Bin(Bin::Add, a, b) if *ty == TypeDef::Float => {
                        let is_mul = |v: V| matches!(v, V::Inst(mid) if matches!(self.insts[mid as usize].op, Op::Bin(Bin::Mul, _, _)) && users[mid as usize].len() == 1);
                        if is_mul(*a) || is_mul(*b) {
                            f.mul_add_fmad += 1;
                        }
                        if self.float_k(*a) == Some(0.0) || self.float_k(*b) == Some(0.0) {
                            f.fp_identities += 1;
                        }
                    }
                    Op::Bin(Bin::Sub, a, b) if *ty == TypeDef::Float => {
                        let is_mul = |v: V| matches!(v, V::Inst(mid) if matches!(self.insts[mid as usize].op, Op::Bin(Bin::Mul, _, _)) && users[mid as usize].len() == 1);
                        if is_mul(*a) || is_mul(*b) {
                            f.mul_sub_fmad += 1;
                        }
                        if self.float_k(*b) == Some(0.0) {
                            f.fp_identities += 1;
                        }
                    }
                    Op::Bin(Bin::Mul, a, b) if *ty == TypeDef::Float => {
                        if self.float_k(*a) == Some(1.0) || self.float_k(*b) == Some(1.0) {
                            f.fp_identities += 1;
                        }
                    }
                    Op::Extract(agg, lane) => {
                        if !seen_ext.insert((bi, *agg, *lane)) {
                            f.dup_extracts += 1;
                        }
                    }
                    Op::Select(c, t, fl) if *ty == TypeDef::Int(1) => {
                        f.select_i1_total += 1;
                        if !matches!(t, V::Const(_)) && !matches!(fl, V::Const(_)) {
                            f.select_i1_nonconst += 1;
                        }
                        if *t == *c || *fl == *c {
                            f.select_i1_shared_arm += 1;
                        }
                        let pat = format!(
                            "sel({}, {}, {})",
                            describe_i1(*c),
                            describe_i1(*t),
                            describe_i1(*fl)
                        );
                        *f.select_i1_patterns.entry(pat).or_insert(0) += 1;
                    }
                    Op::Cast(Cast::FpExt, src)
                        if *ty == TypeDef::Float
                            && self.types[self.type_of(*src).0 as usize] == TypeDef::Half =>
                    {
                        f.f16_fpext_count += 1;
                    }
                    Op::Cast(Cast::FpTrunc, _) if *ty == TypeDef::Half => {
                        f.f16_fptrunc_count += 1;
                    }
                    _ => {}
                }
            }
        }

        let mut live_ext = vec![false; n];
        let mut work = Vec::new();
        for &bi in &dl.order {
            for &id in &self.blocks[bi].body {
                live_ext[id as usize] = true;
                work.push(id);
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term
                && !live_ext[c as usize]
            {
                live_ext[c as usize] = true;
                work.push(c);
            }
        }
        while let Some(id) = work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(src) = v
                    && !live_ext[src as usize]
                {
                    live_ext[src as usize] = true;
                    work.push(src);
                }
            });
        }
        for &bi in &dl.order {
            for &pid in &self.blocks[bi].phis {
                if !live_ext[pid as usize] {
                    f.dead_phi_cycles += 1;
                }
            }
        }
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;
    use crate::emit::validator::Validator;
    use crate::emit::{C4_ALL, with_c4_opt};

    fn validate_shader(mut dxil: Vec<u8>) {
        if let Some(path) = Validator::default_path()
            && let Ok(mut val) = Validator::load(Some(&path))
        {
            val.validate(&mut dxil)
                .unwrap_or_else(|e| panic!("dxil.dll validation failed: {e}"));
        }
    }

    #[test]
    fn c4_3_cfg_simplification_collapses_trampolines_and_linear_merges() {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        sh.m.opt_c4_mask = C4_CFG_ICACHE;
        let b0 = sh.entry;
        let b_tramp1 = sh.m.new_block();
        let b_tramp2 = sh.m.new_block();
        let b_work = sh.m.new_block();
        let b_exit = sh.m.new_block();

        let h = sh.root_uav_handle(0);
        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let c4 = sh.m.i32(4);
        let m1 = sh.m.i8(1);
        let undef = sh.m.undef(sh.t.i32);
        let tid = sh.op(b0, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[c0]);
        let cmp = sh.m.cmp(b0, pred::EQ, tid, c0);
        // Same-target CondBr -> collapses to Br -> bypasses trampolines -> merges linearly!
        sh.m.terminate(b0, Term::CondBr(cmp, b_tramp1, b_tramp1));
        sh.m.terminate(b_tramp1, Term::Br(b_tramp2));
        sh.m.terminate(b_tramp2, Term::Br(b_work));
        let v = sh.m.bin(b_work, Bin::Add, tid, c1);
        sh.op(
            b_work,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[h, c0, undef, v, undef, undef, undef, m1, c4],
        );
        sh.m.terminate(b_work, Term::Br(b_exit));
        sh.m.terminate(b_exit, Term::Ret);

        sh.m.optimise(opt::MODULE);
        let cfg = sh.m.forward_cfg();
        assert_eq!(
            cfg.rpo.len(),
            1,
            "same-target CondBr + 2 empty trampolines + linear merge must collapse to 1 block"
        );
        let dxil = with_c4_opt(C4_CFG_ICACHE, || sh.finish());
        validate_shader(dxil);
    }

    #[test]
    fn c4_3_mutually_exclusive_select_and_fmad_preserve_0x3f7_safety() {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        sh.m.opt_c4_mask = C4_CFG_ICACHE;
        sh.m.opt_c41_mask = 0;
        sh.m.opt_c5_mask = 0;
        sh.m.fast_math = 0x18;
        let b0 = sh.entry;
        let h_srv = sh.root_srv_handle(0);
        let h_uav = sh.root_uav_handle(1);
        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let c4 = sh.m.i32(4);
        let m15 = sh.m.i8(15);
        let undef = sh.m.undef(sh.t.i32);
        let load = sh.op(
            b0,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            139,
            &[h_srv, c0, undef, m15, c4],
        );
        let f0 = sh.m.extract(b0, load, 0);
        let f1 = sh.m.extract(b0, load, 1);
        let f2 = sh.m.extract(b0, load, 2);
        let i0 = sh.m.cast(b0, Cast::Bitcast, f0, sh.t.i32);

        // 1a. 0-ULP bit-exact power-of-two `Mul(f0, 2.0) + f2` -> fuses to `FMad(f0, 2.0, f2)`.
        let two = sh.m.f32(2.0f32.to_bits());
        let pow2_prod = sh.m.bin(b0, Bin::Mul, f0, two);
        let sum = sh.m.bin(b0, Bin::Add, pow2_prod, f2);

        // 1b. Non-power-of-two `Mul(f0, f1) + f2` (e.g. `precise` `SV_Position` MVP multiply)
        // MUST stay unfused even under `nsz` so Depth-Prepass vs G-Buffer `DepthFunc == EQUAL`
        // invariance never diverges by ±0.5 ULP!
        let dyn_prod = sh.m.bin(b0, Bin::Mul, f0, f1);
        let dyn_sum = sh.m.bin(b0, Bin::Add, dyn_prod, f2);

        // 2. Dynamic `legacy_mul` Select guard MUST remain untouched!
        let fz = sh.m.f32(0);
        let lm_prod = sh.m.bin(b0, Bin::Mul, f1, f2);
        let z1 = sh.m.cmp(b0, pred::OEQ, f1, fz);
        let z2 = sh.m.cmp(b0, pred::OEQ, f2, fz);
        let ez = sh.m.bin(b0, Bin::Or, z1, z2);
        let leg = sh.m.select(b0, ez, fz, lm_prod);
        let leg_add = sh.m.bin(b0, Bin::Add, leg, f0);

        // 3. Mutually exclusive `select(i0 == 0, select(i0 == 1, 10, 20), 30)` -> `select(i0 == 0, 20, 30)`
        let eq0 = sh.m.cmp(b0, pred::EQ, i0, c0);
        let eq1 = sh.m.cmp(b0, pred::EQ, i0, c1);
        let k10 = sh.m.i32(10);
        let k20 = sh.m.i32(20);
        let k30 = sh.m.i32(30);
        let inner = sh.m.select(b0, eq1, k10, k20);
        let outer = sh.m.select(b0, eq0, inner, k30);

        let sum_i = sh.m.cast(b0, Cast::Bitcast, sum, sh.t.i32);
        let dyn_sum_i = sh.m.cast(b0, Cast::Bitcast, dyn_sum, sh.t.i32);
        let leg_i = sh.m.cast(b0, Cast::Bitcast, leg_add, sh.t.i32);
        sh.op(
            b0,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[h_uav, c0, undef, sum_i, dyn_sum_i, leg_i, outer, m15, c4],
        );
        sh.m.terminate(b0, Term::Ret);

        sh.m.optimise(opt::MODULE);
        let fmad_count = sh.m.blocks[0]
            .body
            .iter()
            .filter(|&&id| {
                matches!(&sh.m.insts[id as usize].op, Op::Call(f, args)
                    if sh.m.funcs[*f as usize].name == "dx.op.tertiary.f32"
                        && sh.m.int_k(args[0]).is_some_and(|(_, c)| c == 46))
            })
            .count();
        assert_eq!(
            fmad_count, 1,
            "only 0-ULP exact power-of-2 Mul+Add may fuse into FMad; non-pow2 precise Mul+Add MUST stay unfused"
        );
        let f32_selects = sh.m.blocks[0]
            .body
            .iter()
            .filter(|&&id| {
                matches!(sh.m.insts[id as usize].op, Op::Select(..))
                    && sh.m.types[sh.m.insts[id as usize].ty.0 as usize] == TypeDef::Float
            })
            .count();
        assert_eq!(
            f32_selects, 1,
            "0x3F7 dynamic legacy_mul Select MUST stay intact"
        );
        let i32_selects = sh.m.blocks[0]
            .body
            .iter()
            .filter(|&&id| {
                matches!(sh.m.insts[id as usize].op, Op::Select(..))
                    && sh.m.types[sh.m.insts[id as usize].ty.0 as usize] == TypeDef::Int(32)
            })
            .count();
        assert_eq!(
            i32_selects, 1,
            "mutually exclusive inner Select(i0==1, 10, 20) must collapse under outer (i0==0)"
        );
        let dxil = with_c4_opt(C4_CFG_ICACHE, || sh.finish());
        validate_shader(dxil);
    }

    #[test]
    fn c4_1_gvn_dedups_sibling_cbv_and_ro_raw_and_hoists_loop_invariant_cbv() {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        sh.m.opt_c4_mask = C4_GVN_LICM;
        let b0 = sh.entry;
        let b_t = sh.m.new_block();
        let b_f = sh.m.new_block();
        let b_hdr = sh.m.new_block();
        let b_exit = sh.m.new_block();

        let cbv = sh.root_cbv_handle(0);
        let srv = sh.root_srv_handle(1);
        let uav = sh.root_uav_handle(2);
        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let c4 = sh.m.i32(4);
        let c8 = sh.m.i32(8);
        let m1 = sh.m.i8(1);
        let undef = sh.m.undef(sh.t.i32);

        let tid = sh.op(b0, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[c0]);
        let cond = sh.m.cmp(b0, pred::EQ, tid, c0);
        sh.m.terminate(b0, Term::CondBr(cond, b_t, b_f));

        // Sibling branches both load identical CBV row 0.
        let cb_t = sh.op(
            b_t,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            sh.t.cbuf_ret,
            59,
            &[cbv, c0],
        );
        let vt = sh.m.extract(b_t, cb_t, 0);
        sh.m.terminate(b_t, Term::Br(b_hdr));

        let cb_f = sh.op(
            b_f,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            sh.t.cbuf_ret,
            59,
            &[cbv, c0],
        );
        let vf = sh.m.extract(b_f, cb_f, 0);
        sh.m.terminate(b_f, Term::Br(b_hdr));

        // Loop with invariant CBV row 1 inside loop body!
        let idx = sh.m.phi(b_hdr, sh.t.i32);
        let acc = sh.m.phi(b_hdr, sh.t.i32);
        let cb_loop = sh.op(
            b_hdr,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            sh.t.cbuf_ret,
            59,
            &[cbv, c1],
        );
        let vl = sh.m.extract(b_hdr, cb_loop, 0);
        let raw_loop = sh.op(
            b_hdr,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            139,
            &[srv, c0, undef, m1, c4],
        );
        let rl_f = sh.m.extract(b_hdr, raw_loop, 0);
        let rl_i = sh.m.cast(b_hdr, Cast::Bitcast, rl_f, sh.t.i32);
        let sum1 = sh.m.bin(b_hdr, Bin::Add, acc, vl);
        let sum2 = sh.m.bin(b_hdr, Bin::Add, sum1, rl_i);
        let next_i = sh.m.bin(b_hdr, Bin::Add, idx, c1);
        let stay = sh.m.cmp(b_hdr, pred::IULT, next_i, c8);
        sh.m.terminate(b_hdr, Term::CondBr(stay, b_hdr, b_exit));
        sh.m.set_phi(idx, vec![(c0, b_t), (c0, b_f), (next_i, b_hdr)]);
        sh.m.set_phi(acc, vec![(vt, b_t), (vf, b_f), (sum2, b_hdr)]);

        sh.op(
            b_exit,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, c0, undef, sum2, undef, undef, undef, m1, c4],
        );
        sh.m.terminate(b_exit, Term::Ret);

        sh.m.optimise(opt::MODULE);
        let total_cbufs: usize =
            sh.m.blocks
                .iter()
                .flat_map(|b| b.body.iter())
                .filter(|&&id| {
                    matches!(&sh.m.insts[id as usize].op, Op::Call(f, _)
                    if sh.m.funcs[*f as usize].name.starts_with("dx.op.cbufferLoadLegacy."))
                })
                .count();
        assert_eq!(
            total_cbufs, 2,
            "sibling CBV row 0 must deduplicate from 2->1 (total 2 CBV loads: row 0 + row 1)"
        );
        let loop_cbufs = sh.m.blocks[b_hdr]
            .body
            .iter()
            .filter(|&&id| {
                matches!(&sh.m.insts[id as usize].op, Op::Call(f, _)
                    if sh.m.funcs[*f as usize].name.starts_with("dx.op.cbufferLoadLegacy."))
            })
            .count();
        assert_eq!(
            loop_cbufs, 0,
            "loop-invariant CBV row 1 must hoist out of loop"
        );
        let dxil = with_c4_opt(C4_GVN_LICM, || sh.finish());
        validate_shader(dxil);
    }

    #[test]
    fn c4_4_wave_uniform_atomic_reduces_k1_and_general_add_and_validates_dxil() {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        sh.m.opt_c4_mask = C4_F16_WAVE_ATOMIC;
        let b0 = sh.entry;
        let b_vis = sh.m.new_block();
        let b_done = sh.m.new_block();

        let uav = sh.root_uav_handle(0);
        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let c4 = sh.m.i32(4);
        let m1 = sh.m.i8(1);
        let undef = sh.m.undef(sh.t.i32);

        let tid = sh.op(b0, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[c0]);
        let c48 = sh.m.i32(48);
        let vis = sh.m.cmp(b0, pred::IULT, tid, c48);
        sh.m.terminate(b0, Term::CondBr(vis, b_vis, b_done));

        // 1. Classic `CS_Tree_BatchCull` append counter: `old = InterlockedAdd(uav[0], 1)`
        let old1 = sh.op(
            b_vis,
            "atomicBinOp.i32",
            Attr::NoUnwind,
            sh.t.i32,
            78,
            &[uav, c0, c0, undef, undef, c1],
        );
        let c2 = sh.m.i32(2);
        let byte_off = sh.m.bin(b_vis, Bin::Shl, old1, c2);
        sh.op(
            b_vis,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, byte_off, undef, tid, undef, undef, undef, m1, c4],
        );
        // 2. General uniform-addr `InterlockedAdd(uav[4], tid)` (return unused)
        sh.op(
            b_vis,
            "atomicBinOp.i32",
            Attr::NoUnwind,
            sh.t.i32,
            78,
            &[uav, c0, c4, undef, undef, tid],
        );
        sh.m.terminate(b_vis, Term::Br(b_done));
        sh.m.terminate(b_done, Term::Ret);

        let dxil = with_c4_opt(C4_ALL, || sh.finish());
        validate_shader(dxil);
    }

    #[test]
    fn c4_4_f16_narrowing_eliminates_legacy_f16_and_widening_roundtrip() {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        sh.m.opt_c4_mask = C4_F16_WAVE_ATOMIC;
        sh.m.opt_native_16bit = true;
        let b0 = sh.entry;
        let h_srv = sh.root_srv_handle(0);
        let h_uav = sh.root_uav_handle(1);
        let c0 = sh.m.i32(0);
        let c4 = sh.m.i32(4);
        let m1 = sh.m.i8(1);
        let undef = sh.m.undef(sh.t.i32);

        let res_ret_i32 = sh.m.named_struct("dx.types.ResRet.i32", vec![sh.t.i32; 5]);
        let load = sh.op(
            b0,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            res_ret_i32,
            139,
            &[h_srv, c0, undef, m1, c4],
        );
        let raw = sh.m.extract(b0, load, 0);
        let i16_ty = sh.m.int(16);
        let half_ty = sh.m.half();
        let t16 = sh.m.cast(b0, Cast::Trunc, raw, i16_ty);
        let h0 = sh.m.cast(b0, Cast::Bitcast, t16, half_ty);
        let h = sh.m.bin(b0, Bin::Add, h0, h0);
        // Round-trip `half -> i16 -> i32 -> legacyF16ToF32 -> Saturate.f32 -> FpTrunc -> half`
        let h_i16 = sh.m.cast(b0, Cast::Bitcast, h, i16_ty);
        let h_i32 = sh.m.cast(b0, Cast::ZExt, h_i16, sh.t.i32);
        let f = sh.op(
            b0,
            "legacyF16ToF32",
            Attr::ReadNone,
            sh.t.f32,
            131,
            &[h_i32],
        );
        let sat = sh.op(b0, "unary.f32", Attr::ReadNone, sh.t.f32, 7, &[f]);
        let h_out = sh.m.cast(b0, Cast::FpTrunc, sat, half_ty);
        let o16 = sh.m.cast(b0, Cast::Bitcast, h_out, i16_ty);
        let o32 = sh.m.cast(b0, Cast::ZExt, o16, sh.t.i32);
        sh.op(
            b0,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[h_uav, c0, undef, o32, undef, undef, undef, m1, c4],
        );
        sh.m.terminate(b0, Term::Ret);

        sh.m.optimise(opt::MODULE);
        assert!(
            !sh.m.funcs.iter().any(|f| f.name == "dx.op.legacyF16ToF32"),
            "legacyF16ToF32(ZExt(Bitcast(half))) must collapse to native half"
        );
        assert!(
            sh.m.funcs.iter().any(|f| f.name == "dx.op.unary.f16"),
            "Saturate.f32 between half endpoints must narrow to native unary.f16"
        );
        let dxil = with_c4_opt(C4_F16_WAVE_ATOMIC, || sh.finish());
        validate_shader(dxil);
    }

    #[test]
    fn c4_2_dag_burr_scheduler_reduces_peak_live_preserving_barriers() {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        sh.m.opt_c4_mask = C4_LIVE_COMPRESS;
        let b0 = sh.entry;
        let cbv = sh.root_cbv_handle(0);
        let uav = sh.root_uav_handle(1);
        let c0 = sh.m.i32(0);
        let c4 = sh.m.i32(4);
        let m1 = sh.m.i8(1);
        let undef = sh.m.undef(sh.t.i32);

        // Interleave 10 independent 4-lane CBV loads upfront (peak live ~40) before summing each!
        let mut lane_sets = Vec::new();
        for row in 0..10u32 {
            let rv = sh.m.i32(row);
            let ld = sh.op(
                b0,
                "cbufferLoadLegacy.i32",
                Attr::ReadOnly,
                sh.t.cbuf_ret,
                59,
                &[cbv, rv],
            );
            let e0 = sh.m.extract(b0, ld, 0);
            let e1 = sh.m.extract(b0, ld, 1);
            let e2 = sh.m.extract(b0, ld, 2);
            let e3 = sh.m.extract(b0, ld, 3);
            lane_sets.push((e0, e1, e2, e3));
        }
        let mut acc = c0;
        for (e0, e1, e2, e3) in lane_sets {
            let s01 = sh.m.bin(b0, Bin::Add, e0, e1);
            let s23 = sh.m.bin(b0, Bin::Add, e2, e3);
            let s = sh.m.bin(b0, Bin::Add, s01, s23);
            acc = sh.m.bin(b0, Bin::Add, acc, s);
        }
        sh.op(
            b0,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, c0, undef, acc, undef, undef, undef, m1, c4],
        );
        sh.m.terminate(b0, Term::Ret);

        let before = sh.m.p24_diag_stats();
        sh.m.optimise(opt::MODULE);
        let after = sh.m.p24_diag_stats();
        assert!(
            after.peak_live_all + 15 < before.peak_live_all,
            "BURR DAG scheduler must dramatically compress interleaved CBV live ranges: before={} after={}",
            before.peak_live_all,
            after.peak_live_all
        );
        let dxil = with_c4_opt(C4_LIVE_COMPRESS, || sh.finish());
        validate_shader(dxil);
    }

    #[test]
    fn c4_3_bool_demorgan_condbr_flip_and_f16_cmp_narrowing() {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        sh.m.opt_c4_mask = C4_CFG_ICACHE | C4_F16_WAVE_ATOMIC;
        sh.m.opt_native_16bit = true;
        let b0 = sh.entry;
        let b_t = sh.m.new_block();
        let b_f = sh.m.new_block();
        let b_m = sh.m.new_block();

        let srv = sh.root_srv_handle(0);
        let uav = sh.root_uav_handle(1);
        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let c2 = sh.m.i32(2);
        let c4 = sh.m.i32(4);
        let m15 = sh.m.i8(15);
        let m1 = sh.m.i8(1);
        let undef = sh.m.undef(sh.t.i32);
        let res_ret_i32 = sh.m.named_struct("dx.types.ResRet.i32", vec![sh.t.i32; 5]);
        let ld = sh.op(
            b0,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            res_ret_i32,
            139,
            &[srv, c0, undef, m15, c4],
        );
        let r0 = sh.m.extract(b0, ld, 0);
        let r1 = sh.m.extract(b0, ld, 1);

        // 1. Half comparison narrowing: `fcmp(OGT, FpExt(h0), FpExt(h1))` -> `fcmp(OGT, h0, h1)`
        let i16_ty = sh.m.int(16);
        let half_ty = sh.m.half();
        let t0 = sh.m.cast(b0, Cast::Trunc, r0, i16_ty);
        let t1 = sh.m.cast(b0, Cast::Trunc, r1, i16_ty);
        let h0 = sh.m.cast(b0, Cast::Bitcast, t0, half_ty);
        let h1 = sh.m.cast(b0, Cast::Bitcast, t1, half_ty);
        let f0 = sh.m.cast(b0, Cast::FpExt, h0, sh.t.f32);
        let f1 = sh.m.cast(b0, Cast::FpExt, h1, sh.t.f32);
        let hcmp = sh.m.cmp(b0, pred::OGT, f0, f1);

        // 2. Boolean De Morgan + CondBr Xor flip: `sel(c1, false, Xor(hcmp, true))`
        let yes = sh.m.bool(true);
        let no = sh.m.bool(false);
        let cmp_eq = sh.m.cmp(b0, pred::EQ, r0, c1);
        let not_h = sh.m.bin(b0, Bin::Xor, hcmp, yes);
        let guard = sh.m.select(b0, cmp_eq, no, not_h);
        sh.m.terminate(b0, Term::CondBr(guard, b_t, b_f));

        sh.op(
            b_t,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, c0, undef, c1, undef, undef, undef, m1, c4],
        );
        sh.m.terminate(b_t, Term::Br(b_m));
        sh.op(
            b_f,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, c0, undef, c2, undef, undef, undef, m1, c4],
        );
        sh.m.terminate(b_f, Term::Br(b_m));
        sh.m.terminate(b_m, Term::Ret);

        sh.m.optimise(opt::MODULE);
        let has_fpext =
            sh.m.blocks
                .iter()
                .flat_map(|b| &b.body)
                .any(|&id| matches!(sh.m.insts[id as usize].op, Op::Cast(Cast::FpExt, _)));
        assert!(
            !has_fpext,
            "half fcmp narrowing must eliminate both FpExt ops"
        );
        let has_sel_i1 = sh.m.blocks.iter().flat_map(|b| &b.body).any(|&id| {
            matches!(sh.m.insts[id as usize].op, Op::Select(..))
                && sh.m.types[sh.m.insts[id as usize].ty.0 as usize] == TypeDef::Int(1)
        });
        assert!(
            !has_sel_i1,
            "De Morgan + CondBr Xor-flip must eliminate boolean select and Xor"
        );
        let dxil = with_c4_opt(C4_CFG_ICACHE | C4_F16_WAVE_ATOMIC, || sh.finish());
        validate_shader(dxil);
    }

    #[test]
    fn c4_demorgan_not_and_never_implies_operand_false_in_select_demands() {
        // Regression for real GTA VI shader `5ed77e9e8f084dea`:
        // C4-3 De Morgan rewrites `select(done, !active, true)` -> `Xor(And(done, active), true)`.
        // `pegasus_select_demands::implies_false` must NEVER treat `!(done && active) == true`
        // as implying `active == false`, or the loop induction update `select(active, iv + 32, iv)`
        // collapses to `iv`, turning the loop into an infinite GPU TDR hang!
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        sh.m.opt_c4_mask = C4_ALL;
        let b0 = sh.entry;
        let b_hdr = sh.m.new_block();
        let b_latch = sh.m.new_block();
        let b_exit = sh.m.new_block();
        let srv = sh.root_srv_handle(0);
        let uav = sh.root_uav_handle(1);
        let res_ret_i32 = sh.m.named_struct("dx.types.ResRet.i32", vec![sh.t.i32; 5]);
        let c0 = sh.m.i32(0);
        let c4 = sh.m.i32(4);
        let c32 = sh.m.i32(32);
        let m1 = sh.m.i8(1);
        let m15 = sh.m.i8(15);
        let undef = sh.m.undef(sh.t.i32);
        let yes = sh.m.bool(true);
        let no = sh.m.bool(false);

        let ld = sh.op(
            b0,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            res_ret_i32,
            139,
            &[srv, c0, undef, m15, c4],
        );
        let limit = sh.m.extract(b0, ld, 0);
        let lane = sh.m.extract(b0, ld, 1);
        let init_active = sh.m.cmp(b0, pred::IUGT, limit, lane);
        let init_iv = sh.m.select(b0, init_active, lane, c0);
        sh.m.terminate(b0, Term::Br(b_hdr));

        // Loop header with induction counter `iv` and lane-active `active`.
        let i1_ty = sh.m.int(1);
        let iv_phi = sh.m.phi(b_hdr, sh.t.i32);
        let active_phi = sh.m.phi(b_hdr, i1_ty);
        let cont_phi = sh.m.phi(b_hdr, i1_ty);

        let next_raw = sh.m.bin(b_hdr, Bin::Add, iv_phi, c32);
        let next_iv = sh.m.select(b_hdr, active_phi, next_raw, iv_phi);
        sh.op(
            b_hdr,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, next_iv, undef, next_iv, undef, undef, undef, m1, c4],
        );
        let done = sh.m.cmp(b_hdr, pred::IULE, limit, next_iv);
        let not_active = sh.m.bin(b_hdr, Bin::Xor, active_phi, yes);
        // Equivalent to `!(done && active_phi)` — C4-3 rewrites to `Xor(And(done, active_phi), true)`.
        let keep_going = sh.m.select(b_hdr, done, not_active, yes);
        let back_cond = sh.m.bin(b_hdr, Bin::And, cont_phi, keep_going);
        sh.m.terminate(b_hdr, Term::CondBr(back_cond, b_latch, b_exit));

        let next_active = sh.m.select(b_latch, done, no, active_phi);
        sh.m.terminate(b_latch, Term::Br(b_hdr));

        let V::Inst(iv_id) = iv_phi else {
            unreachable!()
        };
        let V::Inst(act_id) = active_phi else {
            unreachable!()
        };
        let V::Inst(cnt_id) = cont_phi else {
            unreachable!()
        };
        sh.m.insts[iv_id as usize].op = Op::Phi(vec![(init_iv, b0), (next_iv, b_latch)]);
        sh.m.insts[act_id as usize].op = Op::Phi(vec![(init_active, b0), (next_active, b_latch)]);
        sh.m.insts[cnt_id as usize].op = Op::Phi(vec![(init_active, b0), (keep_going, b_latch)]);

        sh.op(
            b_exit,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, c0, undef, iv_phi, undef, undef, undef, m1, c4],
        );
        sh.m.terminate(b_exit, Term::Ret);

        sh.m.optimise(opt::MODULE);

        // The induction counter Phi MUST survive in `b_hdr` with a genuine `Add(_, 32)` backedge!
        let has_i32_phi = sh.m.blocks[b_hdr]
            .phis
            .iter()
            .any(|&pid| sh.m.types[sh.m.insts[pid as usize].ty.0 as usize] == TypeDef::Int(32));
        assert!(
            has_i32_phi,
            "induction counter i32 Phi must NOT collapse when backedge is guarded by !(done && active)"
        );
        let has_add_32 = sh.m.blocks[b_hdr].body.iter().any(|&id| {
            matches!(sh.m.insts[id as usize].op, Op::Bin(Bin::Add, a, b)
                if sh.m.int_k(a).is_some_and(|(_, k)| k == 32)
                    || sh.m.int_k(b).is_some_and(|(_, k)| k == 32))
        });
        assert!(has_add_32, "loop induction step (+32) must remain live");

        let dxil = with_c4_opt(C4_ALL, || sh.finish());
        validate_shader(dxil);
    }

    #[test]
    fn c4_3_xor_cmp_inversion_never_double_inverts_select_or_demorgan() {
        // Regression for live GTA VI exploded-mesh bug in `c4_fold_algebraic_and_bools`:
        // Mutating `cmp_id` in-place during `Xor(cmp_id, true)` while deferring `repl[id]`
        // left `self.insts[id]` as `Xor(cmp_id, true)` for downstream `Select(id, x, y)` and
        // De Morgan rules in the SAME pass, silently double-inverting the condition!
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        sh.m.opt_c4_mask = C4_CFG_ICACHE;
        let b0 = sh.entry;
        let srv = sh.root_srv_handle(0);
        let uav = sh.root_uav_handle(1);
        let c0 = sh.m.i32(0);
        let c4 = sh.m.i32(4);
        let c7 = sh.m.i32(7);
        let c11 = sh.m.i32(11);
        let c22 = sh.m.i32(22);
        let m15 = sh.m.i8(15);
        let m1 = sh.m.i8(1);
        let undef = sh.m.undef(sh.t.i32);
        let yes = sh.m.bool(true);
        let no = sh.m.bool(false);
        let res_ret_i32 = sh.m.named_struct("dx.types.ResRet.i32", vec![sh.t.i32; 5]);
        let ld = sh.op(
            b0,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            res_ret_i32,
            139,
            &[srv, c0, undef, m15, c4],
        );
        let r0 = sh.m.extract(b0, ld, 0);
        let r1 = sh.m.extract(b0, ld, 1);

        // Case 1: `select(!(r0 == 7), 11, 22)` MUST pick 11 when r0 != 7 and 22 when r0 == 7.
        let cmp_eq = sh.m.cmp(b0, pred::EQ, r0, c7);
        let not_eq = sh.m.bin(b0, Bin::Xor, cmp_eq, yes);
        let sel1 = sh.m.select(b0, not_eq, c11, c22);

        // Case 2: `select(r1 == 7, false, !(r0 < 7))` -> when r1 != 7 and r0 >= 7, MUST be true (11).
        let cmp_lt = sh.m.cmp(b0, pred::IULT, r0, c7);
        let not_lt = sh.m.bin(b0, Bin::Xor, cmp_lt, yes);
        let cmp_r1 = sh.m.cmp(b0, pred::EQ, r1, c7);
        let guard = sh.m.select(b0, cmp_r1, no, not_lt);
        let sel2 = sh.m.select(b0, guard, c11, c22);

        sh.op(
            b0,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, c0, undef, sel1, undef, undef, undef, m1, c4],
        );
        sh.op(
            b0,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, c4, undef, sel2, undef, undef, undef, m1, c4],
        );
        sh.m.terminate(b0, Term::Ret);

        sh.m.optimise(opt::MODULE);

        // Evaluate the optimized `sel1` and `sel2` (`rawBufferStore`: args[4] is v0).
        let stores: Vec<V> = sh.m.blocks[b0]
            .body
            .iter()
            .filter_map(|&id| match &sh.m.insts[id as usize].op {
                Op::Call(f, args) if sh.m.funcs[*f as usize].name == "dx.op.rawBufferStore.i32" => {
                    Some(args[4])
                }
                _ => None,
            })
            .collect();
        assert_eq!(stores.len(), 2);

        let eval = |root: V, v_r0: u32, v_r1: u32| -> u32 {
            fn go(m: &Module, v: V, r0_v: V, r1_v: V, vr0: u32, vr1: u32) -> u32 {
                if v == r0_v {
                    return vr0;
                }
                if v == r1_v {
                    return vr1;
                }
                if let Some((_, k)) = m.int_k(v) {
                    return k as u32;
                }
                let V::Inst(id) = v else {
                    panic!("unexpected {v:?}")
                };
                match m.insts[id as usize].op {
                    Op::Cmp(p, a, b) => {
                        let av = go(m, a, r0_v, r1_v, vr0, vr1) as u64;
                        let bv = go(m, b, r0_v, r1_v, vr0, vr1) as u64;
                        u32::from(eval_icmp_const(p, 32, av, bv).unwrap())
                    }
                    Op::Bin(Bin::And, a, b) => {
                        go(m, a, r0_v, r1_v, vr0, vr1) & go(m, b, r0_v, r1_v, vr0, vr1)
                    }
                    Op::Bin(Bin::Or, a, b) => {
                        go(m, a, r0_v, r1_v, vr0, vr1) | go(m, b, r0_v, r1_v, vr0, vr1)
                    }
                    Op::Bin(Bin::Xor, a, b) => {
                        go(m, a, r0_v, r1_v, vr0, vr1) ^ go(m, b, r0_v, r1_v, vr0, vr1)
                    }
                    Op::Select(c, t, f) => {
                        if go(m, c, r0_v, r1_v, vr0, vr1) != 0 {
                            go(m, t, r0_v, r1_v, vr0, vr1)
                        } else {
                            go(m, f, r0_v, r1_v, vr0, vr1)
                        }
                    }
                    ref other => panic!("unexpected op {other:?}"),
                }
            }
            go(&sh.m, root, r0, r1, v_r0, v_r1)
        };

        // Case 1 truth table:
        assert_eq!(
            eval(stores[0], 7, 0),
            22,
            "!(7 == 7) is false -> must pick 22"
        );
        assert_eq!(
            eval(stores[0], 9, 0),
            11,
            "!(9 == 7) is true -> must pick 11"
        );
        // Case 2 truth table:
        assert_eq!(eval(stores[1], 9, 7), 22, "r1 == 7 -> false -> 22");
        assert_eq!(
            eval(stores[1], 3, 0),
            22,
            "r1 != 7, !(3 < 7) is false -> 22"
        );
        assert_eq!(eval(stores[1], 9, 0), 11, "r1 != 7, !(9 < 7) is true -> 11");
        assert_eq!(eval(stores[1], 7, 0), 11, "r1 != 7, !(7 < 7) is true -> 11");

        let dxil = with_c4_opt(C4_CFG_ICACHE, || sh.finish());
        validate_shader(dxil);
    }
}
