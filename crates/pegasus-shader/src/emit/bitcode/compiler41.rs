//! Clean-room PegasusVI Compiler 4.1 DXIL IR Optimizer & Multi-Vendor Safety Suite (`compiler41`).
//!
//! Modular passes gated by `PEGASUS_C41_OPT` (`C41_*`) plus post-optimization multi-vendor
//! correctness passes:
//! - **Pass C41-1 (`C41_FOLD_MESH_W32`)**: Folds eligible multi-wave (`32 * N` threads,
//!   LDS-free / barrier-free / uniform `setMeshOutputCounts`) mesh shaders into a single
//!   32-thread Wave32 looping `N` times when targeting Wave32 (strictly skipped on Wave64 AMD).
//! - **Pass C41-2 (`C41_CLASS_CONE`)**: Backward reachability from live float-class /
//!   NaN-sensitive observers (`v_cmp_class` bitcasts, `isSpecialFloat`, unordered/self `fcmp`,
//!   `FpToInt`, `legacyF32ToF16`, `-0.0`-sensitive poles) to safely strip redundant
//!   `0 * x = 0` `legacy_mul` guards outside the class cone.
//! - **Pass C41-3 (`C41_DEMAND_SELECT`)**: Dominator-subtree + demand-driven guarded-select
//!   elimination removing `select(guard, new, old)` whenever all downstream readers are
//!   provably dominated or masked by `guard`, with strict safety exclusions for divisions,
//!   texture samples, atomics, UAV stores, and wave/quad intrinsics.
//! - **Pass C41-4 (`C41_WAVE_SKIP`)**: Recovers structured `WaveActiveAnyTrue(guard)` skip
//!   branches around expensive side-effect-free private dependency cones feeding `Select`
//!   groups, preserving exact per-lane fallback semantics via `Phi(sel, cone; old, pre)`.
//! - **Pass C41-5 (`C41_MESH_TRIM`)**: Joined mesh/pixel stage output signature trimming
//!   removing unused vertex/primitive output stores and compacting rows below D3D12's
//!   32-row / 32 KiB output cap while preserving all rasterizer system values.
//! - **Multi-Vendor Post-Opt Safety Passes (Pass 31)**:
//!   - AMD RDNA 2 (`RX 6000`) post-optimization `WaveReadLaneFirst` insertion before `UMin`
//!     bounds clamping on pixel-shader uniform `createHandleFromHeap` indices.
//!   - AMD plain boolean branch lowering removing `select i1` chains and negated
//!     `CondBr(Xor(c, true), T, F)` terminators.

use std::collections::{HashMap, HashSet};

use super::{
    Attr, Bin, Cast, Inst, Module, Op, Term, TypeDef, V, for_each_operand, opt, pred,
    rewrite_operands, successors,
};
use crate::emit::container::SigElement;
use crate::emit::{
    C5_CLASS_CONE_V2, C41_CLASS_CONE, C41_DEMAND_SELECT, C41_FOLD_MESH_W32, C41_WAVE_SKIP,
    PixelInputMask,
};

#[cfg(test)]
thread_local! {
    pub(crate) static LAST_MESH_FOLD_REASON: std::cell::RefCell<&'static str> =
        const { std::cell::RefCell::new("not_called") };
}

#[inline]
fn note_mesh_fold_reason(reason: &'static str) {
    #[cfg(test)]
    LAST_MESH_FOLD_REASON.with(|c| *c.borrow_mut() = reason);
    #[cfg(not(test))]
    let _ = reason;
}

/// Minimum estimated GPU cost of a private dependency cone before emitting a
/// `WaveActiveAnyTrue(guard)` skip branch.
const WAVE_SKIP_MIN_COST: usize = 16;
/// Minimum number of private cone instructions (excluding root selects) to amortize branch overhead.
const WAVE_SKIP_MIN_INSTS: usize = 6;
/// Maximum number of root `Select` values bridged across one `WaveActiveAnyTrue` merge block.
const WAVE_SKIP_MAX_PHIS: usize = 16;

/// Returns `true` iff `inst` is a 1-sided or 2-sided `legacy_mul` select guard:
/// `select(or(oeq(a, 0), oeq(b, 0)), 0.0, fmul(a, b))` or `select(oeq(x, 0), 0.0, fmul(a, b))`.
/// Returns `Some(fmul_val)` on match.
fn match_legacy_mul_select(m: &Module, id: u32) -> Option<V> {
    let Op::Select(cond, t, f) = m.insts[id as usize].op else {
        return None;
    };
    if m.float_k(t) != Some(0.0) {
        return None;
    }
    let V::Inst(mul_id) = f else {
        return None;
    };
    let Op::Bin(Bin::Mul, a, b) = m.insts[mul_id as usize].op else {
        return None;
    };
    if m.types[m.insts[mul_id as usize].ty.0 as usize] != TypeDef::Float {
        return None;
    }
    let is_zero_cmp = |v: V, expected: V| -> bool {
        let V::Inst(ci) = v else { return false };
        match m.insts[ci as usize].op {
            Op::Cmp(pred::OEQ, x, y) => {
                (x == expected && m.float_k(y) == Some(0.0))
                    || (y == expected && m.float_k(x) == Some(0.0))
            }
            _ => false,
        }
    };
    let V::Inst(ci) = cond else {
        return None;
    };
    let is_guard = match m.insts[ci as usize].op {
        Op::Bin(Bin::Or, c1, c2) => {
            (is_zero_cmp(c1, a) && is_zero_cmp(c2, b)) || (is_zero_cmp(c1, b) && is_zero_cmp(c2, a))
        }
        _ => is_zero_cmp(cond, a) || is_zero_cmp(cond, b),
    };
    is_guard.then_some(f)
}

/// Returns `true` if `a` equals `!b` via `Xor(b, true)` or `Xor(true, b)`.
#[inline]
fn is_bool_not(m: &Module, a: u32, b: u32) -> bool {
    match m.insts[a as usize].op {
        Op::Bin(Bin::Xor, V::Inst(x), k) | Op::Bin(Bin::Xor, k, V::Inst(x)) => {
            x == b && m.int_k(k).is_some_and(|(bits, val)| bits == 1 && val == 1)
        }
        _ => false,
    }
}

/// Returns `true` if `a == true` implies `target == true` (bounded boolean decomposition).
fn bool_implies_true(m: &Module, a: u32, target: u32, depth: u8) -> bool {
    if a == target {
        return true;
    }
    if depth == 0 {
        return false;
    }
    match m.insts[a as usize].op {
        Op::Bin(Bin::And, x, y) => {
            matches!(x, V::Inst(xi) if bool_implies_true(m, xi, target, depth - 1))
                || matches!(y, V::Inst(yi) if bool_implies_true(m, yi, target, depth - 1))
        }
        Op::Select(c, t, f) if m.int_k(f).is_some_and(|(_, v)| v == 0) => {
            matches!(c, V::Inst(ci) if bool_implies_true(m, ci, target, depth - 1))
                || matches!(t, V::Inst(ti) if bool_implies_true(m, ti, target, depth - 1))
        }
        Op::Select(_, t, f) if m.int_k(t).is_some_and(|(_, v)| v == 0) => {
            matches!(f, V::Inst(fi) if bool_implies_true(m, fi, target, depth - 1))
        }
        _ => false,
    }
}

/// Returns `true` if `a == false` implies `target == false`.
fn bool_false_implies_false(m: &Module, a: u32, target: u32, depth: u8) -> bool {
    if a == target {
        return true;
    }
    if depth == 0 {
        return false;
    }
    match m.insts[a as usize].op {
        Op::Bin(Bin::Or, x, y) => {
            matches!(x, V::Inst(xi) if bool_false_implies_false(m, xi, target, depth - 1))
                || matches!(y, V::Inst(yi) if bool_false_implies_false(m, yi, target, depth - 1))
        }
        Op::Select(c, t, f) if m.int_k(t).is_some_and(|(bits, v)| bits == 1 && v == 1) => {
            matches!(c, V::Inst(ci) if bool_false_implies_false(m, ci, target, depth - 1))
                || matches!(f, V::Inst(fi) if bool_false_implies_false(m, fi, target, depth - 1))
        }
        Op::Select(_, t, f) if m.int_k(f).is_some_and(|(bits, v)| bits == 1 && v == 1) => {
            matches!(t, V::Inst(ti) if bool_false_implies_false(m, ti, target, depth - 1))
        }
        _ => false,
    }
}

/// Returns `true` if `a == true` implies `target == false`.
fn bool_implies_false(m: &Module, a: u32, target: u32, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    match m.insts[a as usize].op {
        Op::Bin(Bin::Xor, V::Inst(x), k) | Op::Bin(Bin::Xor, k, V::Inst(x))
            if m.int_k(k).is_some_and(|(bits, v)| bits == 1 && v == 1) =>
        {
            bool_false_implies_false(m, x, target, depth - 1)
        }
        Op::Bin(Bin::And, x, y) => {
            matches!(x, V::Inst(xi) if bool_implies_false(m, xi, target, depth - 1))
                || matches!(y, V::Inst(yi) if bool_implies_false(m, yi, target, depth - 1))
        }
        Op::Select(c, t, f) if m.int_k(t).is_some_and(|(_, v)| v == 0) => {
            matches!(c, V::Inst(ci) if bool_false_implies_false(m, ci, target, depth - 1))
                || matches!(f, V::Inst(fi) if bool_implies_false(m, fi, target, depth - 1))
        }
        Op::Select(c, t, f) if m.int_k(f).is_some_and(|(_, v)| v == 0) => {
            matches!(c, V::Inst(ci) if bool_implies_false(m, ci, target, depth - 1))
                || matches!(t, V::Inst(ti) if bool_implies_false(m, ti, target, depth - 1))
        }
        _ => false,
    }
}

/// Returns `true` iff `name` (after stripping `"dx.op."`) is strictly forbidden inside a
/// `WaveActiveAnyTrue` private skip cone or non-CFG masked select demand propagation.
fn is_cross_lane_or_side_effect_op(name: &str) -> bool {
    name.starts_with("wave")
        || name.starts_with("quad")
        || name.starts_with("deriv")
        || name == "barrier"
        || name == "discard"
        || name.starts_with("atomic")
        || name.starts_with("rayQuery_")
        || name.starts_with("storeOutput")
        || name.starts_with("storeVertexOutput")
        || name.starts_with("storePrimitiveOutput")
        || name == "setMeshOutputCounts"
        || name == "emitIndices"
        || name.starts_with("rawBufferStore")
        || name.starts_with("bufferStore")
        || name.starts_with("textureStore")
        || name == "sample.f32"
        || name == "sample.i32"
        || name.starts_with("sampleBias")
        || name.starts_with("sampleCmp.")
        || name.starts_with("calculateLOD")
}

/// Returns `true` if `name` (after stripping `"dx.op."`) is an explicit-LOD read-only
/// texture/buffer load safe to move inside a same-block `WaveActiveAnyTrue` cone when
/// no intervening memory write/barrier exists.
fn is_safe_explicit_ro_load(name: &str) -> bool {
    name.starts_with("rawBufferLoad.")
        || name.starts_with("bufferLoad.")
        || name.starts_with("textureLoad.")
        || name.starts_with("sampleLevel.")
        || name.starts_with("sampleGrad.")
        || name.starts_with("sampleCmpLevelZero.")
}

/// Returns `true` if `name` (after stripping `"dx.op."`) is strictly lane-pure arithmetic.
fn is_strictly_lane_pure_dxop(name: &str) -> bool {
    name.starts_with("unary.")
        || name.starts_with("binary.")
        || name.starts_with("tertiary.")
        || name.starts_with("dot")
        || name == "legacyF16ToF32"
        || name == "legacyF32ToF16"
        || name.starts_with("isSpecialFloat.")
        || name == "makeDouble"
        || name == "splitDouble"
        || name.starts_with("cbufferLoadLegacy.")
        || name == "createHandleFromHeap"
        || name == "annotateHandle"
        || name == "createHandleFromBinding"
        || name.starts_with("getDimensions")
}

/// Estimated execution cost for `WaveActiveAnyTrue` skip profitability.
fn wave_skip_inst_cost(m: &Module, id: u32) -> usize {
    let inst = &m.insts[id as usize];
    match &inst.op {
        Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, _, _) => 4,
        Op::Bin(..) | Op::Cmp(..) | Op::Select(..) => 1,
        Op::Cast(Cast::Bitcast, _) | Op::Extract(..) => 0,
        Op::Cast(..) => 1,
        Op::Call(fid, args) => {
            let full = m.funcs[*fid as usize].name.as_str();
            let op = full.strip_prefix("dx.op.").unwrap_or(full);
            let code = args.first().and_then(|&v| m.int_k(v)).map(|(_, c)| c);
            if op.starts_with("sampleLevel.")
                || op.starts_with("sampleGrad.")
                || op.starts_with("sampleCmpLevelZero.")
                || op.starts_with("textureLoad.")
            {
                12
            } else if op.starts_with("rawBufferLoad.") || op.starts_with("bufferLoad.") {
                6
            } else if op.starts_with("cbufferLoadLegacy.") {
                4
            } else if op.starts_with("unary.") {
                match code {
                    // Cos/Sin/Tan/Acos/Asin/Atan/Sqrt/Rsqrt/Exp/Log/Hcos/Hsin/Htan
                    Some(12..=25) => 4,
                    _ => 1,
                }
            } else if op.starts_with("dot")
                || op.starts_with("tertiary.")
                || op == "legacyF16ToF32"
                || op == "legacyF32ToF16"
            {
                2
            } else {
                1
            }
        }
        _ => 0,
    }
}

/// Checks whether a `SigElement` matches a `PixelInputMask` (case-insensitive semantic + index).
fn sig_matches_pixel_mask(elem: &SigElement, mask: &PixelInputMask) -> bool {
    mask.keeps_sig(elem)
}

/// Compacts signature element register rows densely into `0..32`, keeping co-packed elements
/// that shared an original row together on the same compacted row.
fn compact_sig_rows(elements: &mut [SigElement]) {
    let mut row_map: HashMap<u32, u32> = HashMap::new();
    let mut orig_rows: Vec<u32> = elements.iter().filter_map(|e| e.row).collect();
    orig_rows.sort_unstable();
    orig_rows.dedup();
    for (new_row, old_row) in orig_rows.into_iter().enumerate() {
        row_map.insert(old_row, new_row as u32);
    }
    for elem in elements.iter_mut() {
        if let Some(old_row) = elem.row
            && let Some(&new_row) = row_map.get(&old_row)
        {
            elem.row = Some(new_row);
        }
    }
}

/// Trims unused mesh-shader vertex (`OSG1`) and primitive (`PSG1`) outputs against a paired
/// pixel shader's input mask (`C41_MESH_TRIM`), deleting trimmed `storeVertexOutput` and
/// `storePrimitiveOutput` instructions and remapping surviving signature IDs & rows.
pub(crate) fn trim_mesh_outputs(
    m: &mut Module,
    outputs: &mut Vec<SigElement>,
    prims: &mut Vec<SigElement>,
    mask: &PixelInputMask,
) -> bool {
    let keep_out: Vec<bool> = outputs
        .iter()
        .map(|e| sig_matches_pixel_mask(e, mask))
        .collect();
    let keep_prim: Vec<bool> = prims
        .iter()
        .map(|e| sig_matches_pixel_mask(e, mask))
        .collect();

    let any_out_trimmed = keep_out.iter().any(|&k| !k);
    let any_prim_trimmed = keep_prim.iter().any(|&k| !k);
    let needs_row_compact = outputs
        .iter()
        .chain(prims.iter())
        .any(|e| e.row.is_some_and(|r| r >= 32));
    if !any_out_trimmed && !any_prim_trimmed && !needs_row_compact {
        return false;
    }

    let mut out_remap: Vec<Option<u32>> = vec![None; outputs.len()];
    let mut next_out = 0u32;
    for (old_id, &keep) in keep_out.iter().enumerate() {
        if keep {
            out_remap[old_id] = Some(next_out);
            next_out += 1;
        }
    }

    let mut prim_remap: Vec<Option<u32>> = vec![None; prims.len()];
    let mut next_prim = 0u32;
    for (old_id, &keep) in keep_prim.iter().enumerate() {
        if keep {
            prim_remap[old_id] = Some(next_prim);
            next_prim += 1;
        }
    }

    // Rewrite or remove `storeVertexOutput` (171) and `storePrimitiveOutput` (172) calls.
    let reached = m.reached();
    let is_vout_fn: Vec<bool> = m
        .funcs
        .iter()
        .map(|f| f.name.starts_with("dx.op.storeVertexOutput."))
        .collect();
    let is_pout_fn: Vec<bool> = m
        .funcs
        .iter()
        .map(|f| f.name.starts_with("dx.op.storePrimitiveOutput."))
        .collect();

    let mut drop_inst = vec![false; m.insts.len()];
    let mut remap_elem: Vec<(u32, u32)> = Vec::new();

    for (bi, blk) in m.blocks.iter().enumerate() {
        if !reached[bi] {
            continue;
        }
        for &id in &blk.body {
            let Op::Call(fid, args) = &m.insts[id as usize].op else {
                continue;
            };
            let table = if is_vout_fn[*fid as usize]
                && args.first().and_then(|&a| m.int_k(a)).map(|(_, c)| c) == Some(171)
            {
                &out_remap
            } else if is_pout_fn[*fid as usize]
                && args.first().and_then(|&a| m.int_k(a)).map(|(_, c)| c) == Some(172)
            {
                &prim_remap
            } else {
                continue;
            };
            let Some((_, old_elem)) = args.get(1).and_then(|&a| m.int_k(a)) else {
                continue;
            };
            match table.get(old_elem as usize).copied().flatten() {
                None => drop_inst[id as usize] = true,
                Some(new_elem) if new_elem != old_elem as u32 => {
                    remap_elem.push((id, new_elem));
                }
                Some(_) => {}
            }
        }
    }

    for (id, new_elem) in remap_elem {
        let new_val = m.i32(new_elem);
        if let Op::Call(_, args) = &mut m.insts[id as usize].op {
            args[1] = new_val;
        }
    }
    if drop_inst.iter().any(|&d| d) {
        for (bi, blk) in m.blocks.iter_mut().enumerate() {
            if reached[bi] {
                blk.body.retain(|&id| !drop_inst[id as usize]);
            }
        }
    }

    let mut idx = 0usize;
    outputs.retain(|_| {
        let k = keep_out[idx];
        idx += 1;
        k
    });
    let mut pidx = 0usize;
    prims.retain(|_| {
        let k = keep_prim[pidx];
        pidx += 1;
        k
    });

    compact_sig_rows(outputs);
    compact_sig_rows(prims);
    true
}

impl Module {
    /// Per-round Compiler 4.1 IR passes inside `Module::optimise`.
    pub(crate) fn c41_optimise_round(&mut self, passes: u32) -> bool {
        let mask = self.opt_c41_mask;
        if mask == 0 {
            return false;
        }
        let mut changed = false;
        if passes & opt::FOLD != 0 && mask & C41_DEMAND_SELECT != 0 {
            changed |= self.c41_demand_guarded_select_elim();
        }
        changed
    }

    /// Runs right after initial `drop_dead` in `Module::optimise` so dead `Bitcast`s from
    /// lowering never falsely taint the `class_cone` float-class reachability set.
    pub(crate) fn c41_post_initial_dce(&mut self, passes: u32) -> bool {
        let mask = self.opt_c41_mask;
        if mask & C41_CLASS_CONE == 0 || passes & opt::FOLD == 0 {
            return false;
        }
        self.c41_class_cone_legacy_mul()
    }

    /// Post-DCE CFG-modifying Compiler 4.1 passes (`WaveActiveAnyTrue` skip recovery).
    pub(crate) fn c41_post_dce_cfg(&mut self, passes: u32) -> bool {
        let mask = self.opt_c41_mask;
        if mask & C41_WAVE_SKIP == 0 || passes & opt::DEAD == 0 {
            return false;
        }
        self.c41_wave_skip_guarded_select()
    }

    // =========================================================================
    // PASS C41-2: `class_cone` Relaxed `legacy_mul` Stripping
    // =========================================================================

    /// Backward reachability from live float-class / NaN-sensitive / bitcast observers
    /// (`v_cmp_class` bitcasts, `isSpecialFloat.*`, unordered/self `fcmp`, `FpToSi`/`FpToUi`,
    /// `legacyF32ToF16`, and `-0.0`-sensitive `SDiv`/`Rcp`/`Rsq`/`Log`) to safely strip
    /// redundant `0 * x = 0` `legacy_mul` guards on values that never reach any observer.
    ///
    /// Strictly sound: preserves guards whenever a class/bitcast/NaN observer is reachable
    /// OR whenever either multiplicand comes directly from a singularity/pole op (`SDiv`,
    /// `Rcp`, `Rsq`, `Log`, `Tan`) that can synthesize `±Inf`/`NaN` into a `0 * Inf` firefly.
    pub(crate) fn c41_class_cone_legacy_mul(&mut self) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let reached = self.reached();

        // First collect all candidate `legacy_mul` selects; fast exit when none exist.
        let mut legacy_sels: Vec<(u32, V)> = Vec::new();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                if let Some(mul_v) = match_legacy_mul_select(self, id) {
                    legacy_sels.push((id, mul_v));
                }
            }
        }
        if legacy_sels.is_empty() {
            return false;
        }

        // Compute exact live instruction set so dead bitcasts never poison `class_cone`.
        let effects = self.effects();
        let mut live = vec![false; n];
        let mut live_work: Vec<u32> = Vec::new();
        let mark_live = |v: V, live: &mut [bool], work: &mut Vec<u32>| {
            if let V::Inst(id) = v
                && !live[id as usize]
            {
                live[id as usize] = true;
                work.push(id);
            }
        };
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                if self.class(id, |c| effects[c]) == opt::Effect::Writes {
                    mark_live(V::Inst(id), &mut live, &mut live_work);
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark_live(c, &mut live, &mut live_work);
            }
        }
        while let Some(id) = live_work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                mark_live(v, &mut live, &mut live_work);
            });
        }

        let c5_v2 = self.opt_c5_mask & C5_CLASS_CONE_V2 != 0;

        // Compiler 5.0 (`C5_CLASS_CONE_V2`): identify which live values are actually bit-inspected
        // rather than merely carried through pure transport (`Phi`, `Select` data arms) into plain
        // storage payloads or bitcast back to floating-point domain.
        let mut bit_inspected = vec![false; n];
        if c5_v2 {
            let mut inspect_work: Vec<u32> = Vec::new();
            let mark_inspected = |v: V, inspected: &mut [bool], work: &mut Vec<u32>| {
                if let V::Inst(id) = v
                    && !inspected[id as usize]
                {
                    inspected[id as usize] = true;
                    work.push(id);
                }
            };
            for (bi, blk) in self.blocks.iter().enumerate() {
                if !reached[bi] {
                    continue;
                }
                if let Some(Term::CondBr(c, ..)) = blk.term {
                    mark_inspected(c, &mut bit_inspected, &mut inspect_work);
                }
                for &id in &blk.body {
                    if !live[id as usize] {
                        continue;
                    }
                    let inst = &self.insts[id as usize];
                    match &inst.op {
                        // `Select` condition is non-transparent; data arms propagate only if the
                        // `Select` result itself reaches a bit-inspecting use.
                        Op::Select(cond, _, _) => {
                            mark_inspected(*cond, &mut bit_inspected, &mut inspect_work);
                        }
                        // Bitcast returning to float/half/double domain is storage-transparent
                        // (any downstream float-class observer still reaches through `in_cone`).
                        Op::Cast(Cast::Bitcast, _)
                            if matches!(
                                self.types[inst.ty.0 as usize],
                                TypeDef::Float | TypeDef::Half | TypeDef::Double
                            ) => {}
                        // Plain memory/LDS store payload is transparent; pointer is bit-inspected.
                        Op::Store(ptr, _) => {
                            mark_inspected(*ptr, &mut bit_inspected, &mut inspect_work);
                        }
                        // Pure cross-lane value transport (`waveReadLaneFirst`, `waveReadLaneAt`,
                        // `quadReadLaneAt`, `quadOp`): payload arg 1 is transparent; lane/op args are not.
                        // Plain DXIL storage payloads are transparent; handle/offset/mask/index are not.
                        Op::Call(fid, args) => {
                            let fname = self.funcs[*fid as usize].name.as_str();
                            let code = args.first().and_then(|&v| self.int_k(v)).map(|(_, c)| c);
                            let payload_range = match code {
                                Some(140) if fname.starts_with("dx.op.rawBufferStore.") => {
                                    Some(4..=7)
                                }
                                Some(69) if fname.starts_with("dx.op.bufferStore.") => Some(4..=7),
                                Some(67) if fname.starts_with("dx.op.textureStore.") => Some(5..=8),
                                Some(5) if fname.starts_with("dx.op.storeOutput.") => Some(4..=4),
                                Some(171) if fname.starts_with("dx.op.storeVertexOutput.") => {
                                    Some(4..=4)
                                }
                                Some(172) if fname.starts_with("dx.op.storePrimitiveOutput.") => {
                                    Some(4..=4)
                                }
                                Some(117 | 118 | 122 | 123)
                                    if fname.starts_with("dx.op.waveReadLane")
                                        || fname.starts_with("dx.op.quadReadLaneAt.")
                                        || fname.starts_with("dx.op.quadOp.") =>
                                {
                                    Some(1..=1)
                                }
                                _ => None,
                            };
                            for (arg_idx, &arg) in args.iter().enumerate() {
                                if !payload_range
                                    .as_ref()
                                    .is_some_and(|range| range.contains(&arg_idx))
                                {
                                    mark_inspected(arg, &mut bit_inspected, &mut inspect_work);
                                }
                            }
                        }
                        other => {
                            for_each_operand(other, |v| {
                                mark_inspected(v, &mut bit_inspected, &mut inspect_work);
                            });
                        }
                    }
                }
            }
            while let Some(id) = inspect_work.pop() {
                match &self.insts[id as usize].op {
                    Op::Phi(edges) => {
                        for &(v, _) in edges {
                            mark_inspected(v, &mut bit_inspected, &mut inspect_work);
                        }
                    }
                    Op::Select(_, t, f) => {
                        let (tv, fv) = (*t, *f);
                        mark_inspected(tv, &mut bit_inspected, &mut inspect_work);
                        mark_inspected(fv, &mut bit_inspected, &mut inspect_work);
                    }
                    Op::Call(fid, args) => {
                        let fname = self.funcs[*fid as usize].name.as_str();
                        let code = args.first().and_then(|&v| self.int_k(v)).map(|(_, c)| c);
                        if matches!(code, Some(117 | 118 | 122 | 123))
                            && (fname.starts_with("dx.op.waveReadLane")
                                || fname.starts_with("dx.op.quadReadLaneAt.")
                                || fname.starts_with("dx.op.quadOp."))
                            && let Some(&payload) = args.get(1)
                        {
                            mark_inspected(payload, &mut bit_inspected, &mut inspect_work);
                        }
                    }
                    _ => {}
                }
            }
        }

        // Identify all live float-class / NaN-sensitive / bitcast observer seeds.
        let mut in_cone = vec![false; n];
        let mut cone_work: Vec<u32> = Vec::new();
        let seed_val = |v: V, in_cone: &mut [bool], work: &mut Vec<u32>| {
            if let V::Inst(id) = v
                && !in_cone[id as usize]
            {
                in_cone[id as usize] = true;
                work.push(id);
            }
        };

        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                if !live[id as usize] {
                    continue;
                }
                let inst = &self.insts[id as usize];
                match &inst.op {
                    // 1. Float/half bitcast (covers `v_cmp_class_f32`/`f16`, bit inspection,
                    //    sign/exponent hacks; under `C5_CLASS_CONE_V2`, skips storage-transparent
                    //    bitcasts that only transport values to plain stores or back to floats).
                    Op::Cast(Cast::Bitcast, src)
                        if matches!(
                            self.types[self.type_of(*src).0 as usize],
                            TypeDef::Float | TypeDef::Half | TypeDef::Double
                        ) && (!c5_v2 || bit_inspected[id as usize]) =>
                    {
                        seed_val(*src, &mut in_cone, &mut cone_work);
                    }
                    // 2. Float-to-integer conversions (`fptosi`/`fptoui(NaN)` is UB/sentinel).
                    Op::Cast(Cast::FpToSi | Cast::FpToUi, src) => {
                        seed_val(*src, &mut in_cone, &mut cone_work);
                    }
                    // 3. Unordered / NaN-testing float compares (`UNO`, `ORD`, `UEQ..UNE`)
                    //    and IEEE self-comparisons (`x == x` / `x <= x` / `x >= x`).
                    Op::Cmp(p, a, b)
                        if *p < 16 && (*p == pred::ORD || *p >= pred::UNO || a == b) =>
                    {
                        seed_val(*a, &mut in_cone, &mut cone_work);
                        seed_val(*b, &mut in_cone, &mut cone_work);
                    }
                    // 4. `-0.0`-sensitive float division denominator (`1 / -0.0 = -Inf`).
                    Op::Bin(Bin::SDiv, _, denom)
                        if matches!(
                            self.types[inst.ty.0 as usize],
                            TypeDef::Float | TypeDef::Half | TypeDef::Double
                        ) =>
                    {
                        seed_val(*denom, &mut in_cone, &mut cone_work);
                    }
                    // 5. DXIL `isSpecialFloat` (`isNaN`/`isInf`/`isFinite`/`isNormal`),
                    //    `legacyF32ToF16`, and `-0.0`-sensitive `Rsqrt`/`Log`.
                    Op::Call(fid, args) => {
                        let fname = self.funcs[*fid as usize].name.as_str();
                        let code = args.first().and_then(|&v| self.int_k(v)).map(|(_, c)| c);
                        let is_class_call = fname.starts_with("dx.op.isSpecialFloat.")
                            || fname == "dx.op.legacyF32ToF16"
                            || (fname.starts_with("dx.op.unary.") && matches!(code, Some(23 | 25)));
                        if is_class_call {
                            for &arg in args.iter().skip(1) {
                                seed_val(arg, &mut in_cone, &mut cone_work);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Backward reachability closure through SSA dependencies.
        // Under `C5_CLASS_CONE_V2`, respect value-domain boundaries: float-class/NaN/-0.0
        // properties flow through float arithmetic, `Phi`, `Select` data arms (NEVER `cond`),
        // float/bitcast casts, and float/shuffle intrinsics, NOT across `Select` boolean
        // conditions, memory/texture load coordinates/handles, `UiToFp`/`SiToFp`, `Cmp`,
        // or integer address/index arithmetic (any bit-inspecting bitcast or FpToInt or
        // NaN-testing fcmp is already seeded directly by Rules #1-#5!).
        while let Some(id) = cone_work.pop() {
            if !c5_v2 {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    seed_val(v, &mut in_cone, &mut cone_work);
                });
                continue;
            }
            let inst = &self.insts[id as usize];
            let is_fp = matches!(
                self.types[inst.ty.0 as usize],
                TypeDef::Float | TypeDef::Half | TypeDef::Double
            );
            match &inst.op {
                Op::Phi(edges) => {
                    for &(v, _) in edges {
                        seed_val(v, &mut in_cone, &mut cone_work);
                    }
                }
                Op::Select(_, t, f) => {
                    let (tv, fv) = (*t, *f);
                    seed_val(tv, &mut in_cone, &mut cone_work);
                    seed_val(fv, &mut in_cone, &mut cone_work);
                }
                Op::Bin(_, a, b) if is_fp => {
                    let (av, bv) = (*a, *b);
                    seed_val(av, &mut in_cone, &mut cone_work);
                    seed_val(bv, &mut in_cone, &mut cone_work);
                }
                Op::Cast(Cast::FpExt | Cast::FpTrunc | Cast::Bitcast, src) => {
                    let sv = *src;
                    seed_val(sv, &mut in_cone, &mut cone_work);
                }
                Op::Call(fid, args) => {
                    let fname = self.funcs[*fid as usize].name.as_str();
                    let code = args.first().and_then(|&v| self.int_k(v)).map(|(_, c)| c);
                    if fname.starts_with("dx.op.unary.") {
                        if let Some(&arg) = args.get(1) {
                            // `Saturate(legacy_mul(a, b))` is bit-identical to `Saturate(fmul(a, b))`
                            // across all IEEE-754 inputs (`NaN`, `±Inf`, `±0.0` all clamp to `+0.0`).
                            // For any non-direct expression (e.g. `Saturate(lm + 0.5)`), keep walking!
                            let direct_legacy = code == Some(7)
                                && matches!(arg, V::Inst(aid) if match_legacy_mul_select(self, aid).is_some());
                            if !direct_legacy {
                                seed_val(arg, &mut in_cone, &mut cone_work);
                            }
                        }
                    } else if (fname.starts_with("dx.op.binary.") && is_fp)
                        || fname.starts_with("dx.op.tertiary.")
                        || fname.starts_with("dx.op.dot")
                        || fname == "dx.op.legacyF32ToF16"
                        || fname == "dx.op.legacyF16ToF32"
                        || fname.starts_with("dx.op.deriv")
                    {
                        for &arg in args.iter().skip(1) {
                            seed_val(arg, &mut in_cone, &mut cone_work);
                        }
                    } else if matches!(code, Some(117 | 118 | 122 | 123))
                        && (fname.starts_with("dx.op.waveReadLane")
                            || fname.starts_with("dx.op.quadReadLaneAt.")
                            || fname.starts_with("dx.op.quadOp."))
                        && let Some(&payload) = args.get(1)
                    {
                        seed_val(payload, &mut in_cone, &mut cone_work);
                    }
                }
                _ => {}
            }
        }

        // Compiler 5.0 (`C5_CLASS_CONE_V2`): transitive forward pole/Inf/NaN dataflow so
        // `0.0 * x` guards stay protected across intermediate arithmetic, `Select`, `Phi`,
        // `FMad`, or `Bitcast`, stopping at guaranteed finite barriers (`Saturate`, `UiToFp`,
        // `SiToFp`, two-sided finite `FMin`/`FMax` clamps) and never falsely flagging
        // provably non-zero finite divisors (`x / 255.0`, `1.0 / max(y, 1e-6)`) or clamped
        // `rsqrt(max(dot, 1e-6))` / `log(max(x, 1e-6))` as poles.
        let mut may_carry_pole = vec![false; n];
        let const_fp_val = |m: &Module, v: V| -> Option<f64> {
            let V::Const(ci) = v else { return None };
            match m.consts[ci as usize].1 {
                super::Const::Float(bits) => {
                    let f = f32::from_bits(bits);
                    f.is_finite().then_some(f64::from(f))
                }
                super::Const::Half(bits) => {
                    let exp = (bits >> 10) & 0x1F;
                    if exp == 31 {
                        return None;
                    }
                    let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
                    let mant = f64::from(bits & 0x03FF);
                    let val = if exp == 0 {
                        sign * (mant / 1024.0) * 2.0f64.powi(-14)
                    } else {
                        sign * (1.0 + mant / 1024.0) * 2.0f64.powi(i32::from(exp) - 15)
                    };
                    Some(val)
                }
                _ => None,
            }
        };
        let is_finite_fp_const = |m: &Module, v: V| -> bool { const_fp_val(m, v).is_some() };
        let is_strictly_pos_finite_const =
            |m: &Module, v: V| -> bool { const_fp_val(m, v).is_some_and(|x| x >= 1.0e-30) };
        let is_nonzero_finite_const =
            |m: &Module, v: V| -> bool { const_fp_val(m, v).is_some_and(|x| x.abs() >= 1.0e-30) };
        let is_clamped_minmax = |m: &Module, fid: u32, args: &[V]| -> bool {
            let fname = m.funcs[fid as usize].name.as_str();
            let code = args.first().and_then(|&a| m.int_k(a)).map(|(_, c)| c);
            if !fname.starts_with("dx.op.binary.") || args.len() != 3 {
                return false;
            }
            let opp_code = match code {
                Some(35) => 36u64, // FMax(FMin(x, hi), lo)
                Some(36) => 35u64, // FMin(FMax(x, lo), hi)
                _ => return false,
            };
            let inner_v = if is_finite_fp_const(m, args[1]) {
                args[2]
            } else if is_finite_fp_const(m, args[2]) {
                args[1]
            } else {
                return false;
            };
            let V::Inst(iid) = inner_v else { return false };
            if let Op::Call(ifid, iargs) = &m.insts[iid as usize].op
                && iargs.len() == 3
                && m.funcs[*ifid as usize].name.starts_with("dx.op.binary.")
                && iargs.first().and_then(|&a| m.int_k(a)).map(|(_, c)| c) == Some(opp_code)
            {
                return is_finite_fp_const(m, iargs[1]) || is_finite_fp_const(m, iargs[2]);
            }
            false
        };
        let val_may_pole = |m: &Module, poles: &[bool], v: V| -> bool {
            match v {
                V::Inst(id) => poles[id as usize],
                V::Const(ci) => {
                    let (cty, cval) = &m.consts[ci as usize];
                    match cval {
                        super::Const::Float(bits) => (bits & 0x7F80_0000) == 0x7F80_0000,
                        super::Const::Half(bits) => (bits & 0x7C00) == 0x7C00,
                        super::Const::Undef => matches!(
                            m.types[cty.0 as usize],
                            TypeDef::Float | TypeDef::Half | TypeDef::Double
                        ),
                        _ => false,
                    }
                }
                _ => false,
            }
        };
        let is_nonneg_finite = |m: &Module, poles: &[bool], v: V| -> bool {
            if const_fp_val(m, v).is_some_and(|x| x >= 0.0) {
                return true;
            }
            let V::Inst(id) = v else { return false };
            if poles[id as usize] {
                return false;
            }
            match &m.insts[id as usize].op {
                Op::Bin(Bin::Mul, a, b) => a == b,
                Op::Call(fid, args) => {
                    let fname = m.funcs[*fid as usize].name.as_str();
                    let code = args.first().and_then(|&a| m.int_k(a)).map(|(_, c)| c);
                    if fname.starts_with("dx.op.unary.") && matches!(code, Some(6 | 7)) {
                        // FAbs(6) of non-pole or Saturate(7)
                        true
                    } else if fname.starts_with("dx.op.binary.")
                        && code == Some(35)
                        && args.len() == 3
                    {
                        // FMax(x, c >= 0) of non-pole
                        const_fp_val(m, args[1]).is_some_and(|x| x >= 0.0)
                            || const_fp_val(m, args[2]).is_some_and(|x| x >= 0.0)
                    } else {
                        false
                    }
                }
                _ => false,
            }
        };
        let is_provably_pos_finite = |m: &Module, poles: &[bool], v: V| -> bool {
            if is_strictly_pos_finite_const(m, v) {
                return true;
            }
            let V::Inst(id) = v else { return false };
            if poles[id as usize] {
                return false;
            }
            match &m.insts[id as usize].op {
                Op::Call(fid, args)
                    if args.len() == 3
                        && m.funcs[*fid as usize].name.starts_with("dx.op.binary.")
                        && args.first().and_then(|&a| m.int_k(a)).map(|(_, c)| c) == Some(35) =>
                {
                    // FMax(x, +eps) where x is non-pole -> strictly in [+eps, MAX_FINITE]
                    (is_strictly_pos_finite_const(m, args[1]) && !val_may_pole(m, poles, args[2]))
                        || (is_strictly_pos_finite_const(m, args[2])
                            && !val_may_pole(m, poles, args[1]))
                }
                Op::Bin(Bin::Add, a, b) => {
                    (is_strictly_pos_finite_const(m, *a) && is_nonneg_finite(m, poles, *b))
                        || (is_strictly_pos_finite_const(m, *b) && is_nonneg_finite(m, poles, *a))
                }
                Op::Call(fid, args)
                    if args.len() == 4
                        && m.funcs[*fid as usize].name.starts_with("dx.op.tertiary.")
                        && args.first().and_then(|&a| m.int_k(a)).map(|(_, c)| c) == Some(46) =>
                {
                    // FMad(x, x, +eps) -> x^2 + eps >= eps > 0
                    args[1] == args[2]
                        && !val_may_pole(m, poles, args[1])
                        && is_strictly_pos_finite_const(m, args[3])
                }
                _ => false,
            }
        };
        if c5_v2 {
            let rpo = self.dominator_tree().order;
            for _ in 0..16 {
                let mut grew = false;
                for &bi in &rpo {
                    let blk = &self.blocks[bi];
                    for &id in blk.phis.iter().chain(&blk.body) {
                        if !live[id as usize] || may_carry_pole[id as usize] {
                            continue;
                        }
                        let inst = &self.insts[id as usize];
                        let is_fp = matches!(
                            self.types[inst.ty.0 as usize],
                            TypeDef::Float | TypeDef::Half | TypeDef::Double
                        );
                        let is_pole = match &inst.op {
                            // Guaranteed finite barriers: never carry a pole.
                            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => false,
                            Op::Bin(Bin::SDiv, num, denom) if is_fp => {
                                if is_nonzero_finite_const(self, *denom)
                                    || is_provably_pos_finite(self, &may_carry_pole, *denom)
                                {
                                    val_may_pole(self, &may_carry_pole, *num)
                                } else {
                                    true
                                }
                            }
                            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b) if is_fp => {
                                val_may_pole(self, &may_carry_pole, *a)
                                    || val_may_pole(self, &may_carry_pole, *b)
                            }
                            Op::Select(_, t, f) => {
                                val_may_pole(self, &may_carry_pole, *t)
                                    || val_may_pole(self, &may_carry_pole, *f)
                            }
                            Op::Phi(edges) => edges
                                .iter()
                                .any(|&(v, _)| val_may_pole(self, &may_carry_pole, v)),
                            Op::Cast(Cast::FpExt | Cast::FpTrunc | Cast::Bitcast, src) => {
                                val_may_pole(self, &may_carry_pole, *src)
                            }
                            Op::Call(fid, args) => {
                                let fname = self.funcs[*fid as usize].name.as_str();
                                let code =
                                    args.first().and_then(|&a| self.int_k(a)).map(|(_, c)| c);
                                if fname.starts_with("dx.op.unary.") {
                                    match code {
                                        // `Saturate` clamps `±Inf`/`NaN` to `[0, 1]` on D3D12.
                                        Some(7) => false,
                                        // Tan(14) always has poles; Log(23)/Rsqrt(25) only when
                                        // argument is not provably strictly positive & finite.
                                        Some(14) => true,
                                        Some(23 | 25) => !args.get(1).is_some_and(|&a| {
                                            is_provably_pos_finite(self, &may_carry_pole, a)
                                        }),
                                        _ => args
                                            .iter()
                                            .skip(1)
                                            .any(|&a| val_may_pole(self, &may_carry_pole, a)),
                                    }
                                } else if fname.starts_with("dx.op.binary.") && is_fp {
                                    match code {
                                        // Two-sided finite `clamp(x, lo, hi)` kills `±Inf` and `NaN`;
                                        // single-sided `FMax`/`FMin` propagates conservatively.
                                        Some(35 | 36) => {
                                            !is_clamped_minmax(self, *fid, args)
                                                && args.iter().skip(1).any(|&a| {
                                                    val_may_pole(self, &may_carry_pole, a)
                                                })
                                        }
                                        // `FMod` / unknown float binary intrinsics may create poles.
                                        _ => true,
                                    }
                                } else if fname.starts_with("dx.op.tertiary.")
                                    || fname.starts_with("dx.op.dot")
                                    || fname == "dx.op.legacyF32ToF16"
                                    || fname == "dx.op.legacyF16ToF32"
                                {
                                    args.iter()
                                        .skip(1)
                                        .any(|&a| val_may_pole(self, &may_carry_pole, a))
                                } else {
                                    false
                                }
                            }
                            _ => false,
                        };
                        if is_pole {
                            may_carry_pole[id as usize] = true;
                            grew = true;
                        }
                    }
                }
                if !grew {
                    break;
                }
            }
        }

        // Legacy 1-hop pole/singularity detector preserved verbatim when `C5_CLASS_CONE_V2` is off.
        let is_pole_val = |m: &Module, v: V| -> bool {
            let V::Inst(id) = v else { return false };
            match &m.insts[id as usize].op {
                Op::Bin(Bin::SDiv, _, _) => {
                    matches!(
                        m.types[m.insts[id as usize].ty.0 as usize],
                        TypeDef::Float | TypeDef::Half | TypeDef::Double
                    )
                }
                Op::Call(fid, args) => {
                    let fname = m.funcs[*fid as usize].name.as_str();
                    let code = args.first().and_then(|&a| m.int_k(a)).map(|(_, c)| c);
                    // Tan(14), Rsqrt(25), Log(23)
                    fname.starts_with("dx.op.unary.") && matches!(code, Some(14 | 23 | 25))
                }
                _ => false,
            }
        };

        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut changed = false;
        for (sel_id, mul_v) in legacy_sels {
            if !live[sel_id as usize] || in_cone[sel_id as usize] {
                continue;
            }
            // Keep the guard if either multiplicand originates from a pole/singularity
            // (zero-firefly protection on `0.0 * rcp(0.0)` / `0.0 * rsq(0.0)` / `0.0 * log(0.0)`).
            if let V::Inst(mul_id) = mul_v
                && let Op::Bin(Bin::Mul, a, b) = self.insts[mul_id as usize].op
            {
                let pole_hit = if c5_v2 {
                    val_may_pole(self, &may_carry_pole, a) || val_may_pole(self, &may_carry_pole, b)
                } else {
                    is_pole_val(self, a) || is_pole_val(self, b)
                };
                if pole_hit {
                    continue;
                }
            }
            repl[sel_id as usize] = Some(mul_v);
            changed = true;
        }

        if changed {
            self.apply_replacements(&repl);
        }
        changed
    }

    // =========================================================================
    // PASS C41-3: Dominator + Demand-Driven Guarded-Select Elimination
    // =========================================================================

    /// Eliminates `select(guard, new, old)` whenever every downstream reader is provably
    /// dominated or masked by `guard`, using full dominator-subtree edge-guard propagation
    /// (covering multi-predecessor diamonds and loops nested inside `if (guard)`) while
    /// enforcing strict safety exclusions on divisions, texture samples, atomics, UAV stores,
    /// and cross-lane wave/quad intrinsics.
    pub(crate) fn c41_demand_guarded_select_elim(&mut self) -> bool {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum GuardNeed {
            Unused,
            OnlyTrue(u32),
            OnlyFalse(u32),
            All,
        }

        let n = self.insts.len();
        let nb = self.blocks.len();
        if n == 0 || nb == 0 {
            return false;
        }
        let tree = self.dominator_tree();
        if tree.order.is_empty() {
            return false;
        }
        let mut reached = vec![false; nb];
        for &b in &tree.order {
            reached[b] = true;
        }

        // Fast check: skip if no `Select` has an instruction condition.
        let mut any_inst_sel = false;
        for &bi in &tree.order {
            for &id in &self.blocks[bi].body {
                if matches!(self.insts[id as usize].op, Op::Select(V::Inst(_), _, _)) {
                    any_inst_sel = true;
                    break;
                }
            }
            if any_inst_sel {
                break;
            }
        }
        if !any_inst_sel {
            return false;
        }

        // 1. Propagate dominating branch-edge guards `(cond_id, holds)` down the dominator tree.
        //    Whenever `p -> b` is the unique incoming edge to `b` (`tree.preds[b].len() == 1`)
        //    from `CondBr(V::Inst(c), t, f)` with `t != f`, `c == (b == t)` holds across the
        //    ENTIRE dominator subtree rooted at `b` — including multi-pred diamonds & loops inside!
        let mut dom_guards: Vec<Vec<(u32, bool)>> = vec![Vec::new(); nb];
        for &bi in &tree.order {
            if bi == 0 {
                continue;
            }
            let idom = tree.idom[bi];
            if idom < nb && idom != bi {
                dom_guards[bi] = dom_guards[idom].clone();
            }
            if tree.preds[bi].len() == 1 {
                let p = tree.preds[bi][0];
                if let Some(Term::CondBr(V::Inst(cid), t, f)) = self.blocks[p].term
                    && t != f
                {
                    let holds = bi == t;
                    let fact = (cid, holds);
                    if !dom_guards[bi].contains(&fact) && dom_guards[bi].len() < 8 {
                        dom_guards[bi].push(fact);
                    }
                }
            }
        }

        let fact_implies_true = |m: &Module, facts: &[(u32, bool)], sel_cond: u32| -> bool {
            facts.iter().any(|&(g, holds)| {
                if holds {
                    bool_implies_true(m, g, sel_cond, 4)
                } else {
                    is_bool_not(m, sel_cond, g) || is_bool_not(m, g, sel_cond)
                }
            })
        };
        let fact_implies_false = |m: &Module, facts: &[(u32, bool)], sel_cond: u32| -> bool {
            facts.iter().any(|&(g, holds)| {
                if !holds {
                    g == sel_cond || bool_false_implies_false(m, g, sel_cond, 4)
                } else {
                    is_bool_not(m, g, sel_cond)
                        || is_bool_not(m, sel_cond, g)
                        || bool_implies_false(m, g, sel_cond, 4)
                }
            })
        };
        let need_implies_true = |m: &Module, d: GuardNeed, sel_cond: u32| -> bool {
            match d {
                GuardNeed::OnlyTrue(g) => bool_implies_true(m, g, sel_cond, 4),
                GuardNeed::OnlyFalse(g) => {
                    is_bool_not(m, sel_cond, g) || is_bool_not(m, g, sel_cond)
                }
                _ => false,
            }
        };
        let need_implies_false = |m: &Module, d: GuardNeed, sel_cond: u32| -> bool {
            match d {
                GuardNeed::OnlyFalse(g) => {
                    g == sel_cond || bool_false_implies_false(m, g, sel_cond, 4)
                }
                GuardNeed::OnlyTrue(g) => {
                    is_bool_not(m, g, sel_cond)
                        || is_bool_not(m, sel_cond, g)
                        || bool_implies_false(m, g, sel_cond, 4)
                }
                _ => false,
            }
        };
        let join_need = |m: &Module, a: GuardNeed, b: GuardNeed| -> GuardNeed {
            match (a, b) {
                (GuardNeed::Unused, x) | (x, GuardNeed::Unused) => x,
                (GuardNeed::All, _) | (_, GuardNeed::All) => GuardNeed::All,
                (GuardNeed::OnlyTrue(x), GuardNeed::OnlyTrue(y)) => {
                    if x == y {
                        GuardNeed::OnlyTrue(x)
                    } else if bool_implies_true(m, x, y, 4) {
                        GuardNeed::OnlyTrue(y)
                    } else if bool_implies_true(m, y, x, 4) {
                        GuardNeed::OnlyTrue(x)
                    } else {
                        GuardNeed::All
                    }
                }
                (GuardNeed::OnlyFalse(x), GuardNeed::OnlyFalse(y)) if x == y => {
                    GuardNeed::OnlyFalse(x)
                }
                _ => GuardNeed::All,
            }
        };

        // 2. Strict instruction safety classifier for masked-only demand propagation.
        //    Divisions, texture samples, atomics, UAV stores, and wave/quad ops MUST NEVER
        //    inherit a non-CFG masked select demand (only CFG dominance can guard them).
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum SafetyKind {
            /// Safe to propagate downstream masked select demand (`OnlyTrue`/`OnlyFalse`).
            PureMaskedOk,
            /// Lane-local side effect or trap/memory op: safe ONLY under CFG `dom_guards`!
            CfgGuardOnly,
            /// Cross-lane wave/quad/implicit-deriv/rayQuery: ALWAYS requires `GuardNeed::All`!
            NeverMasked,
        }
        let effects = self.effects();
        let fn_safety: Vec<SafetyKind> = self
            .funcs
            .iter()
            .map(|f| {
                let op = f.name.strip_prefix("dx.op.").unwrap_or(f.name.as_str());
                if op.starts_with("wave")
                    || op.starts_with("quad")
                    || op.starts_with("deriv")
                    || op == "sample.f32"
                    || op == "sample.i32"
                    || op.starts_with("sampleBias")
                    || op.starts_with("sampleCmp.")
                    || op.starts_with("calculateLOD")
                    || op.starts_with("rayQuery_")
                    || op == "barrier"
                {
                    SafetyKind::NeverMasked
                } else if is_strictly_lane_pure_dxop(op) {
                    SafetyKind::PureMaskedOk
                } else {
                    // Explicit-LOD texture loads/samples, buffer loads, UAV stores, atomics, discard
                    SafetyKind::CfgGuardOnly
                }
            })
            .collect();

        // Map each instruction to its block.
        let mut inst_blk = vec![usize::MAX; n];
        for &bi in &tree.order {
            for &id in self.blocks[bi].phis.iter().chain(&self.blocks[bi].body) {
                inst_blk[id as usize] = bi;
            }
        }

        // Compute the strongest single GuardNeed from a block's CFG dominator guards.
        let cfg_need_for = |bi: usize| -> GuardNeed {
            match dom_guards[bi].last().copied() {
                Some((g, true)) => GuardNeed::OnlyTrue(g),
                Some((g, false)) => GuardNeed::OnlyFalse(g),
                None => GuardNeed::All,
            }
        };

        // 3. Backward demand-driven fixed point.
        let mut need = vec![GuardNeed::Unused; n];
        let mut work: Vec<u32> = Vec::with_capacity(n / 4);
        let mut in_work = vec![false; n];
        let raise = |v: V,
                     delta: GuardNeed,
                     m: &Module,
                     need: &mut [GuardNeed],
                     work: &mut Vec<u32>,
                     in_work: &mut [bool]| {
            if delta == GuardNeed::Unused {
                return;
            }
            let V::Inst(id) = v else { return };
            let idx = id as usize;
            let joined = join_need(m, need[idx], delta);
            if joined != need[idx] {
                need[idx] = joined;
                if !in_work[idx] {
                    in_work[idx] = true;
                    work.push(id);
                }
            }
        };

        // Seed roots: side effects and branch conditions.
        for &bi in &tree.order {
            let blk = &self.blocks[bi];
            let cfg_d = cfg_need_for(bi);
            if let Some(Term::CondBr(c, _, _)) = blk.term {
                raise(c, cfg_d, self, &mut need, &mut work, &mut in_work);
            }
            for &id in &blk.body {
                match &self.insts[id as usize].op {
                    Op::Store(p, v) => {
                        raise(*p, cfg_d, self, &mut need, &mut work, &mut in_work);
                        raise(*v, cfg_d, self, &mut need, &mut work, &mut in_work);
                    }
                    Op::AtomicRmw(_, p, v) => {
                        raise(*p, cfg_d, self, &mut need, &mut work, &mut in_work);
                        raise(*v, cfg_d, self, &mut need, &mut work, &mut in_work);
                    }
                    Op::CmpXchg(p, c, v) => {
                        raise(*p, cfg_d, self, &mut need, &mut work, &mut in_work);
                        raise(*c, cfg_d, self, &mut need, &mut work, &mut in_work);
                        raise(*v, cfg_d, self, &mut need, &mut work, &mut in_work);
                    }
                    Op::Call(fid, args) if effects[*fid as usize] == opt::Effect::Writes => {
                        let d = match fn_safety[*fid as usize] {
                            SafetyKind::NeverMasked => GuardNeed::All,
                            SafetyKind::CfgGuardOnly | SafetyKind::PureMaskedOk => cfg_d,
                        };
                        for &arg in args {
                            raise(arg, d, self, &mut need, &mut work, &mut in_work);
                        }
                    }
                    _ => {}
                }
            }
        }

        // Propagate demands backward.
        while let Some(id) = work.pop() {
            let idx = id as usize;
            in_work[idx] = false;
            let cur = need[idx];
            if cur == GuardNeed::Unused {
                continue;
            }
            let bi = inst_blk[idx];
            let cfg_d = if bi < nb {
                cfg_need_for(bi)
            } else {
                GuardNeed::All
            };
            match &self.insts[idx].op {
                // STRICT EXCLUSION: divisions & remainders MUST NOT propagate non-CFG masked demand!
                Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, a, b) => {
                    raise(*a, cfg_d, self, &mut need, &mut work, &mut in_work);
                    raise(*b, cfg_d, self, &mut need, &mut work, &mut in_work);
                }
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
                    raise(*a, cur, self, &mut need, &mut work, &mut in_work);
                    raise(*b, cur, self, &mut need, &mut work, &mut in_work);
                }
                Op::Cast(_, a) | Op::Extract(a, _) => {
                    raise(*a, cur, self, &mut need, &mut work, &mut in_work);
                }
                Op::Select(cond, t, f) => {
                    if let V::Inst(cid) = *cond {
                        let c_true = need_implies_true(self, cur, cid)
                            || (bi < nb && fact_implies_true(self, &dom_guards[bi], cid));
                        let c_false = need_implies_false(self, cur, cid)
                            || (bi < nb && fact_implies_false(self, &dom_guards[bi], cid));
                        if c_true {
                            raise(*t, cur, self, &mut need, &mut work, &mut in_work);
                        } else if c_false {
                            raise(*f, cur, self, &mut need, &mut work, &mut in_work);
                        } else {
                            let t_need = match cur {
                                GuardNeed::OnlyTrue(g) if bool_implies_true(self, g, cid, 4) => {
                                    GuardNeed::OnlyTrue(g)
                                }
                                _ => GuardNeed::OnlyTrue(cid),
                            };
                            raise(*cond, cur, self, &mut need, &mut work, &mut in_work);
                            raise(*t, t_need, self, &mut need, &mut work, &mut in_work);
                            raise(
                                *f,
                                GuardNeed::OnlyFalse(cid),
                                self,
                                &mut need,
                                &mut work,
                                &mut in_work,
                            );
                        }
                    } else {
                        raise(*cond, cur, self, &mut need, &mut work, &mut in_work);
                        raise(*t, cur, self, &mut need, &mut work, &mut in_work);
                        raise(*f, cur, self, &mut need, &mut work, &mut in_work);
                    }
                }
                Op::Phi(edges) if bi < nb => {
                    for &(val, from_blk) in edges {
                        if !reached[from_blk] {
                            continue;
                        }
                        let edge_d = if let Some(Term::CondBr(V::Inst(c), t, f)) =
                            self.blocks[from_blk].term
                            && t != f
                        {
                            if t == bi {
                                GuardNeed::OnlyTrue(c)
                            } else if f == bi {
                                GuardNeed::OnlyFalse(c)
                            } else {
                                cfg_need_for(from_blk)
                            }
                        } else {
                            cfg_need_for(from_blk)
                        };
                        raise(val, edge_d, self, &mut need, &mut work, &mut in_work);
                    }
                }
                Op::Gep(_, base, indices) => {
                    raise(*base, cfg_d, self, &mut need, &mut work, &mut in_work);
                    for &index in indices {
                        raise(index, cfg_d, self, &mut need, &mut work, &mut in_work);
                    }
                }
                Op::Load(ptr) => {
                    raise(*ptr, cfg_d, self, &mut need, &mut work, &mut in_work);
                }
                Op::Call(fid, args) => {
                    let d = match fn_safety[*fid as usize] {
                        SafetyKind::PureMaskedOk => cur,
                        SafetyKind::CfgGuardOnly => cfg_d,
                        SafetyKind::NeverMasked => GuardNeed::All,
                    };
                    for &arg in args {
                        raise(arg, d, self, &mut need, &mut work, &mut in_work);
                    }
                }
                other => {
                    for_each_operand(other, |a| {
                        raise(a, GuardNeed::All, self, &mut need, &mut work, &mut in_work);
                    });
                }
            }
        }

        // 4. Globally replace selects whose demand or dominating CFG guard fixes their condition,
        //    and bypass selects on operands in blocks whose `dom_guards` prove the condition.
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut changed = false;

        for &bi in &tree.order {
            let facts = &dom_guards[bi];
            for &id in &self.blocks[bi].body {
                let idx = id as usize;
                let cur = need[idx];
                if cur == GuardNeed::Unused {
                    continue;
                }
                if let Op::Select(V::Inst(cid), t, f) = self.insts[idx].op {
                    if need_implies_true(self, cur, cid) || fact_implies_true(self, facts, cid) {
                        repl[idx] = Some(t);
                        changed = true;
                    } else if need_implies_false(self, cur, cid)
                        || fact_implies_false(self, facts, cid)
                    {
                        repl[idx] = Some(f);
                        changed = true;
                    }
                }
            }
        }

        // Also bypass selects directly on operands inside CFG-dominated blocks (respecting
        // NeverMasked exclusions for cross-lane wave/quad/implicit-sample calls).
        let bypass_by_facts = |m: &Module, mut v: V, facts: &[(u32, bool)]| -> V {
            let mut hops = 0u8;
            while let V::Inst(sid) = v
                && hops < 8
            {
                let Op::Select(V::Inst(cid), t, f) = m.insts[sid as usize].op else {
                    break;
                };
                if fact_implies_true(m, facts, cid) {
                    v = t;
                    hops += 1;
                } else if fact_implies_false(m, facts, cid) {
                    v = f;
                    hops += 1;
                } else {
                    break;
                }
            }
            v
        };

        let mut op_patches: Vec<(usize, Op)> = Vec::new();
        let mut term_patches: Vec<(usize, V)> = Vec::new();
        for &bi in &tree.order {
            let facts = &dom_guards[bi];
            if !facts.is_empty() {
                if let Some(Term::CondBr(c, _, _)) = self.blocks[bi].term {
                    let nc = bypass_by_facts(self, c, facts);
                    if nc != c {
                        term_patches.push((bi, nc));
                    }
                }
                for &id in &self.blocks[bi].body {
                    let idx = id as usize;
                    if repl[idx].is_some() {
                        continue;
                    }
                    if let Op::Call(fid, _) = self.insts[idx].op
                        && fn_safety[fid as usize] == SafetyKind::NeverMasked
                    {
                        continue;
                    }
                    let mut op = self.insts[idx].op.clone();
                    let mut mod_any = false;
                    rewrite_operands(&mut op, |v| {
                        let nv = bypass_by_facts(self, v, facts);
                        if nv != v {
                            mod_any = true;
                        }
                        nv
                    });
                    if mod_any {
                        op_patches.push((idx, op));
                    }
                }
            }
            // Bypass Phi edges using each incoming block's full `dom_guards` + edge guard.
            for &pid in &self.blocks[bi].phis {
                let idx = pid as usize;
                let Op::Phi(ref edges) = self.insts[idx].op else {
                    continue;
                };
                let mut any = false;
                let mut next_edges = Vec::with_capacity(edges.len());
                for &(val, from_blk) in edges {
                    let nv = if reached[from_blk] {
                        let mut edge_facts = dom_guards[from_blk].clone();
                        if let Some(Term::CondBr(V::Inst(c), t, f)) = self.blocks[from_blk].term
                            && t != f
                        {
                            if t == bi {
                                edge_facts.push((c, true));
                            } else if f == bi {
                                edge_facts.push((c, false));
                            }
                        }
                        if edge_facts.is_empty() {
                            val
                        } else {
                            bypass_by_facts(self, val, &edge_facts)
                        }
                    } else {
                        val
                    };
                    if nv != val {
                        any = true;
                    }
                    next_edges.push((nv, from_blk));
                }
                if any {
                    op_patches.push((idx, Op::Phi(next_edges)));
                }
            }
        }

        if !op_patches.is_empty() || !term_patches.is_empty() {
            for (idx, op) in op_patches {
                self.insts[idx].op = op;
            }
            for (bi, nc) in term_patches {
                if let Some(Term::CondBr(_, t, f)) = self.blocks[bi].term {
                    self.blocks[bi].term = Some(Term::CondBr(nc, t, f));
                }
            }
            changed = true;
        }
        if changed {
            self.apply_replacements(&repl);
        }
        changed
    }

    // =========================================================================
    // PASS C41-4: Wave-Skip Guarded-Select Recovery (`WaveActiveAnyTrue`)
    // =========================================================================

    /// Recovers structured `WaveActiveAnyTrue(guard)` uniform skip branches around expensive
    /// side-effect-free private dependency cones feeding one or more same-guard `Select` ops.
    ///
    /// Exact lane semantics:
    /// ```llvm
    ///   %any = call i1 @dx.op.waveAnyTrue(i32 113, i1 %guard)
    ///   br i1 %any, label %cone, label %merge
    /// cone:
    ///   ; private cone instructions + root selects `%s_k = select %guard, %new_k, %old_k`
    ///   br label %merge
    /// merge:
    ///   %res_k = phi T [ %s_k, %cone ], [ %old_k, %pre ]
    /// ```
    pub(crate) fn c41_wave_skip_guarded_select(&mut self) -> bool {
        let nb = self.blocks.len();
        if self.insts.is_empty() || nb == 0 {
            return false;
        }
        // Skip mesh shaders (keep mesh blocks clean for `fold_mesh_wave32` & avoid adding
        // `WAVE_OPS` on mesh pipelines where drivers prefer flat wave-free execution).
        if self.opt_is_mesh {
            return false;
        }

        let mut any_changed = false;
        // Cap total splits per module to avoid excessive CFG growth on gigantic shaders.
        const MAX_SPLITS_PER_MODULE: usize = 12;
        let mut splits_done = 0usize;

        while splits_done < MAX_SPLITS_PER_MODULE {
            let n = self.insts.len();
            let reached = self.reached();
            let (scc_id, in_cycle) = self.cfg_cycle_info(&reached);

            // Exclude blocks in `rayQuery_Proceed` loop SCCs (bvh_auto invariant).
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

            // Compute exact global use counts across all reached blocks.
            let mut total_uses = vec![0usize; n];
            let mut used_in_phi_or_br = vec![false; n];
            for (bi, blk) in self.blocks.iter().enumerate() {
                if !reached[bi] {
                    continue;
                }
                for &pid in &blk.phis {
                    for_each_operand(&self.insts[pid as usize].op, |v| {
                        if let V::Inst(src) = v {
                            total_uses[src as usize] += 1;
                            used_in_phi_or_br[src as usize] = true;
                        }
                    });
                }
                for &id in &blk.body {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(src) = v {
                            total_uses[src as usize] += 1;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                    total_uses[c as usize] += 1;
                    used_in_phi_or_br[c as usize] = true;
                }
            }

            let effects = self.effects();
            let mut best_plan: Option<WaveSkipPlan> = None;

            for (bi, blk) in self.blocks.iter().enumerate() {
                if !reached[bi] || blk.body.len() < WAVE_SKIP_MIN_INSTS + 1 {
                    continue;
                }
                if in_cycle[bi] && rq_sccs.contains(&scc_id[bi]) {
                    continue;
                }

                // Map instruction id -> position within `bi.body`.
                let mut pos_in_blk: HashMap<u32, usize> = HashMap::with_capacity(blk.body.len());
                for (pos, &id) in blk.body.iter().enumerate() {
                    pos_in_blk.insert(id, pos);
                }

                // Group candidate selects by `(guard_id, inverted)` where `inverted == false`
                // means `select(guard, new, old)` and `inverted == true` means `select(guard, old, new)`.
                // (Wait: for `select(guard, old, new)`, the expensive cone runs when `guard == false`!
                //  We handle `inverted == false` directly with `WaveActiveAnyTrue(guard)`, and
                //  `inverted == true` with `WaveActiveAnyTrue(!guard)`!)
                let mut groups: HashMap<(u32, bool), Vec<usize>> = HashMap::new();
                for (pos, &id) in blk.body.iter().enumerate() {
                    let Op::Select(V::Inst(g), t, f) = self.insts[id as usize].op else {
                        continue;
                    };
                    if total_uses[id as usize] == 0 {
                        continue;
                    }
                    // Skip legacy_mul guards (too cheap/tiny and handled by `class_cone`).
                    if match_legacy_mul_select(self, id).is_some() {
                        continue;
                    }
                    let t_in_blk = matches!(t, V::Inst(ti) if pos_in_blk.contains_key(&ti));
                    let f_in_blk = matches!(f, V::Inst(fi) if pos_in_blk.contains_key(&fi));
                    if t_in_blk {
                        groups.entry((g, false)).or_default().push(pos);
                    }
                    if f_in_blk {
                        groups.entry((g, true)).or_default().push(pos);
                    }
                }

                for ((guard_id, inverted), sel_positions) in groups {
                    if sel_positions.is_empty() {
                        continue;
                    }
                    let guard_pos = pos_in_blk.get(&guard_id).copied();

                    // Filter to valid root selects whose `old` arm is NOT defined by another root
                    // select in this group and whose `new` arm is distinct from `old` and `guard`.
                    let mut root_positions: Vec<usize> = Vec::new();
                    let mut root_set: HashSet<u32> = HashSet::new();
                    for &spos in &sel_positions {
                        let sid = blk.body[spos];
                        let Op::Select(_, t, f) = self.insts[sid as usize].op else {
                            continue;
                        };
                        let (new_v, old_v) = if inverted { (f, t) } else { (t, f) };
                        if new_v == old_v {
                            continue;
                        }
                        if matches!(old_v, V::Inst(oi) if root_set.contains(&oi)) {
                            continue;
                        }
                        if root_positions.len() >= WAVE_SKIP_MAX_PHIS {
                            break;
                        }
                        root_positions.push(spos);
                        root_set.insert(sid);
                    }
                    if root_positions.is_empty() {
                        continue;
                    }

                    // Ensure no non-cone instruction between `first_root` and `last_root` consumes
                    // any root select before `split_pos`: clamp `split_pos` to the earliest external
                    // user in `blk.body` of any root select, dropping roots after `split_pos`.
                    let mut split_pos = *root_positions.last().unwrap();
                    let mut trimmed = true;
                    while trimmed {
                        trimmed = false;
                        for (p, &uid) in blk.body.iter().enumerate().take(split_pos + 1) {
                            if root_set.contains(&uid) {
                                continue;
                            }
                            let mut uses_root = false;
                            for_each_operand(&self.insts[uid as usize].op, |v| {
                                if let V::Inst(src) = v
                                    && root_set.contains(&src)
                                {
                                    uses_root = true;
                                }
                            });
                            if uses_root {
                                // Cannot place `uid` in `prefix` before a root it uses!
                                // Restrict `split_pos` to strictly before `p`.
                                if p == 0 {
                                    root_positions.clear();
                                    root_set.clear();
                                    break;
                                }
                                split_pos = p - 1;
                                root_positions.retain(|&rp| rp <= split_pos);
                                root_set.clear();
                                for &rp in &root_positions {
                                    root_set.insert(blk.body[rp]);
                                }
                                if let Some(&last_rp) = root_positions.last() {
                                    split_pos = last_rp;
                                    trimmed = true;
                                }
                                break;
                            }
                        }
                    }
                    if root_positions.is_empty() {
                        continue;
                    }

                    // Collect `old` values pinned outside the cone (must remain in `prefix`).
                    let mut pinned_old: HashSet<u32> = HashSet::new();
                    pinned_old.insert(guard_id);
                    for &rp in &root_positions {
                        let sid = blk.body[rp];
                        if let Op::Select(_, t, f) = self.insts[sid as usize].op {
                            let old_v = if inverted { t } else { f };
                            if let V::Inst(oi) = old_v {
                                pinned_old.insert(oi);
                            }
                        }
                    }

                    // Reverse linear scan from `split_pos` down to `guard_pos + 1` (or `0`)
                    // computing the exact maximal closed private dependency cone `C`.
                    let min_pos = guard_pos.map_or(0, |gp| gp + 1);
                    let mut in_cone: HashSet<u32> = HashSet::new();
                    let mut cone_uses: HashMap<u32, usize> = HashMap::new();
                    for &rp in &root_positions {
                        let sid = blk.body[rp];
                        in_cone.insert(sid);
                        if let Op::Select(_, t, f) = self.insts[sid as usize].op {
                            let new_v = if inverted { f } else { t };
                            if let V::Inst(ni) = new_v {
                                *cone_uses.entry(ni).or_insert(0) += 1;
                            }
                        }
                    }

                    // Track the latest `Effect::Writes` position seen while scanning backward:
                    // read-only memory loads CANNOT move across a later write in `blk.body`!
                    let mut write_after_pos = false;
                    let mut cone_inst_count = 0usize;
                    let mut cone_cost = 0usize;

                    for pos in (min_pos..=split_pos).rev() {
                        let id = blk.body[pos];
                        if root_set.contains(&id) {
                            continue;
                        }
                        let is_write = self.class(id, |c| effects[c]) == opt::Effect::Writes;
                        if is_write {
                            write_after_pos = true;
                            continue;
                        }
                        if pinned_old.contains(&id) || used_in_phi_or_br[id as usize] {
                            continue;
                        }
                        if cone_uses.get(&id).copied().unwrap_or(0) != total_uses[id as usize]
                            || total_uses[id as usize] == 0
                        {
                            continue;
                        }
                        // Check strict side-effect & memory-ordering eligibility.
                        let eligible = match &self.insts[id as usize].op {
                            Op::Bin(..)
                            | Op::Cast(..)
                            | Op::Cmp(..)
                            | Op::Select(..)
                            | Op::Extract(..) => true,
                            Op::Call(fid, _) => {
                                let full = self.funcs[*fid as usize].name.as_str();
                                let op = full.strip_prefix("dx.op.").unwrap_or(full);
                                if is_cross_lane_or_side_effect_op(op) {
                                    false
                                } else if is_strictly_lane_pure_dxop(op) {
                                    true
                                } else if is_safe_explicit_ro_load(op) {
                                    !write_after_pos
                                } else {
                                    false
                                }
                            }
                            _ => false,
                        };
                        if !eligible {
                            continue;
                        }
                        in_cone.insert(id);
                        cone_inst_count += 1;
                        cone_cost += wave_skip_inst_cost(self, id);
                        for_each_operand(&self.insts[id as usize].op, |v| {
                            if let V::Inst(src) = v {
                                *cone_uses.entry(src).or_insert(0) += 1;
                            }
                        });
                    }

                    if cone_inst_count < WAVE_SKIP_MIN_INSTS || cone_cost < WAVE_SKIP_MIN_COST {
                        continue;
                    }

                    // Double-check no instruction in `prefix` (`0..=split_pos` not in `in_cone`)
                    // reads anything in `in_cone` (guaranteed by closure + root check, verified here).
                    let prefix_clean = blk.body[..=split_pos].iter().all(|&id| {
                        if in_cone.contains(&id) {
                            return true;
                        }
                        let mut ok = true;
                        for_each_operand(&self.insts[id as usize].op, |v| {
                            if let V::Inst(src) = v
                                && in_cone.contains(&src)
                            {
                                ok = false;
                            }
                        });
                        ok
                    });
                    if !prefix_clean {
                        continue;
                    }

                    // Keep only roots that actually have their `new` operand inside `in_cone`
                    // (otherwise that root isn't actually guarded by the skipped cone!).
                    let active_roots: Vec<u32> = root_positions
                        .iter()
                        .map(|&rp| blk.body[rp])
                        .filter(|&sid| {
                            if let Op::Select(_, t, f) = self.insts[sid as usize].op {
                                let new_v = if inverted { f } else { t };
                                matches!(new_v, V::Inst(ni) if in_cone.contains(&ni))
                            } else {
                                false
                            }
                        })
                        .collect();
                    if active_roots.is_empty() {
                        continue;
                    }
                    // Exclude any non-active root from `in_cone` so only true cone roots move.
                    let active_root_set: HashSet<u32> = active_roots.iter().copied().collect();
                    in_cone.retain(|id| !root_set.contains(id) || active_root_set.contains(id));

                    let candidate = WaveSkipPlan {
                        block: bi,
                        guard_id,
                        inverted,
                        split_pos,
                        in_cone,
                        roots: active_roots,
                        score: cone_cost,
                    };
                    if best_plan
                        .as_ref()
                        .is_none_or(|prev| candidate.score > prev.score)
                    {
                        best_plan = Some(candidate);
                    }
                }
            }

            let Some(plan) = best_plan else {
                break;
            };
            self.apply_wave_skip_plan(plan);
            any_changed = true;
            splits_done += 1;
        }
        any_changed
    }

    fn apply_wave_skip_plan(&mut self, plan: WaveSkipPlan) {
        let bi = plan.block;
        let ty_i1 = self.int(1);
        let fn_wave_any = self.declare_dx_op("waveAnyTrue", Attr::NoUnwind, ty_i1, &[ty_i1]);
        let op_wave_any = self.i32(113);
        let k_true = self.bool(true);

        let orig_body = std::mem::take(&mut self.blocks[bi].body);
        let old_term = self.blocks[bi].term.take();

        let mut prefix = Vec::with_capacity(plan.split_pos + 1);
        let mut cone_body = Vec::with_capacity(plan.in_cone.len());
        let mut tail = Vec::with_capacity(orig_body.len().saturating_sub(plan.split_pos + 1));

        for (pos, id) in orig_body.into_iter().enumerate() {
            if pos <= plan.split_pos {
                if plan.in_cone.contains(&id) {
                    cone_body.push(id);
                } else {
                    prefix.push(id);
                }
            } else {
                tail.push(id);
            }
        }

        let cone_blk = self.new_block();
        let merge_blk = self.new_block();

        // Emit `waveAnyTrue(guard)` (or `waveAnyTrue(!guard)` when inverted) at the end of `bi`.
        let cond_v = if plan.inverted {
            let not_id = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: ty_i1,
                op: Op::Bin(Bin::Xor, V::Inst(plan.guard_id), k_true),
            });
            prefix.push(not_id);
            V::Inst(not_id)
        } else {
            V::Inst(plan.guard_id)
        };
        let any_id = self.insts.len() as u32;
        self.insts.push(Inst {
            ty: ty_i1,
            op: Op::Call(fn_wave_any, vec![op_wave_any, cond_v]),
        });
        prefix.push(any_id);

        self.blocks[bi].body = prefix;
        self.blocks[bi].term = Some(Term::CondBr(V::Inst(any_id), cone_blk, merge_blk));

        self.blocks[cone_blk].body = cone_body;
        self.blocks[cone_blk].term = Some(Term::Br(merge_blk));

        // Build `Phi(sel_id from cone_blk, old_v from bi)` in `merge_blk` for every root select.
        let mut root_repl: HashMap<u32, V> = HashMap::with_capacity(plan.roots.len());
        for &sid in &plan.roots {
            let ty = self.insts[sid as usize].ty;
            let Op::Select(_, t, f) = self.insts[sid as usize].op else {
                continue;
            };
            let old_v = if plan.inverted { t } else { f };
            let phi_id = self.insts.len() as u32;
            self.insts.push(Inst {
                ty,
                op: Op::Phi(vec![(V::Inst(sid), cone_blk), (old_v, bi)]),
            });
            self.blocks[merge_blk].phis.push(phi_id);
            root_repl.insert(sid, V::Inst(phi_id));
        }

        self.blocks[merge_blk].body = tail;
        self.blocks[merge_blk].term = old_term;

        // Remap successor Phis from `bi` -> `merge_blk`.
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
                            *from = merge_blk;
                        }
                    }
                }
            }
        }

        // Rewrite all uses of each root select outside `cone_blk` and `merge_blk.phis` to its Phi.
        let merge_phis: HashSet<u32> = self.blocks[merge_blk].phis.iter().copied().collect();
        let nb_now = self.blocks.len();
        for blk_i in 0..nb_now {
            if blk_i == cone_blk {
                continue;
            }
            let ids: Vec<u32> = self.blocks[blk_i]
                .phis
                .iter()
                .chain(&self.blocks[blk_i].body)
                .copied()
                .collect();
            for id in ids {
                if blk_i == merge_blk && merge_phis.contains(&id) {
                    continue;
                }
                rewrite_operands(&mut self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && let Some(&nv) = root_repl.get(&src)
                    {
                        nv
                    } else {
                        v
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), t, f)) = self.blocks[blk_i].term
                && let Some(&nv) = root_repl.get(&c)
            {
                self.blocks[blk_i].term = Some(Term::CondBr(nv, t, f));
            }
        }
    }

    // =========================================================================
    // PASS C41-1: `fold_mesh_wave32` Multi-Wave Mesh Shader Folding
    // =========================================================================

    /// Folds an eligible multi-wave mesh shader (`32 * N` threads, `N in 2..=4`) into a
    /// single 32-thread Wave32 looping `N` times (`virtual_flat = host_flat + (iter << 5)`).
    ///
    /// Strictly requires:
    /// - `C41_FOLD_MESH_W32` enabled and caller targeting Wave32 (skipped on Wave64 AMD!).
    /// - Zero TGSM (`addrspace 3`) accesses, zero `dx.op.barrier`, zero wave/quad ops,
    ///   zero `threadId` (`93`), zero `rayQuery*`, zero UAV/global stores or atomics.
    /// - Exactly one reachable `dx.op.setMeshOutputCounts(168)` outside any loop, with
    ///   strictly thread-ID-independent `(verts, prims)` arguments, dominating every mesh
    ///   output (`emitIndices`, `storeVertexOutput`, `storePrimitiveOutput`) and forming a
    ///   single-entry post-counts region.
    pub(crate) fn c41_fold_mesh_wave32(&mut self, orig_threads: u32) -> bool {
        if self.opt_c41_mask & C41_FOLD_MESH_W32 == 0 {
            note_mesh_fold_reason("mask_off");
            return false;
        }
        if orig_threads <= 32 || !orig_threads.is_multiple_of(32) || orig_threads > 128 {
            note_mesh_fold_reason("bad_threads");
            return false;
        }
        let fold_iters = orig_threads / 32;
        let nb = self.blocks.len();
        let n = self.insts.len();
        if nb == 0 || n == 0 {
            note_mesh_fold_reason("empty");
            return false;
        }

        let cfg = self.forward_cfg();
        let mut reached = vec![false; nb];
        for &b in &cfg.rpo {
            reached[b] = true;
        }
        let (_scc_id, in_cycle) = self.cfg_cycle_info(&reached);

        // 1. Audit safety and locate `setMeshOutputCounts`, thread-ID calls, and mesh outputs.
        let mut counts_site: Option<(usize, usize, u32)> = None;
        let mut flat_defs: Vec<(usize, u32)> = Vec::new();
        let mut tid_x_defs: Vec<(usize, u32)> = Vec::new();
        let mut tid_yz_defs: Vec<u32> = Vec::new();
        let mut output_blocks: Vec<usize> = Vec::new();
        let mut any_tgsm_global = false;
        for (gid, glob) in self.globals.iter().enumerate() {
            if glob.space == 3 {
                // Reject if any reached instruction references TGSM global.
                for &bi in &cfg.rpo {
                    for &id in self.blocks[bi].phis.iter().chain(&self.blocks[bi].body) {
                        for_each_operand(&self.insts[id as usize].op, |v| {
                            if v == V::Global(gid as u32) {
                                any_tgsm_global = true;
                            }
                        });
                    }
                }
            }
        }
        if any_tgsm_global {
            note_mesh_fold_reason("tgsm_global");
            return false;
        }

        for &bi in &cfg.rpo {
            for (pos, &id) in self.blocks[bi].body.iter().enumerate() {
                match &self.insts[id as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                        note_mesh_fold_reason("store_or_atomic_op");
                        return false;
                    }
                    Op::Load(ptr) => {
                        if let TypeDef::Ptr(_, 3) = self.types[self.type_of(*ptr).0 as usize] {
                            note_mesh_fold_reason("lds_load");
                            return false;
                        }
                    }
                    Op::Call(fid, args) => {
                        let full = self.funcs[*fid as usize].name.as_str();
                        let op = full.strip_prefix("dx.op.").unwrap_or(full);
                        let code = args.first().and_then(|&a| self.int_k(a)).map(|(_, c)| c);
                        match code {
                            // `setMeshOutputCounts` (168)
                            Some(168) if op == "setMeshOutputCounts" => {
                                if counts_site.is_some() || in_cycle[bi] {
                                    note_mesh_fold_reason("multi_or_loop_counts");
                                    return false;
                                }
                                counts_site = Some((bi, pos, id));
                            }
                            // `flattenedThreadIdInGroup` (96)
                            Some(96) if op.starts_with("flattenedThreadIdInGroup") => {
                                flat_defs.push((bi, id));
                            }
                            // `threadIdInGroup` (95) on 1D `[32*N, 1, 1]`
                            Some(95) if op.starts_with("threadIdInGroup") => {
                                match args.get(1).and_then(|&a| self.int_k(a)).map(|(_, c)| c) {
                                    Some(0) => tid_x_defs.push((bi, id)),
                                    Some(1 | 2) => tid_yz_defs.push(id),
                                    _ => {
                                        note_mesh_fold_reason("dyn_tid_comp");
                                        return false;
                                    }
                                }
                            }
                            // `emitIndices` (169), `storeVertexOutput` (171), `storePrimitiveOutput` (172)
                            Some(169 | 171 | 172) => {
                                output_blocks.push(bi);
                            }
                            // Reject barriers, global threadId, derivatives, UAV stores, atomics, rayQuery, discard.
                            // Note: Wave32-scoped wave/quad intrinsics (`waveReadLaneFirst`, `waveAnyTrue`,
                            // `waveActive*`, `wavePrefix*`, `waveGetLaneIndex`, etc.) execute across one
                            // 32-lane hardware wave both before (`[32*N, 1, 1]` = N Wave32 waves) and after
                            // (`[32, 1, 1]` looping N times with `orig_tid = iter*32 + lane`), so they are
                            // bit-for-bit identical inside the folded loop body! Any wave op in the pre-loop
                            // prefix is audited below to ensure it never depends on cross-wave divergence.
                            Some(80) => {
                                note_mesh_fold_reason("barrier");
                                return false;
                            }
                            Some(93) => {
                                note_mesh_fold_reason("thread_id_93");
                                return false;
                            }
                            _ if op.starts_with("deriv")
                                || op.starts_with("atomic")
                                || op.starts_with("rayQuery_")
                                || op.starts_with("rawBufferStore")
                                || op.starts_with("bufferStore")
                                || op.starts_with("textureStore")
                                || op == "discard"
                                || op == "barrier" =>
                            {
                                note_mesh_fold_reason("side_effect_op");
                                return false;
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }

        let Some((mut counts_blk, mut counts_pos, counts_id)) = counts_site else {
            note_mesh_fold_reason("no_counts");
            return false;
        };
        if flat_defs.is_empty() && tid_x_defs.is_empty() {
            note_mesh_fold_reason("no_tid_defs");
            return false;
        }

        // 2. Compute forward transitive closure of thread-ID-dependent instructions FIRST
        //    so we can safely hoist uniform `setMeshOutputCounts` above any per-lane diamond.
        let mut tid_dep = vec![false; n];
        for &(_, id) in flat_defs.iter().chain(&tid_x_defs) {
            tid_dep[id as usize] = true;
        }
        let mut grew = true;
        while grew {
            grew = false;
            for &bi in &cfg.rpo {
                for &id in self.blocks[bi].phis.iter().chain(&self.blocks[bi].body) {
                    if tid_dep[id as usize] {
                        continue;
                    }
                    let mut dep = false;
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(src) = v
                            && tid_dep[src as usize]
                        {
                            dep = true;
                        }
                    });
                    if dep {
                        tid_dep[id as usize] = true;
                        grew = true;
                    }
                }
            }
        }

        // `setMeshOutputCounts` MUST NOT depend on thread ID!
        if tid_dep[counts_id as usize] {
            note_mesh_fold_reason("counts_tid_dep");
            return false;
        }

        let effects = self.effects();

        // 2b. If `counts_blk != 0` sits after a per-lane `tid_dep` diamond (common in RDNA2
        //     `s_sendmsg(GS_ALLOC_REQ)` lowering where dynamic counts are uniform in block 0
        //     but `setMeshOutputCounts` was emitted at a join block), hoist `setMeshOutputCounts`
        //     and its pure `!tid_dep` dominating operand slice up to the highest dominator `d`
        //     that `counts_blk` strictly post-dominates (acyclic SESE hammock: zero early returns,
        //     zero speculation, 100% SSA-valid).
        if counts_blk != 0 {
            let mut def_blk: Vec<Option<usize>> = vec![None; n];
            let mut is_phi_def = vec![false; n];
            for &bi in &cfg.rpo {
                for &pid in &self.blocks[bi].phis {
                    def_blk[pid as usize] = Some(bi);
                    is_phi_def[pid as usize] = true;
                }
                for &id in &self.blocks[bi].body {
                    def_blk[id as usize] = Some(bi);
                }
            }

            // Build dominator chain from `0` down to `counts_blk` (excluding `counts_blk`).
            let mut dom_chain = Vec::new();
            let mut cur = counts_blk;
            while cur != 0 {
                let p = cfg.idom[cur];
                if p == usize::MAX || p == cur {
                    break;
                }
                dom_chain.push(p);
                cur = p;
            }
            dom_chain.reverse();

            // Helper: checks if every forward path from `d` reaches `counts_blk` without hitting
            // `Ret`, `None`, or a cycle (guaranteeing strict post-dominance & zero speculation).
            let post_dominated_by_counts = |d: usize| -> bool {
                let mut seen = vec![false; nb];
                let mut stack = vec![d];
                seen[d] = true;
                while let Some(u) = stack.pop() {
                    if u == counts_blk {
                        continue;
                    }
                    if in_cycle[u] {
                        return false;
                    }
                    let succs = successors(self.blocks[u].term);
                    if succs.is_empty() {
                        return false; // reaches Ret / None before counts_blk!
                    }
                    for &s in succs.iter() {
                        if !cfg.dominates(d, s) {
                            return false; // escapes outside d's dominance subtree
                        }
                        if !seen[s] {
                            seen[s] = true;
                            stack.push(s);
                        }
                    }
                }
                true
            };

            let mut hoisted_to: Option<(usize, HashSet<u32>)> = None;
            for &d in &dom_chain {
                if !post_dominated_by_counts(d) {
                    continue;
                }
                // Collect backward operand slice of `counts_id` that lies strictly below `d`.
                let mut slice_set: HashSet<u32> = HashSet::new();
                let mut work: Vec<u32> = Vec::new();
                for_each_operand(&self.insts[counts_id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        work.push(src);
                    }
                });
                let mut slice_ok = true;
                while let Some(u) = work.pop() {
                    let Some(ub) = def_blk[u as usize] else {
                        slice_ok = false;
                        break;
                    };
                    // Already available at or above `d`: no need to hoist!
                    if cfg.dominates(ub, d) {
                        continue;
                    }
                    if !slice_set.insert(u) {
                        continue;
                    }
                    // Must be `!tid_dep`, non-Phi, pure/read-only, and live in a dominator of `counts_blk`
                    // dominated by `d` (so moving it to `d` never speculates past a branch!).
                    if tid_dep[u as usize]
                        || is_phi_def[u as usize]
                        || !cfg.dominates(d, ub)
                        || !cfg.dominates(ub, counts_blk)
                        || self.class(u, |c| effects[c]) == opt::Effect::Writes
                    {
                        slice_ok = false;
                        break;
                    }
                    if let Op::Call(fid, _) = self.insts[u as usize].op {
                        let full = self.funcs[fid as usize].name.as_str();
                        let op = full.strip_prefix("dx.op.").unwrap_or(full);
                        if (op.starts_with("wave") || op.starts_with("quad"))
                            && !op.starts_with("waveReadLaneFirst")
                            && op != "waveGetLaneIndex"
                            && op != "waveGetLaneCount"
                        {
                            slice_ok = false;
                            break;
                        }
                    }
                    for_each_operand(&self.insts[u as usize].op, |v| {
                        if let V::Inst(src) = v {
                            work.push(src);
                        }
                    });
                }
                if slice_ok {
                    hoisted_to = Some((d, slice_set));
                    break; // Highest valid dominator wins!
                }
            }

            if let Some((target_d, slice_set)) = hoisted_to {
                // Collect `slice_set` in RPO + body order so intra-slice dependencies stay ordered.
                let mut ordered_slice = Vec::with_capacity(slice_set.len());
                for &bi in &cfg.rpo {
                    if bi == target_d {
                        continue;
                    }
                    for &id in &self.blocks[bi].body {
                        if slice_set.contains(&id) {
                            ordered_slice.push(id);
                        }
                    }
                }
                // Remove hoisted slice & `counts_id` from their original blocks.
                for &bi in &cfg.rpo {
                    if bi == target_d {
                        continue;
                    }
                    self.blocks[bi]
                        .body
                        .retain(|&id| id != counts_id && !slice_set.contains(&id));
                }
                // Append hoisted slice + `counts_id` at the end of `target_d`.
                self.blocks[target_d].body.extend(ordered_slice);
                counts_pos = self.blocks[target_d].body.len();
                self.blocks[target_d].body.push(counts_id);
                counts_blk = target_d;
            }
        }

        // 3. Verify single-entry post-counts region: every block reachable from `counts_blk`
        //    (and every mesh output block) MUST be dominated by `counts_blk`.
        for &ob in &output_blocks {
            if !cfg.dominates(counts_blk, ob) {
                note_mesh_fold_reason("out_not_dom_by_counts");
                return false;
            }
        }
        let mut region = vec![false; nb];
        let mut rwork: Vec<usize> = successors(self.blocks[counts_blk].term).to_vec();
        while let Some(u) = rwork.pop() {
            if u == counts_blk {
                note_mesh_fold_reason("backedge_to_counts");
                return false; // backedge into counts_blk
            }
            if !cfg.dominates(counts_blk, u) {
                note_mesh_fold_reason("region_escapes_counts_dom");
                return false; // escapes to a block with an external entry!
            }
            if !region[u] {
                region[u] = true;
                for &s in successors(self.blocks[u].term).iter() {
                    rwork.push(s);
                }
            }
        }
        // Reject if any block in `region` has a predecessor outside `{counts_blk} ∪ region`.
        for (u, &in_r) in region.iter().enumerate() {
            if !in_r {
                continue;
            }
            for &p in &cfg.preds[u] {
                if p != counts_blk && !region[p] {
                    note_mesh_fold_reason("region_ext_pred");
                    return false;
                }
            }
        }

        // Collect all pre-region `tid_dep` instructions (other than the `flat`/`tid_x` defs
        // themselves) that live in `counts_blk[..counts_pos]` or its strict dominators:
        // they may be moved into `loop_hdr` ONLY if they are pure/read-only (no side effects)
        // and ALL of their uses live inside the folded loop (`counts_blk[counts_pos+1..]`,
        // `region`, or other moved `tid_dep` instructions)!
        let flat_def_set: HashSet<u32> = flat_defs
            .iter()
            .chain(&tid_x_defs)
            .map(|&(_, id)| id)
            .collect();

        // Any branch condition outside `region` (and outside `counts_blk`) MUST NOT depend on `tid_dep`.
        for &bi in &cfg.rpo {
            if region[bi] || bi == counts_blk {
                continue;
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term
                && tid_dep[c as usize]
            {
                note_mesh_fold_reason("prefix_br_tid_dep");
                return false;
            }
        }

        let mut moved_prefix_tid: Vec<(usize, u32)> = Vec::new();
        let mut moved_set: HashSet<u32> = HashSet::new();
        for &bi in &cfg.rpo {
            if region[bi] {
                continue;
            }
            // Reject if any non-dominator of `counts_blk` defines a `tid_dep` instruction
            // other than an unused `flat` call.
            let is_dom_prefix = cfg.dominates(bi, counts_blk);
            let limit = if bi == counts_blk {
                counts_pos
            } else {
                self.blocks[bi].body.len()
            };
            // Phis in prefix blocks cannot be moved into `loop_hdr`.
            for &pid in &self.blocks[bi].phis {
                if tid_dep[pid as usize] {
                    note_mesh_fold_reason("prefix_phi_tid_dep");
                    return false;
                }
            }
            for &id in &self.blocks[bi].body[..limit] {
                if let Op::Call(fid, _) = self.insts[id as usize].op {
                    let full = self.funcs[fid as usize].name.as_str();
                    let op = full.strip_prefix("dx.op.").unwrap_or(full);
                    if op.starts_with("wave") || op.starts_with("quad") {
                        let safe_uniform_prefix = op.starts_with("waveReadLaneFirst")
                            && !tid_dep[id as usize]
                            || op == "waveGetLaneIndex"
                            || op == "waveGetLaneCount";
                        if !safe_uniform_prefix {
                            note_mesh_fold_reason("prefix_wave_op");
                            return false;
                        }
                    }
                }
                if !tid_dep[id as usize] || flat_def_set.contains(&id) {
                    continue;
                }
                if !is_dom_prefix {
                    note_mesh_fold_reason("non_dom_prefix_tid_dep");
                    return false;
                }
                if self.class(id, |c| effects[c]) == opt::Effect::Writes {
                    note_mesh_fold_reason("prefix_tid_writes");
                    return false;
                }
                moved_prefix_tid.push((bi, id));
                moved_set.insert(id);
            }
        }

        // Verify ZERO prefix instructions (outside `moved_set` and outside the loop body)
        // consume any `flat`/`tid_x` def or any `moved_set` instruction.
        for &bi in &cfg.rpo {
            if region[bi] {
                continue;
            }
            let limit = if bi == counts_blk {
                counts_pos + 1
            } else {
                self.blocks[bi].body.len()
            };
            for &id in self.blocks[bi]
                .phis
                .iter()
                .chain(&self.blocks[bi].body[..limit])
            {
                if moved_set.contains(&id) || flat_def_set.contains(&id) {
                    continue;
                }
                let mut bad_use = false;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && (flat_def_set.contains(&src) || moved_set.contains(&src))
                    {
                        bad_use = true;
                    }
                });
                if bad_use {
                    note_mesh_fold_reason("prefix_bad_use");
                    return false;
                }
            }
            if bi != counts_blk
                && let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term
                && (flat_def_set.contains(&c) || moved_set.contains(&c))
            {
                note_mesh_fold_reason("prefix_br_bad_use");
                return false;
            }
        }
        note_mesh_fold_reason("folded");

        // 4. Perform the CFG fold cleanly!
        let ty_i32 = self.int(32);
        let ty_i1 = self.int(1);
        let k_zero = self.i32(0);
        let k_one = self.i32(1);
        let k_five = self.i32(5);
        let k_iters = self.i32(fold_iters);

        // Ensure a single `%host_flat = flattenedThreadIdInGroup.i32(96)` exists in block `0`.
        let host_flat_id = if let Some(&(_, id)) = flat_defs.iter().find(|&&(bi, _)| bi == 0) {
            id
        } else {
            let fn_flat =
                self.declare_dx_op("flattenedThreadIdInGroup.i32", Attr::ReadNone, ty_i32, &[]);
            let op_flat = self.i32(96);
            let id = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: ty_i32,
                op: Op::Call(fn_flat, vec![op_flat]),
            });
            self.blocks[0].body.insert(0, id);
            if counts_blk == 0 {
                counts_pos += 1;
            }
            id
        };

        // Remove moved `tid_dep` instructions from their original prefix blocks.
        if !moved_set.is_empty() {
            for &bi in &cfg.rpo {
                if region[bi] {
                    continue;
                }
                if bi == counts_blk {
                    // Handled when splitting `counts_blk` below.
                    continue;
                }
                self.blocks[bi].body.retain(|id| !moved_set.contains(id));
            }
        }

        // Split `counts_blk` at `counts_pos`:
        // - `pre_body`: non-moved instructions in `0..=counts_pos` (ending with `setMeshOutputCounts`)
        // - `tail_body`: instructions in `counts_pos+1..`
        let orig_counts_body = std::mem::take(&mut self.blocks[counts_blk].body);
        let old_counts_term = self.blocks[counts_blk].term.take();
        let mut pre_body = Vec::with_capacity(counts_pos + 1);
        let mut tail_body =
            Vec::with_capacity(orig_counts_body.len().saturating_sub(counts_pos + 1));
        for (pos, id) in orig_counts_body.into_iter().enumerate() {
            if pos <= counts_pos {
                if !moved_set.contains(&id) {
                    pre_body.push(id);
                }
            } else {
                tail_body.push(id);
            }
        }

        let loop_hdr = self.new_block();
        let loop_latch = self.new_block();
        let exit_blk = self.new_block();

        self.blocks[counts_blk].body = pre_body;
        self.blocks[counts_blk].term = Some(Term::Br(loop_hdr));

        // Build loop header:
        //   %iter = phi i32 [ 0, counts_blk ], [ %iter_next, loop_latch ]
        //   %base = shl i32 %iter, 5
        //   %vflat = add i32 %host_flat, %base
        let iter_phi_id = self.insts.len() as u32;
        self.insts.push(Inst {
            ty: ty_i32,
            op: Op::Phi(Vec::new()),
        });
        self.blocks[loop_hdr].phis.push(iter_phi_id);

        let base_id = self.insts.len() as u32;
        self.insts.push(Inst {
            ty: ty_i32,
            op: Op::Bin(Bin::Shl, V::Inst(iter_phi_id), k_five),
        });
        let vflat_id = self.insts.len() as u32;
        self.insts.push(Inst {
            ty: ty_i32,
            op: Op::Bin(Bin::Add, V::Inst(host_flat_id), V::Inst(base_id)),
        });

        let mut hdr_body = Vec::with_capacity(2 + moved_prefix_tid.len() + tail_body.len());
        hdr_body.push(base_id);
        hdr_body.push(vflat_id);
        for &(_, id) in &moved_prefix_tid {
            hdr_body.push(id);
        }
        hdr_body.extend(tail_body);
        self.blocks[loop_hdr].body = hdr_body;

        let hdr_term = match old_counts_term {
            Some(Term::Ret) => Some(Term::Br(loop_latch)),
            other => other,
        };
        self.blocks[loop_hdr].term = hdr_term;

        // Build latch & exit:
        //   %iter_next = add i32 %iter, 1
        //   %more = icmp ult %iter_next, N
        //   br i1 %more, label %loop_hdr, label %exit_blk
        let iter_next_id = self.insts.len() as u32;
        self.insts.push(Inst {
            ty: ty_i32,
            op: Op::Bin(Bin::Add, V::Inst(iter_phi_id), k_one),
        });
        let more_id = self.insts.len() as u32;
        self.insts.push(Inst {
            ty: ty_i1,
            op: Op::Cmp(pred::IULT, V::Inst(iter_next_id), k_iters),
        });
        self.blocks[loop_latch].body.push(iter_next_id);
        self.blocks[loop_latch].body.push(more_id);
        self.blocks[loop_latch].term = Some(Term::CondBr(V::Inst(more_id), loop_hdr, exit_blk));
        self.blocks[exit_blk].term = Some(Term::Ret);

        self.insts[iter_phi_id as usize].op = Op::Phi(vec![
            (k_zero, counts_blk),
            (V::Inst(iter_next_id), loop_latch),
        ]);

        // Remap successor Phis from `counts_blk` -> `loop_hdr`.
        let mut seen_s = [usize::MAX; 2];
        let mut n_s = 0usize;
        for &s in successors(hdr_term).iter() {
            if seen_s[..n_s].contains(&s) {
                continue;
            }
            seen_s[n_s] = s;
            n_s += 1;
            let sphis = self.blocks[s].phis.clone();
            for pid in sphis {
                if let Op::Phi(edges) = &mut self.insts[pid as usize].op {
                    for (_, from) in edges.iter_mut() {
                        if *from == counts_blk {
                            *from = loop_hdr;
                        }
                    }
                }
            }
        }

        // Redirect every `Term::Ret` inside `region` to `Term::Br(loop_latch)`.
        for (bi, &in_r) in region.iter().enumerate() {
            if in_r && matches!(self.blocks[bi].term, Some(Term::Ret)) {
                self.blocks[bi].term = Some(Term::Br(loop_latch));
            }
        }

        // Rewrite all uses of `flat_def_set` inside `loop_hdr` and `region` -> `V::Inst(vflat_id)`
        // (and `tid_yz_defs` -> `0`), and drop redundant inner `flat`/`tid` defs inside the loop.
        let yz_set: HashSet<u32> = tid_yz_defs.into_iter().collect();
        let rewrite_val = |v: V| -> V {
            if let V::Inst(src) = v {
                if flat_def_set.contains(&src) {
                    return V::Inst(vflat_id);
                }
                if yz_set.contains(&src) {
                    return k_zero;
                }
            }
            v
        };

        // `loop_hdr` body instructions AFTER `vflat_id` (index 2..) + all blocks in `region`.
        let hdr_tail_ids: Vec<u32> = self.blocks[loop_hdr].body[2..].to_vec();
        for id in hdr_tail_ids {
            rewrite_operands(&mut self.insts[id as usize].op, rewrite_val);
        }
        if let Some(Term::CondBr(c, t, f)) = self.blocks[loop_hdr].term {
            self.blocks[loop_hdr].term = Some(Term::CondBr(rewrite_val(c), t, f));
        }
        self.blocks[loop_hdr]
            .body
            .retain(|id| !flat_def_set.contains(id) && !yz_set.contains(id));

        for (bi, &in_r) in region.iter().enumerate() {
            if !in_r {
                continue;
            }
            let ids: Vec<u32> = self.blocks[bi]
                .phis
                .iter()
                .chain(&self.blocks[bi].body)
                .copied()
                .collect();
            for id in ids {
                rewrite_operands(&mut self.insts[id as usize].op, rewrite_val);
            }
            if let Some(Term::CondBr(c, t, f)) = self.blocks[bi].term {
                self.blocks[bi].term = Some(Term::CondBr(rewrite_val(c), t, f));
            }
            self.blocks[bi]
                .body
                .retain(|id| !flat_def_set.contains(id) && !yz_set.contains(id));
        }

        #[cfg(debug_assertions)]
        debug_assert!(
            self.c41_verify_ssa(),
            "c41_fold_mesh_wave32 produced invalid SSA"
        );
        true
    }

    // =========================================================================
    // PASS 31 MULTI-VENDOR POST-OPT SAFETY PASSES (AMD RDNA 2 / RADV)
    // =========================================================================

    /// Post-optimization plain boolean branch lowering for AMD safety mode:
    /// 1. Lowers every remaining `select i1 %c, i1 %t, i1 %f` into pure boolean algebra
    ///    (`And`/`Or`/`Xor`) so AMD compilers never miscompile `select i1` lane-mask chains.
    /// 2. Normalizes negated branch conditions `CondBr(Xor(x, true), T, F) -> CondBr(x, F, T)`
    ///    and unwraps `Cmp(NE, ZExt(b: i1), 0)` / `Cmp(EQ, ZExt(b: i1), 1)` on `CondBr`.
    pub(crate) fn c41_amd_plain_bool_branches(&mut self) -> bool {
        let nb = self.blocks.len();
        if self.insts.is_empty() || nb == 0 {
            return false;
        }
        let reached = self.reached();
        let ty_i1 = self.int(1);
        let k_true = self.bool(true);
        let mut changed = false;

        // 1. Lower every `Op::Select(c, t, f)` of type `i1` into pure `And`/`Or`/`Xor`.
        for bi in 0..nb {
            if !reached[bi] {
                continue;
            }
            let has_i1_sel = self.blocks[bi].body.iter().any(|&id| {
                self.insts[id as usize].ty == ty_i1
                    && matches!(self.insts[id as usize].op, Op::Select(..))
            });
            if !has_i1_sel {
                continue;
            }
            let old_body = std::mem::take(&mut self.blocks[bi].body);
            let mut new_body = Vec::with_capacity(old_body.len() + 8);
            for id in old_body {
                if self.insts[id as usize].ty == ty_i1
                    && let Op::Select(c, t, f) = self.insts[id as usize].op
                {
                    let tk = self.int_k(t).and_then(|(b, v)| (b == 1).then_some(v != 0));
                    let fk = self.int_k(f).and_then(|(b, v)| (b == 1).then_some(v != 0));
                    match (tk, fk) {
                        (Some(true), Some(false)) => {
                            // `select(c, true, false)` -> `or(c, false)` (or `and(c, c)`)
                            self.insts[id as usize].op = Op::Bin(Bin::And, c, c);
                            new_body.push(id);
                        }
                        (Some(false), Some(true)) => {
                            self.insts[id as usize].op = Op::Bin(Bin::Xor, c, k_true);
                            new_body.push(id);
                        }
                        (Some(true), _) => {
                            self.insts[id as usize].op = Op::Bin(Bin::Or, c, f);
                            new_body.push(id);
                        }
                        (_, Some(false)) => {
                            self.insts[id as usize].op = Op::Bin(Bin::And, c, t);
                            new_body.push(id);
                        }
                        (Some(false), _) => {
                            let not_c = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: ty_i1,
                                op: Op::Bin(Bin::Xor, c, k_true),
                            });
                            new_body.push(not_c);
                            self.insts[id as usize].op = Op::Bin(Bin::And, V::Inst(not_c), f);
                            new_body.push(id);
                        }
                        (_, Some(true)) => {
                            let not_c = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: ty_i1,
                                op: Op::Bin(Bin::Xor, c, k_true),
                            });
                            new_body.push(not_c);
                            self.insts[id as usize].op = Op::Bin(Bin::Or, V::Inst(not_c), t);
                            new_body.push(id);
                        }
                        (None, None) => {
                            // General `(c & t) | (!c & f)` — exact truth-table equivalent!
                            let not_c = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: ty_i1,
                                op: Op::Bin(Bin::Xor, c, k_true),
                            });
                            let ct = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: ty_i1,
                                op: Op::Bin(Bin::And, c, t),
                            });
                            let ncf = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: ty_i1,
                                op: Op::Bin(Bin::And, V::Inst(not_c), f),
                            });
                            new_body.push(not_c);
                            new_body.push(ct);
                            new_body.push(ncf);
                            self.insts[id as usize].op =
                                Op::Bin(Bin::Or, V::Inst(ct), V::Inst(ncf));
                            new_body.push(id);
                        }
                    }
                    changed = true;
                } else {
                    new_body.push(id);
                }
            }
            self.blocks[bi].body = new_body;
        }

        // 2. Normalize `CondBr` terminators: unwrap ZExt compares & flip negated `Xor(x, true)`.
        for bi in 0..nb {
            if !reached[bi] {
                continue;
            }
            for _ in 0..4 {
                let Some(Term::CondBr(V::Inst(cid), t, f)) = self.blocks[bi].term else {
                    break;
                };
                if t == f {
                    break;
                }
                match self.insts[cid as usize].op {
                    Op::Bin(Bin::Xor, a, b) => {
                        let inner = if self.int_k(b).is_some_and(|(w, k)| w == 1 && k == 1) {
                            Some(a)
                        } else if self.int_k(a).is_some_and(|(w, k)| w == 1 && k == 1) {
                            Some(b)
                        } else {
                            None
                        };
                        if let Some(x) = inner {
                            self.blocks[bi].term = Some(Term::CondBr(x, f, t));
                            changed = true;
                            continue;
                        }
                    }
                    Op::Cmp(p @ (pred::EQ | pred::NE), a, b) => {
                        let (zext_src, k_val) = match (a, self.int_k(b), b, self.int_k(a)) {
                            (V::Inst(zi), Some((_, k)), _, _) => (Some(zi), Some(k)),
                            (_, _, V::Inst(zi), Some((_, k))) => (Some(zi), Some(k)),
                            _ => (None, None),
                        };
                        if let (Some(zi), Some(k)) = (zext_src, k_val)
                            && let Op::Cast(Cast::ZExt, inner) = self.insts[zi as usize].op
                            && self.type_of(inner) == ty_i1
                        {
                            if (p == pred::NE && k == 0) || (p == pred::EQ && k == 1) {
                                self.blocks[bi].term = Some(Term::CondBr(inner, t, f));
                                changed = true;
                                continue;
                            } else if (p == pred::EQ && k == 0) || (p == pred::NE && k == 1) {
                                self.blocks[bi].term = Some(Term::CondBr(inner, f, t));
                                changed = true;
                                continue;
                            }
                        }
                    }
                    _ => {}
                }
                break;
            }
        }

        changed
    }

    /// Post-all-opts AMD RDNA 2 (`RX 6000`) pixel-shader heap-clamp hardening:
    /// runs AFTER every IR optimization pass (so DCE/GVN/uniformize cannot undo it!) and
    /// forces every pixel-shader uniform `dx.op.createHandleFromHeap(..., nonUniform=false)`
    /// dynamic index through `dx.op.waveReadLaneFirst.i32` BEFORE bounds clamping (`UMin`),
    /// preventing speculative inactive-lane out-of-bounds descriptor page faults on RDNA 2.
    pub(crate) fn c41_amd_rdna2_post_opt_heap_clamp(&mut self) -> bool {
        if !self.opt_is_pixel || !self.opt_amd_rdna2_safe {
            return false;
        }
        let nb = self.blocks.len();
        if self.insts.is_empty() || nb == 0 {
            return false;
        }
        let Some(heap_fid) = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.createHandleFromHeap")
            .map(|i| i as u32)
        else {
            return false;
        };

        let reached = self.reached();
        let (scc_id, in_cycle) = self.cfg_cycle_info(&reached);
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

        let is_read_first = |m: &Module, v: V| -> bool {
            let V::Inst(id) = v else { return false };
            matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32")
        };
        let is_umin_call = |m: &Module, v: V| -> Option<(V, V)> {
            let V::Inst(id) = v else { return None };
            let Op::Call(f, args) = &m.insts[id as usize].op else {
                return None;
            };
            if m.funcs[*f as usize].name == "dx.op.binary.i32"
                && args.len() == 3
                && m.int_k(args[0]).is_some_and(|(_, op)| op == 40)
            {
                Some((args[1], args[2]))
            } else {
                None
            }
        };

        // Pre-scan to see if any uniform dynamic heap handle needs wrapping.
        let mut needs_work = false;
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] || (in_cycle[bi] && rq_sccs.contains(&scc_id[bi])) {
                continue;
            }
            for &id in &blk.body {
                let Op::Call(fid, args) = &self.insts[id as usize].op else {
                    continue;
                };
                if *fid != heap_fid || args.len() < 4 {
                    continue;
                }
                // Only uniform (`nonUniform == false`) dynamic indices.
                if !self.int_k(args[3]).is_some_and(|(_, nu)| nu == 0) {
                    continue;
                }
                let idx_v = args[1];
                if matches!(idx_v, V::Const(_)) {
                    continue;
                }
                if let Some((a, b)) = is_umin_call(self, idx_v) {
                    let raw = if matches!(b, V::Const(_)) { a } else { b };
                    if !matches!(raw, V::Const(_)) && !is_read_first(self, raw) {
                        needs_work = true;
                        break;
                    }
                } else if !is_read_first(self, idx_v) {
                    needs_work = true;
                    break;
                }
            }
            if needs_work {
                break;
            }
        }
        if !needs_work {
            return false;
        }

        let ty_i32 = self.int(32);
        let fn_read_first =
            self.declare_dx_op("waveReadLaneFirst.i32", Attr::NoUnwind, ty_i32, &[ty_i32]);
        let op_read_first = self.i32(118);
        let fn_bin_i32 =
            self.declare_dx_op("binary.i32", Attr::ReadNone, ty_i32, &[ty_i32, ty_i32]);
        let op_umin = self.i32(40);
        let view_limit = self.opt_view_heap_limit;
        let view_limit_v = (view_limit != 0).then(|| self.i32(view_limit));
        let sampler_limit_v = self.i32(2047);

        let mut changed = false;
        for bi in 0..nb {
            if !reached[bi] || (in_cycle[bi] && rq_sccs.contains(&scc_id[bi])) {
                continue;
            }
            let old_body = std::mem::take(&mut self.blocks[bi].body);
            let mut new_body = Vec::with_capacity(old_body.len() + 8);
            for id in old_body {
                let mut patched_idx: Option<V> = None;
                if let Op::Call(fid, args) = &self.insts[id as usize].op
                    && *fid == heap_fid
                    && args.len() >= 4
                    && self.int_k(args[3]).is_some_and(|(_, nu)| nu == 0)
                    && !matches!(args[1], V::Const(_))
                {
                    let idx_v = args[1];
                    let is_sampler = self.int_k(args[2]).is_some_and(|(_, s)| s != 0);
                    if let Some((a, b)) = is_umin_call(self, idx_v) {
                        let (raw, limit) = if matches!(b, V::Const(_)) {
                            (a, b)
                        } else {
                            (b, a)
                        };
                        if !matches!(raw, V::Const(_)) && !is_read_first(self, raw) {
                            let rf_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: ty_i32,
                                op: Op::Call(fn_read_first, vec![op_read_first, raw]),
                            });
                            let clamp_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: ty_i32,
                                op: Op::Call(fn_bin_i32, vec![op_umin, V::Inst(rf_id), limit]),
                            });
                            new_body.push(rf_id);
                            new_body.push(clamp_id);
                            patched_idx = Some(V::Inst(clamp_id));
                        }
                    } else if !is_read_first(self, idx_v) {
                        let rf_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: ty_i32,
                            op: Op::Call(fn_read_first, vec![op_read_first, idx_v]),
                        });
                        new_body.push(rf_id);
                        let bound = if is_sampler {
                            Some(sampler_limit_v)
                        } else {
                            view_limit_v
                        };
                        if let Some(lim_v) = bound {
                            let clamp_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: ty_i32,
                                op: Op::Call(fn_bin_i32, vec![op_umin, V::Inst(rf_id), lim_v]),
                            });
                            new_body.push(clamp_id);
                            patched_idx = Some(V::Inst(clamp_id));
                        } else {
                            patched_idx = Some(V::Inst(rf_id));
                        }
                    }
                }
                if let Some(new_idx) = patched_idx {
                    if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                        args[1] = new_idx;
                    }
                    changed = true;
                }
                new_body.push(id);
            }
            self.blocks[bi].body = new_body;
        }

        changed
    }

    /// Verifies SSA dominance, phi predecessor lists, and operand types across reached blocks.
    #[cfg(any(debug_assertions, test))]
    pub(crate) fn c41_verify_ssa(&self) -> bool {
        let cfg = self.forward_cfg();
        let mut def_site: Vec<Option<(usize, usize)>> = vec![None; self.insts.len()];
        for &bi in &cfg.rpo {
            for (pos, &id) in self.blocks[bi]
                .phis
                .iter()
                .chain(&self.blocks[bi].body)
                .enumerate()
            {
                if def_site[id as usize].is_some() {
                    return false;
                }
                def_site[id as usize] = Some((bi, pos));
            }
        }
        let live_at_exit = |val: V, blk_id: usize| -> bool {
            let V::Inst(src_id) = val else {
                return true;
            };
            def_site[src_id as usize].is_some_and(|(def_blk, _)| cfg.dominates(def_blk, blk_id))
        };
        for &bi in &cfg.rpo {
            let blk = &self.blocks[bi];
            let mut expected_preds = cfg.preds[bi].clone();
            expected_preds.sort_unstable();
            let phi_len = blk.phis.len();
            for (pos, &id) in blk.phis.iter().chain(&blk.body).enumerate() {
                let inst = &self.insts[id as usize];
                if let Op::Phi(edges) = &inst.op {
                    if pos >= phi_len {
                        return false;
                    }
                    let mut actual_preds: Vec<usize> = edges.iter().map(|&(_, p)| p).collect();
                    actual_preds.sort_unstable();
                    if actual_preds != expected_preds {
                        return false;
                    }
                    if !edges
                        .iter()
                        .all(|&(val, p)| live_at_exit(val, p) && self.type_of(val) == inst.ty)
                    {
                        return false;
                    }
                    continue;
                }
                if pos < phi_len {
                    return false;
                }
                let mut ok = true;
                for_each_operand(&inst.op, |val| {
                    if let V::Inst(src_id) = val {
                        ok &= def_site[src_id as usize].is_some_and(|(db, dp)| {
                            if db == bi {
                                dp < pos
                            } else {
                                cfg.dominates(db, bi)
                            }
                        });
                    }
                });
                if !ok {
                    return false;
                }
            }
            let Some(term) = blk.term else {
                return false;
            };
            if let Term::CondBr(cond, ..) = term
                && !live_at_exit(cond, bi)
            {
                return false;
            }
        }
        true
    }
}

struct WaveSkipPlan {
    block: usize,
    guard_id: u32,
    inverted: bool,
    split_pos: usize,
    in_cone: HashSet<u32>,
    roots: Vec<u32>,
    score: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::{self, Shader};
    use crate::emit::validator::Validator;
    use crate::emit::{PixelInputSemantic, with_c41_opt};

    fn validate_dxil(mut dxil: Vec<u8>) {
        if let Some(path) = Validator::default_path()
            && let Ok(mut v) = Validator::load(Some(&path))
        {
            v.validate(&mut dxil)
                .unwrap_or_else(|e| panic!("dxil.dll rejected Compiler 4.1 output: {e}"));
        }
    }

    fn emit_legacy_mul(m: &mut Module, b: usize, a: V, bb: V) -> V {
        let zero = m.f32(0);
        let prod = m.bin(b, Bin::Mul, a, bb);
        let za = m.cmp(b, pred::OEQ, a, zero);
        let zb = m.cmp(b, pred::OEQ, bb, zero);
        let ez = m.bin(b, Bin::Or, za, zb);
        m.select(b, ez, zero, prod)
    }

    #[test]
    fn c41_fold_mesh_wave32_folds_128_thread_mesh_and_validates() {
        let build_mesh = |enable_fold: bool| -> (Option<[u32; 3]>, Vec<u8>) {
            let mut sh = Shader::new(false);
            sh.m.opt_c41_mask = if enable_fold { C41_FOLD_MESH_W32 } else { 0 };
            sh.m.opt_is_mesh = true;
            sh.threads = Some([128, 1, 1]);
            sh.mesh = Some(shader::Mesh {
                max_vertices: 128,
                max_primitives: 128,
                topology: 2,
            });
            sh.outputs = vec![SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            }];
            let b0 = sh.entry;
            let flat = sh.op(
                b0,
                "flattenedThreadIdInGroup.i32",
                Attr::ReadNone,
                sh.t.i32,
                96,
                &[],
            );
            let k128 = sh.m.i32(128);
            let void_ty = sh.t.void;
            sh.op(
                b0,
                "setMeshOutputCounts",
                Attr::NoUnwind,
                void_ty,
                168,
                &[k128, k128],
            );
            let k0 = sh.m.i32(0);
            let k1 = sh.m.i32(1);
            let k2 = sh.m.i32(2);
            sh.op(
                b0,
                "emitIndices",
                Attr::NoUnwind,
                void_ty,
                169,
                &[flat, k0, k1, k2],
            );
            let flat_f = sh.m.cast(b0, Cast::UiToFp, flat, sh.t.f32);
            for col in 0..4u8 {
                let c_col = sh.m.i8(col);
                sh.op(
                    b0,
                    "storeVertexOutput.f32",
                    Attr::NoUnwind,
                    void_ty,
                    171,
                    &[k0, k0, c_col, flat_f, flat],
                );
            }
            sh.m.terminate(b0, Term::Ret);
            if enable_fold {
                assert!(sh.m.c41_fold_mesh_wave32(128));
                sh.threads = Some([32, 1, 1]);
                assert!(sh.m.c41_verify_ssa());
            }
            let threads = sh.threads;
            let dxil = with_c41_opt(0, || sh.finish());
            (threads, dxil)
        };

        let (t_off, dxil_off) = build_mesh(false);
        let (t_on, dxil_on) = build_mesh(true);
        assert_eq!(t_off, Some([128, 1, 1]));
        assert_eq!(t_on, Some([32, 1, 1]));
        validate_dxil(dxil_off);
        validate_dxil(dxil_on);
    }

    #[test]
    fn c41_fold_mesh_wave32_hoists_counts_past_diamond_and_preserves_wave_read_first() {
        // Mirrors real GTA VI mesh shaders: block 0 loads uniform counts, branches on a
        // per-lane `flat < 64` diamond before the join block where `setMeshOutputCounts`
        // sits, and executes `waveReadLaneFirst.i32` inside the mesh body.
        let mut sh = Shader::new(false);
        sh.m.opt_c41_mask = C41_FOLD_MESH_W32;
        sh.m.opt_is_mesh = true;
        sh.threads = Some([128, 1, 1]);
        sh.mesh = Some(shader::Mesh {
            max_vertices: 128,
            max_primitives: 128,
            topology: 2,
        });
        sh.outputs = vec![SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        }];
        let b0 = sh.entry;
        let b_then = sh.m.new_block();
        let b_join = sh.m.new_block();

        let srv = sh.root_srv_handle(0);
        let flat = sh.op(
            b0,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            sh.t.i32,
            96,
            &[],
        );
        let k0 = sh.m.i32(0);
        let k4 = sh.m.i32(4);
        let k64 = sh.m.i32(64);
        let k128 = sh.m.i32(128);
        let m15 = sh.m.i8(15);
        let undef = sh.m.undef(sh.t.i32);
        let res_i32 = sh.m.named_struct("dx.types.ResRet.i32", vec![sh.t.i32; 5]);
        let hdr = sh.op(
            b0,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            res_i32,
            139,
            &[srv, k0, undef, m15, k4],
        );
        let raw_v = sh.m.extract(b0, hdr, 0);
        let raw_p = sh.m.extract(b0, hdr, 1);
        let cond = sh.m.cmp(b0, pred::IULT, flat, k64);
        sh.m.terminate(b0, Term::CondBr(cond, b_then, b_join));

        let shifted = sh.m.bin(b_then, Bin::Shl, flat, k4);
        sh.m.terminate(b_then, Term::Br(b_join));

        let phi_v = sh.m.phi(b_join, sh.t.i32);
        sh.m.set_phi(phi_v, vec![(shifted, b_then), (flat, b0)]);
        // Dynamic counts clamped right in `b_join` (strictly post-dominating `b0`).
        let cl_v = sh.op(
            b_join,
            "binary.i32",
            Attr::ReadNone,
            sh.t.i32,
            40,
            &[raw_v, k128],
        );
        let cl_p = sh.op(
            b_join,
            "binary.i32",
            Attr::ReadNone,
            sh.t.i32,
            40,
            &[raw_p, k128],
        );
        let void_ty = sh.t.void;
        sh.op(
            b_join,
            "setMeshOutputCounts",
            Attr::NoUnwind,
            void_ty,
            168,
            &[cl_v, cl_p],
        );
        let wfirst = sh.op(
            b_join,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            sh.t.i32,
            118,
            &[phi_v],
        );
        let k1 = sh.m.i32(1);
        let k2 = sh.m.i32(2);
        sh.op(
            b_join,
            "emitIndices",
            Attr::NoUnwind,
            void_ty,
            169,
            &[flat, k0, k1, k2],
        );
        let wf = sh.m.cast(b_join, Cast::UiToFp, wfirst, sh.t.f32);
        for col in 0..4u8 {
            let c_col = sh.m.i8(col);
            sh.op(
                b_join,
                "storeVertexOutput.f32",
                Attr::NoUnwind,
                void_ty,
                171,
                &[k0, k0, c_col, wf, flat],
            );
        }
        sh.m.terminate(b_join, Term::Ret);

        assert!(sh.m.c41_fold_mesh_wave32(128));
        sh.threads = Some([32, 1, 1]);
        assert!(sh.m.c41_verify_ssa());
        let dxil = with_c41_opt(0, || sh.finish());
        validate_dxil(dxil);
    }

    #[test]
    fn c41_fold_mesh_wave32_rejects_barriers_and_lds() {
        let mut sh = Shader::new(false);
        sh.m.opt_c41_mask = C41_FOLD_MESH_W32;
        sh.m.opt_is_mesh = true;
        sh.threads = Some([128, 1, 1]);
        sh.lds_dwords = 64;
        sh.mesh = Some(shader::Mesh {
            max_vertices: 128,
            max_primitives: 128,
            topology: 2,
        });
        let b0 = sh.entry;
        let flat = sh.op(
            b0,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            sh.t.i32,
            96,
            &[],
        );
        let k128 = sh.m.i32(128);
        let k9 = sh.m.i32(9);
        let void_ty = sh.t.void;
        sh.op(
            b0,
            "setMeshOutputCounts",
            Attr::NoUnwind,
            void_ty,
            168,
            &[k128, k128],
        );
        let lds = sh.lds();
        let ptr = sh.m.element(b0, lds, flat);
        sh.m.store(b0, ptr, flat);
        sh.op(b0, "barrier", Attr::NoDuplicate, void_ty, 80, &[k9]);
        sh.m.terminate(b0, Term::Ret);
        assert!(!sh.m.c41_fold_mesh_wave32(128));
    }

    #[test]
    fn c41_class_cone_strips_unobserved_legacy_mul_and_preserves_observed() {
        let mut sh = Shader::new(true);
        sh.m.opt_c41_mask = C41_CLASS_CONE;
        sh.m.opt_c4_mask = 0;
        sh.m.opt_p24_mask = 0;
        sh.outputs = vec![SigElement {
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
        }];
        let b0 = sh.entry;
        let srv = sh.root_srv_handle(0);
        let c0 = sh.m.i32(0);
        let c4 = sh.m.i32(4);
        let m15 = sh.m.i8(15);
        let undef = sh.m.undef(sh.t.i32);
        let loaded = sh.op(
            b0,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            139,
            &[srv, c0, undef, m15, c4],
        );
        let a = sh.m.extract(b0, loaded, 0);
        let b = sh.m.extract(b0, loaded, 1);
        let c = sh.m.extract(b0, loaded, 2);

        // 1. Unobserved by any float-class / NaN / bitcast op -> MUST strip!
        let clean_mul = emit_legacy_mul(&mut sh.m, b0, a, b);

        // 2. Observed by `Bitcast(f32 -> i32)` (e.g. `v_cmp_class_f32`) -> MUST keep guard!
        let bitcast_mul = emit_legacy_mul(&mut sh.m, b0, b, c);
        let bits = sh.m.cast(b0, Cast::Bitcast, bitcast_mul, sh.t.i32);
        let k_mask = sh.m.i32(0x7F80_0000);
        let exp = sh.m.bin(b0, Bin::And, bits, k_mask);
        let exp_f = sh.m.cast(b0, Cast::UiToFp, exp, sh.t.f32);

        // 3. Observed by `dx.op.isSpecialFloat.f32` (`isNaN`) -> MUST keep guard!
        let isnan_mul = emit_legacy_mul(&mut sh.m, b0, a, c);
        let is_nan = sh.op(
            b0,
            "isSpecialFloat.f32",
            Attr::ReadNone,
            sh.t.i1,
            8,
            &[isnan_mul],
        );
        let one_f = sh.m.f32(1.0f32.to_bits());
        let zero_f = sh.m.f32(0);
        let nan_out = sh.m.select(b0, is_nan, zero_f, one_f);

        // 4. Direct pole (`SDiv`) operand -> MUST keep guard (zero fireflies)!
        let rcp = sh.m.bin(b0, Bin::SDiv, one_f, c);
        let pole_mul = emit_legacy_mul(&mut sh.m, b0, a, rcp);

        let void_ty = sh.t.void;
        for (col, val) in [clean_mul, exp_f, nan_out, pole_mul]
            .into_iter()
            .enumerate()
        {
            let col_v = sh.m.i8(col as u8);
            sh.op(
                b0,
                "storeOutput.f32",
                Attr::NoUnwind,
                void_ty,
                5,
                &[c0, c0, col_v, val],
            );
        }
        sh.m.terminate(b0, Term::Ret);

        assert!(sh.m.c41_class_cone_legacy_mul());
        sh.m.optimise(opt::DEAD);

        // Exactly 3 legacy_mul selects survive (bitcast_mul, isnan_mul, pole_mul); clean_mul is stripped!
        let remaining_legacy = sh.m.blocks[0]
            .body
            .iter()
            .filter(|&&id| match_legacy_mul_select(&sh.m, id).is_some())
            .count();
        assert_eq!(
            remaining_legacy, 3,
            "clean_mul must strip while bitcast, isNaN, and pole legacy_muls stay protected"
        );
        let dxil = with_c41_opt(C41_CLASS_CONE, || sh.finish());
        validate_dxil(dxil);
    }

    #[test]
    fn c41_demand_select_eliminates_in_nested_diamond_and_preserves_div_and_wave() {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        sh.m.opt_c41_mask = C41_DEMAND_SELECT;
        sh.m.opt_c4_mask = 0;
        sh.m.opt_p24_mask = 0;

        let b_entry = sh.entry;
        let b_then = sh.m.new_block();
        let b_sub_a = sh.m.new_block();
        let b_sub_b = sh.m.new_block();
        let b_diamond_join = sh.m.new_block();
        let b_exit = sh.m.new_block();

        let srv = sh.root_srv_handle(0);
        let uav = sh.root_uav_handle(1);
        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let c4 = sh.m.i32(4);
        let m15 = sh.m.i8(15);
        let undef = sh.m.undef(sh.t.i32);

        let res_i32 = sh.m.named_struct("dx.types.ResRet.i32", vec![sh.t.i32; 5]);
        let ld = sh.op(
            b_entry,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            res_i32,
            139,
            &[srv, c0, undef, m15, c4],
        );
        let x = sh.m.extract(b_entry, ld, 0);
        let y = sh.m.extract(b_entry, ld, 1);
        let guard = sh.m.cmp(b_entry, pred::NE, x, c0);
        let sub_cond = sh.m.cmp(b_entry, pred::NE, y, c0);

        // Select 1: ONLY read inside `b_diamond_join` (2 predecessors, BOTH dominated by `b_then`!)
        // -> MUST be eliminated to `x`!
        let sel_dom = sh.m.select(b_entry, guard, x, y);

        // Select 2: guards divisor against 0 in unconditional `b_entry` `UDiv` (`select(guard, x, 1)`),
        // even though result of `UDiv` is later masked by `guard` -> MUST NOT be eliminated!
        let safe_denom = sh.m.select(b_entry, guard, x, c1);
        let quot = sh.m.bin(b_entry, Bin::UDiv, y, safe_denom);
        let masked_quot = sh.m.select(b_entry, guard, quot, c0);

        // Select 3: feeds cross-lane `waveActiveOp` in `b_entry` -> MUST NOT be eliminated!
        let sel_wave = sh.m.select(b_entry, guard, x, c0);
        let k_op = sh.m.i8(0);
        let k_uns = sh.m.i8(1);
        let wsum = sh.op(
            b_entry,
            "waveActiveOp.i32",
            Attr::NoUnwind,
            sh.t.i32,
            119,
            &[sel_wave, k_op, k_uns],
        );
        let masked_wsum = sh.m.select(b_entry, guard, wsum, c0);

        sh.m.terminate(b_entry, Term::CondBr(guard, b_then, b_exit));
        sh.m.terminate(b_then, Term::CondBr(sub_cond, b_sub_a, b_sub_b));
        let va = sh.m.bin(b_sub_a, Bin::Add, x, c1);
        sh.m.terminate(b_sub_a, Term::Br(b_diamond_join));
        let vb = sh.m.bin(b_sub_b, Bin::Add, y, c1);
        sh.m.terminate(b_sub_b, Term::Br(b_diamond_join));

        let phi_ab = sh.m.phi(b_diamond_join, sh.t.i32);
        sh.m.set_phi(phi_ab, vec![(va, b_sub_a), (vb, b_sub_b)]);
        // Use `sel_dom` inside multi-predecessor `b_diamond_join` (dominated by `b_then`!).
        let combined = sh.m.bin(b_diamond_join, Bin::Add, phi_ab, sel_dom);
        let void_ty = sh.t.void;
        sh.op(
            b_diamond_join,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void_ty,
            140,
            &[
                uav,
                c0,
                undef,
                combined,
                masked_quot,
                masked_wsum,
                c0,
                m15,
                c4,
            ],
        );
        sh.m.terminate(b_diamond_join, Term::Br(b_exit));
        sh.m.terminate(b_exit, Term::Ret);

        assert!(sh.m.c41_demand_guarded_select_elim());
        sh.m.optimise(opt::DEAD);

        // `sel_dom` MUST be replaced with `x`, while `safe_denom` (div guard) and `sel_wave` MUST survive!
        let V::Inst(safe_denom_id) = safe_denom else {
            unreachable!()
        };
        let V::Inst(sel_wave_id) = sel_wave else {
            unreachable!()
        };
        let V::Inst(sel_dom_id) = sel_dom else {
            unreachable!()
        };
        assert!(!sh.m.blocks[b_entry].body.contains(&sel_dom_id));
        assert!(sh.m.blocks[b_entry].body.contains(&safe_denom_id));
        assert!(sh.m.blocks[b_entry].body.contains(&sel_wave_id));

        let dxil = with_c41_opt(C41_DEMAND_SELECT, || sh.finish());
        validate_dxil(dxil);
    }

    #[test]
    fn c41_wave_skip_recovers_skip_branch_around_expensive_cone_and_validates() {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        sh.m.opt_c41_mask = C41_WAVE_SKIP;
        sh.m.opt_c4_mask = 0;
        sh.m.opt_p24_mask = 0;

        let b0 = sh.entry;
        let srv = sh.root_srv_handle(0);
        let uav = sh.root_uav_handle(1);
        let c0 = sh.m.i32(0);
        let c4 = sh.m.i32(4);
        let m15 = sh.m.i8(15);
        let undef = sh.m.undef(sh.t.i32);

        let ld = sh.op(
            b0,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            139,
            &[srv, c0, undef, m15, c4],
        );
        let a = sh.m.extract(b0, ld, 0);
        let b = sh.m.extract(b0, ld, 1);
        let zero_f = sh.m.f32(0);
        let guard = sh.m.cmp(b0, pred::OGT, a, zero_f);

        // Expensive pure private lighting cone (`>= 6` insts, cost >= 16) feeding 2 selects with `guard`.
        let mut cur = b;
        for _ in 0..5 {
            let s = sh.op(b0, "unary.f32", Attr::ReadNone, sh.t.f32, 13, &[cur]); // Sin (+4)
            let c = sh.op(b0, "unary.f32", Attr::ReadNone, sh.t.f32, 12, &[cur]); // Cos (+4)
            cur = sh.m.bin(b0, Bin::Add, s, c);
        }
        let r1 = sh.m.bin(b0, Bin::Mul, cur, a);
        let r2 = sh.m.bin(b0, Bin::Add, cur, b);

        let sel1 = sh.m.select(b0, guard, r1, zero_f);
        let sel2 = sh.m.select(b0, guard, r2, b);

        let i1 = sh.m.cast(b0, Cast::Bitcast, sel1, sh.t.i32);
        let i2 = sh.m.cast(b0, Cast::Bitcast, sel2, sh.t.i32);
        let void_ty = sh.t.void;
        sh.op(
            b0,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void_ty,
            140,
            &[uav, c0, undef, i1, i2, c0, c0, m15, c4],
        );
        sh.m.terminate(b0, Term::Ret);

        let blks_before = sh.m.blocks.len();
        assert!(sh.m.c41_wave_skip_guarded_select());
        assert!(sh.m.blocks.len() > blks_before);
        assert!(sh.m.c41_verify_ssa());
        assert!(sh.m.funcs.iter().any(|f| f.name == "dx.op.waveAnyTrue"));

        let dxil = with_c41_opt(C41_WAVE_SKIP, || sh.finish());
        validate_dxil(dxil);
    }

    #[test]
    fn c41_trim_mesh_outputs_drops_unused_attributes_and_compacts_rows() {
        let mut sh = Shader::new(false);
        sh.m.opt_c41_mask = 0;
        sh.m.opt_is_mesh = true;
        sh.threads = Some([32, 1, 1]);
        sh.mesh = Some(shader::Mesh {
            max_vertices: 32,
            max_primitives: 32,
            topology: 2,
        });
        sh.outputs = vec![
            SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            },
            SigElement {
                name: "TEXCOORD".into(),
                index: 0,
                kind: 0,
                comp: 9,
                interp: 2,
                row: Some(1),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            },
            SigElement {
                name: "TEXCOORD".into(),
                index: 1,
                kind: 0,
                comp: 9,
                interp: 2,
                row: Some(33), // exceeds PC 32-row limit before compaction!
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            },
        ];
        let b0 = sh.entry;
        let flat = sh.op(
            b0,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            sh.t.i32,
            96,
            &[],
        );
        let k32 = sh.m.i32(32);
        let k0 = sh.m.i32(0);
        let k1 = sh.m.i32(1);
        let k2 = sh.m.i32(2);
        let void_ty = sh.t.void;
        sh.op(
            b0,
            "setMeshOutputCounts",
            Attr::NoUnwind,
            void_ty,
            168,
            &[k32, k32],
        );
        sh.op(
            b0,
            "emitIndices",
            Attr::NoUnwind,
            void_ty,
            169,
            &[flat, k0, k1, k2],
        );
        let one_f = sh.m.f32(1.0f32.to_bits());
        for (elem, idx_v) in [(0u32, k0), (1u32, k1), (2u32, k2)] {
            let _ = elem;
            for col in 0..4u8 {
                let c_col = sh.m.i8(col);
                sh.op(
                    b0,
                    "storeVertexOutput.f32",
                    Attr::NoUnwind,
                    void_ty,
                    171,
                    &[idx_v, k0, c_col, one_f, flat],
                );
            }
        }
        sh.m.terminate(b0, Term::Ret);

        let mask = PixelInputMask {
            semantics: vec![PixelInputSemantic {
                name_upper: "TEXCOORD".into(),
                index: 1,
                kind: 0,
            }],
        };
        assert!(trim_mesh_outputs(
            &mut sh.m,
            &mut sh.outputs,
            &mut sh.prims,
            &mask
        ));
        assert_eq!(sh.outputs.len(), 2);
        assert_eq!(sh.outputs[0].kind, 3);
        assert_eq!(sh.outputs[0].row, Some(0));
        assert_eq!(sh.outputs[1].name, "TEXCOORD");
        assert_eq!(sh.outputs[1].index, 1);
        assert_eq!(sh.outputs[1].row, Some(1)); // compacted from row 33 -> row 1!

        let dxil = with_c41_opt(0, || sh.finish());
        validate_dxil(dxil);
    }

    #[test]
    fn c41_amd_rdna2_post_opt_heap_clamp_and_plain_bool_branches_validate() {
        let mut sh = Shader::new(true);
        sh.m.opt_amd_rdna2_safe = true;
        sh.m.opt_view_heap_limit = 2_097_151;
        sh.m.opt_c4_mask = 0;
        sh.m.opt_c41_mask = 0;
        sh.outputs = vec![SigElement {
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
        }];
        let b0 = sh.entry;
        let b1 = sh.m.new_block();
        let b2 = sh.m.new_block();

        let ud = sh.user_data_handle();
        sh.user_data = 4;
        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let c4 = sh.m.i32(4);
        let m15 = sh.m.i8(15);
        let undef = sh.m.undef(sh.t.i32);
        let row0 = sh.op(
            b0,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            sh.t.cbuf_ret,
            59,
            &[ud, c0],
        );
        let dyn_idx = sh.m.extract(b0, row0, 0);
        let f_cond = sh.m.cmp(b0, pred::NE, dyn_idx, c0);
        let t_cond = sh.m.cmp(b0, pred::EQ, dyn_idx, c1);
        // Deliberate `select i1` + negated `CondBr(Xor(..., true), b1, b2)`.
        let sel_i1 = sh.m.select(b0, f_cond, t_cond, f_cond);
        let k_true = sh.m.bool(true);
        let neg_cond = sh.m.bin(b0, Bin::Xor, sel_i1, k_true);
        sh.m.terminate(b0, Term::CondBr(neg_cond, b1, b2));

        // Uniform heap handle (`nonuniform = false`) with `UMin` clamp in `b1`.
        let h = sh.heap_handle(b1, dyn_idx, false, false, (11, 0));
        let loaded = sh.op(
            b1,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            139,
            &[h, c0, undef, m15, c4],
        );
        let v0 = sh.m.extract(b1, loaded, 0);
        let void_ty = sh.t.void;
        for col in 0..4u8 {
            let col_v = sh.m.i8(col);
            sh.op(
                b1,
                "storeOutput.f32",
                Attr::NoUnwind,
                void_ty,
                5,
                &[c0, c0, col_v, v0],
            );
        }
        sh.m.terminate(b1, Term::Br(b2));
        sh.m.terminate(b2, Term::Ret);

        assert!(sh.m.c41_amd_plain_bool_branches());
        assert!(sh.m.c41_amd_rdna2_post_opt_heap_clamp());

        // Zero `select i1` remaining!
        let ty_i1 = sh.t.i1;
        let i1_sels =
            sh.m.blocks
                .iter()
                .flat_map(|b| &b.body)
                .filter(|&&id| {
                    sh.m.insts[id as usize].ty == ty_i1
                        && matches!(sh.m.insts[id as usize].op, Op::Select(..))
                })
                .count();
        assert_eq!(i1_sels, 0, "all select i1 chains must be lowered");

        // `waveReadLaneFirst.i32` MUST precede `UMin` feeding `createHandleFromHeap`!
        let has_rfl_before_clamp = sh.m.blocks[b1].body.iter().any(|&id| {
            if let Op::Call(f, args) = &sh.m.insts[id as usize].op
                && sh.m.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                && let V::Inst(clamp_id) = args[1]
                && let Op::Call(cf, cargs) = &sh.m.insts[clamp_id as usize].op
                && sh.m.funcs[*cf as usize].name == "dx.op.binary.i32"
                && let V::Inst(rf_id) = cargs[1]
                && let Op::Call(rf, _) = &sh.m.insts[rf_id as usize].op
            {
                sh.m.funcs[*rf as usize].name == "dx.op.waveReadLaneFirst.i32"
            } else {
                false
            }
        });
        assert!(
            has_rfl_before_clamp,
            "uniform pixel heap handle must pass through waveReadLaneFirst BEFORE UMin clamp"
        );
        assert!(sh.m.c41_verify_ssa());

        let dxil = with_c41_opt(0, || sh.finish());
        validate_dxil(dxil);
    }
}
