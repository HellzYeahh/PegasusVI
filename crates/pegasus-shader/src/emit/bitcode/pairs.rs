//! Wave64-to-2xWave32 dual-lane IR vectorizer for compute modules.
//!
//! Each host Wave32 thread emulates two console Wave64 lanes:
//! - lane slot 0 ("low half"): console lane `host_lane` (`0..32`)
//! - lane slot 1 ("high half"): console lane `host_lane + 32` (`32..64`)
//!
//! Because all 64 console lanes live inside a single host Wave32, wave-wide
//! intrinsics (ballots, reductions, prefix sums, lane shuffles) lower directly
//! into Wave32 operations without inter-wave barriers or group-shared scratch.
//! Multi-wave thread groups optionally pass a 1-dword TGSM counter so each host
//! wave claims a unique 64-lane base offset in the entry block.

use super::opt::Effect;
use super::{
    Attr, Bin, CfgGraph, FastMap, Inst, Module, Op, Rmw, Term, Ty, TypeDef, V, for_each_operand,
    pred, rewrite_operands, successors,
};

mod dxop {
    pub const BARRIER: i64 = 80;
    pub const THREAD_ID: i64 = 93;
    pub const THREAD_ID_IN_GROUP: i64 = 95;
    pub const FLAT_TID: i64 = 96;
    pub const WAVE_IS_FIRST: i64 = 110;
    pub const WAVE_LANE_IDX: i64 = 111;
    pub const WAVE_LANE_CNT: i64 = 112;
    pub const WAVE_ANY_TRUE: i64 = 113;
    pub const WAVE_ALL_TRUE: i64 = 114;
    pub const WAVE_ALL_EQ: i64 = 115;
    pub const WAVE_BALLOT: i64 = 116;
    pub const WAVE_READ_AT: i64 = 117;
    pub const WAVE_READ_FIRST: i64 = 118;
    pub const WAVE_ACTIVE_OP: i64 = 119;
    pub const WAVE_ACTIVE_BIT: i64 = 120;
    pub const WAVE_PREFIX_OP: i64 = 121;
    pub const QUAD_READ_AT: i64 = 122;
    pub const QUAD_OP: i64 = 123;
    pub const WAVE_ALL_BIT_CNT: i64 = 135;
    pub const WAVE_PREFIX_BIT_CNT: i64 = 136;
}

/// Reason why a Wave64 module cannot be paired onto host Wave32 threads.
#[derive(Clone, Copy)]
enum PairReject {
    UnsupportedOp,
    WaveInDivergentRegion,
    DivergentExit,
    NonSingleEntryRegion,
    ExternalJoinEdge,
    DivergentLoop,
    GroupMemory,
    InvalidBallotUse,
    UnsupportedReduction,
    SsaVerificationFailed,
}

impl PairReject {
    const fn as_str(self) -> &'static str {
        match self {
            Self::UnsupportedOp => "dual-lane pairing: unsupported wave or thread intrinsic",
            Self::WaveInDivergentRegion => {
                "dual-lane pairing: wave intrinsic inside divergent branch"
            }
            Self::DivergentExit => "dual-lane pairing: divergent branch reaches function exit",
            Self::NonSingleEntryRegion => "dual-lane pairing: divergent region has external entry",
            Self::ExternalJoinEdge => "dual-lane pairing: divergent merge has external predecessor",
            Self::DivergentLoop => "dual-lane pairing: divergent back-edge loop not supported",
            Self::GroupMemory => "dual-lane pairing: incompatible thread-group shared memory use",
            Self::InvalidBallotUse => {
                "dual-lane pairing: ballot consumed outside dword 0/1 extract"
            }
            Self::UnsupportedReduction => {
                "dual-lane pairing: unsupported wave reduction kind or type"
            }
            Self::SsaVerificationFailed => {
                "dual-lane pairing: post-rewrite SSA integrity check failed"
            }
        }
    }
}

/// Output of the pre-rewrite divergence, SESE region, and eligibility analysis.
struct DualLanePlan {
    rpo: Vec<usize>,
    divergent: Vec<bool>,
    region_owner: Vec<Option<usize>>,
    region_merges: FastMap<usize, usize>,
    is_merge_blk: Vec<bool>,
}

/// Stateful rewriter that transforms an audited Wave64 [`Module`] into dual-lane Wave32.
struct DualLaneLowerer<'m> {
    module: &'m mut Module,
    plan: DualLanePlan,
    /// Per original instruction ID, its `[lane_0, lane_1]` values when distinct or remapped.
    lane_values: FastMap<u32, [V; 2]>,
    /// Per original 64-lane ballot instruction, the `[low_32, high_32]` host Wave32 ballots.
    ballot_halves: FastMap<u32, [V; 2]>,
    /// Deferred phi operand rewrites applied once all uniform blocks have populated `lane_values`.
    deferred_phis: Vec<(u32, usize)>,
    prologue_lanes: [V; 2],
    prologue_flats: [V; 2],
}

impl Module {
    /// Returns the integer `dx.op` opcode if instruction `inst_id` calls a `dx.op.*` intrinsic.
    pub(super) fn dx_code(&self, inst_id: u32) -> Option<i64> {
        let Op::Call(callee, call_args) = &self.insts[inst_id as usize].op else {
            return None;
        };
        if !self.funcs[*callee as usize].name.starts_with("dx.op.") {
            return None;
        }
        call_args.first().and_then(|&arg| self.int_value(arg))
    }

    /// Rewrites a structured Wave64 compute module into a dual-lane Wave32 module
    /// where each host lane `k` executes console lanes `k` and `k + 32`.
    ///
    /// When `counter` is `Some((tgsm_global, dword_slot, barrier_mode))`, emits a
    /// wave-ID allocation prologue using that single TGSM dword so multi-wave groups
    /// assign disjoint 64-lane bases regardless of hardware wave scheduling order.
    pub fn pair_lanes(&mut self, counter: Option<(V, u32, u32)>) -> Result<(), &'static str> {
        self.run_pair_lanes(counter).map_err(PairReject::as_str)
    }

    fn run_pair_lanes(&mut self, counter: Option<(V, u32, u32)>) -> Result<(), PairReject> {
        let allowed_tgsm = counter.map(|(glob, _, _)| glob);
        for (gid, glob) in self.globals.iter().enumerate() {
            if glob.init.is_none() && allowed_tgsm != Some(V::Global(gid as u32)) {
                return Err(PairReject::GroupMemory);
            }
        }

        let plan = self.build_dual_lane_plan()?;
        self.audit_pair_eligibility(&plan)?;

        let (entry_prefix, prologue_lanes, prologue_flats) =
            self.emit_dual_lane_prologue(counter)?;
        let rpo_order = plan.rpo.clone();

        let mut lowerer = DualLaneLowerer {
            module: self,
            plan,
            lane_values: FastMap::default(),
            ballot_halves: FastMap::default(),
            deferred_phis: Vec::new(),
            prologue_lanes,
            prologue_flats,
        };

        // Pre-bind every lane-index and flattened-thread-id intrinsic to the entry prologue.
        for &blk_id in &rpo_order {
            for &inst_id in &lowerer.module.blocks[blk_id].body {
                match lowerer.module.dx_code(inst_id) {
                    Some(dxop::WAVE_LANE_IDX) => {
                        lowerer.lane_values.insert(inst_id, lowerer.prologue_lanes);
                    }
                    Some(dxop::FLAT_TID) => {
                        lowerer.lane_values.insert(inst_id, lowerer.prologue_flats);
                    }
                    _ => {}
                }
            }
        }

        let mut pending_entry = entry_prefix;
        for &blk_id in &rpo_order {
            if lowerer.plan.region_owner[blk_id].is_some() {
                continue;
            }
            let seed_body = if blk_id == 0 {
                std::mem::take(&mut pending_entry)
            } else {
                Vec::new()
            };
            lowerer.rewrite_uniform_block(blk_id, seed_body)?;
        }

        lowerer.patch_deferred_phis();
        self.verify_ssa_integrity()
    }

    /// Computes divergence classification and maximal single-entry single-exit
    /// divergent branch regions via coupled fixed-point iteration.
    fn build_dual_lane_plan(&self) -> Result<DualLanePlan, PairReject> {
        let blk_count = self.blocks.len();
        let inst_count = self.insts.len();
        let fwd_cfg = self.forward_cfg();

        // Build reversed CFG rooted at synthetic post-exit sink `blk_count` for post-dominators.
        let sink = blk_count;
        let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); blk_count + 1];
        for &blk_id in &fwd_cfg.rpo {
            let outs = successors(self.blocks[blk_id].term);
            if outs.is_empty() {
                rev_adj[sink].push(blk_id);
            } else {
                for &dst in outs.iter() {
                    rev_adj[dst].push(blk_id);
                }
            }
        }
        let pdom_cfg = CfgGraph::build(blk_count + 1, sink, |node| &rev_adj[node]);

        let mut divergent = vec![false; inst_count];
        let mut region_owner: Vec<Option<usize>> = vec![None; blk_count];
        let mut region_merges: FastMap<usize, usize> = FastMap::default();
        let mut is_merge_blk = vec![false; blk_count];

        loop {
            // Propagate per-instruction divergence until quiescence.
            let mut val_grew = false;
            loop {
                let mut round_grew = false;
                for &blk_id in &fwd_cfg.rpo {
                    let in_region = region_owner[blk_id].is_some();
                    let at_merge = is_merge_blk[blk_id];
                    let phi_len = self.blocks[blk_id].phis.len();
                    for (slot, &inst_id) in self.blocks[blk_id]
                        .phis
                        .iter()
                        .chain(&self.blocks[blk_id].body)
                        .enumerate()
                    {
                        if divergent[inst_id as usize] {
                            continue;
                        }
                        let varies = in_region
                            || (at_merge && slot < phi_len)
                            || self.inst_is_divergent(inst_id, &divergent);
                        if varies {
                            divergent[inst_id as usize] = true;
                            round_grew = true;
                        }
                    }
                }
                val_grew |= round_grew;
                if !round_grew {
                    break;
                }
            }

            // Re-discover outermost SESE divergent regions from the updated divergence set.
            let prev_merges = region_merges.clone();
            region_owner.fill(None);
            region_merges.clear();
            is_merge_blk.fill(false);

            for &hdr in &fwd_cfg.rpo {
                if region_owner[hdr].is_some() {
                    continue;
                }
                let Some(Term::CondBr(cond, br_t, br_f)) = self.blocks[hdr].term else {
                    continue;
                };
                let cond_varies = matches!(cond, V::Inst(cid) if divergent[cid as usize]);
                if br_t == br_f || !cond_varies {
                    continue;
                }
                let merge_blk = pdom_cfg.idom[hdr];
                if merge_blk >= blk_count {
                    return Err(PairReject::DivergentExit);
                }

                let mut members = Vec::new();
                let mut work = vec![br_t, br_f];
                while let Some(cur) = work.pop() {
                    if cur == merge_blk || region_owner[cur] == Some(hdr) {
                        continue;
                    }
                    if cur == hdr {
                        return Err(PairReject::DivergentLoop);
                    }
                    if region_owner[cur].is_some() {
                        return Err(PairReject::NonSingleEntryRegion);
                    }
                    region_owner[cur] = Some(hdr);
                    members.push(cur);
                    for &next_blk in successors(self.blocks[cur].term).iter() {
                        work.push(next_blk);
                    }
                }

                let owned_by_hdr = |blk: usize| blk == hdr || region_owner[blk] == Some(hdr);
                for &member in &members {
                    if !fwd_cfg.preds[member].iter().all(|&p| owned_by_hdr(p)) {
                        return Err(PairReject::NonSingleEntryRegion);
                    }
                }
                if !fwd_cfg.preds[merge_blk].iter().all(|&p| owned_by_hdr(p)) {
                    return Err(PairReject::ExternalJoinEdge);
                }
                region_merges.insert(hdr, merge_blk);
                is_merge_blk[merge_blk] = true;
            }

            if !val_grew && prev_merges == region_merges {
                break;
            }
        }

        Ok(DualLanePlan {
            rpo: fwd_cfg.rpo,
            divergent,
            region_owner,
            region_merges,
            is_merge_blk,
        })
    }

    fn inst_is_divergent(&self, inst_id: u32, divergent: &[bool]) -> bool {
        let entry = &self.insts[inst_id as usize];
        let val_varies = |val: V| matches!(val, V::Inst(id) if divergent[id as usize]);
        match (self.dx_code(inst_id), &entry.op) {
            (Some(dxop::WAVE_LANE_IDX | dxop::FLAT_TID | dxop::WAVE_PREFIX_OP), _) => true,
            (Some(code), _) if is_uniform_wave_result(code) => false,
            (Some(dxop::WAVE_READ_AT), Op::Call(_, call_args)) => call_args
                .get(2)
                .is_some_and(|&lane_arg| val_varies(lane_arg)),
            _ => {
                if self.has_side_effect(inst_id) {
                    return true;
                }
                let mut depends_on_var = false;
                for_each_operand(&entry.op, |val| depends_on_var |= val_varies(val));
                depends_on_var
            }
        }
    }

    /// Rejects instructions and ballot usage patterns that cannot be lowered safely.
    fn audit_pair_eligibility(&self, plan: &DualLanePlan) -> Result<(), PairReject> {
        let mut is_ballot = vec![false; self.insts.len()];
        let mut any_ballot = false;

        for &blk_id in &plan.rpo {
            let inside_region = plan.region_owner[blk_id].is_some();
            for &inst_id in self.blocks[blk_id]
                .phis
                .iter()
                .chain(&self.blocks[blk_id].body)
            {
                let entry = &self.insts[inst_id as usize];
                if matches!(
                    entry.op,
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..)
                ) {
                    return Err(PairReject::GroupMemory);
                }
                let Some(code) = self.dx_code(inst_id) else {
                    continue;
                };
                if let Op::Call(callee, _) = &entry.op
                    && self.funcs[*callee as usize].effect() == Effect::Lanes
                    && !matches!(
                        code,
                        dxop::WAVE_LANE_IDX
                            | dxop::WAVE_ANY_TRUE
                            | dxop::WAVE_ALL_TRUE
                            | dxop::WAVE_BALLOT..=dxop::WAVE_PREFIX_OP
                    )
                {
                    return Err(PairReject::UnsupportedOp);
                }

                match code {
                    dxop::BARRIER => return Err(PairReject::GroupMemory),
                    dxop::THREAD_ID
                    | dxop::THREAD_ID_IN_GROUP
                    | dxop::WAVE_IS_FIRST
                    | dxop::WAVE_LANE_CNT
                    | dxop::WAVE_ALL_EQ
                    | dxop::QUAD_READ_AT
                    | dxop::QUAD_OP
                    | dxop::WAVE_ALL_BIT_CNT
                    | dxop::WAVE_PREFIX_BIT_CNT => return Err(PairReject::UnsupportedOp),
                    dxop::WAVE_ANY_TRUE
                    | dxop::WAVE_ALL_TRUE
                    | dxop::WAVE_BALLOT
                    | dxop::WAVE_READ_AT
                    | dxop::WAVE_READ_FIRST
                    | dxop::WAVE_ACTIVE_OP
                    | dxop::WAVE_ACTIVE_BIT
                    | dxop::WAVE_PREFIX_OP
                        if inside_region =>
                    {
                        return Err(PairReject::WaveInDivergentRegion);
                    }
                    dxop::WAVE_BALLOT => {
                        is_ballot[inst_id as usize] = true;
                        any_ballot = true;
                    }
                    dxop::WAVE_ACTIVE_OP | dxop::WAVE_PREFIX_OP => {
                        self.validate_wave_arith_reduction(entry, code)?;
                    }
                    dxop::WAVE_ACTIVE_BIT => {
                        let Op::Call(_, call_args) = &entry.op else {
                            return Err(PairReject::UnsupportedReduction);
                        };
                        let kind = call_args.get(2).and_then(|&arg| self.int_value(arg));
                        if !matches!(kind, Some(0..=2)) {
                            return Err(PairReject::UnsupportedReduction);
                        }
                    }
                    _ => {}
                }
            }
        }

        if any_ballot {
            for &blk_id in &plan.rpo {
                for &inst_id in self.blocks[blk_id]
                    .phis
                    .iter()
                    .chain(&self.blocks[blk_id].body)
                {
                    let entry = &self.insts[inst_id as usize];
                    let allowed_extract = matches!(entry.op, Op::Extract(_, 0 | 1));
                    let mut invalid_use = false;
                    for_each_operand(&entry.op, |val| {
                        if let V::Inst(src_id) = val
                            && is_ballot[src_id as usize]
                            && !allowed_extract
                        {
                            invalid_use = true;
                        }
                    });
                    if invalid_use {
                        return Err(PairReject::InvalidBallotUse);
                    }
                }
            }
        }
        Ok(())
    }

    fn validate_wave_arith_reduction(&self, entry: &Inst, code: i64) -> Result<(), PairReject> {
        let Op::Call(_, call_args) = &entry.op else {
            return Err(PairReject::UnsupportedReduction);
        };
        let op_kind = call_args.get(2).and_then(|&arg| self.int_value(arg));
        let res_ty = &self.types[entry.ty.0 as usize];
        let supported = matches!(
            (code, op_kind, res_ty),
            (
                _,
                Some(0),
                TypeDef::Int(32) | TypeDef::Float | TypeDef::Double
            ) | (
                dxop::WAVE_ACTIVE_OP,
                Some(2 | 3),
                TypeDef::Int(32) | TypeDef::Float
            )
        );
        if supported {
            Ok(())
        } else {
            Err(PairReject::UnsupportedReduction)
        }
    }

    /// Emits the entry-block prologue computing `[lane_lo, lane_hi]` and `[flat_lo, flat_hi]`.
    fn emit_dual_lane_prologue(
        &mut self,
        counter: Option<(V, u32, u32)>,
    ) -> Result<(Vec<u32>, [V; 2], [V; 2]), PairReject> {
        let ty_i32 = self.int(32);
        let mut prefix = Vec::new();
        let fn_lane = self.declare_dx_op("waveGetLaneIndex", Attr::ReadOnly, ty_i32, &[]);
        let op_lane = self.i32(dxop::WAVE_LANE_IDX as u32);
        let lane_lo = self.append_inst(&mut prefix, ty_i32, Op::Call(fn_lane, vec![op_lane]));
        let k_32 = self.i32(32);
        let lane_hi = self.append_inst(&mut prefix, ty_i32, Op::Bin(Bin::Add, lane_lo, k_32));

        let (flat_lo, flat_hi) = match counter {
            None => (lane_lo, lane_hi),
            Some((tgsm_arr, slot_idx, barrier_mode)) => {
                let TypeDef::Ptr(arr_ty, addr_space) =
                    self.types[self.type_of(tgsm_arr).0 as usize]
                else {
                    return Err(PairReject::GroupMemory);
                };
                let TypeDef::Array(_, elem_ty) = self.types[arr_ty.0 as usize] else {
                    return Err(PairReject::GroupMemory);
                };
                let elem_ptr_ty = self.ptr_in(elem_ty, addr_space);
                let ty_void = self.void();
                let ty_i1 = self.int(1);
                let k_0 = self.i32(0);
                let k_slot = self.i32(slot_idx);
                let k_64 = self.i32(64);

                let init_ptr = self.append_inst(
                    &mut prefix,
                    elem_ptr_ty,
                    Op::Gep(arr_ty, tgsm_arr, vec![k_0, k_slot]),
                );
                self.append_inst(&mut prefix, ty_void, Op::Store(init_ptr, k_0));

                let fn_bar = self.declare_dx_op("barrier", Attr::NoDuplicate, ty_void, &[ty_i32]);
                let op_bar = self.i32(dxop::BARRIER as u32);
                let mode_val = self.i32(barrier_mode);
                self.append_inst(
                    &mut prefix,
                    ty_void,
                    Op::Call(fn_bar, vec![op_bar, mode_val]),
                );

                let is_lane0 =
                    self.append_inst(&mut prefix, ty_i1, Op::Cmp(pred::EQ, lane_lo, k_0));
                let wave_step =
                    self.append_inst(&mut prefix, ty_i32, Op::Select(is_lane0, k_64, k_0));
                let atomic_ptr = self.append_inst(
                    &mut prefix,
                    elem_ptr_ty,
                    Op::Gep(arr_ty, tgsm_arr, vec![k_0, k_slot]),
                );
                let claimed = self.append_inst(
                    &mut prefix,
                    ty_i32,
                    Op::AtomicRmw(Rmw::Add, atomic_ptr, wave_step),
                );
                let fn_first =
                    self.declare_dx_op("waveReadLaneFirst.i32", Attr::NoUnwind, ty_i32, &[ty_i32]);
                let op_first = self.i32(dxop::WAVE_READ_FIRST as u32);
                let wave_base = self.append_inst(
                    &mut prefix,
                    ty_i32,
                    Op::Call(fn_first, vec![op_first, claimed]),
                );

                let f_lo =
                    self.append_inst(&mut prefix, ty_i32, Op::Bin(Bin::Add, wave_base, lane_lo));
                let f_hi = self.append_inst(&mut prefix, ty_i32, Op::Bin(Bin::Add, f_lo, k_32));
                (f_lo, f_hi)
            }
        };

        Ok((prefix, [lane_lo, lane_hi], [flat_lo, flat_hi]))
    }

    pub(in crate::emit) fn declare_dx_op(
        &mut self,
        suffix: &str,
        attr: Attr,
        ret: Ty,
        extra_params: &[Ty],
    ) -> u32 {
        let ty_i32 = self.int(32);
        let mut sig_params = Vec::with_capacity(1 + extra_params.len());
        sig_params.push(ty_i32);
        sig_params.extend_from_slice(extra_params);
        let sig_ty = self.func_ty(ret, sig_params);
        self.ptr(sig_ty);
        let mut sym = String::with_capacity(6 + suffix.len());
        sym.push_str("dx.op.");
        sym.push_str(suffix);
        let V::Func(fid) = self.function(&sym, sig_ty, Some(attr), false) else {
            unreachable!("function declaration always returns V::Func")
        };
        fid
    }

    fn append_inst(&mut self, target: &mut Vec<u32>, ty: Ty, op: Op) -> V {
        let id = super::append_indexed(&mut self.insts, Inst { ty, op });
        target.push(id);
        V::Inst(id)
    }

    fn has_side_effect(&self, inst_id: u32) -> bool {
        self.class(inst_id, |callee| self.funcs[callee].effect()) == Effect::Writes
    }

    /// Post-rewrite verifier checking unique instruction placement, phi predecessor
    /// exactness, operand type agreement, and strict SSA dominance across all blocks.
    fn verify_ssa_integrity(&self) -> Result<(), PairReject> {
        let cfg = self.forward_cfg();
        let mut def_site: Vec<Option<(usize, usize)>> = vec![None; self.insts.len()];

        for &blk_id in &cfg.rpo {
            let blk = &self.blocks[blk_id];
            for (pos, &inst_id) in blk.phis.iter().chain(&blk.body).enumerate() {
                if def_site[inst_id as usize].replace((blk_id, pos)).is_some() {
                    return Err(PairReject::SsaVerificationFailed);
                }
            }
        }

        let live_at_exit = |val: V, blk_id: usize| -> bool {
            let V::Inst(src_id) = val else {
                return true;
            };
            def_site[src_id as usize].is_some_and(|(def_blk, _)| cfg.dominates(def_blk, blk_id))
        };

        for &blk_id in &cfg.rpo {
            let blk = &self.blocks[blk_id];
            let phi_count = blk.phis.len();
            let mut expected_preds = cfg.preds[blk_id].clone();
            expected_preds.sort_unstable();
            expected_preds.dedup();

            for (pos, &inst_id) in blk.phis.iter().chain(&blk.body).enumerate() {
                let entry = &self.insts[inst_id as usize];
                if let Op::Phi(edges) = &entry.op {
                    if pos >= phi_count {
                        return Err(PairReject::SsaVerificationFailed);
                    }
                    let mut actual_preds: Vec<usize> = edges.iter().map(|&(_, p)| p).collect();
                    actual_preds.sort_unstable();
                    if actual_preds != expected_preds {
                        return Err(PairReject::SsaVerificationFailed);
                    }
                    let valid_edges = edges.iter().all(|&(val, pred_blk)| {
                        live_at_exit(val, pred_blk) && self.type_of(val) == entry.ty
                    });
                    if !valid_edges {
                        return Err(PairReject::SsaVerificationFailed);
                    }
                    continue;
                }

                if pos < phi_count {
                    return Err(PairReject::SsaVerificationFailed);
                }
                let mut operands_ok = true;
                for_each_operand(&entry.op, |val| {
                    if let V::Inst(src_id) = val {
                        operands_ok &= def_site[src_id as usize].is_some_and(|(block, index)| {
                            if block == blk_id {
                                index < pos
                            } else {
                                cfg.dominates(block, blk_id)
                            }
                        });
                    }
                });
                if !operands_ok {
                    return Err(PairReject::SsaVerificationFailed);
                }
            }

            let Some(term) = blk.term else {
                return Err(PairReject::SsaVerificationFailed);
            };
            if let Term::CondBr(cond, ..) = term
                && !live_at_exit(cond, blk_id)
            {
                return Err(PairReject::SsaVerificationFailed);
            }
        }
        Ok(())
    }
}

impl DualLaneLowerer<'_> {
    #[inline]
    fn resolve_lane(&self, val: V, lane: usize) -> V {
        if let V::Inst(id) = val
            && let Some(pair) = self.lane_values.get(&id)
        {
            return pair[lane];
        }
        val
    }

    fn rewrite_uniform_block(
        &mut self,
        blk_id: usize,
        mut emitted: Vec<u32>,
    ) -> Result<(), PairReject> {
        if !self.plan.is_merge_blk[blk_id] {
            let orig_phis = std::mem::take(&mut self.module.blocks[blk_id].phis);
            let mut next_phis = Vec::with_capacity(orig_phis.len() * 2);
            for phi_id in orig_phis {
                next_phis.push(phi_id);
                self.deferred_phis.push((phi_id, 0));
                if self.plan.divergent[phi_id as usize] {
                    let cloned = self.module.insts[phi_id as usize].clone();
                    let hi_val = self
                        .module
                        .append_inst(&mut next_phis, cloned.ty, cloned.op);
                    let V::Inst(hi_id) = hi_val else {
                        unreachable!("append_inst always returns V::Inst")
                    };
                    self.deferred_phis.push((hi_id, 1));
                    self.lane_values.insert(phi_id, [V::Inst(phi_id), hi_val]);
                }
            }
            self.module.blocks[blk_id].phis = next_phis;
        }

        let orig_body = std::mem::take(&mut self.module.blocks[blk_id].body);
        for inst_id in orig_body {
            self.rewrite_uniform_inst(inst_id, &mut emitted)?;
        }
        self.module.blocks[blk_id].body = emitted;

        if let Some(Term::CondBr(cond, br_t, br_f)) = self.module.blocks[blk_id].term {
            if let Some(&merge_blk) = self.plan.region_merges.get(&blk_id) {
                self.serialize_divergent_region(blk_id, merge_blk, cond, br_t, br_f);
            } else {
                let uniform_cond = self.resolve_lane(cond, 0);
                self.module.blocks[blk_id].term = Some(Term::CondBr(uniform_cond, br_t, br_f));
            }
        }
        Ok(())
    }

    /// Serializes a single-entry single-exit divergent region `(hdr -> merge_blk)`
    /// into two sequential executions: lane 0 runs the original blocks into a fresh
    /// midpoint block `mid_join`, which then branches for lane 1 through cloned blocks
    /// converging into `merge_blk`.
    fn serialize_divergent_region(
        &mut self,
        hdr: usize,
        merge_blk: usize,
        cond: V,
        br_t: usize,
        br_f: usize,
    ) {
        let members: Vec<usize> = self
            .plan
            .region_owner
            .iter()
            .enumerate()
            .filter_map(|(blk, &owner)| (owner == Some(hdr)).then_some(blk))
            .collect();
        let is_prebound_id = |m: &Module, id: u32| {
            matches!(m.dx_code(id), Some(dxop::WAVE_LANE_IDX | dxop::FLAT_TID))
        };

        let mid_join = self.module.new_block();
        let mut clone_map: FastMap<usize, usize> = FastMap::default();
        for &src_blk in &members {
            clone_map.insert(src_blk, self.module.new_block());
        }

        // Duplicate region instructions for lane 1 before mutating lane 0's blocks.
        let mut hi_local: FastMap<u32, V> = FastMap::default();
        for &src_blk in &members {
            let dst_blk = clone_map[&src_blk];
            let src_phis = self.module.blocks[src_blk].phis.clone();
            let mut dst_phis = Vec::with_capacity(src_phis.len());
            for phi_id in src_phis {
                let snap = self.module.insts[phi_id as usize].clone();
                let dup = self.module.append_inst(&mut dst_phis, snap.ty, snap.op);
                hi_local.insert(phi_id, dup);
            }
            self.module.blocks[dst_blk].phis = dst_phis;

            let src_body = self.module.blocks[src_blk].body.clone();
            let mut dst_body = Vec::with_capacity(src_body.len());
            for inst_id in src_body {
                if is_prebound_id(self.module, inst_id) {
                    continue;
                }
                let snap = self.module.insts[inst_id as usize].clone();
                let dup = self.module.append_inst(&mut dst_body, snap.ty, snap.op);
                hi_local.insert(inst_id, dup);
            }
            self.module.blocks[dst_blk].body = dst_body;
        }

        let resolve_hi = |lowerer: &Self, val: V| -> V {
            if let V::Inst(id) = val {
                hi_local
                    .get(&id)
                    .copied()
                    .unwrap_or_else(|| lowerer.resolve_lane(val, 1))
            } else {
                val
            }
        };
        let remap_hi_blk = |blk: usize| clone_map.get(&blk).copied().unwrap_or(blk);

        // Patch operands, phi predecessor labels, and terminators in lane 1's cloned blocks.
        for &src_blk in &members {
            let dst_blk = clone_map[&src_blk];
            let all_cloned: Vec<u32> = self.module.blocks[dst_blk]
                .phis
                .iter()
                .chain(&self.module.blocks[dst_blk].body)
                .copied()
                .collect();
            for cloned_id in all_cloned {
                let mut patched = self.module.insts[cloned_id as usize].op.clone();
                rewrite_operands(&mut patched, |val| resolve_hi(self, val));
                if let Op::Phi(edges) = &mut patched {
                    for edge in edges.iter_mut() {
                        edge.1 = if edge.1 == hdr {
                            mid_join
                        } else {
                            remap_hi_blk(edge.1)
                        };
                    }
                }
                self.module.insts[cloned_id as usize].op = patched;
            }
            let next_term = match self.module.blocks[src_blk].term {
                Some(Term::Br(dst)) => Some(Term::Br(remap_hi_blk(dst))),
                Some(Term::CondBr(k, t_dst, f_dst)) => Some(Term::CondBr(
                    resolve_hi(self, k),
                    remap_hi_blk(t_dst),
                    remap_hi_blk(f_dst),
                )),
                other => other,
            };
            self.module.blocks[dst_blk].term = next_term;
        }

        // Patch lane 0's original region blocks to converge into `mid_join`.
        let remap_lo_blk = |blk: usize| if blk == merge_blk { mid_join } else { blk };
        for &src_blk in &members {
            let filtered_body: Vec<u32> = self.module.blocks[src_blk]
                .body
                .iter()
                .copied()
                .filter(|&id| !is_prebound_id(self.module, id))
                .collect();
            let all_lo: Vec<u32> = self.module.blocks[src_blk]
                .phis
                .iter()
                .chain(&filtered_body)
                .copied()
                .collect();
            for inst_id in all_lo {
                let mut patched = self.module.insts[inst_id as usize].op.clone();
                rewrite_operands(&mut patched, |val| self.resolve_lane(val, 0));
                self.module.insts[inst_id as usize].op = patched;
            }
            self.module.blocks[src_blk].body = filtered_body;
            let lo_term = match self.module.blocks[src_blk].term {
                Some(Term::Br(dst)) => Some(Term::Br(remap_lo_blk(dst))),
                Some(Term::CondBr(k, t_dst, f_dst)) => Some(Term::CondBr(
                    self.resolve_lane(k, 0),
                    remap_lo_blk(t_dst),
                    remap_lo_blk(f_dst),
                )),
                other => other,
            };
            self.module.blocks[src_blk].term = lo_term;
        }

        let hdr_term = Term::CondBr(
            self.resolve_lane(cond, 0),
            remap_lo_blk(br_t),
            remap_lo_blk(br_f),
        );
        self.module.blocks[hdr].term = Some(hdr_term);
        let mid_term = Term::CondBr(
            self.resolve_lane(cond, 1),
            remap_hi_blk(br_t),
            remap_hi_blk(br_f),
        );
        self.module.blocks[mid_join].term = Some(mid_term);

        // Split merge-block phis: lane 0 joins at `mid_join`, lane 1 joins at `merge_blk`.
        let merge_phis = self.module.blocks[merge_blk].phis.clone();
        let mut mid_phis = Vec::with_capacity(merge_phis.len());
        for phi_id in merge_phis {
            let snap = self.module.insts[phi_id as usize].clone();
            let Op::Phi(edges) = snap.op else {
                unreachable!("merge_blk.phis contains only Op::Phi")
            };
            let lo_edges: Vec<(V, usize)> = edges
                .iter()
                .map(|&(val, pred_blk)| (self.resolve_lane(val, 0), pred_blk))
                .collect();
            let hi_edges: Vec<(V, usize)> = edges
                .iter()
                .map(|&(val, pred_blk)| {
                    let mapped_pred = if pred_blk == hdr {
                        mid_join
                    } else {
                        remap_hi_blk(pred_blk)
                    };
                    (resolve_hi(self, val), mapped_pred)
                })
                .collect();
            let lo_phi = self
                .module
                .append_inst(&mut mid_phis, snap.ty, Op::Phi(lo_edges));
            self.module.insts[phi_id as usize].op = Op::Phi(hi_edges);
            self.lane_values.insert(phi_id, [lo_phi, V::Inst(phi_id)]);
        }
        self.module.blocks[mid_join].phis = mid_phis;
    }

    fn rewrite_uniform_inst(
        &mut self,
        inst_id: u32,
        emitted: &mut Vec<u32>,
    ) -> Result<(), PairReject> {
        let snap = self.module.insts[inst_id as usize].clone();
        let code = self.module.dx_code(inst_id);
        if matches!(code, Some(dxop::WAVE_LANE_IDX | dxop::FLAT_TID)) {
            return Ok(());
        }
        if let Op::Extract(V::Inst(src_id), word_idx) = snap.op
            && let Some(&halves) = self.ballot_halves.get(&src_id)
        {
            self.module.insts[inst_id as usize].op = Op::Extract(halves[word_idx as usize], 0);
            emitted.push(inst_id);
            return Ok(());
        }
        if let (
            Some(wave_code @ dxop::WAVE_IS_FIRST..=dxop::WAVE_PREFIX_OP),
            Op::Call(callee, call_args),
        ) = (code, &snap.op)
        {
            return self
                .lower_wave_intrinsic(inst_id, wave_code, *callee, call_args, snap.ty, emitted);
        }

        let mut op_lo = snap.op.clone();
        let mut op_hi = snap.op;
        rewrite_operands(&mut op_lo, |val| self.resolve_lane(val, 0));
        rewrite_operands(&mut op_hi, |val| self.resolve_lane(val, 1));
        let duplicate = self.module.has_side_effect(inst_id) || !operands_match(&op_lo, &op_hi);

        self.module.insts[inst_id as usize].op = op_lo;
        emitted.push(inst_id);
        if duplicate {
            let hi_val = self.module.append_inst(emitted, snap.ty, op_hi);
            self.lane_values.insert(inst_id, [V::Inst(inst_id), hi_val]);
        }
        Ok(())
    }

    fn lower_wave_intrinsic(
        &mut self,
        inst_id: u32,
        wave_code: i64,
        callee: u32,
        call_args: &[V],
        res_ty: Ty,
        emitted: &mut Vec<u32>,
    ) -> Result<(), PairReject> {
        let src_val = *call_args.get(1).ok_or(PairReject::UnsupportedOp)?;
        let (val_lo, val_hi) = (self.resolve_lane(src_val, 0), self.resolve_lane(src_val, 1));
        let build_call = |replacement: V| {
            let mut next_args = call_args.to_vec();
            next_args[1] = replacement;
            Op::Call(callee, next_args)
        };

        match wave_code {
            dxop::WAVE_BALLOT => {
                self.module.insts[inst_id as usize].op = build_call(val_lo);
                emitted.push(inst_id);
                let hi_ballot = if val_lo == val_hi {
                    V::Inst(inst_id)
                } else {
                    self.module.append_inst(emitted, res_ty, build_call(val_hi))
                };
                self.ballot_halves
                    .insert(inst_id, [V::Inst(inst_id), hi_ballot]);
            }
            dxop::WAVE_ANY_TRUE | dxop::WAVE_ALL_TRUE => {
                let merged_pred = if val_lo == val_hi {
                    val_lo
                } else {
                    let ty_i1 = self.module.int(1);
                    let combine_op = if wave_code == dxop::WAVE_ANY_TRUE {
                        Bin::Or
                    } else {
                        Bin::And
                    };
                    self.module
                        .append_inst(emitted, ty_i1, Op::Bin(combine_op, val_lo, val_hi))
                };
                self.module.insts[inst_id as usize].op = build_call(merged_pred);
                emitted.push(inst_id);
            }
            dxop::WAVE_READ_FIRST => {
                self.module.insts[inst_id as usize].op = build_call(val_lo);
                emitted.push(inst_id);
            }
            dxop::WAVE_READ_AT => {
                let lane_arg = *call_args.get(2).ok_or(PairReject::UnsupportedOp)?;
                if val_lo == val_hi {
                    self.lane_values.insert(inst_id, [val_lo, val_lo]);
                    return Ok(());
                }
                let ty_i1 = self.module.int(1);
                let ty_i32 = self.module.int(32);
                let mask_31 = self.module.i32(31);
                let split_32 = self.module.i32(32);
                let opcode_arg = call_args[0];

                let mut emit_half_select = |m: &mut Module, idx_val: V| -> V {
                    let sub_lane =
                        m.append_inst(emitted, ty_i32, Op::Bin(Bin::And, idx_val, mask_31));
                    let from_lo = m.append_inst(
                        emitted,
                        res_ty,
                        Op::Call(callee, vec![opcode_arg, val_lo, sub_lane]),
                    );
                    let from_hi = m.append_inst(
                        emitted,
                        res_ty,
                        Op::Call(callee, vec![opcode_arg, val_hi, sub_lane]),
                    );
                    let pick_lo =
                        m.append_inst(emitted, ty_i1, Op::Cmp(pred::IULT, idx_val, split_32));
                    m.append_inst(emitted, res_ty, Op::Select(pick_lo, from_lo, from_hi))
                };

                let lane_idx_lo = self.resolve_lane(lane_arg, 0);
                let lane_idx_hi = self.resolve_lane(lane_arg, 1);
                let res_lo = emit_half_select(self.module, lane_idx_lo);
                let res_hi = if lane_idx_lo == lane_idx_hi {
                    res_lo
                } else {
                    emit_half_select(self.module, lane_idx_hi)
                };
                self.lane_values.insert(inst_id, [res_lo, res_hi]);
            }
            dxop::WAVE_ACTIVE_OP | dxop::WAVE_ACTIVE_BIT => {
                self.module.insts[inst_id as usize].op = build_call(val_lo);
                emitted.push(inst_id);
                let red_lo = V::Inst(inst_id);
                let red_hi = if val_lo == val_hi {
                    red_lo
                } else {
                    self.module.append_inst(emitted, res_ty, build_call(val_hi))
                };
                let kind = call_args
                    .get(2)
                    .and_then(|&arg| self.module.int_value(arg))
                    .ok_or(PairReject::UnsupportedReduction)?;
                let combined = match (wave_code, kind) {
                    (dxop::WAVE_ACTIVE_OP, 0) => {
                        self.module
                            .append_inst(emitted, res_ty, Op::Bin(Bin::Add, red_lo, red_hi))
                    }
                    (dxop::WAVE_ACTIVE_OP, 2 | 3) => {
                        let is_f32 = self.module.types[res_ty.0 as usize] == TypeDef::Float;
                        let is_unsigned =
                            call_args.get(3).and_then(|&arg| self.module.int_value(arg)) == Some(1);
                        let is_max = kind == 3;
                        // DXIL binary opcodes: FMax=35, FMin=36, IMax=37, IMin=38, UMax=39, UMin=40.
                        let dx_bin_op: u32 = if is_f32 {
                            if is_max { 35 } else { 36 }
                        } else if is_unsigned {
                            if is_max { 39 } else { 40 }
                        } else if is_max {
                            37
                        } else {
                            38
                        };
                        let fn_name = if is_f32 { "binary.f32" } else { "binary.i32" };
                        let fn_bin = self.module.declare_dx_op(
                            fn_name,
                            Attr::ReadNone,
                            res_ty,
                            &[res_ty, res_ty],
                        );
                        let op_const = self.module.i32(dx_bin_op);
                        self.module.append_inst(
                            emitted,
                            res_ty,
                            Op::Call(fn_bin, vec![op_const, red_lo, red_hi]),
                        )
                    }
                    (dxop::WAVE_ACTIVE_BIT, 0) => {
                        self.module
                            .append_inst(emitted, res_ty, Op::Bin(Bin::And, red_lo, red_hi))
                    }
                    (dxop::WAVE_ACTIVE_BIT, 1) => {
                        self.module
                            .append_inst(emitted, res_ty, Op::Bin(Bin::Or, red_lo, red_hi))
                    }
                    (dxop::WAVE_ACTIVE_BIT, 2) => {
                        self.module
                            .append_inst(emitted, res_ty, Op::Bin(Bin::Xor, red_lo, red_hi))
                    }
                    _ => return Err(PairReject::UnsupportedReduction),
                };
                self.lane_values.insert(inst_id, [combined, combined]);
            }
            dxop::WAVE_PREFIX_OP => {
                self.module.insts[inst_id as usize].op = build_call(val_lo);
                emitted.push(inst_id);
                let active_sym = match self.module.types[res_ty.0 as usize] {
                    TypeDef::Int(32) => "waveActiveOp.i32",
                    TypeDef::Float => "waveActiveOp.f32",
                    TypeDef::Double => "waveActiveOp.f64",
                    _ => return Err(PairReject::UnsupportedReduction),
                };
                let ty_i8 = self.module.int(8);
                let fn_total = self.module.declare_dx_op(
                    active_sym,
                    Attr::NoUnwind,
                    res_ty,
                    &[res_ty, ty_i8, ty_i8],
                );
                let op_active = self.module.i32(dxop::WAVE_ACTIVE_OP as u32);
                let sum_kind = self.module.i8(0);
                let signedness = *call_args.get(3).ok_or(PairReject::UnsupportedOp)?;
                let low_total = self.module.append_inst(
                    emitted,
                    res_ty,
                    Op::Call(fn_total, vec![op_active, val_lo, sum_kind, signedness]),
                );
                let hi_local_prefix = self.module.append_inst(emitted, res_ty, build_call(val_hi));
                let hi_full_prefix = self.module.append_inst(
                    emitted,
                    res_ty,
                    Op::Bin(Bin::Add, low_total, hi_local_prefix),
                );
                self.lane_values
                    .insert(inst_id, [V::Inst(inst_id), hi_full_prefix]);
            }
            _ => return Err(PairReject::UnsupportedOp),
        }
        Ok(())
    }

    fn patch_deferred_phis(&mut self) {
        let pending = std::mem::take(&mut self.deferred_phis);
        for (phi_id, lane) in pending {
            let mut updated = self.module.insts[phi_id as usize].op.clone();
            rewrite_operands(&mut updated, |val| self.resolve_lane(val, lane));
            self.module.insts[phi_id as usize].op = updated;
        }
    }
}

#[inline]
const fn is_uniform_wave_result(code: i64) -> bool {
    matches!(
        code,
        dxop::WAVE_ANY_TRUE
            | dxop::WAVE_ALL_TRUE
            | dxop::WAVE_BALLOT
            | dxop::WAVE_READ_FIRST
            | dxop::WAVE_ACTIVE_OP
            | dxop::WAVE_ACTIVE_BIT
    )
}

/// Zero-allocation structural operand equality between two instructions of identical opcode.
fn operands_match(lhs: &Op, rhs: &Op) -> bool {
    match (lhs, rhs) {
        (Op::Bin(_, a1, b1), Op::Bin(_, a2, b2))
        | (Op::Cmp(_, a1, b1), Op::Cmp(_, a2, b2))
        | (Op::Store(a1, b1), Op::Store(a2, b2))
        | (Op::AtomicRmw(_, a1, b1), Op::AtomicRmw(_, a2, b2)) => a1 == a2 && b1 == b2,
        (Op::Cast(_, a1), Op::Cast(_, a2))
        | (Op::Extract(a1, _), Op::Extract(a2, _))
        | (Op::Load(a1), Op::Load(a2)) => a1 == a2,
        (Op::Select(a1, b1, c1), Op::Select(a2, b2, c2))
        | (Op::CmpXchg(a1, b1, c1), Op::CmpXchg(a2, b2, c2)) => a1 == a2 && b1 == b2 && c1 == c2,
        (Op::Call(_, args1), Op::Call(_, args2)) => args1 == args2,
        (Op::Phi(edges1), Op::Phi(edges2)) => {
            edges1.len() == edges2.len() && edges1.iter().zip(edges2).all(|(e1, e2)| e1.0 == e2.0)
        }
        (Op::Gep(_, base1, idx1), Op::Gep(_, base2, idx2)) => base1 == base2 && idx1 == idx2,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new_compute_module() -> (Module, Ty, Ty, Ty, Ty) {
        let mut module = Module::default();
        let ty_void = module.void();
        let ty_i1 = module.int(1);
        let ty_i8 = module.int(8);
        let ty_i32 = module.int(32);
        let sig = module.func_ty(ty_void, vec![]);
        module.ptr(sig);
        module.function("main", sig, None, true);
        (module, ty_void, ty_i1, ty_i8, ty_i32)
    }

    #[test]
    fn paired_append_preserves_order_and_optimizer_write_policy() {
        let (mut m, void, _, _, int) = new_compute_module();
        let ptr = m.global("shared", int, 3);
        let x = m.i32(1);
        let write = m.declare_dx_op("store", Attr::NoUnwind, void, &[]);
        let read = m.declare_dx_op("load", Attr::ReadOnly, int, &[]);
        let effects = m.effects();
        let mut order = vec![];
        for (ty, op, writes) in [
            (void, Op::Store(ptr, x), true),
            (int, Op::Load(ptr), false),
            (int, Op::AtomicRmw(Rmw::Add, ptr, x), true),
            (int, Op::CmpXchg(ptr, x, x), true),
            (void, Op::Call(write, vec![x]), true),
            (int, Op::Call(read, vec![x]), false),
        ] {
            let id = order.len() as u32;
            assert_eq!(m.append_inst(&mut order, ty, op), V::Inst(id));
            assert_eq!(m.has_side_effect(id), writes);
            assert_eq!(m.class(id, |f| effects[f]) == Effect::Writes, writes);
        }
        assert_eq!(order, [0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn verifier_rejects_detached_operand() {
        let (mut m, _, _, _, int) = new_compute_module();
        let b = m.new_block();
        let x = m.i32(1);
        let detached = m.append_inst(&mut vec![], int, Op::Bin(Bin::Add, x, x));
        m.push(b, int, Op::Bin(Bin::Sub, detached, x));
        m.terminate(b, Term::Ret);
        assert!(matches!(
            m.verify_ssa_integrity(),
            Err(PairReject::SsaVerificationFailed)
        ));
    }

    #[test]
    fn pair_lanes_lowers_ballot_reductions_prefix_and_sese_branch() {
        let (mut module, ty_void, ty_i1, ty_i8, ty_i32) = new_compute_module();
        let ty_i4 = module.named_struct("dx.types.i4", vec![ty_i32, ty_i32, ty_i32, ty_i32]);
        let fn_lane = module.declare_dx_op("waveGetLaneIndex", Attr::ReadOnly, ty_i32, &[]);
        let fn_ballot = module.declare_dx_op("waveActiveBallot", Attr::NoUnwind, ty_i4, &[ty_i1]);
        let fn_active = module.declare_dx_op(
            "waveActiveOp.i32",
            Attr::NoUnwind,
            ty_i32,
            &[ty_i32, ty_i8, ty_i8],
        );
        let fn_prefix = module.declare_dx_op(
            "wavePrefixOp.i32",
            Attr::NoUnwind,
            ty_i32,
            &[ty_i32, ty_i8, ty_i8],
        );
        let fn_sink =
            module.declare_dx_op("rawBufferStore.i32", Attr::NoUnwind, ty_void, &[ty_i32]);

        let blk_entry = module.new_block();
        let blk_then = module.new_block();
        let blk_merge = module.new_block();

        let k0 = module.i32(0);
        let k1 = module.i32(1);
        let k10 = module.i32(10);
        let k0_i8 = module.i8(0);
        let op_lane = module.i32(dxop::WAVE_LANE_IDX as u32);
        let op_bal = module.i32(dxop::WAVE_BALLOT as u32);
        let op_act = module.i32(dxop::WAVE_ACTIVE_OP as u32);
        let op_pfx = module.i32(dxop::WAVE_PREFIX_OP as u32);

        let lane = module.call(blk_entry, V::Func(fn_lane), vec![op_lane]);
        let is_low = module.cmp(blk_entry, pred::IULT, lane, k10);
        let bal = module.call(blk_entry, V::Func(fn_ballot), vec![op_bal, is_low]);
        let bal_lo = module.extract(blk_entry, bal, 0);
        let bal_hi = module.extract(blk_entry, bal, 1);
        let bal_or = module.bin(blk_entry, Bin::Or, bal_lo, bal_hi);
        let sum_all = module.call(
            blk_entry,
            V::Func(fn_active),
            vec![op_act, lane, k0_i8, k0_i8],
        );
        let pfx = module.call(
            blk_entry,
            V::Func(fn_prefix),
            vec![op_pfx, lane, k0_i8, k0_i8],
        );
        let base_val = module.bin(blk_entry, Bin::Add, sum_all, pfx);
        let combined = module.bin(blk_entry, Bin::Add, base_val, bal_or);
        module.terminate(blk_entry, Term::CondBr(is_low, blk_then, blk_merge));

        let bumped = module.bin(blk_then, Bin::Add, combined, k1);
        module.terminate(blk_then, Term::Br(blk_merge));

        let joined = module.phi(blk_merge, ty_i32);
        module.set_phi(joined, vec![(combined, blk_entry), (bumped, blk_then)]);
        module.call(blk_merge, V::Func(fn_sink), vec![k0, joined]);
        module.terminate(blk_merge, Term::Ret);

        module.pair_lanes(None).expect("pairing should succeed");
        let stream = module.write();
        assert_eq!(&stream[..4], b"BC\xC0\xDE");
    }

    #[test]
    fn pair_lanes_rejects_barrier_and_divergent_loop() {
        let (mut m_bar, ty_void, _, _, ty_i32) = new_compute_module();
        let fn_bar = m_bar.declare_dx_op("barrier", Attr::NoDuplicate, ty_void, &[ty_i32]);
        let blk = m_bar.new_block();
        let op_bar = m_bar.i32(dxop::BARRIER as u32);
        let mode = m_bar.i32(1);
        m_bar.call(blk, V::Func(fn_bar), vec![op_bar, mode]);
        m_bar.terminate(blk, Term::Ret);
        assert!(m_bar.pair_lanes(None).is_err());

        let (mut m_loop, _, _, _, ty_i32) = new_compute_module();
        let fn_lane = m_loop.declare_dx_op("waveGetLaneIndex", Attr::ReadOnly, ty_i32, &[]);
        let entry = m_loop.new_block();
        let hdr = m_loop.new_block();
        let done = m_loop.new_block();
        let op_lane = m_loop.i32(dxop::WAVE_LANE_IDX as u32);
        let lane = m_loop.call(entry, V::Func(fn_lane), vec![op_lane]);
        let k1 = m_loop.i32(1);
        let k0 = m_loop.i32(0);
        m_loop.terminate(entry, Term::Br(hdr));
        let iv = m_loop.phi(hdr, ty_i32);
        let next_iv = m_loop.bin(hdr, Bin::Sub, iv, k1);
        let keep = m_loop.cmp(hdr, pred::NE, next_iv, k0);
        m_loop.set_phi(iv, vec![(lane, entry), (next_iv, hdr)]);
        m_loop.terminate(hdr, Term::CondBr(keep, hdr, done));
        m_loop.terminate(done, Term::Ret);
        assert!(m_loop.pair_lanes(None).is_err());
    }
}
