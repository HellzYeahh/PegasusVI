//! Inline DXR 1.1 ray-query emission for synthetic traversal ops produced by
//! [`super::super::sites`].
//!
//! Single-shot opaque queries (`Kind::Query`) allocate a `RayQuery`, validate
//! ray inputs, run `TraceRayInline` + a tight `Proceed` loop, and extract the
//! committed triangle hit state. Candidate-body sites (`Trace` -> `Proceed` ->
//! `Candidate` -> `Commit` -> `Committed`) split the traversal across the
//! shader's own loop CFG so non-opaque alpha-test bodies run natively, with
//! optional diagnostics telemetry counters and hit-sample capture.

use super::super::sites::{
    self, Kind, RTAS_VIEWS, SAMPLE_DWORDS, SAMPLE_SITES, SAMPLES_AT, SAMPLES_KEPT, SITE_SAMPLES,
    SLOT_RT_COUNTS, SLOT_RTAS, SPARES, Synthetic, USER_RTAS,
};
use super::{Attr, Bin, Cast, Inst, Lower};
use super::{Reg, Term, V, Why, pred};
use crate::native;

/// DXIL RayQuery intrinsic opcodes and architectural constants (SM 6.5/6.6).
mod dxil_rq {
    pub const ALLOCATE_RAY_QUERY: u32 = 178;
    pub const TRACE_RAY_INLINE: u32 = 179;
    pub const PROCEED: u32 = 180;
    pub const COMMIT_NON_OPAQUE_TRIANGLE: u32 = 182;
    pub const COMMITTED_STATUS: u32 = 184;

    pub const CANDIDATE_FRONT_FACE: u32 = 191;
    pub const COMMITTED_FRONT_FACE: u32 = 192;
    pub const CANDIDATE_BARYCENTRICS: u32 = 193;
    pub const COMMITTED_BARYCENTRICS: u32 = 194;
    pub const CANDIDATE_TRIANGLE_T: u32 = 199;
    pub const COMMITTED_RAY_T: u32 = 200;

    /// StateScalar.i32 opcodes paired as `(candidate_op, committed_op)` in
    /// `sites::Field::slot` order:
    /// InstanceID, InstanceContributionToHitGroupIndex, InstanceIndex,
    /// GeometryIndex, PrimitiveIndex.
    pub const FIELD_OPS: [(u32, u32); 5] =
        [(202, 208), (214, 215), (201, 207), (203, 209), (204, 210)];
    pub const GEOMETRY_FIELD_SLOT: usize = 3;
    pub const COMMITTED_GEOMETRY_INDEX: u32 = 209;

    pub const COMMITTED_TRIANGLE_HIT: u32 = 1;
    pub const HIT_KIND_FRONT_FACE: u32 = 0xFE;
    pub const HIT_KIND_BACK_FACE: u32 = 0xFF;

    /// `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES`: all host BLAS builds contain
    /// triangle geometry exclusively, unlocking hardware triangle-only RT
    /// traversal fast paths.
    pub const FLAG_SKIP_PROCEDURAL: u32 = 0x200;

    pub const ATOMIC_BIN_OP: u32 = 78;
    pub const RAW_BUFFER_STORE: u32 = 140;
}

#[derive(Clone, Copy)]
enum QueryPhase {
    CandidateStep,
    CommittedStep,
}

#[derive(Clone, Copy)]
enum DiagSlot {
    Traced = 0,
    CandidateSeen = 1,
    CommitIssued = 2,
    CommittedHit = 3,
}

#[inline]
fn diag_counting_enabled() -> bool {
    sites::counted()
}

/// Result values emitted by an opaque single-shot `Kind::Query`.
struct SingleShotResult {
    did_hit: V,
    ray_t: Option<V>,
}

/// Decoded TLAS handle and ray inputs read at the trace entry site.
struct RayDescriptor {
    tlas: V,
    origin: [V; 3],
    direction: [V; 3],
    t_min: V,
    t_max: V,
    /// Raw i32 bit patterns ordered as `[ox, oy, oz, dx, dy, dz, tmin, tmax]`.
    raw_dwords: [V; 8],
}

impl RayDescriptor {
    fn trace_args(&self, rq_handle: V, flags: V, inst_mask: V) -> [V; 12] {
        [
            rq_handle,
            self.tlas,
            flags,
            inst_mask,
            self.origin[0],
            self.origin[1],
            self.origin[2],
            self.t_min,
            self.direction[0],
            self.direction[1],
            self.direction[2],
            self.t_max,
        ]
    }
}

/// Live state for a split candidate-loop ray query tracked across synthetic ops.
pub(in crate::emit::lower) struct OpenQuery {
    rq_handle: V,
    active_lane: V,
    ray_dwords: [V; 8],
}

impl<'a> Lower<'a> {
    /// Dispatches a synthetic ray-query instruction emitted by [`sites`].
    pub(in crate::emit::lower) fn synthetic(
        &mut self,
        inst: &Inst,
        blk_id: usize,
        inst_pos: usize,
        syn: Synthetic,
    ) -> Result<(), Why> {
        let meta = sites::site(syn.site).ok_or("ray-query site missing from table")?;
        match syn.kind {
            Kind::Init => self.emit_rq_init(inst, syn),
            Kind::Query => self.emit_rq_opaque(inst, blk_id, inst_pos, syn, meta),
            Kind::Trace => self.emit_rq_trace(inst, blk_id, inst_pos, syn, meta),
            Kind::Proceed => self.emit_rq_proceed(inst, syn),
            Kind::Candidate => self.emit_rq_candidate(inst, blk_id, inst_pos, syn, meta),
            Kind::Commit => self.emit_rq_commit(inst, blk_id, inst_pos, syn, meta),
            Kind::Committed => self.emit_rq_committed(inst, blk_id, inst_pos, syn, meta),
        }
    }

    fn emit_rq_init(&mut self, inst: &Inst, syn: Synthetic) -> Result<(), Why> {
        let zero = self.s.m.i32(0);
        for offset in 0..SPARES {
            self.write_placed(inst, Reg::V(syn.spare + offset), zero, None);
        }
        Ok(())
    }

    fn emit_rq_opaque(
        &mut self,
        inst: &Inst,
        blk_id: usize,
        inst_pos: usize,
        syn: Synthetic,
        meta: &sites::Site,
    ) -> Result<(), Why> {
        let guard = self.guard(blk_id, inst_pos)?;
        let res = self.lower_opaque_traversal(inst, syn, meta, guard)?;
        for &(reg, meaning) in meta.outputs {
            let out_val =
                self.materialize_opaque_output(inst, reg, meaning, res.did_hit, res.ray_t)?;
            self.write_placed(inst, Reg::V(reg), out_val, guard);
        }
        Ok(())
    }

    fn materialize_opaque_output(
        &mut self,
        inst: &Inst,
        reg: u8,
        meaning: sites::Meaning,
        did_hit: V,
        ray_t: Option<V>,
    ) -> Result<V, Why> {
        let one = self.s.m.i32(1);
        let zero = self.s.m.i32(0);
        match meaning {
            sites::Meaning::Hit => Ok(self.s.m.select(self.cur, did_hit, one, zero)),
            sites::Meaning::Zero => Ok(zero),
            sites::Meaning::CommittedTOrEntry => {
                let entry_val = inst.read(Reg::V(reg)).ok_or("unread committed-t output")?;
                let entry_i32 = self.i32_of(entry_val)?;
                let t_f32 = ray_t.ok_or("committed-t requested without ray t")?;
                let t_i32 = self.as_int(t_f32);
                Ok(self.s.m.select(self.cur, did_hit, t_i32, entry_i32))
            }
            _ => Err("unsupported output kind for opaque ray query"),
        }
    }

    fn lower_opaque_traversal(
        &mut self,
        inst: &Inst,
        syn: Synthetic,
        meta: &sites::Site,
        guard: Option<V>,
    ) -> Result<SingleShotResult, Why> {
        let ray = self.load_ray_descriptor(inst, syn, meta)?;
        let i1_ty = self.s.t.i1;
        let i32_ty = self.s.t.i32;
        let f32_ty = self.s.t.f32;
        let void_ty = self.s.t.void;
        let const_false = self.s.m.bool(false);
        let const_zero_f = self.s.m.f32(0);

        let guard_frame = self.begin_guarded(guard);
        let entry_blk = self.cur;
        let is_valid = self.build_ray_validity(&ray);

        let trace_blk = self.s.m.new_block();
        let proceed_blk = self.s.m.new_block();
        let resolve_blk = self.s.m.new_block();
        let merge_blk = self.s.m.new_block();

        self.s
            .m
            .terminate(entry_blk, Term::CondBr(is_valid, trace_blk, merge_blk));

        let flags_val = self.s.m.i32(meta.flags | dxil_rq::FLAG_SKIP_PROCEDURAL);
        let rq_handle = self.s.op(
            trace_blk,
            "allocateRayQuery",
            Attr::NoUnwind,
            i32_ty,
            dxil_rq::ALLOCATE_RAY_QUERY,
            &[flags_val],
        );
        let mask_val = self.s.m.i32(meta.mask);
        let trace_args = ray.trace_args(rq_handle, flags_val, mask_val);
        self.s.op(
            trace_blk,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void_ty,
            dxil_rq::TRACE_RAY_INLINE,
            &trace_args,
        );
        self.s.m.terminate(trace_blk, Term::Br(proceed_blk));

        let has_more = self.s.op(
            proceed_blk,
            "rayQuery_Proceed.i1",
            Attr::NoUnwind,
            i1_ty,
            dxil_rq::PROCEED,
            &[rq_handle],
        );
        self.s.m.terminate(
            proceed_blk,
            Term::CondBr(has_more, proceed_blk, resolve_blk),
        );

        let status = self.s.op(
            resolve_blk,
            "rayQuery_StateScalar.i32",
            Attr::ReadOnly,
            i32_ty,
            dxil_rq::COMMITTED_STATUS,
            &[rq_handle],
        );
        let tri_hit_const = self.s.m.i32(dxil_rq::COMMITTED_TRIANGLE_HIT);
        let hit_flag = self.s.m.cmp(resolve_blk, pred::EQ, status, tri_hit_const);

        let committed_t = if meta.needs_t() {
            Some(self.s.op(
                resolve_blk,
                "rayQuery_StateScalar.f32",
                Attr::ReadOnly,
                f32_ty,
                dxil_rq::COMMITTED_RAY_T,
                &[rq_handle],
            ))
        } else {
            None
        };
        self.s.m.terminate(resolve_blk, Term::Br(merge_blk));

        self.cur = merge_blk;
        let hit_phi = self.s.m.phi(merge_blk, i1_ty);
        self.s.m.set_phi(
            hit_phi,
            vec![(hit_flag, resolve_blk), (const_false, entry_blk)],
        );

        let mut guarded_outs = vec![(hit_phi, const_false)];
        if let Some(t_val) = committed_t {
            let t_phi = self.s.m.phi(merge_blk, f32_ty);
            self.s
                .m
                .set_phi(t_phi, vec![(t_val, resolve_blk), (const_zero_f, entry_blk)]);
            guarded_outs.push((t_phi, const_zero_f));
        }

        let merged = self.end_guarded(guard_frame, &guarded_outs);
        Ok(SingleShotResult {
            did_hit: merged[0],
            ray_t: committed_t.map(|_| merged[1]),
        })
    }

    fn load_ray_descriptor(
        &mut self,
        inst: &Inst,
        syn: Synthetic,
        meta: &sites::Site,
    ) -> Result<RayDescriptor, Why> {
        let view_idx = sites::view_slot(syn.site).ok_or("ray-query site missing view slot")?;
        if view_idx >= u32::from(RTAS_VIEWS) {
            return Err("program exceeds available RTAS binding slots");
        }
        let (root_slot, table_dword) = self.resolve_tlas_table_slot(meta.view)?;
        self.host_word(
            native::RootType::Other(USER_RTAS + view_idx),
            root_slot,
            table_dword,
        );
        let tlas = self.s.rtas_handle(SLOT_RTAS + view_idx as u8);

        let mut raw = Vec::with_capacity(8);
        for &vreg in &meta.ray {
            let ssa = inst.read(Reg::V(vreg)).ok_or("ray input register unread")?;
            raw.push(self.i32_of(ssa)?);
        }
        let tmin_raw = match meta.tmin {
            sites::Tmin::Const(val) => self.s.m.i32(val.to_bits()),
            sites::Tmin::Reg { reg: v_tmin, .. } => {
                let ssa = inst.read(Reg::V(v_tmin)).ok_or("tmin register unread")?;
                self.i32_of(ssa)?
            }
        };
        raw.push(tmin_raw);

        let floats: Vec<V> = raw.iter().map(|&word| self.as_float(word)).collect();
        Ok(RayDescriptor {
            tlas,
            t_max: floats[0],
            origin: [floats[1], floats[2], floats[3]],
            direction: [floats[4], floats[5], floats[6]],
            t_min: floats[7],
            raw_dwords: [
                raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7], raw[0],
            ],
        })
    }

    /// Emits finite/ordered range check: `t_min <= t_max` and no NaN in origin/dir.
    fn build_ray_validity(&mut self, ray: &RayDescriptor) -> V {
        let target_blk = self.cur;
        let mut ok = self.s.m.cmp(target_blk, pred::OLE, ray.t_min, ray.t_max);
        for comp in ray.origin.into_iter().chain(ray.direction) {
            let not_nan = self.s.m.cmp(target_blk, pred::ORD, comp, comp);
            ok = self.s.m.bin(target_blk, Bin::And, ok, not_nan);
        }
        ok
    }

    fn resolve_tlas_table_slot(&mut self, load_offset: usize) -> Result<(u8, u32), Why> {
        let load_site = self
            .x
            .p
            .blocks
            .iter()
            .enumerate()
            .find_map(|(b_idx, block)| {
                block
                    .insts
                    .iter()
                    .position(|inst| inst.machine.offset == load_offset)
                    .map(|i_idx| (b_idx, i_idx))
            })
            .ok_or("TLAS descriptor load instruction missing")?;

        let addr = self
            .scalar
            .get(&load_site)
            .copied()
            .ok_or("TLAS descriptor load not tracked")?;
        let param = *self
            .x
            .native
            .layout
            .get(addr.param)
            .ok_or("TLAS root parameter out of range")?;
        if param.root != native::RootType::Table
            || addr.dynamic.is_some()
            || !addr.offset.is_multiple_of(32)
        {
            return Err("TLAS descriptor not at static 32-byte table offset");
        }
        Ok((param.slot, addr.offset / 4))
    }

    fn emit_rq_trace(
        &mut self,
        inst: &Inst,
        blk_id: usize,
        inst_pos: usize,
        syn: Synthetic,
        meta: &sites::Site,
    ) -> Result<(), Why> {
        let guard = self.guard(blk_id, inst_pos)?;
        let ray = self.load_ray_descriptor(inst, syn, meta)?;
        let cur_blk = self.cur;

        let flags_val = self.s.m.i32(meta.flags | dxil_rq::FLAG_SKIP_PROCEDURAL);
        let rq_handle = self.s.op(
            cur_blk,
            "allocateRayQuery",
            Attr::NoUnwind,
            self.s.t.i32,
            dxil_rq::ALLOCATE_RAY_QUERY,
            &[flags_val],
        );
        let valid = self.build_ray_validity(&ray);
        let active_lane = guard.map_or(valid, |g| self.s.m.bin(cur_blk, Bin::And, g, valid));

        let trace_blk = self.s.m.new_block();
        let after_blk = self.s.m.new_block();
        self.s
            .m
            .terminate(cur_blk, Term::CondBr(active_lane, trace_blk, after_blk));

        let mask_val = self.s.m.i32(meta.mask);
        let trace_args = ray.trace_args(rq_handle, flags_val, mask_val);
        self.s.op(
            trace_blk,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            self.s.t.void,
            dxil_rq::TRACE_RAY_INLINE,
            &trace_args,
        );
        if diag_counting_enabled() {
            self.bump_diag_counter(trace_blk, syn.site, DiagSlot::Traced);
        }
        self.s.m.terminate(trace_blk, Term::Br(after_blk));
        self.cur = after_blk;

        self.ray_queries.insert(
            syn.site,
            OpenQuery {
                rq_handle,
                active_lane,
                ray_dwords: ray.raw_dwords,
            },
        );
        Ok(())
    }

    fn lookup_open_query(&self, site_id: u32) -> Result<(V, V, [V; 8]), Why> {
        let open = self
            .ray_queries
            .get(&site_id)
            .ok_or("ray-query op encountered prior to Trace")?;
        Ok((open.rq_handle, open.active_lane, open.ray_dwords))
    }

    fn emit_rq_proceed(&mut self, inst: &Inst, syn: Synthetic) -> Result<(), Why> {
        let (rq_handle, active_lane, _) = self.lookup_open_query(syn.site)?;
        let i1_ty = self.s.t.i1;
        let i32_ty = self.s.t.i32;
        let entry_blk = self.cur;
        let step_blk = self.s.m.new_block();
        let merge_blk = self.s.m.new_block();

        self.s
            .m
            .terminate(entry_blk, Term::CondBr(active_lane, step_blk, merge_blk));

        let has_cand = self.s.op(
            step_blk,
            "rayQuery_Proceed.i1",
            Attr::NoUnwind,
            i1_ty,
            dxil_rq::PROCEED,
            &[rq_handle],
        );
        let const_false = self.s.m.bool(false);
        let mut phi_inputs = vec![(const_false, entry_blk), (has_cand, step_blk)];

        if diag_counting_enabled() {
            let count_blk = self.s.m.new_block();
            self.s
                .m
                .terminate(step_blk, Term::CondBr(has_cand, count_blk, merge_blk));
            self.bump_diag_counter(count_blk, syn.site, DiagSlot::CandidateSeen);
            self.s.m.terminate(count_blk, Term::Br(merge_blk));
            phi_inputs.push((has_cand, count_blk));
        } else {
            self.s.m.terminate(step_blk, Term::Br(merge_blk));
        }

        self.cur = merge_blk;
        let proceed_phi = self.s.m.phi(merge_blk, i1_ty);
        self.s.m.set_phi(proceed_phi, phi_inputs);
        let flag_i32 = self.s.m.cast(merge_blk, Cast::ZExt, proceed_phi, i32_ty);
        self.write_placed(inst, syn.proceed(), flag_i32, None);
        Ok(())
    }

    fn fetch_geometry_fields(
        &mut self,
        target_blk: usize,
        rq_handle: V,
        phase: QueryPhase,
    ) -> Vec<V> {
        let i32_ty = self.s.t.i32;
        let mut vals = Vec::with_capacity(dxil_rq::FIELD_OPS.len());
        for (slot_idx, &(cand_op, comm_op)) in dxil_rq::FIELD_OPS.iter().enumerate() {
            let opcode = match phase {
                QueryPhase::CandidateStep => cand_op,
                QueryPhase::CommittedStep => comm_op,
            };
            let mut word = self.s.op(
                target_blk,
                "rayQuery_StateScalar.i32",
                Attr::ReadOnly,
                i32_ty,
                opcode,
                &[rq_handle],
            );
            if slot_idx == dxil_rq::GEOMETRY_FIELD_SLOT {
                // Console ABI packs GeometryIndex starting at bit 8.
                let shift8 = self.s.m.i32(8);
                word = self.s.m.bin(target_blk, Bin::Shl, word, shift8);
            }
            vals.push(word);
        }
        vals
    }

    fn fetch_barycentrics(&mut self, target_blk: usize, rq_handle: V, phase: QueryPhase) -> [V; 2] {
        let f32_ty = self.s.t.f32;
        let opcode = match phase {
            QueryPhase::CandidateStep => dxil_rq::CANDIDATE_BARYCENTRICS,
            QueryPhase::CommittedStep => dxil_rq::COMMITTED_BARYCENTRICS,
        };
        let comp0 = self.s.m.i8(0);
        let comp1 = self.s.m.i8(1);
        let b_u = self.s.op(
            target_blk,
            "rayQuery_StateVector.f32",
            Attr::ReadOnly,
            f32_ty,
            opcode,
            &[rq_handle, comp0],
        );
        let b_v = self.s.op(
            target_blk,
            "rayQuery_StateVector.f32",
            Attr::ReadOnly,
            f32_ty,
            opcode,
            &[rq_handle, comp1],
        );
        [b_u, b_v]
    }

    fn encode_hit_kind(&mut self, target_blk: usize, front_face: V) -> V {
        let front = self.s.m.i32(dxil_rq::HIT_KIND_FRONT_FACE);
        let back = self.s.m.i32(dxil_rq::HIT_KIND_BACK_FACE);
        self.s.m.select(target_blk, front_face, front, back)
    }

    fn emit_rq_candidate(
        &mut self,
        inst: &Inst,
        blk_id: usize,
        inst_pos: usize,
        syn: Synthetic,
        meta: &sites::Site,
    ) -> Result<(), Why> {
        let body = meta.body.as_ref().ok_or("candidate op on opaque site")?;
        let (rq_handle, _, _) = self.lookup_open_query(syn.site)?;
        let guard = self.guard(blk_id, inst_pos)?;
        let guard_frame = self.begin_guarded(guard);
        let body_blk = self.cur;

        let zero = self.s.m.i32(0);
        let cand_t = self.s.op(
            body_blk,
            "rayQuery_StateScalar.f32",
            Attr::ReadOnly,
            self.s.t.f32,
            dxil_rq::CANDIDATE_TRIANGLE_T,
            &[rq_handle],
        );
        let cand_front = self.s.op(
            body_blk,
            "rayQuery_StateScalar.i1",
            Attr::ReadOnly,
            self.s.t.i1,
            dxil_rq::CANDIDATE_FRONT_FACE,
            &[rq_handle],
        );
        let cand_list = body.candidates;
        let want_bary = cand_list
            .iter()
            .any(|&(_, m)| matches!(m, sites::Meaning::BaryI | sites::Meaning::BaryJ));
        let bary = want_bary
            .then(|| self.fetch_barycentrics(body_blk, rq_handle, QueryPhase::CandidateStep));

        let mut dst_regs = Vec::new();
        let mut guarded_pairs = Vec::new();
        for &(vreg, meaning) in cand_list {
            let val = match meaning {
                sites::Meaning::T => self.as_int(cand_t),
                sites::Meaning::HitKind => self.encode_hit_kind(body_blk, cand_front),
                sites::Meaning::Hit | sites::Meaning::Instance => self.s.m.i32(1),
                sites::Meaning::BaryI | sites::Meaning::BaryJ => {
                    let [u, v] = bary.ok_or("candidate barycentrics unavailable")?;
                    self.as_int(if meaning == sites::Meaning::BaryI {
                        u
                    } else {
                        v
                    })
                }
                sites::Meaning::Zero => zero,
                sites::Meaning::CommittedTOrEntry => {
                    return Err("committed-only meaning in candidate op");
                }
            };
            dst_regs.push(Reg::V(vreg));
            guarded_pairs.push((val, zero));
        }

        let field_vals = self.fetch_geometry_fields(body_blk, rq_handle, QueryPhase::CandidateStep);
        for (reg, fval) in syn.candidate_fields().into_iter().zip(field_vals) {
            dst_regs.push(reg);
            guarded_pairs.push((fval, zero));
        }

        let merged = self.end_guarded(guard_frame, &guarded_pairs);
        for (reg, val) in dst_regs.into_iter().zip(merged) {
            self.write_placed(inst, reg, val, guard);
        }
        Ok(())
    }

    fn emit_rq_commit(
        &mut self,
        inst: &Inst,
        blk_id: usize,
        inst_pos: usize,
        syn: Synthetic,
        meta: &sites::Site,
    ) -> Result<(), Why> {
        let body = meta.body.as_ref().ok_or("commit op on opaque site")?;
        let (rq_handle, _, _) = self.lookup_open_query(syn.site)?;
        let guard = self.guard(blk_id, inst_pos)?;

        let decision_ssa = inst
            .read(Reg::V(body.decision))
            .ok_or("commit decision register unread")?;
        let decision_i32 = self.i32_of(decision_ssa)?;
        let cur_blk = self.cur;

        let (cmp_pred, target_val) = match body.commit {
            sites::Commit::Eq(val) => (pred::EQ, val),
            sites::Commit::Ne(val) => (pred::NE, val),
        };
        let target_v = self.s.m.i32(target_val);
        let mut do_commit = self.s.m.cmp(cur_blk, cmp_pred, decision_i32, target_v);
        if let Some(g) = guard {
            do_commit = self.s.m.bin(cur_blk, Bin::And, g, do_commit);
        }

        let commit_blk = self.s.m.new_block();
        let merge_blk = self.s.m.new_block();
        self.s
            .m
            .terminate(cur_blk, Term::CondBr(do_commit, commit_blk, merge_blk));
        self.s.op(
            commit_blk,
            "rayQuery_CommitNonOpaqueTriangleHit",
            Attr::NoUnwind,
            self.s.t.void,
            dxil_rq::COMMIT_NON_OPAQUE_TRIANGLE,
            &[rq_handle],
        );
        if diag_counting_enabled() {
            self.bump_diag_counter(commit_blk, syn.site, DiagSlot::CommitIssued);
        }
        self.s.m.terminate(commit_blk, Term::Br(merge_blk));
        self.cur = merge_blk;
        Ok(())
    }

    fn emit_rq_committed(
        &mut self,
        inst: &Inst,
        blk_id: usize,
        inst_pos: usize,
        syn: Synthetic,
        meta: &sites::Site,
    ) -> Result<(), Why> {
        let (rq_handle, active_lane, ray_dwords) = self.lookup_open_query(syn.site)?;
        let i1_ty = self.s.t.i1;
        let i32_ty = self.s.t.i32;
        let f32_ty = self.s.t.f32;
        let guard = self.guard(blk_id, inst_pos)?;

        let entry_blk = self.cur;
        let effective_run = guard.map_or(active_lane, |g| {
            self.s.m.bin(entry_blk, Bin::And, g, active_lane)
        });

        let guard_frame = self.begin_guarded(Some(effective_run));
        let query_blk = self.cur;

        let status = self.s.op(
            query_blk,
            "rayQuery_StateScalar.i32",
            Attr::ReadOnly,
            i32_ty,
            dxil_rq::COMMITTED_STATUS,
            &[rq_handle],
        );
        let one = self.s.m.i32(dxil_rq::COMMITTED_TRIANGLE_HIT);
        let hit_cond = self.s.m.cmp(query_blk, pred::EQ, status, one);
        let comm_t = self.s.op(
            query_blk,
            "rayQuery_StateScalar.f32",
            Attr::ReadOnly,
            f32_ty,
            dxil_rq::COMMITTED_RAY_T,
            &[rq_handle],
        );
        let comm_front = self.s.op(
            query_blk,
            "rayQuery_StateScalar.i1",
            Attr::ReadOnly,
            i1_ty,
            dxil_rq::COMMITTED_FRONT_FACE,
            &[rq_handle],
        );
        let want_bary = meta
            .outputs
            .iter()
            .any(|&(_, m)| matches!(m, sites::Meaning::BaryI | sites::Meaning::BaryJ));
        let bary = want_bary
            .then(|| self.fetch_barycentrics(query_blk, rq_handle, QueryPhase::CommittedStep));
        let raw_fields =
            self.fetch_geometry_fields(query_blk, rq_handle, QueryPhase::CommittedStep);
        let unshifted_geom = self.s.op(
            query_blk,
            "rayQuery_StateScalar.i32",
            Attr::ReadOnly,
            i32_ty,
            dxil_rq::COMMITTED_GEOMETRY_INDEX,
            &[rq_handle],
        );

        let const_false = self.s.m.bool(false);
        let zero = self.s.m.i32(0);
        let zero_f = self.s.m.f32(0);
        let mut pack = vec![
            (hit_cond, const_false),
            (comm_t, zero_f),
            (comm_front, const_false),
            (unshifted_geom, zero),
        ];
        if let Some([bu, bv]) = bary {
            pack.push((bu, zero_f));
            pack.push((bv, zero_f));
        }
        for fval in raw_fields {
            pack.push((fval, zero));
        }

        let merged = self.end_guarded(guard_frame, &pack);
        let join_blk = self.cur;
        let hit = merged[0];
        let t_bits = self.as_int(merged[1]);
        let front = merged[2];
        let geom_raw = merged[3];
        let bary_count = if want_bary { 2 } else { 0 };
        let bary_bits: Vec<V> = merged[4..4 + bary_count]
            .iter()
            .map(|&v| self.as_int(v))
            .collect();
        let masked_fields: Vec<V> = merged[4 + bary_count..]
            .iter()
            .map(|&v| self.s.m.select(join_blk, hit, v, zero))
            .collect();
        let hit_kind = self.encode_hit_kind(join_blk, front);

        let mut dst_regs = Vec::new();
        let mut dst_vals = Vec::new();
        for &(vreg, meaning) in meta.outputs {
            let val = match meaning {
                sites::Meaning::Hit | sites::Meaning::Instance => {
                    self.s.m.select(join_blk, hit, one, zero)
                }
                sites::Meaning::Zero => zero,
                sites::Meaning::CommittedTOrEntry => {
                    let prev = self.read_entry_vgpr(inst, vreg)?;
                    self.s.m.select(join_blk, hit, t_bits, prev)
                }
                sites::Meaning::HitKind => {
                    let prev = self.read_entry_vgpr(inst, vreg)?;
                    self.s.m.select(join_blk, hit, hit_kind, prev)
                }
                sites::Meaning::BaryI | sites::Meaning::BaryJ => {
                    let prev = self.read_entry_vgpr(inst, vreg)?;
                    let picked = bary_bits[usize::from(meaning == sites::Meaning::BaryJ)];
                    self.s.m.select(join_blk, hit, picked, prev)
                }
                sites::Meaning::T => return Err("candidate-only T meaning in committed op"),
            };
            dst_regs.push(Reg::V(vreg));
            dst_vals.push(val);
        }
        dst_regs.extend(syn.committed_fields());
        dst_vals.extend(masked_fields.iter().copied());

        if diag_counting_enabled() {
            let count_blk = self.s.m.new_block();
            let post_blk = self.s.m.new_block();
            self.s
                .m
                .terminate(join_blk, Term::CondBr(hit, count_blk, post_blk));
            self.bump_diag_counter(count_blk, syn.site, DiagSlot::CommittedHit);
            self.s.m.terminate(count_blk, Term::Br(post_blk));
            self.cur = post_blk;

            if syn.site < SAMPLE_SITES {
                let front_u32 = self.s.m.cast(post_blk, Cast::ZExt, front, i32_ty);
                let geom_out = self.s.m.select(post_blk, hit, geom_raw, zero);
                let tail_zero = self.s.m.i32(0);
                let sample: [V; 16] = [
                    ray_dwords[0],
                    ray_dwords[1],
                    ray_dwords[2],
                    ray_dwords[3],
                    ray_dwords[4],
                    ray_dwords[5],
                    ray_dwords[6],
                    ray_dwords[7],
                    t_bits,
                    masked_fields[2],
                    masked_fields[0],
                    geom_out,
                    masked_fields[4],
                    front_u32,
                    tail_zero,
                    tail_zero,
                ];
                self.emit_hit_sample(syn.site, hit, &sample);
            }
        }

        for (reg, val) in dst_regs.into_iter().zip(dst_vals) {
            self.write_placed(inst, reg, val, guard);
        }
        Ok(())
    }

    fn read_entry_vgpr(&mut self, inst: &Inst, vreg: u8) -> Result<V, Why> {
        let ssa = inst
            .read(Reg::V(vreg))
            .ok_or("committed output entry register unread")?;
        self.i32_of(ssa)
    }

    fn bump_diag_counter(&mut self, target_blk: usize, site_id: u32, slot: DiagSlot) {
        let i32_ty = self.s.t.i32;
        let uav = self.s.root_uav_handle(SLOT_RT_COUNTS);
        let add_op = self.s.m.i32(0);
        let byte_off = self.s.m.i32((site_id * 4 + slot as u32) * 4);
        let undef = self.s.m.undef(i32_ty);
        let inc = self.s.m.i32(1);
        self.s.op(
            target_blk,
            "atomicBinOp.i32",
            Attr::NoUnwind,
            i32_ty,
            dxil_rq::ATOMIC_BIN_OP,
            &[uav, add_op, byte_off, undef, undef, inc],
        );
    }

    fn emit_hit_sample(&mut self, site_id: u32, hit: V, record: &[V; 16]) {
        let i32_ty = self.s.t.i32;
        let void_ty = self.s.t.void;
        let entry_blk = self.cur;
        let base_dword = SAMPLES_AT + site_id * SITE_SAMPLES;

        let alloc_blk = self.s.m.new_block();
        let write_blk = self.s.m.new_block();
        let exit_blk = self.s.m.new_block();

        self.s
            .m
            .terminate(entry_blk, Term::CondBr(hit, alloc_blk, exit_blk));

        let uav = self.s.root_uav_handle(SLOT_RT_COUNTS);
        let undef = self.s.m.undef(i32_ty);
        let op_add = self.s.m.i32(0);
        let one = self.s.m.i32(1);
        let four = self.s.m.i32(4);
        let counter_byte = self.s.m.i32(base_dword * 4);
        let sample_idx = self.s.op(
            alloc_blk,
            "atomicBinOp.i32",
            Attr::NoUnwind,
            i32_ty,
            dxil_rq::ATOMIC_BIN_OP,
            &[uav, op_add, counter_byte, undef, undef, one],
        );
        let cap = self.s.m.i32(SAMPLES_KEPT);
        let in_bounds = self.s.m.cmp(alloc_blk, pred::IULT, sample_idx, cap);
        self.s
            .m
            .terminate(alloc_blk, Term::CondBr(in_bounds, write_blk, exit_blk));

        let rec_stride = self.s.m.i32(SAMPLE_DWORDS);
        let data_start = self.s.m.i32(base_dword + 1);
        let slot_off = self.s.m.bin(write_blk, Bin::Mul, sample_idx, rec_stride);
        let dword_pos = self.s.m.bin(write_blk, Bin::Add, data_start, slot_off);
        let base_byte = self.s.m.bin(write_blk, Bin::Mul, dword_pos, four);
        let write_mask = self.s.m.i8(0xF);
        let align4 = self.s.m.i32(4);

        for (chunk_idx, quad) in record.chunks_exact(4).enumerate() {
            let chunk_byte = self.s.m.i32(16 * chunk_idx as u32);
            let dst_byte = self.s.m.bin(write_blk, Bin::Add, base_byte, chunk_byte);
            let store_args = [
                uav, dst_byte, undef, quad[0], quad[1], quad[2], quad[3], write_mask, align4,
            ];
            self.s.op(
                write_blk,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void_ty,
                dxil_rq::RAW_BUFFER_STORE,
                &store_args,
            );
        }

        self.s.m.terminate(write_blk, Term::Br(exit_blk));
        self.cur = exit_blk;
    }
}
