//! Inline DXR 1.1 ray-query emission for synthetic traversal ops produced by
//! [`super::super::sites`].
//!
//! Single-shot opaque queries (`Kind::Query`) allocate a `RayQuery`, validate
//! ray inputs, run `TraceRayInline` + a tight `Proceed` loop, and extract the
//! committed triangle hit state. Candidate-body sites (`Trace` -> `Proceed` ->
//! `Candidate` -> `Commit` -> `Committed`) split the traversal across the
//! shader's own loop CFG so non-opaque alpha-test bodies run natively, with
//! optional diagnostics telemetry counters and hit-sample capture.

use super::super::shader::Shader;
use super::super::sites::{
    self, Kind, RTAS_VIEWS, SAMPLE_DWORDS, SAMPLE_SITES, SAMPLES_AT, SAMPLES_KEPT, SITE_SAMPLES,
    SLOT_RT_COUNTS, SLOT_RTAS, Synthetic, USER_RTAS,
};
use super::{Attr, Bin, Cast, Inst, Lower};
use super::{Reg, Term, V, Why, pred};
use crate::emit::b2_chain;
use crate::native;

/// DXIL RayQuery intrinsic opcodes and architectural constants (SM 6.5/6.6).
mod dxil_rq {
    pub const ALLOCATE_RAY_QUERY: u32 = 178;
    pub const TRACE_RAY_INLINE: u32 = 179;
    pub const PROCEED: u32 = 180;
    pub const ABORT: u32 = 181;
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
fn diag_counting_enabled(active: Option<&sites::ActiveSites>) -> bool {
    sites::counted() && active.is_none_or(|rs| rs.is_cataloged)
}

/// Result values emitted by an opaque/body-less single-shot `Kind::Query`.
struct SingleShotResult {
    did_hit: V,
    ray_t: Option<V>,
    front: Option<V>,
    bary: Option<[V; 2]>,
    raw_fields: Vec<V>,
    pos_words: Option<Vec<V>>,
    pass_count: V,
    cap_flag: V,
}

/// Resolved TLAS source for a ray-query trace site.
enum RayTlas {
    /// Static root SRV TLAS (`t<SLOT_RTAS + idx>, space1`).
    Root(V),
    /// Dynamic descriptor-heap TLAS (`ResourceDescriptorHeap[NonUniformResourceIndex(slot)]`),
    /// guarded by `valid = (slot != 0) && (slot < limit) && ((t253[slot] & SHIFT_STRUCTURE) != 0)`.
    Heap { slot: V, valid: V },
}

/// Decoded TLAS handle and ray inputs read at the trace entry site.
struct RayDescriptor {
    tlas: RayTlas,
    origin: [V; 3],
    direction: [V; 3],
    t_min: V,
    t_max: V,
    /// Raw i32 bit patterns ordered as `[ox, oy, oz, dx, dy, dz, tmin, tmax]`.
    raw_dwords: [V; 8],
}

impl RayDescriptor {
    fn trace_args(&self, rq_handle: V, tlas_handle: V, flags: V, inst_mask: V) -> [V; 12] {
        [
            rq_handle,
            tlas_handle,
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

/// Committed-hit values merged in `join_hit_blk` behind `status == COMMITTED_TRIANGLE_HIT`.
struct CommittedQueryValues {
    join_hit_blk: usize,
    hit_cond: V,
    comm_t: V,
    comm_front: V,
    unshifted_geom: V,
    bary: Option<[V; 2]>,
    raw_fields: Vec<V>,
}

fn emit_geometry_fields(
    s: &mut Shader,
    target_blk: usize,
    rq_handle: V,
    phase: QueryPhase,
) -> Vec<V> {
    let i32_ty = s.t.i32;
    let mut vals = Vec::with_capacity(dxil_rq::FIELD_OPS.len());
    for (slot_idx, &(cand_op, comm_op)) in dxil_rq::FIELD_OPS.iter().enumerate() {
        let opcode = match phase {
            QueryPhase::CandidateStep => cand_op,
            QueryPhase::CommittedStep => comm_op,
        };
        let mut word = s.op(
            target_blk,
            "rayQuery_StateScalar.i32",
            Attr::ReadOnly,
            i32_ty,
            opcode,
            &[rq_handle],
        );
        if slot_idx == dxil_rq::GEOMETRY_FIELD_SLOT {
            // Console ABI packs GeometryIndex starting at bit 8.
            let shift8 = s.m.i32(8);
            word = s.m.bin(target_blk, Bin::Shl, word, shift8);
        }
        vals.push(word);
    }
    vals
}

fn emit_barycentrics(s: &mut Shader, target_blk: usize, rq_handle: V, phase: QueryPhase) -> [V; 2] {
    let f32_ty = s.t.f32;
    let opcode = match phase {
        QueryPhase::CandidateStep => dxil_rq::CANDIDATE_BARYCENTRICS,
        QueryPhase::CommittedStep => dxil_rq::COMMITTED_BARYCENTRICS,
    };
    let comp0 = s.m.i8(0);
    let comp1 = s.m.i8(1);
    let b_u = s.op(
        target_blk,
        "rayQuery_StateVector.f32",
        Attr::ReadOnly,
        f32_ty,
        opcode,
        &[rq_handle, comp0],
    );
    let b_v = s.op(
        target_blk,
        "rayQuery_StateVector.f32",
        Attr::ReadOnly,
        f32_ty,
        opcode,
        &[rq_handle, comp1],
    );
    [b_u, b_v]
}

/// Emits the DXR 1.1 / AMD RDNA 4 spec-compliant committed-hit query sequence starting in
/// `query_blk`: `COMMITTED_STATUS` and `COMMITTED_RAY_T` execute in `query_blk`, while all
/// committed triangle-hit getters execute strictly inside `hit_blk` behind
/// `status == COMMITTED_TRIANGLE_HIT` and merge with zero/false defaults in `join_hit_blk`.
fn emit_committed_query_guarded(
    s: &mut Shader,
    query_blk: usize,
    rq_handle: V,
    want_bary: bool,
) -> CommittedQueryValues {
    let i1_ty = s.t.i1;
    let i32_ty = s.t.i32;
    let f32_ty = s.t.f32;

    let status = s.op(
        query_blk,
        "rayQuery_StateScalar.i32",
        Attr::ReadOnly,
        i32_ty,
        dxil_rq::COMMITTED_STATUS,
        &[rq_handle],
    );
    let one = s.m.i32(dxil_rq::COMMITTED_TRIANGLE_HIT);
    let hit_cond = s.m.cmp(query_blk, pred::EQ, status, one);
    // DXR 1.1 spec defines `CommittedRayT` on miss (`TMax`).
    let comm_t = s.op(
        query_blk,
        "rayQuery_StateScalar.f32",
        Attr::ReadOnly,
        f32_ty,
        dxil_rq::COMMITTED_RAY_T,
        &[rq_handle],
    );

    let hit_blk = s.m.new_block();
    let join_hit_blk = s.m.new_block();
    s.m.terminate(query_blk, Term::CondBr(hit_cond, hit_blk, join_hit_blk));

    let comm_front_hit = s.op(
        hit_blk,
        "rayQuery_StateScalar.i1",
        Attr::ReadOnly,
        i1_ty,
        dxil_rq::COMMITTED_FRONT_FACE,
        &[rq_handle],
    );
    let bary_hit =
        want_bary.then(|| emit_barycentrics(s, hit_blk, rq_handle, QueryPhase::CommittedStep));
    let raw_fields_hit = emit_geometry_fields(s, hit_blk, rq_handle, QueryPhase::CommittedStep);
    let unshifted_geom_hit = s.op(
        hit_blk,
        "rayQuery_StateScalar.i32",
        Attr::ReadOnly,
        i32_ty,
        dxil_rq::COMMITTED_GEOMETRY_INDEX,
        &[rq_handle],
    );
    s.m.terminate(hit_blk, Term::Br(join_hit_blk));

    let const_false = s.m.bool(false);
    let zero = s.m.i32(0);
    let zero_f = s.m.f32(0);

    let comm_front = s.m.phi(join_hit_blk, i1_ty);
    s.m.set_phi(
        comm_front,
        vec![(comm_front_hit, hit_blk), (const_false, query_blk)],
    );
    let unshifted_geom = s.m.phi(join_hit_blk, i32_ty);
    s.m.set_phi(
        unshifted_geom,
        vec![(unshifted_geom_hit, hit_blk), (zero, query_blk)],
    );
    let bary = bary_hit.map(|[bu_hit, bv_hit]| {
        let bu = s.m.phi(join_hit_blk, f32_ty);
        s.m.set_phi(bu, vec![(bu_hit, hit_blk), (zero_f, query_blk)]);
        let bv = s.m.phi(join_hit_blk, f32_ty);
        s.m.set_phi(bv, vec![(bv_hit, hit_blk), (zero_f, query_blk)]);
        [bu, bv]
    });
    let raw_fields: Vec<V> = raw_fields_hit
        .into_iter()
        .map(|fval_hit| {
            let phi = s.m.phi(join_hit_blk, i32_ty);
            s.m.set_phi(phi, vec![(fval_hit, hit_blk), (zero, query_blk)]);
            phi
        })
        .collect();

    CommittedQueryValues {
        join_hit_blk,
        hit_cond,
        comm_t,
        comm_front,
        unshifted_geom,
        bary,
        raw_fields,
    }
}

/// Live state for a split candidate-loop ray query tracked across synthetic ops.
pub(in crate::emit::lower) struct OpenQuery {
    rq_handle: V,
    active_lane: V,
    ray_dwords: [V; 8],
    /// Per-lane `Proceed()` result from the dominating loop header (`emit_rq_proceed`).
    last_proceed: Option<V>,
    /// Optional pass-cap limit resolved at `Trace` (which dominates `Proceed`).
    cap_limit: Option<V>,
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
        let meta = self
            .x
            .p
            .ray_sites
            .as_deref()
            .and_then(|rs| rs.site(syn.site))
            .or_else(|| sites::site(syn.site))
            .ok_or("ray-query site missing from table")?;
        match syn.kind {
            Kind::Init => self.emit_rq_init(inst, syn),
            Kind::PosInit => self.emit_rq_pos_init(inst, syn),
            Kind::Query => self.emit_rq_opaque(inst, blk_id, inst_pos, syn, meta),
            Kind::Trace => self.emit_rq_trace(inst, blk_id, inst_pos, syn, meta),
            Kind::Proceed => self.emit_rq_proceed(inst, syn, meta),
            Kind::Candidate => self.emit_rq_candidate(inst, blk_id, inst_pos, syn, meta),
            Kind::Commit => self.emit_rq_commit(inst, blk_id, inst_pos, syn, meta),
            Kind::Committed => self.emit_rq_committed(inst, blk_id, inst_pos, syn, meta),
        }
    }

    fn resolve_val_src(&mut self, inst: &Inst, src: sites::ValSrc) -> Result<V, Why> {
        match src {
            sites::ValSrc::Const(k) => Ok(self.s.m.i32(k)),
            sites::ValSrc::Vgpr(v) => {
                let ssa = inst
                    .read(Reg::V(v))
                    .ok_or("dynamic ray-query VGPR operand unread")?;
                self.i32_of(ssa)
            }
            sites::ValSrc::Sgpr(s) => {
                let ssa = inst
                    .read(Reg::S(s))
                    .ok_or("dynamic ray-query SGPR operand unread")?;
                self.i32_of(ssa)
            }
        }
    }

    fn resolve_flags(&mut self, inst: &Inst, flags: sites::FlagsSpec) -> Result<(V, V), Why> {
        let alloc_flags = self
            .s
            .m
            .i32(flags.static_flags | dxil_rq::FLAG_SKIP_PROCEDURAL);
        let trace_flags = match flags.dynamic {
            Some(src) => self.resolve_val_src(inst, src)?,
            None => alloc_flags,
        };
        Ok((alloc_flags, trace_flags))
    }

    fn emit_rq_init(&mut self, inst: &Inst, syn: Synthetic) -> Result<(), Why> {
        let zero = self.s.m.i32(0);
        for reg in syn.init_regs() {
            self.write_placed(inst, reg, zero, None);
        }
        Ok(())
    }

    fn emit_rq_pos_init(&mut self, inst: &Inst, syn: Synthetic) -> Result<(), Why> {
        let zero = self.s.m.i32(0);
        for reg in Synthetic::pos_regs(syn.spare) {
            self.write_placed(inst, reg, zero, None);
        }
        Ok(())
    }

    fn site_view_slot(&self, site_ord: u32) -> Result<u32, Why> {
        let view_idx = self
            .x
            .p
            .ray_sites
            .as_deref()
            .and_then(|rs| rs.view_slot(site_ord))
            .or_else(|| sites::view_slot(site_ord))
            .ok_or("ray-query site missing view slot")?;
        if view_idx >= u32::from(RTAS_VIEWS) {
            return Err("program exceeds available RTAS binding slots");
        }
        Ok(view_idx)
    }

    fn write_pos_bank(
        &mut self,
        inst: &Inst,
        join_blk: usize,
        p_base: u8,
        hit: V,
        words: &[V],
    ) -> Result<(), Why> {
        if words.len() != sites::POS_REGS as usize {
            return Err("invalid position word count");
        }
        for (idx, &new_w) in words.iter().enumerate() {
            let reg = Reg::V(p_base + idx as u8);
            let old_w = self.i32_of(inst.read(reg).ok_or("missing position bank state")?)?;
            let chosen = self.s.m.select(join_blk, hit, new_w, old_w);
            self.write_placed(inst, reg, chosen, None);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_chain_result(
        &mut self,
        inst: &Inst,
        syn: Synthetic,
        meta: &sites::Site,
        guard: Option<V>,
        hit: V,
        cap: V,
        result: b2_chain::Hit<V>,
    ) -> Result<(), Why> {
        // These are true SSA operands, including fields for which this site
        // has no consumer. Missing state must fail closed, never become zero.
        let mut old = Vec::new();
        for reg in syn.state() {
            old.push(self.i32_of(inst.read(reg).ok_or("missing chain state")?)?);
        }
        let prior = b2_chain::Snapshot(old.try_into().map_err(|_| "invalid chain state")?);
        let active = self.x.p.ray_sites.as_deref().ok_or("missing chain sites")?;
        let zero = self.s.m.i32(0);
        let one = self.s.m.i32(dxil_rq::COMMITTED_TRIANGLE_HIT);
        let local = b2_chain::Local {
            status: self.s.m.select(self.cur, hit, one, zero),
            count: result.count,
            intermediate: b2_chain::intermediate(&active.sites, meta),
        };
        let sticky_cap = self.s.m.bin(self.cur, Bin::Or, prior.cap(), cap);
        let next = prior.update(result, one, sticky_cap, |when, new, old| {
            let condition = match when {
                b2_chain::WriteWhen::Hit => Some(hit),
                b2_chain::WriteWhen::Active => guard,
            };
            condition.map_or(new, |g| self.s.m.select(self.cur, g, new, old))
        });
        let valid = self.s.m.cmp(self.cur, pred::NE, next.valid(), zero);
        for &(v, role) in &meta.outputs {
            let entry = if role.keeps_entry_on_miss() {
                self.read_entry_vgpr(inst, v)?
            } else {
                zero
            };
            let val = next
                .output(role, local, entry, |saved, fallback| {
                    self.s.m.select(self.cur, valid, saved, fallback)
                })
                .ok_or("invalid chain output role")?;
            self.write_placed(inst, Reg::V(v), val, guard);
        }
        // The state already selects its prior value for every inactive lane.
        for (reg, val) in syn.state().zip(next.0) {
            self.write_placed(inst, reg, val, None);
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
        let zero = self.s.m.i32(0);
        let one = self.s.m.i32(dxil_rq::COMMITTED_TRIANGLE_HIT);
        let cur_blk = self.cur;
        let hit_kind = res.front.map(|f| self.encode_hit_kind(cur_blk, f));
        if let Some(p_base) = meta.pos_bank {
            let words = res.pos_words.as_deref().ok_or("missing position words")?;
            self.write_pos_bank(inst, cur_blk, p_base, res.did_hit, words)?;
        }
        if syn.chained() {
            let result = b2_chain::Hit {
                fields: res
                    .raw_fields
                    .try_into()
                    .map_err(|_| "missing chain fields")?,
                t: self.as_int(res.ray_t.ok_or("missing chain t")?),
                kind: hit_kind.ok_or("missing chain hit kind")?,
                bary: res
                    .bary
                    .ok_or("missing chain barycentrics")?
                    .map(|b| self.as_int(b)),
                count: res.pass_count,
            };
            return self.write_chain_result(
                inst,
                syn,
                meta,
                guard,
                res.did_hit,
                res.cap_flag,
                result,
            );
        }
        for &(reg, meaning) in &meta.outputs {
            let out_val = match meaning {
                sites::Meaning::Hit | sites::Meaning::Instance => {
                    self.s.m.select(cur_blk, res.did_hit, one, zero)
                }
                sites::Meaning::Zero => zero,
                sites::Meaning::Count => res.pass_count,
                sites::Meaning::CapFlag => res.cap_flag,
                sites::Meaning::CommittedTOrEntry => {
                    let prev = self.read_entry_vgpr(inst, reg)?;
                    let t_f32 = res.ray_t.ok_or("committed-t requested without ray t")?;
                    let t_i32 = self.as_int(t_f32);
                    self.s.m.select(cur_blk, res.did_hit, t_i32, prev)
                }
                sites::Meaning::HitKind => {
                    let prev = self.read_entry_vgpr(inst, reg)?;
                    let hk = hit_kind.ok_or("hit-kind requested without front-face")?;
                    self.s.m.select(cur_blk, res.did_hit, hk, prev)
                }
                sites::Meaning::BaryI | sites::Meaning::BaryJ => {
                    let prev = self.read_entry_vgpr(inst, reg)?;
                    let [bu, bv] = res.bary.ok_or("barycentrics requested without query")?;
                    let picked = self.as_int(if meaning == sites::Meaning::BaryJ {
                        bv
                    } else {
                        bu
                    });
                    self.s.m.select(cur_blk, res.did_hit, picked, prev)
                }
                sites::Meaning::T | sites::Meaning::Const(_) | sites::Meaning::CommittedHitKind => {
                    return Err("unsupported output kind for opaque ray query");
                }
            };
            self.write_placed(inst, Reg::V(reg), out_val, guard);
        }
        if !meta.loads.is_empty() {
            for (reg, fval) in syn.committed_fields().into_iter().zip(res.raw_fields) {
                let masked = self.s.m.select(self.cur, res.did_hit, fval, zero);
                self.write_placed(inst, reg, masked, guard);
            }
        }
        Ok(())
    }

    fn lower_opaque_traversal(
        &mut self,
        inst: &Inst,
        syn: Synthetic,
        meta: &sites::Site,
        guard: Option<V>,
    ) -> Result<SingleShotResult, Why> {
        let ray = self.load_ray_descriptor(inst, syn, meta)?;
        let (alloc_flags, trace_flags) = self.resolve_flags(inst, meta.flags)?;
        let mask_val = self.resolve_val_src(inst, meta.mask)?;
        let cap_limit = match meta.pass_cap {
            Some(cap) => Some(self.resolve_val_src(inst, cap.limit)?),
            None => None,
        };
        let rich = syn.chained() || meta.needs_rich_committed();
        let want_bary = syn.chained()
            || meta
                .outputs
                .iter()
                .any(|&(_, m)| matches!(m, sites::Meaning::BaryI | sites::Meaning::BaryJ));
        let want_t = rich || meta.needs_t();

        let i1_ty = self.s.t.i1;
        let i32_ty = self.s.t.i32;
        let f32_ty = self.s.t.f32;
        let void_ty = self.s.t.void;
        let const_false = self.s.m.bool(false);
        let const_zero = self.s.m.i32(0);
        let const_all_ones = self.s.m.i32(u32::MAX);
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

        let rq_handle = self.s.op(
            trace_blk,
            "allocateRayQuery",
            Attr::NoUnwind,
            i32_ty,
            dxil_rq::ALLOCATE_RAY_QUERY,
            &[alloc_flags],
        );
        let tlas_handle = match ray.tlas {
            RayTlas::Root(h) => h,
            RayTlas::Heap { slot, .. } => self.s.heap_rtas_handle(trace_blk, slot, true),
        };
        let trace_args = ray.trace_args(rq_handle, tlas_handle, trace_flags, mask_val);
        self.s.op(
            trace_blk,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void_ty,
            dxil_rq::TRACE_RAY_INLINE,
            &trace_args,
        );
        self.s.m.terminate(trace_blk, Term::Br(proceed_blk));

        let (res_count, res_cap) = if meta.commit_all_candidates {
            if let Some(limit_v) = cap_limit {
                let count_phi = self.s.m.phi(proceed_blk, i32_ty);
                let has_more = self.s.op(
                    proceed_blk,
                    "rayQuery_Proceed.i1",
                    Attr::NoUnwind,
                    i1_ty,
                    dxil_rq::PROCEED,
                    &[rq_handle],
                );
                let cand_blk = self.s.m.new_block();
                let abort_blk = self.s.m.new_block();
                let commit_blk = self.s.m.new_block();
                self.s
                    .m
                    .terminate(proceed_blk, Term::CondBr(has_more, cand_blk, resolve_blk));

                let one = self.s.m.i32(1);
                let next_count = self.s.m.bin(cand_blk, Bin::Add, count_phi, one);
                let capped = self.s.m.cmp(cand_blk, pred::IUGE, next_count, limit_v);
                self.s
                    .m
                    .terminate(cand_blk, Term::CondBr(capped, abort_blk, commit_blk));

                self.s.op(
                    abort_blk,
                    "rayQuery_Abort",
                    Attr::NoUnwind,
                    void_ty,
                    dxil_rq::ABORT,
                    &[rq_handle],
                );
                self.s.m.terminate(abort_blk, Term::Br(resolve_blk));

                self.s.op(
                    commit_blk,
                    "rayQuery_CommitNonOpaqueTriangleHit",
                    Attr::NoUnwind,
                    void_ty,
                    dxil_rq::COMMIT_NON_OPAQUE_TRIANGLE,
                    &[rq_handle],
                );
                self.s.m.terminate(commit_blk, Term::Br(proceed_blk));

                self.s.m.set_phi(
                    count_phi,
                    vec![(const_zero, trace_blk), (next_count, commit_blk)],
                );
                let out_cnt = self.s.m.phi(resolve_blk, i32_ty);
                self.s.m.set_phi(
                    out_cnt,
                    vec![(count_phi, proceed_blk), (next_count, abort_blk)],
                );
                let out_cap = self.s.m.phi(resolve_blk, i32_ty);
                self.s.m.set_phi(
                    out_cap,
                    vec![(const_zero, proceed_blk), (const_all_ones, abort_blk)],
                );
                (out_cnt, out_cap)
            } else {
                let has_more = self.s.op(
                    proceed_blk,
                    "rayQuery_Proceed.i1",
                    Attr::NoUnwind,
                    i1_ty,
                    dxil_rq::PROCEED,
                    &[rq_handle],
                );
                let commit_blk = self.s.m.new_block();
                self.s
                    .m
                    .terminate(proceed_blk, Term::CondBr(has_more, commit_blk, resolve_blk));
                self.s.op(
                    commit_blk,
                    "rayQuery_CommitNonOpaqueTriangleHit",
                    Attr::NoUnwind,
                    void_ty,
                    dxil_rq::COMMIT_NON_OPAQUE_TRIANGLE,
                    &[rq_handle],
                );
                self.s.m.terminate(commit_blk, Term::Br(proceed_blk));
                (const_zero, const_zero)
            }
        } else {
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
            (const_zero, const_zero)
        };

        let (resolve_done_blk, hit_flag, committed_t, comm_front, comm_bary, comm_fields) = if rich
        {
            let q = emit_committed_query_guarded(&mut self.s, resolve_blk, rq_handle, want_bary);
            (
                q.join_hit_blk,
                q.hit_cond,
                Some(q.comm_t),
                Some(q.comm_front),
                q.bary,
                q.raw_fields,
            )
        } else {
            let status = self.s.op(
                resolve_blk,
                "rayQuery_StateScalar.i32",
                Attr::ReadOnly,
                i32_ty,
                dxil_rq::COMMITTED_STATUS,
                &[rq_handle],
            );
            let tri_hit_const = self.s.m.i32(dxil_rq::COMMITTED_TRIANGLE_HIT);
            let hit_cond = self.s.m.cmp(resolve_blk, pred::EQ, status, tri_hit_const);
            let t_opt = want_t.then(|| {
                self.s.op(
                    resolve_blk,
                    "rayQuery_StateScalar.f32",
                    Attr::ReadOnly,
                    f32_ty,
                    dxil_rq::COMMITTED_RAY_T,
                    &[rq_handle],
                )
            });
            (resolve_blk, hit_cond, t_opt, None, None, Vec::new())
        };
        let (resolve_done_blk, pos_words) = if meta.pos_bank.is_some() {
            let view_idx = self.site_view_slot(syn.site)?;
            let pos = crate::emit::positions_gadget::emit_triangle_positions(
                &mut self.s,
                resolve_done_blk,
                rq_handle,
                view_idx,
            )?;
            let valid_i32 = self.s.m.cast(pos.join, Cast::ZExt, pos.valid, i32_ty);
            let mut words = Vec::with_capacity(sites::POS_REGS as usize);
            words.push(valid_i32);
            for v in pos.vertices {
                words.extend(v);
            }
            for row in pos.object_to_world {
                words.extend(row);
            }
            (pos.join, Some(words))
        } else {
            (resolve_done_blk, None)
        };
        self.s.m.terminate(resolve_done_blk, Term::Br(merge_blk));

        self.cur = merge_blk;
        let hit_phi = self.s.m.phi(merge_blk, i1_ty);
        self.s.m.set_phi(
            hit_phi,
            vec![(hit_flag, resolve_done_blk), (const_false, entry_blk)],
        );
        let cnt_phi = self.s.m.phi(merge_blk, i32_ty);
        self.s.m.set_phi(
            cnt_phi,
            vec![(res_count, resolve_done_blk), (const_zero, entry_blk)],
        );
        let cap_phi = self.s.m.phi(merge_blk, i32_ty);
        self.s.m.set_phi(
            cap_phi,
            vec![(res_cap, resolve_done_blk), (const_zero, entry_blk)],
        );

        let mut guarded_outs = vec![
            (hit_phi, const_false),
            (cnt_phi, const_zero),
            (cap_phi, const_zero),
        ];
        if let Some(t_val) = committed_t {
            let t_phi = self.s.m.phi(merge_blk, f32_ty);
            self.s.m.set_phi(
                t_phi,
                vec![(t_val, resolve_done_blk), (const_zero_f, entry_blk)],
            );
            guarded_outs.push((t_phi, const_zero_f));
        }
        if let Some(front_val) = comm_front {
            let f_phi = self.s.m.phi(merge_blk, i1_ty);
            self.s.m.set_phi(
                f_phi,
                vec![(front_val, resolve_done_blk), (const_false, entry_blk)],
            );
            guarded_outs.push((f_phi, const_false));
        }
        if let Some([bu_val, bv_val]) = comm_bary {
            let bu_phi = self.s.m.phi(merge_blk, f32_ty);
            self.s.m.set_phi(
                bu_phi,
                vec![(bu_val, resolve_done_blk), (const_zero_f, entry_blk)],
            );
            let bv_phi = self.s.m.phi(merge_blk, f32_ty);
            self.s.m.set_phi(
                bv_phi,
                vec![(bv_val, resolve_done_blk), (const_zero_f, entry_blk)],
            );
            guarded_outs.push((bu_phi, const_zero_f));
            guarded_outs.push((bv_phi, const_zero_f));
        }
        let n_fields = comm_fields.len();
        for fval in comm_fields {
            let phi = self.s.m.phi(merge_blk, i32_ty);
            self.s
                .m
                .set_phi(phi, vec![(fval, resolve_done_blk), (const_zero, entry_blk)]);
            guarded_outs.push((phi, const_zero));
        }
        let n_pos = pos_words.as_ref().map_or(0, Vec::len);
        if let Some(words) = pos_words {
            for w in words {
                let phi = self.s.m.phi(merge_blk, i32_ty);
                self.s
                    .m
                    .set_phi(phi, vec![(w, resolve_done_blk), (const_zero, entry_blk)]);
                guarded_outs.push((phi, const_zero));
            }
        }

        let merged = self.end_guarded(guard_frame, &guarded_outs);
        let mut cursor = 0usize;
        let did_hit = merged[cursor];
        cursor += 1;
        let pass_count = merged[cursor];
        cursor += 1;
        let cap_flag = merged[cursor];
        cursor += 1;
        let ray_t = committed_t.map(|_| {
            let v = merged[cursor];
            cursor += 1;
            v
        });
        let front = comm_front.map(|_| {
            let v = merged[cursor];
            cursor += 1;
            v
        });
        let bary = comm_bary.map(|_| {
            let bu = merged[cursor];
            let bv = merged[cursor + 1];
            cursor += 2;
            [bu, bv]
        });
        let raw_fields = merged[cursor..cursor + n_fields].to_vec();
        cursor += n_fields;
        let pos_words = (n_pos > 0).then(|| merged[cursor..cursor + n_pos].to_vec());
        Ok(SingleShotResult {
            did_hit,
            ray_t,
            front,
            bary,
            raw_fields,
            pos_words,
            pass_count,
            cap_flag,
        })
    }

    fn load_ray_descriptor(
        &mut self,
        inst: &Inst,
        syn: Synthetic,
        meta: &sites::Site,
    ) -> Result<RayDescriptor, Why> {
        let tlas = if meta.heap_tlas {
            let (slot, valid) = self.resolve_heap_tlas_slot(meta.view)?;
            self.uses_heap_rtas = true;
            RayTlas::Heap { slot, valid }
        } else {
            let view_idx = self.site_view_slot(syn.site)?;
            let view = self.resolve_tlas_table_slot(meta.view)?;
            if let Some(active) = self.x.p.ray_sites.as_deref()
                && !active.view_bindings.is_empty()
            {
                let i = active
                    .distinct_views
                    .iter()
                    .position(|&off| off == meta.view)
                    .ok_or("missing audited TLAS view")?;
                if active.view_bindings.get(i) != Some(&(view, view_idx)) {
                    return Err("TLAS descriptor identity changed after substitution");
                }
            }
            self.host_word(
                native::RootType::Other(USER_RTAS + view_idx),
                view.base.slot,
                view.dword,
            );
            RayTlas::Root(self.s.rtas_handle(SLOT_RTAS + view_idx as u8))
        };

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

    /// Emits finite/ordered range check: `t_min <= t_max`, no NaN in origin/dir,
    /// and (for heap TLAS sites) validated `SHIFT_STRUCTURE` slot membership.
    fn build_ray_validity(&mut self, ray: &RayDescriptor) -> V {
        let target_blk = self.cur;
        let mut ok = self.s.m.cmp(target_blk, pred::OLE, ray.t_min, ray.t_max);
        if let RayTlas::Heap { valid, .. } = ray.tlas {
            ok = self.s.m.bin(target_blk, Bin::And, ok, valid);
        }
        for comp in ray.origin.into_iter().chain(ray.direction) {
            let not_nan = self.s.m.cmp(target_blk, pred::ORD, comp, comp);
            ok = self.s.m.bin(target_blk, Bin::And, ok, not_nan);
        }
        ok
    }

    /// Resolves a dynamic `RootType::ResourceHeap` TLAS descriptor load (`s_load_dwordx4`)
    /// into `(slot, valid)` where `slot` is the unclamped 32-byte descriptor index and
    /// `valid` verifies `0 < slot < title_limit && (SLOT_SHIFTS[slot] & SHIFT_STRUCTURE) != 0`.
    fn resolve_heap_tlas_slot(&mut self, load_offset: usize) -> Result<(V, V), Why> {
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
            .ok_or("heap TLAS descriptor load instruction missing")?;

        let (root, load_inst) = self.heap_load(load_site)?;
        if root != native::RootType::ResourceHeap {
            return Err("heap TLAS descriptor load is not from ResourceHeap");
        }
        const LOAD: Why = "heap TLAS descriptor load";
        let (reg, offset, soffset) = match &load_inst.fields {
            crate::gfx10::Fields::Smem {
                base: crate::gfx10::Operand::Scalar { code, .. },
                offset,
                soffset,
                ..
            } => (Reg::S(*code), *offset, soffset),
            _ => return Err(LOAD),
        };
        let base = self.register_word(load_inst, reg, LOAD)?;
        let fixed = self.byte_displacement(base, offset as u32);
        let address = if matches!(
            soffset,
            crate::gfx10::Operand::Scalar {
                code: crate::gfx10::NULL,
                ..
            }
        ) {
            fixed
        } else {
            let extra = self.operand(load_inst, soffset)?;
            self.s.m.bin(self.cur, Bin::Add, fixed, extra)
        };
        let blk = self.cur;
        let desc_shift = self.s.m.i32(5);
        let slot = self.s.m.bin(blk, Bin::LShr, address, desc_shift);

        let title_limit = super::super::shader::view_title_limit();
        let bound = if title_limit != 0 {
            title_limit.min(super::super::shader::SLOT_STRIDES_COUNT)
        } else {
            super::super::shader::SLOT_STRIDES_COUNT
        };
        let zero = self.s.m.i32(0);
        let limit_v = self.s.m.i32(bound);
        let non_zero = self.s.m.cmp(blk, pred::NE, slot, zero);
        let in_range = self.s.m.cmp(blk, pred::IULT, slot, limit_v);
        let range_ok = self.s.m.bin(blk, Bin::And, non_zero, in_range);

        let shift_word = self.shift_at(slot);
        let blk_after = self.cur;
        let struct_bit = self.s.m.i32(super::super::shader::SHIFT_STRUCTURE);
        let masked = self.s.m.bin(blk_after, Bin::And, shift_word, struct_bit);
        let is_rtas = self.s.m.cmp(blk_after, pred::NE, masked, zero);
        let valid = self.s.m.bin(blk_after, Bin::And, range_ok, is_rtas);
        Ok((slot, valid))
    }

    fn resolve_tlas_table_slot(
        &mut self,
        load_offset: usize,
    ) -> Result<crate::emit::b2_chain::ViewKey, Why> {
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
        crate::emit::b2_chain::ViewKey::resolve(&self.x.native.layout, addr)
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
        let (alloc_flags, trace_flags) = self.resolve_flags(inst, meta.flags)?;
        let mask_val = self.resolve_val_src(inst, meta.mask)?;
        let cap_limit = match meta.pass_cap {
            Some(cap) => Some(self.resolve_val_src(inst, cap.limit)?),
            None => None,
        };
        let cur_blk = self.cur;

        let rq_handle = self.s.op(
            cur_blk,
            "allocateRayQuery",
            Attr::NoUnwind,
            self.s.t.i32,
            dxil_rq::ALLOCATE_RAY_QUERY,
            &[alloc_flags],
        );
        let valid = self.build_ray_validity(&ray);
        let active_lane = guard.map_or(valid, |g| self.s.m.bin(cur_blk, Bin::And, g, valid));

        let trace_blk = self.s.m.new_block();
        let after_blk = self.s.m.new_block();
        self.s
            .m
            .terminate(cur_blk, Term::CondBr(active_lane, trace_blk, after_blk));

        let tlas_handle = match ray.tlas {
            RayTlas::Root(h) => h,
            RayTlas::Heap { slot, .. } => self.s.heap_rtas_handle(trace_blk, slot, true),
        };
        let trace_args = ray.trace_args(rq_handle, tlas_handle, trace_flags, mask_val);
        self.s.op(
            trace_blk,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            self.s.t.void,
            dxil_rq::TRACE_RAY_INLINE,
            &trace_args,
        );
        if diag_counting_enabled(self.x.p.ray_sites.as_deref()) {
            self.bump_diag_counter(trace_blk, syn.site, DiagSlot::Traced);
        }
        self.s.m.terminate(trace_blk, Term::Br(after_blk));
        self.cur = after_blk;

        if meta.pass_cap.is_some() {
            let zero = self.s.m.i32(0);
            self.write_placed(inst, syn.pass_count(), zero, None);
            self.write_placed(inst, syn.cap_flag(), zero, None);
        }

        self.ray_queries.insert(
            syn.site,
            OpenQuery {
                rq_handle,
                active_lane,
                ray_dwords: ray.raw_dwords,
                last_proceed: None,
                cap_limit,
            },
        );
        Ok(())
    }

    fn lookup_open_query(&self, site_id: u32) -> Result<(V, V, [V; 8], Option<V>, Option<V>), Why> {
        let open = self
            .ray_queries
            .get(&site_id)
            .ok_or("ray-query op encountered prior to Trace")?;
        Ok((
            open.rq_handle,
            open.active_lane,
            open.ray_dwords,
            open.last_proceed,
            open.cap_limit,
        ))
    }

    fn emit_rq_proceed(
        &mut self,
        inst: &Inst,
        syn: Synthetic,
        meta: &sites::Site,
    ) -> Result<(), Why> {
        let (rq_handle, active_lane, _, _, cap_limit) = self.lookup_open_query(syn.site)?;
        let i1_ty = self.s.t.i1;
        let i32_ty = self.s.t.i32;
        let void_ty = self.s.t.void;
        let const_false = self.s.m.bool(false);
        let const_true = self.s.m.bool(true);

        if let Some(limit_v) = cap_limit {
            let prev_count = self.i32_of(
                inst.read(syn.pass_count())
                    .ok_or("pass_count register unread in Proceed")?,
            )?;
            let prev_cap = self.i32_of(
                inst.read(syn.cap_flag())
                    .ok_or("cap_flag register unread in Proceed")?,
            )?;
            let entry_blk = self.cur;
            let step_blk = self.s.m.new_block();
            let cap_blk = self.s.m.new_block();
            let abort_blk = self.s.m.new_block();
            let pass_blk = self.s.m.new_block();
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
            self.s
                .m
                .terminate(step_blk, Term::CondBr(has_cand, cap_blk, merge_blk));

            let one = self.s.m.i32(1);
            let all_ones = self.s.m.i32(u32::MAX);
            let next_count = self.s.m.bin(cap_blk, Bin::Add, prev_count, one);
            let hit_cap = self.s.m.cmp(cap_blk, pred::IUGE, next_count, limit_v);
            self.s
                .m
                .terminate(cap_blk, Term::CondBr(hit_cap, abort_blk, pass_blk));

            self.s.op(
                abort_blk,
                "rayQuery_Abort",
                Attr::NoUnwind,
                void_ty,
                dxil_rq::ABORT,
                &[rq_handle],
            );
            self.s.m.terminate(abort_blk, Term::Br(merge_blk));

            if diag_counting_enabled(self.x.p.ray_sites.as_deref()) {
                self.bump_diag_counter(pass_blk, syn.site, DiagSlot::CandidateSeen);
            }
            self.s.m.terminate(pass_blk, Term::Br(merge_blk));

            self.cur = merge_blk;
            let proceed_phi = self.s.m.phi(merge_blk, i1_ty);
            self.s.m.set_phi(
                proceed_phi,
                vec![
                    (const_false, entry_blk),
                    (const_false, step_blk),
                    (const_false, abort_blk),
                    (const_true, pass_blk),
                ],
            );
            let count_phi = self.s.m.phi(merge_blk, i32_ty);
            self.s.m.set_phi(
                count_phi,
                vec![
                    (prev_count, entry_blk),
                    (prev_count, step_blk),
                    (next_count, abort_blk),
                    (next_count, pass_blk),
                ],
            );
            let cap_phi = self.s.m.phi(merge_blk, i32_ty);
            self.s.m.set_phi(
                cap_phi,
                vec![
                    (prev_cap, entry_blk),
                    (prev_cap, step_blk),
                    (all_ones, abort_blk),
                    (prev_cap, pass_blk),
                ],
            );
            if let Some(open) = self.ray_queries.get_mut(&syn.site) {
                open.last_proceed = Some(proceed_phi);
            }
            let flag_i32 = self.s.m.cast(merge_blk, Cast::ZExt, proceed_phi, i32_ty);
            self.write_placed(inst, syn.proceed(), flag_i32, None);
            if meta.pass_cap.is_some() {
                self.write_placed(inst, syn.pass_count(), count_phi, None);
                self.write_placed(inst, syn.cap_flag(), cap_phi, None);
            }
            return Ok(());
        }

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
        let mut phi_inputs = vec![(const_false, entry_blk), (has_cand, step_blk)];

        if diag_counting_enabled(self.x.p.ray_sites.as_deref()) {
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
        if let Some(open) = self.ray_queries.get_mut(&syn.site) {
            open.last_proceed = Some(proceed_phi);
        }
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
        emit_geometry_fields(&mut self.s, target_blk, rq_handle, phase)
    }

    fn fetch_barycentrics(&mut self, target_blk: usize, rq_handle: V, phase: QueryPhase) -> [V; 2] {
        emit_barycentrics(&mut self.s, target_blk, rq_handle, phase)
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
        let (rq_handle, _, _, last_proceed, _) = self.lookup_open_query(syn.site)?;
        let guard = self.guard(blk_id, inst_pos)?;
        let cand_guard = match (guard, last_proceed) {
            (Some(g), Some(p)) => Some(self.s.m.bin(self.cur, Bin::And, g, p)),
            (Some(g), None) => Some(g),
            (None, Some(p)) => Some(p),
            (None, None) => None,
        };
        let guard_frame = self.begin_guarded(cand_guard);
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
        let cand_list = &body.candidates;
        let want_bary = cand_list
            .iter()
            .any(|&(_, m)| matches!(m, sites::Meaning::BaryI | sites::Meaning::BaryJ));
        let bary = want_bary
            .then(|| self.fetch_barycentrics(body_blk, rq_handle, QueryPhase::CandidateStep));

        let want_comm_hk = cand_list
            .iter()
            .any(|&(_, m)| m == sites::Meaning::CommittedHitKind);
        let (body_blk, comm_hk) = if want_comm_hk {
            let status = self.s.op(
                body_blk,
                "rayQuery_StateScalar.i32",
                Attr::ReadOnly,
                self.s.t.i32,
                dxil_rq::COMMITTED_STATUS,
                &[rq_handle],
            );
            let one = self.s.m.i32(dxil_rq::COMMITTED_TRIANGLE_HIT);
            let is_hit = self.s.m.cmp(body_blk, pred::EQ, status, one);
            let hit_blk = self.s.m.new_block();
            let join_blk = self.s.m.new_block();
            self.s
                .m
                .terminate(body_blk, Term::CondBr(is_hit, hit_blk, join_blk));
            let comm_front = self.s.op(
                hit_blk,
                "rayQuery_StateScalar.i1",
                Attr::ReadOnly,
                self.s.t.i1,
                dxil_rq::COMMITTED_FRONT_FACE,
                &[rq_handle],
            );
            let hk_hit = self.encode_hit_kind(hit_blk, comm_front);
            self.s.m.terminate(hit_blk, Term::Br(join_blk));
            let hk_phi = self.s.m.phi(join_blk, self.s.t.i32);
            self.s
                .m
                .set_phi(hk_phi, vec![(hk_hit, hit_blk), (zero, body_blk)]);
            self.cur = join_blk;
            (join_blk, Some(hk_phi))
        } else {
            (body_blk, None)
        };

        let mut dst_regs = Vec::new();
        let mut guarded_pairs = Vec::new();
        for &(reg, meaning) in cand_list {
            let val = match meaning {
                sites::Meaning::T => self.as_int(cand_t),
                sites::Meaning::HitKind => self.encode_hit_kind(body_blk, cand_front),
                sites::Meaning::CommittedHitKind => {
                    comm_hk.ok_or("committed hit-kind unavailable")?
                }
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
                sites::Meaning::Const(k) => self.s.m.i32(k),
                sites::Meaning::CommittedTOrEntry
                | sites::Meaning::Count
                | sites::Meaning::CapFlag => {
                    return Err("committed-only meaning in candidate op");
                }
            };
            dst_regs.push(reg);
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
        let (rq_handle, _, _, last_proceed, _) = self.lookup_open_query(syn.site)?;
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
        if let Some(p) = last_proceed {
            do_commit = self.s.m.bin(cur_blk, Bin::And, p, do_commit);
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
        if body.abort_on_commit {
            self.s.op(
                commit_blk,
                "rayQuery_Abort",
                Attr::NoUnwind,
                self.s.t.void,
                dxil_rq::ABORT,
                &[rq_handle],
            );
        }
        if diag_counting_enabled(self.x.p.ray_sites.as_deref()) {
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
        let (rq_handle, active_lane, ray_dwords, _, _) = self.lookup_open_query(syn.site)?;
        let i32_ty = self.s.t.i32;
        let guard = self.guard(blk_id, inst_pos)?;
        let pass_count_val = if meta.pass_cap.is_some() {
            self.i32_of(
                inst.read(syn.pass_count())
                    .ok_or("pass_count unread in Committed")?,
            )?
        } else {
            self.s.m.i32(0)
        };
        let cap_flag_val = if meta.pass_cap.is_some() {
            self.i32_of(
                inst.read(syn.cap_flag())
                    .ok_or("cap_flag unread in Committed")?,
            )?
        } else {
            self.s.m.i32(0)
        };

        let entry_blk = self.cur;
        let effective_run = guard.map_or(active_lane, |g| {
            self.s.m.bin(entry_blk, Bin::And, g, active_lane)
        });

        let guard_frame = self.begin_guarded(Some(effective_run));
        let query_blk = self.cur;

        let want_bary = syn.chained()
            || meta
                .outputs
                .iter()
                .any(|&(_, m)| matches!(m, sites::Meaning::BaryI | sites::Meaning::BaryJ));
        let committed = emit_committed_query_guarded(&mut self.s, query_blk, rq_handle, want_bary);
        self.cur = committed.join_hit_blk;
        let pos_words = if meta.pos_bank.is_some() {
            let view_idx = self.site_view_slot(syn.site)?;
            let pos = crate::emit::positions_gadget::emit_triangle_positions(
                &mut self.s,
                self.cur,
                rq_handle,
                view_idx,
            )?;
            self.cur = pos.join;
            let valid_i32 = self.s.m.cast(self.cur, Cast::ZExt, pos.valid, i32_ty);
            let mut words = Vec::with_capacity(sites::POS_REGS as usize);
            words.push(valid_i32);
            for v in pos.vertices {
                words.extend(v);
            }
            for row in pos.object_to_world {
                words.extend(row);
            }
            Some(words)
        } else {
            None
        };

        let one = self.s.m.i32(dxil_rq::COMMITTED_TRIANGLE_HIT);
        let const_false = self.s.m.bool(false);
        let zero = self.s.m.i32(0);
        let zero_f = self.s.m.f32(0);
        let mut pack = vec![
            (committed.hit_cond, const_false),
            (committed.comm_t, zero_f),
            (committed.comm_front, const_false),
            (committed.unshifted_geom, zero),
        ];
        if let Some([bu, bv]) = committed.bary {
            pack.push((bu, zero_f));
            pack.push((bv, zero_f));
        }
        let n_fields = committed.raw_fields.len();
        for fval in committed.raw_fields {
            pack.push((fval, zero));
        }
        let n_pos = pos_words.as_ref().map_or(0, Vec::len);
        if let Some(words) = pos_words {
            for w in words {
                pack.push((w, zero));
            }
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
        let field_end = 4 + bary_count + n_fields;
        let masked_fields: Vec<V> = merged[4 + bary_count..field_end]
            .iter()
            .map(|&v| self.s.m.select(join_blk, hit, v, zero))
            .collect();
        let hit_kind = self.encode_hit_kind(join_blk, front);
        if let Some(p_base) = meta.pos_bank {
            let pos_slice = &merged[field_end..field_end + n_pos];
            self.write_pos_bank(inst, join_blk, p_base, hit, pos_slice)?;
        }
        if syn.chained() {
            let result = b2_chain::Hit {
                fields: masked_fields
                    .try_into()
                    .map_err(|_| "missing chain fields")?,
                t: t_bits,
                kind: hit_kind,
                bary: bary_bits
                    .try_into()
                    .map_err(|_| "missing chain barycentrics")?,
                count: pass_count_val,
            };
            return self.write_chain_result(inst, syn, meta, guard, hit, cap_flag_val, result);
        }

        let mut dst_regs = Vec::new();
        let mut dst_vals = Vec::new();
        for &(vreg, meaning) in &meta.outputs {
            let val = match meaning {
                sites::Meaning::Hit | sites::Meaning::Instance => {
                    self.s.m.select(join_blk, hit, one, zero)
                }
                sites::Meaning::Zero => zero,
                sites::Meaning::Count => pass_count_val,
                sites::Meaning::CapFlag => cap_flag_val,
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
                sites::Meaning::T | sites::Meaning::Const(_) | sites::Meaning::CommittedHitKind => {
                    return Err("candidate-only meaning in committed op");
                }
            };
            dst_regs.push(Reg::V(vreg));
            dst_vals.push(val);
        }
        dst_regs.extend(syn.committed_fields());
        dst_vals.extend(masked_fields.iter().copied());

        if diag_counting_enabled(self.x.p.ray_sites.as_deref()) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::opt;
    use crate::emit::shader::Shader;

    #[test]
    fn committed_triangle_hit_getters_stay_strictly_inside_hit_branch_and_validate() {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        let entry_blk = sh.entry;
        let i1_ty = sh.t.i1;
        let i32_ty = sh.t.i32;
        let void_ty = sh.t.void;

        let tlas = sh.rtas_handle(SLOT_RTAS);
        let flags = sh.m.i32(dxil_rq::FLAG_SKIP_PROCEDURAL);
        let mask = sh.m.i32(0xFF);
        let zero_f = sh.m.f32(0);
        let one_f = sh.m.f32(1.0f32.to_bits());
        let tmax_f = sh.m.f32(100.0f32.to_bits());

        let rq_handle = sh.op(
            entry_blk,
            "allocateRayQuery",
            Attr::NoUnwind,
            i32_ty,
            dxil_rq::ALLOCATE_RAY_QUERY,
            &[flags],
        );
        sh.op(
            entry_blk,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void_ty,
            dxil_rq::TRACE_RAY_INLINE,
            &[
                rq_handle, tlas, flags, mask, zero_f, zero_f, zero_f, zero_f, zero_f, zero_f,
                one_f, tmax_f,
            ],
        );
        let proceed_blk = sh.m.new_block();
        let query_blk = sh.m.new_block();
        sh.m.terminate(entry_blk, Term::Br(proceed_blk));
        let has_more = sh.op(
            proceed_blk,
            "rayQuery_Proceed.i1",
            Attr::NoUnwind,
            i1_ty,
            dxil_rq::PROCEED,
            &[rq_handle],
        );
        sh.m.terminate(proceed_blk, Term::CondBr(has_more, proceed_blk, query_blk));

        let committed = emit_committed_query_guarded(&mut sh, query_blk, rq_handle, true);
        let join = committed.join_hit_blk;

        // Combine every committed result into a live UAV store so DCE keeps all getters.
        let mut acc = sh.m.cast(join, Cast::ZExt, committed.hit_cond, i32_ty);
        let t_bits = sh.m.cast(join, Cast::Bitcast, committed.comm_t, i32_ty);
        acc = sh.m.bin(join, Bin::Xor, acc, t_bits);
        let front_i32 = sh.m.cast(join, Cast::ZExt, committed.comm_front, i32_ty);
        acc = sh.m.bin(join, Bin::Xor, acc, front_i32);
        acc = sh.m.bin(join, Bin::Xor, acc, committed.unshifted_geom);
        let [bu, bv] = committed.bary.expect("barycentrics requested");
        let bu_bits = sh.m.cast(join, Cast::Bitcast, bu, i32_ty);
        let bv_bits = sh.m.cast(join, Cast::Bitcast, bv, i32_ty);
        acc = sh.m.bin(join, Bin::Xor, acc, bu_bits);
        acc = sh.m.bin(join, Bin::Xor, acc, bv_bits);
        for fval in committed.raw_fields {
            acc = sh.m.bin(join, Bin::Xor, acc, fval);
        }

        let uav = sh.root_uav_handle(0);
        let zero = sh.m.i32(0);
        let undef = sh.m.undef(i32_ty);
        let write_mask = sh.m.i8(0x1);
        let align4 = sh.m.i32(4);
        sh.op(
            join,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void_ty,
            dxil_rq::RAW_BUFFER_STORE,
            &[
                uav, zero, undef, acc, undef, undef, undef, write_mask, align4,
            ],
        );
        sh.m.terminate(join, Term::Ret);

        let verify_guarded = |m: &crate::emit::bitcode::Module, phase: &str| {
            let committed_hit_only: [i64; 7] = [
                i64::from(dxil_rq::COMMITTED_FRONT_FACE),
                i64::from(dxil_rq::COMMITTED_BARYCENTRICS),
                i64::from(dxil_rq::FIELD_OPS[0].1),
                i64::from(dxil_rq::FIELD_OPS[1].1),
                i64::from(dxil_rq::FIELD_OPS[2].1),
                i64::from(dxil_rq::FIELD_OPS[3].1),
                i64::from(dxil_rq::FIELD_OPS[4].1),
            ];
            let mut status_blk = None;
            let mut status_val = None;
            for b in 0..m.block_count() {
                for (val, op) in m.block_dx_ops(b) {
                    if op == i64::from(dxil_rq::COMMITTED_STATUS) {
                        status_blk = Some(b);
                        status_val = Some(val);
                    }
                }
            }
            let qblk = status_blk.expect("COMMITTED_STATUS block missing");
            let sval = status_val.expect("COMMITTED_STATUS value missing");
            let Term::CondBr(cond, hit_blk, miss_blk) =
                m.block_term(qblk).expect("query_blk must end in CondBr")
            else {
                panic!("{phase}: query_blk must end in CondBr on COMMITTED_TRIANGLE_HIT");
            };
            assert_eq!(
                m.cmp_eq_const_lhs(cond, i64::from(dxil_rq::COMMITTED_TRIANGLE_HIT)),
                Some(sval),
                "{phase}: CondBr must test COMMITTED_STATUS == COMMITTED_TRIANGLE_HIT"
            );
            assert_ne!(
                hit_blk, miss_blk,
                "{phase}: hit_blk and join_hit_blk must differ"
            );
            assert!(
                matches!(m.block_term(hit_blk), Some(Term::Br(dst)) if dst == miss_blk),
                "{phase}: hit_blk must branch to join_hit_blk"
            );

            let mut seen_in_hit = Vec::new();
            for b in 0..m.block_count() {
                for (_, op) in m.block_dx_ops(b) {
                    if committed_hit_only.contains(&op) {
                        assert_eq!(
                            b, hit_blk,
                            "{phase}: committed triangle-hit opcode {op} emitted in block {b}, expected hit_blk {hit_blk}"
                        );
                        seen_in_hit.push(op);
                    }
                }
            }
            for req in committed_hit_only {
                assert!(
                    seen_in_hit.contains(&req),
                    "{phase}: committed triangle-hit opcode {req} missing from hit_blk ({seen_in_hit:?})"
                );
            }
        };

        // Check IR strictly before AND after full DXIL bitcode optimization.
        verify_guarded(&sh.m, "pre-opt");
        sh.m.optimise(opt::ALL);
        verify_guarded(&sh.m, "post-opt");

        let (mut dxil, _) = sh.finish_with_root_srvs();
        let val_path = crate::emit::validator::Validator::default_path()
            .expect("dxil.dll default_path must resolve for RayQuery validation");
        let mut v = crate::emit::validator::Validator::load(Some(&val_path))
            .expect("dxil.dll must load for RayQuery validation");
        v.validate(&mut dxil)
            .unwrap_or_else(|e| panic!("dxil.dll rejected guarded RayQuery shader: {e:?}"));
    }

    #[test]
    fn stage_b1_dynamic_flags_mask_pass_cap_abort_and_opaque_guard_validate_fail_closed() {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        let entry_blk = sh.entry;
        let i1_ty = sh.t.i1;
        let i32_ty = sh.t.i32;
        let void_ty = sh.t.void;

        // Per-lane dynamic flags & dynamic instance mask driven by SV_GroupIndex.
        let k0 = sh.m.i32(0);
        let k1 = sh.m.i32(1);
        let k16 = sh.m.i32(16);
        let k_ff = sh.m.i32(0xFF);
        let k_neg1 = sh.m.i32(u32::MAX);
        let f_odd = sh.m.i32(dxil_rq::FLAG_SKIP_PROCEDURAL | 0x20);
        let f_even = sh.m.i32(dxil_rq::FLAG_SKIP_PROCEDURAL | 0xA0);

        let tid_x = sh.op(
            entry_blk,
            "threadIdInGroup.i32",
            Attr::ReadNone,
            i32_ty,
            95,
            &[k0],
        );
        let bit0 = sh.m.bin(entry_blk, Bin::And, tid_x, k1);
        let is_odd = sh.m.cmp(entry_blk, pred::NE, bit0, k0);
        let dyn_flags = sh.m.select(entry_blk, is_odd, f_odd, f_even);
        let dyn_mask = sh.m.bin(entry_blk, Bin::And, tid_x, k_ff);

        let tlas = sh.rtas_handle(SLOT_RTAS);
        let static_alloc_flags = sh.m.i32(dxil_rq::FLAG_SKIP_PROCEDURAL);
        let zero_f = sh.m.f32(0);
        let one_f = sh.m.f32(1.0f32.to_bits());
        let tmax_f = sh.m.f32(100.0f32.to_bits());

        let rq_handle = sh.op(
            entry_blk,
            "allocateRayQuery",
            Attr::NoUnwind,
            i32_ty,
            dxil_rq::ALLOCATE_RAY_QUERY,
            &[static_alloc_flags],
        );
        sh.op(
            entry_blk,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void_ty,
            dxil_rq::TRACE_RAY_INLINE,
            &[
                rq_handle, tlas, dyn_flags, dyn_mask, zero_f, zero_f, zero_f, zero_f, zero_f,
                zero_f, one_f, tmax_f,
            ],
        );

        // Pass-cap loop emitting `dx.op.rayQuery_Abort` (opcode 181), `Count`, and `CapFlag`.
        let proceed_blk = sh.m.new_block();
        let body_blk = sh.m.new_block();
        let abort_blk = sh.m.new_block();
        let query_blk = sh.m.new_block();
        sh.m.terminate(entry_blk, Term::Br(proceed_blk));

        let count_phi = sh.m.phi(proceed_blk, i32_ty);
        let has_more = sh.op(
            proceed_blk,
            "rayQuery_Proceed.i1",
            Attr::NoUnwind,
            i1_ty,
            dxil_rq::PROCEED,
            &[rq_handle],
        );
        sh.m.terminate(proceed_blk, Term::CondBr(has_more, body_blk, query_blk));

        let next_count = sh.m.bin(body_blk, Bin::Add, count_phi, k1);
        let hit_cap = sh.m.cmp(body_blk, pred::IUGE, next_count, k16);
        sh.m.terminate(body_blk, Term::CondBr(hit_cap, abort_blk, proceed_blk));

        sh.op(
            abort_blk,
            "rayQuery_Abort",
            Attr::NoUnwind,
            void_ty,
            dxil_rq::ABORT,
            &[rq_handle],
        );
        sh.m.terminate(abort_blk, Term::Br(query_blk));

        sh.m.set_phi(count_phi, vec![(k0, entry_blk), (next_count, body_blk)]);

        let final_count = sh.m.phi(query_blk, i32_ty);
        sh.m.set_phi(
            final_count,
            vec![(count_phi, proceed_blk), (next_count, abort_blk)],
        );
        let cap_flag = sh.m.phi(query_blk, i32_ty);
        sh.m.set_phi(cap_flag, vec![(k0, proceed_blk), (k_neg1, abort_blk)]);

        let committed = emit_committed_query_guarded(&mut sh, query_blk, rq_handle, false);
        let join = committed.join_hit_blk;
        let mut acc = sh.m.bin(join, Bin::Xor, final_count, cap_flag);
        acc = sh.m.bin(join, Bin::Xor, acc, committed.unshifted_geom);
        for fval in committed.raw_fields {
            acc = sh.m.bin(join, Bin::Xor, acc, fval);
        }

        let uav = sh.root_uav_handle(0);
        let zero = sh.m.i32(0);
        let undef = sh.m.undef(i32_ty);
        let write_mask = sh.m.i8(0x1);
        let align4 = sh.m.i32(4);
        sh.op(
            join,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void_ty,
            dxil_rq::RAW_BUFFER_STORE,
            &[
                uav, zero, undef, acc, undef, undef, undef, write_mask, align4,
            ],
        );
        sh.m.terminate(join, Term::Ret);

        let has_abort = (0..sh.m.block_count()).any(|b| {
            sh.m.block_dx_ops(b)
                .iter()
                .any(|&(_, op)| op == i64::from(dxil_rq::ABORT))
        });
        assert!(has_abort, "dx.op.rayQuery_Abort (181) must be emitted");

        let (mut dxil, _) = sh.finish_with_root_srvs();
        let val_path = crate::emit::validator::Validator::default_path()
            .expect("dxil.dll default_path must resolve for Stage B-1 validation");
        let mut v = crate::emit::validator::Validator::load(Some(&val_path))
            .expect("dxil.dll must load for Stage B-1 validation");
        v.validate(&mut dxil).unwrap_or_else(|e| {
            panic!("dxil.dll rejected dynamic flags/mask + rayQuery_Abort shader: {e:?}")
        });
    }

    #[test]
    fn heap_rtas_handle_guarded_by_shift_structure_validates_on_1m_and_2m_heaps() {
        let val_path = crate::emit::validator::Validator::default_path()
            .expect("dxil.dll default_path must resolve");
        let mut validator =
            crate::emit::validator::Validator::load(Some(&val_path)).expect("dxil.dll must load");

        for (heap_limit, title_limit) in [(999_999u32, 999_996u32), (2_097_151u32, 2_097_148u32)] {
            crate::emit::set_view_heap_limit(heap_limit);
            crate::emit::set_view_title_limit(title_limit);

            let mut sh = Shader::new(false);
            sh.threads = Some([32, 1, 1]);
            let entry_blk = sh.entry;
            let i1_ty = sh.t.i1;
            let i32_ty = sh.t.i32;
            let void_ty = sh.t.void;

            let k0 = sh.m.i32(0);
            let k2 = sh.m.i32(2);
            let k_lim = sh.m.i32(title_limit);
            let k_shift_struct = sh.m.i32(crate::emit::SHIFT_STRUCTURE);
            let tid_x = sh.op(
                entry_blk,
                "threadIdInGroup.i32",
                Attr::ReadNone,
                i32_ty,
                95,
                &[k0],
            );
            let non_zero = sh.m.cmp(entry_blk, pred::NE, tid_x, k0);
            let in_range = sh.m.cmp(entry_blk, pred::IULT, tid_x, k_lim);
            let range_ok = sh.m.bin(entry_blk, Bin::And, non_zero, in_range);

            let shifts_srv = sh.root_srv_handle(crate::emit::SLOT_SHIFTS);
            let k_max = sh.m.i32(crate::emit::SLOT_STRIDES_COUNT - 1);
            let k_mask1 = sh.m.i8(1);
            let k_align4 = sh.m.i32(4);
            let clamped = sh.op(
                entry_blk,
                "binary.i32",
                Attr::ReadNone,
                i32_ty,
                40,
                &[tid_x, k_max],
            );
            let byte_off = sh.m.bin(entry_blk, Bin::Shl, clamped, k2);
            let undef = sh.m.undef(i32_ty);
            let shift_res = sh.op(
                entry_blk,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                139,
                &[shifts_srv, byte_off, undef, k_mask1, k_align4],
            );
            let shift_f = sh.m.extract(entry_blk, shift_res, 0);
            let shift_word = sh.m.cast(entry_blk, Cast::Bitcast, shift_f, i32_ty);
            let masked = sh.m.bin(entry_blk, Bin::And, shift_word, k_shift_struct);
            let is_rtas = sh.m.cmp(entry_blk, pred::NE, masked, k0);
            let valid = sh.m.bin(entry_blk, Bin::And, range_ok, is_rtas);

            let trace_blk = sh.m.new_block();
            let proceed_blk = sh.m.new_block();
            let resolve_blk = sh.m.new_block();
            let merge_blk = sh.m.new_block();
            sh.m.terminate(entry_blk, Term::CondBr(valid, trace_blk, merge_blk));

            let flags = sh.m.i32(dxil_rq::FLAG_SKIP_PROCEDURAL | 0x14);
            let mask = sh.m.i32(0xD5);
            let zero_f = sh.m.f32(0);
            let one_f = sh.m.f32(1.0f32.to_bits());
            let tmax_f = sh.m.f32(100.0f32.to_bits());

            let rq = sh.op(
                trace_blk,
                "allocateRayQuery",
                Attr::NoUnwind,
                i32_ty,
                dxil_rq::ALLOCATE_RAY_QUERY,
                &[flags],
            );
            let tlas = sh.heap_rtas_handle(trace_blk, tid_x, true);
            sh.op(
                trace_blk,
                "rayQuery_TraceRayInline",
                Attr::NoUnwind,
                void_ty,
                dxil_rq::TRACE_RAY_INLINE,
                &[
                    rq, tlas, flags, mask, zero_f, zero_f, zero_f, zero_f, zero_f, zero_f, one_f,
                    tmax_f,
                ],
            );
            sh.m.terminate(trace_blk, Term::Br(proceed_blk));

            let more = sh.op(
                proceed_blk,
                "rayQuery_Proceed.i1",
                Attr::NoUnwind,
                i1_ty,
                dxil_rq::PROCEED,
                &[rq],
            );
            sh.m.terminate(proceed_blk, Term::CondBr(more, proceed_blk, resolve_blk));

            let status = sh.op(
                resolve_blk,
                "rayQuery_StateScalar.i32",
                Attr::ReadOnly,
                i32_ty,
                dxil_rq::COMMITTED_STATUS,
                &[rq],
            );
            sh.m.terminate(resolve_blk, Term::Br(merge_blk));

            let out_phi = sh.m.phi(merge_blk, i32_ty);
            sh.m.set_phi(out_phi, vec![(status, resolve_blk), (k0, entry_blk)]);

            let uav = sh.root_uav_handle(0);
            sh.op(
                merge_blk,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void_ty,
                dxil_rq::RAW_BUFFER_STORE,
                &[
                    uav, k0, undef, out_phi, undef, undef, undef, k_mask1, k_align4,
                ],
            );
            sh.m.terminate(merge_blk, Term::Ret);

            let (mut dxil, srvs) = sh.finish_with_root_srvs();
            assert!(srvs.contains(&crate::emit::SLOT_SHIFTS));
            validator.validate(&mut dxil).unwrap_or_else(|e| {
                panic!("dxil.dll rejected heap RTAS shader (limit={heap_limit}): {e:?}")
            });
        }
        crate::emit::set_view_heap_limit(0);
        crate::emit::set_view_title_limit(0);
    }
}
