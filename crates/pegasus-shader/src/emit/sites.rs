//! Host inline ray-query substitution for wave32 Xbox Series BVH walk loops.
//!
//! Title compute shaders compile D3D12 inline ray tracing into explicit loops
//! over the console acceleration-structure binary layout. For shaders listed in
//! `emit/sites/table.rs`, this pass validates CFG structure, ray operands,
//! EXEC/VCC preservation, lane-sensitive liveness, node-pointer confinement,
//! structure-memory provenance, and unpopulated-bit masking on the SSA IR, then
//! rewrites each walk into synthetic marker instructions lowered by
//! `emit::rayquery` against host TLAS/BLAS structures built in `pegasus-gpu::rt`.

pub use catalog::{
    PROGRAMS, counter_site, has_bodies, has_body, listed, program, program_hash, sites_listed,
    view_slot,
};
pub use layout::{
    RT_COUNTS, RTAS_VIEWS, SAMPLE_DWORDS, SAMPLE_SITES, SAMPLES, SAMPLES_AT, SAMPLES_KEPT,
    SITE_SAMPLES, SLOT_RT_COUNTS, SLOT_RTAS, USER_RTAS, counted, is_rtas_slot,
};
pub use rewrite::substituted;

#[cfg(test)]
pub(crate) use audit::validate_sites;
pub(crate) use catalog::site;
pub(crate) use layout::{
    COMMITTED_FIELDS, FIELD_REGS, POS_REGS, RF_ACCEPT_FIRST_HIT, RF_CULL_BACK, RF_CULL_FRONT,
    RF_CULL_NON_OPAQUE, RF_FORCE_NON_OPAQUE, RF_FORCE_OPAQUE, SPARES,
};
pub(crate) use marker::{Kind, Synthetic};
#[cfg(test)]
pub(crate) use rewrite::apply;
pub(crate) use rewrite::note;
pub(crate) use schema::{
    ActiveSites, Body, Commit, Field, FlagsSpec, LdsInit, Meaning, PassCap, Site, Tmin, ValSrc,
};

pub(super) use catalog::feed;

/// Host root-signature slot assignments, diagnostic telemetry buffer dimensions,
/// spare VGPR bank offsets, and D3D12 ray-flag bitmasks.
mod layout {
    /// True in diagnostics builds where candidate-body sites emit counters and samples.
    #[inline]
    pub fn counted() -> bool {
        cfg!(feature = "diagnostics")
    }

    /// Maximum distinct host TLAS root-SRV slots available per translated shader.
    pub const RTAS_VIEWS: u8 = 4u8;

    /// First root SRV slot (`t248..t252` in `ROOT_CBV_SPACE`) bound to host TLAS views.
    pub const SLOT_RTAS: u8 = 248u8;

    /// Root UAV slot (`u252`) holding per-site telemetry counters and committed-hit samples.
    pub const SLOT_RT_COUNTS: u8 = 252u8;

    /// Total dwords in the per-site counter table (`64` sites x `4` dwords each).
    pub const RT_COUNTS: u32 = 256u32;

    /// Starting dword offset of committed-hit sample rings within [`SLOT_RT_COUNTS`].
    pub const SAMPLES_AT: u32 = RT_COUNTS + 4u32;

    /// Number of leading global site ordinals granted a committed-hit sample ring.
    pub const SAMPLE_SITES: u32 = 16u32;

    /// Dword size of each committed-hit sample record.
    pub const SAMPLE_DWORDS: u32 = 16u32;

    /// Maximum sample records retained per site per readback interval.
    pub const SAMPLES_KEPT: u32 = 16u32;

    /// Dwords allocated per sampled site (`1` atomic counter + sample ring records).
    pub const SITE_SAMPLES: u32 = 1u32 + (SAMPLES_KEPT * SAMPLE_DWORDS);

    /// Combined dword size of all committed-hit sample rings.
    pub const SAMPLES: u32 = SITE_SAMPLES * SAMPLE_SITES;

    /// Base `RootType::Other` tag mapping console descriptor-table views to host TLAS slots.
    pub const USER_RTAS: u32 = 0x0105;

    /// Number of VGPRs used to carry materialized BVH node fields per query phase.
    pub const FIELD_REGS: u8 = 5u8;

    /// Spare VGPR budget reserved above shader VGPRs per candidate-body site.
    pub const SPARES: u8 = 16u8;

    /// VGPRs reserved per live triangle-position gadget bank:
    /// `valid` (`1`), object-space `v0..v2` (`9`), and `CommittedObjectToWorld3x4` (`12`).
    pub const POS_REGS: u8 = 22u8;

    /// Spare-bank index of the per-lane `Proceed` continuation flag.
    pub const PROCEED: u8 = 0u8;

    /// Spare-bank start index of candidate-hit field VGPRs.
    pub const CANDIDATE_FIELDS: u8 = 1u8;

    /// Spare-bank start index of committed-hit field VGPRs.
    pub const COMMITTED_FIELDS: u8 = CANDIDATE_FIELDS + FIELD_REGS;

    /// Spare-bank index of the per-lane candidate pass counter (`PassCap`).
    pub const PASS_COUNT: u8 = COMMITTED_FIELDS + FIELD_REGS;

    /// Spare-bank index of the per-lane pass-cap hit flag (`0xFFFF_FFFF` when capped, else `0`).
    pub const CAP_FLAG: u8 = PASS_COUNT + 1;

    /// Checks whether root SRV `srv_slot` lies inside the host TLAS slot range.
    #[inline]
    pub fn is_rtas_slot(srv_slot: u8) -> bool {
        (SLOT_RTAS..SLOT_RTAS + RTAS_VIEWS).contains(&srv_slot)
    }

    // D3D12 ray-flag bits used inside `sites/table.rs` and `bvh_auto.rs`.
    pub(crate) const RF_FORCE_OPAQUE: u32 = 0x01;
    pub(crate) const RF_FORCE_NON_OPAQUE: u32 = 0x02;
    pub(crate) const RF_ACCEPT_FIRST_HIT: u32 = 0x04;
    pub(crate) const RF_CULL_BACK: u32 = 0x10;
    pub(crate) const RF_CULL_FRONT: u32 = 0x20;
    pub(crate) const RF_CULL_NON_OPAQUE: u32 = 0x80;
}

/// Core descriptor schema representing cataloged BVH walk sites, register roles,
/// BVH structure field loads, and candidate-body boundaries.
mod schema {
    use crate::ir::Reg as IrReg;

    pub type ByteOffset = usize;
    pub type Vgpr = u8;
    pub type InstanceMask = u32;
    pub type DecisionWord = u32;
    pub type RayBound = f32;
    pub type SiteIndex = usize;
    pub type CommitRule = Commit;
    pub type TminSpec = Tmin;
    pub type CandidateBody = Body;
    pub type RegRoleSlice = &'static [(Vgpr, Meaning)];
    pub type FieldLoadSlice = &'static [(ByteOffset, Field)];

    /// Static or per-lane/uniform register operand for dynamic ray flags, instance mask, or pass cap.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum ValSrc {
        Const(u32),
        Vgpr(Vgpr),
        Sgpr(u8),
    }

    impl ValSrc {
        #[inline]
        pub fn reg(self) -> Option<IrReg> {
            match self {
                Self::Const(_) => None,
                Self::Vgpr(v) => Some(IrReg::V(v)),
                Self::Sgpr(s) => Some(IrReg::S(s)),
            }
        }
    }

    /// Static `RayQuery<constFlags>` template bits plus optional runtime per-lane `TraceRayInline` flags.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct FlagsSpec {
        pub static_flags: u32,
        pub dynamic: Option<ValSrc>,
    }

    impl FlagsSpec {
        #[inline]
        pub const fn fixed(static_flags: u32) -> Self {
            Self {
                static_flags,
                dynamic: None,
            }
        }
    }

    /// Pass-count termination limit: `Abort()` when candidate pass counter reaches `limit`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct PassCap {
        pub limit: ValSrc,
    }

    /// Entry-time LDS initialization needed when a substituted walk previously wrote LDS words
    /// still read outside the walk (e.g. `559d9f01`'s checkerboard depth-fill border `509..=512`).
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct LdsInit {
        pub start_dword: u32,
        pub count_dwords: u32,
        pub value: u32,
    }

    /// Semantic meaning of a register read after `X` (committed) or entered at `C` (candidate).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Meaning {
        /// Triangle BVH node pointer (`0` miss, non-zero bit-2-clear hit; host emits `1/0`).
        Hit,
        /// Instance BVH node pointer (status-test and address-only contract).
        Instance,
        /// Constant zero (iteration-cap flag after `X` or instance CCW XOR bit at `C`).
        Zero,
        /// Committed `t` on hit, retaining the entry-time `t_max` value on miss.
        CommittedTOrEntry,
        /// Candidate intersection distance `t` supplied into a candidate body.
        T,
        /// D3D12 hit kind (`0xFE` front face, `0xFF` back face); preserved on miss.
        HitKind,
        /// Triangle barycentric coordinate `x`; preserved on miss.
        BaryI,
        /// Triangle barycentric coordinate `y`; preserved on miss.
        BaryJ,
        /// Candidate-loop pass counter (`0` when no pass cap or opaque).
        Count,
        /// Pass-cap hit sentinel (`0xFFFF_FFFF` when pass cap triggered `Abort()`, else `0`).
        CapFlag,
        /// Constant 32-bit immediate supplied into a candidate body (e.g. scalar mask constant).
        Const(u32),
        /// Current committed triangle `HitKind` (`0xFE` front, `0xFF` back, or `0` if uncommitted),
        /// supplied into a candidate body that inspects prior committed hit facing.
        CommittedHitKind,
    }

    impl self::Meaning {
        pub(in crate::emit) fn keeps_entry_on_miss(self) -> bool {
            matches!(
                self,
                Self::CommittedTOrEntry | Self::HitKind | Self::BaryI | Self::BaryJ
            )
        }

        pub(super) fn is_bvh_pointer(self) -> bool {
            matches!(self, Self::Hit | Self::Instance)
        }

        pub(super) const fn cache_tag(self) -> u64 {
            match self {
                Self::Hit => 0,
                Self::Instance => 1,
                Self::Zero => 2,
                Self::CommittedTOrEntry => 3,
                Self::T => 4,
                Self::HitKind => 5,
                Self::BaryI => 6,
                Self::BaryJ => 7,
                Self::Count => 8,
                Self::CapFlag => 9,
                Self::Const(k) => (10u64 << 32) | (k as u64),
                Self::CommittedHitKind => 11,
            }
        }
    }

    /// Console BVH structure field loaded through a node pointer.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Field {
        /// Instance +48: `InstanceID` in bits 0..24 (bits 24..32 unpopulated by DXIL).
        InstanceId = 0,
        /// Instance +52: hit-group contribution in bits 0..24 (bits 24..32 unpopulated).
        Contribution = 1,
        /// Instance +56/+60: BLAS base pointer used only as address seed (replaced by 0).
        Base = 2,
        /// Instance +112: `InstanceIndex`.
        InstanceIndex = 3,
        /// Triangle +48: `GeometryIndex << 8` (bit 0 opaque flag unpopulated).
        Geometry = 4,
        /// Triangle +52/+56: `PrimitiveIndex`.
        Primitive = 5,
    }

    impl self::Field {
        /// Register slot inside a query's 5-VGPR field bank (`None` for constant-zero `Base`).
        pub fn slot(self) -> Option<u8> {
            match self {
                Self::InstanceId => Some(0),
                Self::Contribution => Some(1),
                Self::InstanceIndex => Some(2),
                Self::Geometry => Some(3),
                Self::Primitive => Some(4),
                Self::Base => None,
            }
        }

        pub(super) fn unpopulated_bits(self) -> u32 {
            match self {
                Self::InstanceId | Self::Contribution => 0xFF00_0000,
                Self::Geometry => 0x0000_0001,
                Self::Base | Self::InstanceIndex | Self::Primitive => 0,
            }
        }

        pub(super) const fn cache_tag(self) -> u64 {
            self as u64
        }
    }

    /// Commit decision predicate evaluated against `Body::decision` at rejoin `J`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Commit {
        /// Commit when the decision VGPR equals this immediate.
        Eq(DecisionWord),
        /// Commit when the decision VGPR differs from this immediate.
        Ne(DecisionWord),
    }

    /// Candidate evaluation body kept verbatim inside the spliced `Proceed` loop.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct Body {
        pub c: ByteOffset,
        pub j: ByteOffset,
        pub decision: Vgpr,
        pub commit: CommitRule,
        pub abort_on_commit: bool,
        pub prelude: Vec<ByteOffset>,
        pub candidates: Vec<(IrReg, Meaning)>,
        pub loads: Vec<(ByteOffset, Field)>,
        pub descalarized_reads: Vec<ByteOffset>,
        pub nonuniform_loads: Vec<ByteOffset>,
    }

    /// Static table representation of [`Body`] for `sites/table.rs` const macros.
    #[derive(Debug)]
    pub(super) struct StaticBody {
        pub c: ByteOffset,
        pub j: ByteOffset,
        pub decision: Vgpr,
        pub commit: CommitRule,
        pub candidates: RegRoleSlice,
        pub loads: FieldLoadSlice,
    }

    impl StaticBody {
        pub(super) fn to_owned(&self) -> Body {
            Body {
                c: self.c,
                j: self.j,
                decision: self.decision,
                commit: self.commit,
                abort_on_commit: false,
                prelude: Vec::new(),
                candidates: self
                    .candidates
                    .iter()
                    .map(|&(v, m)| (IrReg::V(v), m))
                    .collect(),
                loads: self.loads.to_vec(),
                descalarized_reads: Vec::new(),
                nonuniform_loads: Vec::new(),
            }
        }
    }

    /// Source of the ray query's `t_min` bound.
    #[derive(Debug, Clone, Copy)]
    pub enum Tmin {
        /// Compile-time constant `t_min`.
        Const(RayBound),
        /// Entry-time VGPR read unmodified at triangle test offset `test`.
        Reg { reg: Vgpr, test: ByteOffset },
    }

    impl PartialEq for Tmin {
        fn eq(&self, other: &Self) -> bool {
            match (*self, *other) {
                (Self::Const(a), Self::Const(b)) => a.to_bits() == b.to_bits(),
                (Self::Reg { reg: ra, test: ta }, Self::Reg { reg: rb, test: tb }) => {
                    ra == rb && ta == tb
                }
                _ => false,
            }
        }
    }

    impl Eq for Tmin {}

    /// Complete descriptor of one replaceable BVH walk site (catalog or `bvh_auto`).
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct Site {
        pub entry: ByteOffset,
        pub exit: ByteOffset,
        pub test: ByteOffset,
        pub bottom: Option<ByteOffset>,
        pub ray: [Vgpr; 7],
        pub view: ByteOffset,
        pub roots: Vec<ByteOffset>,
        pub flags: FlagsSpec,
        pub mask: ValSrc,
        pub tmin: TminSpec,
        pub pass_cap: Option<PassCap>,
        pub commit_all_candidates: bool,
        pub outputs: Vec<(Vgpr, Meaning)>,
        pub loads: Vec<(ByteOffset, Field)>,
        pub body: Option<CandidateBody>,
        /// Symmetric legacy mate, or self-linked leader shared by all chain members.
        pub pair: Option<SiteIndex>,
        /// Base VGPR of the 22-VGPR triangle-position bank (`valid`, `v0..v2`, `3x4` matrix)
        /// populated when this site feeds a recognized [`super::positions_gadget::PositionGadget`].
        pub pos_bank: Option<Vgpr>,
        /// True when `view` loads a dynamic TLAS descriptor from `RootType::ResourceHeap`
        /// instead of a static 32-byte-aligned `RootType::Table` slot.
        pub heap_tlas: bool,
    }

    /// Static table representation of [`Site`] for `sites/table.rs` const macros.
    #[derive(Debug)]
    pub(super) struct StaticSite {
        pub entry: ByteOffset,
        pub exit: ByteOffset,
        pub test: ByteOffset,
        pub bottom: Option<ByteOffset>,
        pub ray: [Vgpr; 7],
        pub view: ByteOffset,
        pub roots: &'static [ByteOffset],
        pub flags: u32,
        pub mask: InstanceMask,
        pub tmin: TminSpec,
        pub outputs: RegRoleSlice,
        pub loads: FieldLoadSlice,
        pub body: Option<StaticBody>,
        pub pair: Option<SiteIndex>,
    }

    impl StaticSite {
        #[allow(clippy::too_many_arguments)]
        pub(super) const fn build(
            entry: ByteOffset,
            exit: ByteOffset,
            test: ByteOffset,
            bottom: Option<ByteOffset>,
            ray: [Vgpr; 7],
            view: ByteOffset,
            roots: &'static [ByteOffset],
            flags: u32,
            mask: InstanceMask,
            tmin: TminSpec,
            outputs: RegRoleSlice,
            loads: FieldLoadSlice,
            body: Option<StaticBody>,
            pair: Option<SiteIndex>,
        ) -> Self {
            Self {
                entry,
                exit,
                test,
                bottom,
                ray,
                view,
                roots,
                flags,
                mask,
                tmin,
                outputs,
                loads,
                body,
                pair,
            }
        }

        pub(super) fn to_owned(&self) -> Site {
            Site {
                entry: self.entry,
                exit: self.exit,
                test: self.test,
                bottom: self.bottom,
                ray: self.ray,
                view: self.view,
                roots: self.roots.to_vec(),
                flags: FlagsSpec::fixed(self.flags),
                mask: ValSrc::Const(self.mask),
                tmin: self.tmin,
                pass_cap: None,
                commit_all_candidates: false,
                outputs: self.outputs.to_vec(),
                loads: self.loads.to_vec(),
                body: self.body.as_ref().map(StaticBody::to_owned),
                pair: self.pair,
                pos_bank: None,
                heap_tlas: false,
            }
        }
    }

    impl self::Site {
        /// True when the site exposes `CommittedRayT` through an output VGPR.
        pub fn needs_t(&self) -> bool {
            self.outputs
                .iter()
                .any(|&(_, role)| role == Meaning::CommittedTOrEntry)
        }

        /// True when an opaque site needs full guarded committed triangle-hit getters.
        pub fn needs_rich_committed(&self) -> bool {
            !self.loads.is_empty()
                || self.outputs.iter().any(|&(_, role)| {
                    matches!(role, Meaning::HitKind | Meaning::BaryI | Meaning::BaryJ)
                })
        }

        pub(super) fn output_role(&self, reg: IrReg) -> Option<Meaning> {
            let IrReg::V(vgpr) = reg else {
                return None;
            };
            self.outputs
                .iter()
                .find_map(|&(r, role)| (r == vgpr).then_some(role))
        }

        pub(super) fn has_output(&self, reg: IrReg) -> bool {
            self.output_role(reg).is_some()
        }

        pub(super) fn has_candidate(&self, reg: IrReg) -> bool {
            let Some(body) = &self.body else {
                return false;
            };
            body.candidates.iter().any(|&(r, _)| r == reg)
        }

        pub(super) fn ray_inputs(&self) -> Vec<IrReg> {
            let mut out: Vec<IrReg> = self.ray.iter().map(|&v| IrReg::V(v)).collect();
            if let Tmin::Reg { reg: tmin_v, .. } = self.tmin {
                out.push(IrReg::V(tmin_v));
            }
            if let Some(reg) = self.flags.dynamic.and_then(ValSrc::reg) {
                out.push(reg);
            }
            if let Some(reg) = self.mask.reg() {
                out.push(reg);
            }
            if let Some(reg) = self.pass_cap.and_then(|c| c.limit.reg()) {
                out.push(reg);
            }
            dedup_regs(out)
        }

        pub(super) fn preserved_outputs(&self) -> Vec<IrReg> {
            self.outputs
                .iter()
                .filter_map(|&(v, role)| role.keeps_entry_on_miss().then_some(IrReg::V(v)))
                .collect()
        }

        pub(super) fn query_inputs(&self) -> Vec<IrReg> {
            let mut combined = self.ray_inputs();
            combined.extend(self.preserved_outputs());
            dedup_regs(combined)
        }
    }

    /// Active ray-query site metadata attached to a substituted [`crate::ir::Program`].
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ActiveSites {
        pub base_ordinal: u32,
        pub is_cataloged: bool,
        pub sites: Vec<Site>,
        pub distinct_views: Vec<ByteOffset>,
        pub heap_views: Vec<ByteOffset>,
        pub(in crate::emit) view_bindings: Vec<(crate::emit::b2_chain::ViewKey, u32)>,
        pub descalarized_reads: Vec<ByteOffset>,
        pub nonuniform_loads: Vec<ByteOffset>,
        pub lds_init: Option<LdsInit>,
    }

    impl ActiveSites {
        pub fn new(
            base_ordinal: u32,
            is_cataloged: bool,
            sites: Vec<Site>,
            lds_init: Option<LdsInit>,
        ) -> Self {
            let mut distinct_views = Vec::new();
            let mut heap_views = Vec::new();
            let mut descalarized_reads = Vec::new();
            let mut nonuniform_loads = Vec::new();
            for s in &sites {
                if s.heap_tlas {
                    if !heap_views.contains(&s.view) {
                        heap_views.push(s.view);
                    }
                } else if !distinct_views.contains(&s.view) {
                    distinct_views.push(s.view);
                }
                if let Some(cb) = &s.body {
                    for &off in &cb.descalarized_reads {
                        if !descalarized_reads.contains(&off) {
                            descalarized_reads.push(off);
                        }
                    }
                    for &off in &cb.nonuniform_loads {
                        if !nonuniform_loads.contains(&off) {
                            nonuniform_loads.push(off);
                        }
                    }
                }
            }
            Self {
                base_ordinal,
                is_cataloged,
                sites,
                distinct_views,
                heap_views,
                view_bindings: Vec::new(),
                descalarized_reads,
                nonuniform_loads,
                lds_init,
            }
        }

        pub fn site(&self, ordinal: u32) -> Option<&Site> {
            let idx = ordinal.checked_sub(self.base_ordinal)? as usize;
            self.sites.get(idx)
        }

        pub fn view_slot(&self, ordinal: u32) -> Option<u32> {
            let desc = self.site(ordinal)?;
            if desc.heap_tlas {
                return None;
            }
            let i = self
                .distinct_views
                .iter()
                .position(|&off| off == desc.view)?;
            if self.view_bindings.is_empty() {
                Some(i as u32)
            } else {
                self.view_bindings.get(i).map(|&(_, slot)| slot)
            }
        }

        #[inline]
        pub fn is_tlas_view(&self, offset: usize) -> bool {
            self.distinct_views.contains(&offset) || self.heap_views.contains(&offset)
        }

        #[inline]
        pub fn is_descalarized_read(&self, offset: usize) -> bool {
            self.descalarized_reads.contains(&offset)
        }

        #[inline]
        pub fn is_nonuniform_load(&self, offset: usize) -> bool {
            self.nonuniform_loads.contains(&offset)
        }
    }

    pub(super) struct ProgramEntry {
        pub shader_hash: u64,
        pub trace_sites: &'static [StaticSite],
    }

    /// Deduplicates `regs` while preserving first-seen order.
    pub(super) fn dedup_regs(regs: Vec<IrReg>) -> Vec<IrReg> {
        let mut unique = Vec::with_capacity(regs.len());
        for reg in regs {
            if !unique.contains(&reg) {
                unique.push(reg);
            }
        }
        unique
    }
}

/// Static catalog inclusion (`sites/table.rs`), declarative site-entry macros,
/// host lookup functions, and canonical cache-digest encoding.
mod catalog {
    use std::sync::OnceLock;

    use super::layout::{
        RF_ACCEPT_FIRST_HIT, RF_CULL_BACK, RF_CULL_FRONT, RF_FORCE_NON_OPAQUE, RF_FORCE_OPAQUE,
    };
    use super::schema::{Commit, Field, Meaning, ProgramEntry, Site, StaticBody, StaticSite, Tmin};

    macro_rules! rt_role {
        (Hit) => {
            Meaning::Hit
        };
        (Inst) => {
            Meaning::Instance
        };
        (Zero) => {
            Meaning::Zero
        };
        (TMax) => {
            Meaning::CommittedTOrEntry
        };
        (CandT) => {
            Meaning::T
        };
        (Kind) => {
            Meaning::HitKind
        };
        (BaryI) => {
            Meaning::BaryI
        };
        (BaryJ) => {
            Meaning::BaryJ
        };
    }

    macro_rules! rt_field {
        (InstId) => {
            Field::InstanceId
        };
        (Contrib) => {
            Field::Contribution
        };
        (Base) => {
            Field::Base
        };
        (InstIdx) => {
            Field::InstanceIndex
        };
        (Geom) => {
            Field::Geometry
        };
        (Prim) => {
            Field::Primitive
        };
    }

    macro_rules! rt_tmin {
        (fixed($val:expr)) => {
            Tmin::Const($val)
        };
        (vgpr($reg:expr, $test:expr)) => {
            Tmin::Reg {
                reg: $reg,
                test: $test,
            }
        };
    }

    macro_rules! rt_commit {
        (eq, $val:expr) => {
            Commit::Eq($val)
        };
        (ne, $val:expr) => {
            Commit::Ne($val)
        };
    }

    macro_rules! rt_link {
        (solo) => {
            None
        };
        (pair($idx:expr)) => {
            Some($idx)
        };
    }

    macro_rules! rt_opaque_bvh64 {
        (
            span: $entry:expr => $exit:expr, bvh: $test:expr,
            ray: tmax($rt:expr), orig($ox:expr, $oy:expr, $oz:expr), dir($dx:expr, $dy:expr, $dz:expr),
            tlas: $view:expr, roots: [ $( $root:expr ),* $(,)? ],
            flags: $flags:expr, mask: $mask:expr, tmin: $tk:ident( $( $ta:expr ),+ ),
            out: [ $( $or:expr => $om:ident ),* $(,)? ] $(,)?
        ) => {
            StaticSite::build(
                $entry, $exit, $test, None,
                [$rt, $ox, $oy, $oz, $dx, $dy, $dz],
                $view, &[ $( $root ),* ],
                $flags, $mask, rt_tmin!($tk( $( $ta ),+ )),
                &[ $( ($or, rt_role!($om)) ),* ],
                &[], None, None,
            )
        };
    }

    macro_rules! rt_opaque_bvh32 {
        (
            span: $entry:expr => $exit:expr, top: $test:expr, bottom: $bottom:expr,
            ray: tmax($rt:expr), orig($ox:expr, $oy:expr, $oz:expr), dir($dx:expr, $dy:expr, $dz:expr),
            tlas: $view:expr, roots: [ $( $root:expr ),* $(,)? ],
            flags: $flags:expr, mask: $mask:expr, tmin: $tk:ident( $( $ta:expr ),+ ),
            out: [ $( $or:expr => $om:ident ),* $(,)? ] $(,)?
        ) => {
            StaticSite::build(
                $entry, $exit, $test, Some($bottom),
                [$rt, $ox, $oy, $oz, $dx, $dy, $dz],
                $view, &[ $( $root ),* ],
                $flags, $mask, rt_tmin!($tk( $( $ta ),+ )),
                &[ $( ($or, rt_role!($om)) ),* ],
                &[], None, None,
            )
        };
    }

    macro_rules! rt_alpha_bvh64 {
        (
            span: $entry:expr => $exit:expr, bvh: $test:expr,
            ray: tmax($rt:expr), orig($ox:expr, $oy:expr, $oz:expr), dir($dx:expr, $dy:expr, $dz:expr),
            tlas: $view:expr, roots: [ $( $root:expr ),* $(,)? ],
            flags: $flags:expr, mask: $mask:expr,
            out: [ $( $or:expr => $om:ident ),* $(,)? ],
            committed_loads: [ $( $lo:expr => $lf:ident ),* $(,)? ],
            loop_body: $c:expr => $j:expr, commit: $ck:ident($dec:expr, $cval:expr),
            cand: [ $( $cr:expr => $cm:ident ),* $(,)? ],
            cand_loads: [ $( $blo:expr => $blf:ident ),* $(,)? ],
            link: $lk:ident $( ( $li:expr ) )? $(,)?
        ) => {
            StaticSite::build(
                $entry, $exit, $test, None,
                [$rt, $ox, $oy, $oz, $dx, $dy, $dz],
                $view, &[ $( $root ),* ],
                $flags, $mask, Tmin::Const(0.0),
                &[ $( ($or, rt_role!($om)) ),* ],
                &[ $( ($lo, rt_field!($lf)) ),* ],
                Some(StaticBody {
                    c: $c, j: $j, decision: $dec,
                    commit: rt_commit!($ck, $cval),
                    candidates: &[ $( ($cr, rt_role!($cm)) ),* ],
                    loads: &[ $( ($blo, rt_field!($blf)) ),* ],
                }),
                rt_link!($lk $( ( $li ) )?),
            )
        };
    }

    macro_rules! rt_shader {
        ($hash:expr => [ $( $site:expr ),* $(,)? ]) => {
            ProgramEntry { shader_hash: $hash, trace_sites: &[ $( $site ),* ] }
        };
    }

    pub(super) const SITE_CATALOG: &[ProgramEntry] = include!("sites/table.rs");

    /// Number of shaders registered in the substitution catalog.
    pub const PROGRAMS: usize = SITE_CATALOG.len();

    /// Resolves global site ordinal `ordinal` to `(shader_hash, site_idx, site_count, entry_off)`.
    pub fn counter_site(ordinal: usize) -> Option<(u64, usize, usize, usize)> {
        let mut cursor = ordinal;
        for entry in SITE_CATALOG {
            let count = entry.trace_sites.len();
            if cursor < count {
                let target = &entry.trace_sites[cursor];
                return Some((entry.shader_hash, cursor, count, target.entry));
            }
            cursor -= count;
        }
        None
    }

    /// True if global site ordinal `ordinal` owns a non-opaque candidate body.
    pub fn has_body(ordinal: usize) -> bool {
        u32::try_from(ordinal)
            .ok()
            .and_then(site)
            .is_some_and(|desc| desc.body.is_some())
    }

    /// Total cataloged walk sites across all registered shaders.
    pub fn sites_listed() -> usize {
        SITE_CATALOG.iter().map(|e| e.trace_sites.len()).sum()
    }

    /// True when `shader_hash` appears in the substitution catalog.
    pub fn listed(shader_hash: u64) -> bool {
        find_program(shader_hash).is_some()
    }

    /// True when `shader_hash` has at least one candidate-body site.
    pub fn has_bodies(shader_hash: u64) -> bool {
        find_program(shader_hash)
            .is_some_and(|entry| entry.trace_sites.iter().any(|desc| desc.body.is_some()))
    }

    /// Table index (`0..PROGRAMS`) of `shader_hash`.
    pub fn program(shader_hash: u64) -> Option<usize> {
        SITE_CATALOG
            .iter()
            .position(|entry| entry.shader_hash == shader_hash)
    }

    /// Shader hash at catalog index `table_idx`.
    pub fn program_hash(table_idx: usize) -> Option<u64> {
        SITE_CATALOG.get(table_idx).map(|entry| entry.shader_hash)
    }

    /// Owned copy of [`SITE_CATALOG`] sites flattened in global ordinal order.
    fn owned_catalog_sites() -> &'static [Site] {
        static CACHE: OnceLock<Vec<Site>> = OnceLock::new();
        CACHE.get_or_init(|| {
            SITE_CATALOG
                .iter()
                .flat_map(|entry| entry.trace_sites.iter().map(StaticSite::to_owned))
                .collect()
        })
    }

    /// Resolves global site ordinal `ordinal` to its static descriptor.
    pub fn site(ordinal: u32) -> Option<&'static Site> {
        owned_catalog_sites().get(ordinal as usize)
    }

    /// Host TLAS view slot index (`0..RTAS_VIEWS`) for global site ordinal `ordinal`.
    pub fn view_slot(ordinal: u32) -> Option<u32> {
        let mut base = 0u32;
        for entry in SITE_CATALOG {
            let len = entry.trace_sites.len() as u32;
            if ordinal < base + len {
                let local_idx = (ordinal - base) as usize;
                let views = distinct_static_view_offsets(entry.trace_sites);
                let view_off = entry.trace_sites[local_idx].view;
                return views
                    .iter()
                    .position(|&off| off == view_off)
                    .map(|i| i as u32);
            }
            base += len;
        }
        None
    }

    pub(super) fn find_program(shader_hash: u64) -> Option<&'static ProgramEntry> {
        SITE_CATALOG
            .iter()
            .find(|entry| entry.shader_hash == shader_hash)
    }

    fn distinct_static_view_offsets(trace_sites: &[StaticSite]) -> Vec<usize> {
        let mut distinct_views = Vec::new();
        for desc in trace_sites {
            if !distinct_views.contains(&desc.view) {
                distinct_views.push(desc.view);
            }
        }
        distinct_views
    }

    pub(super) fn distinct_view_offsets(trace_sites: &[Site]) -> Vec<usize> {
        let mut distinct_views = Vec::new();
        for desc in trace_sites {
            if !desc.heap_tlas && !distinct_views.contains(&desc.view) {
                distinct_views.push(desc.view);
            }
        }
        distinct_views
    }

    pub(super) fn program_base_ordinal(shader_hash: u64) -> u32 {
        let mut base_ordinal = 0u32;
        for entry in SITE_CATALOG {
            if entry.shader_hash == shader_hash {
                break;
            }
            base_ordinal += entry.trace_sites.len() as u32;
        }
        base_ordinal
    }

    /// Canonical BLAKE3 digest feed under section tag `7` for `emit::by_hash::rules_for`.
    pub(in crate::emit) fn feed(shader_hash: u64, sink: &mut crate::emit::by_hash::Feed) -> bool {
        let Some(entry) = find_program(shader_hash) else {
            return false;
        };
        const SITES_SECTION_TAG: u64 = 7;
        sink.u64(SITES_SECTION_TAG);
        sink.list(entry.trace_sites, encode_site_entry);
        if super::layout::counted() {
            sink.u32(program_base_ordinal(shader_hash));
        }
        true
    }

    fn encode_opt_offset(sink: &mut crate::emit::by_hash::Feed, maybe_off: Option<usize>) {
        match maybe_off {
            Some(off) => {
                sink.u64(1);
                sink.usize(off);
            }
            None => sink.u64(0),
        }
    }

    fn encode_tagged_u32(sink: &mut crate::emit::by_hash::Feed, discriminant: u64, payload: u32) {
        sink.u64(discriminant);
        sink.u32(payload);
    }

    fn encode_site_entry(sink: &mut crate::emit::by_hash::Feed, desc: &StaticSite) {
        sink.usize(desc.entry);
        sink.usize(desc.exit);
        sink.usize(desc.test);
        encode_opt_offset(sink, desc.bottom);
        sink.list(&desc.ray, |enc, &vgpr| enc.u8(vgpr));
        sink.usize(desc.view);
        sink.list(desc.roots, |enc, &off| enc.usize(off));
        sink.u32(desc.flags);
        sink.u32(desc.mask);
        match desc.tmin {
            Tmin::Const(bound) => encode_tagged_u32(sink, 0, bound.to_bits()),
            Tmin::Reg {
                reg: tmin_reg,
                test: test_off,
            } => {
                sink.u64(1);
                sink.u8(tmin_reg);
                sink.usize(test_off);
            }
        }
        sink.list(desc.outputs, |enc, &(vgpr, role)| {
            enc.u8(vgpr);
            enc.u64(role.cache_tag());
        });
        sink.list(desc.loads, |enc, &(off, fld)| {
            enc.usize(off);
            enc.u64(fld.cache_tag());
        });
        match &desc.body {
            Some(cb) => {
                sink.u64(1);
                sink.usize(cb.c);
                sink.usize(cb.j);
                sink.u8(cb.decision);
                match cb.commit {
                    Commit::Eq(expected) => encode_tagged_u32(sink, 0, expected),
                    Commit::Ne(rejected) => encode_tagged_u32(sink, 1, rejected),
                }
                sink.list(cb.candidates, |enc, &(vgpr, role)| {
                    enc.u8(vgpr);
                    enc.u64(role.cache_tag());
                });
                sink.list(cb.loads, |enc, &(off, fld)| {
                    enc.usize(off);
                    enc.u64(fld.cache_tag());
                });
            }
            None => sink.u64(0),
        }
        encode_opt_offset(sink, desc.pair);
    }
}

/// Synthetic 6-word marker instructions inserted into SSA IR by `rewrite` and
/// lowered to DXIL `RayQuery` intrinsics by `emit::rayquery`.
mod marker {
    use crate::gfx10::{Encoding, Instruction};
    use crate::ir::{EXEC, Inst, NONE, Reg};

    use super::catalog::site;
    use super::layout::{CANDIDATE_FIELDS, CAP_FLAG, FIELD_REGS, PASS_COUNT, POS_REGS, PROCEED};
    use super::schema::{ActiveSites, Site, Vgpr, dedup_regs};

    pub type PhaseKind = Kind;
    pub type SiteOrdinal = u32;

    /// Execution phase encoded inside a [`Synthetic`] marker instruction.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Kind {
        // synthetic ray-query execution phase
        Query = 0,
        Init = 1,
        Trace = 2,
        Proceed = 3,
        Candidate = 4,
        Commit = 5,
        Committed = 6,
        PosInit = 7,
    }

    impl Kind {
        const TABLE: [Self; 8] = [
            Self::Query,
            Self::Init,
            Self::Trace,
            Self::Proceed,
            Self::Candidate,
            Self::Commit,
            Self::Committed,
            Self::PosInit,
        ];

        const fn tag(self) -> u32 {
            self as u32
        }

        fn decode(raw: u32) -> Option<Self> {
            Self::TABLE.get(raw as usize).copied()
        }
    }

    const MARKER_VNOP: u32 = 0x7E00_0000;
    const MARKER_MAGIC: u32 = 0x5254_4851;

    /// Decoded synthetic ray-query instruction bound to global site ordinal `site`.
    #[derive(Debug, Clone, Copy)]
    pub struct Synthetic {
        pub kind: PhaseKind,
        pub site: SiteOrdinal,
        pub spare: Vgpr,
        pub fields: Vgpr,
    }

    impl self::Synthetic {
        /// Decodes a synthetic marker if `inst` carries the 6-word `RTHQ` tag.
        pub fn of(inst: &Instruction) -> Option<Self> {
            let [
                MARKER_VNOP,
                MARKER_MAGIC,
                raw_kind,
                ordinal,
                spare_base,
                field_base,
            ] = *inst.words.as_slice()
            else {
                return None;
            };
            Some(Self {
                kind: Kind::decode(raw_kind)?,
                site: ordinal,
                spare: spare_base as Vgpr,
                fields: field_base as Vgpr,
            })
        }

        /// VGPR holding the per-lane `Proceed` continuation flag.
        pub fn proceed(self) -> Reg {
            Reg::V(self.spare + PROCEED)
        }

        /// VGPR holding the per-lane candidate pass counter (`PassCap`).
        pub fn pass_count(self) -> Reg {
            Reg::V(self.spare + PASS_COUNT)
        }

        /// VGPR holding the per-lane pass-cap hit flag (`0xFFFF_FFFF` or `0`).
        pub fn cap_flag(self) -> Reg {
            Reg::V(self.spare + CAP_FLAG)
        }

        /// VGPR bank holding the 5 candidate-hit BVH fields in `Field::slot` order.
        pub fn candidate_fields(self) -> Vec<Reg> {
            (0..FIELD_REGS)
                .map(|slot| Reg::V(self.spare + CANDIDATE_FIELDS + slot))
                .collect()
        }

        /// VGPR bank holding the 5 committed-hit BVH fields in `Field::slot` order.
        pub fn committed_fields(self) -> Vec<Reg> {
            (0..FIELD_REGS)
                .map(|slot| Reg::V(self.fields + slot))
                .collect()
        }

        /// VGPR bank holding the 22 triangle-position words (`valid`, `v0..v2`, `3x4` matrix).
        pub fn pos_regs(base: u8) -> impl Iterator<Item = Reg> {
            (0..POS_REGS).map(move |slot| Reg::V(base + slot))
        }

        /// True operand reads excluding old-value preservation of destination VGPRs.
        pub fn operand_reads_in(self, active: Option<&ActiveSites>, lane_dwords: u8) -> Vec<Reg> {
            let Some(desc) = active
                .and_then(|a| a.site(self.site))
                .or_else(|| site(self.site))
            else {
                return Vec::new();
            };
            self.operand_reads_for(desc, lane_dwords)
        }

        pub fn operand_reads_for(self, desc: &Site, lane_dwords: u8) -> Vec<Reg> {
            let exec_dwords = (0..lane_dwords).map(|w| Reg::S(EXEC + w));
            let has_cap = desc.pass_cap.is_some();
            match self.kind {
                Kind::Query => {
                    let mut out = desc.query_inputs();
                    if self.chained() {
                        out.extend(self.state());
                    }
                    if let Some(pos) = desc.pos_bank {
                        out.extend(Self::pos_regs(pos));
                    }
                    dedup_regs(out.into_iter().chain(exec_dwords).collect())
                }
                Kind::Init | Kind::PosInit => Vec::with_capacity(0),
                Kind::Trace => {
                    dedup_regs(desc.ray_inputs().into_iter().chain(exec_dwords).collect())
                }
                Kind::Proceed => {
                    let mut out: Vec<Reg> = exec_dwords.collect();
                    if has_cap {
                        out.push(self.pass_count());
                        out.push(self.cap_flag());
                    }
                    dedup_regs(out)
                }
                Kind::Candidate => exec_dwords.collect(),
                Kind::Commit => dedup_regs(
                    desc.body
                        .as_ref()
                        .map(|cb| Reg::V(cb.decision))
                        .into_iter()
                        .chain(exec_dwords)
                        .collect(),
                ),
                Kind::Committed => {
                    let mut out: Vec<Reg> = desc
                        .preserved_outputs()
                        .into_iter()
                        .chain(exec_dwords)
                        .collect();
                    if self.chained() {
                        out.extend(self.state());
                    }
                    if let Some(pos) = desc.pos_bank {
                        out.extend(Self::pos_regs(pos));
                    }
                    if has_cap {
                        out.push(self.pass_count());
                        out.push(self.cap_flag());
                    }
                    dedup_regs(out)
                }
            }
        }

        /// Full IR `(reads, writes)` sets, including old-value reads on predicated VGPR writes.
        pub fn effects_for(self, desc: &Site, lane_dwords: u8) -> (Vec<Reg>, Vec<Reg>) {
            let out_regs: Vec<Reg> = desc.outputs.iter().map(|&(v, _)| Reg::V(v)).collect();
            let with_vgpr_dst_reads = |dst: &[Reg]| -> Vec<Reg> {
                let mut combined = self.operand_reads_for(desc, lane_dwords);
                combined.extend(dst.iter().copied().filter(|r| matches!(r, Reg::V(_))));
                combined
            };
            let has_cap = desc.pass_cap.is_some();
            let (read_list, write_list) = match self.kind {
                Kind::Query => {
                    let mut dst = out_regs;
                    if self.chained() || !desc.loads.is_empty() {
                        dst.extend(self.state());
                    }
                    if let Some(pos) = desc.pos_bank {
                        dst.extend(Self::pos_regs(pos));
                    }
                    (with_vgpr_dst_reads(&dst), dst)
                }
                Kind::Init => (Vec::new(), self.init_regs().collect()),
                Kind::PosInit => (Vec::new(), Self::pos_regs(self.spare).collect()),
                Kind::Trace => {
                    if has_cap {
                        let dst = vec![self.pass_count(), self.cap_flag()];
                        (with_vgpr_dst_reads(&dst), dst)
                    } else {
                        (self.operand_reads_for(desc, lane_dwords), Vec::new())
                    }
                }
                Kind::Commit => (self.operand_reads_for(desc, lane_dwords), Vec::new()),
                Kind::Proceed => {
                    let mut dst = vec![self.proceed()];
                    if has_cap {
                        dst.push(self.pass_count());
                        dst.push(self.cap_flag());
                    }
                    (with_vgpr_dst_reads(&dst), dst)
                }
                Kind::Candidate => {
                    let mut dst: Vec<Reg> = desc
                        .body
                        .iter()
                        .flat_map(|cb| cb.candidates.iter().map(|&(r, _)| r))
                        .collect();
                    dst.extend(self.candidate_fields());
                    (with_vgpr_dst_reads(&dst), dst)
                }
                Kind::Committed => {
                    let mut dst = out_regs;
                    dst.extend(self.state());
                    if let Some(pos) = desc.pos_bank {
                        dst.extend(Self::pos_regs(pos));
                    }
                    (with_vgpr_dst_reads(&dst), dst)
                }
            };
            (dedup_regs(read_list), write_list)
        }

        pub(super) fn into_ir_inst_for(self, desc: &Site, offset: usize, wave64: bool) -> Inst {
            let payload = vec![
                MARKER_VNOP,
                MARKER_MAGIC,
                self.kind.tag(),
                self.site,
                u32::from(self.spare),
                u32::from(self.fields),
            ];
            let machine = Instruction {
                offset,
                encoding: Encoding::Vop1,
                opcode: 0,
                words: payload,
            };
            let decoded_fields = machine.fields(wave64);
            let lane_dwords = 1 + u8::from(wave64);
            let (read_regs, write_regs) = self.effects_for(desc, lane_dwords);
            let reads = read_regs.into_iter().map(|r| (r, NONE)).collect();
            let writes = write_regs.into_iter().map(|r| (r, NONE)).collect();
            Inst {
                machine,
                fields: decoded_fields,
                reads,
                writes,
            }
        }
    }
}

/// BDD lane-condition tracker specialized with proven waterfall loop predicates
/// and natural-loop / walk-atom existential quantification.
mod lane_bdd {
    use std::collections::{BTreeMap, HashMap, HashSet};

    use crate::gfx10::Fields;
    use crate::ir::{EXEC, Exit, Inst, Phi, Program, Reg, Value};
    use crate::resource::Resources;
    use crate::structure::{Atom, Bool, Bools, LaneExit, Structured};

    pub(super) const BDD_OVERFLOW_MSG: &str = "lane-condition BDD capacity exceeded";
    /// A shuffle ignores the reader's lane guard, but still has a real
    /// originating block. Do not conflate reads from unrelated walk bodies.
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    pub(super) struct ReadAt {
        pub block: usize,
        pub cross_lane: bool,
    }

    impl ReadAt {
        pub(super) fn local(block: usize) -> Self {
            Self {
                block,
                cross_lane: false,
            }
        }
    }

    pub(super) type ReadMap = BTreeMap<ReadAt, Bool>;
    pub(super) type LiveMap = BTreeMap<Reg, ReadMap>;

    /// Returns destination VGPRs whose pre-existing lane bits survive inside `inst`
    /// (FMA/dot accumulators, `v_writelane_b32`, partial/SDWA writes, `_d16` loads).
    pub(super) fn preserved_prior_vgprs(inst: &Inst) -> Vec<Reg> {
        let mnemonic = inst.name();
        let keeps_prior = match &inst.fields {
            Fields::Valu(valu) => {
                let partial_write = match valu.sdwa {
                    Some(sdwa) => sdwa.dst_sel < 6 && sdwa.dst_unused == 2,
                    None => crate::emit::made::partial(mnemonic),
                };
                mnemonic.contains("mac_")
                    || (mnemonic.starts_with("v_dot") && mnemonic.contains("c_"))
                    || mnemonic == "v_writelane_b32"
                    || partial_write
            }
            _ => {
                (mnemonic.contains("load") || mnemonic.contains("read"))
                    && (mnemonic.ends_with("_d16") || mnemonic.ends_with("_d16_hi"))
            }
        };
        if !keeps_prior {
            return Vec::new();
        }
        inst.writes
            .iter()
            .filter_map(|&(reg, _)| matches!(reg, Reg::V(_)).then_some(reg))
            .collect()
    }

    /// True if `inst` observes VGPR lanes other than its own (excluding proven waterfall
    /// `v_readfirstlane` ops that lowering keeps lane-private).
    pub(super) fn reads_other_lanes(inst: &Inst, own_reads: &HashSet<Value>) -> bool {
        let mnemonic = inst.name();
        match &inst.fields {
            Fields::Valu(valu) => {
                let dpp = valu.dpp.is_some();
                let lane_op = mnemonic.starts_with("v_readlane")
                    || mnemonic.starts_with("v_permlane")
                    || (mnemonic.starts_with("v_readfirstlane")
                        && !inst.writes.iter().any(|&(_, v)| own_reads.contains(&v)));
                dpp || lane_op
            }
            Fields::Ds { .. } => {
                matches!(
                    mnemonic,
                    "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32"
                )
            }
            _ => false,
        }
    }

    pub(super) struct LaneTracker<'a> {
        prog: &'a Program,
        pub(super) bdd: Bools,
        pub rpo_pos: Vec<usize>,
        pub in_edges: Vec<Vec<(usize, bool)>>,
        loop_rpo_sets: HashMap<usize, Vec<bool>>,
        enclosing_loops: Vec<Vec<usize>>,
        mask_joins: Vec<Vec<(Bool, Vec<Bool>)>>,
        pub inst_guards: Vec<Vec<Option<Bool>>>,
        pub blk_reach: Vec<Bool>,
        branch_cond: Vec<Option<Bool>>,
        pub val_def_blk: HashMap<Value, usize>,
        pub proven_own_reads: HashSet<Value>,
        pub fresh_broadcasts: HashSet<(usize, usize)>,
        /// Unguarded `v_readlane_b32` ops whose lane selector is `s_ff1(exec)` or
        /// `s_ff1(entry_exec & exec)`, proven to read only an active lane (`blk_reach[b]`).
        pub active_lane_reads: HashSet<(usize, usize)>,
        /// Per counted scalar loop header `hdr`, VGPRs proven unconditionally overwritten
        /// on an executed iteration by an unguarded self-select (`v_cndmask_b32 v, v, val, mask`)
        /// with no non-self-select reads inside the loop.
        pub loop_guaranteed_kills: HashMap<usize, HashSet<Reg>>,
        pub blk_walk_owner: Vec<Option<usize>>,
        walk_rpo_sets: Vec<Vec<bool>>,
    }

    impl<'a> LaneTracker<'a> {
        pub(super) fn build(
            prog: &'a Program,
            st: &Structured,
            res: Option<&Resources>,
            extra_own_reads: &HashSet<Value>,
            pos_gadgets: &[crate::emit::positions_gadget::PositionGadget],
        ) -> Result<Self, String> {
            let mut bdd = st.bools.clone();
            let mut proven_vars = HashSet::new();
            let mut proven_own_reads = extra_own_reads.clone();

            if let Some(resources) = res {
                proven_own_reads.extend(resources.waterfall.reads.iter().copied());
                for &(blk, inst_i) in &resources.waterfall.compares {
                    let inst = &prog.blocks[blk].insts[inst_i];
                    let mask_val = if inst.name().starts_with("v_cmpx") {
                        let exec_reg = Reg::S(EXEC);
                        inst.write(exec_reg)
                    } else {
                        inst.writes
                            .iter()
                            .find_map(|&(r, v)| matches!(r, Reg::S(_)).then_some(v))
                    };
                    if let Some(v) = mask_val {
                        proven_vars.insert(Atom::Lane(v));
                    }
                }
            }

            let mut memo = HashMap::new();
            let mut fold_proven = |table: &mut Bools, cond: Bool| -> Bool {
                crate::emit::b2_chain::fold_proven(table, cond, &proven_vars, &mut memo)
            };

            let inst_guards: Vec<Vec<Option<Bool>>> = st
                .guards
                .iter()
                .map(|per_blk| {
                    per_blk
                        .iter()
                        .map(|opt_g| opt_g.map(|c| fold_proven(&mut bdd, c)))
                        .collect()
                })
                .collect();
            let blk_reach: Vec<Bool> = st.reach.iter().map(|&r| fold_proven(&mut bdd, r)).collect();
            let branch_cond = st
                .exits
                .iter()
                .map(|exit| match *exit {
                    LaneExit::Branch { when, .. } => Some(fold_proven(&mut bdd, when)),
                    _ => None,
                })
                .collect();

            let block_count = prog.blocks.len();
            let mut val_def_blk = HashMap::new();
            let mut fresh_broadcasts = HashSet::new();
            for (b_idx, block) in prog.blocks.iter().enumerate() {
                for (i, inst) in block.insts.iter().enumerate() {
                    if inst.name() == "v_readlane_b32"
                        && crate::emit::b2_chain::fresh_broadcast(prog, st, &mut bdd, b_idx, i)
                            .is_some()
                    {
                        fresh_broadcasts.insert((b_idx, i));
                    }
                }
                for phi in &block.phis {
                    val_def_blk.insert(phi.value, b_idx);
                }
                for inst in &block.insts {
                    for &(_, v) in &inst.writes {
                        val_def_blk.insert(v, b_idx);
                    }
                }
            }

            let mut phi_mask_list: Vec<(&Value, &Vec<Bool>)> = st.phi_masks.iter().collect();
            phi_mask_list.sort_unstable_by_key(|&(v, _)| *v);
            let mut mask_joins = vec![Vec::new(); block_count];
            for (val, edge_masks) in phi_mask_list {
                if let (Some(&b_idx), Some(var)) = (val_def_blk.get(val), bdd.var(Atom::Phi(*val)))
                {
                    let folded = edge_masks
                        .iter()
                        .map(|&c| fold_proven(&mut bdd, c))
                        .collect();
                    mask_joins[b_idx].push((var, folded));
                }
            }

            let rpo = crate::ir::reverse_postorder(&prog.blocks);
            let mut rpo_pos = vec![usize::MAX; block_count];
            for (pos, &b_idx) in rpo.iter().enumerate() {
                rpo_pos[b_idx] = pos;
            }

            let mut in_edges = vec![Vec::new(); block_count];
            for (pred_idx, block) in prog.blocks.iter().enumerate() {
                for (edge_k, succ_idx) in block.exit.successors().enumerate() {
                    in_edges[succ_idx].push((pred_idx, edge_k == 0));
                }
            }

            // Each verified `PositionGadget` proves `bb[block + 6]` has preds `[b-2, b-1, b+5]`
            // with `flags = 0` on `b-2`/`b-1` and `flags = -1` on `b+5`, followed by
            // `v_cmpx_eq_u32 -1, flags` guarding `bb[block + 7]`. Record that exact edge-fact
            // so BDD liveness/taint does not chase phantom `b-2`/`b-1 -> b+6 -> b+7` paths.
            for g in pos_gadgets {
                let gate_b = g.block + 6;
                let gate_insts = &prog.blocks[gate_b].insts;
                if gate_insts.len() >= 2
                    && let Some(exec_val) = gate_insts[gate_insts.len() - 2].write(Reg::S(EXEC))
                    && let Some(var) = bdd.var(Atom::Lane(exec_val))
                {
                    let incoming = in_edges[gate_b]
                        .iter()
                        .map(|&(pred_b, _)| {
                            if pred_b == g.block + 5 {
                                Bool::TRUE
                            } else {
                                Bool::FALSE
                            }
                        })
                        .collect();
                    mask_joins[gate_b].push((var, incoming));
                }
            }

            let mut loop_rpo_sets: HashMap<usize, Vec<bool>> = HashMap::new();
            for &tail in &rpo {
                for hdr in prog.blocks[tail].exit.successors() {
                    if rpo_pos[hdr] > rpo_pos[tail] {
                        continue;
                    }
                    let members = loop_rpo_sets
                        .entry(hdr)
                        .or_insert_with(|| vec![false; rpo.len()]);
                    members[rpo_pos[hdr]] = true;
                    let mut work = vec![tail];
                    while let Some(node) = work.pop() {
                        let pos = rpo_pos[node];
                        if pos == usize::MAX || std::mem::replace(&mut members[pos], true) {
                            continue;
                        }
                        work.extend(prog.blocks[node].preds.iter().copied());
                    }
                }
            }

            let enclosing_loops = (0..block_count)
                .map(|b_idx| {
                    let pos = rpo_pos[b_idx];
                    let mut hdrs: Vec<usize> = loop_rpo_sets
                        .iter()
                        .filter_map(|(&hdr, set)| (pos != usize::MAX && set[pos]).then_some(hdr))
                        .collect();
                    hdrs.sort_unstable();
                    hdrs
                })
                .collect();

            let active_lane_reads = find_active_lane_reads(prog, st, &mut bdd, &inst_guards);
            let loop_guaranteed_kills = find_counted_loop_guaranteed_kills(
                prog,
                &rpo,
                &rpo_pos,
                &loop_rpo_sets,
                &inst_guards,
                &blk_reach,
            );

            if bdd.overflowed() {
                return Err(format!("guard folding: {BDD_OVERFLOW_MSG}"));
            }

            let tracker = Self {
                prog,
                bdd,
                rpo_pos,
                in_edges,
                loop_rpo_sets,
                enclosing_loops,
                mask_joins,
                inst_guards,
                blk_reach,
                branch_cond,
                val_def_blk,
                proven_own_reads,
                fresh_broadcasts,
                active_lane_reads,
                loop_guaranteed_kills,
                blk_walk_owner: vec![None; block_count],
                walk_rpo_sets: Vec::new(),
            };
            Ok(tracker)
        }

        pub(super) fn overflowed(&self) -> bool {
            self.bdd.overflowed()
        }

        pub(super) fn attach_walks(&mut self, walk_masks: &[Vec<bool>]) {
            let live_blocks = self.rpo_pos.iter().filter(|&&p| p != usize::MAX).count();
            self.walk_rpo_sets = walk_masks
                .iter()
                .map(|mask| {
                    let mut rpo_mask = vec![false; live_blocks];
                    for (b_idx, &in_w) in mask.iter().enumerate() {
                        if in_w && self.rpo_pos[b_idx] != usize::MAX {
                            rpo_mask[self.rpo_pos[b_idx]] = true;
                        }
                    }
                    rpo_mask
                })
                .collect();

            for (site_k, mask) in walk_masks.iter().enumerate() {
                for (b_idx, &in_w) in mask.iter().enumerate() {
                    if in_w {
                        self.blk_walk_owner[b_idx] = Some(site_k);
                    }
                }
            }

            for b_idx in 0..self.blk_reach.len() {
                if self.blk_walk_owner[b_idx].is_none() {
                    self.blk_reach[b_idx] = self.forget_all_walks(self.blk_reach[b_idx]);
                }
            }
        }

        pub(super) fn or(&mut self, lhs: Bool, rhs: Bool) -> Bool {
            self.bdd.or(lhs, rhs)
        }

        pub(super) fn and(&mut self, lhs: Bool, rhs: Bool) -> Bool {
            self.bdd.and(lhs, rhs)
        }

        pub(super) fn not(&mut self, cond: Bool) -> Bool {
            self.bdd.not(cond)
        }

        pub(super) fn forget_all_walks(&mut self, cond: Bool) -> Bool {
            if cond == Bool::FALSE || cond == Bool::TRUE {
                return cond;
            }
            let walk_sets = &self.walk_rpo_sets;
            self.bdd.forget_where(cond, &|pos| {
                walk_sets
                    .iter()
                    .any(|s| s.get(pos).copied().unwrap_or(false))
            })
        }

        pub(super) fn forget_loops(&mut self, cond: Bool, headers: &[usize]) -> Bool {
            if headers.is_empty() || cond == Bool::FALSE || cond == Bool::TRUE {
                return cond;
            }
            let loops = &self.loop_rpo_sets;
            self.bdd.forget_where(cond, &|pos| {
                headers.iter().any(|hdr| {
                    loops
                        .get(hdr)
                        .is_some_and(|set| set.get(pos).copied().unwrap_or(false))
                })
            })
        }

        pub(super) fn forget_walk_and_loops(
            &mut self,
            cond: Bool,
            site_k: usize,
            headers: &[usize],
        ) -> Bool {
            if cond == Bool::FALSE || cond == Bool::TRUE {
                return cond;
            }
            let loops = &self.loop_rpo_sets;
            let walk = &self.walk_rpo_sets[site_k];
            self.bdd.forget_where(cond, &|pos| {
                walk.get(pos).copied().unwrap_or(false)
                    || headers.iter().any(|hdr| {
                        loops
                            .get(hdr)
                            .is_some_and(|set| set.get(pos).copied().unwrap_or(false))
                    })
            })
        }

        fn exited_loops(&self, from_b: usize, def_b: Option<usize>, to_b: usize) -> Vec<usize> {
            let mut left = self.enclosing_loops[from_b].clone();
            if let Some(extra) = def_b {
                left.extend_from_slice(&self.enclosing_loops[extra]);
            }
            left.retain(|hdr| !self.enclosing_loops[to_b].contains(hdr));
            left.sort_unstable();
            left.dedup();
            left
        }

        fn edge_predicate(&mut self, pred_b: usize, is_taken: bool) -> Bool {
            let (Some(when), Exit::Branch { taken, not_taken }) =
                (self.branch_cond[pred_b], self.prog.blocks[pred_b].exit)
            else {
                return Bool::TRUE;
            };
            if taken == not_taken {
                return Bool::TRUE;
            }
            if is_taken { when } else { self.bdd.not(when) }
        }

        pub(super) fn transport_backward(
            &mut self,
            cond: Bool,
            dst_b: usize,
            edge_k: usize,
        ) -> Bool {
            if cond == Bool::FALSE {
                return Bool::FALSE;
            }
            let (pred_b, is_taken) = self.in_edges[dst_b][edge_k];
            let carried = if self.rpo_pos[dst_b] <= self.rpo_pos[pred_b] {
                self.forget_loops(cond, &[dst_b])
            } else {
                let mut acc = cond;
                for m_idx in 0..self.mask_joins[dst_b].len() {
                    let (var, incoming) = (
                        self.mask_joins[dst_b][m_idx].0,
                        self.mask_joins[dst_b][m_idx].1[edge_k],
                    );
                    acc = self.bdd.compose(acc, var, incoming);
                }
                if self.loop_rpo_sets.contains_key(&dst_b) {
                    self.forget_loops(acc, &[dst_b])
                } else {
                    acc
                }
            };
            let edge_cond = self.edge_predicate(pred_b, is_taken);
            self.bdd.and(carried, edge_cond)
        }

        pub(super) fn transport_backward_cross_lane(
            &mut self,
            cond: Bool,
            dst_b: usize,
            edge_k: usize,
        ) -> Bool {
            if cond == Bool::FALSE || cond == Bool::TRUE {
                return cond;
            }
            let (pred_b, _) = self.in_edges[dst_b][edge_k];
            if self.rpo_pos[dst_b] <= self.rpo_pos[pred_b] {
                self.forget_loops(cond, &[dst_b])
            } else {
                let mut acc = cond;
                for m_idx in 0..self.mask_joins[dst_b].len() {
                    let (var, incoming) = (
                        self.mask_joins[dst_b][m_idx].0,
                        self.mask_joins[dst_b][m_idx].1[edge_k],
                    );
                    acc = self.bdd.compose(acc, var, incoming);
                }
                if self.loop_rpo_sets.contains_key(&dst_b) {
                    self.forget_loops(acc, &[dst_b])
                } else {
                    acc
                }
            }
        }

        pub(super) fn transport_forward(
            &mut self,
            cond: Bool,
            dst_b: usize,
            edge_k: usize,
            def_b: Option<usize>,
        ) -> Bool {
            if cond == Bool::FALSE {
                return Bool::FALSE;
            }
            let (pred_b, is_taken) = self.in_edges[dst_b][edge_k];
            if let Some(site_k) = self.blk_walk_owner[pred_b]
                && self.blk_walk_owner[dst_b] != Some(site_k)
            {
                let left = self.exited_loops(pred_b, def_b, dst_b);
                return self.forget_walk_and_loops(cond, site_k, &left);
            }

            let edge_cond = self.edge_predicate(pred_b, is_taken);
            let pred_reach = self.blk_reach[pred_b];
            let mut acc = self.bdd.and(cond, edge_cond);
            acc = self.bdd.and(acc, pred_reach);

            if self.rpo_pos[dst_b] <= self.rpo_pos[pred_b] {
                return self.forget_loops(acc, &[dst_b]);
            }

            let left = self.exited_loops(pred_b, def_b, dst_b);
            acc = self.forget_loops(acc, &left);
            for m_idx in 0..self.mask_joins[dst_b].len() {
                let (var, incoming) = (
                    self.mask_joins[dst_b][m_idx].0,
                    self.mask_joins[dst_b][m_idx].1[edge_k],
                );
                let diff = self.bdd.xor(var, incoming);
                let eq = self.bdd.not(diff);
                acc = self.bdd.and(acc, eq);
            }
            acc
        }

        fn project_to_use(&mut self, cond: Bool, val: Value, use_b: usize) -> Bool {
            if cond == Bool::FALSE {
                return Bool::FALSE;
            }
            match self.val_def_blk.get(&val).copied() {
                Some(def_b) => {
                    let left = self.exited_loops(def_b, None, use_b);
                    self.forget_loops(cond, &left)
                }
                None => cond,
            }
        }

        pub(super) fn can_execute(&mut self, blk_id: usize, inst_i: usize, cond: Bool) -> bool {
            if cond == Bool::FALSE {
                return false;
            }
            let mut terms = Vec::with_capacity(3);
            terms.push((self.blk_reach[blk_id], true));
            terms.push((cond, true));
            if let Some(guard) = self.inst_guards[blk_id][inst_i] {
                terms.push((guard, true));
            }
            self.bdd.meet(&terms)
        }

        pub(super) fn merge_write_taint(
            &mut self,
            taint: &HashMap<Value, Bool>,
            inst: &Inst,
            coord: (usize, usize),
            reg: Reg,
            new_cond: Bool,
        ) -> Bool {
            let (blk_id, inst_i) = coord;
            let prior_cond = |tracker: &mut Self| -> Bool {
                match inst.read(reg).and_then(|v| taint.get(&v).map(|&c| (v, c))) {
                    Some((v, c)) => tracker.project_to_use(c, v, blk_id),
                    None => Bool::FALSE,
                }
            };
            let merged = if preserved_prior_vgprs(inst).contains(&reg) {
                let old = prior_cond(self);
                self.bdd.or(new_cond, old)
            } else if let Some(guard) = self.inst_guards[blk_id][inst_i]
                && matches!(reg, Reg::V(_))
            {
                let old = prior_cond(self);
                let active = self.bdd.and(guard, new_cond);
                let inv = self.bdd.not(guard);
                let inactive = self.bdd.and(inv, old);
                self.bdd.or(active, inactive)
            } else {
                new_cond
            };
            let reach = self.blk_reach[blk_id];
            self.bdd.and(merged, reach)
        }

        pub(super) fn union_source_taint(
            &mut self,
            taint: &HashMap<Value, Bool>,
            inst: &Inst,
            blk_id: usize,
            sources: &[Reg],
        ) -> Bool {
            let mut acc = Bool::FALSE;
            for &(reg, val) in &inst.reads {
                if sources.contains(&reg)
                    && let Some(&cond) = taint.get(&val)
                {
                    let proj = self.project_to_use(cond, val, blk_id);
                    acc = self.bdd.or(acc, proj);
                }
            }
            if acc != Bool::FALSE && reads_other_lanes(inst, &self.proven_own_reads) {
                Bool::TRUE
            } else {
                acc
            }
        }

        pub(super) fn collect_tainted_reads(
            &mut self,
            taint: &HashMap<Value, Bool>,
            inst: &Inst,
            blk_id: usize,
            operands: &[Reg],
        ) -> Vec<(Reg, Bool)> {
            let broadcasts = reads_other_lanes(inst, &self.proven_own_reads);
            let mut hits = Vec::new();
            for &(reg, val) in &inst.reads {
                if !operands.contains(&reg) {
                    continue;
                }
                if let Some(&cond) = taint.get(&val)
                    && cond != Bool::FALSE
                {
                    let lane_cond = if broadcasts {
                        Bool::TRUE
                    } else {
                        self.project_to_use(cond, val, blk_id)
                    };
                    hits.push((reg, lane_cond));
                }
            }
            hits
        }

        pub(super) fn eval_phi_taint(
            &mut self,
            taint: &HashMap<Value, Bool>,
            blk_id: usize,
            phi: &Phi,
        ) -> Bool {
            let killed_at_hdr = self
                .loop_guaranteed_kills
                .get(&blk_id)
                .is_some_and(|regs| regs.contains(&phi.reg));
            let mut acc = Bool::FALSE;
            for (edge_k, arg) in phi.args.iter().enumerate() {
                if let Some(&cond) = taint.get(arg) {
                    let def_b = self.val_def_blk.get(arg).copied();
                    let mut carried = self.transport_forward(cond, blk_id, edge_k, def_b);
                    if killed_at_hdr {
                        let (pred_b, _) = self.in_edges[blk_id][edge_k];
                        if self.rpo_pos[blk_id] > self.rpo_pos[pred_b] {
                            let inv_hdr = self.bdd.not(self.blk_reach[blk_id]);
                            carried = self.bdd.and(carried, inv_hdr);
                        }
                    }
                    acc = self.bdd.or(acc, carried);
                }
            }
            acc
        }

        pub(super) fn site_exit_reach(&mut self, site_k: usize, exit_b: usize) -> Bool {
            let reach = self.blk_reach[exit_b];
            let loops = self.enclosing_loops[exit_b].clone();
            self.forget_walk_and_loops(reach, site_k, &loops)
        }

        pub(super) fn reads_may_observe(&mut self, exit_reach: Bool, sites: &ReadMap) -> bool {
            sites.iter().any(|(&at_b, &cond)| {
                if at_b.cross_lane {
                    self.bdd.meet(&[(exit_reach, true), (cond, true)])
                } else {
                    let reach = self.blk_reach[at_b.block];
                    self.bdd
                        .meet(&[(exit_reach, true), (reach, true), (cond, true)])
                }
            })
        }
    }

    pub(super) fn join_taint(
        lanes: &mut LaneTracker<'_>,
        map: &mut HashMap<Value, Bool>,
        val: Value,
        add: Bool,
    ) -> bool {
        if add == Bool::FALSE {
            return false;
        }
        let prev = map.get(&val).copied().unwrap_or(Bool::FALSE);
        let next = lanes.or(prev, add);
        if next == prev {
            return false;
        }
        map.insert(val, next);
        true
    }

    pub(super) fn record_live_read(
        lanes: &mut LaneTracker<'_>,
        live: &mut LiveMap,
        reg: Reg,
        at_b: ReadAt,
        cond: Bool,
    ) {
        if cond == Bool::FALSE {
            return;
        }
        let entry = live
            .entry(reg)
            .or_default()
            .entry(at_b)
            .or_insert(Bool::FALSE);
        *entry = lanes.or(*entry, cond);
    }

    fn decode_const_u32(op: &crate::gfx10::Operand) -> Option<u32> {
        use crate::gfx10::Operand;
        match *op {
            Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
            Operand::Const(c @ 193..=208) => Some((192i32 - i32::from(c)) as u32),
            Operand::Literal(lit) => Some(lit),
            _ => None,
        }
    }

    fn inst_writes_exec(inst: &Inst, wave64: bool) -> bool {
        inst.writes
            .iter()
            .any(|&(r, _)| matches!(r, Reg::S(c) if c == EXEC || (wave64 && c == EXEC + 1)))
    }

    /// Identifies unguarded `v_readlane_b32` ops whose lane selector is `s_ff1(exec)` or
    /// `s_ff1(entry_exec & exec)` (with `entry_exec == TRUE` and `entry_exec & exec == exec`
    /// in `st.masks`) in the same block with no intervening EXEC writes.
    /// Semantically equivalent to `v_readfirstlane_b32`: only reads a lane active in `EXEC`
    /// at that block, so standard per-lane liveness (`ReadAt::local`) is exact.
    fn find_active_lane_reads(
        prog: &Program,
        st: &Structured,
        bdd: &mut crate::structure::Bools,
        inst_guards: &[Vec<Option<Bool>>],
    ) -> HashSet<(usize, usize)> {
        use crate::gfx10::Operand;

        let wave64 = prog.wave64;
        let lanes = 1 + u8::from(wave64);
        let mov_op = if wave64 { "s_mov_b64" } else { "s_mov_b32" };
        let and_op = if wave64 { "s_and_b64" } else { "s_and_b32" };
        let ff1_op = if wave64 {
            "s_ff1_i32_b64"
        } else {
            "s_ff1_i32_b32"
        };

        let exec_reg = Reg::S(EXEC);
        let launch = prog
            .inputs
            .iter()
            .find_map(|&(r, x)| (r == exec_reg).then_some(x));

        let mut entry_exec_vals = HashSet::new();
        if let (Some(entry_blk), Some(launch_val)) = (prog.blocks.first(), launch) {
            for inst in &entry_blk.insts {
                if inst_writes_exec(inst, wave64) {
                    break;
                }
                if inst.name() == mov_op
                    && inst.read(exec_reg) == Some(launch_val)
                    && let Fields::Sop {
                        dst: Some(Operand::Scalar { code: d, dwords }),
                        ..
                    } = &inst.fields
                    && *dwords == lanes
                    && let Some(val) = inst.write(Reg::S(*d))
                {
                    entry_exec_vals.insert(val);
                }
            }
        }

        let mut out = HashSet::new();
        for (b_idx, block) in prog.blocks.iter().enumerate() {
            if st.reach[b_idx] == Bool::FALSE {
                continue;
            }
            let insts = &block.insts;
            for (i_idx, inst) in insts.iter().enumerate() {
                if inst.name() != "v_readlane_b32" || inst_guards[b_idx][i_idx].is_some() {
                    continue;
                }
                let Fields::Valu(v) = &inst.fields else {
                    continue;
                };
                let [
                    Operand::Vector { dwords: 1, .. },
                    Operand::Scalar {
                        code: lane_s,
                        dwords: 1,
                    },
                ] = v.src.as_slice()
                else {
                    continue;
                };
                let Some(lane_val) = inst.read(Reg::S(*lane_s)) else {
                    continue;
                };
                let Some(ff_i) = (0..i_idx)
                    .rev()
                    .find(|&k| insts[k].write(Reg::S(*lane_s)) == Some(lane_val))
                else {
                    continue;
                };
                if insts[ff_i..i_idx]
                    .iter()
                    .any(|op| inst_writes_exec(op, wave64))
                {
                    continue;
                }
                let ff = &insts[ff_i];
                if ff.name() != ff1_op {
                    continue;
                }
                let Fields::Sop { src: ff_src, .. } = &ff.fields else {
                    continue;
                };
                let [
                    Operand::Scalar {
                        code: mask_s,
                        dwords: md,
                    },
                ] = ff_src.as_slice()
                else {
                    continue;
                };
                if *md != lanes {
                    continue;
                }
                if *mask_s == EXEC {
                    out.insert((b_idx, i_idx));
                    continue;
                }
                let Some(mask_val) = ff.read(Reg::S(*mask_s)) else {
                    continue;
                };
                let Some(and_i) = (0..ff_i)
                    .rev()
                    .find(|&k| insts[k].write(Reg::S(*mask_s)) == Some(mask_val))
                else {
                    continue;
                };
                if insts[and_i..i_idx]
                    .iter()
                    .any(|op| inst_writes_exec(op, wave64))
                {
                    continue;
                }
                let and_inst = &insts[and_i];
                if and_inst.name() != and_op {
                    continue;
                }
                let Some(cur_exec) = inst.read(exec_reg) else {
                    continue;
                };
                if and_inst.read(exec_reg) != Some(cur_exec) {
                    continue;
                }
                let Some(saved_val) = and_inst
                    .reads
                    .iter()
                    .find_map(|&(r, x)| (r != exec_reg && matches!(r, Reg::S(_))).then_some(x))
                else {
                    continue;
                };
                if !entry_exec_vals.contains(&saved_val) {
                    continue;
                }
                let (Some(&saved_m), Some(&active_m), Some(&sel_m)) = (
                    st.masks.get(&saved_val),
                    st.masks.get(&cur_exec),
                    st.masks.get(&mask_val),
                ) else {
                    continue;
                };
                if saved_m == Bool::TRUE
                    && active_m == sel_m
                    && bdd.implies(st.reach[b_idx], sel_m)
                    && !bdd.overflowed()
                {
                    out.insert((b_idx, i_idx));
                }
            }
        }
        out
    }

    /// Identifies VGPRs guaranteed to be completely overwritten (and whose pre-loop
    /// values are never observed by any non-passthrough instruction) inside a single-exit
    /// innermost counted scalar loop `for (iv = init; iv != limit; iv += step)` (`trips <= 32`).
    /// Handles both in-place self-selects (`v_cndmask_b32 v, v, val, mask`) and save/restore
    /// chains across temporary VGPRs driven by `s_cselect(iv + d == k ? exec : 0)`.
    fn find_counted_loop_guaranteed_kills(
        prog: &Program,
        rpo: &[usize],
        rpo_pos: &[usize],
        loop_rpo_sets: &HashMap<usize, Vec<bool>>,
        inst_guards: &[Vec<Option<Bool>>],
        blk_reach: &[Bool],
    ) -> HashMap<usize, HashSet<Reg>> {
        use crate::gfx10::Operand;

        #[derive(Clone, Copy)]
        struct CondMaskInfo {
            dst: u8,
            src0: Option<u8>,
            src1: Option<u8>,
            d_off: u32,
            k_const: u32,
            mask_exact_hdr: bool,
        }

        let wave64 = prog.wave64;
        let lanes = 1 + u8::from(wave64);
        let csel_op = if wave64 {
            "s_cselect_b64"
        } else {
            "s_cselect_b32"
        };
        let idom = crate::ir::idoms(&prog.blocks, rpo, rpo_pos);
        let dominates = |anc: usize, mut cur: usize| -> bool {
            loop {
                if anc == cur {
                    return true;
                }
                let p = idom.get(cur).copied().unwrap_or(usize::MAX);
                if p == cur || p == usize::MAX {
                    return false;
                }
                cur = p;
            }
        };

        let mut val_def: HashMap<Value, (usize, usize)> = HashMap::new();
        for (b_idx, blk) in prog.blocks.iter().enumerate() {
            for (i_idx, inst) in blk.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    val_def.insert(v, (b_idx, i_idx));
                }
            }
        }

        let decode_scalar_const = |val: Value| -> Option<u32> {
            let &(db, di) = val_def.get(&val)?;
            let def = &prog.blocks[db].insts[di];
            if def.name() == "s_mov_b32"
                && let Fields::Sop { src, .. } = &def.fields
            {
                src.first().and_then(decode_const_u32)
            } else {
                None
            }
        };

        // Traces `val == iv_phi + offset` across 0..=2 `s_add_i32`/`s_add_u32` hops.
        let decode_iv_offset = |mut val: Value, iv_phi: Value| -> Option<u32> {
            let mut acc = 0u32;
            for _ in 0..3 {
                if val == iv_phi {
                    return Some(acc);
                }
                let &(db, di) = val_def.get(&val)?;
                let def = &prog.blocks[db].insts[di];
                if !matches!(def.name(), "s_add_i32" | "s_add_u32") {
                    return None;
                }
                let Fields::Sop { src, .. } = &def.fields else {
                    return None;
                };
                match src.as_slice() {
                    [Operand::Scalar { code, dwords: 1 }, rhs] => {
                        acc = acc.checked_add(decode_const_u32(rhs)?)?;
                        val = def.read(Reg::S(*code))?;
                    }
                    [lhs, Operand::Scalar { code, dwords: 1 }] => {
                        acc = acc.checked_add(decode_const_u32(lhs)?)?;
                        val = def.read(Reg::S(*code))?;
                    }
                    _ => return None,
                }
            }
            (val == iv_phi).then_some(acc)
        };

        let mut result: HashMap<usize, HashSet<Reg>> = HashMap::new();
        for (&hdr, members) in loop_rpo_sets {
            if hdr == 0 || rpo_pos[hdr] == usize::MAX {
                continue;
            }
            let in_loop = |b: usize| rpo_pos[b] != usize::MAX && members[rpo_pos[b]];
            // Restrict to innermost single-exit natural loops so RPO order is acyclic
            // within each iteration.
            if loop_rpo_sets
                .keys()
                .any(|&other| other != hdr && in_loop(other))
            {
                continue;
            }
            let loop_blocks: Vec<usize> = rpo.iter().copied().filter(|&b| in_loop(b)).collect();
            let ext_preds: Vec<usize> = prog.blocks[hdr]
                .preds
                .iter()
                .copied()
                .filter(|&p| !in_loop(p) && rpo_pos[p] != usize::MAX)
                .collect();
            let back_preds: Vec<usize> = prog.blocks[hdr]
                .preds
                .iter()
                .copied()
                .filter(|&p| in_loop(p))
                .collect();
            if ext_preds.len() != 1 || back_preds.len() != 1 {
                continue;
            }
            let (ext_pred, tail) = (ext_preds[0], back_preds[0]);
            if loop_blocks
                .iter()
                .any(|&b| b != tail && prog.blocks[b].exit.successors().any(|s| !in_loop(s)))
            {
                continue;
            }
            let Exit::Branch { taken, not_taken } = prog.blocks[tail].exit else {
                continue;
            };
            let tail_insts = &prog.blocks[tail].insts;
            if tail_insts.len() < 2 {
                continue;
            }
            let br = &tail_insts[tail_insts.len() - 1];
            let loop_on_ne = (br.name() == "s_cbranch_scc0" && taken == hdr && !in_loop(not_taken))
                || (br.name() == "s_cbranch_scc1" && not_taken == hdr && !in_loop(taken));
            if !loop_on_ne {
                continue;
            }
            let Some(br_scc) = br.read(Reg::Scc) else {
                continue;
            };
            let Some(&(cmp_b, cmp_i)) = val_def.get(&br_scc) else {
                continue;
            };
            if !in_loop(cmp_b) {
                continue;
            }
            let cmp = &prog.blocks[cmp_b].insts[cmp_i];
            if !matches!(cmp.name(), "s_cmp_eq_u32" | "s_cmp_eq_i32") {
                continue;
            }
            let Fields::Sop { src: cmp_src, .. } = &cmp.fields else {
                continue;
            };
            let Some((back_val, limit)) = (match cmp_src.as_slice() {
                [Operand::Scalar { code, dwords: 1 }, rhs] => {
                    decode_const_u32(rhs).and_then(|lim| Some((cmp.read(Reg::S(*code))?, lim)))
                }
                [lhs, Operand::Scalar { code, dwords: 1 }] => {
                    decode_const_u32(lhs).and_then(|lim| Some((cmp.read(Reg::S(*code))?, lim)))
                }
                _ => None,
            }) else {
                continue;
            };
            let hdr_preds = &prog.blocks[hdr].preds;
            let Some(ext_edge) = hdr_preds.iter().position(|&p| p == ext_pred) else {
                continue;
            };
            let Some(back_edge) = hdr_preds.iter().position(|&p| p == tail) else {
                continue;
            };
            let Some((iv_phi_val, init, step)) = prog.blocks[hdr].phis.iter().find_map(|phi| {
                if !matches!(phi.reg, Reg::S(_)) {
                    return None;
                }
                if phi.args.get(back_edge).copied() != Some(back_val) {
                    return None;
                }
                let init = decode_scalar_const(*phi.args.get(ext_edge)?)?;
                let step = decode_iv_offset(back_val, phi.value)?;
                (step > 0
                    && init < limit
                    && (limit - init).is_multiple_of(step)
                    && (limit - init) / step <= 32)
                    .then_some((phi.value, init, step))
            }) else {
                continue;
            };
            let trips = (limit - init) / step;

            // Index all `v_cndmask_b32` ops driven by `s_cselect((iv + d) == k ? exec : 0)`.
            let mut cond_masks: HashMap<(usize, usize), CondMaskInfo> = HashMap::new();
            let mut candidates: HashSet<u8> = HashSet::new();
            for &b in &loop_blocks {
                let blk_must = dominates(b, tail) && blk_reach[b] == blk_reach[hdr];
                for (i, inst) in prog.blocks[b].insts.iter().enumerate() {
                    if inst.name() != "v_cndmask_b32" {
                        continue;
                    }
                    let Fields::Valu(v) = &inst.fields else {
                        continue;
                    };
                    if v.sdwa.is_some() || v.dpp.is_some() {
                        continue;
                    }
                    let Some(Operand::Vector {
                        reg: v_dst,
                        dwords: 1,
                    }) = v.dst
                    else {
                        continue;
                    };
                    let Some(Operand::Scalar {
                        code: mask_s,
                        dwords: md,
                    }) = v.src.get(2)
                    else {
                        continue;
                    };
                    if *md != lanes {
                        continue;
                    }
                    let Some(mask_val) = inst.read(Reg::S(*mask_s)) else {
                        continue;
                    };
                    let Some(&(cs_b, cs_i)) = val_def.get(&mask_val) else {
                        continue;
                    };
                    if !in_loop(cs_b) {
                        continue;
                    }
                    let cs_inst = &prog.blocks[cs_b].insts[cs_i];
                    if cs_inst.name() != csel_op {
                        continue;
                    }
                    let Fields::Sop { src: cs_src, .. } = &cs_inst.fields else {
                        continue;
                    };
                    if !matches!(
                        cs_src.as_slice(),
                        [Operand::Scalar { code: e, dwords: ed }, z]
                            if *e == EXEC && *ed == lanes && decode_const_u32(z) == Some(0)
                    ) {
                        continue;
                    }
                    let Some(cs_scc) = cs_inst.read(Reg::Scc) else {
                        continue;
                    };
                    let Some(&(ec_b, ec_i)) = val_def.get(&cs_scc) else {
                        continue;
                    };
                    if !in_loop(ec_b) {
                        continue;
                    }
                    let ec_inst = &prog.blocks[ec_b].insts[ec_i];
                    if !matches!(ec_inst.name(), "s_cmp_eq_u32" | "s_cmp_eq_i32") {
                        continue;
                    }
                    let Fields::Sop { src: ec_src, .. } = &ec_inst.fields else {
                        continue;
                    };
                    let Some((iv_expr_val, k_const)) = (match ec_src.as_slice() {
                        [Operand::Scalar { code, dwords: 1 }, rhs] => decode_const_u32(rhs)
                            .and_then(|k| Some((ec_inst.read(Reg::S(*code))?, k))),
                        [lhs, Operand::Scalar { code, dwords: 1 }] => decode_const_u32(lhs)
                            .and_then(|k| Some((ec_inst.read(Reg::S(*code))?, k))),
                        _ => None,
                    }) else {
                        continue;
                    };
                    let Some(d_off) = decode_iv_offset(iv_expr_val, iv_phi_val) else {
                        continue;
                    };
                    let src0 = match v.src.first() {
                        Some(Operand::Vector { reg, dwords: 1 }) => Some(*reg),
                        _ => None,
                    };
                    let src1 = match v.src.get(1) {
                        Some(Operand::Vector { reg, dwords: 1 }) => Some(*reg),
                        _ => None,
                    };
                    let mask_exact_hdr =
                        inst_guards[cs_b][cs_i].is_none() && blk_reach[cs_b] == blk_reach[hdr];
                    cond_masks.insert(
                        (b, i),
                        CondMaskInfo {
                            dst: v_dst,
                            src0,
                            src1,
                            d_off,
                            k_const,
                            mask_exact_hdr,
                        },
                    );
                    if blk_must
                        && inst_guards[b][i].is_none()
                        && mask_exact_hdr
                        && (0..trips)
                            .any(|m| init.saturating_add(m * step).saturating_add(d_off) == k_const)
                        && let Some(r0) = src0
                    {
                        candidates.insert(r0);
                    }
                }
            }

            if candidates.is_empty() {
                continue;
            }

            // Simulate pre-loop taint for each candidate VGPR across all `trips` iterations.
            for v_orig in candidates {
                let mut tainted: HashSet<u8> = HashSet::new();
                tainted.insert(v_orig);
                let mut ok = true;

                'iters: for m in 0..trips {
                    let iv_val = init + m * step;
                    for &b in &loop_blocks {
                        let blk_must = dominates(b, tail) && blk_reach[b] == blk_reach[hdr];
                        let mut cur_guard: Option<Bool> = None;
                        let mut guard_kills: HashSet<u8> = HashSet::new();

                        for (i, inst) in prog.blocks[b].insts.iter().enumerate() {
                            let guard = inst_guards[b][i];
                            if guard != cur_guard {
                                cur_guard = guard;
                                guard_kills.clear();
                            }
                            let must_exec = blk_must && guard.is_none();
                            let is_live_tainted = |r: u8, t: &HashSet<u8>, gk: &HashSet<u8>| {
                                t.contains(&r) && !gk.contains(&r)
                            };

                            if let Some(&info) = cond_masks.get(&(b, i)) {
                                let hit = iv_val.checked_add(info.d_off) == Some(info.k_const);
                                if !hit {
                                    // Mask is unconditionally 0: reads only `src0`, never `src1`.
                                    if info.src0 == Some(info.dst) {
                                        continue;
                                    }
                                    if info
                                        .src0
                                        .is_some_and(|r| is_live_tainted(r, &tainted, &guard_kills))
                                    {
                                        tainted.insert(info.dst);
                                        guard_kills.remove(&info.dst);
                                    } else if must_exec {
                                        tainted.remove(&info.dst);
                                    } else if guard.is_some() {
                                        guard_kills.insert(info.dst);
                                    }
                                    continue;
                                } else if must_exec && info.mask_exact_hdr {
                                    // Mask is `exec` on all active lanes: reads only `src1`, never `src0`.
                                    if info
                                        .src1
                                        .is_some_and(|r| is_live_tainted(r, &tainted, &guard_kills))
                                    {
                                        tainted.insert(info.dst);
                                        guard_kills.remove(&info.dst);
                                    } else {
                                        tainted.remove(&info.dst);
                                    }
                                    continue;
                                }
                            }

                            if crate::ir::operand_reads(prog, inst).iter().any(|&r| {
                                matches!(r, Reg::V(vr) if is_live_tainted(vr, &tainted, &guard_kills))
                            }) {
                                ok = false;
                                break 'iters;
                            }

                            let preserved = preserved_prior_vgprs(inst);
                            for &(reg, _) in &inst.writes {
                                let Reg::V(d) = reg else {
                                    continue;
                                };
                                if preserved.contains(&reg) {
                                    continue;
                                }
                                if must_exec {
                                    tainted.remove(&d);
                                } else if guard.is_some() {
                                    guard_kills.insert(d);
                                }
                            }
                        }
                    }
                    if tainted.is_empty() {
                        break;
                    }
                }

                if ok && tainted.is_empty() {
                    result.entry(hdr).or_default().insert(Reg::V(v_orig));
                }
            }
        }
        result
    }
}

/// Soundness verifier that audits every cataloged or auto-recognized walk site
/// before producing a [`Plan`].
mod audit {
    use std::collections::{BTreeSet, HashMap, HashSet};
    use std::ops::Range as InstSpan;
    use std::sync::Arc;

    use crate::gfx10::{Fields, Operand, Valu};
    use crate::ir::{Block, EXEC, Exit, Inst, Program, Reg, VCC, Value};
    use crate::structure::Bool;

    use super::catalog::{distinct_view_offsets, find_program, program_base_ordinal};
    use super::lane_bdd::{
        BDD_OVERFLOW_MSG, LaneTracker, LiveMap, ReadAt, join_taint, preserved_prior_vgprs,
        reads_other_lanes, record_live_read,
    };
    use super::layout::{RTAS_VIEWS, counted};
    use super::marker::{Kind, Synthetic};
    use super::schema::{ActiveSites, Body, Commit, Field, LdsInit, Meaning, Site, Tmin};
    use crate::emit::b2_chain;
    use crate::emit::positions_gadget::PositionGadget;

    type AuditResult<T = ()> = Result<T, String>;

    #[inline]
    fn is_exec_reg(reg: Reg, wave64: bool) -> bool {
        matches!(reg, Reg::S(c) if c == EXEC || (wave64 && c == EXEC + 1))
    }

    #[derive(Debug, Clone)]
    pub(super) struct BodyRegion {
        pub start: (usize, usize),
        pub rejoin: (usize, usize),
        pub prelude: Vec<usize>,
        pub block_mask: Vec<bool>,
    }

    impl BodyRegion {
        fn contains_inst(&self, b_idx: usize, i_idx: usize) -> bool {
            (b_idx == self.start.0 && self.prelude.contains(&i_idx))
                || (self.block_mask[b_idx]
                    && (b_idx != self.start.0 || i_idx >= self.start.1)
                    && (b_idx != self.rejoin.0 || i_idx < self.rejoin.1))
        }

        fn owns_phis(&self, b_idx: usize) -> bool {
            self.block_mask[b_idx] && b_idx != self.start.0
        }

        fn iter_insts<'a>(&'a self, prog: &'a Program) -> impl Iterator<Item = &'a Inst> + 'a {
            self.iter_coords(prog).map(|(_, _, inst)| inst)
        }

        fn iter_coords<'a>(
            &'a self,
            prog: &'a Program,
        ) -> impl Iterator<Item = (usize, usize, &'a Inst)> + 'a {
            prog.blocks
                .iter()
                .enumerate()
                .flat_map(move |(b_idx, block)| {
                    block
                        .insts
                        .iter()
                        .enumerate()
                        .filter(move |(i_idx, _)| self.contains_inst(b_idx, *i_idx))
                        .map(move |(i_idx, inst)| (b_idx, i_idx, inst))
                })
        }
    }

    #[derive(Debug)]
    pub(super) struct PlannedSite {
        pub ordinal: u32,
        pub site_idx: usize,
        pub bank: b2_chain::Bank,
        pub entry_blk: usize,
        pub exit_blk: usize,
        pub body: Option<BodyRegion>,
        pub vcc_backup: Option<u8>,
    }

    impl PlannedSite {
        pub(super) fn marker(&self, kind: Kind) -> Synthetic {
            Synthetic {
                kind,
                site: self.ordinal,
                spare: self.bank.spare,
                fields: self.bank.fields,
            }
        }
    }

    #[derive(Debug, Clone)]
    pub(super) struct PlannedGadget {
        pub gadget: PositionGadget,
        pub site_indices: Vec<usize>,
        pub pos_bank: u8,
        pub init_blk: usize,
    }

    /// Verified substitution plan ready to be applied by [`super::rewrite::apply`].
    #[derive(Debug)]
    pub struct Plan {
        pub(super) active: Arc<ActiveSites>,
        pub(super) planned_sites: Vec<PlannedSite>,
        pub(super) planned_gadgets: Vec<PlannedGadget>,
    }

    impl self::Plan {
        /// Number of walk sites covered by this plan.
        pub fn len(&self) -> usize {
            self.planned_sites.len()
        }

        #[allow(dead_code)]
        pub fn is_empty(&self) -> bool {
            self.planned_sites.is_empty()
        }

        pub(super) fn mode_description(&self) -> &'static str {
            let has_counted_body = counted()
                && self.active.is_cataloged
                && self.active.sites.iter().any(|desc| desc.body.is_some());
            if has_counted_body {
                "replacing walks (candidate bodies, counted)"
            } else {
                "replacing walks"
            }
        }
    }

    struct SiteBoundary<'a> {
        entry_blk: usize,
        exit_blk: usize,
        desc: &'a Site,
        body: Option<BodyRegion>,
        preserves_vcc: bool,
    }

    struct AuditCtx<'a> {
        trace_sites: &'a [Site],
        prog: &'a Program,
        walk_masks: Vec<Vec<bool>>,
        bounds: Vec<SiteBoundary<'a>>,
        regions: Vec<Option<BodyRegion>>,
        gadgets: &'a [PlannedGadget],
    }

    /// Audits all cataloged sites for `shader_hash` against SSA program `prog`.
    pub fn plan(
        shader_hash: u64,
        native: &crate::NativeProgram,
        prog: &Program,
    ) -> Option<AuditResult<Plan>> {
        let entry = find_program(shader_hash)?;
        let owned: Vec<Site> = entry
            .trace_sites
            .iter()
            .map(super::schema::StaticSite::to_owned)
            .collect();
        let base_ord = program_base_ordinal(entry.shader_hash);
        Some(validate_sites_inner(
            base_ord,
            true,
            owned,
            None,
            Vec::new(),
            native,
            prog,
        ))
    }

    /// Audits an arbitrary list of proposed BVH walk sites (`table.rs` or `bvh_auto.rs`)
    /// through the full CFG, EXEC/VCC, BDD lane-liveness, pointer-confinement,
    /// structure-memory provenance, and unpopulated-bit soundness proofs.
    pub(crate) fn validate_sites(
        base_ord: u32,
        trace_sites: Vec<Site>,
        lds_init: Option<LdsInit>,
        pos_gadgets: Vec<PositionGadget>,
        native: &crate::NativeProgram,
        prog: &Program,
    ) -> AuditResult<Plan> {
        validate_sites_inner(
            base_ord,
            false,
            trace_sites,
            lds_init,
            pos_gadgets,
            native,
            prog,
        )
    }

    fn validate_sites_inner(
        base_ord: u32,
        is_cataloged: bool,
        mut trace_sites: Vec<Site>,
        lds_init: Option<LdsInit>,
        pos_gadgets: Vec<PositionGadget>,
        native: &crate::NativeProgram,
        prog: &Program,
    ) -> AuditResult<Plan> {
        if trace_sites.is_empty() {
            return Err("no BVH walk sites proposed".into());
        }
        let structured = crate::structure::structure(prog)
            .map_err(|e| format!("structurisation failed: {e}"))?;
        let tracked =
            crate::resource::track(prog, &native.layout, native.stage, Some(&structured)).ok();

        let first_spare = prog
            .vgprs
            .max(max_vgpr_in_program(prog).map_or(0, |v| u16::from(v) + 1));

        let site_count = trace_sites.len();
        let mut planned_sites: Vec<PlannedSite> = Vec::with_capacity(site_count);
        let mut walk_masks = Vec::with_capacity(site_count);
        let mut regions = Vec::with_capacity(site_count);
        let mut extra_own_reads: HashSet<Value> = HashSet::new();

        for (site_k, desc) in trace_sites.iter().enumerate() {
            let tag_err = |msg: String| format!("site {site_k} (E {:#x}): {msg}", desc.entry);
            let walk_mask = verify_walk_cfg_and_effects(desc, prog).map_err(tag_err)?;
            verify_site_meanings(desc).map_err(tag_err)?;

            let region = match &desc.body {
                Some(cb) => Some(
                    verify_candidate_body(
                        desc,
                        cb,
                        prog,
                        &walk_mask,
                        tracked.as_ref(),
                        &mut extra_own_reads,
                    )
                    .map_err(tag_err)?,
                ),
                None => None,
            };
            let vcc_backup = match &region {
                Some(reg) => select_vcc_backup(prog, &walk_mask, reg).map_err(tag_err)?,
                None => None,
            };

            let entry_blk = unique_block_at(prog, desc.entry).unwrap_or(0);
            let exit_blk = unique_block_at(prog, desc.exit).unwrap_or(0);

            walk_masks.push(walk_mask);
            regions.push(region.clone());
            planned_sites.push(PlannedSite {
                ordinal: base_ord + site_k as u32,
                site_idx: site_k,
                bank: b2_chain::Bank::default(),
                entry_blk,
                exit_blk,
                body: region,
                vcc_backup,
            });
        }

        for a in 0..walk_masks.len() {
            for b in (a + 1)..walk_masks.len() {
                if walk_masks[a]
                    .iter()
                    .zip(&walk_masks[b])
                    .any(|(&x, &y)| x && y)
                {
                    return Err(format!("sites {a} and {b} have overlapping walk blocks"));
                }
            }
        }

        let entries: Vec<_> = planned_sites.iter().map(|s| s.entry_blk).collect();
        let (banks, next_free_vgpr) = b2_chain::allocate(
            prog,
            &trace_sites,
            &entries,
            &walk_masks,
            first_spare,
            is_cataloged,
            !pos_gadgets.is_empty(),
        )?;
        for (site, bank) in planned_sites.iter_mut().zip(banks) {
            site.bank = bank;
        }

        // Match verified position gadgets by first-BVH anchor offset and allocate
        // reusable 22-VGPR position banks above the walk spare banks.
        let mut gadget_site_lists: Vec<Vec<usize>> = Vec::with_capacity(pos_gadgets.len());
        let mut claimed_pos_sites: HashSet<usize> = HashSet::new();
        for (gi, g) in pos_gadgets.iter().enumerate() {
            if g.anchors.is_empty() || g.anchors.len() != g.sites.len() {
                return Err(format!("position gadget {gi}: missing walk anchors"));
            }
            let mut matched = Vec::with_capacity(g.anchors.len());
            for &anchor_off in &g.anchors {
                let mut found = trace_sites
                    .iter()
                    .enumerate()
                    .filter_map(|(k, s)| (s.test == anchor_off).then_some(k));
                let Some(site_idx) = found.next() else {
                    return Err(format!(
                        "position gadget {gi}: anchor {anchor_off:#x} matched no recognized walk"
                    ));
                };
                if found.next().is_some() {
                    return Err(format!(
                        "position gadget {gi}: anchor {anchor_off:#x} matched multiple walks"
                    ));
                }
                if !claimed_pos_sites.insert(site_idx) {
                    return Err(format!(
                        "position gadget {gi}: walk {site_idx} claimed by multiple position gadgets"
                    ));
                }
                let s = &trace_sites[site_idx];
                if s.output_role(Reg::V(g.node)) != Some(Meaning::Hit)
                    || s.output_role(Reg::V(g.instance)) != Some(Meaning::Instance)
                {
                    return Err(format!(
                        "position gadget {gi}: walk {site_idx} outputs do not match node v{} / instance v{}",
                        g.node, g.instance
                    ));
                }
                matched.push(site_idx);
            }
            matched.sort_by_key(|&k| trace_sites[k].entry);
            gadget_site_lists.push(matched);
        }
        let pos_specs: Vec<(&[usize], [usize; 3])> = pos_gadgets
            .iter()
            .zip(&gadget_site_lists)
            .map(|(g, s)| (s.as_slice(), [g.block - 1, g.block, g.block + 7]))
            .collect();
        let pos_allocs =
            b2_chain::allocate_positions(prog, &entries, &walk_masks, &pos_specs, next_free_vgpr)?;
        let mut planned_gadgets = Vec::with_capacity(pos_gadgets.len());
        for ((g, site_indices), (pos_bank, init_blk)) in pos_gadgets
            .into_iter()
            .zip(gadget_site_lists)
            .zip(pos_allocs)
        {
            for &k in &site_indices {
                trace_sites[k].pos_bank = Some(pos_bank);
            }
            planned_gadgets.push(PlannedGadget {
                gadget: g,
                site_indices,
                pos_bank,
                init_blk,
            });
        }

        // Keep the original load offsets for all ownership and taint proofs.
        // Only the binding index can be shared. Every load is independently
        // resolved here and checked again after rewriting, on either wave size.
        let rpo_all = crate::ir::reverse_postorder(&prog.blocks);
        let mut rpo_rank = vec![usize::MAX; prog.blocks.len()];
        for (pos, &b) in rpo_all.iter().enumerate() {
            rpo_rank[b] = pos;
        }
        let idom_all = crate::ir::idoms(&prog.blocks, &rpo_all, &rpo_rank);
        let dom_block = |anc: usize, mut cur: usize| -> bool {
            loop {
                if anc == cur {
                    return true;
                }
                let p = idom_all.get(cur).copied().unwrap_or(usize::MAX);
                if p == cur || p == usize::MAX {
                    return false;
                }
                cur = p;
            }
        };
        for (site_k, (desc, ps)) in trace_sites.iter().zip(&planned_sites).enumerate() {
            if !desc.heap_tlas {
                continue;
            }
            if desc.pos_bank.is_some() {
                return Err(format!(
                    "site {site_k} (E {:#x}): heap TLAS site cannot feed a position gadget",
                    desc.entry
                ));
            }
            let resources = tracked.as_ref().ok_or("TLAS view addresses not tracked")?;
            let coord =
                unique_inst_at(prog, desc.view).ok_or("ambiguous heap TLAS descriptor load")?;
            let mut matches = resources.scalar.iter().filter(|(at, _)| *at == coord);
            let &(_, addr) = matches
                .next()
                .ok_or("heap TLAS descriptor load not tracked")?;
            if matches.next().is_some() {
                return Err("ambiguous heap TLAS descriptor source".into());
            }
            let root = native
                .layout
                .get(addr.param)
                .map(|rp| rp.root)
                .ok_or("heap TLAS root parameter out of range")?;
            if root != crate::native::RootType::ResourceHeap || !addr.offset.is_multiple_of(32) {
                return Err(format!(
                    "site {site_k} (E {:#x}): heap TLAS load at {:#x} is not 32-byte aligned ResourceHeap",
                    desc.entry, desc.view
                ));
            }
            if !dom_block(coord.0, ps.entry_blk) {
                return Err(format!(
                    "site {site_k} (E {:#x}): heap TLAS load at {:#x} does not dominate walk entry",
                    desc.entry, desc.view
                ));
            }
        }
        let views = distinct_view_offsets(&trace_sites);
        let view_bindings = if views.len() > usize::from(RTAS_VIEWS) {
            let resources = tracked.as_ref().ok_or("TLAS view addresses not tracked")?;
            let mut keys = Vec::new();
            for off in views {
                let coord = unique_inst_at(prog, off).ok_or("ambiguous TLAS view load")?;
                let mut matches = resources.scalar.iter().filter(|(at, _)| *at == coord);
                let &(_, addr) = matches.next().ok_or("TLAS descriptor load not tracked")?;
                if matches.next().is_some() {
                    return Err("ambiguous TLAS descriptor source".into());
                }
                keys.push(b2_chain::ViewKey::resolve(&native.layout, addr)?);
            }
            b2_chain::view_slots(&keys)?
        } else {
            Vec::new()
        };

        let bounds: Vec<SiteBoundary<'_>> = planned_sites
            .iter()
            .map(|ps| SiteBoundary {
                entry_blk: ps.entry_blk,
                exit_blk: ps.exit_blk,
                desc: &trace_sites[ps.site_idx],
                body: ps.body.clone(),
                preserves_vcc: ps.vcc_backup.is_some(),
            })
            .collect();

        for (site_k, (walk, bound)) in walk_masks.iter().zip(&bounds).enumerate() {
            if !verify_exec_preserved(prog, walk, bound.entry_blk, bound.exit_blk) {
                return Err(format!(
                    "site {site_k} (E {:#x}): EXEC at X may diverge from entry EXEC",
                    bound.desc.entry
                ));
            }
        }

        let raw_gadgets: Vec<PositionGadget> =
            planned_gadgets.iter().map(|pg| pg.gadget.clone()).collect();
        let mut lanes = LaneTracker::build(
            prog,
            &structured,
            tracked.as_ref(),
            &extra_own_reads,
            &raw_gadgets,
        )?;
        lanes.attach_walks(&walk_masks);

        let ctx = AuditCtx {
            trace_sites: &trace_sites,
            prog,
            walk_masks,
            bounds,
            regions,
            gadgets: &planned_gadgets,
        };
        audit_lanes_and_memory(&ctx, &mut lanes)?;
        if lanes.overflowed() {
            return Err(BDD_OVERFLOW_MSG.into());
        }

        let mut active = ActiveSites::new(base_ord, is_cataloged, trace_sites, lds_init);
        active.view_bindings = view_bindings;
        let active = Arc::new(active);
        Ok(Plan {
            active,
            planned_sites,
            planned_gadgets,
        })
    }

    fn max_vgpr_in_program(prog: &Program) -> Option<u8> {
        prog.blocks
            .iter()
            .flat_map(|blk| blk.insts.iter())
            .flat_map(|inst| inst.reads.iter().chain(&inst.writes))
            .filter_map(|&(reg, _)| match reg {
                Reg::V(v) => Some(v),
                Reg::S(_) | Reg::Scc => None,
            })
            .max()
    }

    fn unique_block_at(prog: &Program, offset: usize) -> Option<usize> {
        let mut iter = prog
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(b_idx, blk)| (blk.offset == offset).then_some(b_idx));
        let first = iter.next()?;
        iter.next().is_none().then_some(first)
    }

    fn unique_inst_at(prog: &Program, offset: usize) -> Option<(usize, usize)> {
        let mut iter = prog.blocks.iter().enumerate().flat_map(|(b_idx, blk)| {
            blk.insts
                .iter()
                .enumerate()
                .filter_map(move |(i_idx, inst)| {
                    (inst.machine.offset == offset).then_some((b_idx, i_idx))
                })
        });
        let first = iter.next()?;
        iter.next().is_none().then_some(first)
    }

    fn find_inst_at(prog: &Program, offset: usize) -> Option<(usize, &Inst)> {
        prog.blocks.iter().enumerate().find_map(|(b_idx, blk)| {
            blk.insts
                .iter()
                .find(|inst| inst.machine.offset == offset)
                .map(|inst| (b_idx, inst))
        })
    }

    fn operand_regs(op: &Operand) -> Vec<Reg> {
        match *op {
            Operand::Scalar { code, dwords } => (0..dwords).map(|i| Reg::S(code + i)).collect(),
            Operand::Vector { reg, dwords } => (0..dwords).map(|i| Reg::V(reg + i)).collect(),
            _ => Vec::new(),
        }
    }

    fn decode_int_const(op: &Operand) -> Option<u32> {
        const INLINE_ZERO: u8 = 128;
        const INLINE_POS_MAX: u8 = 192;
        const INLINE_NEG_MIN: u8 = 193;
        const INLINE_NEG_MAX: u8 = 208;
        match *op {
            Operand::Const(code) if (INLINE_ZERO..=INLINE_POS_MAX).contains(&code) => {
                Some(u32::from(code - INLINE_ZERO))
            }
            Operand::Const(code) if (INLINE_NEG_MIN..=INLINE_NEG_MAX).contains(&code) => {
                Some((i32::from(INLINE_POS_MAX) - i32::from(code)) as u32)
            }
            Operand::Literal(lit) => Some(lit),
            _ => None,
        }
    }

    fn is_plain_valu(valu: &Valu) -> bool {
        valu.abs == 0
            && valu.neg == 0
            && valu.opsel == 0
            && !valu.clamp
            && valu.omod == 0
            && valu.sdwa.is_none()
            && valu.dpp.is_none()
    }

    fn effective_reads(prog: &Program, inst: &Inst) -> Vec<Reg> {
        let mut out = crate::ir::operand_reads(prog, inst);
        for reg in preserved_prior_vgprs(inst) {
            if !out.contains(&reg) {
                out.push(reg);
            }
        }
        out
    }

    fn verify_walk_cfg_and_effects(desc: &Site, prog: &Program) -> AuditResult<Vec<bool>> {
        let entry_b = unique_block_at(prog, desc.entry)
            .ok_or_else(|| "missing unique entry block E".to_string())?;
        let exit_b = unique_block_at(prog, desc.exit)
            .ok_or_else(|| "missing unique exit block X".to_string())?;

        let mut in_walk = vec![false; prog.blocks.len()];
        let mut work = vec![entry_b];
        in_walk[entry_b] = true;
        let mut reaches_exit = false;
        while let Some(curr) = work.pop() {
            for succ in prog.blocks[curr].exit.successors() {
                if succ == exit_b {
                    reaches_exit = true;
                } else if !in_walk[succ] {
                    in_walk[succ] = true;
                    work.push(succ);
                }
            }
        }
        if !reaches_exit {
            return Err("exit block X is unreachable from E".into());
        }

        let mut reachable = vec![false; prog.blocks.len()];
        for b_idx in crate::ir::reverse_postorder(&prog.blocks) {
            reachable[b_idx] = true;
        }
        if !reachable[entry_b] {
            return Err("entry block E is unreachable from program entry".into());
        }

        for (b_idx, block) in prog.blocks.iter().enumerate() {
            if !in_walk[b_idx] {
                continue;
            }
            if b_idx != entry_b && block.preds.iter().any(|&q| !in_walk[q] && reachable[q]) {
                return Err("side entry enters walk bypassing E".into());
            }
            if block
                .exit
                .successors()
                .iter()
                .any(|&s| !in_walk[s] && s != exit_b)
            {
                return Err("side exit leaves walk without targeting X".into());
            }
        }
        if !prog.blocks[entry_b]
            .preds
            .iter()
            .any(|&q| !in_walk[q] && reachable[q])
        {
            return Err("entry block E lacks reachable external predecessor".into());
        }

        let walk_insts = || {
            prog.blocks
                .iter()
                .enumerate()
                .filter(|&(b_idx, _)| in_walk[b_idx])
                .flat_map(|(_, block)| block.insts.iter())
        };

        let (expected_op, node_dwords) = match desc.bottom {
            None => ("image_bvh64_intersect_ray", 2usize),
            Some(_) => ("image_bvh_intersect_ray", 1usize),
        };
        let expected_offs: Vec<usize> = std::iter::once(desc.test).chain(desc.bottom).collect();
        let bvh_insts: Vec<&Inst> = walk_insts()
            .filter(|inst| inst.name().starts_with("image_bvh"))
            .collect();
        let exact_match = bvh_insts.len() == expected_offs.len()
            && expected_offs.iter().all(|&off| {
                bvh_insts
                    .iter()
                    .any(|inst| inst.machine.offset == off && inst.name() == expected_op)
            });
        if !exact_match {
            return Err(format!(
                "walk BVH instructions mismatch expected {expected_op} list"
            ));
        }

        let primary = bvh_insts
            .iter()
            .copied()
            .find(|inst| inst.machine.offset == desc.test)
            .ok_or_else(|| "primary BVH test instruction absent".to_string())?;
        let Fields::Image { addr, .. } = &primary.fields else {
            return Err("primary BVH test is not an image instruction".into());
        };
        let addr_vgprs: Vec<u8> = addr
            .iter()
            .flat_map(operand_regs)
            .filter_map(|reg| if let Reg::V(v) = reg { Some(v) } else { None })
            .collect();
        if addr_vgprs.len() != node_dwords + 10
            || addr_vgprs[node_dwords..node_dwords + 7] != desc.ray
        {
            return Err("ray VGPR operands on primary BVH test mismatch catalog".into());
        }

        if let Tmin::Reg {
            reg: tmin_v,
            test: test_off,
        } = desc.tmin
        {
            let tmin_reg = Reg::V(tmin_v);
            if walk_insts().any(|inst| inst.write(tmin_reg).is_some()) {
                return Err("walk modifies dynamic t_min VGPR".into());
            }
            if !walk_insts()
                .any(|inst| inst.machine.offset == test_off && inst.read(tmin_reg).is_some())
            {
                return Err("t_min triangle test missing or does not read t_min VGPR".into());
            }
        }

        for inst in walk_insts() {
            let mnemonic = inst.name();
            let is_mem = matches!(
                &inst.fields,
                Fields::Smem { .. }
                    | Fields::Flat { .. }
                    | Fields::Buffer { .. }
                    | Fields::Image { .. }
            );
            let is_export = matches!(&inst.fields, Fields::Exp { .. });
            if is_export
                || (is_mem && (mnemonic.contains("store") || mnemonic.contains("atomic")))
                || mnemonic == "s_sendmsg"
            {
                return Err(format!("disallowed side effect in walk ({mnemonic})"));
            }
            if let Fields::Ds { gds, .. } = &inst.fields {
                let stack_ok = mnemonic == "ds_wrxchg_rtn_b32"
                    || mnemonic.starts_with("ds_read")
                    || mnemonic.starts_with("ds_write")
                    || mnemonic.starts_with("ds_swizzle")
                    || mnemonic.starts_with("ds_permute")
                    || mnemonic.starts_with("ds_bpermute");
                if *gds || !stack_ok {
                    return Err(format!("disallowed LDS/GDS op in walk ({mnemonic})"));
                }
            }
        }

        Ok(in_walk)
    }

    fn verify_site_meanings(desc: &Site) -> AuditResult {
        let has_dup_v = |pairs: &[(u8, Meaning)]| -> bool {
            pairs
                .iter()
                .enumerate()
                .any(|(i, &(r, _))| pairs[..i].iter().any(|&(prev, _)| prev == r))
        };
        if has_dup_v(&desc.outputs) {
            return Err("duplicate VGPR in output specification".into());
        }
        if let Some(&(_, bad)) = desc.outputs.iter().find(|&&(_, m)| {
            matches!(
                m,
                Meaning::T | Meaning::Const(_) | Meaning::CommittedHitKind
            )
        }) {
            return Err(format!("invalid committed output role {bad:?}"));
        }
        if let Some(cb) = &desc.body {
            let cands = &cb.candidates;
            if let Some(&(_, bad)) = cands.iter().find(|&&(_, m)| {
                matches!(
                    m,
                    Meaning::CommittedTOrEntry | Meaning::Count | Meaning::CapFlag
                )
            }) {
                return Err(format!("invalid candidate role {bad:?}"));
            }
            if cands
                .iter()
                .enumerate()
                .any(|(i, &(r, _))| cands[..i].iter().any(|&(prev, _)| prev == r))
            {
                return Err("duplicate register in candidate specification".into());
            }
            if let Some(&(dup_r, _)) = cands.iter().find(|&&(r, _)| desc.has_output(r)) {
                return Err(format!("{dup_r:?} listed as both output and candidate"));
            }
            if desc.has_output(Reg::V(cb.decision)) {
                return Err("decision VGPR collides with a committed output".into());
            }
            let hit_cands: Vec<Reg> = cands
                .iter()
                .filter_map(|&(r, m)| (m == Meaning::Hit).then_some(r))
                .collect();
            if hit_cands.len() != 1 || !matches!(hit_cands[0], Reg::V(_)) {
                return Err("candidate body must declare exactly one VGPR Hit pointer".into());
            }
        }
        Ok(())
    }

    fn verify_candidate_body(
        desc: &Site,
        cb: &Body,
        prog: &Program,
        in_walk: &[bool],
        tracked: Option<&crate::resource::Resources>,
        extra_own_reads: &mut HashSet<Value>,
    ) -> AuditResult<BodyRegion> {
        let resolve = |off: usize| {
            unique_inst_at(prog, off).or_else(|| unique_block_at(prog, off).map(|b| (b, 0)))
        };
        let start = resolve(cb.c).ok_or("candidate body entry C not uniquely located")?;
        let rejoin = resolve(cb.j).ok_or("candidate body rejoin J not uniquely located")?;

        if !in_walk[start.0] || !in_walk[rejoin.0] {
            return Err("candidate body C or J lies outside walk".into());
        }
        if unique_block_at(prog, desc.entry).is_some_and(|e| e == start.0 || e == rejoin.0) {
            return Err("candidate body C or J cannot reside in walk entry block E".into());
        }

        let mut block_mask = vec![false; prog.blocks.len()];
        block_mask[start.0] = true;
        if start.0 == rejoin.0 {
            if rejoin.1 <= start.1 {
                return Err("candidate body J does not follow C in single block".into());
            }
        } else {
            let mut work: Vec<usize> = prog.blocks[start.0].exit.successors().to_vec();
            while let Some(curr) = work.pop() {
                if curr == start.0 {
                    return Err("candidate body contains cycle back to C".into());
                }
                if !block_mask[curr] {
                    block_mask[curr] = true;
                    if curr != rejoin.0 {
                        work.extend(prog.blocks[curr].exit.successors());
                    }
                }
            }
            if !block_mask[rejoin.0] {
                return Err("candidate body J is unreachable from C".into());
            }
            for (b_idx, block) in prog.blocks.iter().enumerate() {
                if !block_mask[b_idx] {
                    continue;
                }
                if !in_walk[b_idx] {
                    return Err("candidate body leaves enclosing walk".into());
                }
                if b_idx != start.0 && block.preds.iter().any(|&q| !block_mask[q]) {
                    return Err("candidate body entered from outside bypassing C".into());
                }
            }
        }

        let mut prelude = Vec::with_capacity(cb.prelude.len());
        let start_insts = &prog.blocks[start.0].insts;
        for &p_off in &cb.prelude {
            let p_idx = start_insts
                .iter()
                .position(|inst| inst.machine.offset == p_off)
                .ok_or_else(|| format!("candidate prelude {p_off:#x} not found in C block"))?;
            if p_idx >= start.1 {
                return Err(format!("candidate prelude {p_off:#x} is not before C"));
            }
            if prelude.last().is_some_and(|&prev| p_idx <= prev) {
                return Err(format!("candidate prelude {p_off:#x} is out of order"));
            }
            let p_inst = &start_insts[p_idx];
            if !matches!(&p_inst.fields, Fields::Valu(_))
                || p_inst.name().starts_with("v_cmp")
                || is_wave_coupled_op(p_inst)
                || !preserved_prior_vgprs(p_inst).is_empty()
                || p_inst.writes.iter().any(|&(r, _)| !matches!(r, Reg::V(_)))
            {
                return Err(format!(
                    "candidate prelude {p_off:#x} ({}) is not a pure VALU",
                    p_inst.name()
                ));
            }
            let p_reads = effective_reads(prog, p_inst);
            for mid in (p_idx + 1)..start.1 {
                if prelude.contains(&mid) {
                    continue;
                }
                let m_inst = &start_insts[mid];
                let m_reads = effective_reads(prog, m_inst);
                if p_inst.writes.iter().any(|&(r, _)| m_reads.contains(&r)) {
                    return Err(format!(
                        "candidate prelude {p_off:#x} destination is read before C"
                    ));
                }
                if m_inst.writes.iter().any(|&(r, _)| p_reads.contains(&r)) {
                    return Err(format!(
                        "candidate prelude {p_off:#x} source is overwritten before C"
                    ));
                }
            }
            prelude.push(p_idx);
        }

        let region = BodyRegion {
            start,
            rejoin,
            prelude,
            block_mask,
        };
        let scalar_addr: HashMap<(usize, usize), crate::resource::Address> = tracked
            .map(|t| t.scalar.iter().copied().collect())
            .unwrap_or_default();
        let waterfall_reads: HashSet<Value> = tracked
            .map(|t| t.waterfall.reads.iter().copied().collect())
            .unwrap_or_default();
        let waterfall_loads: HashSet<(usize, usize)> = tracked
            .map(|t| t.waterfall.loads.iter().copied().collect())
            .unwrap_or_default();
        let descal_reads: HashSet<usize> = cb.descalarized_reads.iter().copied().collect();
        let nonuni_loads: HashSet<usize> = cb.nonuniform_loads.iter().copied().collect();
        let mut seen_descal: HashSet<usize> = HashSet::new();
        let mut seen_nonuni: HashSet<usize> = HashSet::new();
        let mut writes_decision = false;

        for (b_idx, i_idx, inst) in region.iter_coords(prog) {
            let off = inst.machine.offset;
            let op = inst.name();
            if op.starts_with("image_bvh") {
                return Err(format!("candidate body holds BVH op at {off:#x}"));
            }
            if matches!(&inst.fields, Fields::Ds { .. }) {
                return Err(format!("candidate body accesses LDS at {off:#x}"));
            }
            if matches!(&inst.fields, Fields::Smem { .. }) {
                if op.starts_with("s_buffer_load_") {
                    // `s_buffer_load_*` lowers per-lane in `lower.rs`.
                } else if op.starts_with("s_load_") {
                    let Some(addr) = scalar_addr.get(&(b_idx, i_idx)) else {
                        return Err(format!(
                            "candidate body has untracked scalar load {op} at {off:#x}"
                        ));
                    };
                    if addr.param == crate::resource::MEMORY {
                        return Err(format!(
                            "candidate body performs raw memory scalar load at {off:#x}"
                        ));
                    }
                    if addr.dynamic.is_some() {
                        if waterfall_loads.contains(&(b_idx, i_idx)) {
                            // Proven waterfall loop load.
                        } else if nonuni_loads.contains(&off) {
                            seen_nonuni.insert(off);
                        } else {
                            return Err(format!(
                                "candidate body has un-descalarized dynamic scalar load {op} at {off:#x}"
                            ));
                        }
                    } else if nonuni_loads.contains(&off) {
                        seen_nonuni.insert(off);
                    }
                } else {
                    return Err(format!(
                        "candidate body performs disallowed scalar memory op {op} at {off:#x}"
                    ));
                }
            }
            if op == "v_readfirstlane_b32" {
                let is_waterfall = inst
                    .writes
                    .iter()
                    .any(|&(_, val)| waterfall_reads.contains(&val));
                if is_waterfall {
                    // Proven waterfall read.
                } else if descal_reads.contains(&off) {
                    seen_descal.insert(off);
                    for &(_, val) in &inst.writes {
                        extra_own_reads.insert(val);
                    }
                } else {
                    return Err(format!(
                        "candidate body has un-descalarized v_readfirstlane_b32 at {off:#x}"
                    ));
                }
            } else if is_wave_coupled_op(inst) {
                return Err(format!(
                    "candidate body executes cross-lane op {op} at {off:#x}"
                ));
            }
            if let Some(&(reg, _)) = inst.writes.iter().find(|&&(r, _)| desc.has_output(r)) {
                return Err(format!(
                    "candidate body overwrites committed output {reg:?} at {off:#x}"
                ));
            }
            if inst.write(Reg::V(cb.decision)).is_some() {
                writes_decision = true;
            }
        }
        if seen_descal.len() != descal_reads.len() {
            return Err("listed descalarized v_readfirstlane missing from candidate body".into());
        }
        if seen_nonuni.len() != nonuni_loads.len() {
            return Err("listed nonuniform scalar load missing from candidate body".into());
        }
        if !writes_decision {
            return Err("candidate body does not write its decision VGPR".into());
        }

        verify_commit_branch(cb, prog, &region)?;
        Ok(region)
    }

    fn is_cross_lane_sop(op: &str) -> bool {
        op.starts_with("s_bcnt")
            || op.starts_with("s_ff0")
            || op.starts_with("s_ff1")
            || op.starts_with("s_flbit")
            || op.starts_with("s_quadmask")
            || op.starts_with("s_wqm")
            || op.starts_with("s_bitreplicate")
    }

    fn is_implicit_lod_image(op: &str) -> bool {
        (op.starts_with("image_sample") || op.starts_with("image_gather4"))
            && !op
                .split('_')
                .any(|tok| matches!(tok, "l" | "lz" | "d" | "cd"))
    }

    fn is_wave_coupled_op(inst: &Inst) -> bool {
        let op = inst.name();
        match &inst.fields {
            Fields::Valu(valu) => {
                let dpp = valu.dpp.is_some();
                let lane_op = op.starts_with("v_readlane")
                    || op.starts_with("v_readfirstlane")
                    || op.starts_with("v_writelane")
                    || op.starts_with("v_permlane")
                    || op.starts_with("v_mbcnt");
                dpp || lane_op
            }
            Fields::Sop { .. } => is_cross_lane_sop(op),
            Fields::Image { .. } => is_implicit_lod_image(op),
            _ => false,
        }
    }

    fn parse_eq_compare(mnemonic: &str) -> Option<bool> {
        match mnemonic {
            "v_cmp_eq_u32" | "v_cmp_eq_i32" => Some(true),
            "v_cmp_ne_u32" | "v_cmp_ne_i32" => Some(false),
            _ => None,
        }
    }

    fn verify_commit_branch(cb: &Body, prog: &Program, region: &BodyRegion) -> AuditResult {
        let Some(cand_v) = cb.candidates.iter().find_map(|&(r, m)| match (r, m) {
            (Reg::V(v), Meaning::Hit) => Some(v),
            _ => None,
        }) else {
            return Err("commit check: missing candidate Hit pointer".into());
        };
        let cand_op = Operand::Vector {
            reg: cand_v,
            dwords: 1,
        };
        let (jb, ji) = region.rejoin;
        let j_insts = &prog.blocks[jb].insts;

        let mut select_hit = None;
        for (idx, inst) in j_insts.iter().enumerate().skip(ji) {
            let is_cndmask = inst.name() == "v_cndmask_b32";
            if is_cndmask
                && let Fields::Valu(valu) = &inst.fields
                && valu.src[..2].contains(&cand_op)
            {
                select_hit = Some((idx, inst, valu));
                break;
            }
            if inst.write(Reg::V(cand_v)).is_some()
                || inst
                    .writes
                    .iter()
                    .any(|&(r, _)| is_exec_reg(r, prog.wave64))
            {
                return Err(format!(
                    "commit check: clobber of candidate pointer or EXEC at {:#x} prior to select",
                    inst.machine.offset
                ));
            }
        }
        let Some((sel_i, sel_inst, sel_valu)) = select_hit else {
            return Err(
                "commit check: no v_cndmask_b32 selecting candidate pointer at/after J".into(),
            );
        };

        if !is_plain_valu(sel_valu) || sel_valu.src[0] == sel_valu.src[1] {
            return Err(format!(
                "commit check: select at {:#x} has modifiers or identical operands",
                sel_inst.machine.offset
            ));
        }

        let cand_on_true = sel_valu.src[1] == cand_op;
        let mask_reg = match sel_valu.src.get(2) {
            Some(Operand::Scalar { code, .. }) => Reg::S(*code),
            _ => Reg::S(VCC),
        };
        let mask_val = sel_inst
            .read(mask_reg)
            .ok_or("commit check: select does not read its lane mask")?;

        let (cmp_b, cmp_i, cmp_inst) = prog
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(b_idx, blk)| {
                blk.insts
                    .iter()
                    .enumerate()
                    .map(move |(i_idx, inst)| (b_idx, i_idx, inst))
            })
            .find(|(_, _, inst)| inst.writes.iter().any(|&(_, val)| val == mask_val))
            .ok_or_else(|| {
                format!(
                    "commit check: mask of select at {:#x} has no defining instruction",
                    sel_inst.machine.offset
                )
            })?;

        let Fields::Valu(cmp_valu) = &cmp_inst.fields else {
            return Err("commit check: mask producer is not VALU".into());
        };
        let cmp_op = cmp_inst.name();
        let is_eq = parse_eq_compare(cmp_op).ok_or_else(|| {
            format!(
                "commit check: mask producer {cmp_op} at {:#x} is not an equality compare",
                cmp_inst.machine.offset
            )
        })?;

        let dec_op = Operand::Vector {
            reg: cb.decision,
            dwords: 1,
        };
        let imm_val = match cmp_valu.src.as_slice() {
            [a, b] if is_plain_valu(cmp_valu) && *a == dec_op => decode_int_const(b),
            [a, b] if is_plain_valu(cmp_valu) && *b == dec_op => decode_int_const(a),
            _ => None,
        }
        .ok_or_else(|| {
            format!(
                "commit check: compare at {:#x} does not test decision VGPR against constant",
                cmp_inst.machine.offset
            )
        })?;

        let observed_val = cmp_inst
            .read(Reg::V(cb.decision))
            .ok_or("commit check: compare does not read decision VGPR")?;
        let reads_j = if (cmp_b, cmp_i) == region.rejoin {
            true
        } else if cmp_b == jb && cmp_i > ji && cmp_i < sel_i {
            j_insts[ji..cmp_i]
                .iter()
                .all(|inst| inst.write(Reg::V(cb.decision)).is_none())
        } else {
            region.contains_inst(cmp_b, cmp_i)
                && resolve_body_exit_val(prog, region, Reg::V(cb.decision)) == Some(observed_val)
        };
        if !reads_j {
            return Err(format!(
                "commit check: compare at {:#x} does not read decision value at J",
                cmp_inst.machine.offset
            ));
        }

        if region
            .iter_insts(prog)
            .any(|inst| inst.write(Reg::V(cand_v)).is_some())
        {
            return Err("commit check: candidate body writes candidate Hit pointer".into());
        }

        let actual = if is_eq == cand_on_true {
            Commit::Eq(imm_val)
        } else {
            Commit::Ne(imm_val)
        };
        if actual != cb.commit {
            return Err(format!(
                "commit check: IR commits on {actual:?}, catalog requires {:?}",
                cb.commit
            ));
        }
        Ok(())
    }

    fn resolve_body_exit_val(prog: &Program, region: &BodyRegion, reg: Reg) -> Option<Value> {
        let (mut curr_b, mut upper) = region.rejoin;
        let max_hops = prog.blocks.len();
        for _step in 0..max_hops {
            let lower = if curr_b == region.start.0 {
                region.start.1
            } else {
                0
            };
            if let Some(val) = prog.blocks[curr_b].insts[lower..upper.max(lower)]
                .iter()
                .rev()
                .find_map(|inst| inst.write(reg))
            {
                return Some(val);
            }
            if !region.owns_phis(curr_b) {
                return None;
            }
            if let Some(phi) = prog.blocks[curr_b].phis.iter().find(|ph| ph.reg == reg) {
                return Some(phi.value);
            }
            curr_b = *prog.blocks[curr_b].preds.first()?;
            upper = prog.blocks[curr_b].insts.len();
        }
        None
    }

    fn select_vcc_backup(
        prog: &Program,
        in_walk: &[bool],
        region: &BodyRegion,
    ) -> AuditResult<Option<u8>> {
        let lanes = 1 + u8::from(prog.wave64);
        let vcc_regs: Vec<Reg> = (0..lanes).map(|i| Reg::S(VCC + i)).collect();

        let walk_iter = || {
            prog.blocks
                .iter()
                .enumerate()
                .filter(|&(b_idx, _)| in_walk[b_idx])
                .flat_map(|(b_idx, blk)| {
                    blk.insts
                        .iter()
                        .enumerate()
                        .map(move |(i_idx, inst)| (b_idx, i_idx, inst))
                })
        };

        if walk_iter().any(|(_, _, inst)| vcc_regs.iter().any(|&r| inst.write(r).is_some())) {
            return Ok(None);
        }
        if region
            .iter_insts(prog)
            .any(|inst| vcc_regs.iter().any(|&r| inst.read(r).is_some()))
        {
            return Err("candidate body reads VCC across spliced Proceed loop".into());
        }

        let walk_only_defines = |reg: Reg| {
            walk_iter().any(|(b_idx, i_idx, inst)| {
                !region.contains_inst(b_idx, i_idx) && inst.write(reg).is_some()
            })
        };
        let body_uses_or_writes = |reg: Reg| {
            region
                .iter_insts(prog)
                .any(|inst| inst.read(reg).is_some() || inst.write(reg).is_some())
        };

        (0..VCC)
            .step_by(usize::from(lanes))
            .find(|&cand| {
                (cand..cand + lanes)
                    .all(|s| walk_only_defines(Reg::S(s)) && !body_uses_or_writes(Reg::S(s)))
            })
            .map(Some)
            .ok_or_else(|| {
                "no spare walk-defined SGPR to preserve VCC across candidate loop".into()
            })
    }

    fn step_exec_equiv(held: &mut BTreeSet<u8>, inst: &Inst, wave64: bool) {
        let lanes = 1 + u8::from(wave64);
        let op = inst.name();
        let lane_scalar_base = |operand: &Operand| -> Option<u8> {
            match *operand {
                Operand::Scalar { code, dwords } if dwords == lanes => Some(code),
                _ => None,
            }
        };
        let (src0, src1, dst_base) = match &inst.fields {
            Fields::Sop { dst, src, .. } => (
                src.first().and_then(lane_scalar_base),
                src.get(1).and_then(lane_scalar_base),
                dst.as_ref().and_then(lane_scalar_base),
            ),
            _ => (None, None, None),
        };
        let mov_op = if wave64 { "s_mov_b64" } else { "s_mov_b32" };
        let and_op = if wave64 { "s_and_b64" } else { "s_and_b32" };
        let or_op = if wave64 { "s_or_b64" } else { "s_or_b32" };
        let preserves = if op == mov_op {
            src0.is_some_and(|c| held.contains(&c))
        } else if op == and_op || op == or_op {
            src0.is_some_and(|c| held.contains(&c)) && src1.is_some_and(|c| held.contains(&c))
        } else if op.contains("saveexec") {
            held.contains(&EXEC)
        } else {
            false
        };
        for &(written, _) in &inst.writes {
            if let Reg::S(w) = written {
                held.retain(|&base| w < base || w >= base.saturating_add(lanes));
            }
        }
        if preserves && let Some(dst) = dst_base {
            held.insert(dst);
        }
    }

    fn verify_exec_preserved(
        prog: &Program,
        in_walk: &[bool],
        entry_b: usize,
        exit_b: usize,
    ) -> bool {
        let wave64 = prog.wave64;
        let mov_op = if wave64 { "s_mov_b64" } else { "s_mov_b32" };
        if let Some(head_inst) = prog.blocks[exit_b].insts.first() {
            let sets_exec_fresh = head_inst.name() == mov_op
                && head_inst.write(Reg::S(EXEC)).is_some()
                && (!wave64 || head_inst.write(Reg::S(EXEC + 1)).is_some())
                && !head_inst.reads.iter().any(|&(r, _)| is_exec_reg(r, wave64));
            if sets_exec_fresh {
                return true;
            }
        }

        let rpo = crate::ir::reverse_postorder(&prog.blocks);
        let mut out_sets: Vec<Option<BTreeSet<u8>>> = vec![None; prog.blocks.len()];
        let mut progressing = true;
        while progressing {
            progressing = false;
            for &b_idx in rpo.iter().filter(|&&b| in_walk[b]) {
                let mut current: Option<BTreeSet<u8>> =
                    (b_idx == entry_b).then(|| BTreeSet::from([EXEC]));
                for &pred in prog.blocks[b_idx].preds.iter().filter(|&&q| in_walk[q]) {
                    if let Some(pred_held) = &out_sets[pred] {
                        current = Some(match current {
                            None => pred_held.clone(),
                            Some(cur) => cur.intersection(pred_held).copied().collect(),
                        });
                    }
                }
                let Some(mut held) = current else {
                    continue;
                };
                for inst in &prog.blocks[b_idx].insts {
                    step_exec_equiv(&mut held, inst, wave64);
                }
                if out_sets[b_idx].as_ref() != Some(&held) {
                    out_sets[b_idx] = Some(held);
                    progressing = true;
                }
            }
        }

        prog.blocks[exit_b]
            .preds
            .iter()
            .filter(|&&pred| in_walk[pred])
            .all(|&pred| out_sets[pred].as_ref().is_some_and(|s| s.contains(&EXEC)))
    }

    fn is_status_test(inst: &Inst, reg: Reg) -> bool {
        match (reg, &inst.fields) {
            (Reg::V(vgpr), Fields::Valu(valu)) => {
                if !is_plain_valu(valu) {
                    return false;
                }
                let expected_imm = match inst.name() {
                    "v_cmp_eq_u32" | "v_cmp_ne_u32" | "v_cmpx_eq_u32" | "v_cmpx_ne_u32"
                    | "v_cmp_eq_i32" | "v_cmp_ne_i32" | "v_cmpx_eq_i32" | "v_cmpx_ne_i32" => 128u8,
                    "v_and_b32" => 132u8,
                    _ => return false,
                };
                let target = Operand::Vector {
                    reg: vgpr,
                    dwords: 1,
                };
                let imm = Operand::Const(expected_imm);
                valu.src.as_slice() == [imm, target] || valu.src.as_slice() == [target, imm]
            }
            (Reg::S(sgpr), Fields::Sop { src, .. }) => {
                if !matches!(
                    inst.name(),
                    "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_i32" | "s_cmp_lg_i32"
                ) {
                    return false;
                }
                let target = Operand::Scalar {
                    code: sgpr,
                    dwords: 1,
                };
                let zero = Operand::Const(128u8);
                src.as_slice() == [zero, target] || src.as_slice() == [target, zero]
            }
            _ => false,
        }
    }

    fn audit_lanes_and_memory(ctx: &AuditCtx<'_>, lanes: &mut LaneTracker<'_>) -> AuditResult {
        for (b_idx, block) in ctx.prog.blocks.iter().enumerate() {
            if lanes.blk_walk_owner[b_idx].is_some() || lanes.rpo_pos[b_idx] == usize::MAX {
                continue;
            }
            for (i_idx, inst) in block.insts.iter().enumerate() {
                if let Some(guard) = lanes.inst_guards[b_idx][i_idx]
                    && lanes.forget_all_walks(guard) != guard
                {
                    return Err(format!(
                        "instruction at {:#x} outside walks depends on walk-defined guard",
                        inst.machine.offset
                    ));
                }
            }
        }

        // Every transfer in backwards liveness is pointwise in Reg. Only
        // walk-defined registers are queried here. Prove their complete set
        // in batches so temporary cofactors do not accumulate across proofs.
        // Only the BDD table grows during a pass. No live map crosses a reset.
        let definitions: Vec<_> = ctx
            .walk_masks
            .iter()
            .zip(&ctx.bounds)
            .map(|(walk, b)| walk_defined_regs(ctx.prog, walk, b.body.as_ref(), b.preserves_vcc))
            .collect();
        let regs: Vec<_> = definitions
            .iter()
            .flatten()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if lanes.overflowed() {
            return Err(BDD_OVERFLOW_MSG.into());
        }
        let snapshot = lanes.bdd.clone();
        for batch in regs.chunks(32) {
            let tracked = batch.iter().copied().collect();
            let (live_in, live_at_c) =
                compute_substituted_liveness(ctx, lanes, &tracked, &|_, _| false)
                    .map_err(|e| format!("walk liveness {:?}: {e}", batch[0]))?;
            for (site_k, bound) in ctx.bounds.iter().enumerate() {
                let defined = &definitions[site_k];
                let exit_reach = lanes.site_exit_reach(site_k, bound.exit_blk);
                if let Some((&reg, _)) = live_in[bound.exit_blk].iter().find(|&(&reg, reads)| {
                    !is_exec_reg(reg, ctx.prog.wave64)
                        && defined.contains(&reg)
                        && !bound.desc.has_output(reg)
                        && lanes.reads_may_observe(exit_reach, reads)
                }) {
                    return Err(format!(
                        "site {site_k} (E {:#x}): walk-defined {reg:?} may be read after X and is unlisted",
                        bound.desc.entry
                    ));
                }

                if let Some(region) = &bound.body
                    && let Some((&reg, _)) = live_at_c[site_k].iter().find(|&(&reg, reads)| {
                        !is_exec_reg(reg, ctx.prog.wave64)
                            && defined.contains(&reg)
                            && !bound.desc.has_candidate(reg)
                            && reads.keys().any(|at| region.block_mask[at.block])
                    })
                {
                    return Err(format!(
                        "site {site_k} (E {:#x}): walk-defined {reg:?} is read in body and unlisted",
                        bound.desc.entry
                    ));
                }
            }
            if lanes.overflowed() {
                return Err(BDD_OVERFLOW_MSG.into());
            }
            lanes.bdd.clone_from(&snapshot);
        }

        let has_field_loads = ctx
            .trace_sites
            .iter()
            .any(|desc| !desc.loads.is_empty() || desc.body.is_some());
        let ptr_regs: HashSet<Reg> = ctx
            .trace_sites
            .iter()
            .flat_map(|desc| {
                desc.outputs
                    .iter()
                    .filter_map(|&(v, role)| role.is_bvh_pointer().then_some(Reg::V(v)))
            })
            .collect();
        let skip_permitted_ptr = |inst: &Inst, reg: Reg| -> bool {
            ptr_regs.contains(&reg)
                && (is_status_test(inst, reg)
                    || (has_field_loads
                        && alu_data_operands(inst).is_some_and(|src| src.contains(&reg))))
        };
        let (escaped_live, _) =
            compute_substituted_liveness(ctx, lanes, &ptr_regs, &skip_permitted_ptr)
                .map_err(|e| format!("pointer liveness: {e}"))?;

        for (site_k, bound) in ctx.bounds.iter().enumerate() {
            let desc = bound.desc;
            if desc
                .outputs
                .iter()
                .filter(|&&(_, m)| m == Meaning::Hit)
                .count()
                != 1
            {
                return Err(format!(
                    "site {site_k} (E {:#x}): requires exactly one Hit output",
                    desc.entry
                ));
            }
            if desc
                .outputs
                .iter()
                .filter(|&&(_, m)| m == Meaning::CommittedTOrEntry)
                .count()
                > 1
            {
                return Err(format!(
                    "site {site_k} (E {:#x}): multiple CommittedTOrEntry outputs",
                    desc.entry
                ));
            }
            let exit_reach = lanes.site_exit_reach(site_k, bound.exit_blk);
            for &(vgpr, role) in desc.outputs.iter().filter(|&&(_, m)| m.is_bvh_pointer()) {
                let reg = Reg::V(vgpr);
                if escaped_live[bound.exit_blk]
                    .get(&reg)
                    .is_some_and(|reads| lanes.reads_may_observe(exit_reach, reads))
                {
                    let label = if role == Meaning::Hit {
                        "hit"
                    } else {
                        "instance"
                    };
                    return Err(format!(
                        "site {site_k} (E {:#x}): {label} pointer {reg:?} escapes status/address uses",
                        desc.entry
                    ));
                }
            }
        }

        if lanes.overflowed() {
            return Err(BDD_OVERFLOW_MSG.into());
        }
        drop(escaped_live);
        lanes.bdd = snapshot;
        audit_structure_memory(ctx, lanes).map_err(|msg| format!("structure memory: {msg}"))
    }

    fn walk_defined_regs(
        prog: &Program,
        in_walk: &[bool],
        body: Option<&BodyRegion>,
        preserves_vcc: bool,
    ) -> HashSet<Reg> {
        let mut defs = HashSet::new();
        for (b_idx, block) in prog.blocks.iter().enumerate() {
            if !in_walk[b_idx] {
                continue;
            }
            let include_walk_phis = body.is_none();
            if include_walk_phis {
                defs.extend(block.phis.iter().map(|ph| ph.reg));
            }
            for (i_idx, inst) in block.insts.iter().enumerate() {
                if body.is_none_or(|reg| !reg.contains_inst(b_idx, i_idx)) {
                    defs.extend(inst.writes.iter().map(|&(r, _)| r));
                }
            }
        }
        if body.is_some() && !preserves_vcc {
            defs.insert(Reg::S(VCC));
            if prog.wave64 {
                defs.insert(Reg::S(VCC + 1));
            }
        }
        defs
    }

    fn is_entry_predicated(prog: &Program, guards: &[Vec<Option<Bool>>], entry_b: usize) -> bool {
        for (i_idx, inst) in prog.blocks[entry_b].insts.iter().enumerate() {
            if inst
                .writes
                .iter()
                .any(|&(r, _)| is_exec_reg(r, prog.wave64))
                || guards[entry_b][i_idx].is_some()
            {
                return true;
            }
            let scalar_only = matches!(
                &inst.fields,
                Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
            );
            if !scalar_only {
                return false;
            }
        }
        true
    }

    fn compute_substituted_liveness(
        ctx: &AuditCtx<'_>,
        lanes: &mut LaneTracker<'_>,
        tracked: &HashSet<Reg>,
        skip_read: &dyn Fn(&Inst, Reg) -> bool,
    ) -> AuditResult<(Vec<LiveMap>, Vec<LiveMap>)> {
        let skip_read = &|inst: &Inst, reg: Reg| !tracked.contains(&reg) || skip_read(inst, reg);
        let prog = ctx.prog;
        let bounds = &ctx.bounds;
        let predicated: Vec<bool> = bounds
            .iter()
            .map(|b| is_entry_predicated(prog, &lanes.inst_guards, b.entry_blk))
            .collect();

        let join_succs = |lanes: &mut LaneTracker<'_>,
                          live: &[LiveMap],
                          b_idx: usize|
         -> AuditResult<LiveMap> {
            let mut edges = Vec::with_capacity(2);
            match prog.blocks[b_idx].exit {
                Exit::Jump(dst) => edges.push((dst, true)),
                Exit::Branch { taken, not_taken } => {
                    edges.push((taken, true));
                    edges.push((not_taken, false));
                }
                Exit::End => {}
                Exit::Indirect => return Err("live-out audit: indirect branch unsupported".into()),
            }
            let mut acc = LiveMap::new();
            for (succ, is_taken) in edges {
                let edge_k = lanes.in_edges[succ]
                    .iter()
                    .position(|&edge| edge == (b_idx, is_taken))
                    .expect("successor edge present in in_edges");
                for (&reg, sites) in &live[succ] {
                    for (&at_b, &cond) in sites {
                        let carried = if at_b.cross_lane {
                            lanes.transport_backward_cross_lane(cond, succ, edge_k)
                        } else {
                            lanes.transport_backward(cond, succ, edge_k)
                        };
                        record_live_read(lanes, &mut acc, reg, at_b, carried);
                    }
                }
            }
            Ok(acc)
        };

        let loop_head_live = |lanes: &mut LaneTracker<'_>,
                              live: &[LiveMap],
                              at_c: &[LiveMap],
                              site_k: usize|
         -> LiveMap {
            let bound = &bounds[site_k];
            let guarded = predicated[site_k];
            let mut head = live[bound.exit_blk].clone();
            if !guarded {
                head.retain(|&reg, _| !bound.desc.has_output(reg));
            }
            if bound.body.is_some() {
                for (&reg, sites) in &at_c[site_k] {
                    if guarded || !bound.desc.has_candidate(reg) {
                        for (&at_b, &cond) in sites {
                            record_live_read(lanes, &mut head, reg, at_b, cond);
                        }
                    }
                }
            }
            for sites in head.values_mut() {
                for (&_at_b, cond) in sites.iter_mut() {
                    *cond = lanes.forget_walk_and_loops(*cond, site_k, &[]);
                }
            }
            head
        };

        let mut live_in: Vec<LiveMap> = vec![LiveMap::new(); prog.blocks.len()];
        let mut live_at_c: Vec<LiveMap> = vec![LiveMap::new(); bounds.len()];
        let mut progressing = true;

        while progressing {
            if lanes.overflowed() {
                return Err(BDD_OVERFLOW_MSG.into());
            }
            progressing = false;
            for b_idx in (0..prog.blocks.len()).rev() {
                if let Some(site_k) = bounds.iter().position(|b| b.entry_blk == b_idx) {
                    let mut cur = loop_head_live(lanes, &live_in, &live_at_c, site_k);
                    let lane_dwords = 1 + u8::from(prog.wave64);
                    let exec_regs = (0..lane_dwords).map(|w| Reg::S(EXEC + w));
                    for reg in bounds[site_k]
                        .desc
                        .query_inputs()
                        .into_iter()
                        .chain(exec_regs)
                        .filter(|r| tracked.contains(r))
                    {
                        record_live_read(lanes, &mut cur, reg, ReadAt::local(b_idx), Bool::TRUE);
                    }
                    if cur != live_in[b_idx] {
                        live_in[b_idx] = cur;
                        progressing = true;
                    }
                    continue;
                }

                if let Some((site_k, region)) = bounds.iter().enumerate().find_map(|(k, b)| {
                    b.body
                        .as_ref()
                        .filter(|reg| reg.block_mask[b_idx])
                        .map(|reg| (k, reg))
                }) {
                    let lo = if b_idx == region.start.0 {
                        region.start.1
                    } else {
                        0
                    };
                    let (hi, mut cur) = if b_idx == region.rejoin.0 {
                        let mut after = loop_head_live(lanes, &live_in, &live_at_c, site_k);
                        let dec = bounds[site_k]
                            .desc
                            .body
                            .as_ref()
                            .map_or(0, |cb| cb.decision);
                        if tracked.contains(&Reg::V(dec)) {
                            record_live_read(
                                lanes,
                                &mut after,
                                Reg::V(dec),
                                ReadAt::local(b_idx),
                                Bool::TRUE,
                            );
                        }
                        (region.rejoin.1, after)
                    } else {
                        (
                            prog.blocks[b_idx].insts.len(),
                            join_succs(lanes, &live_in, b_idx)?,
                        )
                    };
                    step_block_backward(prog, lanes, b_idx, lo..hi, &mut cur, skip_read);
                    if b_idx == region.start.0 && !region.prelude.is_empty() {
                        for &p_idx in region.prelude.iter().rev() {
                            step_block_backward(
                                prog,
                                lanes,
                                b_idx,
                                p_idx..(p_idx + 1),
                                &mut cur,
                                skip_read,
                            );
                        }
                    }
                    let target = if b_idx == region.start.0 {
                        &mut live_at_c[site_k]
                    } else {
                        &mut live_in[b_idx]
                    };
                    if cur != *target {
                        *target = cur;
                        progressing = true;
                    }
                    continue;
                }

                if lanes.blk_walk_owner[b_idx].is_some() {
                    continue;
                }

                let mut cur = join_succs(lanes, &live_in, b_idx)?;
                let len = prog.blocks[b_idx].insts.len();
                step_block_backward(prog, lanes, b_idx, 0..len, &mut cur, skip_read);
                if let Some(killed_regs) = lanes.loop_guaranteed_kills.get(&b_idx).cloned() {
                    let inv_hdr = lanes.not(lanes.blk_reach[b_idx]);
                    for reg in killed_regs {
                        if let Some(read_sites) = cur.get_mut(&reg) {
                            read_sites.retain(|&at_b, cond| {
                                if at_b.cross_lane {
                                    *cond = lanes.and(*cond, inv_hdr);
                                    *cond != Bool::FALSE
                                } else {
                                    false
                                }
                            });
                            if read_sites.is_empty() {
                                cur.remove(&reg);
                            }
                        }
                    }
                }
                if cur != live_in[b_idx] {
                    live_in[b_idx] = cur;
                    progressing = true;
                }
            }
        }

        Ok((live_in, live_at_c))
    }

    fn step_block_backward(
        prog: &Program,
        lanes: &mut LaneTracker<'_>,
        b_idx: usize,
        span: InstSpan<usize>,
        state: &mut LiveMap,
        skip_read: &dyn Fn(&Inst, Reg) -> bool,
    ) {
        let insts = &prog.blocks[b_idx].insts;
        for i_idx in span.rev() {
            let inst = &insts[i_idx];
            let guard = lanes.inst_guards[b_idx][i_idx];
            let preserved = preserved_prior_vgprs(inst);
            let mut inverse = None;
            let mut not_exec_here = |lanes: &mut LaneTracker<'_>| {
                *inverse.get_or_insert_with(|| {
                    let exec_here = match guard {
                        Some(g) => lanes.and(lanes.blk_reach[b_idx], g),
                        None => lanes.blk_reach[b_idx],
                    };
                    lanes.not(exec_here)
                })
            };
            for &(reg, _) in &inst.writes {
                if preserved.contains(&reg) {
                    continue;
                }
                let Some(read_sites) = state.get_mut(&reg) else {
                    continue;
                };
                match guard {
                    Some(g) if matches!(reg, Reg::V(_)) => {
                        let inv = lanes.not(g);
                        for (&at_b, cond) in read_sites.iter_mut() {
                            if at_b.cross_lane {
                                let inv_exec = not_exec_here(lanes);
                                *cond = lanes.and(*cond, inv_exec);
                            } else {
                                *cond = lanes.and(*cond, inv);
                            }
                        }
                        read_sites.retain(|_, cond| *cond != Bool::FALSE);
                    }
                    _ if matches!(reg, Reg::V(_)) => {
                        read_sites.retain(|&at_b, cond| {
                            if at_b.cross_lane {
                                let inv_exec = not_exec_here(lanes);
                                *cond = lanes.and(*cond, inv_exec);
                                *cond != Bool::FALSE
                            } else {
                                false
                            }
                        });
                    }
                    _ => read_sites.retain(|&at_b, _| at_b.cross_lane),
                }
                if read_sites.is_empty() {
                    state.remove(&reg);
                }
            }

            let broadcast = lanes.blk_walk_owner[b_idx].is_none()
                && (lanes.fresh_broadcasts.contains(&(b_idx, i_idx))
                    || lanes.active_lane_reads.contains(&(b_idx, i_idx)));
            let cross = reads_other_lanes(inst, &lanes.proven_own_reads)
                && !inst.name().starts_with("v_readfirstlane")
                && !broadcast;
            for reg in effective_reads(prog, inst) {
                if skip_read(inst, reg) {
                    continue;
                }
                if cross && matches!(reg, Reg::V(_)) {
                    record_live_read(
                        lanes,
                        state,
                        reg,
                        ReadAt {
                            block: b_idx,
                            cross_lane: true,
                        },
                        Bool::TRUE,
                    );
                } else {
                    record_live_read(
                        lanes,
                        state,
                        reg,
                        ReadAt::local(b_idx),
                        guard.unwrap_or(Bool::TRUE),
                    );
                }
            }
        }
    }

    fn alu_data_operands(inst: &Inst) -> Option<Vec<Reg>> {
        let op = inst.name();
        let src_slice: &[Operand] = match &inst.fields {
            Fields::Valu(_) if op.starts_with("v_cmp") => &[],
            Fields::Valu(valu) if op == "v_cndmask_b32" => &valu.src[..valu.src.len().min(2)],
            Fields::Valu(valu) => valu.src.as_slice(),
            Fields::Sop { .. } if op.starts_with("s_cmp") || op.starts_with("s_bitcmp") => &[],
            Fields::Sop { src, .. } => src.as_slice(),
            _ => return None,
        };
        let mut out: Vec<Reg> = src_slice.iter().flat_map(operand_regs).collect();
        if op.starts_with("s_addc") || op.starts_with("s_subb") {
            out.push(Reg::Scc);
        }
        Some(out)
    }

    fn propagate_plain_taint(block: &Block, tainted: &mut HashSet<Value>) -> bool {
        let mut grew = false;
        for phi in &block.phis {
            if !tainted.contains(&phi.value) && phi.args.iter().any(|arg| tainted.contains(arg)) {
                tainted.insert(phi.value);
                grew = true;
            }
        }
        for inst in &block.insts {
            let Some(data) = alu_data_operands(inst) else {
                continue;
            };
            if inst
                .reads
                .iter()
                .any(|&(r, v)| data.contains(&r) && tainted.contains(&v))
            {
                for &(_, w) in &inst.writes {
                    grew |= tainted.insert(w);
                }
            }
        }
        grew
    }

    fn load_view_values(prog: &Program, offset: usize) -> AuditResult<HashSet<Value>> {
        let (_, inst) = find_inst_at(prog, offset)
            .ok_or_else(|| format!("missing view load at {offset:#x}"))?;
        if inst.name() != "s_load_dwordx4" {
            return Err(format!("view load at {offset:#x} is not s_load_dwordx4"));
        }
        Ok(inst.writes.iter().map(|&(_, v)| v).collect())
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum LoadTag {
        RootPtr,
        CommittedField(Field),
        CandidateField(Field),
        PositionMatrix(usize),
    }

    impl LoadTag {
        fn into_field(self) -> Option<Field> {
            match self {
                Self::RootPtr | Self::PositionMatrix(_) => None,
                Self::CommittedField(f) | Self::CandidateField(f) => Some(f),
            }
        }
    }

    #[derive(Debug, Clone, Copy)]
    struct LoadRecord {
        site_k: usize,
        tag: LoadTag,
        block_id: usize,
        inst_pos: usize,
    }

    fn gather_listed_loads(
        trace_sites: &[Site],
        gadgets: &[PlannedGadget],
    ) -> Vec<(usize, usize, LoadTag)> {
        let mut out = Vec::new();
        for (site_k, desc) in trace_sites.iter().enumerate() {
            for &off in &desc.roots {
                out.push((off, site_k, LoadTag::RootPtr));
            }
            for &(off, fld) in &desc.loads {
                out.push((off, site_k, LoadTag::CommittedField(fld)));
            }
            if let Some(cb) = &desc.body {
                for &(off, fld) in &cb.loads {
                    out.push((off, site_k, LoadTag::CandidateField(fld)));
                }
            }
        }
        for (gi, pg) in gadgets.iter().enumerate() {
            let head = pg.site_indices[0];
            for &(off, _) in &pg.gadget.matrix {
                out.push((off, head, LoadTag::PositionMatrix(gi)));
            }
        }
        out
    }

    struct SubstitutedView<'a> {
        ctx: &'a AuditCtx<'a>,
        rpo: Vec<usize>,
    }

    impl SubstitutedView<'_> {
        fn keeps_inst(&self, b_idx: usize, i_idx: usize) -> bool {
            if self
                .ctx
                .gadgets
                .iter()
                .any(|pg| pg.gadget.block == b_idx && pg.gadget.span.contains(&i_idx))
            {
                return false;
            }
            !self.ctx.walk_masks.iter().any(|w| w[b_idx])
                || self
                    .ctx
                    .regions
                    .iter()
                    .flatten()
                    .any(|reg| reg.contains_inst(b_idx, i_idx))
        }

        fn keeps_phis(&self, b_idx: usize) -> bool {
            !self.ctx.walk_masks.iter().any(|w| w[b_idx])
                || self
                    .ctx
                    .regions
                    .iter()
                    .flatten()
                    .any(|reg| reg.owns_phis(b_idx))
        }

        fn kept_coords(&self) -> Vec<(usize, usize)> {
            let mut coords = Vec::new();
            for &b_idx in &self.rpo {
                for i_idx in 0..self.ctx.prog.blocks[b_idx].insts.len() {
                    if self.keeps_inst(b_idx, i_idx) {
                        coords.push((b_idx, i_idx));
                    }
                }
            }
            coords
        }

        fn pass_through_walks(
            &self,
            lanes: &mut LaneTracker<'_>,
            taint: &HashMap<Value, Bool>,
        ) -> Vec<(Value, Bool)> {
            let prog = self.ctx.prog;
            let mut out = Vec::new();
            for (site_k, (desc, walk)) in self
                .ctx
                .trace_sites
                .iter()
                .zip(&self.ctx.walk_masks)
                .enumerate()
            {
                let Some(entry_b) = unique_block_at(prog, desc.entry) else {
                    continue;
                };
                let entry_blk = &prog.blocks[entry_b];
                for phi in &entry_blk.phis {
                    if !desc
                        .output_role(phi.reg)
                        .is_none_or(Meaning::keeps_entry_on_miss)
                        || desc.has_candidate(phi.reg)
                    {
                        continue;
                    }
                    let mut cond = Bool::FALSE;
                    for (edge_k, (&pred, arg)) in entry_blk.preds.iter().zip(&phi.args).enumerate()
                    {
                        if !walk[pred]
                            && let Some(&c) = taint.get(arg)
                        {
                            let def_b = lanes.val_def_blk.get(arg).copied();
                            let carried = lanes.transport_forward(c, entry_b, edge_k, def_b);
                            cond = lanes.or(cond, carried);
                        }
                    }
                    if let Some(region) = &self.ctx.regions[site_k]
                        && let Some(j_val) = resolve_body_exit_val(prog, region, phi.reg)
                        && let Some(&c) = taint.get(&j_val)
                    {
                        let forgotten = lanes.forget_walk_and_loops(c, site_k, &[]);
                        cond = lanes.or(cond, forgotten);
                    }
                    if cond == Bool::FALSE {
                        continue;
                    }
                    for (b_idx, block) in prog.blocks.iter().enumerate() {
                        if !walk[b_idx] {
                            continue;
                        }
                        if !self.keeps_phis(b_idx) {
                            for wphi in &block.phis {
                                if wphi.reg == phi.reg {
                                    out.push((wphi.value, cond));
                                }
                            }
                        }
                        for (i_idx, inst) in block.insts.iter().enumerate() {
                            if !self.keeps_inst(b_idx, i_idx)
                                && let Some(written) = inst.write(phi.reg)
                            {
                                out.push((written, cond));
                            }
                        }
                    }
                }
            }
            out
        }

        fn derive_lane_taint(
            &self,
            lanes: &mut LaneTracker<'_>,
            seeds: &HashSet<Value>,
        ) -> HashMap<Value, Bool> {
            let prog = self.ctx.prog;
            let mut taint: HashMap<Value, Bool> = seeds.iter().map(|&v| (v, Bool::TRUE)).collect();
            let mut progressing = true;
            while progressing && !lanes.overflowed() {
                progressing = false;
                for &b_idx in &self.rpo {
                    let blk_ref = &prog.blocks[b_idx];
                    if self.keeps_phis(b_idx) {
                        for phi in &blk_ref.phis {
                            let c = lanes.eval_phi_taint(&taint, b_idx, phi);
                            progressing |= join_taint(lanes, &mut taint, phi.value, c);
                        }
                    }
                    for (i_idx, inst) in blk_ref.insts.iter().enumerate() {
                        if !self.keeps_inst(b_idx, i_idx) {
                            continue;
                        }
                        let src_c = match alu_data_operands(inst) {
                            Some(data) => lanes.union_source_taint(&taint, inst, b_idx, &data),
                            None => Bool::FALSE,
                        };
                        for &(reg, val) in &inst.writes {
                            let out_c =
                                lanes.merge_write_taint(&taint, inst, (b_idx, i_idx), reg, src_c);
                            progressing |= join_taint(lanes, &mut taint, val, out_c);
                        }
                    }
                }
                for (val, cond) in self.pass_through_walks(lanes, &taint) {
                    progressing |= join_taint(lanes, &mut taint, val, cond);
                }
            }
            taint
        }

        fn reads_tainted_operand(
            &self,
            lanes: &mut LaneTracker<'_>,
            taint: &HashMap<Value, Bool>,
            coord: (usize, usize),
        ) -> bool {
            let (b_idx, i_idx) = coord;
            let inst = &self.ctx.prog.blocks[b_idx].insts[i_idx];
            let ops = crate::ir::operand_reads(self.ctx.prog, inst);
            let hits = lanes.collect_tainted_reads(taint, inst, b_idx, &ops);
            let combined = hits
                .iter()
                .fold(Bool::FALSE, |acc, &(_, c)| lanes.or(acc, c));
            lanes.can_execute(b_idx, i_idx, combined)
        }
    }

    fn collect_walk_reg_defs(
        prog: &Program,
        in_walk: &[bool],
        body: Option<&BodyRegion>,
        regs: &[Reg],
    ) -> HashSet<Value> {
        let mut vals = HashSet::new();
        for (b_idx, block) in prog.blocks.iter().enumerate() {
            if !in_walk[b_idx] {
                continue;
            }
            if body.is_none_or(|reg| !reg.owns_phis(b_idx)) {
                for phi in &block.phis {
                    if regs.contains(&phi.reg) {
                        vals.insert(phi.value);
                    }
                }
            }
            for (i_idx, inst) in block.insts.iter().enumerate() {
                if body.is_none_or(|reg| !reg.contains_inst(b_idx, i_idx)) {
                    for &(reg, val) in &inst.writes {
                        if regs.contains(&reg) {
                            vals.insert(val);
                        }
                    }
                }
            }
        }
        vals
    }

    fn inst_reads_any(prog: &Program, inst: &Inst, vals: &HashSet<Value>) -> bool {
        let ops = crate::ir::operand_reads(prog, inst);
        inst.reads
            .iter()
            .any(|&(r, v)| vals.contains(&v) && ops.contains(&r))
    }

    struct PointerSeeds<'a> {
        committed: &'a [HashSet<Value>],
        candidate: &'a [HashSet<Value>],
        bases: &'a HashSet<Value>,
    }

    fn audit_structure_memory(ctx: &AuditCtx<'_>, lanes: &mut LaneTracker<'_>) -> AuditResult {
        let prog = ctx.prog;
        let trace_sites = ctx.trace_sites;
        let in_any_walk = |b_idx: usize| ctx.walk_masks.iter().any(|w| w[b_idx]);
        let rpo = crate::ir::reverse_postorder(&prog.blocks);
        let view = SubstitutedView {
            ctx,
            rpo: rpo.clone(),
        };

        let mut view_vals = Vec::with_capacity(trace_sites.len());
        for desc in trace_sites {
            let words = load_view_values(prog, desc.view)?;
            let mut derived = words.clone();
            while rpo.iter().fold(false, |dirty, &b| {
                propagate_plain_taint(&prog.blocks[b], &mut derived) | dirty
            }) {}
            let (_, test_inst) = find_inst_at(prog, desc.test).expect("validated in CFG check");
            let view_feeds_test = match (&test_inst.fields, desc.bottom) {
                (Fields::Image { addr, .. }, None) => addr
                    .iter()
                    .flat_map(operand_regs)
                    .take(2)
                    .any(|r| test_inst.read(r).is_some_and(|v| derived.contains(&v))),
                (Fields::Image { rsrc, .. }, Some(_)) => operand_regs(rsrc)
                    .first()
                    .is_some_and(|&r| test_inst.read(r).is_some_and(|v| derived.contains(&v))),
                _ => false,
            };
            if !view_feeds_test {
                return Err(format!(
                    "BVH test at {:#x} does not receive node address from view {:#x}",
                    desc.test, desc.view
                ));
            }
            view_vals.push(words);
        }

        let mut load_map: HashMap<usize, LoadRecord> = HashMap::new();
        for (off, site_k, tag) in gather_listed_loads(trace_sites, ctx.gadgets) {
            let (block_id, inst_pos) = unique_inst_at(prog, off)
                .ok_or_else(|| format!("listed load at {off:#x} not unique"))?;
            let inst = &prog.blocks[block_id].insts[inst_pos];
            let op = inst.name();
            let loc_ok = match tag {
                LoadTag::RootPtr => {
                    !in_any_walk(block_id) && matches!(op, "global_load_dword" | "s_load_dword")
                }
                LoadTag::CommittedField(_) => !in_any_walk(block_id) && op == "global_load_dword",
                LoadTag::CandidateField(_) => {
                    ctx.regions[site_k]
                        .as_ref()
                        .is_some_and(|reg| reg.contains_inst(block_id, inst_pos))
                        && op == "global_load_dword"
                }
                LoadTag::PositionMatrix(_) => !in_any_walk(block_id) && op == "global_load_dwordx4",
            };
            if !loc_ok {
                return Err(format!(
                    "listed load {tag:?} at {off:#x} ({op}) has invalid location/opcode"
                ));
            }
            if matches!(tag, LoadTag::PositionMatrix(_)) {
                if inst.writes.len() != 4
                    || !inst.writes.iter().all(|&(r, _)| matches!(r, Reg::V(_)))
                {
                    return Err(format!("matrix load at {off:#x} does not write four VGPRs"));
                }
            } else if tag != LoadTag::RootPtr && !matches!(inst.writes.as_slice(), [(Reg::V(_), _)])
            {
                return Err(format!(
                    "field load at {off:#x} does not write a single VGPR"
                ));
            }
            let rec = LoadRecord {
                site_k,
                tag,
                block_id,
                inst_pos,
            };
            if load_map.insert(off, rec).is_some() {
                return Err(format!("duplicate listed load at {off:#x}"));
            }
        }

        let loaded_matching = |pred: &dyn Fn(usize, LoadTag) -> bool| -> HashSet<Value> {
            load_map
                .values()
                .filter(|rec| pred(rec.site_k, rec.tag))
                .map(|rec| prog.blocks[rec.block_id].insts[rec.inst_pos].writes[0].1)
                .collect()
        };

        let out_ptr_regs = |pairs: &[(u8, Meaning)]| -> Vec<Reg> {
            pairs
                .iter()
                .filter_map(|&(v, role)| role.is_bvh_pointer().then_some(Reg::V(v)))
                .collect()
        };
        let cand_ptr_regs = |pairs: &[(Reg, Meaning)]| -> Vec<Reg> {
            pairs
                .iter()
                .filter_map(|&(r, role)| role.is_bvh_pointer().then_some(r))
                .collect()
        };
        let committed_ptrs: Vec<HashSet<Value>> = trace_sites
            .iter()
            .enumerate()
            .map(|(k, desc)| {
                collect_walk_reg_defs(
                    prog,
                    &ctx.walk_masks[k],
                    ctx.regions[k].as_ref(),
                    &out_ptr_regs(&desc.outputs),
                )
            })
            .collect();
        let candidate_ptrs: Vec<HashSet<Value>> = trace_sites
            .iter()
            .enumerate()
            .map(|(k, desc)| {
                let regs = desc
                    .body
                    .as_ref()
                    .map_or_else(Vec::new, |cb| cand_ptr_regs(&cb.candidates));
                collect_walk_reg_defs(prog, &ctx.walk_masks[k], ctx.regions[k].as_ref(), &regs)
            })
            .collect();
        let base_vals = loaded_matching(&|_, tag| tag.into_field() == Some(Field::Base));

        let mut all_seeds: HashSet<Value> = view_vals.iter().flatten().copied().collect();
        all_seeds.extend(committed_ptrs.iter().flatten().copied());
        all_seeds.extend(candidate_ptrs.iter().flatten().copied());
        all_seeds.extend(base_vals.iter().copied());

        // Keep the common masks immutable across independent proofs. No
        // derived taint or temporary BDD node ID may cross a table reset.
        let start = lanes.bdd.clone();
        let tainted = view.derive_lane_taint(lanes, &all_seeds);
        if lanes.overflowed() {
            return Err(BDD_OVERFLOW_MSG.into());
        }

        let kept_coords = view.kept_coords();
        for &(b_idx, i_idx) in &kept_coords {
            if !view.reads_tainted_operand(lanes, &tainted, (b_idx, i_idx)) {
                continue;
            }
            let inst = &prog.blocks[b_idx].insts[i_idx];
            let is_mem = matches!(
                &inst.fields,
                Fields::Smem { .. }
                    | Fields::Flat { .. }
                    | Fields::Buffer { .. }
                    | Fields::Image { .. }
                    | Fields::Ds { .. }
            );
            let op = inst.name();
            if is_mem && !load_map.contains_key(&inst.machine.offset) {
                return Err(format!(
                    "unlisted memory op at {:#x} ({op}) uses RTAS or node address",
                    inst.machine.offset
                ));
            }
            if matches!(&inst.fields, Fields::Exp { .. }) {
                return Err(format!(
                    "export at {:#x} consumes RTAS/node address",
                    inst.machine.offset
                ));
            }
        }

        if lanes.overflowed() {
            return Err(BDD_OVERFLOW_MSG.into());
        }
        drop(tainted);
        let mut records = load_map.iter().collect::<Vec<_>>();
        records.sort_unstable_by_key(|&(&off, _)| off);
        for slice in records.chunks(32) {
            lanes.bdd.clone_from(&start);
            for &(&off, rec) in slice {
                let (seeds, label) = match rec.tag {
                    LoadTag::RootPtr => (view_vals[rec.site_k].clone(), "view descriptor"),
                    LoadTag::CommittedField(_) => {
                        let group = b2_chain::owners(trace_sites, rec.site_k);
                        let mut set: HashSet<Value> = group
                            .iter()
                            .flat_map(|&m| committed_ptrs[m].iter().copied())
                            .collect();
                        set.extend(loaded_matching(&|s, t| {
                            group.contains(&s) && t == LoadTag::CommittedField(Field::Base)
                        }));
                        (set, "committed node pointers")
                    }
                    LoadTag::CandidateField(_) => {
                        let mut set = candidate_ptrs[rec.site_k].clone();
                        set.extend(loaded_matching(&|s, t| {
                            s == rec.site_k && t == LoadTag::CandidateField(Field::Base)
                        }));
                        (set, "candidate node pointers")
                    }
                    LoadTag::PositionMatrix(gi) => {
                        let set: HashSet<Value> = ctx.gadgets[gi]
                            .site_indices
                            .iter()
                            .flat_map(|&m| committed_ptrs[m].iter().copied())
                            .collect();
                        (set, "position gadget instance pointers")
                    }
                };

                let owned = if rec.tag == LoadTag::RootPtr {
                    let mut reach = seeds;
                    while rpo
                        .iter()
                        .filter(|&&b| !in_any_walk(b))
                        .fold(false, |dirty, &b| {
                            propagate_plain_taint(&prog.blocks[b], &mut reach) | dirty
                        })
                    {}
                    inst_reads_any(prog, &prog.blocks[rec.block_id].insts[rec.inst_pos], &reach)
                } else {
                    let derived = view.derive_lane_taint(lanes, &seeds);
                    view.reads_tainted_operand(lanes, &derived, (rec.block_id, rec.inst_pos))
                };
                if lanes.overflowed() {
                    return Err(format!("ownership {off:#x}: {BDD_OVERFLOW_MSG}"));
                }
                if !owned {
                    return Err(format!(
                        "listed load at {off:#x} does not derive from site {}'s {label}",
                        rec.site_k
                    ));
                }
            }
        }
        lanes.bdd.clone_from(&start);
        let ptr_seeds = PointerSeeds {
            committed: &committed_ptrs,
            candidate: &candidate_ptrs,
            bases: &base_vals,
        };
        audit_pointer_uses(&view, lanes, &load_map, &kept_coords, &ptr_seeds)?;
        if lanes.overflowed() {
            return Err(BDD_OVERFLOW_MSG.into());
        }
        lanes.bdd = start;
        audit_unpopulated_bits(&view, lanes, &load_map, &kept_coords)
    }

    fn audit_pointer_uses(
        view: &SubstitutedView<'_>,
        lanes: &mut LaneTracker<'_>,
        load_map: &HashMap<usize, LoadRecord>,
        kept_coords: &[(usize, usize)],
        seeds: &PointerSeeds<'_>,
    ) -> AuditResult {
        let prog = view.ctx.prog;
        let mut derived: HashMap<Value, Bool> = seeds
            .committed
            .iter()
            .chain(seeds.candidate)
            .flatten()
            .chain(seeds.bases)
            .map(|&v| (v, Bool::TRUE))
            .collect();
        let mut altered: HashMap<Value, Bool> =
            seeds.bases.iter().map(|&v| (v, Bool::TRUE)).collect();
        let mut sel_masks: HashMap<Value, Bool> = HashMap::new();

        let is_cmp = |inst: &Inst| -> bool {
            let op = inst.name();
            op.starts_with("v_cmp") || op.starts_with("s_cmp") || op.starts_with("s_bitcmp")
        };
        // Verified `PositionGadget` triangle-kind guards (`bb[g.block - 1][3]`:
        // `v_cmpx_gt_u32 4, (node & 7)`) are exact for host committed triangle hits (`1`).
        let tri_kind_guards: HashSet<(usize, usize)> = view
            .ctx
            .gadgets
            .iter()
            .map(|pg| (pg.gadget.block - 1, 3))
            .collect();
        let is_select_cond = |inst: &Inst, reg: Reg| -> bool {
            inst.name() == "v_cndmask_b32"
                && alu_data_operands(inst).is_some_and(|data| !data.contains(&reg))
        };
        let fold_or = |lanes: &mut LaneTracker<'_>, items: &[(Reg, Bool)]| -> Bool {
            items
                .iter()
                .fold(Bool::FALSE, |acc, &(_, c)| lanes.or(acc, c))
        };

        let mut progressing = true;
        while progressing && !lanes.overflowed() {
            progressing = false;
            for &b_idx in &view.rpo {
                let blk_ref = &prog.blocks[b_idx];
                if view.keeps_phis(b_idx) {
                    for phi in &blk_ref.phis {
                        let d = lanes.eval_phi_taint(&derived, b_idx, phi);
                        progressing |= join_taint(lanes, &mut derived, phi.value, d);
                        let a = lanes.eval_phi_taint(&altered, b_idx, phi);
                        progressing |= join_taint(lanes, &mut altered, phi.value, a);
                        let s = lanes.eval_phi_taint(&sel_masks, b_idx, phi);
                        progressing |= join_taint(lanes, &mut sel_masks, phi.value, s);
                    }
                }
                for (i_idx, inst) in blk_ref.insts.iter().enumerate() {
                    if !view.keeps_inst(b_idx, i_idx) {
                        continue;
                    }
                    let ops = effective_reads(prog, inst);
                    let ptr_reads = lanes.collect_tainted_reads(&derived, inst, b_idx, &ops);
                    let mask_reads: Vec<(Reg, Bool)> = lanes
                        .collect_tainted_reads(&sel_masks, inst, b_idx, &ops)
                        .into_iter()
                        .filter(|&(r, _)| is_select_cond(inst, r))
                        .collect();
                    let chosen = fold_or(lanes, &mask_reads);

                    let mut next_d = Bool::FALSE;
                    let mut next_a = Bool::FALSE;

                    let propagates_alu = ptr_reads.iter().any(|&(r, _)| !is_status_test(inst, r))
                        && alu_data_operands(inst)
                            .is_some_and(|data| ptr_reads.iter().any(|(r, _)| data.contains(r)));
                    if !ptr_reads.is_empty()
                        && is_cmp(inst)
                        && !ptr_reads.iter().all(|&(r, _)| is_status_test(inst, r))
                    {
                        if !tri_kind_guards.contains(&(b_idx, i_idx)) {
                            let mut c = fold_or(lanes, &ptr_reads);
                            if let Some(guard) = lanes.inst_guards[b_idx][i_idx] {
                                c = lanes.and(guard, c);
                            }
                            for &(_, w) in &inst.writes {
                                progressing |= join_taint(lanes, &mut sel_masks, w, c);
                            }
                        }
                    } else if propagates_alu || chosen != Bool::FALSE {
                        let is_plain_mov = (inst.name() == "v_mov_b32"
                            && matches!(&inst.fields, Fields::Valu(v) if v.sdwa.is_none() && v.dpp.is_none()))
                            || inst.name() == "s_mov_b32";
                        let all_ptr = fold_or(lanes, &ptr_reads);
                        next_d = lanes.or(all_ptr, chosen);
                        let alt_part = if is_plain_mov {
                            let alt_reads =
                                lanes.collect_tainted_reads(&altered, inst, b_idx, &ops);
                            fold_or(lanes, &alt_reads)
                        } else {
                            all_ptr
                        };
                        next_a = lanes.or(alt_part, chosen);
                    }

                    for &(reg, val) in &inst.writes {
                        let wd =
                            lanes.merge_write_taint(&derived, inst, (b_idx, i_idx), reg, next_d);
                        progressing |= join_taint(lanes, &mut derived, val, wd);
                        let wa =
                            lanes.merge_write_taint(&altered, inst, (b_idx, i_idx), reg, next_a);
                        progressing |= join_taint(lanes, &mut altered, val, wa);
                    }
                }
            }
            for (val, cond) in view.pass_through_walks(lanes, &derived) {
                progressing |= join_taint(lanes, &mut derived, val, cond);
            }
            for (val, cond) in view.pass_through_walks(lanes, &altered) {
                progressing |= join_taint(lanes, &mut altered, val, cond);
            }
            for (val, cond) in view.pass_through_walks(lanes, &sel_masks) {
                progressing |= join_taint(lanes, &mut sel_masks, val, cond);
            }
        }

        if lanes.overflowed() {
            return Err(BDD_OVERFLOW_MSG.into());
        }

        for &(b_idx, i_idx) in kept_coords {
            let inst = &prog.blocks[b_idx].insts[i_idx];
            let ops = effective_reads(prog, inst);
            let off = inst.machine.offset;
            let op = inst.name();

            for (reg, cond) in lanes.collect_tainted_reads(&sel_masks, inst, b_idx, &ops) {
                if !is_select_cond(inst, reg) && lanes.can_execute(b_idx, i_idx, cond) {
                    return Err(format!(
                        "pointer compare mask {reg:?} used outside select at {off:#x} ({op})"
                    ));
                }
            }

            for (reg, cond) in lanes.collect_tainted_reads(&derived, inst, b_idx, &ops) {
                if !lanes.can_execute(b_idx, i_idx, cond) {
                    continue;
                }
                let allowed = if is_status_test(inst, reg) {
                    let alt = lanes
                        .collect_tainted_reads(&altered, inst, b_idx, &[reg])
                        .first()
                        .map_or(Bool::FALSE, |&(_, c)| c);
                    !lanes.can_execute(b_idx, i_idx, alt)
                } else {
                    is_cmp(inst)
                        || alu_data_operands(inst).is_some_and(|data| data.contains(&reg))
                        || load_map
                            .get(&off)
                            .is_some_and(|rec| rec.tag != LoadTag::RootPtr)
                };
                if !allowed {
                    return Err(format!(
                        "node pointer {reg:?} has disallowed use at {off:#x} ({op})"
                    ));
                }
            }
        }

        Ok(())
    }

    fn audit_unpopulated_bits(
        view: &SubstitutedView<'_>,
        lanes: &mut LaneTracker<'_>,
        load_map: &HashMap<usize, LoadRecord>,
        kept_coords: &[(usize, usize)],
    ) -> AuditResult {
        let mut sorted_loads: Vec<(usize, LoadRecord)> =
            load_map.iter().map(|(&off, &rec)| (off, rec)).collect();
        sorted_loads.sort_unstable_by_key(|&(off, _)| off);

        for (load_off, rec) in sorted_loads {
            let Some(field) = rec.tag.into_field() else {
                continue;
            };
            let unpop = field.unpopulated_bits();
            if unpop == 0 {
                continue;
            }
            audit_unpopulated_mask(
                view,
                lanes,
                kept_coords,
                load_off,
                field,
                (rec.block_id, rec.inst_pos),
                unpop,
                0,
            )?;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn audit_unpopulated_mask(
        view: &SubstitutedView<'_>,
        lanes: &mut LaneTracker<'_>,
        kept_coords: &[(usize, usize)],
        load_off: usize,
        field: Field,
        seed_coord: (usize, usize),
        unpop: u32,
        depth: u8,
    ) -> AuditResult {
        let prog = view.ctx.prog;
        let high_suffix_unpop = (!unpop).wrapping_add(1).is_power_of_two();
        let propagates_unpop = |inst: &Inst| -> bool {
            let Fields::Valu(ref valu) = inst.fields else {
                return false;
            };
            let clean_mods = valu.abs == 0
                && valu.neg == 0
                && valu.opsel == 0
                && valu.sdwa.is_none()
                && valu.dpp.is_none();
            if !clean_mods {
                return false;
            }
            if inst.name() == "v_mov_b32" {
                return true;
            }
            high_suffix_unpop
                && matches!(
                    inst.name(),
                    "v_add_nc_u32" | "v_sub_nc_u32" | "v_or_b32" | "v_xor_b32"
                )
        };

        let mut held_vals = HashMap::<Value, Bool>::new();
        let mut progressing = true;
        while progressing && !lanes.overflowed() {
            progressing = false;
            for &b_idx in &view.rpo {
                let blk_ref = &prog.blocks[b_idx];
                if view.keeps_phis(b_idx) {
                    for phi in &blk_ref.phis {
                        let c = lanes.eval_phi_taint(&held_vals, b_idx, phi);
                        progressing |= join_taint(lanes, &mut held_vals, phi.value, c);
                    }
                }
                for (i_idx, inst) in blk_ref.insts.iter().enumerate() {
                    if !view.keeps_inst(b_idx, i_idx) {
                        continue;
                    }
                    let born = if (b_idx, i_idx) == seed_coord {
                        Bool::TRUE
                    } else if propagates_unpop(inst) {
                        let ops = effective_reads(prog, inst);
                        lanes.union_source_taint(&held_vals, inst, b_idx, &ops)
                    } else {
                        Bool::FALSE
                    };
                    for &(reg, val) in &inst.writes {
                        let out =
                            lanes.merge_write_taint(&held_vals, inst, (b_idx, i_idx), reg, born);
                        progressing |= join_taint(lanes, &mut held_vals, val, out);
                    }
                }
            }
            for (val, cond) in view.pass_through_walks(lanes, &held_vals) {
                progressing |= join_taint(lanes, &mut held_vals, val, cond);
            }
        }

        if lanes.overflowed() {
            return Err(BDD_OVERFLOW_MSG.into());
        }

        for &(b_idx, i_idx) in kept_coords {
            let inst = &prog.blocks[b_idx].insts[i_idx];
            if (b_idx, i_idx) == seed_coord || propagates_unpop(inst) {
                continue;
            }
            let ops = effective_reads(prog, inst);
            let live_regs: Vec<Reg> = lanes
                .collect_tainted_reads(&held_vals, inst, b_idx, &ops)
                .into_iter()
                .filter_map(|(reg, cond)| lanes.can_execute(b_idx, i_idx, cond).then_some(reg))
                .collect();

            for reg in live_regs {
                let op = inst.name();
                let Fields::Valu(ref valu) = inst.fields else {
                    return Err(format!(
                        "field load {load_off:#x} ({field:?}) read by non-VALU op {op} at {:#x}",
                        inst.machine.offset
                    ));
                };
                if valu_drops_unpopulated_bits(op, valu, reg, unpop) {
                    continue;
                }
                if depth < 4
                    && let Some(next_unpop) = valu_residual_unpopulated_bits(op, valu, reg, unpop)
                {
                    audit_unpopulated_mask(
                        view,
                        lanes,
                        kept_coords,
                        load_off,
                        field,
                        (b_idx, i_idx),
                        next_unpop,
                        depth + 1,
                    )?;
                    continue;
                }
                return Err(format!(
                    "field load {load_off:#x} ({field:?}) at {:#x} ({op}) may keep unpopulated bits",
                    inst.machine.offset
                ));
            }
        }

        Ok(())
    }

    fn valu_residual_unpopulated_bits(op: &str, valu: &Valu, reg: Reg, unpop: u32) -> Option<u32> {
        let clean_mods = valu.abs == 0
            && valu.neg == 0
            && valu.opsel == 0
            && valu.sdwa.is_none()
            && valu.dpp.is_none();
        if !clean_mods {
            return None;
        }
        let is_reg = |operand: &Operand| operand_regs(operand).first() == Some(&reg);
        let imm_at = |slot: usize| valu.src.get(slot).and_then(decode_int_const);
        match (op, valu.src.as_slice()) {
            ("v_lshrrev_b32", [_, src]) if is_reg(src) => imm_at(0)
                .filter(|&s| (1..32).contains(&s))
                .map(|s| unpop >> s),
            ("v_lshlrev_b32", [_, src]) if is_reg(src) => imm_at(0)
                .filter(|&s| (1..32).contains(&s))
                .map(|s| unpop << s),
            ("v_and_b32", [lhs, rhs]) if is_reg(lhs) => decode_int_const(rhs)
                .map(|m| unpop & m)
                .filter(|&r| r != unpop),
            ("v_and_b32", [lhs, rhs]) if is_reg(rhs) => decode_int_const(lhs)
                .map(|m| unpop & m)
                .filter(|&r| r != unpop),
            _ => None,
        }
    }

    fn valu_drops_unpopulated_bits(op: &str, valu: &Valu, reg: Reg, unpop: u32) -> bool {
        let clean_mods = valu.abs == 0
            && valu.neg == 0
            && valu.opsel == 0
            && valu.sdwa.is_none()
            && valu.dpp.is_none();
        if !clean_mods {
            return false;
        }
        let is_reg = |operand: &Operand| operand_regs(operand).first() == Some(&reg);
        let imm_at = |slot: usize| valu.src.get(slot).and_then(decode_int_const);

        match (op, valu.src.as_slice()) {
            ("v_and_b32", [lhs, rhs]) if is_reg(lhs) => {
                decode_int_const(rhs).is_some_and(|m| m & unpop == 0)
            }
            ("v_and_b32", [lhs, rhs]) if is_reg(rhs) => {
                decode_int_const(lhs).is_some_and(|m| m & unpop == 0)
            }
            ("v_lshrrev_b32", [_, src]) if is_reg(src) => {
                imm_at(0).is_some_and(|s| s < 32 && (unpop >> s) == 0)
            }
            ("v_bfe_u32", [src, _, _]) if is_reg(src) => match (imm_at(1), imm_at(2)) {
                (Some(bit_off), Some(width)) if bit_off < 32 && width < 32 => {
                    ((unpop >> bit_off) & ((1u32 << width) - 1)) == 0
                }
                _ => false,
            },
            _ => false,
        }
    }
}

/// SSA IR block rewriter, checked GFX10 synthetic-instruction encoder, waterfall
/// preservation check, and top-level `substituted` entry point.
mod rewrite {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use crate::ShaderError;
    use crate::gfx10::{Encoding, Instruction};
    use crate::ir::{Block, Exit, Inst, Program, Reg, VCC};

    use super::audit::{BodyRegion, Plan, PlannedGadget, PlannedSite, plan, validate_sites};
    use super::layout::{CANDIDATE_FIELDS, PROCEED};
    use super::marker::{Kind, Synthetic};
    use super::schema::Site;

    #[derive(Clone, Copy)]
    enum LoadValue {
        InlineConst(u8),
        Vgpr(u8),
    }

    struct Gfx10Asm {
        wave64: bool,
        vgprs: u16,
    }

    impl Gfx10Asm {
        fn decode_checked(
            &self,
            encoding: Encoding,
            opcode: u16,
            encoded_word: u32,
            expected_op: &str,
            offset: usize,
        ) -> Result<Inst, &'static str> {
            let machine = Instruction {
                offset,
                encoding,
                opcode,
                words: vec![encoded_word],
            };
            let decoded = crate::ir::inst_of(machine, self.wave64, self.vgprs)
                .map_err(|_| "synthetic GFX10 instruction failed IR decode")?
                .ok_or("synthetic GFX10 instruction dropped by IR")?;
            if decoded.name() != expected_op {
                return Err("synthetic GFX10 instruction decoded with wrong mnemonic");
            }
            Ok(decoded)
        }

        fn decode_raw(
            &self,
            encoding: Encoding,
            opcode: u16,
            encoded_word: u32,
            offset: usize,
        ) -> Result<Inst, &'static str> {
            let machine = Instruction {
                offset,
                encoding,
                opcode,
                words: vec![encoded_word],
            };
            crate::ir::inst_of(machine, self.wave64, self.vgprs)
                .map_err(|_| "listed load replacement failed IR decode")?
                .ok_or("listed load replacement dropped by IR")
        }

        fn encode_smov(&self, dst: u32, src: u32, offset: usize) -> Result<Inst, &'static str> {
            let (op, name) = if self.wave64 {
                (4u32, "s_mov_b64")
            } else {
                (3u32, "s_mov_b32")
            };
            let word = 0xBE80_0000 | (dst << 16) | (op << 8) | src;
            self.decode_checked(Encoding::Sop1, op as u16, word, name, offset)
        }

        fn encode_vcc_ne_zero(&self, vgpr: u32, offset: usize) -> Result<Inst, &'static str> {
            let word = 0x7C00_0000 | (0xC5 << 17) | (vgpr << 9) | 128;
            self.decode_checked(Encoding::Vopc, 0xC5, word, "v_cmp_ne_u32", offset)
        }

        fn encode_cbranch_vccz(&self, offset: usize) -> Result<Inst, &'static str> {
            let word = 0xBF80_0000 | (6 << 16);
            self.decode_checked(Encoding::Sopp, 6, word, "s_cbranch_vccz", offset)
        }

        fn encode_vmov_vgpr(&self, dst: u8, src: u8, offset: usize) -> Result<Inst, &'static str> {
            let word = 0x7E00_0000 | (u32::from(dst) << 17) | (1 << 9) | (256 + u32::from(src));
            self.decode_checked(Encoding::Vop1, 1, word, "v_mov_b32", offset)
        }

        fn encode_vmov_const(&self, dst: u8, k: u8, offset: usize) -> Result<Inst, &'static str> {
            if k > 64 {
                return Err("inline constant exceeds 0..=64");
            }
            let word = 0x7E00_0000 | (u32::from(dst) << 17) | (1 << 9) | (128 + u32::from(k));
            self.decode_checked(Encoding::Vop1, 1, word, "v_mov_b32", offset)
        }

        fn encode_vcmpx_ne_zero(&self, vgpr: u8, offset: usize) -> Result<Inst, &'static str> {
            let word = 0x7C00_0000 | (0xD5 << 17) | (u32::from(vgpr) << 9) | 128;
            self.decode_checked(Encoding::Vopc, 0xD5, word, "v_cmpx_ne_u32", offset)
        }
    }

    /// Rewrites `prog` according to a verified [`Plan`] and rebuilds SSA form.
    pub fn apply(verified: &Plan, prog: &Program) -> Result<Program, ShaderError> {
        let asm = Gfx10Asm {
            wave64: prog.wave64,
            vgprs: prog.vgprs,
        };
        let mut out = crate::ir::rebuilt(prog, |blocks| rewrite_blocks(verified, blocks, &asm))?;
        out.ray_sites = Some(Arc::clone(&verified.active));
        Ok(out)
    }

    fn rewrite_position_gadget(
        pg: &PlannedGadget,
        blocks: &mut [Block],
        asm: &Gfx10Asm,
    ) -> Result<(), &'static str> {
        let g = &pg.gadget;
        if g.block == 0 || g.block + 7 >= blocks.len() {
            return Err("position gadget block range out of bounds");
        }

        // 1. Replace the three separate +0/+16/+32 `global_load_dwordx4` instance matrix loads
        // in original instruction order so overlapping `W -> next X` VGPRs match guest hardware.
        {
            let mat_blk = &mut blocks[g.block + 7];
            let orig = std::mem::take(&mut mat_blk.insts);
            let mut out = Vec::with_capacity(orig.len() + 9);
            let mut matched = [false; 3];
            for inst in orig {
                if let Some(row) = g
                    .matrix
                    .iter()
                    .position(|&(off, _)| off == inst.machine.offset)
                {
                    if inst.name() != "global_load_dwordx4" || matched[row] {
                        return Err("position gadget matrix load mismatch");
                    }
                    matched[row] = true;
                    let (off, dst_v) = g.matrix[row];
                    for col in 0..4u8 {
                        let dst = dst_v
                            .checked_add(col)
                            .ok_or("position matrix dst VGPR overflow")?;
                        let src = pg
                            .pos_bank
                            .checked_add(10 + (row as u8) * 4 + col)
                            .ok_or("position matrix src VGPR overflow")?;
                        out.push(asm.encode_vmov_vgpr(dst, src, off)?);
                    }
                } else {
                    out.push(inst);
                }
            }
            if matched != [true; 3] {
                return Err("position gadget matrix load missing");
            }
            mat_blk.insts = out;
        }

        // 2. Replace ONLY the recognized 53-inst span in `blocks[g.block]` under original EXEC,
        // copying vertices in logical `(v0, v1, v2)` order, setting `flags = 0`, and keeping the
        // original `compare` instruction so `structure.rs` tracks `g.mask` identically.
        {
            let fetch_blk = &mut blocks[g.block];
            if g.span.end > fetch_blk.insts.len()
                || g.compare < g.span.start
                || g.compare >= g.span.end
            {
                return Err("position gadget span out of bounds");
            }
            let compare_inst = fetch_blk.insts[g.compare].clone();
            let orig = std::mem::take(&mut fetch_blk.insts);
            let mut out = Vec::with_capacity(orig.len());
            out.extend(orig[..g.span.start].iter().cloned());
            for (vi, &v_base) in g.vertices.iter().enumerate() {
                for axis in 0..3u8 {
                    let dst = v_base
                        .checked_add(axis)
                        .ok_or("position vertex dst VGPR overflow")?;
                    let src = pg
                        .pos_bank
                        .checked_add(1 + (vi as u8) * 3 + axis)
                        .ok_or("position vertex src VGPR overflow")?;
                    out.push(asm.encode_vmov_vgpr(dst, src, g.loads[vi])?);
                }
            }
            out.push(asm.encode_vmov_const(g.flags, 0, g.start)?);
            out.push(compare_inst);
            out.extend(orig[g.span.end..].iter().cloned());
            fetch_blk.insts = out;
        }

        // 3. Guard `blocks[g.block - 1]` against missing-copy lanes (`valid == 0` in `pos_bank + 0`)
        // right after `v_cmpx_gt_u32 4, kind` and before `s_cbranch_execz`, so missing-copy hits
        // leave `flags = 0`, skip normal reconstruction, and emit the guest default `(0, 0, 0)` normal.
        {
            let guard_blk = &mut blocks[g.block - 1];
            if guard_blk.insts.len() != 5
                || guard_blk.insts[3].name() != "v_cmpx_gt_u32"
                || guard_blk.insts[4].name() != "s_cbranch_execz"
            {
                return Err("position gadget entry guard block shape changed");
            }
            let off = guard_blk.insts[4].machine.offset;
            let valid_guard = asm.encode_vcmpx_ne_zero(pg.pos_bank, off)?;
            guard_blk.insts.insert(4, valid_guard);
        }

        Ok(())
    }

    fn rewrite_blocks(
        verified: &Plan,
        blocks: &mut Vec<Block>,
        asm: &Gfx10Asm,
    ) -> Result<(), &'static str> {
        for pg in &verified.planned_gadgets {
            rewrite_position_gadget(pg, blocks, asm)?;
        }

        for item in &verified.planned_sites {
            let desc = &verified.active.sites[item.site_idx];
            let entry_b = blocks
                .iter()
                .position(|blk| blk.offset == desc.entry)
                .ok_or("walk entry block E missing")?;
            let exit_b = blocks
                .iter()
                .position(|blk| blk.offset == desc.exit)
                .ok_or("walk exit block X missing")?;

            for &root_off in &desc.roots {
                replace_listed_load(blocks, root_off, LoadValue::InlineConst(1), asm)?;
            }

            if let Some(region) = &item.body {
                splice_candidate_loop(item, desc, region, blocks, asm)?;
            } else {
                for &(off, fld) in &desc.loads {
                    let src = fld.slot().map_or(LoadValue::InlineConst(0), |slot| {
                        LoadValue::Vgpr(item.bank.fields + slot)
                    });
                    replace_listed_load(blocks, off, src, asm)?;
                }
                let query_inst = item
                    .marker(Kind::Query)
                    .into_ir_inst_for(desc, desc.entry, asm.wave64);
                blocks[entry_b].insts = vec![query_inst];
                blocks[entry_b].exit = Exit::Jump(exit_b);
            }
        }

        // Insert after splicing to preserve original body instruction indices.
        for item in &verified.planned_sites {
            if let Some(b) = item.bank.init {
                let desc = &verified.active.sites[item.site_idx];
                let init =
                    item.marker(Kind::Init)
                        .into_ir_inst_for(desc, blocks[b].offset, asm.wave64);
                blocks[b].insts.insert(0, init);
            }
        }
        for pg in &verified.planned_gadgets {
            let head_idx = pg.site_indices[0];
            let desc = &verified.active.sites[head_idx];
            let pos_init = Synthetic {
                kind: Kind::PosInit,
                site: verified.active.base_ordinal + head_idx as u32,
                spare: pg.pos_bank,
                fields: 0,
            }
            .into_ir_inst_for(desc, blocks[pg.init_blk].offset, asm.wave64);
            blocks[pg.init_blk].insts.insert(0, pos_init);
        }
        prune_unreachable_blocks(blocks);
        Ok(())
    }

    fn replace_listed_load(
        blocks: &mut [Block],
        offset: usize,
        value: LoadValue,
        asm: &Gfx10Asm,
    ) -> Result<(), &'static str> {
        let mut replaced_any = false;
        for block in blocks.iter_mut() {
            for inst in block.insts.iter_mut() {
                if inst.machine.offset != offset {
                    continue;
                }
                replaced_any = true;
                let src_enc = match value {
                    LoadValue::InlineConst(k) if k <= 64 => 128 + u32::from(k),
                    LoadValue::Vgpr(v) => 256 + u32::from(v),
                    LoadValue::InlineConst(_) => return Err("inline constant exceeds 0..=64"),
                };
                let dst_reg = inst.writes.first().map(|&(r, _)| r);
                *inst = match (dst_reg, value) {
                    (Some(Reg::V(dst_v)), _) => {
                        let word = 0x7E00_0000 | (u32::from(dst_v) << 17) | (1 << 9) | src_enc;
                        asm.decode_raw(Encoding::Vop1, 1, word, offset)?
                    }
                    (Some(Reg::S(dst_s)), LoadValue::InlineConst(_)) if dst_s < 106 => {
                        let word = 0xBE80_0000 | (u32::from(dst_s) << 16) | (3 << 8) | src_enc;
                        asm.decode_raw(Encoding::Sop1, 3, word, offset)?
                    }
                    _ => return Err("unsupported destination register for listed load"),
                };
            }
        }
        if replaced_any {
            Ok(())
        } else {
            Err("listed load not found")
        }
    }

    fn splice_candidate_loop(
        item: &PlannedSite,
        desc: &Site,
        region: &BodyRegion,
        blocks: &mut Vec<Block>,
        asm: &Gfx10Asm,
    ) -> Result<(), &'static str> {
        let cb = desc.body.as_ref().ok_or("candidate body missing")?;

        for &(off, fld) in &desc.loads {
            let src = fld.slot().map_or(LoadValue::InlineConst(0), |slot| {
                LoadValue::Vgpr(item.bank.fields + slot)
            });
            replace_listed_load(blocks, off, src, asm)?;
        }
        for &(off, fld) in &cb.loads {
            let src = fld.slot().map_or(LoadValue::InlineConst(0), |slot| {
                LoadValue::Vgpr(item.bank.spare + CANDIDATE_FIELDS + slot)
            });
            replace_listed_load(blocks, off, src, asm)?;
        }

        let base_id = blocks.len();
        let (head_b, cand_b, commit_b, done_b) = (base_id, base_id + 1, base_id + 2, base_id + 3);
        let new_blk = |offset: usize, insts: Vec<Inst>, exit: Exit| Block {
            offset,
            preds: Vec::new(),
            phis: Vec::new(),
            insts,
            exit,
        };

        let (c_pos, j_pos) = (region.start, region.rejoin);
        let (body_entry, split_tail) = if c_pos.1 == 0 && region.prelude.is_empty() {
            (c_pos.0, None)
        } else {
            let slice_end = if c_pos.0 == j_pos.0 {
                j_pos.1
            } else {
                blocks[c_pos.0].insts.len()
            };
            let mut tail_insts: Vec<Inst> = region
                .prelude
                .iter()
                .map(|&p_idx| blocks[c_pos.0].insts[p_idx].clone())
                .collect();
            tail_insts.extend_from_slice(&blocks[c_pos.0].insts[c_pos.1..slice_end]);
            let tail_exit = if c_pos.0 == j_pos.0 {
                Exit::Jump(commit_b)
            } else {
                blocks[c_pos.0].exit
            };
            (base_id + 4, Some(new_blk(cb.c, tail_insts, tail_exit)))
        };

        let truncate_j = c_pos.1 == 0 || c_pos.0 != j_pos.0;
        if truncate_j {
            blocks[j_pos.0].insts.truncate(j_pos.1);
            blocks[j_pos.0].exit = Exit::Jump(commit_b);
        }

        let (save_vcc, restore_vcc) = match item.vcc_backup {
            Some(backup_s) => (
                Some(asm.encode_smov(u32::from(backup_s), u32::from(VCC), desc.entry)?),
                Some(asm.encode_smov(u32::from(VCC), u32::from(backup_s), desc.exit)?),
            ),
            None => (None, None),
        };

        let mut e_insts = vec![
            item.marker(Kind::Trace)
                .into_ir_inst_for(desc, desc.entry, asm.wave64),
        ];
        e_insts.extend(save_vcc);
        blocks[item.entry_blk].insts = e_insts;
        blocks[item.entry_blk].exit = Exit::Jump(head_b);

        let proceed_inst = item
            .marker(Kind::Proceed)
            .into_ir_inst_for(desc, desc.entry, asm.wave64);
        let cmp_inst = asm.encode_vcc_ne_zero(u32::from(item.bank.spare + PROCEED), desc.entry)?;
        let br_inst = asm.encode_cbranch_vccz(desc.entry)?;

        let mut done_insts = vec![
            item.marker(Kind::Committed)
                .into_ir_inst_for(desc, desc.exit, asm.wave64),
        ];
        done_insts.extend(restore_vcc);

        blocks.push(new_blk(
            desc.entry,
            vec![proceed_inst, cmp_inst, br_inst],
            Exit::Branch {
                taken: done_b,
                not_taken: cand_b,
            },
        ));
        blocks.push(new_blk(
            cb.c,
            vec![
                item.marker(Kind::Candidate)
                    .into_ir_inst_for(desc, cb.c, asm.wave64),
            ],
            Exit::Jump(body_entry),
        ));
        blocks.push(new_blk(
            cb.j,
            vec![
                item.marker(Kind::Commit)
                    .into_ir_inst_for(desc, cb.j, asm.wave64),
            ],
            Exit::Jump(head_b),
        ));
        blocks.push(new_blk(desc.exit, done_insts, Exit::Jump(item.exit_blk)));
        if let Some(tail_blk) = split_tail {
            blocks.push(tail_blk);
        }
        Ok(())
    }

    fn prune_unreachable_blocks(blocks: &mut Vec<Block>) {
        let mut reachable = vec![false; blocks.len()];
        let mut work = vec![0usize];
        reachable[0] = true;
        while let Some(curr) = work.pop() {
            for succ in blocks[curr].exit.successors() {
                if !reachable[succ] {
                    reachable[succ] = true;
                    work.push(succ);
                }
            }
        }

        let mut id_map = vec![usize::MAX; blocks.len()];
        let mut kept_count = 0usize;
        for (old_idx, &is_kept) in reachable.iter().enumerate() {
            if is_kept {
                id_map[old_idx] = kept_count;
                kept_count += 1;
            }
        }

        let original = std::mem::take(blocks);
        blocks.reserve(kept_count);
        for (old_idx, mut blk) in original.into_iter().enumerate() {
            if !reachable[old_idx] {
                continue;
            }
            blk.exit = match blk.exit {
                Exit::Jump(dst) => Exit::Jump(id_map[dst]),
                Exit::Branch { taken, not_taken } => Exit::Branch {
                    taken: id_map[taken],
                    not_taken: id_map[not_taken],
                },
                other => other,
            };
            blocks.push(blk);
        }
    }

    /// Substitutes all cataloged or auto-recognized BVH walk sites in `prog` (decoded from `container`)
    /// with synthetic host ray-query instructions when every BDD soundness and waterfall-preservation check passes.
    pub fn substituted(
        container: &crate::Container,
        native: &crate::NativeProgram,
        prog: &Program,
    ) -> Option<Program> {
        let _tracy_span = pegasus_tracy::zone!("shader: ray-query sites");
        let shader_hash = crate::emit::by_hash::hash(container);
        let plan_result = if let Some(catalog_res) = plan(shader_hash, native, prog) {
            catalog_res
        } else {
            let has_bvh = prog.blocks.iter().any(|blk| {
                blk.insts
                    .iter()
                    .any(|inst| inst.name().starts_with("image_bvh"))
            });
            if !has_bvh {
                return None;
            }
            let recognized = crate::emit::bvh_auto::recognize(native, prog)?;
            validate_sites(
                0,
                recognized.sites,
                recognized.lds_init,
                recognized.pos_gadgets,
                native,
                prog,
            )
        };
        let verified = match plan_result {
            Ok(p_plan) => p_plan,
            Err(why) => {
                note(shader_hash, &format!("translated with its walks: {why}"));
                return None;
            }
        };

        match apply(&verified, prog) {
            Ok(rewritten) if !waterfall_proofs_preserved(native, prog, &rewritten) => {
                note(
                    shader_hash,
                    "translated with its walks: per-lane resource loop proof regressed after substitution",
                );
                None
            }
            Ok(rewritten) => {
                let count = verified.len();
                let mode = verified.mode_description();
                note(
                    shader_hash,
                    &format!("{count} sites as host ray queries ({mode})"),
                );
                Some(rewritten)
            }
            Err(err) => {
                note(
                    shader_hash,
                    &format!("translated with its walks: rewrite failed: {err}"),
                );
                None
            }
        }
    }

    fn waterfall_proofs_preserved(
        native: &crate::NativeProgram,
        before_prog: &Program,
        after_prog: &Program,
    ) -> bool {
        let proven_set = |prog: &Program| -> Option<BTreeSet<(usize, usize)>> {
            let st = crate::structure::structure(prog).ok()?;
            let tracked =
                crate::resource::track(prog, &native.layout, native.stage, Some(&st)).ok()?;
            Some(BTreeSet::from_iter(
                tracked.waterfall.compares.iter().copied(),
            ))
        };

        let Some(before) = proven_set(before_prog) else {
            return true;
        };
        let offsets: BTreeSet<usize> = before
            .iter()
            .map(|&(b_idx, i_idx)| before_prog.blocks[b_idx].insts[i_idx].machine.offset)
            .collect();
        let Some(after) = proven_set(after_prog) else {
            return offsets.is_empty();
        };

        after_prog.blocks.iter().enumerate().all(|(b_idx, blk)| {
            blk.insts.iter().enumerate().all(|(i_idx, inst)| {
                !offsets.contains(&inst.machine.offset) || after.contains(&(b_idx, i_idx))
            })
        })
    }

    /// Writes one RT-HOST diagnostic line for `shader_hash`.
    pub fn note(shader_hash: u64, message: &str) {
        eprintln!("RT-HOST {shader_hash:016x}: {message}");
    }
}
