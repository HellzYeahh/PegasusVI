//! IR to DXIL, one machine instruction at a time (decision 0003).
//!
//! Every register dword is an `i32` (SCC an `i1`); float operations bitcast
//! their operands. Lane masks exist only as the per-lane booleans of
//! structurisation; branches and guards are built from them. A value the
//! emitter cannot express is `Missing` with a reason, and only fails the
//! program when something with an effect (an export, a branch) needs it.

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::collections::{HashMap, HashSet};
use std::num::NonZeroU32;

use super::UserData;
use super::bitcode::{Attr, Bin, Cast, FxHasher, Rmw, Term, V, pred};
use super::container::SigElement;
use super::shader::{Shader, flags};
use crate::ShaderError;
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::io::{Barycentric, Export, Input, Interp, Io, Target};
use crate::ir::{BranchWay, EXEC, Exit, Inst, Left, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, ResourceType, RootType, StageIo, Usage, UsedResource};
use crate::resource::{Address, CODE, MEMORY, Resources, Role, Site, Source};
use crate::structure::{Atom, Bool, LaneExit};
use crate::structure::{ReorderedDag, Structured};

/// 16-bit half-width typed buffer load/store lowering helper.
#[path = "halves.rs"]
mod halves;
/// Software BVH node intersection helper (`image_bvh_intersect_ray`).
#[path = "intersect.rs"]
pub(super) mod intersect;
/// Dynamic mesh shader `setMeshOutputCounts` & double-emit elimination analysis.
#[path = "lower/mesh_dynamic.rs"]
mod mesh_dynamic;
/// Byte permutation (`v_perm_b32`) and dynamic VGPR indexing (`v_movrels_b32`) lowering.
#[path = "lower/perm.rs"]
mod perm;
/// Hardware DXR 1.1 `RayQuery` lowering for known console BVH traversal sites (`emit::sites`).
#[path = "rayquery.rs"]
mod rayquery;

type TableSlot = (u8, u32);
type SlotLookupKey = (usize, Site, u8);
type PendingPhi = (V, usize, usize);
type FxBuildHasher = std::hash::BuildHasherDefault<FxHasher>;
#[cfg(all(test, windows))]
type TypedAccessRecord = (String, [i64; 2], Option<i64>);
type ConstantReadSpan = (u8, u32, u32, u32);
type MeetingCounters = [u32; 2];
type ValuePhiMap = HashMap<Value, Vec<Value>>;
type ValueSiteMap = HashMap<Value, Vec<Site>>;
type SiteSetMap = HashMap<Site, HashSet<Site>>;
type SiteUseListMap = HashMap<Site, Vec<(Site, u8)>>;
type SiteFlagSet = HashSet<Site>;
type BoolCacheKey = (usize, bool, Bool);
type ParamBindMap = HashMap<Value, (usize, u32)>;
type DescSourceMap<'a> = HashMap<(Site, bool), &'a Source>;
type SiteAddrMap = HashMap<Site, Address>;
type SiteExportMap<'a> = HashMap<Site, &'a Export>;
type SiteInterpMap<'a> = HashMap<Site, &'a Interp>;
type HalfOutputMap = HashMap<u8, (bool, Option<u8>)>;
type DefBlockMap = HashMap<Value, usize>;
type LiveGuardMap = HashMap<(usize, V), V>;
type OpenQueryMap = HashMap<u32, rayquery::OpenQuery>;
type LdsMeetPlan = Option<(Vec<bool>, Vec<LdsMeeting>)>;
type BatchWindow = Option<(u32, u32)>;
type OptMaskVec = Option<Vec<bool>>;
type BlockIdxSet = HashSet<usize>;
/// `(phi_value, pred_index)` incoming edges proven to reach a live read.
type LiveEdgeSet = HashSet<(Value, usize)>;

type Why = &'static str;

/// How an interpolation evaluates an input channel.
#[derive(Debug, Clone, Copy)]
enum Eval {
    /// Loaded with this DXIL interpolation mode (1: constant, P0).
    Mode(u8),
    /// From the vertex values of a constant element: P0 when `p0`, plus
    /// i (P1 - P0), plus j (P2 - P0), weights as floats.
    Weights {
        p0: bool,
        i: Option<V>,
        j: Option<V>,
    },
}

#[derive(Debug, Clone, Copy)]
enum Val {
    I32(V),
    Bit(V),
    Missing(Why),
}

pub(crate) struct Lowered {
    pub dxil: Vec<u8>,
    #[cfg(all(test, windows))]
    #[allow(dead_code)]
    pub(super) typed_buffer_accesses: Vec<TypedAccessRecord>,
    /// Bit `n` marks static sampler `n` as comparison-filtered.
    pub cmp_samplers: u64,
    pub root_cbvs: Vec<u8>,
    pub root_srvs: Vec<u8>,
    pub root_uavs: Vec<u8>,
    /// Table slots accessed exclusively as 16-bit halves (`HostShader::half_views`).
    pub half_views: Vec<TableSlot>,
    /// Count of typed buffer operations emitted using 16-bit half paths.
    pub(crate) half_accesses: u32,
    /// Constant-buffer table byte-range telemetry (`HostShader::constant_reads`).
    pub constant_reads: Vec<ConstantReadSpan>,
    /// Descriptor-table entries referenced strictly as heap view slots (`HostShader::slot_views`).
    pub slot_views: Vec<TableSlot>,
    /// Split-wave LDS barrier counts: `[emitted, elided]`.
    pub lds_meetings: MeetingCounters,
    pub user_data: Vec<UserData>,
    pub samplers: Vec<[u32; 4]>,
    /// Required host wave size, when wave-sensitive ops are lowered.
    pub wave_size: Option<u32>,
    /// Compiler 3.0 promoted `space2` bindings emitted in DXIL/PSV0.
    pub promoted: Vec<super::promote::PromotedBinding>,
    /// True iff any UAV handle (`props.0 & 0x1000 != 0`) targeted a non-Table/non-Descriptor
    /// source (e.g. `RootType::ResourceHeap` dynamic heap index).
    pub writes_resource_heap: bool,
}

pub(crate) struct Parts<'a> {
    pub native: &'a NativeProgram,
    pub p: &'a Program,
    pub st: &'a Structured,
    pub io: &'a Io,
    pub res: &'a Resources,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    pub prims: Vec<SigElement>,
    /// Mesh: what the group id arrives multiplied by.
    pub mesh_stride: u32,
}

/// Stripped-branch site upgrades requested for the next lowering retry.
struct StrippedAsk {
    group: Vec<usize>,
    loops: Vec<usize>,
    wavewise: Vec<usize>,
}

/// Internal control outcome of a single lowering pass.
enum Stop {
    /// A phi consumed an unlowerable incoming operand; retry with it marked missing.
    Retry(Value, Why),
    /// Stripped branch sites requiring refined group/wave liveness barriers on retry.
    Ask(StrippedAsk),
    Fail(ShaderError),
}

pub(crate) fn lower(parts: &Parts) -> Result<Lowered, ShaderError> {
    let _tracy_scope = pegasus_tracy::zone!("shader: lower");
    let invariant = SharedAnalysis::build(parts);
    let mut missing_phis = HashMap::new();
    let mut group_ask = HashSet::new();
    let mut lockstep_loops = HashSet::new();
    let mut wavewise_ask = HashSet::new();
    loop {
        // Reset per-attempt live-quad counters so only the committed pass is reported.
        LIVE_QUADS.set([0, 0]);
        let attempt = Lower::new(
            parts,
            &invariant,
            &missing_phis,
            &group_ask,
            &lockstep_loops,
            &wavewise_ask,
        )
        .run();
        match attempt {
            Ok(result) => return Ok(result),
            Err(Stop::Retry(phi_val, reason)) => {
                if missing_phis.insert(phi_val, reason).is_some() {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "phi missing-value fixpoint failed to converge",
                    });
                }
            }
            Err(Stop::Ask(req)) => {
                let prev_total = group_ask.len() + lockstep_loops.len() + wavewise_ask.len();
                group_ask.extend(req.group);
                lockstep_loops.extend(req.loops);
                wavewise_ask.extend(req.wavewise);
                let next_total = group_ask.len() + lockstep_loops.len() + wavewise_ask.len();
                if next_total == prev_total {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "stripped-branch liveness fixpoint failed to converge",
                    });
                }
            }
            Err(Stop::Fail(err)) => return Err(err),
        }
    }
}

const TWO_PI: f32 = std::f32::consts::TAU;
/// `s_sendmsg` id of a mesh or NGG stage's output allocation request.
const GS_ALLOC_REQ: u16 = 9;

/// The f16 bits of inline float constant `c` (240..=248: 0.5, -0.5, 1.0,
/// -1.0, 2.0, -2.0, 4.0, -4.0, 1/(2 pi)).
fn inline_f16(c: u8) -> u32 {
    [
        0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
    ][usize::from(c - 240)]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Numeric {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// A GFX10 buffer format (the unified format of typed buffer loads): the
/// channel widths from the lowest bits up, and how the channels convert.
/// Formats are numbered in families (`8`, `16`, `8_8`, ...: AMD names
/// list channels from the highest bits), each with its numeric formats in
/// the order unorm, snorm, uscaled, sscaled, uint, sint, float.
fn buffer_format(format: u8) -> Option<(&'static [u32], Numeric)> {
    use Numeric::*;
    const NORM: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    const ALL: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    const WIDE: &[Numeric] = &[Uint, Sint, Float];
    // Numbers and order from LLVM's `UfmtGFX10` (`SIDefines.h`); the GFX10
    // buffer formats have no 5_9_9_9. Channel order from Mesa
    // (`ac_formats.c`): R11G11B10_FLOAT is 10_11_11, and 10_10_10_2 has
    // its 2-bit channel in the lowest bits.
    const FAMILIES: [(&[u32], &[Numeric]); 14] = [
        (&[8], NORM),
        (&[16], ALL),
        (&[8, 8], NORM),
        (&[32], WIDE),
        (&[16, 16], ALL),
        (&[11, 11, 10], ALL),     // 10_11_11
        (&[10, 11, 11], ALL),     // 11_11_10
        (&[2, 10, 10, 10], NORM), // 10_10_10_2
        (&[10, 10, 10, 2], NORM), // 2_10_10_10
        (&[8, 8, 8, 8], NORM),
        (&[32, 32], WIDE),
        (&[16, 16, 16, 16], ALL),
        (&[32, 32, 32], WIDE),
        (&[32, 32, 32, 32], WIDE),
    ];
    let mut n = usize::from(format.checked_sub(1)?);
    for (bits, numerics) in FAMILIES {
        if n < numerics.len() {
            return Some((bits, numerics[n]));
        }
        n -= numerics.len();
    }
    None
}

/// Left-shift count that promotes an unsigned 10/11-bit packed float or 16-bit
/// half channel into IEEE-754 binary16 layout prior to `legacyF16ToF32`.
#[inline]
fn half_shift(bit_width: u32) -> u32 {
    debug_assert!(
        matches!(bit_width, 10 | 11 | 16),
        "unsupported small float width {bit_width}"
    );
    match bit_width {
        16 => 0,
        11 => 4,
        10 => 5,
        _ => 15 - bit_width,
    }
}

/// Precomputed SSA def-use and descriptor-load index shared across all lowering
/// retry attempts so descriptor-use queries remain O(deg) instead of O(N^2).
#[derive(Default)]
pub(super) struct ReaderIndex {
    /// Mapping from SSA value to every phi value that consumes it.
    pub(super) phis: ValuePhiMap,
    /// Mapping from SSA value to every instruction site reading it.
    pub(super) insts: ValueSiteMap,
    /// Mapping from descriptor load site to descriptor consumer sites.
    pub(super) taken: SiteSetMap,
    /// Resource descriptors drawing leaves from a scalar load: `(consumer_site, first_dword)`.
    pub(super) loaded_uses: SiteUseListMap,
    /// Scalar loads whose output dwords feed at least one sampler descriptor.
    pub(super) sampler_loads: SiteFlagSet,
}

pub(super) type Readers = ReaderIndex;

impl ReaderIndex {
    fn index_program(program: &Program) -> Self {
        let mut idx = Self::default();
        for (blk_idx, blk) in program.blocks.iter().enumerate() {
            for phi in &blk.phis {
                for &incoming in &phi.args {
                    idx.phis.entry(incoming).or_default().push(phi.value);
                }
            }
            for (inst_idx, insn) in blk.insts.iter().enumerate() {
                for &(_, val) in &insn.reads {
                    idx.insts.entry(val).or_default().push((blk_idx, inst_idx));
                }
            }
        }
        idx
    }

    fn build(program: &Program, resources: &Resources) -> Self {
        let mut idx = Self::index_program(program);
        for desc in &resources.descriptors {
            let mut recorded_loads = Vec::new();
            for leaf in desc.source.leaves() {
                match *leaf {
                    Source::Loaded { load, first } => {
                        idx.taken.entry(load).or_default().insert(desc.site);
                        if desc.role == Role::Sampler {
                            idx.sampler_loads.insert(load);
                        } else if !recorded_loads.contains(&load) {
                            recorded_loads.push(load);
                            idx.loaded_uses
                                .entry(load)
                                .or_default()
                                .push((desc.site, first));
                        }
                    }
                    Source::Fetched { load, .. } => {
                        idx.taken.entry(load).or_default().insert(desc.site);
                    }
                    _ => {}
                }
            }
        }
        idx
    }

    #[cfg(test)]
    pub(super) fn from_program(program: &Program) -> Self {
        Self::index_program(program)
    }
}

/// Program-invariant precomputed lookup tables constructed once per [`lower`]
/// invocation and borrowed across retry attempts.
struct SharedAnalysis<'a> {
    phi_at: HashMap<Value, (usize, usize)>,
    readers: ReaderIndex,
    params: ParamBindMap,
    descriptors: DescSourceMap<'a>,
    scalar: SiteAddrMap,
    exports: SiteExportMap<'a>,
    interps: SiteInterpMap<'a>,
    def_block: DefBlockMap,
    fp16_modes: Vec<Option<u8>>,
    /// Lazily populated [`all_lane_blocks`] mask; computed only when needed.
    whole_blocks: OnceCell<OptMaskVec>,
    every: OptMaskVec,
    left: Vec<Left>,
    half_outputs: HalfOutputMap,
    writes_uavs: bool,
}

impl<'a> SharedAnalysis<'a> {
    fn build(parts: &'a Parts<'a>) -> Self {
        let program = parts.p;
        let mut phi_locations = HashMap::new();
        let mut def_blocks = HashMap::new();
        for (blk_idx, blk) in program.blocks.iter().enumerate() {
            for (phi_idx, phi) in blk.phis.iter().enumerate() {
                phi_locations.insert(phi.value, (blk_idx, phi_idx));
                def_blocks.insert(phi.value, blk_idx);
            }
            for insn in &blk.insts {
                for &(_, written) in &insn.writes {
                    def_blocks.insert(written, blk_idx);
                }
            }
        }

        let mut interp_map: SiteInterpMap<'a> = parts
            .io
            .interps
            .iter()
            .map(|(site, interp)| (*site, interp))
            .collect();
        // Register first-half interpolation sites whose outputs are also consumed
        // directly (e.g. f16 pair packing in pixel shaders).
        for (_, interp) in &parts.io.interps {
            if let Interp::Interpolated { first, .. } = interp {
                for &first_site in first {
                    interp_map.entry(first_site).or_insert(interp);
                }
            }
        }

        let whole_cache = OnceCell::new();
        let stripped_branches = crate::ir::left(program);
        let every_mask = if stripped_branches.is_empty() {
            None
        } else {
            whole_cache
                .get_or_init(|| all_lane_blocks(parts.st))
                .clone()
        };

        let has_uav_writes = program.blocks.iter().any(|blk| {
            blk.insts.iter().any(|insn| {
                matches!(insn.fields, Fields::Image { .. } | Fields::Buffer { .. })
                    && (insn.name().contains("store") || insn.name().contains("atomic"))
            })
        });

        Self {
            phi_at: phi_locations,
            readers: ReaderIndex::build(program, parts.res),
            params: parts
                .res
                .params
                .iter()
                .map(|&(val, rp, dw)| (val, (rp, dw)))
                .collect(),
            descriptors: parts
                .res
                .descriptors
                .iter()
                .map(|desc| ((desc.site, desc.role == Role::Sampler), &desc.source))
                .collect(),
            scalar: parts.res.scalar.iter().copied().collect(),
            exports: parts.io.exports.iter().map(|exp| (exp.site, exp)).collect(),
            interps: interp_map,
            def_block: def_blocks,
            fp16_modes: compute_f16_round_modes(program),
            every: every_mask,
            whole_blocks: whole_cache,
            left: if crate::ir::empty_waves_tracked() {
                stripped_branches
            } else {
                Vec::new()
            },
            half_outputs: half_outputs(&parts.native.io, &parts.outputs),
            writes_uavs: has_uav_writes,
        }
    }

    fn converged_blocks(&self, structured: &Structured) -> Option<&[bool]> {
        self.whole_blocks
            .get_or_init(|| all_lane_blocks(structured))
            .as_deref()
    }
}

/// Upper bound on path-predicate clauses tracked during reverse join reachability.
const MAX_PATH_CONDS: usize = 4;

/// Subset-pruned memoization table for [`Lower::collect_live_phi_edges`] reverse traversals.
/// Each entry stores a join value paired with a canonical sorted set of at most
/// [`MAX_PATH_CONDS`] active path predicates.
struct PathSetCache<C> {
    visited: HashSet<(Value, [Option<C>; MAX_PATH_CONDS]), FxBuildHasher>,
}

impl<C> Default for PathSetCache<C> {
    fn default() -> Self {
        Self {
            visited: HashSet::default(),
        }
    }
}

impl<C: Copy + Ord + std::hash::Hash> PathSetCache<C> {
    /// Returns `true` and records `(join_val, predicates)` if no subset of
    /// `predicates` has already been explored from `join_val`.
    fn first(&mut self, join_val: Value, predicates: &[C]) -> bool {
        debug_assert!(predicates.len() <= MAX_PATH_CONDS);
        let mut canonical = [None; MAX_PATH_CONDS];
        let mut unique_len = 0usize;
        for &pred_item in predicates {
            if !canonical[..unique_len].contains(&Some(pred_item)) {
                canonical[unique_len] = Some(pred_item);
                unique_len += 1;
            }
        }
        canonical[..unique_len].sort_unstable();

        // Check subsets from largest (exact repeat) down to empty set.
        let mask_limit = 1u32 << unique_len;
        for bits in (0u32..mask_limit).rev() {
            let mut subset = [None; MAX_PATH_CONDS];
            let mut out_len = 0usize;
            for idx in 0..unique_len {
                if (bits & (1u32 << idx)) != 0 {
                    subset[out_len] = canonical[idx];
                    out_len += 1;
                }
            }
            if self.visited.contains(&(join_val, subset)) {
                return false;
            }
        }
        self.visited.insert((join_val, canonical));
        true
    }
}

/// Integer and float arithmetic emitted into one block, in call order. Constants are made
/// where they are asked for, so a computation written with it creates its values in exactly
/// its own order, which keeps the emitted module stable from build to build.
struct BlockMath<'s> {
    s: &'s mut Shader,
    block: usize,
}

/// The largest code of an unsigned normalized format `width` bits wide.
fn unorm_max(width: u32) -> u64 {
    u64::MAX >> (64 - width)
}

/// `Q = floor(a * 2^32 / d)` from [`BlockMath::unit_quotient`].
struct UnitQuotient {
    q: V,
    /// `a * r` and the divisor constant, from which the division's remainder follows; `None`
    /// when `r` is 1 and the remainder is `a` itself.
    scaled_rest: Option<(V, V)>,
    /// `floor(2^32 / d) < 2^24`: small codes can leave `Q` with fewer than 25 bits.
    few_bits_possible: bool,
}

impl BlockMath<'_> {
    fn k(&mut self, value: u64) -> V {
        self.s.m.i32(value as u32)
    }

    fn op(&mut self, op: Bin, x: V, y: V) -> V {
        self.s.m.bin(self.block, op, x, y)
    }

    fn test(&mut self, predicate: u8, x: V, y: V) -> V {
        self.s.m.cmp(self.block, predicate, x, y)
    }

    fn pick(&mut self, cond: V, yes: V, no: V) -> V {
        self.s.m.select(self.block, cond, yes, no)
    }

    fn uint_to_float(&mut self, x: V) -> V {
        let f32t = self.s.t.f32;
        self.s.m.cast(self.block, Cast::UiToFp, x, f32t)
    }

    fn float_bits(&mut self, x: V) -> V {
        let i32t = self.s.t.i32;
        self.s.m.cast(self.block, Cast::Bitcast, x, i32t)
    }

    fn bits_float(&mut self, x: V) -> V {
        let f32t = self.s.t.f32;
        self.s.m.cast(self.block, Cast::Bitcast, x, f32t)
    }

    fn widen(&mut self, flag: V) -> V {
        let i32t = self.s.t.i32;
        self.s.m.cast(self.block, Cast::ZExt, flag, i32t)
    }

    /// The binary16 bits (low 16 of the result) of the float `value`, in integer arithmetic:
    /// rounded to nearest even, or toward zero when `toward_zero`. Float denormals count as
    /// zero, NaNs keep the top of their payload and come out quiet, and values past the half
    /// range become infinity (the largest finite half when rounding toward zero).
    fn f32_to_half_bits(&mut self, value: V, toward_zero: bool) -> V {
        let bits = self.float_bits(value);
        let (k13, k16, k31) = (self.k(13), self.k(16), self.k(31));
        let high = self.op(Bin::LShr, bits, k16);
        let sign_mask = self.k(0x8000);
        let sign = self.op(Bin::And, high, sign_mask);
        let magnitude_mask = self.k(0x7FFF_FFFF);
        let magnitude = self.op(Bin::And, bits, magnitude_mask);
        let (normal, f32_infinity) = self.half_normal(magnitude, k13, toward_zero);
        let subnormal = self.half_subnormal(magnitude, k31, toward_zero);
        let half_min_normal = self.k(0x3880_0000);
        let tiny = self.test(pred::IULT, magnitude, half_min_normal);
        let finite = self.pick(tiny, subnormal, normal);
        // A NaN keeps its top ten payload bits and is made quiet.
        let is_nan = self.test(pred::IUGT, magnitude, f32_infinity);
        let payload = self.op(Bin::LShr, magnitude, k13);
        let (payload_mask, quiet) = (self.k(0x3FF), self.k(0x7E00));
        let payload = self.op(Bin::And, payload, payload_mask);
        let nan = self.op(Bin::Or, payload, quiet);
        let unsigned = self.pick(is_nan, nan, finite);
        self.op(Bin::Or, unsigned, sign)
    }

    /// The half of a float magnitude in the normal half range: exponent rebased from 127 to
    /// 15, mantissa cut to 10 bits, then saturated. Also returns the float infinity constant.
    fn half_normal(&mut self, magnitude: V, k13: V, toward_zero: bool) -> (V, V) {
        let rebias = self.k(0x3800_0000);
        let rebased = self.op(Bin::Sub, magnitude, rebias);
        let cut = if toward_zero {
            self.op(Bin::LShr, rebased, k13)
        } else {
            // Add just under half an ulp, plus one more when the kept part is odd.
            let one = self.k(1);
            let kept = self.op(Bin::LShr, rebased, k13);
            let odd = self.op(Bin::And, kept, one);
            let under_half = self.k(0xFFF);
            let nudged = self.op(Bin::Add, rebased, under_half);
            let nudged = self.op(Bin::Add, nudged, odd);
            self.op(Bin::LShr, nudged, k13)
        };
        let infinity = self.k(0x7C00);
        let ceiling = self.k(if toward_zero { 0x7BFF } else { 0x7C00 });
        let too_big = self.test(pred::IUGE, cut, infinity);
        let cut = self.pick(too_big, ceiling, cut);
        let f32_infinity = self.k(0x7F80_0000);
        let was_infinite = self.test(pred::EQ, magnitude, f32_infinity);
        (self.pick(was_infinite, infinity, cut), f32_infinity)
    }

    /// The half of a float magnitude below the normal half range: the significand shifted
    /// into units of 2^-24 (at most 31 places), rounded as asked.
    fn half_subnormal(&mut self, magnitude: V, k31: V, toward_zero: bool) -> V {
        let k23 = self.k(23);
        let exponent = self.op(Bin::LShr, magnitude, k23);
        let k126 = self.k(126);
        let shift = self.op(Bin::Sub, k126, exponent);
        let too_far = self.test(pred::IUGT, shift, k31);
        let shift = self.pick(too_far, k31, shift);
        let (fraction_mask, hidden_bit, zero) = (self.k(0x7F_FFFF), self.k(0x80_0000), self.k(0));
        let significand = self.op(Bin::And, magnitude, fraction_mask);
        let significand = self.op(Bin::Or, significand, hidden_bit);
        let f32_denormal = self.test(pred::EQ, exponent, zero);
        let significand = self.pick(f32_denormal, zero, significand);
        let kept = self.op(Bin::LShr, significand, shift);
        if toward_zero {
            return kept;
        }
        let one = self.k(1);
        let half_at = self.op(Bin::Sub, shift, one);
        let half = self.op(Bin::LShr, significand, half_at);
        let half = self.op(Bin::And, half, one);
        let below_mask = self.op(Bin::Shl, one, half_at);
        let below_mask = self.op(Bin::Sub, below_mask, one);
        let below = self.op(Bin::And, significand, below_mask);
        let below_nonzero = self.test(pred::NE, below, zero);
        let below_nonzero = self.widen(below_nonzero);
        let odd = self.op(Bin::And, kept, one);
        let not_a_low_tie = self.op(Bin::Or, below_nonzero, odd);
        let up = self.op(Bin::And, half, not_a_low_tie);
        self.op(Bin::Add, kept, up)
    }

    /// `Q = floor(a * 2^32 / d)` for `d = 2^w - 1`, as `a * K + floor(a * r / d)` with
    /// `K = floor(2^32 / d)` and `r = 2^32 mod d`; the second term is 0 when `r` is 1 (widths
    /// dividing 32). `divisor` is the constant `d` when the caller has made it already.
    fn unit_quotient(&mut self, a: V, w: u32, divisor: Option<V>) -> UnitQuotient {
        let d = unorm_max(w);
        let whole = (1u64 << 32) / d;
        let rest = (1u64 << 32) % d;
        let whole_k = self.k(whole);
        let mut q = self.op(Bin::Mul, a, whole_k);
        let mut scaled_rest = None;
        if rest != 1 {
            let rest_k = self.k(rest);
            let divisor = divisor.unwrap_or_else(|| self.k(d));
            let product = self.op(Bin::Mul, a, rest_k);
            let more = self.op(Bin::UDiv, product, divisor);
            q = self.op(Bin::Add, q, more);
            scaled_rest = Some((product, divisor));
        }
        UnitQuotient {
            q,
            scaled_rest,
            few_bits_possible: whole < 1 << 24,
        }
    }

    /// How many low bits of `q` lie past 24 significant ones (1 to 8; 0 when `q < 2^24`),
    /// read off the float exponent of `q >> 8`, which converts exactly. Also returns the
    /// constant 23 it made, for the caller's exponent field.
    fn bits_past_24_from_exponent(&mut self, q: V) -> (V, V) {
        let k8 = self.k(8);
        let top = self.op(Bin::LShr, q, k8);
        let top = self.uint_to_float(top);
        let top = self.float_bits(top);
        let k23 = self.k(23);
        let exponent = self.op(Bin::LShr, top, k23);
        // Exponent bias plus the 8 bits shifted out and 7 more: a 25-bit `q` drops 1.
        let offset = self.k(127 + 15);
        let past = self.op(Bin::Sub, exponent, offset);
        let zero = self.k(0);
        let limit = self.k(1 << 24);
        let fits = self.test(pred::IULT, q, limit);
        (self.pick(fits, zero, past), k23)
    }

    /// `q` with its low `dropped` bits removed, rounded up when the highest of them is set.
    fn round_off_half_up(&mut self, q: V, dropped: V, one: V) -> V {
        let doubled = self.op(Bin::Shl, q, one);
        let half = self.op(Bin::LShr, doubled, dropped);
        let half = self.op(Bin::And, half, one);
        let kept = self.op(Bin::LShr, q, dropped);
        self.op(Bin::Add, kept, half)
    }

    /// The bit length of `q` less 24, for `2^24 <= q < 2^32`: 1 plus one for each power of
    /// two from 2^25 to 2^31 that `q` reaches.
    fn bits_past_24_by_compares(&mut self, q: V, one: V, zero: V) -> V {
        let mut past = one;
        for power_bit in 25u32..32 {
            let power = self.k(1u64 << power_bit);
            let reached = self.test(pred::IUGE, q, power);
            let step = self.pick(reached, one, zero);
            past = self.op(Bin::Add, past, step);
        }
        past
    }

    /// `q >> shift` rounded to nearest, ties to even; the bits below the half bit and the
    /// division remainder `rem` decide whether a set half bit is a tie.
    fn round_off_nearest_even(&mut self, q: V, rem: V, shift: V, one: V, zero: V) -> V {
        let kept = self.op(Bin::LShr, q, shift);
        let half_at = self.op(Bin::Sub, shift, one);
        let half = self.op(Bin::LShr, q, half_at);
        let half = self.op(Bin::And, half, one);
        let below = self.op(Bin::Shl, one, half_at);
        let below = self.op(Bin::Sub, below, one);
        let below = self.op(Bin::And, q, below);
        let below = self.op(Bin::Or, below, rem);
        let above_half = self.test(pred::NE, below, zero);
        let odd = self.op(Bin::And, kept, one);
        let round_bit = self.pick(above_half, one, odd);
        let up = self.op(Bin::And, half, round_bit);
        self.op(Bin::Add, kept, up)
    }
}

/// A descriptor whose dwords the code reads as numbers, as [`Lower::descriptor_dwords_as_data`] sizes
/// it: the view to query and how its size maps back onto descriptor bits.
struct MeasuredView<'u> {
    /// First dword of the descriptor within the load.
    first: u8,
    src: Source,
    /// Handle properties of the view to query.
    props: (u32, u32),
    /// Image dimension kind; `None` for a buffer.
    image: Option<u32>,
    writable: bool,
    used: Option<&'u UsedResource>,
}

/// Distinct immediate samplers a control-flow join picks between ([`Lower::immediate_sampler_choice`]).
struct SamplerChoice {
    handles: Vec<V>,
    /// Per edge of the join: the position of its sampler in `handles`.
    selector: V,
}

/// What [`Lower::walk_operand_uses`] does after showing an instruction to its caller.
enum UseFlow {
    /// Go on with the other uses.
    Next,
    /// Also follow the instruction's register results.
    Through,
    /// End the walk.
    Stop,
}

/// DXIL sample and gather intrinsics as `(overload, opcode)`.
const DX_SAMPLE: (&str, u32) = ("sample.f32", 60);
const DX_SAMPLE_BIAS: (&str, u32) = ("sampleBias.f32", 61);
const DX_SAMPLE_LEVEL: (&str, u32) = ("sampleLevel.f32", 62);
const DX_SAMPLE_GRAD: (&str, u32) = ("sampleGrad.f32", 63);
const DX_TEXTURE_GATHER: (&str, u32) = ("textureGather.f32", 73);
/// DXIL `bufferStore.i32` as `(opcode, overload)`.
const DX_BUFFER_STORE_I32: (u32, &str) = (69, "bufferStore.i32");

/// Element properties of typed views as heap handles carry them: the component type in the
/// low byte (5 unsigned 32-bit, 9 float), the component count above it.
const ELEMENTS_U32X1: u32 = 0x105;
const ELEMENTS_U32X4: u32 = 0x405;
const ELEMENTS_F32X4: u32 = 0x409;
/// Handle properties of a constant buffer view.
const CONSTANT_BUFFER_PROPS: (u32, u32) = (13, 0x1_0000);

/// Handle properties of a raw (byte-addressed) buffer view.
const RAW_BUFFER_PROPS: (u32, u32) = (11, 0);

/// What [`Lower::join_divergence`] found in a descriptor's tree of phis and selects.
#[derive(Default)]
struct JoinDivergence {
    /// Join predecessors not every lane of the wave runs (repeats kept).
    partial_preds: Vec<usize>,
    /// A leaf each lane loads for itself.
    per_lane_leaf: bool,
    /// Whether the map of blocks every lane runs could be built.
    lane_map_known: bool,
}

/// How many leaves of a descriptor tree a descriptor table supplies, and how many not.
#[derive(Default)]
struct LeafOrigins {
    table: u32,
    other: u32,
}

impl LeafOrigins {
    fn any_table(&self) -> bool {
        self.table > 0
    }

    fn only_tables(&self) -> bool {
        self.table > 0 && self.other == 0
    }
}

/// Bookkeeping carried across rounds of [`Lower::fill_phis`].
#[derive(Default)]
struct PhiFillLedger {
    /// Phi edges filled with a zero placeholder because they looked dead at the time,
    /// together with the reason they could not be lowered.
    zeroed: Vec<(Value, usize, Why)>,
    /// Size of the live-read set when the first round computed liveness; a later
    /// growth means some zeroed edge may have become live.
    reads_when_first_drained: Option<usize>,
}

/// Why a phi argument cannot join its phi: a missing value carries its own reason,
/// an SCC bit feeding a numeric join is a kind mismatch, anything else is generic.
fn unjoinable_reason(arg: Option<Val>, phi_is_scc: bool) -> Why {
    match arg {
        Some(Val::Missing(why)) => why,
        Some(Val::Bit(_)) if !phi_is_scc => "an SCC joined with SGPR values",
        _ => "phi inputs of different kinds",
    }
}

/// Checks whether `val` feeds any non-compare arithmetic/bit ALU consumer
/// within `max_hops` move-only instructions.
pub(super) fn computed_with_readers(
    program: &Program,
    readers: &Readers,
    val: Value,
    max_hops: u32,
) -> bool {
    let Some(use_sites) = readers.insts.get(&val) else {
        return false;
    };
    let mut last_site = None;
    for &site in use_sites {
        if last_site == Some(site) {
            continue;
        }
        last_site = Some(site);
        let insn = &program.blocks[site.0].insts[site.1];
        let op_name = insn.name();
        let is_pure_copy = matches!(
            op_name,
            "s_mov_b32"
                | "s_mov_b64"
                | "v_mov_b32"
                | "v_readfirstlane_b32"
                | "v_readlane_b32"
                | "v_writelane_b32"
                | "v_cndmask_b32"
        );
        let consumes_as_math = match &insn.fields {
            Fields::Sop { .. } | Fields::Valu(_) if is_pure_copy => {
                max_hops > 0
                    && insn
                        .writes
                        .iter()
                        .any(|&(_, dst)| computed_with_readers(program, readers, dst, max_hops - 1))
            }
            Fields::Sop { .. } | Fields::Valu(_) => {
                !op_name.starts_with("v_cmp") && !op_name.starts_with("s_cmp")
            }
            _ => false,
        };
        if consumes_as_math {
            return true;
        }
    }
    false
}

struct Lower<'a> {
    s: Shader,
    x: &'a Parts<'a>,
    bad: &'a HashMap<Value, Why>,
    lane_fail: HashMap<Value, Why>,
    vals: HashMap<Value, Val>,
    floats: HashMap<Value, V>,
    /// DXIL block per IR block (unreachable: none).
    block: Vec<Option<usize>>,
    cur: usize,
    /// Cached DXIL `i1` values for lane booleans keyed by `(dxil_block, from_reordered, bool_id)`.
    bools: HashMap<BoolCacheKey, V>,
    /// Reordered lane-predicate DAG built during lowering.
    reordered: crate::structure::ReorderedDag,
    lane_bits: HashMap<Value, V>,
    /// Precomputed phi lookup table borrowed from [`SharedAnalysis`].
    phi_at: &'a HashMap<Value, Site>,
    /// Precomputed def-use and descriptor-load index borrowed from [`SharedAnalysis`].
    readers: &'a ReaderIndex,
    /// Descriptor dwords with no host value (addresses, formats, all of a constant
    /// buffer's): no program reads them as numbers ([`Self::dead`]).
    stale: HashSet<Value>,
    mask_phis: HashMap<Value, V>,
    pending_masks: Vec<PendingPhi>,
    data_phis: Vec<PendingPhi>,
    read_phis: HashSet<Value>,
    params: &'a ParamBindMap,
    user_data: Option<V>,
    user_reads: BTreeMap<u32, UserData>,
    /// Descriptor table slots lowered via 16-bit half paths (`HostShader::half_views`).
    half_views: BTreeSet<TableSlot>,
    half_accesses: u32, // count of 16-bit half-buffer ops
    /// Constant table read extents `(fixed_end_bytes, dynamic_read_count)` per table slot.
    constant_reads: BTreeMap<TableSlot, (u32, u32)>,
    /// Table entries consumed purely as descriptor-heap indices (`HostShader::slot_views`).
    slot_entries: BTreeSet<TableSlot>,
    /// Table slots pre-classified as exclusively 16-bit half consumers.
    halves_only: BTreeSet<TableSlot>,
    samplers: Vec<[u32; 4]>,
    descriptors: &'a DescSourceMap<'a>,
    scalar: &'a SiteAddrMap,
    exports: &'a SiteExportMap<'a>,
    interps: &'a SiteInterpMap<'a>,
    handles: HashMap<(usize, Site, u8, bool, (u32, u32)), V>,
    /// Element strides read from the host's table by heap slot
    /// ([`super::shader::SLOT_STRIDES`]), by block and descriptor load.
    strides: HashMap<SlotLookupKey, V>,
    /// Cached per-slot view shifts fetched from `SLOT_SHIFTS`.
    shifts: HashMap<SlotLookupKey, V>,
    /// Cached `(raw_handle, byte_offset)` pairs for descriptor-table constant buffers.
    constants: HashMap<SlotLookupKey, (V, V)>,
    /// Blocks splitting the edge from one IR block to another.
    edges: HashMap<(usize, usize), usize>,
    /// Per IR block: a `done` export is behind every lane entering it.
    exported: Vec<bool>,
    /// Reverse-postorder index per IR block.
    rpo: Vec<usize>,
    /// DXIL block each IR block ends in (guarded stores split blocks).
    tail: Vec<Option<usize>>,
    /// The program writes UAVs: barriers fence them too.
    writes_uavs: bool,
    /// src0 of the current instruction as DPP fetched it.
    src0: Option<V>,
    /// Compute code that reads other lanes: thread ids follow the host
    /// lanes, so lane n is console lane n.
    console_lanes: bool,
    /// Mesh: the thread index in the group (made in the entry block).
    flat: Option<V>,
    /// Mesh: IR blocks whose `s_barrier` is left out.
    no_barrier: HashSet<usize>,
    /// Mesh: statically proven dynamic `setMeshOutputCounts` lowering plan (if eligible).
    dyn_mesh: Option<mesh_dynamic::DynamicMeshPlan>,
    /// Mesh: runtime clamped `(num_vertices, num_primitives)` emitted by [`Self::emit_dynamic_mesh_counts`].
    dyn_mesh_counts: Option<(V, V)>,
    /// Mesh: guards against duplicate dynamic count emission.
    dyn_mesh_emitted: bool,
    /// Emit group barriers around split-wave LDS accesses except where elided by `lds_left`.
    split_lds: bool,
    /// Split-wave LDS convergence metadata: `(whole_block_flags, per_block_meetings)`.
    lds_meet: LdsMeetPlan,
    /// Elidable split-wave LDS barrier sites with no intervening LDS write.
    lds_left: LdsDeferred,
    /// Telemetry counters for split-wave LDS meetings: `[emitted, elided]`.
    lds_counts: MeetingCounters,
    /// A console wave64 program run as two host waves of 32 that exchange through LDS: the first
    /// of two exchange dwords, whether the group has no upper half (32 threads or fewer), and per
    /// IR block whether every lane runs it (exchanges need both halves there).
    exchange: Option<(u32, bool, Vec<bool>)>,
    /// With `exchange`: nothing is exchanged, each host wave acts as a wave
    /// of its own ([`with_local_waves`]).
    local: bool,
    /// The instruction being lowered may read a lane mask as a number under
    /// `local` (a bit count, a first set bit, `v_mbcnt`).
    local_ok: bool,
    /// With `local`: every mask read and lane read is taken per host wave
    /// ([`with_local_waves_any`]).
    local_any: bool,
    /// With `exchange`: VGPR values every lane holds alike ([`lane_uniform`]); a first-lane
    /// read of one needs nothing from the other host wave.
    uniform: HashSet<Value>,
    /// Borrowed lazy cache of [`all_lane_blocks`] shared across lowering attempts.
    whole_blocks: &'a OnceCell<Option<Vec<bool>>>,
    /// Latched when [`Self::needs_lane_handle`] discovers a widenable non-uniform descriptor phi.
    need_split_join_retry: Cell<bool>,
    /// Optional per-hash wave-uniformity analysis overriding `uniform` under `exchange`.
    alike: Option<crate::emit::alike::Alike>,
    /// Optional batched lane-read LDS window `(base_dword, count_per_wave)` and fetched values.
    batch_slots: BatchWindow,
    lane_batch: HashMap<Site, V>,
    /// With `exchange`: the wave ORs that only steer a loop over each lane's own bits, which
    /// a host wave takes over its own lanes wherever they stand ([`super::own_bits`]).
    own_bits: super::own_bits::OwnBits,
    /// The console lane (0..63) of this thread, made in the entry block.
    clane: Option<V>,
    /// The first exchange dword of this thread's console wave ([`Self::exchange_pair`]).
    pair: Option<V>,
    /// A console wave64 program in host waves of 32: the LDS dword counting the console threads
    /// handed to host waves (`wave_base`), and the base made in the entry block.
    halves: Option<u32>,
    wave_base: Option<V>,
    /// Vertex/mesh 16-bit packed output descriptors borrowed from [`SharedAnalysis`].
    half_outputs: &'a HalfOutputMap,
    /// How lane masks become data.
    mask_data: MaskData,
    /// The instruction being lowered may read lane masks as data.
    mask_ok: bool,
    /// Ballots of masks read as data, by low dword: (low, high).
    ballots: HashMap<Value, (V, V)>,
    /// Masks whose ballot is being built: a mask whose lane bit needs its
    /// own value as a number (an opaque mask keyed by a dword it shares
    /// with another) would otherwise recurse until the stack overflows.
    balloting: HashSet<Value>,
    /// Defining IR block for each SSA value.
    def_block: &'a DefBlockMap,
    /// IR block being lowered.
    cur_ir: usize,
    /// Current instruction coordinate `(block_idx, inst_idx)`.
    cur_site: Site,
    /// Scalar-derived VGPR tracking used when `CONSOLE_BRANCHES` is active.
    made_of: ScalarMade,
    made: HashMap<Value, V>, // scalar-made VGPR values
    made_phis: Vec<PendingPhi>,
    /// True while re-evaluating a scalar-derived op across all lanes regardless of EXEC.
    bypass_exec_guard: bool,
    /// Current instruction ordinal inside `cur_ir`.
    cur_inst: usize, // active inst index in cur_ir
    /// Per-program scalar-only value analysis for barrier-free `v_readfirstlane`.
    scalars: crate::emit::made::Made,
    /// Unmasked values computed identically by all lanes for `scalars` entries.
    free: HashMap<Value, V>, // broadcast-free scalar copies
    /// True while lowering an instruction belonging to `scalars`.
    broadcast_free_active: bool,
    /// Deferred phi fixups for `free` values.
    free_phis: Vec<PendingPhi>,
    /// Low-dword mask values whose `lane_bits` entry is valid unconditionally.
    free_bits: HashSet<Value>, // broadcast-free compare results
    /// Whole-wave sections by block and start index.
    sections: HashMap<usize, HashMap<usize, super::wave::Section>>,
    /// Values written in a section that code outside it reads.
    section_out: HashSet<Value>,
    /// The program's constant table (the code from the first byte read
    /// through `s_getpc_b64` on): global, first byte, dwords.
    code_table: Option<(V, u32, u32)>,
    /// Loop headers' iteration counters (see [`LOOP_LIMIT`]): the phi by
    /// IR block, and its incoming (value, DXIL block) pairs.
    counters: HashMap<usize, (V, Vec<(V, usize)>)>,
    /// The block a loop stopped by [`LOOP_LIMIT`] leaves the program from.
    abort: Option<usize>,
    /// Active per-shader rule overrides resolved by hash.
    hash_rules: crate::emit::by_hash::Rules,
    /// IR block indices where lowering emitted a threadgroup barrier.
    meets: Vec<usize>, // blocks containing group barriers
    /// Stripped empty-EXEC branches discovered in the IR.
    left: &'a [Left],
    /// Innermost enclosing stripped-branch index per IR block.
    inner: Vec<Option<usize>>, // enclosing stripped site per block
    /// Empty-EXEC continuation direction per IR block.
    ways: Vec<Option<BranchWay>>,
    /// Lazily materialized liveness state per stripped-branch index.
    gone: HashMap<usize, StrippedWaveState>,
    /// Stripped-branch block indices requiring group-wide liveness consensus.
    ask: &'a BlockIdxSet,
    /// Stripped-branch block indices requiring lockstep loop exits.
    together: &'a BlockIdxSet,
    /// Subset of `ask` where each console wave resolves liveness independently.
    wavewise: &'a BlockIdxSet,
    /// Base LDS dword for group-wide stripped-branch consensus flags.
    gone_slot: Option<u32>, // base LDS dword for consensus flags
    /// Entry-block LDS address for this host wave's consensus slot.
    strip_wave_slot: Option<V>,
    /// Whole-wave block flags used alongside stripped branches.
    every: &'a OptMaskVec,
    /// Lowered per-quad liveness predicates (`Atom::QuadLive`) and active kill set.
    quad_live: HashMap<Value, V>, // cached quad-survival i1 values
    quad_live_on: HashSet<Value>, // kill sites tallied once
    /// Cached [`quad_blocks`] mask computed on first pixel kill.
    quad_converged: Option<OptMaskVec>,
    /// Cached lane index within its 2x2 pixel quad (0..3).
    quad_lane_id: Option<V>,
    /// Cached [`all_lane_blocks`] mask for compute shaders using implicit derivatives.
    cs_quad_converged: Option<OptMaskVec>,
    /// Active memory-load guard span inside a stripped-branch region.
    load_span: Option<GuardedSpan>,
    /// Cached conjunction `(guard && wave_live)` per `(dxil_block, guard)`.
    live_guards: LiveGuardMap,
    /// Entry `FP16` rounding mode per IR block and active mode at `cur_inst`.
    fp16_modes: &'a [Option<u8>],
    mode16: Option<u8>, // active FP16 round mode
    /// Active hardware DXR `RayQuery` handles indexed by site ordinal.
    ray_queries: OpenQueryMap,
    /// Pre-analyzed `space2` direct promotion plan (empty on baseline/quad-masked stages).
    promote_plan: super::promote::PromotionPlan,
    /// Promoted `space2` bindings whose handles were emitted into DXIL.
    promoted_emitted: HashMap<(u8, u32), super::promote::PromotedBinding>,
    /// True when any UAV handle (`props.0 & 0x1000 != 0`) originated outside statically
    /// enumerated `RootType::Table` / `RootType::Descriptor` (e.g. `RootType::ResourceHeap`).
    writes_resource_heap: bool,
}

/// Computes the 2-bit GFX10 `MODE[3:2]` FP16/FP64 rounding mode after `insn`
/// (`0` = RNE, `3` = RTZ, `None` = unknown).
fn f16_round_mode_step(insn: &Inst, active_mode: Option<u8>) -> Option<u8> {
    let op_name = insn.name();
    match &insn.fields {
        Fields::Sopp { imm } if op_name == "s_round_mode" => Some(((imm >> 2) & 0x3) as u8),
        Fields::Sop {
            src,
            imm: Some(hwreg_enc),
            ..
        } if op_name == "s_setreg_imm32_b32" || op_name == "s_setreg_b32" => {
            let reg_id = hwreg_enc & 0x3F;
            let bit_off = (hwreg_enc >> 6) & 0x1F;
            let bit_len = ((hwreg_enc >> 11) & 0x1F) + 1;
            // Hardware register 1 is `MODE`; ignore writes that do not touch bits [3:2].
            if reg_id != 1 || bit_off >= 4 || bit_off + bit_len <= 2 {
                return active_mode;
            }
            if bit_off <= 2
                && bit_off + bit_len >= 4
                && let Some(&Operand::Literal(lit)) = src.first()
            {
                Some(((lit >> (2 - bit_off)) & 0x3) as u8)
            } else {
                None
            }
        }
        _ => active_mode,
    }
}

/// Forward dataflow pass propagating GFX10 `MODE[3:2]` FP16 rounding mode across
/// all blocks (entry defaults to `0` = RNE; conflicting joins widen to `None`).
fn compute_f16_round_modes(program: &Program) -> Vec<Option<u8>> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Lattice {
        Unvisited,
        Known(u8),
        Mixed,
    }

    let mut state = vec![Lattice::Unvisited; program.blocks.len()];
    state[0] = Lattice::Known(0);
    let rpo = crate::ir::reverse_postorder(&program.blocks);

    loop {
        let mut dirty = false;
        for &blk_idx in &rpo {
            let mut mode = match state[blk_idx] {
                Lattice::Unvisited => continue,
                Lattice::Known(m) => Some(m),
                Lattice::Mixed => None,
            };
            for insn in &program.blocks[blk_idx].insts {
                mode = f16_round_mode_step(insn, mode);
            }
            let out_lat = match mode {
                Some(m) => Lattice::Known(m),
                None => Lattice::Mixed,
            };
            for succ_idx in program.blocks[blk_idx].exit.successors() {
                let merged = match (state[succ_idx], out_lat) {
                    (Lattice::Unvisited, lat) => lat,
                    (prev, lat) if prev == lat => prev,
                    _ => Lattice::Mixed,
                };
                if merged != state[succ_idx] {
                    state[succ_idx] = merged;
                    dirty = true;
                }
            }
        }
        if !dirty {
            return state
                .into_iter()
                .map(|lat| match lat {
                    Lattice::Known(m) => Some(m),
                    Lattice::Unvisited | Lattice::Mixed => None,
                })
                .collect();
        }
    }
}

/// Wave and lane liveness flags materialized at a stripped empty-EXEC branch.
#[derive(Debug, Clone, Copy)]
struct StrippedWaveState {
    /// True when zero lanes survived in EXEC (and its negation `any_live`).
    all_dead: V,
    any_live: V,
    /// True when this individual lane was inactive at the branch (and its negation `lane_kept`).
    lane_left: V,
    lane_kept: V,
    /// Set when the branch directly terminated an empty wave, so later code is live.
    early_exit: bool,
}

/// Deferred memory-load block guarded against execution by an empty wave.
struct GuardedSpan {
    /// Guard branch block and post-span merge block.
    entry_blk: usize,
    join_blk: usize,
    /// Values defined inside the span paired with their bypassed fallback values.
    defined: Vec<(Value, V)>,
}

/// Iterations after which a loop is left (per entry into it), unless
/// [`super::loop_limit`] says otherwise. The console runs a loop as long as
/// its data says; data the host has not mirrored yet (a null view reads
/// zeros) can make that four billion iterations, which hangs the host GPU
/// until the driver resets it. A lane that reaches the limit leaves the
/// program as killed (a pixel discards).
// shortcut: a genuine loop of more iterations than this is cut short too.
pub(super) const LOOP_LIMIT: u32 = 1 << 20;

/// Lane masks read as numbers (`s_bcnt1`, `s_ff1`, `v_mbcnt`, scalar
/// compares, bit tests) are ballots of the lanes' booleans, taken where the
/// mask is written: structurisation's `active` masks hold only lanes that
/// reach that block, so the ballot misses none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaskData {
    /// Compute: host lane n is console lane n (the program declares the
    /// console's wave size), so ballots are the console's masks bit for bit
    /// and any use is exact.
    Console,
    /// Pixel/vertex stages where host wave width is unconstrained: ballots cover
    /// the host wave for wave-size-invariant reductions, while `v_mbcnt` lane
    /// indices stay clamped to the console wave width (0..31 for wave32 even on
    /// wave64 RADV pixel waves).
    Host,
    /// Mesh programs: their lanes and waves (LDS per console wave) are the
    /// console's but no host wave size can be declared.
    None,
}

/// What a value holding a lane mask read as a number stops with.
pub(super) const LANE_MASK: Why = "a lane mask read as data";
/// A mask with lanes outside EXEC where it is written, read as a number where the lanes that
/// run that block are not all of the wave.
pub(super) const MASK_ELSEWHERE: Why = "a lane mask holding lanes elsewhere read as data";

/// Returns a per-block mask indicating which IR blocks execute with all active
/// wave lanes converged (outside every per-lane branch region).
pub(super) fn all_lane_blocks(structured: &Structured) -> OptMaskVec {
    let block_count = structured.exits.len();
    let mut converged = vec![true; block_count];
    for (_, div_region) in lane_regions(structured)? {
        for (idx, &in_region) in div_region.iter().enumerate() {
            if in_region {
                converged[idx] = false;
            }
        }
    }
    Some(converged)
}

/// Compact fixed-width successor graph and bitset post-dominator matrix shared
/// by lane-divergence and quad-divergence region analyses.
struct PostDomGraph {
    block_count: usize,
    word_count: usize,
    succ: Vec<([usize; 2], u8)>,
    pdom: Vec<u64>,
}

impl PostDomGraph {
    fn from_exits(
        exits: &[LaneExit],
        skip_kill_exits: impl Fn(usize, Bool) -> bool,
    ) -> Option<Self> {
        let block_count = exits.len();
        let mut succ = vec![([0, 0], 0u8); block_count];
        for (blk, &exit) in exits.iter().enumerate() {
            match exit {
                LaneExit::Jump(target) => succ[blk] = ([target, 0], 1),
                LaneExit::Branch {
                    when,
                    taken,
                    not_taken,
                } => {
                    if skip_kill_exits(blk, when) {
                        let taken_ends = matches!(exits[taken], LaneExit::End);
                        let fall_ends = matches!(exits[not_taken], LaneExit::End);
                        succ[blk] = match (taken_ends, fall_ends) {
                            (true, false) => ([not_taken, 0], 1),
                            (false, true) => ([taken, 0], 1),
                            _ => ([taken, not_taken], 2),
                        };
                    } else {
                        succ[blk] = ([taken, not_taken], 2);
                    }
                }
                LaneExit::End => {}
                LaneExit::Indirect => return None,
            }
        }
        let word_count = block_count.div_ceil(64);
        let mut pdom = vec![u64::MAX; block_count * word_count];
        for blk in 0..block_count {
            if succ[blk].1 == 0 {
                let pdom_slice = &mut pdom[blk * word_count..(blk + 1) * word_count];
                for word in pdom_slice.iter_mut() {
                    *word = 0;
                }
                pdom_slice[blk >> 6] = 1u64 << (blk & 63);
            }
        }
        let mut tmp = vec![0u64; word_count];
        loop {
            let mut dirty = false;
            for blk in (0..block_count).rev() {
                let (targets, deg) = succ[blk];
                if deg == 0 {
                    continue;
                }
                let base0 = targets[0] * word_count;
                tmp.copy_from_slice(&pdom[base0..base0 + word_count]);
                if deg == 2 {
                    let base1 = targets[1] * word_count;
                    for w in 0..word_count {
                        tmp[w] &= pdom[base1 + w];
                    }
                }
                tmp[blk >> 6] |= 1u64 << (blk & 63);
                let row = &mut pdom[blk * word_count..(blk + 1) * word_count];
                if row != tmp.as_slice() {
                    row.copy_from_slice(&tmp);
                    dirty = true;
                }
            }
            if !dirty {
                break;
            }
        }
        Some(Self {
            block_count,
            word_count,
            succ,
            pdom,
        })
    }

    #[inline]
    fn post_dominates(&self, dom: usize, node: usize) -> bool {
        ((self.pdom[node * self.word_count + (dom >> 6)] >> (dom & 63)) & 1) != 0
    }

    #[inline]
    fn targets(&self, blk: usize) -> &[usize] {
        let (ref arr, deg) = self.succ[blk];
        &arr[..usize::from(deg)]
    }

    fn reachable(&self, start: usize, mask: Option<&[bool]>, reverse: bool) -> Vec<bool> {
        let mut visited = vec![false; self.block_count];
        let mut work = vec![start];
        while let Some(cur) = work.pop() {
            if visited[cur] || mask.is_some_and(|m| !m[cur]) {
                continue;
            }
            visited[cur] = true;
            if reverse {
                for cand in 0..self.block_count {
                    if self.targets(cand).contains(&cur) {
                        work.push(cand);
                    }
                }
            } else {
                work.extend_from_slice(self.targets(cur));
            }
        }
        visited
    }
}

/// Returns each per-lane divergent branch paired with the boolean mask of IR
/// blocks strictly inside its divergent region (reachable without post-dominating).
pub(super) fn lane_regions(structured: &Structured) -> Option<Vec<(usize, Vec<bool>)>> {
    branch_regions(structured, false)
}

/// Computes divergent regions for per-lane branches (`include_all = false`) or
/// all branches including wave-wide/uniform ones (`include_all = true`).
pub(super) fn branch_regions(
    st: &Structured,
    include_all: bool,
) -> Option<Vec<(usize, Vec<bool>)>> {
    let mut candidate_branches = Vec::new();
    for (blk, &exit) in st.exits.iter().enumerate() {
        match exit {
            LaneExit::Branch { when, .. } => {
                let is_uniform = st.wide.contains(&blk)
                    || st
                        .bools
                        .support(when)
                        .iter()
                        .all(|atom| matches!(atom, Atom::Uniform(_)));
                if include_all || !is_uniform {
                    candidate_branches.push(blk);
                }
            }
            LaneExit::Indirect => return None,
            LaneExit::Jump(_) | LaneExit::End => {}
        }
    }
    if candidate_branches.is_empty() {
        return Some(vec![]);
    }

    let graph = PostDomGraph::from_exits(&st.exits, |_, _| false)?;
    let console_mode = CONSOLE_BRANCHES.get();
    let mut result = Vec::with_capacity(candidate_branches.len());

    for branch_blk in candidate_branches {
        let mut region = vec![false; graph.block_count];
        let mut pending: Vec<usize> = graph.targets(branch_blk).to_vec();
        while let Some(cur) = pending.pop() {
            if region[cur] {
                continue;
            }
            let allow_self_reentry = console_mode && cur == branch_blk;
            if !allow_self_reentry && graph.post_dominates(cur, branch_blk) {
                continue;
            }
            region[cur] = true;
            pending.extend_from_slice(graph.targets(cur));
        }

        // Under console-branch lowering, a branch re-entered from its own region
        // forms a per-lane loop; side exits that can re-enter the branch are also
        // non-converged unless that side is the console wave-any loop body itself.
        if console_mode && region[branch_blk] {
            let LaneExit::Branch {
                taken, not_taken, ..
            } = st.exits[branch_blk]
            else {
                unreachable!()
            };
            let check_sides: &[usize] = match st.wave_any.get(branch_blk).copied().flatten() {
                Some(true) => &[taken],
                Some(false) => &[not_taken],
                None => &[taken, not_taken],
            };
            let ancestors = graph.reachable(branch_blk, None, true);
            for &side in check_sides {
                if region[side] && graph.reachable(side, Some(&region), false)[branch_blk] {
                    continue;
                }
                let descendants = graph.reachable(side, None, false);
                for idx in 0..graph.block_count {
                    if descendants[idx] && ancestors[idx] {
                        region[idx] = true;
                    }
                }
            }
        }
        result.push((branch_blk, region));
    }
    Some(result)
}

/// Identifies blocks ending in a per-lane loop test that both loops back through
/// its divergent region and eventually rejoins all lanes outside that region.
pub(super) fn own_loop_tests(structured: &Structured) -> OptMaskVec {
    let block_count = structured.exits.len();
    let mut is_loop_test = vec![false; block_count];
    for (branch_blk, region) in lane_regions(structured)? {
        let mut loops_back = region[branch_blk];
        let mut exits_region = false;
        for blk in 0..block_count {
            if blk != branch_blk && !region[blk] {
                continue;
            }
            let succs: &[usize] = match structured.exits[blk] {
                LaneExit::Jump(t) => &[t],
                LaneExit::Branch {
                    taken, not_taken, ..
                } => &[taken, not_taken],
                LaneExit::End | LaneExit::Indirect => &[],
            };
            for &target in succs {
                if target == branch_blk {
                    loops_back = true;
                } else if !region[target] {
                    exits_region = true;
                }
            }
        }
        is_loop_test[branch_blk] = loops_back && exits_region;
    }
    Some(is_loop_test)
}

/// Returns per-block flags indicating that all 4 lanes of every 2x2 pixel quad
/// execute together (no sub-quad divergent branch separates the block from entry).
pub(super) fn quad_blocks(structured: &Structured) -> OptMaskVec {
    let is_quad_uniform =
        |blk: usize, when: Bool| {
            structured.wide.contains(&blk)
                || structured.bools.support(when).iter().all(|atom| {
                    matches!(atom, Atom::Uniform(_) | Atom::Quad(_) | Atom::QuadLive(_))
                })
        };
    let is_kill_branch = |blk: usize, when: Bool| {
        is_quad_uniform(blk, when)
            && structured
                .bools
                .support(when)
                .iter()
                .any(|atom| matches!(atom, Atom::QuadLive(_)))
    };

    let graph = PostDomGraph::from_exits(&structured.exits, is_kill_branch)?;
    let mut quad_converged = vec![true; graph.block_count];
    for (branch_blk, &exit) in structured.exits.iter().enumerate() {
        let LaneExit::Branch { when, .. } = exit else {
            continue;
        };
        if is_quad_uniform(branch_blk, when) {
            continue;
        }
        let mut visited = vec![false; graph.block_count];
        let mut pending: Vec<usize> = graph.targets(branch_blk).to_vec();
        while let Some(cur) = pending.pop() {
            if visited[cur] || graph.post_dominates(cur, branch_blk) {
                continue;
            }
            visited[cur] = true;
            quad_converged[cur] = false;
            pending.extend_from_slice(graph.targets(cur));
        }
    }
    Some(quad_converged)
}

/// Finds `(writer_offset, reader_offset)` pairs where a non-mask scalar (SGPR or
/// non-mask SCC) is written inside a per-lane divergent region and consumed outside.
pub(super) fn scalar_escapes(program: &Program, st: &Structured) -> Option<Vec<(usize, usize)>> {
    let is_plain_scalar = |reg: Reg, val: Value| match reg {
        Reg::S(idx) => {
            idx != EXEC
                && idx != EXEC + 1
                && !st.masks.contains_key(&val)
                && !st.highs.contains_key(&val)
        }
        Reg::Scc => !st.scc_some.contains_key(&val),
        _ => false,
    };

    let mut def_blk = HashMap::new();
    for (blk_idx, blk) in program.blocks.iter().enumerate() {
        for phi in &blk.phis {
            if is_plain_scalar(phi.reg, phi.value) {
                def_blk.insert(phi.value, blk_idx);
            }
        }
        for insn in &blk.insts {
            for &(reg, val) in &insn.writes {
                if is_plain_scalar(reg, val) {
                    def_blk.insert(val, blk_idx);
                }
            }
        }
    }

    let mut escapes = Vec::new();
    for (_, div_mask) in lane_regions(st)? {
        for (blk_idx, blk) in program.blocks.iter().enumerate() {
            if div_mask.get(blk_idx).copied().unwrap_or(false) {
                continue;
            }
            let dst_off = blk.offset;
            for phi in &blk.phis {
                if is_plain_scalar(phi.reg, phi.value) {
                    for &pred_blk in &blk.preds {
                        if div_mask.get(pred_blk).copied().unwrap_or(false) {
                            escapes.push((program.blocks[pred_blk].offset, dst_off));
                        }
                    }
                }
            }
            for insn in &blk.insts {
                for &(_, val) in &insn.reads {
                    if let Some(&src_blk) = def_blk.get(&val)
                        && div_mask.get(src_blk).copied().unwrap_or(false)
                    {
                        escapes.push((program.blocks[src_blk].offset, dst_off));
                    }
                }
            }
        }
    }
    escapes.sort_unstable();
    escapes.dedup();
    Some(escapes)
}

/// Identifies per-lane branches enclosing any block in `required_blocks` that
/// must be widened to wave-wide control flow.
pub(super) fn branches_around(st: &Structured, required_blocks: &[usize]) -> Option<Vec<usize>> {
    let mut widen = Vec::new();
    for (branch_blk, region) in lane_regions(st)? {
        let covers_need = required_blocks
            .iter()
            .any(|&blk| region.get(blk).copied().unwrap_or(false));
        if covers_need {
            st.wave_any.get(branch_blk).copied().flatten()?;
            widen.push(branch_blk);
        }
    }
    Some(widen)
}

/// Selects the active branch-widening analysis (`alike` when enabled by hash,
/// otherwise standard [`branches_around`]).
pub(super) fn branches_around_of(
    program: &Program,
    st: &Structured,
    resources: &Resources,
    required_blocks: &[usize],
) -> Option<Vec<usize>> {
    let lowering_flags = super::by_hash::current_lowering();
    if lowering_flags.alike {
        return super::alike::find(program, st, &resources.waterfall.reads)?.branches_around(
            program,
            st,
            required_blocks,
        );
    }
    branches_around(st, required_blocks)
}

/// Reports whether an `Unsupported` reason stems from missing whole-wave
/// convergence that retrying with widened branches can satisfy.
pub(super) fn needs_every_lane(reason: &str) -> bool {
    reason == MASK_ELSEWHERE || reason.ends_with("where not every lane runs")
}

/// RAII scope guard that restores a thread-local `Cell<bool>` on return or unwind.
struct CellBoolGuard(&'static std::thread::LocalKey<Cell<bool>>, bool);

impl CellBoolGuard {
    fn enter(key: &'static std::thread::LocalKey<Cell<bool>>, value: bool) -> Self {
        let prev = key.replace(value);
        Self(key, prev)
    }
}

impl Drop for CellBoolGuard {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}

thread_local! {
    static SPLIT_JOINS: Cell<bool> = const { Cell::new(false) };
    static LIVE_QUADS: Cell<[u32; 2]> = const { Cell::new([0, 0]) };
}

/// Executes `body` permitting non-uniform per-lane descriptor joins instead of
/// requesting branch widening.
pub(super) fn with_split_joins<T>(body: impl FnOnce() -> T) -> T {
    let _guard = CellBoolGuard::enter(&SPLIT_JOINS, true);
    body()
}

/// Drains and returns IR block indices recorded as requiring full-wave convergence.
pub(super) fn take_needs() -> Vec<usize> {
    NEEDS.take()
}

/// Drains and returns per-quad pixel kill counters `[early_exited, fell_through]`.
pub(super) fn take_live_quads() -> MeetingCounters {
    LIVE_QUADS.replace([0, 0])
}

fn need(block: usize) {
    NEEDS.with_borrow_mut(|n| {
        if !n.contains(&block) {
            n.push(block);
        }
    });
}

/// VGPR values that are the same in every lane holding them (`all` is [`all_lane_blocks`]):
/// written by an instruction every arriving lane runs (no guard), lane by lane, from scalars,
/// constants and such values; or loaded from an address made of them. The compiler keeps
/// wave-uniform data in VGPRs and fetches it with `v_readfirstlane`.
/// shortcut: a value joined by a phi counts only where every predecessor is a block all lanes
/// run (no lane branch can have split the arriving lanes); loop-carried values never do.
pub(super) fn lane_uniform(p: &Program, st: &Structured, all: &[bool]) -> HashSet<Value> {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let mut same: HashSet<Value> = HashSet::new();
    for b in crate::ir::reverse_postorder(&p.blocks) {
        let block = &p.blocks[b];
        let all_preds_converged = block
            .preds
            .iter()
            .all(|&pred_blk| all.get(pred_blk).copied().unwrap_or(false));
        for phi in &block.phis {
            if matches!(phi.reg, Reg::V(_))
                && all_preds_converged
                && phi.args.iter().all(|a| same.contains(a))
            {
                same.insert(phi.value);
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            let ops: Vec<Operand> = match &inst.fields {
                Fields::Valu(v)
                    if v.dpp.is_none()
                        && v.sdwa.is_none()
                        && !name.starts_with("v_mbcnt")
                        && !name.starts_with("v_cmpx")
                        && !name.contains("lane") =>
                {
                    v.src.clone()
                }
                _ => continue,
            };
            if st.guards[b][i].is_some() {
                continue; // lanes outside EXEC keep another value
            }
            let alike = ops.iter().all(|op| match *op {
                Operand::Vector { reg, .. } => {
                    // every dword of the operand the instruction reads from that register on
                    let read: Vec<Value> = inst
                        .reads
                        .iter()
                        .filter(|r| matches!(r.0, Reg::V(x) if x >= reg))
                        .map(|r| r.1)
                        .collect();
                    !read.is_empty() && read.iter().all(|x| same.contains(x))
                }
                // a scalar is one value; a lane mask is not, unless a compare of such values made it
                Operand::Scalar { code, .. } if code != NULL => inst
                    .read(Reg::S(code))
                    .is_none_or(|x| !is_mask(x) || same.contains(&x)),
                _ => true,
            });
            if alike {
                same.extend(inst.writes.iter().filter(|w| w.0 != Reg::Scc).map(|w| w.1));
            }
        }
    }
    same
}

/// Result of scalar-derivable VGPR analysis for barrier-free `v_readfirstlane`.
#[derive(Default)]
struct ScalarMade {
    /// VGPR values whose active-lane contents are purely scalar functions.
    derived: HashSet<Value>,
    /// Instruction sites to re-evaluate unmasked across every lane.
    evals: HashSet<Site>,
    /// `v_readfirstlane_b32` sites directly satisfied by a scalar-made value.
    reads: HashSet<Site>,
}

/// Identifies pure scalar-derived VGPR computations so wave64-on-wave32 lowering
/// can recompute them locally on every thread instead of emitting LDS exchanges.
fn scalar_made(
    program: &Program,
    st: &Structured,
    converged: &[bool],
    non_uniform_scalars: &[Value],
) -> ScalarMade {
    const PURE_VALU_OPS: &[&str] = &[
        // Move & floating-point arithmetic / transcendentals
        "v_mov_b32",
        "v_add_f32",
        "v_sub_f32",
        "v_subrev_f32",
        "v_mul_f32",
        "v_mul_legacy_f32",
        "v_rcp_f32",
        "v_rcp_iflag_f32",
        "v_rsq_f32",
        "v_sqrt_f32",
        "v_max_f32",
        "v_min_f32",
        "v_fma_f32",
        "v_mad_f32",
        "v_mad_legacy_f32",
        "v_fma_mix_f32",
        "v_floor_f32",
        "v_trunc_f32",
        "v_rndne_f32",
        "v_ceil_f32",
        "v_cvt_f32_u32",
        "v_cvt_f32_i32",
        "v_cvt_u32_f32",
        "v_cvt_i32_f32",
        "v_cvt_f32_f16",
        "v_cvt_f32_ubyte0",
        "v_cvt_f32_ubyte1",
        "v_cvt_f32_ubyte2",
        "v_cvt_f32_ubyte3",
        "v_add_nc_u32",
        "v_sub_nc_u32",
        "v_subrev_nc_u32",
        "v_add3_u32",
        "v_mul_lo_u32",
        "v_mul_hi_u32",
        "v_lshl_add_u32",
        "v_lshlrev_b32",
        "v_lshrrev_b32",
        "v_ashrrev_i32",
        "v_and_b32",
        "v_or_b32",
        "v_xor_b32",
        "v_not_b32",
        "v_min_u32",
        "v_max_u32",
    ];
    let is_scalar_pure_valu = |op: &str| PURE_VALU_OPS.contains(&op);

    let block_count = program.blocks.len();
    let is_plain_scalar_reg = |reg: Reg| {
        matches!(reg, Reg::Scc) || matches!(reg, Reg::S(s) if s != EXEC && s != EXEC + 1)
    };
    let is_lane_mask = |val: Value| st.masks.contains_key(&val) || st.highs.contains_key(&val);

    // Propagate taint from per-lane/per-half scalars through scalar phis and ops.
    let mut tainted: HashSet<Value> = non_uniform_scalars.iter().copied().collect();
    let mut def_blk = HashMap::new();
    for (blk_idx, blk) in program.blocks.iter().enumerate() {
        for phi in &blk.phis {
            def_blk.insert(phi.value, blk_idx);
        }
        for insn in &blk.insts {
            for &(_, val) in &insn.writes {
                def_blk.insert(val, blk_idx);
            }
        }
    }
    if !tainted.is_empty() {
        loop {
            let mut grew = false;
            for blk in &program.blocks {
                for phi in &blk.phis {
                    if is_plain_scalar_reg(phi.reg) && phi.args.iter().any(|a| tainted.contains(a))
                    {
                        grew |= tainted.insert(phi.value);
                    }
                }
                for insn in &blk.insts {
                    if insn
                        .reads
                        .iter()
                        .any(|&(r, v)| is_plain_scalar_reg(r) && tainted.contains(&v))
                    {
                        for &(r, w) in &insn.writes {
                            if is_plain_scalar_reg(r) {
                                grew |= tainted.insert(w);
                            }
                        }
                    }
                }
            }
            if !grew {
                break;
            }
        }
    }

    let reachable_stopping_at = |start_blk: usize, stop_sites: &[Site]| -> Vec<bool> {
        let mut seen = vec![false; block_count];
        let mut work: Vec<usize> = program.blocks[start_blk].exit.successors().collect();
        while let Some(cur) = work.pop() {
            if seen[cur] {
                continue;
            }
            seen[cur] = true;
            if !stop_sites.iter().any(|&(sb, _)| sb == cur) {
                work.extend(program.blocks[cur].exit.successors());
            }
        }
        seen
    };

    let bool_solver = RefCell::new(st.bools.clone());
    let exec_covers = |def_sites: &[Site], use_site: Site| -> bool {
        let use_guard = st.guards[use_site.0][use_site.1];
        def_sites.iter().all(|&(db, di)| {
            let Some(def_guard) = st.guards[db][di] else {
                return true;
            };
            let guard_ok = use_guard == Some(def_guard)
                || use_guard.is_some_and(|ug| bool_solver.borrow_mut().implies(ug, def_guard))
                || bool_solver
                    .borrow_mut()
                    .implies(st.reach[use_site.0], def_guard);
            if !guard_ok {
                return false;
            }
            if db == use_site.0 && di < use_site.1 {
                return true;
            }
            let after_def = reachable_stopping_at(db, def_sites);
            st.bools.support(def_guard).iter().all(|atom| {
                atom.values().all(|v| {
                    let Some(&redef_blk) = def_blk.get(&v) else {
                        return true;
                    };
                    if !after_def[redef_blk] {
                        return true;
                    }
                    if redef_blk == use_site.0 {
                        return false;
                    }
                    let blocked = def_sites.iter().any(|&(sb, _)| sb == redef_blk);
                    blocked || !reachable_stopping_at(redef_blk, def_sites)[use_site.0]
                })
            })
        })
    };

    let wave_secs: Vec<_> = (0..block_count)
        .map(|b| super::wave::sections(program, b))
        .collect();
    let mut origin_sites: HashMap<Value, Vec<Site>> = HashMap::new();
    let mut out_made = ScalarMade::default();
    let rpo = crate::ir::reverse_postorder(&program.blocks);

    loop {
        let mut grew = false;
        for &blk_idx in &rpo {
            let blk = &program.blocks[blk_idx];
            let preds_converged = blk
                .preds
                .iter()
                .all(|&pred_blk| converged.get(pred_blk).copied().unwrap_or(false));
            if preds_converged {
                for phi in &blk.phis {
                    let is_vgpr_phi = matches!(phi.reg, Reg::V(_));
                    if !is_vgpr_phi
                        || origin_sites.contains_key(&phi.value)
                        || !phi.args.iter().all(|arg| origin_sites.contains_key(arg))
                    {
                        continue;
                    }
                    let mut merged: Vec<Site> = phi
                        .args
                        .iter()
                        .flat_map(|arg| origin_sites[arg].iter().copied())
                        .collect();
                    merged.sort_unstable();
                    merged.dedup();
                    origin_sites.insert(phi.value, merged);
                    out_made.derived.insert(phi.value);
                    grew = true;
                }
            }

            for (inst_idx, insn) in blk.insts.iter().enumerate() {
                if wave_secs[blk_idx]
                    .iter()
                    .any(|(&start, sec)| inst_idx > start && inst_idx < sec.end)
                {
                    continue;
                }
                let use_site = (blk_idx, inst_idx);
                let vreg_is_made = |vreg: u8| -> bool {
                    insn.read(Reg::V(vreg)).is_some_and(|val| {
                        origin_sites
                            .get(&val)
                            .is_some_and(|sites| exec_covers(sites, use_site))
                    })
                };

                let op_name = insn.name();
                if op_name == "v_readfirstlane_b32" {
                    if let Fields::Valu(valu) = &insn.fields
                        && let Some(&Operand::Vector { reg, .. }) = valu.src.first()
                        && vreg_is_made(reg)
                    {
                        grew |= out_made.reads.insert(use_site);
                    }
                    continue;
                }
                if out_made.evals.contains(&use_site) {
                    continue;
                }
                let has_bad_scalar = insn.reads.iter().any(|&(r, v)| {
                    is_plain_scalar_reg(r) && (tainted.contains(&v) || is_lane_mask(v))
                });
                let writes_only_vgpr = !insn.writes.is_empty()
                    && insn.writes.iter().all(|&(r, _)| matches!(r, Reg::V(_)));
                if has_bad_scalar || !writes_only_vgpr {
                    continue;
                }

                let eligible = match &insn.fields {
                    Fields::Valu(valu) => {
                        is_scalar_pure_valu(op_name)
                            && valu.dpp.is_none()
                            && valu.sdwa.is_none()
                            && insn.writes.len() == 1
                            && matches!(valu.dst, Some(Operand::Vector { dwords: 1, .. }))
                            && valu.src.iter().all(|src_op| match *src_op {
                                Operand::Vector { reg, dwords } => dwords == 1 && vreg_is_made(reg),
                                Operand::Scalar { .. } => true,
                                Operand::Const(_) | Operand::Literal(_) => true,
                                _ => false,
                            })
                    }
                    Fields::Buffer {
                        addr: buf_addr,
                        soffset: buf_soff,
                        offen: use_off,
                        idxen: use_idx,
                        lds: to_lds,
                        tfe: has_tfe,
                        ..
                    } => {
                        let ok_flags = op_name.starts_with("buffer_load_") && !*to_lds && !*has_tfe;
                        let ok_soff =
                            matches!(buf_soff, Operand::Scalar { .. } | Operand::Const(_));
                        let ok_addr = match *buf_addr {
                            Operand::Vector { reg, dwords } if *use_off || *use_idx => {
                                (0..dwords).all(|k| vreg_is_made(reg + k))
                            }
                            _ => true,
                        };
                        ok_flags && ok_soff && ok_addr
                    }
                    Fields::Image { addr: img_addr, .. } => {
                        let is_tex_load = matches!(op_name, "image_load" | "image_load_mip");
                        is_tex_load
                            && img_addr.iter().all(|coord_op| match *coord_op {
                                Operand::Vector { reg, dwords } => {
                                    (0..dwords).all(|k| vreg_is_made(reg + k))
                                }
                                _ => false,
                            })
                    }
                    _ => false,
                };
                if eligible {
                    for &(_, written) in &insn.writes {
                        origin_sites.insert(written, vec![use_site]);
                        out_made.derived.insert(written);
                    }
                    out_made.evals.insert(use_site);
                    grew = true;
                }
            }
        }
        if !grew {
            return out_made;
        }
    }
}

/// What a register value holds, for [`wave_local`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wave {
    /// Nothing that depends on how the threads are divided into waves.
    Plain,
    /// The number of the wave's first lane in a mask (`s_ff1`).
    First,
    /// A reduction over the wave's lanes: a count, a sum, a minimum...
    Total(super::wave::Op),
    /// A count or sum over the lanes below this one.
    Prefix,
    /// Derived from what a first-lane atomic returned: the slots the wave reserved.
    Base,
    /// A mix the idiom does not make.
    Mixed,
}

/// Checks whether a wave64 compute program can safely run with each wave32 host wave acting
/// independently (`with_local_waves`), where wave-wide ops follow the allocation idiom.
/// picks the first lane; a count or sum only goes into that lane's atomic on a shared counter;
/// a prefix only goes onto the base that atomic returned; the first lane does nothing else.
/// Anything else done with them takes one wave to be the whole thread group (a tile's result,
/// say) and is refused, with the offset and what was found.
/// Lane masks read as numbers by other instructions and lane reads outside whole-wave sections
/// are stopped by the lowering itself.
// shortcut: `v_readfirstlane` of a value that differs between lanes is taken as it is (this
// host wave's first lane), and a guarded write of a plain value over a wave-dependent one is
// the only mix of old and new lanes that is looked at.
pub(super) fn wave_local(p: &Program, st: &Structured) -> Result<(), (usize, &'static str)> {
    use super::wave::{Op, Shape};
    const FIRST: Why = "a wave's first-lane number used as data";
    const TOTAL: Why = "a count or sum over the wave used as data";
    const PREFIX: Why = "a count or sum over the lanes below used without a reserved base";
    const MIXED: Why = "a value that depends on the wave on some paths only";
    const EFFECT: Why = "first-lane write outside wave reservation";
    // Allow LDS reservation counter when configured by per-hash `own_barriers` rule.
    let allow_lds_counter = super::by_hash::current_lowering().own_barriers.is_some();
    fn of(kind: &HashMap<Value, Wave>, v: Option<Value>) -> Wave {
        v.and_then(|v| kind.get(&v).copied()).unwrap_or(Wave::Plain)
    }
    fn put(kind: &mut HashMap<Value, Wave>, v: Value, k: Wave) {
        if k == Wave::Plain {
            kind.remove(&v);
        } else {
            kind.insert(v, k);
        }
    }
    let wild = |k: Wave| !matches!(k, Wave::Plain | Wave::Base);
    let why = |k: Wave| match k {
        Wave::First => FIRST,
        Wave::Total(_) => TOTAL,
        Wave::Prefix => PREFIX,
        _ => MIXED,
    };
    // a mask (by its low dword) under which only a wave's first lane runs
    let first_mask = |firsts: &HashSet<Value>, m: Option<Value>| {
        m.and_then(|m| st.masks.get(&m)).is_some_and(|&b| {
            st.bools
                .support(b)
                .iter()
                .any(|a| matches!(a, Atom::Lane(v) if firsts.contains(v)))
        })
    };
    // One instruction outside a section: the kind of what it writes, and whether it is a
    // first lane's reservation.
    let step = |inst: &Inst,
                kind: &HashMap<Value, Wave>,
                firsts: &mut HashSet<Value>|
     -> Result<(Wave, bool), Why> {
        let name = inst.name();
        let val = |op: &Operand| match *op {
            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
            Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
            _ => None,
        };
        let ops: Vec<Operand> = match &inst.fields {
            Fields::Valu(v) => v.src.clone(),
            Fields::Sop { dst, src, .. } => {
                let mut o = src.clone();
                if matches!(name, "s_addk_i32" | "s_mulk_i32") {
                    o.extend(dst.iter().copied());
                }
                o
            }
            Fields::Buffer { data, .. }
                if name.contains("_atomic_") || name.contains("_store_") =>
            {
                data.iter().copied().collect()
            }
            Fields::Ds { data, .. } if allow_lds_counter && name == "ds_add_rtn_u32" => {
                data.clone()
            }
            _ => Vec::new(),
        };
        let kinds: Vec<Wave> = ops.iter().map(|o| of(kind, val(o))).collect();
        // Everything else it reads (addresses, descriptors, SCC, the high dwords of wide
        // operands) must not depend on the wave. Not EXEC, and not the old value of a VGPR it
        // writes, which only the lanes outside EXEC keep.
        let named: Vec<Value> = ops.iter().filter_map(&val).collect();
        for &(r, v) in &inst.reads {
            let kept = matches!(r, Reg::V(_)) && inst.writes.iter().any(|w| w.0 == r);
            if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) || kept || named.contains(&v) {
                continue;
            }
            let k = of(kind, Some(v));
            if wild(k) {
                return Err(why(k));
            }
        }
        let w = kinds
            .iter()
            .copied()
            .find(|&k| wild(k))
            .unwrap_or(Wave::Mixed);
        let sum = |k: Wave| k == Wave::Total(Op::AddU);
        let is_mask = |o: &Operand| {
            val(o).is_some_and(|v| st.masks.contains_key(&v) || st.highs.contains_key(&v))
        };
        let mut reserved = false;
        let out = match (name, &kinds[..]) {
            ("s_ff1_i32_b64" | "s_ff1_i32_b32", _) if ops.first().is_some_and(is_mask) => {
                Wave::First
            }
            ("s_bcnt1_i32_b64" | "s_bcnt1_i32_b32", _) if ops.first().is_some_and(is_mask) => {
                Wave::Total(Op::AddU)
            }
            // bits of a mask below the lane; with -1 for the mask, the lane's number
            ("v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32", [_, b]) => {
                match (matches!(ops[0], Operand::Scalar { .. }), *b) {
                    (_, Wave::Prefix) | (true, Wave::Plain | Wave::Base) => Wave::Prefix,
                    (false, Wave::Plain | Wave::Base) => Wave::Plain,
                    (_, k) => return Err(why(k)),
                }
            }
            // nothing wave-dependent goes in; what derives from a reserved base stays marked
            _ if !kinds.iter().any(|&k| wild(k)) => {
                let derives = matches!(inst.fields, Fields::Valu(_) | Fields::Sop { .. });
                if derives && kinds.contains(&Wave::Base) {
                    Wave::Base
                } else {
                    Wave::Plain
                }
            }
            ("v_mov_b32" | "s_mov_b32", [k]) => *k,
            ("v_cmp_eq_i32" | "v_cmp_eq_u32" | "v_cmpx_eq_i32" | "v_cmpx_eq_u32", [a, b]) => {
                // the lane whose own number is the first lane's
                let lane = match (*a, *b) {
                    (Wave::First, k) if !wild(k) => &ops[1],
                    (k, Wave::First) if !wild(k) => &ops[0],
                    _ => return Err(why(w)),
                };
                if !matches!(lane, Operand::Vector { .. }) {
                    return Err(FIRST);
                }
                let mask = match &inst.fields {
                    _ if name.starts_with("v_cmpx") => inst.write(Reg::S(EXEC)),
                    Fields::Valu(v) => match v.dst {
                        Some(Operand::Scalar { code, .. }) => inst.write(Reg::S(code)),
                        _ => None,
                    },
                    _ => None,
                };
                firsts.extend(mask);
                Wave::Plain
            }
            ("v_add_nc_u32" | "s_add_i32", [a, b]) => match (*a, *b) {
                (Wave::Prefix, Wave::Base) | (Wave::Base, Wave::Prefix) => Wave::Base,
                (Wave::Prefix, Wave::Plain | Wave::Prefix) | (Wave::Plain, Wave::Prefix) => {
                    Wave::Prefix
                }
                (x, y) if sum(x) && sum(y) => x,
                _ => return Err(why(w)),
            },
            ("v_sub_nc_u32" | "s_sub_i32", [a, b]) => match (*a, *b) {
                (Wave::Base, Wave::Prefix) => Wave::Base,
                (Wave::Prefix, Wave::Plain) => Wave::Prefix,
                (Wave::Plain, y) if sum(y) && matches!(ops[0], Operand::Const(128)) => y,
                _ => return Err(why(w)),
            },
            ("s_mul_i32" | "v_mul_lo_u32" | "v_mul_u32_u24", [a, b]) => match (*a, *b) {
                (x, Wave::Plain) | (Wave::Plain, x) if sum(x) || x == Wave::Prefix => x,
                _ => return Err(why(w)),
            },
            ("s_lshl_b32", [x, Wave::Plain]) | ("v_lshlrev_b32", [Wave::Plain, x])
                if sum(*x) || *x == Wave::Prefix =>
            {
                *x
            }
            ("v_lshl_add_u32", [Wave::Prefix, Wave::Plain, c]) if !wild(*c) => {
                if *c == Wave::Base {
                    Wave::Base
                } else {
                    Wave::Prefix
                }
            }
            // Fused `base + prefix * stride` slot indexing in scan kernels.
            (
                "v_mad_u32_u24",
                [Wave::Prefix, Wave::Plain, acc] | [Wave::Plain, Wave::Prefix, acc],
            ) if !wild(*acc) => {
                if *acc == Wave::Base {
                    Wave::Base
                } else {
                    Wave::Prefix
                }
            }
            // Group-shared LDS reservation counter permitted under `own_barriers`.
            ("ds_add_rtn_u32", [Wave::Total(Op::AddU)]) if allow_lds_counter => {
                let exec_val = inst.read(Reg::S(EXEC));
                if !first_mask(firsts, exec_val) {
                    return Err(TOTAL);
                }
                reserved = true;
                Wave::Base
            }
            // the reservation: the first lane adds its wave's total to a shared counter
            (_, [Wave::Total(op)]) if name.contains("_atomic_") => {
                let want = match op {
                    Op::AddU => "buffer_atomic_add",
                    Op::MinU => "buffer_atomic_umin",
                    Op::MaxU => "buffer_atomic_umax",
                    Op::MinI => "buffer_atomic_smin",
                    Op::MaxI => "buffer_atomic_smax",
                    Op::Or => "buffer_atomic_or",
                    Op::And => "buffer_atomic_and",
                    Op::Xor => "buffer_atomic_xor",
                    _ => "",
                };
                if name != want || !first_mask(firsts, inst.read(Reg::S(EXEC))) {
                    return Err(TOTAL);
                }
                reserved = true;
                Wave::Base
            }
            _ => return Err(why(w)),
        };
        Ok((out, reserved))
    };
    let sections: Vec<_> = (0..p.blocks.len())
        .map(|b| super::wave::sections(p, b))
        .collect();
    let order = crate::ir::reverse_postorder(&p.blocks);
    let pass = |kind: &mut HashMap<Value, Wave>,
                firsts: &mut HashSet<Value>,
                check: bool|
     -> Result<(), (usize, Why)> {
        // Tracks values written as plain under a specific `(block, guard)` while
        // inactive lanes retain a prior wave-dependent value.
        let mut guarded_plain: HashMap<Value, (usize, Bool)> = HashMap::new();
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                let mut k = Wave::Plain;
                for (n, &a) in phi.args.iter().enumerate() {
                    let x = of(kind, Some(a));
                    k = match (k, x) {
                        _ if n == 0 => x,
                        (k, x) if k == x => k,
                        (Wave::Plain, m @ (Wave::Base | Wave::Prefix))
                        | (m @ (Wave::Base | Wave::Prefix), Wave::Plain) => m,
                        _ => Wave::Mixed,
                    };
                }
                put(kind, phi.value, k);
            }
            for (i, inst) in block.insts.iter().enumerate() {
                // inside a whole-wave section: what the simulation found each value to be
                if let Some((_, sec)) = sections[b].iter().find(|(s, sec)| i > **s && i < sec.end) {
                    for &(_, w) in &inst.writes {
                        let k = match sec.shapes.get(&w) {
                            None => Wave::Mixed,
                            Some(&Shape::K(_)) => Wave::Plain,
                            Some(&Shape::Value(v)) => of(kind, Some(v)),
                            Some(&Shape::Masked(src, _, _)) => of(kind, Some(src)),
                            Some(&Shape::Active(op, src, mask, _)) => match of(kind, Some(src)) {
                                Wave::Plain | Wave::Base => Wave::Total(op),
                                // the first lane's own sum of a total is that total
                                Wave::Total(o) if o == op && first_mask(firsts, Some(mask)) => {
                                    Wave::Total(op)
                                }
                                _ => Wave::Mixed,
                            },
                            Some(&Shape::Prefix(Op::AddU, src, mask, _, _)) => {
                                match of(kind, Some(src)) {
                                    Wave::Plain | Wave::Base => Wave::Prefix,
                                    Wave::Total(Op::AddU) if first_mask(firsts, Some(mask)) => {
                                        Wave::Prefix
                                    }
                                    _ => Wave::Mixed,
                                }
                            }
                            Some(_) => Wave::Mixed,
                        };
                        put(kind, w, k);
                    }
                    continue;
                }
                let name = inst.name();
                if name.starts_with("s_cbranch") {
                    continue; // with the block's exit, below
                }
                // Consumers in the same block under the exact same guard observe only the
                // plain lanes of a guarded overwrite; temporarily unmask them for `step`.
                let active_guard = st.guards[b][i];
                let unmasked: Vec<Value> = active_guard
                    .map(|g| {
                        inst.reads
                            .iter()
                            .filter_map(|&(_, val)| {
                                (guarded_plain.get(&val) == Some(&(b, g))
                                    && kind.get(&val) == Some(&Wave::Mixed))
                                .then_some(val)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                for val in &unmasked {
                    kind.remove(val);
                }
                let step_res = step(inst, kind, firsts);
                for &val in &unmasked {
                    kind.insert(val, Wave::Mixed);
                }
                let (k, reserved) = match step_res {
                    Ok(r) => r,
                    Err(why) if check => return Err((inst.machine.offset, why)),
                    Err(_) => (Wave::Mixed, false),
                };
                // the same test as `Lower::inst`'s `effect`
                let effect = matches!(inst.fields, Fields::Exp { .. })
                    || matches!(inst.fields, Fields::Flat { .. })
                        && !name.starts_with("global_load_")
                    || name.contains("store")
                    || name.contains("atomic")
                    || matches!(inst.fields, Fields::Ds { .. })
                        && !(name.starts_with("ds_read")
                            || name.starts_with("ds_swizzle")
                            || name.contains("permute"));
                if check && effect && !reserved && first_mask(firsts, inst.read(Reg::S(EXEC))) {
                    return Err((inst.machine.offset, EFFECT));
                }
                for &(r, w) in &inst.writes {
                    let mut kw = match r {
                        // "some lane is counted" keeps the count's kind; any other SCC is one bit of data
                        Reg::Scc if !name.starts_with("s_bcnt1") => {
                            if wild(k) {
                                Wave::Mixed
                            } else {
                                Wave::Plain
                            }
                        }
                        _ => k,
                    };
                    // Record when a guarded plain write overwrites a VGPR holding a prior
                    // wave-dependent value so subsequent same-guard reads stay plain.
                    if let Some(g) = active_guard
                        && matches!(r, Reg::V(_))
                        && kw == Wave::Plain
                    {
                        let prev_val = inst.read(r);
                        let prev_kind = of(kind, prev_val);
                        let was_wave_dep =
                            matches!(prev_kind, Wave::First | Wave::Total(_) | Wave::Prefix)
                                || (prev_kind == Wave::Mixed
                                    && prev_val.is_some_and(|pv| guarded_plain.contains_key(&pv)));
                        if was_wave_dep {
                            kw = Wave::Mixed;
                            guarded_plain.insert(w, (b, g));
                        }
                    }
                    put(kind, w, kw);
                }
            }
            // a branch on "some lane is counted": fine where the structure made it the lane's
            // own bit (the mask is EXEC under a scalar condition)
            if check
                && let Some(last) = block.insts.last()
                && last.name().starts_with("s_cbranch_scc")
                && let Some(scc) = last.read(Reg::Scc)
                && wild(of(kind, Some(scc)))
            {
                let own = matches!(st.exits[b], LaneExit::Branch { when, .. }
                    if !st.bools.support(when).iter().any(|a| matches!(a, Atom::Uniform(v) if *v == scc)));
                if !own {
                    return Err((last.machine.offset, TOTAL));
                }
            }
        }
        Ok(())
    };
    let mut kind: HashMap<Value, Wave> = HashMap::new();
    let mut firsts: HashSet<Value> = HashSet::new();
    // to a fixpoint (values carried around loops), then once more to say what is wrong
    let mut settled = false;
    for _ in 0..16 {
        let before = (kind.clone(), firsts.len());
        pass(&mut kind, &mut firsts, false)?;
        if (&before.0, before.1) == (&kind, firsts.len()) {
            settled = true;
            break;
        }
    }
    if !settled {
        return Err((0, MIXED));
    }
    pass(&mut kind, &mut firsts, true)
}

/// DXIL `dx.op.barrier` flags for synthetic wave-half synchronization:
/// `SyncThreadGroup` (1) | `TGSMFence` (8).
const MEETING_MODE: u32 = 9;

/// Per-block synthetic barrier requirements for split-wave LDS ordering.
#[derive(Clone, Copy, Default)]
struct LdsMeeting {
    /// Emit a barrier at block entry (entered from a divergent LDS region).
    on_entry: bool,
    /// Emit a barrier before block exit (exiting into a divergent LDS region).
    on_exit: bool,
    /// At least one target divergent LDS region performs LDS writes.
    target_writes: bool,
}

/// Synthetic LDS barriers provably redundant because no LDS write occurred since
/// the previous retained synchronization point.
#[derive(Default)]
struct LdsDeferred {
    /// Elidable per-instruction read barriers in converged blocks.
    reads: HashSet<Site>,
    /// Elidable entry barriers from [`LdsMeeting::on_entry`].
    on_entry: Vec<bool>,
    /// Elidable exit barriers from [`LdsMeeting::on_exit`].
    on_exit: Vec<bool>,
}

/// Classification of an instruction's interaction with LDS ordering.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LdsAccess {
    Load,
    StoreOrAtomic,
    Barrier,
    Other,
}

fn classify_lds_op(insn: &Inst) -> LdsAccess {
    let op = insn.name();
    match &insn.fields {
        Fields::Ds { .. } if op.starts_with("ds_swizzle") || op.contains("permute") => {
            LdsAccess::Other
        }
        Fields::Ds { .. } if op.starts_with("ds_read") => LdsAccess::Load,
        Fields::Ds { .. } => LdsAccess::StoreOrAtomic,
        Fields::Buffer { lds: true, .. } | Fields::Flat { lds: true, .. } => {
            LdsAccess::StoreOrAtomic
        }
        Fields::Sopp { .. } if op == "s_barrier" => LdsAccess::Barrier,
        _ => LdsAccess::Other,
    }
}

fn push_exit_targets(exit: LaneExit, dst: &mut Vec<usize>) {
    match exit {
        LaneExit::Jump(target) => dst.push(target),
        LaneExit::Branch {
            taken, not_taken, ..
        } => dst.extend_from_slice(&[taken, not_taken]),
        LaneExit::End | LaneExit::Indirect => {}
    }
}

/// Disjoint-set helper grouping connected divergent IR blocks into regions.
struct RegionDsu(Vec<usize>);

impl RegionDsu {
    fn new(len: usize) -> Self {
        Self((0..len).collect())
    }

    fn root(&mut self, mut x: usize) -> usize {
        while self.0[x] != x {
            let parent = self.0[x];
            self.0[x] = self.0[parent];
            x = self.0[x];
        }
        x
    }

    fn unite(&mut self, a: usize, b: usize) {
        let ra = self.root(a);
        let rb = self.root(b);
        if ra != rb {
            self.0[ra] = rb;
        }
    }
}

/// Plans threadgroup barriers around divergent LDS regions when running a
/// wave64 console shader across two wave32 host waves. Returns `None` if a
/// single divergent region performs both LDS reads and writes across both halves.
fn plan_lds_meetings(
    program: &Program,
    st: &Structured,
    converged: &[bool],
    lane_val: Option<Value>,
) -> Option<Vec<LdsMeeting>> {
    let blk_count = st.exits.len();
    let mut dsu = RegionDsu::new(blk_count);
    let mut targets = Vec::with_capacity(2);

    for blk in 0..blk_count {
        targets.clear();
        push_exit_targets(st.exits[blk], &mut targets);
        if !converged[blk] {
            for &succ in &targets {
                if !converged[succ] {
                    dsu.unite(blk, succ);
                }
            }
        }
    }

    let mut reg_reads = vec![false; blk_count];
    let mut reg_writes = vec![false; blk_count];
    for (blk_idx, blk) in program.blocks.iter().enumerate().take(blk_count) {
        if converged[blk_idx] {
            continue;
        }
        let rep = dsu.root(blk_idx);
        for insn in &blk.insts {
            match classify_lds_op(insn) {
                LdsAccess::Load => reg_reads[rep] = true,
                LdsAccess::StoreOrAtomic => reg_writes[rep] = true,
                LdsAccess::Barrier | LdsAccess::Other => {}
            }
        }
    }

    let half_preds = lane_val.map(|v| find_half_wave_atoms(program, v));
    let mut implies_cache: HashMap<(Bool, Atom), bool> = HashMap::new();
    for rep in 0..blk_count {
        if !(reg_reads[rep] && reg_writes[rep]) {
            continue;
        }
        let members: Vec<usize> = (0..blk_count)
            .filter(|&b| !converged[b] && dsu.root(b) == rep)
            .collect();
        let single_half_safe = match (&members[..], &half_preds) {
            (&[blk], Some((lo_atoms, hi_atoms))) => {
                let simple_skip = match (&program.blocks[blk].preds[..], st.exits[blk]) {
                    (&[pred_blk], LaneExit::Jump(join_blk))
                        if converged[pred_blk] && converged[join_blk] =>
                    {
                        targets.clear();
                        push_exit_targets(st.exits[pred_blk], &mut targets);
                        targets.contains(&join_blk)
                    }
                    _ => false,
                };
                let confined = |atoms: &[Atom], cache: &mut HashMap<(Bool, Atom), bool>| {
                    atoms
                        .iter()
                        .any(|&atom| bdd_implies_atom(st, st.reach[blk], atom, cache))
                };
                simple_skip
                    && (confined(lo_atoms, &mut implies_cache)
                        || confined(hi_atoms, &mut implies_cache))
            }
            _ => false,
        };
        if !single_half_safe {
            return None;
        }
    }

    let mut schedule = vec![LdsMeeting::default(); blk_count];
    for blk in 0..blk_count {
        targets.clear();
        push_exit_targets(st.exits[blk], &mut targets);
        for &succ in &targets {
            if converged[blk] && !converged[succ] {
                let rep = dsu.root(succ);
                if reg_reads[rep] || reg_writes[rep] {
                    schedule[blk].on_exit = true;
                }
                if reg_writes[rep] {
                    schedule[blk].target_writes = true;
                }
            } else if !converged[blk] && converged[succ] {
                let rep = dsu.root(blk);
                if reg_reads[rep] || reg_writes[rep] {
                    schedule[succ].on_entry = true;
                }
            }
        }
    }
    Some(schedule)
}

/// Forward dirty-write dataflow pass identifying split-wave LDS read barriers
/// that can be safely elided because no LDS write reaches them since the last barrier.
fn lds_left_out(
    program: &Program,
    st: &Structured,
    converged: &[bool],
    plan: Option<&[LdsMeeting]>,
) -> LdsDeferred {
    // Only blocks every per-block table covers are walked.
    let blk_count = program.blocks.len().min(st.exits.len());
    let blk_count = blk_count.min(converged.len());
    let skipped_insts: Vec<HashSet<usize>> = (0..blk_count)
        .map(|blk_id| {
            super::wave::sections(program, blk_id)
                .iter()
                .flat_map(|(&start, sec)| (start + 1)..sec.end)
                .collect()
        })
        .collect();

    let eval_block =
        |blk: usize, mut has_write: bool, mut record: Option<&mut LdsDeferred>| -> bool {
            let meet = plan.and_then(|p| p.get(blk)).copied().unwrap_or_default();
            if meet.on_entry {
                if !has_write && let Some(out) = record.as_deref_mut() {
                    out.on_entry[blk] = true;
                }
                has_write = false;
            }
            let per_inst_barriers = plan.is_none() || converged[blk];
            for (idx, insn) in program.blocks[blk].insts.iter().enumerate() {
                let emitted = !skipped_insts[blk].contains(&idx);
                match classify_lds_op(insn) {
                    LdsAccess::StoreOrAtomic => has_write = true,
                    LdsAccess::Load if emitted && per_inst_barriers => {
                        if !has_write && let Some(out) = record.as_deref_mut() {
                            out.reads.insert((blk, idx));
                        }
                        has_write = false;
                    }
                    LdsAccess::Barrier if emitted && converged[blk] => has_write = false,
                    _ => {}
                }
            }
            if meet.on_exit {
                if !has_write
                    && !meet.target_writes
                    && let Some(out) = record.as_deref_mut()
                {
                    out.on_exit[blk] = true;
                }
                has_write = false;
            }
            has_write
        };

    let mut dirty_entry = vec![false; blk_count];
    let mut targets = Vec::with_capacity(2);
    loop {
        let mut propagated = false;
        for blk in 0..blk_count {
            if !eval_block(blk, dirty_entry[blk], None) {
                continue;
            }
            targets.clear();
            push_exit_targets(st.exits[blk], &mut targets);
            for &succ in &targets {
                if succ < blk_count && !dirty_entry[succ] {
                    dirty_entry[succ] = true;
                    propagated = true;
                }
            }
        }
        if !propagated {
            break;
        }
    }

    let mut elided = LdsDeferred {
        reads: HashSet::new(),
        on_entry: vec![false; blk_count],
        on_exit: vec![false; blk_count],
    };
    for blk in 0..blk_count {
        eval_block(blk, dirty_entry[blk], Some(&mut elided));
    }
    elided
}

/// Extracts the entry lane-ID VGPR (`v0`) for single-wave `[64, 1, 1]` wave64
/// compute shaders flagged with the per-hash `halves` optimization rule.
fn half_lane(program: &Program, native: &NativeProgram) -> Option<Value> {
    let StageIo::Cs(cs) = &native.io else {
        return None;
    };
    let eligible =
        super::by_hash::current_lowering().halves && native.wave64 && cs.threads == [64, 1, 1];
    if !eligible {
        return None;
    }
    program
        .inputs
        .iter()
        .find_map(|&(reg, val)| (reg == Reg::V(0)).then_some(val))
}

/// Finds integer compare atoms against `lane_val` that restrict execution
/// exclusively to the lower (`0..32`) or upper (`32..64`) wave half.
fn find_half_wave_atoms(program: &Program, lane_val: Value) -> (Vec<Atom>, Vec<Atom>) {
    let mut lo_half = Vec::new();
    let mut hi_half = Vec::new();
    for blk in &program.blocks {
        for insn in &blk.insts {
            let Fields::Valu(valu) = &insn.fields else {
                continue;
            };
            if valu.dpp.is_some() || valu.sdwa.is_some() {
                continue;
            }
            let op = insn.name();
            let Some(after_prefix) = op
                .strip_prefix("v_cmpx_")
                .or_else(|| op.strip_prefix("v_cmp_"))
            else {
                continue;
            };
            let Some(rel) = after_prefix
                .strip_suffix("_u32")
                .or_else(|| after_prefix.strip_suffix("_i32"))
            else {
                continue;
            };
            let parse_lane_const = |operand: &Operand| match *operand {
                Operand::Const(c) => crate::resource::inline(c).filter(|&v| v < 64),
                Operand::Literal(v) if v < 64 => Some(v),
                _ => None,
            };
            let matches_lane = |operand: &Operand| matches!(*operand, Operand::Vector { reg, .. } if insn.read(Reg::V(reg)) == Some(lane_val));
            let (norm_rel, bound) = match valu.src.as_slice() {
                [lhs, rhs] if matches_lane(rhs) => {
                    let Some(c) = parse_lane_const(lhs) else {
                        continue;
                    };
                    let flipped = match rel {
                        "gt" => "lt",
                        "lt" => "gt",
                        "ge" => "le",
                        "le" => "ge",
                        "eq" => "eq",
                        _ => continue,
                    };
                    (flipped, c)
                }
                [lhs, rhs] if matches_lane(lhs) => {
                    let Some(c) = parse_lane_const(rhs) else {
                        continue;
                    };
                    (rel, c)
                }
                _ => continue,
            };
            let is_lower = match norm_rel {
                "lt" if bound <= 32 => true,
                "le" if bound <= 31 => true,
                "eq" => bound <= 31,
                "gt" if bound >= 31 => false,
                "ge" if bound >= 32 => false,
                _ => continue,
            };
            let dest = if is_lower { &mut lo_half } else { &mut hi_half };
            for &(reg, val) in &insn.writes {
                if matches!(reg, Reg::S(_)) {
                    dest.push(Atom::Lane(val));
                }
            }
        }
    }
    (lo_half, hi_half)
}

/// Checks via memoized BDD traversal whether boolean `cond` implies `req_atom`.
fn bdd_implies_atom(
    st: &Structured,
    cond: Bool,
    req_atom: Atom,
    cache: &mut HashMap<(Bool, Atom), bool>,
) -> bool {
    if cond == Bool::FALSE {
        return true;
    }
    if let Some(&memo_val) = cache.get(&(cond, req_atom)) {
        return memo_val;
    }
    let result = match st.bools.node(cond) {
        None => false,
        Some((atom, false_br, _)) if atom == req_atom => false_br == Bool::FALSE,
        Some((_, false_br, true_br)) => {
            bdd_implies_atom(st, false_br, req_atom, cache)
                && bdd_implies_atom(st, true_br, req_atom, cache)
        }
    };
    cache.insert((cond, req_atom), result);
    result
}

/// Masks held as numbers or constant lane sets in guards or lane branches: the lane tests its
/// own bit by its console lane.
fn lane_constant_masks(structured: &Structured) -> bool {
    let whens = structured.exits.iter().filter_map(|e| match *e {
        LaneExit::Branch { when, .. } => Some(when),
        _ => None,
    });
    let mut work: Vec<Bool> = structured
        .guards
        .iter()
        .flatten()
        .flatten()
        .copied()
        .chain(whens)
        .collect();
    // Through lane-mask joins too: an edge that brings a number or a constant lane set needs
    // the lane's own bit of it.
    // shortcut: masks only selects read (`v_cndmask_b32`, carries in) are not followed; such
    // a program still stops with "a constant lane mask" or "an opaque lane mask".
    let (mut seen, mut joins) = (HashSet::new(), HashSet::new());
    while let Some(g) = work.pop() {
        if !seen.insert(g) {
            continue;
        }
        for a in structured.bools.support(g) {
            match a {
                Atom::Opaque(_, _) | Atom::Constant(_) => return true,
                Atom::Phi(id) if joins.insert(id) => {
                    if let Some(phi_edges) = structured.phi_masks.get(&id) {
                        work.extend(phi_edges.iter().copied());
                    }
                }
                _ => {}
            }
        }
    }
    false
}

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Maximum wave width reported by the host D3D12 device (`0` = unknown).
static HOST_MAX_WAVE: AtomicU32 = AtomicU32::new(0);
static HOST_IS_NVIDIA: AtomicBool = AtomicBool::new(false);
static HOST_SM62_16BIT: AtomicBool = AtomicBool::new(true);

/// Configures NVIDIA-specific shader fast paths (kept disabled on AMD/Intel GPUs).
pub fn set_host_nvidia(enabled: bool) {
    HOST_IS_NVIDIA.store(enabled, Ordering::Relaxed);
}

/// Records D3D12 `OPTIONS4::Native16BitShaderOpsSupported`.
/// When false, SM 6.2 native 16-bit bits (`0x40`, `0x200`) are masked off automatically.
pub fn set_host_native_16bit(supported: bool) {
    HOST_SM62_16BIT.store(supported, Ordering::Relaxed);
}

pub fn host_native_16bit() -> bool {
    HOST_SM62_16BIT.load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    static TEST_FLOAT_BITS_OVERRIDE: Cell<Option<u32>> = const { Cell::new(None) };
    pub(super) static TEST_HOST_WAVE32: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn set_test_host_float_bits(override_bits: Option<u32>) -> Option<u32> {
    TEST_FLOAT_BITS_OVERRIDE.replace(override_bits)
}

const HOST_FLOAT_NATIVE_16BIT_MASK: u32 = 0x40 | 0x200;
const HOST_FLOAT_ALL: u32 = 0x3FF;
/// Default NVIDIA capability mask (all mathematically sound Compiler 2.0 fast
/// paths enabled: `0x01|0x02|0x04|0x10|0x20|0x40|0x80|0x100|0x200`).
///
/// Bit `0x08` (dropping the `0 * x = 0` guard on unproven dynamic `legacy_mul`
/// operands) is intentionally OFF: RDNA2 hair, skin SSS, foliage/water, and
/// temporal shadow-denoiser shaders rely on `v_mul_legacy_f32(0.0, Inf/NaN) = 0.0`,
/// whereas IEEE `FMul(0.0, Inf) = NaN`. Provably-finite `legacy_mul` ops are
/// still simplified to plain `FMul` by `bitcode::pegasus_opt::elim_provably_finite_legacy_mul`.
/// RDNA2 `v_mad_f32`/`v_mac_f32` remains strictly unfused `Mul + Add`.
pub(crate) const HOST_FLOAT_DEFAULT: u32 = 0x3F7;

pub(crate) fn resolve_host_float_bits_with_caps(
    raw_bits: u32,
    is_nvidia: bool,
    native_16bit: bool,
) -> u32 {
    if !is_nvidia {
        return 0;
    }
    let mut active = raw_bits & HOST_FLOAT_ALL;
    if !native_16bit {
        active &= !HOST_FLOAT_NATIVE_16BIT_MASK;
    }
    active
}

fn parse_host_float_env(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    if trimmed == "0" || trimmed.eq_ignore_ascii_case("off") {
        Some(0u32)
    } else if trimmed == "1" || trimmed.eq_ignore_ascii_case("on") {
        Some(HOST_FLOAT_DEFAULT)
    } else if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u32::from_str_radix(hex, 16)
            .ok()
            .map(|v| v & HOST_FLOAT_ALL)
    } else {
        trimmed.parse::<u32>().ok().map(|v| v & HOST_FLOAT_ALL)
    }
}

/// Active bitmask of NVIDIA host float/compiler fast paths (`0` on non-NVIDIA).
/// Overridable via `PEGASUS_HOST_FLOAT=0|off|1|on|<bitmask>`.
#[inline]
pub fn host_float_bits() -> u32 {
    let cap16 = host_native_16bit();
    #[cfg(test)]
    if let Some(bits) = TEST_FLOAT_BITS_OVERRIDE.get() {
        let masked = bits & HOST_FLOAT_ALL;
        return if cap16 {
            masked
        } else {
            masked & !HOST_FLOAT_NATIVE_16BIT_MASK
        };
    }
    static ENV_BITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let requested = *ENV_BITS.get_or_init(|| {
        std::env::var("PEGASUS_HOST_FLOAT")
            .ok()
            .and_then(|s| parse_host_float_env(&s))
            .unwrap_or(HOST_FLOAT_DEFAULT)
    });
    resolve_host_float_bits_with_caps(requested, HOST_IS_NVIDIA.load(Ordering::Relaxed), cap16)
}

/// Records the host adapter's `WaveLaneCountMax` (`32` activates wave32 lowering paths).
pub fn set_host_max_wave(lanes: u32) {
    HOST_MAX_WAVE.store(lanes, Ordering::Relaxed);
}

thread_local! {
    static NEEDS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    static CONSOLE_BRANCHES: Cell<bool> = const { Cell::new(false) };
    static LOCAL_WAVES: Cell<bool> = const { Cell::new(false) };
    static IDLE_LDS_READS: Cell<bool> = const { Cell::new(false) };
    static UNWRITTEN_LDS: Cell<u32> = const { Cell::new(0) };
    static LOCAL_ANY: Cell<bool> = const { Cell::new(false) };
    static MADE: Cell<bool> = const { Cell::new(false) };
    static MEASURED: Cell<bool> = const { Cell::new(false) };
    static LANE_PAIRS: Cell<bool> = const { Cell::new(false) };
    static QUAD_MASK: Cell<bool> = const { Cell::new(false) };
}

/// Runs `body` enabling scalar-derived VGPR value propagation (`emit::made`)
/// to elide wave64-on-wave32 first-lane exchanges.
pub(super) fn with_made<R>(body: impl FnOnce() -> R) -> R {
    let _guard = CellBoolGuard::enter(&MADE, true);
    body()
}

/// Returns whether [`with_made`] is active on the current thread.
#[inline]
pub(super) fn made_lowering_active() -> bool {
    MADE.get()
}

/// Runs `body` with console-branch lowering semantics enabled for wave64-on-wave32.
pub(super) fn with_console_branches<R>(body: impl FnOnce() -> R) -> R {
    let _guard = CellBoolGuard::enter(&CONSOLE_BRANCHES, true);
    body()
}

/// Runs `body` treating each 32-lane host wave independently for all lane/mask ops.
pub(super) fn with_local_waves_any<R>(body: impl FnOnce() -> R) -> R {
    let _any_guard = CellBoolGuard::enter(&LOCAL_ANY, true);
    let _local_guard = CellBoolGuard::enter(&LOCAL_WAVES, true);
    body()
}

/// Runs `body` clamping inactive-lane LDS read addresses to dword 0 when `enabled`.
pub(super) fn with_idle_lds_reads<R>(enabled: bool, body: impl FnOnce() -> R) -> R {
    let _guard = CellBoolGuard::enter(&IDLE_LDS_READS, enabled);
    body()
}

/// Runs `body` zero-returning LDS reads at or beyond byte offset `limit_bytes`.
pub(super) fn with_unwritten_lds<R>(limit_bytes: Option<u32>, body: impl FnOnce() -> R) -> R {
    struct CellU32Guard(&'static std::thread::LocalKey<Cell<u32>>, u32);
    impl Drop for CellU32Guard {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }
    let _guard = CellU32Guard(
        &UNWRITTEN_LDS,
        UNWRITTEN_LDS.replace(limit_bytes.unwrap_or(0)),
    );
    body()
}

/// Runs `body` with host-wave-local allocation-idiom lowering enabled.
pub(super) fn with_local_waves<R>(body: impl FnOnce() -> R) -> R {
    let _guard = CellBoolGuard::enter(&LOCAL_WAVES, true);
    body()
}

/// Refusal message emitted when a descriptor load is read purely as raw numeric data.
pub(super) const ONLY_DATA: Why = "a descriptor read only as data";

/// Runs `body` allowing unreferenced 8-dword descriptors to be queried as 2D images
/// for dimension probes (`resinfo`).
pub(super) fn with_measured_descriptors<R>(body: impl FnOnce() -> R) -> R {
    let _guard = CellBoolGuard::enter(&MEASURED, true);
    body()
}

/// Runs `body` emitting the quad-mask pixel shader variant (`USER_QUAD_MASK` discard).
pub(super) fn with_quad_mask<R>(body: impl FnOnce() -> R) -> R {
    let _guard = CellBoolGuard::enter(&QUAD_MASK, true);
    body()
}

/// Runs `body` lowering wave64 compute shaders for paired-lane emulation (`2x32 -> 64`).
pub(super) fn with_lane_pairs<R>(body: impl FnOnce() -> R) -> R {
    let _guard = CellBoolGuard::enter(&LANE_PAIRS, true);
    body()
}

/// Checks if an image sampling mnemonic requires implicit quad derivatives.
fn implicit_derivatives(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "image_sample"
            | "image_sample_o"
            | "image_sample_cl"
            | "image_sample_b"
            | "image_sample_b_cl"
    )
}

/// Checks if a `ds_swizzle_b32` control offset stays strictly within each 4-lane quad.
fn quad_swizzle(ctrl: u32) -> bool {
    let is_quad_perm = (ctrl & 0x8000) != 0;
    let preserves_upper_bits =
        (ctrl & 0x1C) == 0x1C && (ctrl & 0x380) == 0 && ((ctrl >> 10) & 0x1F) < 4;
    is_quad_perm || preserves_upper_bits
}

/// Tallies console cross-lane reads by category: `[ps_quad_ops, cs_implicit_derivs, cs_w64_bpermute]`.
pub(super) fn lane_reads(program: &Program, stage: HwStage, wave64: bool) -> [usize; 3] {
    let mut counts = [0usize; 3];
    for blk in &program.blocks {
        for insn in &blk.insts {
            let op = insn.name();
            match (stage, &insn.fields) {
                (
                    HwStage::Ps,
                    Fields::Ds {
                        offset0, offset1, ..
                    },
                ) if op == "ds_swizzle_b32" => {
                    let ctrl = u32::from(*offset0) | (u32::from(*offset1) << 8);
                    if quad_swizzle(ctrl) {
                        counts[0] += 1;
                    }
                }
                (HwStage::Ps, Fields::Valu(valu)) => {
                    if matches!(valu.dpp, Some(Dpp::Row { ctrl: 0..=0xFF, .. })) {
                        counts[0] += 1;
                    }
                }
                (HwStage::Cs, _) if implicit_derivatives(op) => counts[1] += 1,
                (HwStage::Cs, _) if wave64 && op == "ds_bpermute_b32" => counts[2] += 1,
                _ => {}
            }
        }
    }
    counts
}

/// Returns whether translation currently targets a 32-lane max host wave size.
#[inline]
pub fn host_uses_wave32() -> bool {
    let paired = LANE_PAIRS.get();
    if paired {
        return false;
    }
    #[cfg(test)]
    if let Some(forced) = TEST_HOST_WAVE32.get() {
        return forced;
    }
    HOST_MAX_WAVE.load(Ordering::Relaxed) == 32
}

pub(super) fn reads_mask_as_data(st: &Structured, i: &Inst) -> bool {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let ops: Vec<&Operand> = match &i.fields {
        // A mask operation (its result a mask) is no data use.
        Fields::Sop { .. }
            if i.writes
                .iter()
                .any(|&(r, w)| matches!(r, Reg::S(_)) && is_mask(w)) =>
        {
            return false;
        }
        Fields::Sop { src, .. } => src.iter().collect(),
        Fields::Valu(v)
            if !matches!(i.name(), "v_cndmask_b32") && !i.name().contains("_co_ci_") =>
        {
            v.src.iter().collect()
        }
        _ => return false,
    };
    ops.into_iter().any(|op| match *op {
        Operand::Scalar { code, .. } if code != NULL => i.read(Reg::S(code)).is_some_and(is_mask),
        _ => false,
    })
}

/// The parameters packing 16-bit rows two per dword and where each lays
/// its elements out: (first row, [(dword, register, column, columns)]).
///
/// The console gives every 16-bit element whole dwords. A parameter leads
/// with the first element of its first row, then the first element of its
/// second row. An element that shares a register behind another one (the
/// signature packs a short element into the free columns of an earlier
/// register) is NOT in that row's halves: it follows in the first
/// parameter, in row order, that has whole dwords left.
/// The title's packed pedestrian shaders show both cases: TEXCOORD7 (register 1,
/// columns 2-3, behind the two columns of TEXCOORD0) is exported in dword 3
/// of parameter 0, after TEXCOORD1's two dwords; TEXCOORD6 (register 4,
/// column 3, behind the three columns of TEXCOORD4) in dword 3 of
/// parameter 3, after TEXCOORD5 and TEXCOORD7, while the high half of
/// TEXCOORD4's second dword stays zero.
type PackedLayout = Vec<(u8, Vec<(u8, u8, u8, u8)>)>;

fn packed_layout(elements: &[SigElement], packs: &[(u8, Option<u8>)]) -> PackedLayout {
    let of_row = |r: u8| {
        let mut of: Vec<&SigElement> = elements
            .iter()
            .filter(|e| e.row == Some(u32::from(r)))
            .collect();
        of.sort_by_key(|e| e.col);
        of
    };
    let mut packs = packs.to_vec();
    packs.sort_unstable();
    packs.dedup_by_key(|p| p.0);
    // Per parameter: its first row, the dwords used, the elements.
    let mut layout: Vec<(u8, u8, Vec<(u8, u8, u8, u8)>)> = Vec::new();
    let mut behind = Vec::new();
    for &(a, b) in &packs {
        let mut placed = Vec::new();
        let mut at = 0u8;
        if !of_row(a).is_empty() {
            for r in [Some(a), b].into_iter().flatten() {
                let of = of_row(r);
                let Some((lead, more)) = of.split_first() else {
                    continue;
                };
                placed.push((at, r, lead.col, lead.cols));
                at += lead.cols.div_ceil(2);
                behind.extend(more.iter().map(|e| (r, e.col, e.cols)));
            }
        }
        layout.push((a, at, placed));
    }
    behind.sort_unstable();
    for (r, col, cols) in behind {
        let need = cols.div_ceil(2);
        if let Some(p) = layout.iter_mut().find(|p| p.1 + need <= 4) {
            p.2.push((p.1, r, col, cols));
            p.1 += need;
        }
    }
    layout.into_iter().map(|(a, _, of)| (a, of)).collect()
}

/// Where half `h` (dword h / 2, the high half when odd) of the parameter
/// whose first 16-bit row is `a` comes from: a register and column of
/// `elements`, none for padding ([`packed_layout`]; `packs` lists every
/// parameter packing two 16-bit rows per dword).
fn packed_half(
    elements: &[SigElement],
    packs: &[(u8, Option<u8>)],
    a: u8,
    h: u8,
) -> Option<(u8, u8)> {
    let layout = packed_layout(elements, packs);
    let (_, of) = layout.iter().find(|p| p.0 == a)?;
    of.iter().find_map(|&(dword, row, col, cols)| {
        let k = h.checked_sub(2 * dword)?;
        (k < cols).then_some((row, col + k))
    })
}

/// The pixel inputs packing two 16-bit rows per dword, as (first row,
/// second row) ([`packed_layout`]).
fn input_packs(io: &StageIo, inputs: &[SigElement]) -> Vec<(u8, Option<u8>)> {
    let StageIo::Ps {
        inputs: entries, ..
    } = io
    else {
        return Vec::new();
    };
    let partners = half_input_partners(io, inputs);
    entries
        .iter()
        .filter(|i| i.fp16 && i.pack2)
        .map(|i| {
            let b = if i.row2 != i.row {
                Some(i.row2)
            } else {
                partners.get(&i.row).copied()
            };
            (i.row, b)
        })
        .collect()
}

/// Vertex or mesh outputs of 16-bit values (see [`Lower::half_outputs`]):
/// a packed row's partner is the next 16-bit row of the signature that no
/// output entry names, taken in row order.
fn half_outputs(io: &StageIo, outputs: &[SigElement]) -> HashMap<u8, (bool, Option<u8>)> {
    let entries = match io {
        StageIo::Vs { outputs, .. } => outputs,
        StageIo::Ms(ms) => &ms.outputs,
        _ => return HashMap::new(),
    };
    let per_vertex = || entries.iter().filter(|o| o.param & 0x80 == 0);
    let mut free: Vec<u8> = outputs
        .iter()
        .filter(|e| e.half && e.kind == 0)
        .filter_map(|e| u8::try_from(e.row?).ok())
        .filter(|&r| !per_vertex().any(|o| o.row == r))
        .collect();
    free.sort_unstable();
    free.dedup();
    let mut halves: Vec<_> = per_vertex().filter(|o| o.fp16).collect();
    halves.sort_by_key(|o| o.row);
    halves
        .into_iter()
        .map(|o| {
            let b = o
                .pack2
                .then(|| free.iter().position(|&r| r > o.row))
                .flatten();
            (o.row, (o.pack2, b.map(|i| free.remove(i))))
        })
        .collect()
}

/// Pixel inputs packing two 16-bit rows per dword whose second row the
/// metadata leaves out (`row2` = `row`): as for outputs
/// ([`half_outputs`]), the next 16-bit row of the signature that no input
/// entry names, taken in row order (rows the metadata does give are taken
/// first).
fn half_input_partners(io: &StageIo, inputs: &[SigElement]) -> HashMap<u8, u8> {
    let StageIo::Ps {
        inputs: entries, ..
    } = io
    else {
        return HashMap::new();
    };
    let packed = || entries.iter().filter(|i| i.fp16 && i.pack2);
    let mut free: Vec<u8> = inputs
        .iter()
        .filter(|e| e.half && e.kind == 0)
        .filter_map(|e| u8::try_from(e.row?).ok())
        .filter(|&r| !entries.iter().any(|i| i.row == r))
        .filter(|&r| !packed().any(|i| i.row2 != i.row && i.row2 == r))
        .collect();
    free.sort_unstable();
    free.dedup();
    let mut missing: Vec<_> = packed().filter(|i| i.row2 == i.row).collect();
    missing.sort_by_key(|i| i.row);
    let mut partners = HashMap::new();
    for i in missing {
        if let Some(k) = free.iter().position(|&r| r > i.row) {
            partners.insert(i.row, free.remove(k));
        }
    }
    partners
}

fn unsupported(offset: usize, what: Why) -> Stop {
    Stop::Fail(ShaderError::Unsupported { offset, what })
}

/// Returns true when the pixel shader enables early depth/stencil testing
/// (`DB_SHADER_CONTROL` bit 12) without exporting depth, stencil, or coverage.
fn uses_early_depth(stage_io: &StageIo, sig_outputs: &[SigElement]) -> bool {
    const FORCE_EARLY_Z_BIT: u32 = 1 << 12;
    const DEPTH_STENCIL_COV_EXPORTS: u32 = 0x107;
    let StageIo::Ps {
        db_shader_control, ..
    } = *stage_io
    else {
        return false;
    };
    let wants_early = (db_shader_control & FORCE_EARLY_Z_BIT) != 0;
    let no_hw_exports = (db_shader_control & DEPTH_STENCIL_COV_EXPORTS) == 0;
    let no_sig_exports = !sig_outputs
        .iter()
        .any(|sig| matches!(sig.kind, 14 | 17 | 18 | 19 | 20));
    wants_early && no_hw_exports && no_sig_exports
}

impl<'a> Lower<'a> {
    fn new(
        x: &'a Parts<'a>,
        invariant: &'a SharedAnalysis<'a>,
        bad: &'a HashMap<Value, Why>,
        group_ask: &'a BlockIdxSet,
        lockstep_loops: &'a BlockIdxSet,
        wavewise_ask: &'a BlockIdxSet,
    ) -> Lower<'a> {
        let p = x.p;
        let mut s = Shader::new(x.native.stage == HwStage::Ps);
        let hf = host_float_bits();
        s.m.opt_umin_bounds = hf != 0;
        if (hf & 0x20) != 0 {
            s.m.fp32_ftz = true;
        }
        if (hf & 0x80) != 0 {
            // `nsz | arcp` (`0x18`): enables single-cycle `MUFU.RCP` on `1.0 / x` and signed-zero
            // freedom without setting `nnan`/`ninf` (so `legacy_mul` and NaN guards stay sound).
            s.m.fast_math = 0x18;
        }
        s.inputs = x.inputs.clone();
        s.outputs = x.outputs.clone();
        let emit_quad_mask = s.pixel && QUAD_MASK.get();
        if emit_quad_mask && !s.inputs.iter().any(|sig| sig.kind == 3) {
            let next_row = s
                .inputs
                .iter()
                .filter_map(|sig| sig.row)
                .map(|r| r + 1)
                .max()
                .unwrap_or(0);
            let sv_pos = SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(next_row),
                col: 0,
                cols: 4,
                usage: 0,
                half: false,
            };
            s.inputs.push(sv_pos);
        }
        if !emit_quad_mask && uses_early_depth(&x.native.io, &x.outputs) {
            s.flags = s.flags | flags::EARLY_DEPTH;
        }
        let lowering_cfg = super::by_hash::current_lowering();
        s.ordered_views = lowering_cfg.ordered_views;
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        let mut console_lanes = false;
        let mut split_lds = false;
        let mut lds_meet_plan: LdsMeetPlan = None;
        let mut lds_elided = LdsDeferred::default();
        let mut exchange: Option<(u32, bool, Vec<bool>)> = None;
        let mut halves: Option<u32> = None;
        let mut alike_info: Option<super::alike::Alike> = None;
        let mut readlane_batch: BatchWindow = None;
        let mut stripped_lds_base: Option<u32> = None;
        if let StageIo::Cs(cs_io) = x.native.io {
            s.threads = Some(cs_io.threads);
            s.lds_dwords = cs_io.lds_bytes() / 4;
            if let Some(capped_dwords) = lowering_cfg.own_barriers {
                s.lds_dwords = s.lds_dwords.min(capped_dwords);
            }
            let use_own_barriers = lowering_cfg.own_barriers.is_some() && LOCAL_WAVES.get();
            console_lanes = insts().any(|i| {
                let mnem = i.name();
                implicit_derivatives(mnem)
                    || mnem.starts_with("ds_swizzle")
                    || mnem.contains("permute")
                    || mnem.starts_with("v_mbcnt")
                    || matches!(mnem, "v_readlane_b32" | "v_writelane_b32")
                    || matches!(&i.fields, Fields::Valu(v) if v.dpp.is_some())
                    || reads_mask_as_data(x.st, i)
            }) || lane_constant_masks(x.st)
                || !x.st.wide.is_empty();
            let mut wave = if x.native.wave64 { 64 } else { 32 };
            let group = cs_io.threads.iter().product::<u32>();
            let one_wave = group <= wave;
            // Wave32-capped hosts (e.g. NVIDIA) reject `WaveSize(64)`: run wave64 compute
            // shaders in wave32 either natively when cross-lane ops stay within 32-lane halves
            // or via LDS half-wave exchange + synthetic barriers when crossing halves.
            let need_wave32_split = wave == 64
                && host_uses_wave32()
                && (console_lanes || (one_wave && s.lds_dwords > 0));
            if need_wave32_split {
                let crosses = insts().any(|i| {
                    let n = i.name();
                    n.starts_with("v_mbcnt")
                        || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                        || n.starts_with("ds_permute")
                        || reads_mask_as_data(x.st, i)
                }) || lane_constant_masks(x.st)
                    || !x.st.wide.is_empty();
                if !crosses && (s.lds_dwords == 0 || group <= 32) {
                    wave = 32;
                } else {
                    let is_lds_mem = |i: &Inst| {
                        matches!(i.fields, Fields::Ds { .. })
                            && !(i.name().starts_with("ds_swizzle") || i.name().contains("permute"))
                    };
                    if lowering_cfg.alike {
                        alike_info = super::alike::find(p, x.st, &x.res.waterfall.reads);
                    }
                    let converged_opt = match &alike_info {
                        Some(info) => Some(info.all.clone()),
                        None => invariant.converged_blocks(x.st).map(|slice| slice.to_vec()),
                    };
                    if let Some(converged) = converged_opt {
                        let all_lds_inside = |mask: &[bool]| -> bool {
                            for (blk_idx, block_ref) in p.blocks.iter().enumerate() {
                                let in_mask = mask.get(blk_idx).copied().unwrap_or(false);
                                if !in_mask && block_ref.insts.iter().any(is_lds_mem) {
                                    return false;
                                }
                            }
                            true
                        };
                        let has_split_lds = s.lds_dwords > 0 && group > 32;
                        let mut lds_safe = !has_split_lds || all_lds_inside(&converged);
                        // Exclude per-lane loop exit tests from per-instruction barriers so waves
                        // taking different trip counts never deadlock on mismatched barriers.
                        let loop_test_mask = own_loop_tests(x.st).unwrap_or_default();
                        let once_mask: Vec<bool> = converged
                            .iter()
                            .enumerate()
                            .map(|(idx, &flag)| {
                                flag && !loop_test_mask.get(idx).copied().unwrap_or(false)
                            })
                            .collect();
                        if has_split_lds && !use_own_barriers && !all_lds_inside(&once_mask) {
                            let lane_v = half_lane(p, x.native);
                            if let Some(plan) = plan_lds_meetings(p, x.st, &once_mask, lane_v) {
                                lds_meet_plan = Some((once_mask, plan));
                                lds_safe = true;
                            } else if !lds_safe
                                && let Some(plan) = plan_lds_meetings(p, x.st, &converged, lane_v)
                            {
                                lds_meet_plan = Some((converged.clone(), plan));
                                lds_safe = true;
                            }
                        }
                        if !lds_safe && !use_own_barriers {
                            for (b, blk) in p.blocks.iter().enumerate() {
                                if !converged.get(b).copied().unwrap_or(false)
                                    && blk.insts.iter().any(is_lds_mem)
                                {
                                    need(b);
                                }
                            }
                        }
                        if lds_safe || use_own_barriers {
                            wave = 32;
                            let lds_split_now = has_split_lds && !use_own_barriers;
                            split_lds = lds_split_now;
                            if lds_split_now {
                                let (active_mask, active_plan) = match &lds_meet_plan {
                                    Some((m, pl)) => (m.as_slice(), Some(pl.as_slice())),
                                    None => (converged.as_slice(), None),
                                };
                                lds_elided = lds_left_out(p, x.st, active_mask, active_plan);
                            }
                            if crosses {
                                exchange = Some((s.lds_dwords, group <= 32, converged));
                                if !use_own_barriers {
                                    s.lds_dwords += 2 * group.div_ceil(64);
                                }
                                if lowering_cfg.batch && group > 32 {
                                    let mut max_reads = 0usize;
                                    for blk_ref in &p.blocks {
                                        let blk_cnt = blk_ref
                                            .insts
                                            .iter()
                                            .filter(|insn| insn.name() == "v_readlane_b32")
                                            .count();
                                        max_reads = max_reads.max(blk_cnt);
                                    }
                                    if max_reads > 1 {
                                        let slots = max_reads as u32;
                                        readlane_batch = Some((s.lds_dwords, slots));
                                        s.lds_dwords += slots * group.div_ceil(64);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if wave == 32 && x.native.wave64 {
                halves = Some(s.lds_dwords);
                s.lds_dwords += 1;
            }
            if group > 32 && !invariant.left.is_empty() {
                stripped_lds_base = Some(s.lds_dwords);
                s.lds_dwords = s.lds_dwords.saturating_add(group.div_ceil(32));
            }
            if console_lanes || one_wave && s.lds_dwords > 0 {
                s.wave_size = Some(wave);
            }
        }
        let mut no_barrier = HashSet::new();
        let mut dyn_mesh = None;
        if let StageIo::Ms(ms) = &x.native.io {
            s.prims = x.prims.clone();
            s.threads = Some([ms.threads, 1, 1]);
            s.lds_dwords = ms.lds_bytes.div_ceil(4);
            s.mesh = Some(super::shader::Mesh {
                max_vertices: ms.max_vertices,
                max_primitives: ms.max_primitives,
                topology: ms.topology,
            });
            // Barriers order the lanes' LDS accesses; the console's
            // allocation request needs them too, but the host does not. One
            // lane sends that request, and what it dominates (the path for
            // counts out of range) runs in that lane alone, so its barrier
            // would hang the host.
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut index = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                index[b] = n;
            }
            let idom = crate::ir::idoms(&p.blocks, &order, &index);
            let alloc: Vec<usize> = (0..p.blocks.len())
                .filter(|&b| {
                    p.blocks[b].insts.iter().any(|i| {
                        i.name() == "s_sendmsg"
                            && matches!(i.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
                    })
                })
                .collect();
            for &b in &order {
                let mut d = b;
                let dominated = loop {
                    if alloc.contains(&d) {
                        break true;
                    }
                    if idom[d] == d || idom[d] == usize::MAX {
                        break false;
                    }
                    d = idom[d];
                };
                if ms.lds_bytes == 0 || dominated {
                    no_barrier.insert(b);
                }
            }
            if super::ms_dynamic_counts()
                && let Some(all_lanes) = invariant
                    .whole_blocks
                    .get_or_init(|| all_lane_blocks(x.st))
                    .as_deref()
            {
                dyn_mesh = mesh_dynamic::analyze(
                    p,
                    x.io,
                    &invariant.params,
                    &invariant.exports,
                    &bad,
                    all_lanes,
                    ms,
                );
            }
        }
        let is_local_mode = LOCAL_WAVES.get();
        let own_bits_info = match &exchange {
            Some((_, false, _)) if !is_local_mode => super::own_bits::find(p, x.st),
            _ => super::own_bits::OwnBits::default(),
        };
        let scalar_made_info = match &exchange {
            Some((_, false, conv)) if CONSOLE_BRANCHES.get() && !is_local_mode => {
                let mut tainted_vals = x.res.waterfall.reads.clone();
                tainted_vals.extend(own_bits_info.totals.iter().copied());
                tainted_vals.extend(own_bits_info.alike.iter().copied());
                scalar_made(p, x.st, conv, &tainted_vals)
            }
            _ => ScalarMade::default(),
        };
        let free_scalar_info = match &exchange {
            Some((_, false, conv)) if !is_local_mode && MADE.get() => {
                super::made::find(p, x.st, conv)
            }
            _ => super::made::Made::default(),
        };
        let has_upper_half = exchange.as_ref().is_some_and(|ex| !ex.1);
        let blk_len = p.blocks.len();
        let reordered_dag = ReorderedDag::new(&x.st.bools);
        let active_hash_rules = super::by_hash::current();
        let promote_plan = if QUAD_MASK.get() {
            super::promote::PromotionPlan::default()
        } else {
            super::promote::analyze_promotions(
                x,
                &invariant.scalar,
                &HashSet::new(),
                &invariant.readers,
                s.ordered_views,
            )
        };
        Self {
            s,
            x,
            bad,
            lane_fail: HashMap::new(),
            vals: HashMap::new(),
            floats: HashMap::new(),
            block: vec![None; blk_len],
            cur: 0,
            bools: HashMap::new(),
            reordered: reordered_dag,
            lane_bits: HashMap::new(),
            phi_at: &invariant.phi_at,
            readers: &invariant.readers,
            mask_phis: HashMap::new(),
            pending_masks: Vec::new(),
            data_phis: Vec::new(),
            read_phis: HashSet::new(),
            stale: HashSet::new(),
            params: &invariant.params,
            user_data: None,
            user_reads: BTreeMap::new(),
            half_views: BTreeSet::new(),
            half_accesses: 0u32,
            constant_reads: BTreeMap::default(),
            slot_entries: BTreeSet::new(),
            halves_only: BTreeSet::new(),
            samplers: Vec::new(),
            descriptors: &invariant.descriptors,
            scalar: &invariant.scalar,
            exports: &invariant.exports,
            interps: &invariant.interps,
            handles: HashMap::new(),
            strides: HashMap::new(),
            shifts: HashMap::default(),
            constants: HashMap::default(),
            edges: HashMap::new(),
            exported: vec![false; blk_len],
            rpo: vec![usize::MAX; blk_len],
            tail: vec![None; blk_len],
            writes_uavs: invariant.writes_uavs,
            src0: None,
            console_lanes,
            split_lds,
            lds_meet: lds_meet_plan,
            lds_left: lds_elided,
            lds_counts: [0u32, 0u32],
            local: exchange.is_some() && is_local_mode,
            local_ok: false,
            local_any: LOCAL_ANY.get(),
            uniform: match &exchange {
                Some((_, false, conv)) if !is_local_mode => lane_uniform(p, x.st, conv),
                _ => HashSet::new(),
            },
            whole_blocks: &invariant.whole_blocks,
            need_split_join_retry: Cell::new(false),
            alike: if has_upper_half && !is_local_mode {
                alike_info
            } else {
                None
            },
            batch_slots: if is_local_mode { None } else { readlane_batch },
            lane_batch: HashMap::default(),
            own_bits: own_bits_info,
            exchange,
            clane: None,
            pair: None,
            halves,
            wave_base: None,
            flat: None,
            no_barrier,
            dyn_mesh,
            dyn_mesh_counts: None,
            dyn_mesh_emitted: false,
            half_outputs: &invariant.half_outputs,
            mask_data: match x.native.stage {
                HwStage::Cs => MaskData::Console,
                HwStage::Ps | HwStage::Vs => MaskData::Host,
                _ => MaskData::None,
            },
            mask_ok: false,
            ballots: HashMap::new(),
            balloting: HashSet::new(),
            def_block: &invariant.def_block,
            cur_ir: 0,
            cur_site: (0usize, 0usize),
            made_of: scalar_made_info,
            made: HashMap::default(),
            made_phis: Vec::default(),
            bypass_exec_guard: false,
            cur_inst: 0usize,
            scalars: free_scalar_info,
            free: HashMap::default(),
            broadcast_free_active: false,
            free_phis: Vec::default(),
            free_bits: HashSet::default(),
            sections: HashMap::new(),
            section_out: HashSet::new(),
            code_table: None,
            counters: HashMap::new(),
            abort: None,
            hash_rules: active_hash_rules,
            meets: Vec::default(),
            every: &invariant.every,
            quad_live: HashMap::default(),
            quad_live_on: HashSet::default(),
            quad_converged: None,
            quad_lane_id: None,
            cs_quad_converged: None,
            left: &invariant.left,
            inner: vec![None; blk_len],
            ways: Vec::default(),
            gone: HashMap::default(),
            ask: group_ask,
            together: lockstep_loops,
            wavewise: wavewise_ask,
            gone_slot: stripped_lds_base,
            strip_wave_slot: None,
            load_span: None,
            live_guards: HashMap::default(),
            fp16_modes: &invariant.fp16_modes,
            mode16: Some(0u8),
            ray_queries: HashMap::default(),
            promote_plan,
            promoted_emitted: HashMap::default(),
            writes_resource_heap: false,
        }
    }

    /// The dword of the program's code at byte `byte` (a constant table
    /// the compiler appends to the code), as an internal constant array.
    // shortcut: an index outside the table reads its last dword (the
    // console would read whatever memory follows the code).
    fn code_dword(&mut self, byte: V) -> Result<V, Why> {
        let (g, base, len) = match self.code_table {
            Some(t) => t,
            None => {
                let first = self
                    .x
                    .res
                    .scalar
                    .iter()
                    .map(|s| s.1)
                    .chain(self.x.res.descriptors.iter().flat_map(|d| {
                        d.source.leaves().into_iter().filter_map(|l| match l {
                            Source::Built { address, .. } => Some(*address),
                            _ => None,
                        })
                    }))
                    .filter(|a| a.param == CODE)
                    .map(|a| a.offset & !3)
                    .min()
                    .ok_or("a code table")?;
                // Trim instruction bytes that precede the appended constant pool so local
                // per-thread array storage stays compact when `s_getpc_b64` points earlier.
                let last_inst_end = self
                    .x
                    .p
                    .blocks
                    .iter()
                    .flat_map(|blk| &blk.insts)
                    .map(|insn| insn.machine.offset + insn.machine.words.len() * 4)
                    .max()
                    .unwrap_or(0);
                let first = if last_inst_end < self.x.native.code.len() {
                    first.max((last_inst_end as u32) & !3)
                } else {
                    first
                };
                let code = &self.x.native.code;
                let words: Vec<u32> = code
                    .get(first as usize..)
                    .ok_or("a code table past the code")?
                    .chunks(4)
                    .map(|c| {
                        let mut w = [0u8; 4];
                        w[..c.len()].copy_from_slice(c);
                        u32::from_le_bytes(w)
                    })
                    .collect();
                if words.is_empty() {
                    return Err("a code table past the code");
                }
                let elems: Vec<V> = words.iter().map(|&w| self.s.m.i32(w)).collect();
                let arr = self.s.m.array(words.len() as u32, self.s.t.i32);
                let init = self.s.m.aggregate(arr, &elems);
                let g = self.s.m.constant_global("code", init);
                let t = (g, first, words.len() as u32);
                self.code_table = Some(t);
                t
            }
        };
        let c = self.cur;
        let k = self.s.m.i32(base);
        let rel = self.s.m.bin(c, Bin::Sub, byte, k);
        let two = self.s.m.i32(2);
        let index = self.s.m.bin(c, Bin::LShr, rel, two);
        let last = self.s.m.i32(len - 1);
        let over = self.s.m.cmp(c, pred::IUGT, index, last);
        let index = self.s.m.select(c, over, last, index);
        let at = self.s.m.element(c, g, index);
        Ok(self.s.m.load(c, at))
    }

    /// A global memory load (`global_load_*`): from the program's constant
    /// table, or from a root SRV at the address the title sets.
    fn flat(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Flat { dst, .. } = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        if self.scalar.get(&(b, i)).is_some_and(|a| a.param == MEMORY) {
            return self.memory_flat(inst, b, i);
        }
        let rest = name
            .strip_prefix("global_load_")
            .ok_or("a global memory write")?;
        let (n, sub) = match rest {
            "dword" => (1, None),
            "dwordx2" => (2, None),
            "dwordx3" => (3, None),
            "dwordx4" => (4, None),
            "ubyte" => (1, Some((8, false))),
            "sbyte" => (1, Some((8, true))),
            "ushort" => (1, Some((16, false))),
            "sshort" => (1, Some((16, true))),
            _ => return Err(name),
        };
        let a = *self
            .scalar
            .get(&(b, i))
            .ok_or("an untracked global address")?;
        let guard = self.guard(b, i)?;
        let Some(Operand::Vector { reg, .. }) = *dst else {
            return Err("a global load result");
        };
        let c = self.cur;
        let mut off = self.s.m.i32(a.offset);
        if let Some(d) = a.dynamic {
            let d = self.i32_of(d)?;
            off = self.s.m.bin(c, Bin::Add, off, d);
        }
        let h = if a.param == CODE {
            None
        } else {
            let src = Source::Built {
                address: a,
                bits: 0,
                words: [0, 0],
            };
            if let Some(bias) = self.root_bias(a.param) {
                off = self.s.m.bin(c, Bin::Add, off, bias);
            }
            Some(self.handle((b, i), &src, false, (11, 0))?)
        };
        let dword = |l: &mut Self, byte: V| -> Result<V, Why> {
            match h {
                None => l.code_dword(byte),
                Some(h) => {
                    let c = l.cur;
                    let (u, mask, al) = (l.s.m.undef(l.s.t.i32), l.s.m.i8(1), l.s.m.i32(4));
                    let r = l.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        l.s.t.res_ret,
                        139,
                        &[h, byte, u, mask, al],
                    );
                    let x = l.s.m.extract(c, r, 0);
                    Ok(l.as_int(x))
                }
            }
        };
        if sub.is_none()
            && n > 1
            && host_float_bits() != 0
            && let Some(handle) = h
        {
            let vals = super::pegasus_lower::emit_raw_load_dwords(&mut self.s, c, handle, off, n);
            for (k, x) in vals.into_iter().enumerate() {
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        for k in 0..n {
            let x = match sub {
                None => {
                    let four = self.s.m.i32(4 * k);
                    let at = self.s.m.bin(c, Bin::Add, off, four);
                    dword(self, at)?
                }
                Some((width, signed)) => {
                    // shortcut: the field is taken not to cross a dword.
                    let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
                    let at = self.s.m.bin(c, Bin::And, off, not3);
                    let w = dword(self, at)?;
                    let byte = self.s.m.bin(c, Bin::And, off, three);
                    let sh = self.s.m.bin(c, Bin::Shl, byte, three);
                    let x = self.s.m.bin(c, Bin::LShr, w, sh);
                    let left = self.s.m.i32(32 - width);
                    let x = self.s.m.bin(c, Bin::Shl, x, left);
                    self.s
                        .m
                        .bin(c, if signed { Bin::AShr } else { Bin::LShr }, x, left)
                }
            };
            self.write(inst, Reg::V(reg + k as u8), x, guard);
        }
        Ok(())
    }

    /// Finds the whole-wave sections and the values they leave.
    fn find_sections(&mut self) {
        let p = self.x.p;
        let mut inside: HashMap<Value, (usize, usize, usize)> = HashMap::new();
        for b in 0..p.blocks.len() {
            let found = super::wave::sections(p, b);
            for (&start, sec) in &found {
                for i in start + 1..sec.end {
                    for &(_, w) in &p.blocks[b].insts[i].writes {
                        inside.insert(w, (b, start, sec.end));
                    }
                }
            }
            if !found.is_empty() {
                self.sections.insert(b, found);
            }
        }
        if inside.is_empty() {
            return;
        }
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                self.section_out
                    .extend(phi.args.iter().filter(|a| inside.contains_key(a)));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, r) in &inst.reads {
                    if let Some(&(sb, start, end)) = inside.get(&r)
                        && !(sb == b && i > start && i < end)
                    {
                        self.section_out.insert(r);
                    }
                }
            }
        }
    }

    /// An instruction inside a whole-wave section: the values that leave
    /// the section are made from what the simulation found them to be.
    fn section_inst(&mut self, b: usize, i: usize, start: usize) {
        const UNKNOWN: Why = "a whole-wave section step the simulation does not follow";
        let inst = &self.x.p.blocks[b].insts[i];
        for &(_, w) in &inst.writes {
            let val = if self.section_out.contains(&w) {
                let shape = self.sections[&b][&start].shapes.get(&w).copied();
                let own = self.own_bits.totals.contains(&w);
                match shape.ok_or(UNKNOWN).and_then(|sh| self.shape(sh, own)) {
                    Ok(x) => Val::I32(x),
                    Err(why) => Val::Missing(why),
                }
            } else {
                Val::Missing(UNKNOWN)
            };
            self.vals.insert(w, val);
        }
    }

    /// A value a whole-wave section leaves, as DXIL wave operations over the
    /// host's active lanes: the console's result with console lanes; on
    /// another wave size, what the HLSL wave operation the console compiler
    /// expanded gives on that wave.
    ///
    /// `own`: a wave OR that only steers a loop over each lane's own bits
    /// ([`super::own_bits`]); where two host waves cannot exchange their halves' ORs it is
    /// this host wave's.
    fn shape(&mut self, shape: super::wave::Shape, own: bool) -> Result<V, Why> {
        use super::wave::{Op, Shape};
        let (op, src, mask, ident, prefix) = match shape {
            Shape::K(k) => return Ok(self.s.m.i32(k)),
            Shape::Value(v) => return self.i32_of(v),
            Shape::Active(op, src, mask, ident) => (op, src, mask, ident, None),
            Shape::ActiveF64(lo_v, hi_v, mask_v, take_hi) => {
                return self.reduce_f64_wave_sum(lo_v, hi_v, mask_v, take_hi);
            }
            Shape::Masked(src, mask, ident) => {
                let c = self.cur;
                let &m = self
                    .x
                    .st
                    .masks
                    .get(&mask)
                    .ok_or("a wave reduction's untracked mask")?;
                let on = self.boolean(m, c)?;
                let x = self.i32_of(src)?;
                let id = self.s.m.i32(ident);
                return Ok(self.s.m.select(c, on, x, id));
            }
            Shape::Prefix(op, src, mask, ident, inclusive) => {
                (op, src, mask, ident, Some(inclusive))
            }
        };
        // Mesh: no host wave size can be declared, so a reduction is over this host wave
        // only. A minimum or maximum is taken that way: the compiler's "next distinct
        // value" loop (the wave's minimum, then the lanes that hold it) serves every
        // lane however the lanes are divided into waves. A sum, a bit reduction or a
        // prefix would be of part of a console wave: still refused.
        if self.mask_data == MaskData::None
            && (prefix.is_some()
                || !matches!(
                    op,
                    Op::MinU | Op::MaxU | Op::MinI | Op::MaxI | Op::MinF | Op::MaxF
                ))
        {
            return Err("a wave reduction in a mesh shader");
        }
        let c = self.cur;
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let on = self.boolean(m, c)?;
        let x = self.i32_of(src)?;
        let id = self.s.m.i32(ident);
        let x = self.s.m.select(c, on, x, id);
        self.s.flags |= flags::WAVE_OPS;
        if op == Op::AddH {
            return match prefix {
                Some(_) => Err("a wave prefix of an operation other than a sum"),
                None => self.half_sum(x),
            };
        }
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let arg = if float { self.as_float(x) } else { x };
        let ty = if float { f32t } else { i32t };
        let sfx = if float { "f32" } else { "i32" };
        let reduced = match (op, prefix) {
            (Op::AddU | Op::AddF, Some(inclusive)) => {
                let (k0, k1) = (self.s.m.i8(0), self.s.m.i8(1));
                let r = self.s.op(
                    c,
                    &format!("wavePrefixOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    121,
                    &[arg, k0, k1],
                );
                if inclusive {
                    self.s.m.bin(c, Bin::Add, r, arg)
                } else {
                    r
                }
            }
            (_, Some(_)) => return Err("a wave prefix of an operation other than a sum"),
            (Op::Or | Op::And | Op::Xor, None) => {
                let k = self.s.m.i8(match op {
                    Op::And => 0,
                    Op::Or => 1,
                    _ => 2,
                });
                self.s
                    .op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[arg, k])
            }
            (_, None) => {
                let (code, unsigned) = match op {
                    Op::AddU => (0, 1),
                    Op::AddF => (0, 0),
                    Op::MinU => (2, 1),
                    Op::MaxU => (3, 1),
                    Op::MinI | Op::MinF => (2, 0),
                    _ => (3, 0),
                };
                let (k, u) = (self.s.m.i8(code), self.s.m.i8(unsigned));
                self.s.op(
                    c,
                    &format!("waveActiveOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    119,
                    &[arg, k, u],
                )
            }
        };
        // two host waves of 32 hold the console's 64 lanes: their results combine
        let r = if self.local || self.exchange.as_ref().is_some_and(|e| e.1) {
            reduced
        } else if own && prefix.is_none() && op == Op::Or && !self.all_lanes(self.cur_ir) {
            reduced
        } else if self.exchange.is_some() {
            if !self.all_lanes(self.cur_ir) {
                need(self.cur_ir);
                return Err("a wave reduction where not every lane runs");
            }
            let bits = |l: &mut Self, v: V| if float { l.as_int(v) } else { v };
            let back = |l: &mut Self, v: V| if float { l.as_float(v) } else { v };
            match prefix {
                Some(_) => {
                    // the upper half adds the lower half's total to its prefix
                    let (k0, ku) = (self.s.m.i8(0), self.s.m.i8(u8::from(!float)));
                    let total = self.s.op(
                        c,
                        &format!("waveActiveOp.{sfx}"),
                        Attr::NoUnwind,
                        ty,
                        119,
                        &[arg, k0, ku],
                    );
                    let tb = bits(self, total);
                    let c = self.cur;
                    let (lo, _) = self.exchange_halves(c, tb);
                    let lo = back(self, lo);
                    let cl = self.console_lane();
                    let k32 = self.s.m.i32(32);
                    let upper = self.s.m.cmp(c, pred::IUGE, cl, k32);
                    let zero = if float {
                        self.s.m.f32(0)
                    } else {
                        self.s.m.i32(0)
                    };
                    let add = self.s.m.select(c, upper, lo, zero);
                    self.s.m.bin(c, Bin::Add, reduced, add)
                }
                None => {
                    let rb = bits(self, reduced);
                    let c = self.cur;
                    let (lo, hi) = self.exchange_halves(c, rb);
                    let (lo, hi) = (back(self, lo), back(self, hi));
                    match op {
                        Op::AddU | Op::AddF => self.s.m.bin(c, Bin::Add, lo, hi),
                        Op::Or => self.s.m.bin(c, Bin::Or, lo, hi),
                        Op::And => self.s.m.bin(c, Bin::And, lo, hi),
                        Op::Xor => self.s.m.bin(c, Bin::Xor, lo, hi),
                        _ => {
                            // FMax 35, FMin 36, IMax 37, IMin 38, UMax 39, UMin 40
                            let code = match op {
                                Op::MaxF => 35,
                                Op::MinF => 36,
                                Op::MinU => 40,
                                Op::MaxU => 39,
                                Op::MinI => 38,
                                _ => 37,
                            };
                            self.s.op(
                                c,
                                &format!("binary.{sfx}"),
                                Attr::ReadNone,
                                ty,
                                code,
                                &[lo, hi],
                            )
                        }
                    }
                }
            }
        } else {
            reduced
        };
        Ok(if float { self.as_int(r) } else { r })
    }

    /// Lowers a double-precision wave-active sum (`WaveActiveSum<double>`) with
    /// optional half-wave LDS reduction, returning the low or high 32-bit word.
    fn reduce_f64_wave_sum(
        &mut self,
        lo_ir: Value,
        hi_ir: Value,
        mask_ir: Value,
        want_high: bool,
    ) -> Result<V, Why> {
        if self.mask_data == MaskData::None {
            return Err("a wave reduction in a mesh shader");
        }
        let blk = self.cur;
        let &mask_bool = self
            .x
            .st
            .masks
            .get(&mask_ir)
            .ok_or("a wave reduction's untracked mask")?;
        let active = self.boolean(mask_bool, blk)?;
        let zero = self.s.m.i32(0);
        let lo_val = self.i32_of(lo_ir)?;
        let hi_val = self.i32_of(hi_ir)?;
        let lane_lo = self.s.m.select(blk, active, lo_val, zero);
        let lane_hi = self.s.m.select(blk, active, hi_val, zero);

        self.s.flags |= flags::WAVE_OPS;
        self.s.flags |= flags::DOUBLES;
        let ty_f64 = self.s.m.double();
        let ty_i32 = self.s.t.i32;
        let ty_split = self
            .s
            .m
            .named_struct("dx.types.splitdouble", vec![ty_i32, ty_i32]);

        let packed = self.s.op(
            blk,
            "makeDouble.f64",
            Attr::ReadNone,
            ty_f64,
            101,
            &[lane_lo, lane_hi],
        );
        let op_add = self.s.m.i8(0);
        let signed_flag = self.s.m.i8(0);
        let wave_sum = self.s.op(
            blk,
            "waveActiveOp.f64",
            Attr::NoUnwind,
            ty_f64,
            119,
            &[packed, op_add, signed_flag],
        );
        let parts = self.s.op(
            blk,
            "splitDouble.f64",
            Attr::ReadNone,
            ty_split,
            102,
            &[wave_sum],
        );
        let mut out_lo = self.s.m.extract(blk, parts, 0);
        let mut out_hi = self.s.m.extract(blk, parts, 1);

        if let Some(_) = self.exchange {
            if !self.all_lanes(self.cur_ir) {
                need(self.cur_ir);
                return Err("a wave reduction where not every lane runs");
            }
            let (lo_a, lo_b) = self.exchange_halves(self.cur, out_lo);
            let (hi_a, hi_b) = self.exchange_halves(self.cur, out_hi);
            let cur_blk = self.cur;
            let half_a = self.s.op(
                cur_blk,
                "makeDouble.f64",
                Attr::ReadNone,
                ty_f64,
                101,
                &[lo_a, hi_a],
            );
            let half_b = self.s.op(
                cur_blk,
                "makeDouble.f64",
                Attr::ReadNone,
                ty_f64,
                101,
                &[lo_b, hi_b],
            );
            let merged = self.s.m.bin(cur_blk, Bin::Add, half_a, half_b);
            let merged_parts = self.s.op(
                cur_blk,
                "splitDouble.f64",
                Attr::ReadNone,
                ty_split,
                102,
                &[merged],
            );
            out_lo = self.s.m.extract(cur_blk, merged_parts, 0);
            out_hi = self.s.m.extract(cur_blk, merged_parts, 1);
        }
        Ok(if want_high { out_hi } else { out_lo })
    }

    /// Adds two low-16-bit half floats in f32 and narrows using the active FP16 round mode.
    fn add_halves(&mut self, a: V, b: V) -> V {
        let c = self.cur;
        let f32t = self.s.t.f32;
        let low = self.s.m.i32(0xFFFF);
        let wide = |l: &mut Self, x: V| {
            let h = l.s.m.bin(c, Bin::And, x, low);
            l.s.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h])
        };
        let (fa, fb) = (wide(self, a), wide(self, b));
        let sum_f32 = self.s.m.bin(c, Bin::Add, fa, fb);
        self.f16_narrow(sum_f32)
    }

    /// `WaveActiveSum` of 16-bit floats (`x`: each lane's term in its low half, +0 in the
    /// lanes outside the mask), bit for bit as the console adds it: every addition rounds to
    /// 16 bits, so the order counts, and the compiler's is the balanced tree over the lanes
    /// in their order (lanes 2k and 2k+1, then pairs, ... then the wave's two halves;
    /// [`super::wave::buddies`]). Each lane adds its partner's partial sum, read from the
    /// lane whose number differs in one bit, step by step; two host waves of 32 then exchange
    /// their halves' sums for the last addition. The high half of the result is lane 0's,
    /// which no `v_add_f16` writes.
    /// That needs every lane of a full wave there to be read: refused where not every lane
    /// runs, in a thread group that does not fill its waves, and for each half-wave on its
    /// own (half a sum is no sum).
    fn half_sum(&mut self, x: V) -> Result<V, Why> {
        const WHERE: Why = "a wave sum of 16-bit floats where not every lane runs";
        let threads = self
            .s
            .threads
            .ok_or("a wave sum of 16-bit floats outside compute")?;
        if threads.iter().product::<u32>() % 64 != 0 {
            return Err("a wave sum of 16-bit floats in a wave that is not full");
        }
        if self.local {
            return Err("a wave sum of 16-bit floats in a half-wave");
        }
        // two host waves of 32 that exchange, or one host wave of 64 lanes
        let halves = match (&self.exchange, self.s.wave_size) {
            (Some((_, false, _)), _) => true,
            (None, Some(64)) if self.x.p.wave64 => false,
            _ => return Err("a wave sum of 16-bit floats on these waves"),
        };
        let every = if halves {
            self.all_lanes(self.cur_ir)
        } else {
            all_lane_blocks(self.x.st)
                .is_some_and(|conv| conv.get(self.cur_ir).copied().unwrap_or(false))
        };
        if !every {
            if halves {
                need(self.cur_ir);
            }
            return Err(WHERE);
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        let lane = self
            .s
            .op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let mut sum = x;
        let butterfly_steps = if halves { 5u32 } else { 6u32 };
        for step in 0..butterfly_steps {
            let bit = self.s.m.i32(1 << step);
            let partner = self.s.m.bin(c, Bin::Xor, lane, bit);
            let theirs = self.read_lane(sum, partner);
            sum = self.add_halves(sum, theirs);
        }
        let (high, low, zero) = (
            self.s.m.i32(0xFFFF_0000),
            self.s.m.i32(0xFFFF),
            self.s.m.i32(0),
        );
        let first = self.read_lane(x, zero);
        let first = self.s.m.bin(c, Bin::And, first, high);
        let sum = self.s.m.bin(c, Bin::And, sum, low);
        let partial_packed = self.s.m.bin(c, Bin::Or, first, sum);
        if !halves {
            return Ok(partial_packed);
        }
        let (lo, hi) = self.exchange_halves(c, partial_packed);
        let c = self.cur;
        let total = self.add_halves(lo, hi);
        let total = self.s.m.bin(c, Bin::And, total, low);
        let first = self.s.m.bin(c, Bin::And, lo, high);
        let combined = self.s.m.bin(c, Bin::Or, first, total);
        Ok(combined)
    }

    fn run(mut self) -> Result<Lowered, Stop> {
        #[cfg(test)]
        super::shader::HEAP_HANDLES.with(|handles| handles.borrow_mut().clear());
        let p = self.x.p;
        let detected_halves = self.places_read_as_halves();
        self.halves_only = detected_halves;
        let order = crate::ir::reverse_postorder(&p.blocks);
        for (n, &b) in order.iter().enumerate() {
            self.rpo[b] = n;
        }
        for (n, &b) in order.iter().enumerate() {
            self.block[b] = Some(if n == 0 {
                self.s.entry
            } else {
                self.s.m.new_block()
            });
        }
        // Attach safety iteration counters to loop headers unless statically bounded.
        let mut counted_loops = None;
        for &b in &order {
            let is_backedge = |pred_blk: usize| {
                self.block[pred_blk].is_some() && self.rpo[b] <= self.rpo[pred_blk]
            };
            let needs_limit = p.blocks[b].preds.iter().any(|&q| is_backedge(q))
                && counted_loops
                    .get_or_insert_with(|| super::counted::Counted::new(p))
                    .passes(b, is_backedge)
                    .is_none();
            if needs_limit {
                let blk = self.block[b].expect("reachable");
                let phi = self.s.m.phi(blk, self.s.t.i32);
                self.counters.insert(b, (phi, Vec::new()));
            }
        }
        if self.left.len() > 0 {
            // Assign each block to the latest-in-RPO stripped branch enclosing it.
            for (site_idx, site) in self.left.iter().enumerate() {
                let site_rpo = self.rpo[site.block];
                if site_rpo == usize::MAX {
                    continue;
                }
                for blk in 0..p.blocks.len() {
                    if !site.region[blk] {
                        continue;
                    }
                    let dominates_prev = self.inner[blk]
                        .is_none_or(|prev| self.rpo[self.left[prev].block] < site_rpo);
                    if dominates_prev {
                        self.inner[blk] = Some(site_idx);
                    }
                }
            }
            let escape_table = crate::ir::ways(p);
            self.ways = escape_table;
        }
        self.cur = self.s.entry;
        self.find_sections();
        // If a single-block dynamic emission point lands strictly inside a whole-wave
        // section that `Lower::run` skips in one step, fall back cleanly to static prologue.
        if let Some(mesh_dynamic::EmitPoint::BeforeInst { block, inst_idx }) =
            self.dyn_mesh.as_ref().map(|plan| plan.emit_at)
            && self.sections.get(&block).is_some_and(|secs| {
                secs.iter()
                    .any(|(&start, sec)| start < inst_idx && inst_idx < sec.end)
            })
        {
            self.dyn_mesh = None;
        }
        self.inputs()?;
        if QUAD_MASK.get() && self.s.pixel {
            let pos_sig = self
                .s
                .inputs
                .iter()
                .position(|sig| sig.kind == 3)
                .expect("SV_Position declared in Lower::new");
            let mask_word = self.host_word(RootType::Other(super::shader::USER_QUAD_MASK), 0, 0);
            let entry_blk = self.s.entry;
            self.s.kill_by_quad_mask(entry_blk, pos_sig, mask_word);
        }
        if let Some(mesh) = self.s.mesh {
            self.mesh_prologue(mesh).map_err(|w| unsupported(0, w))?;
            self.block[order[0]] = Some(self.cur);
        }
        for &b in &order {
            self.cur = self.block[b].expect("reachable");
            self.cur_ir = b;
            let preds: Vec<usize> = p.blocks[b]
                .preds
                .iter()
                .copied()
                .filter(|&q| self.block[q].is_some())
                .collect();
            self.exported[b] = !preds.is_empty() && preds.iter().all(|&q| self.exported_out(q));
            for (i, phi) in p.blocks[b].phis.iter().enumerate() {
                let val = match phi.reg {
                    Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Missing("a lane mask"),
                    _ if self.bad.contains_key(&phi.value) => Val::Missing(self.bad[&phi.value]),
                    Reg::Scc => {
                        let v = self.s.m.phi(self.cur, self.s.t.i1);
                        self.data_phis.push((v, b, i));
                        Val::Bit(v)
                    }
                    _ => {
                        let v = self.s.m.phi(self.cur, self.s.t.i32);
                        self.data_phis.push((v, b, i));
                        Val::I32(v)
                    }
                };
                if self.made_of.derived.contains(&phi.value) {
                    let made_phi = self.s.m.phi(self.cur, self.s.t.i32);
                    self.made_phis.push((made_phi, b, i));
                    self.made.insert(phi.value, made_phi);
                }
                self.vals.insert(phi.value, val);
                let is_free_phi =
                    !self.bad.contains_key(&phi.value) && self.scalars.needed.contains(&phi.value);
                if is_free_phi {
                    let free_phi = self.s.m.phi(self.cur, self.s.t.i32);
                    self.free_phis.push((free_phi, b, i));
                    self.free.insert(phi.value, free_phi);
                }
            }
            if self
                .lds_meet
                .as_ref()
                .is_some_and(|(_, plan)| plan[b].on_entry)
            {
                let elided = self.lds_left.on_entry.get(b).copied().unwrap_or(false);
                self.lds_counts[usize::from(elided)] += 1;
                if !elided {
                    self.lds_meeting();
                }
            }
            let mut i = 0;
            self.mode16 = self.fp16_modes[b];
            while i < p.blocks[b].insts.len() {
                if self.dyn_mesh.as_ref().is_some_and(|plan| {
                    plan.emit_at
                        == mesh_dynamic::EmitPoint::BeforeInst {
                            block: b,
                            inst_idx: i,
                        }
                }) {
                    self.flush_load_span();
                    self.emit_dynamic_mesh_counts()
                        .map_err(|w| unsupported(p.blocks[b].offset, w))?;
                }
                self.inst(b, i)?;
                self.mode16 = f16_round_mode_step(&p.blocks[b].insts[i], self.mode16);
                if let Some(end) = self.sections.get(&b).and_then(|s| s.get(&i)).map(|s| s.end) {
                    self.flush_load_span();
                    for j in i + 1..end {
                        self.section_inst(b, j, i);
                        self.mode16 = f16_round_mode_step(&p.blocks[b].insts[j], self.mode16);
                    }
                    i = end;
                    continue;
                }
                i += 1;
            }
            self.flush_load_span();
            if self
                .dyn_mesh
                .as_ref()
                .is_some_and(|plan| plan.emit_at == mesh_dynamic::EmitPoint::BlockEnd(b))
            {
                self.emit_dynamic_mesh_counts()
                    .map_err(|w| unsupported(p.blocks[b].offset, w))?;
            }
            self.mask_ok = self.mask_data == MaskData::Console;
            if self
                .lds_meet
                .as_ref()
                .is_some_and(|(_, plan)| plan[b].on_exit)
            {
                let elided = self.lds_left.on_exit.get(b).copied().unwrap_or(false);
                self.lds_counts[usize::from(elided)] += 1;
                if !elided {
                    self.lds_meeting();
                }
            }
            self.tail[b] = Some(self.cur);
            self.exit(b)?;
        }
        if self.need_split_join_retry.get() {
            return Err(Stop::Fail(ShaderError::Unsupported {
                offset: 0,
                what: LANE_MASK,
            }));
        }
        self.fill_phis()?;
        self.finalize_stripped_branches()?;
        let has_unfilled_phis = !self.pending_masks.is_empty()
            || !self.made_phis.is_empty()
            || !self.data_phis.is_empty()
            || !self.free_phis.is_empty();
        if has_unfilled_phis {
            return Err(unsupported(0, "phi created after phi finalization"));
        }
        if LANE_PAIRS.get() == true {
            self.s
                .pair_lanes(MEETING_MODE)
                .map_err(|reason| unsupported(0, reason))?;
        }
        let user_data = self.user_reads.values().copied().collect();
        self.s.samplers = self.samplers.len() as u32;
        let root_cbvs = self.s.root_cbvs.iter().map(|r| r.0).collect();
        let root_uavs = self.s.root_uavs.iter().map(|r| r.0).collect();
        let cmp_samplers = self.s.cmp_samplers;
        let wave_size = self.s.wave_size;
        #[cfg(all(test, windows))]
        let typed_buf_ops: Vec<_> = self
            .s
            .m
            .typed_buffer_accesses()
            .map(|(op_name, props, mask)| (String::from(op_name), props, mask))
            .collect();
        let (dxil_bytes, root_srvs) = {
            let _tracy_write = pegasus_tracy::zone!("shader: write DXIL");
            self.s.finish_with_root_srvs()
        };
        let half_access_count = self.half_accesses;
        let lds_sync_counts = self.lds_counts;
        let reads_by_entry = self.constant_reads;
        let table_constant_spans = reads_by_entry
            .into_iter()
            .map(|((slot, dword), (fixed_end, dyn_cnt))| (slot, dword, fixed_end, dyn_cnt))
            .collect();
        let mut promoted: Vec<super::promote::PromotedBinding> =
            self.promoted_emitted.into_values().collect();
        promoted.sort_by_key(|b| (b.kind, b.register));
        Ok(Lowered {
            dxil: dxil_bytes,
            wave_size,
            user_data,
            samplers: self.samplers,
            cmp_samplers,
            root_cbvs,
            root_srvs,
            root_uavs,
            slot_views: self.slot_entries.into_iter().collect(),
            half_views: self.half_views.into_iter().collect(),
            half_accesses: half_access_count,
            lds_meetings: lds_sync_counts,
            constant_reads: table_constant_spans,
            promoted,
            writes_resource_heap: self.writes_resource_heap,
            #[cfg(all(test, windows))]
            typed_buffer_accesses: typed_buf_ops,
        })
    }

    fn exported_out(&self, b: usize) -> bool {
        self.exported[b] || self.has_done_export(b)
    }

    fn has_done_export(&self, b: usize) -> bool {
        (0..self.x.p.blocks[b].insts.len())
            .any(|i| self.exports.get(&(b, i)).is_some_and(|e| e.done))
    }

    /// Values of the program's input registers.
    fn inputs(&mut self) -> Result<(), Stop> {
        let io_inputs: HashMap<Value, Input> = self.x.io.inputs.iter().copied().collect();
        for &(reg, v) in &self.x.p.inputs {
            let val = match reg {
                Reg::S(_) if self.params.contains_key(&v) => continue, // loaded on first use
                // Most programs only interpolate with them: loaded on first
                // use as a value (`get`).
                Reg::V(_) if matches!(io_inputs.get(&v), Some(Input::Barycentric { .. })) => {
                    continue;
                }
                Reg::S(n) => match io_inputs.get(&v) {
                    Some(&input) => self.input(input),
                    // Above the SGPRs the hardware initializes, a register
                    // holds what the last wave left, so no program depends
                    // on it: a read the paths only seem to allow (a branch
                    // past the write, taken only with one past the read)
                    // reads zero, as VGPRs do.
                    None if n <= 105 && self.x.io.initialized_sgprs.is_some_and(|k| n >= k) => {
                        Val::I32(self.s.m.i32(0))
                    }
                    // A scalar parked in a VGPR lane (`ir::unspill`), read where the
                    // paths only seem to allow it before any save: the lane of a VGPR
                    // nobody wrote, and VGPRs nobody set read as zero.
                    None if n >= crate::ir::PARKED => Val::I32(self.s.m.i32(0)),
                    None => Val::Missing("a hardware SGPR input"),
                },
                Reg::Scc => Val::Missing("SCC on entry"),
                Reg::V(_) => match io_inputs.get(&v) {
                    Some(&input) => self.input(input),
                    // Registers no one set read as zero (the validator
                    // refuses reads of undef).
                    None => Val::I32(self.s.m.i32(0)),
                },
            };
            self.vals.insert(v, val);
        }
        Ok(())
    }

    fn input(&mut self, input: Input) -> Val {
        let (kind, col) = match input {
            Input::VertexId => (1, 0),
            Input::InstanceId => (2, 0),
            Input::Position(c) => (3, c),
            Input::Attribute { row, channel } => {
                return match self.find_input(row, channel) {
                    Some((id, col)) => self.load_input(id, col),
                    None => Val::Missing("a vertex input the signature lacks"),
                };
            }
            Input::Barycentric { kind, index } => return self.barycentric(kind, index),
            Input::PrimitiveId => return Val::Missing("the primitive id"),
            // The console code tests it against 0 (`v_cmp_ne_u32`), as the
            // host's value can be.
            Input::FrontFace => (13, 0),
            Input::ThreadIdInGroup(c) => return self.thread_id(c),
            Input::GroupId(c) => {
                let id = self.compute_id("groupId.i32", 94, c);
                if !self.one_dimensional() {
                    return id;
                }
                let Val::I32(id) = id else { unreachable!() };
                let base = self.host_word(RootType::Other(super::shader::USER_GROUP_BASE), 0, 0);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Add, id, base));
            }
            Input::GroupInfo => return Val::Missing("thread-group info SGPR"),
            Input::MeshGroup => {
                let Val::I32(g) = self.compute_id("groupId.i32", 94, 0) else {
                    unreachable!()
                };
                let n = self.s.m.i32(self.x.mesh_stride);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Mul, g, n));
            }
            Input::MergedWaveInfo => {
                // shortcut: only the wave index (bits 24-27) is set; the
                // console's other bits (lane counts) are read by no program.
                let f = self.mesh_thread();
                let shift = self.s.m.i32(self.wave().trailing_zeros());
                let w = self.s.m.bin(self.s.entry, Bin::LShr, f, shift);
                let k24 = self.s.m.i32(24);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Shl, w, k24));
            }
            _ => return Val::Missing("a pixel system input"),
        };
        let free = self
            .s
            .inputs
            .iter()
            .filter_map(|e| e.row)
            .map(|r| r + 1)
            .max()
            .unwrap_or(0);
        let id = match self.s.inputs.iter().position(|e| e.kind == kind) {
            Some(id) => {
                if kind != 3 {
                    self.s.inputs[id].row.get_or_insert(free);
                }
                id
            }
            None if kind >= 3 => return Val::Missing("a pixel system input the signature lacks"),
            None => {
                // The console signature leaves out vertex and instance ids; PC
                // gives them a row after the others.
                let row = self
                    .s
                    .inputs
                    .iter()
                    .filter_map(|e| e.row)
                    .map(|r| r + 1)
                    .max()
                    .unwrap_or(0);
                self.s.inputs.push(SigElement {
                    name: ["", "SV_VertexID", "SV_InstanceID"][kind as usize].into(),
                    index: 0,
                    kind,
                    comp: 5,
                    interp: 0,
                    row: Some(row),
                    col: 0,
                    cols: 1,
                    usage: 0,
                    half: false,
                });
                self.s.inputs.len() - 1
            }
        };
        self.load_input(id, col)
    }

    /// A component of a compute thread or group id, read in the entry block.
    /// Whether the program is a compute program that reads its group's
    /// number in x alone, with room for a dword of the host's among its user data
    /// (the host's root signature holds 64 dwords, views included).
    fn one_dimensional(&self) -> bool {
        const MOST: u32 = 20;
        let reads = |c| self.x.io.inputs.iter().any(|i| i.1 == Input::GroupId(c));
        let words = self
            .x
            .native
            .layout
            .iter()
            .map(|e| u32::from(e.user_data) + e.sgprs)
            .max()
            .unwrap_or(0);
        matches!(self.x.native.io, StageIo::Cs(_))
            && reads(0)
            && !reads(1)
            && !reads(2)
            && words <= MOST
            && !crate::spill::is_spilled(self.x.native)
    }

    fn compute_id(&mut self, name: &str, opcode: u32, c: u8) -> Val {
        let (entry, c) = (self.s.entry, self.s.m.i32(u32::from(c)));
        Val::I32(
            self.s
                .op(entry, name, Attr::ReadNone, self.s.t.i32, opcode, &[c]),
        )
    }

    fn find_input(&self, row: u8, channel: u8) -> Option<(usize, u8)> {
        self.s.inputs.iter().enumerate().find_map(|(id, e)| {
            let r = e.row?;
            // `then`, not `then_some`: the channel is only past `col` when
            // the condition holds.
            (r == u32::from(row) && channel >= e.col && channel < e.col + e.cols)
                .then(|| (id, channel - e.col))
        })
    }

    fn load_input(&mut self, id: usize, col: u8) -> Val {
        if self.s.inputs[id].half {
            // shortcut: 16-bit vertex inputs (the fetch routine's) are not
            // unpacked; pixel inputs are (`interp`).
            return Val::Missing("a 16-bit input");
        }
        self.load_any_input(id, col)
    }

    /// An input element's channel as declared (16-bit ones as 32-bit floats).
    fn load_any_input(&mut self, id: usize, col: u8) -> Val {
        let e = &mut self.s.inputs[id];
        e.usage |= 1 << col;
        let (int, bit) = (e.comp != 9, e.comp == 1);
        let ty = if bit {
            self.s.t.i1
        } else if int {
            self.s.t.i32
        } else {
            self.s.t.f32
        };
        let suffix = if bit {
            ".i1"
        } else if int {
            ".i32"
        } else {
            ".f32"
        };
        let entry = self.s.entry;
        let sig_row = u32::try_from(id).expect("signature row fits in u32");
        let args = [
            self.s.m.i32(sig_row),
            self.s.m.i32(0),
            self.s.m.i8(col),
            self.s.m.undef(self.s.t.i32),
        ];
        let v = self.s.op(
            entry,
            &format!("loadInput{suffix}"),
            Attr::ReadNone,
            ty,
            4,
            &args,
        );
        if bit {
            let z = self.s.m.cast(entry, Cast::ZExt, v, self.s.t.i32);
            Val::I32(z)
        } else if int {
            Val::I32(v)
        } else {
            Val::I32(self.s.m.cast(entry, Cast::Bitcast, v, self.s.t.i32))
        }
    }

    /// The DXIL form of an IR value.
    fn get(&mut self, v: Value) -> Result<Val, Why> {
        if self.phi_at.contains_key(&v) {
            self.read_phis.insert(v);
        }
        // When lowering a scalar-only instruction, resolve VGPR sources from `free`.
        if self.broadcast_free_active {
            if let Some(&scalar_val) = self.free.get(&v) {
                return Ok(Val::I32(scalar_val));
            }
        }
        let is_mask = self.x.st.masks.contains_key(&v) || self.x.st.highs.contains_key(&v);
        match self.vals.get(&v) {
            Some(&Val::Missing(_)) | None if self.mask_ok && is_mask => {
                return self.mask_dword(v).map(Val::I32);
            }
            Some(&Val::Missing(w)) => return Err(w),
            Some(&val) => return Ok(val),
            None => {}
        }
        if let Some(&(param, dword)) = self.params.get(&v) {
            let val = self.user(param, dword);
            self.vals.insert(v, val);
            return Ok(val);
        }
        if let Some(loaded) = self.lazy_barycentric(v) {
            loaded?;
            return Ok(self.vals[&v]);
        }
        Err("a value defined after its use")
    }

    /// Loads `v` if it is a barycentric input VGPR not loaded yet (see
    /// `inputs`): `None` if it is not one.
    fn lazy_barycentric(&mut self, v: Value) -> Option<Result<(), Why>> {
        let (kind, index) = self.x.io.inputs.iter().find_map(|&(w, i)| match i {
            Input::Barycentric { kind, index } if w == v => Some((kind, index)),
            _ => None,
        })?;
        let val = self.barycentric(kind, index);
        self.vals.insert(v, val);
        Some(match val {
            Val::Missing(w) => Err(w),
            _ => Ok(()),
        })
    }

    /// Barycentric `index` (0 i, 1 j) of `kind` as a value: a channel of
    /// `SV_Barycentrics` declared with the same interpolation mode.
    ///
    /// GFX10 interpolates P0 + i (P1 - P0) + j (P2 - P0), so i and j are
    /// the weights of vertices 1 and 2. The host's weights (x, y, z) are
    /// those of vertices 0, 1 and 2, vertex 0 being the provoking vertex,
    /// which is the console's P0 (`v_interp_mov` P0 is lowered to a flat
    /// input): i is y and j is z.
    /// shortcut: triangles only; on lines and points the console's i and j
    /// are not checked against the host's weights.
    fn barycentric(&mut self, kind: Barycentric, index: u8) -> Val {
        let Some(mode) = interp_mode(kind) else {
            return Val::Missing("pull-model barycentrics");
        };
        if index > 1 {
            return Val::Missing("pull-model barycentrics");
        }
        // One element per interpolation mode (the console's own, if its
        // signature declares one): DXIL allows two.
        let bary = |e: &SigElement| e.kind == 28;
        let id = match self
            .s
            .inputs
            .iter()
            .position(|e| bary(e) && (e.interp == mode || e.usage == 0))
        {
            Some(id) => id,
            None => {
                let index = self.s.inputs.iter().filter(|e| bary(e)).count() as u32;
                if index >= 2 {
                    return Val::Missing("barycentrics of a third interpolation mode");
                }
                // A system value the validator wants unpacked (packing
                // location -1), like other non-packed system values.
                self.s.inputs.push(SigElement {
                    name: "SV_Barycentrics".into(),
                    index,
                    kind: 28,
                    comp: 9,
                    interp: mode,
                    row: None,
                    col: 0,
                    cols: 3,
                    usage: 0,
                    half: false,
                });
                self.s.inputs.len() - 1
            }
        };
        let e = &mut self.s.inputs[id];
        if e.col != 0 || e.cols < 3 {
            return Val::Missing("a console barycentrics element without i and j");
        }
        e.row = None;
        e.interp = mode;
        self.s.flags |= flags::BARYCENTRICS;
        self.load_any_input(id, index + 1)
    }

    fn i32_of(&mut self, v: Value) -> Result<V, Why> {
        match self.get(v)? {
            Val::I32(x) => Ok(x),
            Val::Bit(x) => Ok(self.s.m.cast(self.cur, Cast::ZExt, x, self.s.t.i32)),
            Val::Missing(w) => Err(w),
        }
    }

    /// A user-data dword: a root parameter's value.
    fn user(&mut self, param: usize, dword: u32) -> Val {
        let rp = self.x.native.layout[param];
        match rp.root {
            RootType::ResourceHeap | RootType::SamplerHeap => return Val::I32(self.s.m.i32(0)),
            RootType::Constants | RootType::Table => {}
            _ => return Val::Missing("a root descriptor"),
        }
        let index = u32::from(rp.user_data) + dword - self.user_first();
        self.user_reads.insert(
            index,
            UserData {
                index,
                slot: rp.slot,
                root: rp.root,
                dword,
            },
        );
        Val::I32(self.user_at(index))
    }

    /// The user-data index that is dword 0 of the host's user data: 0, or
    /// 16 for a program with a spilled user-data table, whose parameters
    /// all sit at 16 and above. (The host's root signature has 64 dwords:
    /// a builder stage with constants up to index 45, eight root views,
    /// their biases and the memory directory would not fit with 16 dwords
    /// nothing reads in front.)
    fn user_first(&self) -> u32 {
        if crate::spill::is_spilled(self.x.native) {
            16
        } else {
            0
        }
    }

    /// A user-data dword no register of the console's holds: one the host
    /// computes when it binds (`root` says what, an `Other` code of
    /// `shader.rs`), placed after the layout's own dwords.
    fn host_word(&mut self, root: RootType, slot: u8, dword: u32) -> V {
        let known = self
            .user_reads
            .values()
            .find(|u| u.root == root && u.slot == slot && u.dword == dword)
            .map(|u| u.index);
        let index = match known {
            Some(index) => index,
            None => {
                let first = self.user_first();
                let layout = &self.x.native.layout;
                let mut index = layout
                    .iter()
                    .map(|e| u32::from(e.user_data) + e.sgprs)
                    .max()
                    .unwrap_or(0)
                    .saturating_sub(first);
                while self.user_reads.contains_key(&index) {
                    index += 1;
                }
                self.user_reads.insert(
                    index,
                    UserData {
                        index,
                        slot,
                        root,
                        dword,
                    },
                );
                index
            }
        };
        self.user_at(index)
    }

    /// User-data dword `index`, loaded in the entry block.
    fn user_at(&mut self, index: u32) -> V {
        self.s.user_data = self.s.user_data.max(index + 1);
        let h = match self.user_data {
            Some(h) => h,
            None => {
                let h = self.s.user_data_handle();
                self.user_data = Some(h);
                h
            }
        };
        let entry = self.s.entry;
        let row = self.s.m.i32(index / 4);
        let r = self.s.op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            self.s.t.cbuf_ret,
            59,
            &[h, row],
        );
        self.s.m.extract(entry, r, index % 4)
    }

    /// Whether some instruction computes with `v` (scalar or vector
    /// arithmetic), rather than only naming it in a descriptor operand,
    /// moving it (at most `depth` moves are followed) or comparing it: a
    /// waterfall loop keeps a descriptor's dwords per lane, reads the first
    /// lane's back and compares the lanes' with them.
    fn computed_with(&self, v: Value, depth: u32) -> bool {
        let program = self.x.p;
        computed_with_readers(program, self.readers, v, depth)
    }

    /// Resolves the 64-bit host-supplied buffer GPU address `(lo, hi)` for a
    /// table-entry scalar load via `USER_VIEW_ADDRESS`.
    fn view_address(&mut self, site: Site) -> Option<(V, V)> {
        let user_addr_tag = super::shader::USER_VIEW_ADDRESS;
        let a = self.scalar.get(&site).copied()?;
        let rp = *self.x.native.layout.get(a.param)?;
        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
            return None;
        }
        let dword = a.offset / 4;
        let used = self
            .x
            .native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && u.user_data == rp.user_data
                    && u.table_offset_dwords <= dword
            })
            .max_by_key(|u| u.table_offset_dwords)?;
        if used.dwords != 4 || !matches!(used.kind, ResourceType::Srv | ResourceType::Uav) {
            return None;
        }
        let lo = self.host_word(RootType::Other(user_addr_tag), rp.slot, dword);
        let hi = self.host_word(RootType::Other(user_addr_tag + 1), rp.slot, dword);
        Some((lo, hi))
    }

    /// Resolves structured-SRV metadata for a 4-dword table load when per-hash
    /// `counted` views lowering is active.
    fn counted_view(&self, site: Site, dwords: u32) -> Option<&'a UsedResource> {
        if dwords != 4 || !super::by_hash::current_lowering().counted {
            return None;
        }
        let addr = self.scalar.get(&site)?;
        if addr.dynamic.is_some() || (addr.offset & 3) != 0 {
            return None;
        }
        let src_ref = Source::Loaded {
            load: site,
            first: 0,
        };
        let res = self.used_kind(&src_ref)?;
        let is_counted_srv = res.kind == ResourceType::Srv
            && res.dwords == 4
            && res.stride != 0
            && res.table_offset_dwords == (addr.offset >> 2);
        is_counted_srv.then_some(res)
    }

    /// `lo`, `hi` plus the instruction's byte offset `off`, with the carry.
    fn address_plus(&mut self, lo: V, hi: V, off: i32) -> (V, V) {
        if off == 0 {
            return (lo, hi);
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        let k = self.s.m.i32(off as u32);
        let sum = self.s.m.bin(c, Bin::Add, lo, k);
        // Up: a carry when the sum wrapped below `lo`. Down: a borrow when
        // it wrapped above.
        let wrapped = self
            .s
            .m
            .cmp(c, if off > 0 { pred::IULT } else { pred::IUGT }, sum, lo);
        let one = self.s.m.cast(c, Cast::ZExt, wrapped, i32t);
        let hi = self
            .s
            .m
            .bin(c, if off > 0 { Bin::Add } else { Bin::Sub }, hi, one);
        (sum, hi)
    }

    /// Resolves a 40-bit guest memory address `(lo, hi)` through the host page
    /// directory (`SLOT_MEMORY`), recording guarded page faults into `SLOT_FAULTS`
    /// and advancing `self.cur` to the post-fault merge block.
    fn memory(&mut self, lo: V, hi: V, guard: Option<V>) -> (V, V) {
        use super::shader::{
            MEMORY_FAULTS, MEMORY_PAGES, SLOT_FAULTS, SLOT_MEMORY, USER_MEMORY_BASE,
        };
        let c = self.cur;
        let (i32t, res) = (self.s.t.i32, self.s.t.res_ret);
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k16, k8) = (k(self, 16), k(self, 0xFF));
        let low = self.s.m.bin(c, Bin::LShr, lo, k16);
        let high = self.s.m.bin(c, Bin::And, hi, k8);
        let high = self.s.m.bin(c, Bin::Shl, high, k16);
        let page = self.s.m.bin(c, Bin::Or, low, high);
        // Inside the directory whatever the address (lanes that do not run
        // compute one too); its last entry is never filled.
        let last = k(self, MEMORY_PAGES - 1);
        let page = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[page, last]);
        let k3 = k(self, 3);
        let at = self.s.m.bin(c, Bin::Shl, page, k3);
        let directory = self.s.root_srv_handle(SLOT_MEMORY);
        let (iu, both, align) = (self.s.m.undef(i32t), self.s.m.i8(3), k(self, 4));
        let entry = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res,
            139,
            &[directory, at, iu, both, align],
        );
        let (copy, start) = (self.s.m.extract(c, entry, 0), self.s.m.extract(c, entry, 1));
        let (copy, start) = (self.as_int(copy), self.as_int(start));
        // Log unmapped pages to `SLOT_FAULTS` only on faulting active lanes so
        // non-faulting accesses avoid host-memory UAV writes.
        let zero = k(self, 0);
        let mut is_unmapped = self.s.m.cmp(c, pred::EQ, copy, zero);
        if let Some(g) = guard {
            is_unmapped = self.s.m.bin(c, Bin::And, is_unmapped, g);
        }
        let fault_slots = k(self, MEMORY_FAULTS - 1);
        let bucket = self.s.m.bin(c, Bin::URem, page, fault_slots);
        let one = k(self, 1);
        let fault_idx = self.s.m.bin(c, Bin::Add, bucket, one);
        let shift2 = k(self, 2);
        let fault_byte = self.s.m.bin(c, Bin::Shl, fault_idx, shift2);
        let faults = self.s.root_uav_handle(SLOT_FAULTS);
        let void = self.s.t.void;
        let mask = self.s.m.i8(1);
        let fault_gate = self.begin_guarded(Some(is_unmapped));
        self.s.op(
            self.cur,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[faults, fault_byte, iu, page, iu, iu, iu, mask, align],
        );
        self.end_guarded(fault_gate, &[]);
        // Resume in the merge block created after the optional fault store.
        let merge_blk = self.cur;
        let base = self.host_word(RootType::Other(USER_MEMORY_BASE), 0, 0);
        let heap_slot = self.s.m.bin(merge_blk, Bin::Add, base, copy);
        let non_uniform_raw = (11 | 0x1000, 0);
        let h = self
            .s
            .heap_handle(merge_blk, heap_slot, false, true, non_uniform_raw);
        let page_off_mask = k(self, 0xFFFF);
        let page_off = self.s.m.bin(merge_blk, Bin::And, lo, page_off_mask);
        let byte_addr = self.s.m.bin(merge_blk, Bin::Add, start, page_off);
        (h, byte_addr)
    }

    /// `global_load_*`, `global_store_*` and `global_atomic_*` on title
    /// memory by address (`resource::MEMORY`): the address is the VGPR
    /// pair, each lane its own.
    fn memory_flat(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            offset,
            lds,
            cache,
        } = &inst.fields
        else {
            unreachable!()
        };
        if *lds || !matches!(saddr, None | Some(Operand::Scalar { code: NULL, .. })) {
            return Err("a global address with a scalar base");
        }
        let Some(Operand::Vector { reg: areg, .. }) = *addr else {
            return Err("a global address not in VGPRs");
        };
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::V(areg + k)).ok_or("a global address")?;
            l.i32_of(v)
        };
        let (lo, hi) = (word(self, 0)?, word(self, 1)?);
        let (lo, hi) = self.address_plus(lo, hi, i32::from(*offset));
        let guard = self.guard(b, i)?;
        let (i32t, res, void) = (self.s.t.i32, self.s.t.res_ret, self.s.t.void);
        let iu = self.s.m.undef(i32t);
        let align = self.s.m.i32(4);
        let name = inst.name();
        let count = |rest: &str| match rest {
            "dword" => Ok(1u8),
            "dwordx2" => Ok(2),
            "dwordx3" => Ok(3),
            "dwordx4" => Ok(4),
            _ => Err(name),
        };
        if let Some(rest) = name.strip_prefix("global_load_") {
            let n = count(rest)?;
            let Some(Operand::Vector { reg, .. }) = *dst else {
                return Err("a global load result");
            };
            let (h, byte) = self.memory(lo, hi, guard);
            let c = self.cur;
            let mask = self.s.m.i8((1u8 << n) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                res,
                139,
                &[h, byte, iu, mask, align],
            );
            for k in 0..n {
                let x = self.s.m.extract(c, r, u32::from(k));
                let x = self.as_int(x);
                self.write(inst, Reg::V(reg + k), x, guard);
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("global_store_") {
            let n = count(rest)?;
            let d = data.as_ref().ok_or("global store data")?;
            let vals = self.vgprs(inst, d, n)?;
            let (h, byte) = self.memory(lo, hi, guard);
            let mut args = vec![h, byte, iu];
            args.extend(&vals);
            args.resize(3 + 4, iu);
            args.push(self.s.m.i8((1u8 << n) - 1));
            args.push(align);
            let at = self.begin_guarded(guard);
            self.s.op(
                self.cur,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void,
                140,
                &args,
            );
            self.end_guarded(at, &[]);
            return Ok(());
        }
        let Some(op) = name.strip_prefix("global_atomic_") else {
            return Err(name);
        };
        let d = data.as_ref().ok_or("global atomic data")?;
        let v = self.vgprs(inst, d, 1)?[0];
        // With `glc` the value from before comes back, in the result
        // register the instruction names.
        let back = match (*dst, cache.glc) {
            (Some(Operand::Vector { reg, .. }), true) => Some(reg),
            _ => None,
        };
        let old = match back.and_then(|reg| inst.read(Reg::V(reg))) {
            Some(x) => self.i32_of(x)?,
            None => self.s.m.i32(0),
        };
        let (h, byte) = self.memory(lo, hi, guard);
        let c = self.cur;
        // DXIL's atomic operations: add 0, and 1, or 2, xor 3, signed
        // minimum 4 and maximum 5, unsigned 6 and 7, exchange 8.
        let simple = match op {
            "add" => Some((0, v)),
            "sub" => {
                let zero = self.s.m.i32(0);
                Some((0, self.s.m.bin(c, Bin::Sub, zero, v)))
            }
            "and" => Some((1, v)),
            "or" => Some((2, v)),
            "xor" => Some((3, v)),
            "smin" => Some((4, v)),
            "smax" => Some((5, v)),
            "umin" => Some((6, v)),
            "umax" => Some((7, v)),
            "swap" => Some((8, v)),
            "fmin" | "fmax" => None,
            _ => return Err(name),
        };
        let at = self.begin_guarded(guard);
        let was = match simple {
            Some((code, x)) => {
                let code = self.s.m.i32(code);
                self.s.op(
                    self.cur,
                    "atomicBinOp.i32",
                    Attr::NoUnwind,
                    i32t,
                    78,
                    &[h, code, byte, iu, iu, x],
                )
            }
            None => {
                // A float minimum or maximum has no atomic operation on
                // the host: the dword is exchanged for the smaller (larger)
                // of itself and the value until no other thread got in
                // between. Each failed pass means another one's succeeded;
                // the limit only keeps a broken card from hanging.
                let head = self.cur;
                let mask = self.s.m.i8(1);
                let first = self.s.op(
                    head,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    res,
                    139,
                    &[h, byte, iu, mask, align],
                );
                let first = self.s.m.extract(head, first, 0);
                let first = self.as_int(first);
                let (pass, done) = (self.s.m.new_block(), self.s.m.new_block());
                self.s.m.terminate(head, Term::Br(pass));
                self.cur = pass;
                let seen = self.s.m.phi(pass, i32t);
                let n = self.s.m.phi(pass, i32t);
                let (f32t, fv) = (self.s.t.f32, self.as_float(v));
                let fseen = self.as_float(seen);
                // `dx.op.binary`: FMax 35, FMin 36.
                let pick = if op == "fmin" { 36 } else { 35 };
                let wanted =
                    self.s
                        .op(pass, "binary.f32", Attr::ReadNone, f32t, pick, &[fseen, fv]);
                let wanted = self.as_int(wanted);
                let found = self.s.op(
                    pass,
                    "atomicCompareExchange.i32",
                    Attr::NoUnwind,
                    i32t,
                    79,
                    &[h, byte, iu, iu, seen, wanted],
                );
                let one = self.s.m.i32(1);
                let n1 = self.s.m.bin(pass, Bin::Add, n, one);
                let lost = self.s.m.cmp(pass, pred::NE, found, seen);
                let limit = self.s.m.i32(1 << 16);
                let more = self.s.m.cmp(pass, pred::IULT, n1, limit);
                let again = self.s.m.bin(pass, Bin::And, lost, more);
                self.s.m.terminate(pass, Term::CondBr(again, pass, done));
                let zero = self.s.m.i32(0);
                self.s.m.set_phi(seen, vec![(first, head), (found, pass)]);
                self.s.m.set_phi(n, vec![(zero, head), (n1, pass)]);
                self.cur = done;
                found
            }
        };
        let was = self.end_guarded(at, &[(was, old)])[0];
        if let Some(reg) = back {
            self.write(inst, Reg::V(reg), was, None);
        }
        Ok(())
    }

    /// `s_load_dword*` from title memory by address (`resource::MEMORY`):
    /// the SGPR pair plus the instruction's offsets.
    fn memory_smem(&mut self, inst: &Inst) -> Result<(), Why> {
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            base: Operand::Scalar { code: base, .. },
            offset,
            soffset,
            ..
        } = inst.fields
        else {
            return Err("a scalar load from memory");
        };
        let count = match inst.name().strip_prefix("s_load_dword") {
            Some("") => 1u8,
            Some("x2") => 2,
            Some("x4") => 4,
            Some("x8") => 8,
            Some("x16") => 16,
            _ => return Err("a scalar memory access by address"),
        };
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst
                .read(Reg::S(base + k))
                .ok_or("an address not in SGPRs")?;
            l.i32_of(v)
        };
        let (mut lo, mut hi) = (word(self, 0)?, word(self, 1)?);
        let c = self.cur;
        let (i32t, res) = (self.s.t.i32, self.s.t.res_ret);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            // An offset register counts up from the address.
            let so = self.operand(inst, &soffset)?;
            let sum = self.s.m.bin(c, Bin::Add, lo, so);
            let carry = self.s.m.cmp(c, pred::IULT, sum, lo);
            let carry = self.s.m.cast(c, Cast::ZExt, carry, i32t);
            hi = self.s.m.bin(c, Bin::Add, hi, carry);
            lo = sum;
        }
        let (iu, align) = (self.s.m.undef(i32t), self.s.m.i32(4));
        for first in (0..count).step_by(4) {
            let n = (count - first).min(4);
            let (lo, hi) = self.address_plus(lo, hi, offset + 4 * i32::from(first));
            let (h, byte) = self.memory(lo, hi, None);
            let c = self.cur;
            let mask = self.s.m.i8((1u8 << n) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                res,
                139,
                &[h, byte, iu, mask, align],
            );
            for k in 0..n {
                let x = self.s.m.extract(c, r, u32::from(k));
                let x = self.as_int(x);
                self.write(inst, Reg::S(code + first + k), x, None);
            }
        }
        Ok(())
    }

    /// A dword of a lane mask as a number: the ballot of the lanes' bits,
    /// taken in the block that writes the mask (see [`MaskData`]).
    fn mask_dword(&mut self, v: Value) -> Result<V, Why> {
        let (lo, high) = match self.x.st.highs.get(&v) {
            Some(&lo) => (lo, true),
            None => (v, false),
        };
        let &m = self.x.st.masks.get(&lo).ok_or(LANE_MASK)?;
        // Under exchanging split-wave lowering, a converged definition block guarantees
        // all lanes participate in the ballot even if the mask includes inactive lanes.
        let made = self.def_block.get(&lo).copied();
        let converged_exchange =
            self.exchange.is_some() && !self.local && made.is_none_or(|blk| self.all_lanes(blk));
        if !self.x.st.active.contains(&lo) && !converged_exchange {
            if self.exchange.is_some() && !self.local {
                need(made.unwrap_or(0));
            }
            return Err(MASK_ELSEWHERE);
        }
        let (x, y) = match self.ballots.get(&lo) {
            Some(&xy) => xy,
            None => {
                let at = match self.def_block.get(&lo) {
                    // Program inputs (EXEC on entry).
                    None => self.s.entry,
                    Some(&b) if b == self.cur_ir => self.cur,
                    Some(&b) => self.tail[b].ok_or("a lane mask written after its use")?,
                };
                if !self.balloting.insert(lo) {
                    return Err("a lane mask whose lanes depend on its own value");
                }
                let lane_pred_res = self.boolean(m, at);
                self.balloting.remove(&lo);
                let lane_pred = lane_pred_res?;
                let i32t = self.s.t.i32;
                let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
                let r = self.s.op(
                    at,
                    "waveActiveBallot",
                    Attr::NoUnwind,
                    four,
                    116,
                    &[lane_pred],
                );
                self.s.flags |= flags::WAVE_OPS;
                let mut xy = (self.s.m.extract(at, r, 0), self.s.m.extract(at, r, 1));
                if let Some((_, is_single_half, _)) = &self.exchange {
                    let single_half = *is_single_half;
                    let b = self.def_block.get(&lo).copied();
                    if self.local {
                        if !self.local_ok && !self.local_any {
                            return Err("a lane mask read as data in a half-wave");
                        }
                    } else if !single_half && !b.is_none_or(|blk| self.all_lanes(blk)) {
                        need(b.unwrap_or(0));
                        return Err("a lane mask exchanged where not every lane runs");
                    }
                    xy = self.exchange_halves(at, xy.0);
                }
                self.ballots.insert(lo, xy);
                xy
            }
        };
        Ok(if high { y } else { x })
    }

    // ---- operands ----

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Result<V, Why> {
        match *op {
            Operand::Scalar { code: NULL, .. } => Ok(self.s.m.i32(0)),
            Operand::Scalar { code, .. } => {
                let v = inst.read(Reg::S(code)).ok_or("an unread operand")?;
                self.i32_of(v)
            }
            Operand::Vector { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread operand")?;
                self.i32_of(v)
            }
            Operand::Const(c) => crate::resource::inline(c)
                .map(|x| self.s.m.i32(x))
                .ok_or("a special operand (vccz, execz, scc, lds_direct)"),
            Operand::Literal(x) => Ok(self.s.m.i32(x)),
            Operand::Attr { .. } => Err("an attribute operand"),
        }
    }

    /// An operand read as f16 data: GFX10 puts an inline f16 constant in
    /// the low half of the operand (upstream PR #637, checked there against
    /// the instruction encodings; the half-and-half reading taken from PR
    /// #458 gave the high half the constant too).
    fn f16_operand(&mut self, inst: &Inst, op: &Operand) -> Result<V, Why> {
        match *op {
            Operand::Const(c @ 240..=248) => Ok(self.s.m.i32(inline_f16(c))),
            _ => self.operand(inst, op),
        }
    }

    fn as_float(&mut self, x: V) -> V {
        self.s.m.cast(self.cur, Cast::Bitcast, x, self.s.t.f32)
    }

    fn as_int(&mut self, f: V) -> V {
        self.s.m.cast(self.cur, Cast::Bitcast, f, self.s.t.i32)
    }

    /// The SDWA operand selection of source `k`: a byte or word of the
    /// dword, zero- or sign-extended (none: the whole dword).
    fn sdwa_src(inst: &Inst, k: usize) -> Option<(u8, bool)> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        let s = v.sdwa?;
        let sel = *s.src_sel.get(k)?;
        let sext = s.sext >> k & 1 != 0;
        (sel < 6).then_some((sel, sext))
    }

    /// Bits `sel` (0-3 a byte, 4-5 a word) of `x`, extended.
    fn select_bits(&mut self, x: V, sel: u8, sext: bool) -> V {
        let c = self.cur;
        let (width, at) = if sel < 4 {
            (8, 8 * sel)
        } else {
            (16, 16 * (sel - 4))
        };
        let left = self.s.m.i32(u32::from(32 - width - at));
        let t = self.s.m.bin(c, Bin::Shl, x, left);
        let right = self.s.m.i32(32 - u32::from(width));
        let op = if sext { Bin::AShr } else { Bin::LShr };
        self.s.m.bin(c, op, t, right)
    }

    /// A float source with its abs/neg modifiers.
    fn fsrc(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let selected = Self::sdwa_src(inst, k);
        let mut f = match op {
            _ if selected.is_some() => {
                let (sel, sext) = selected.expect("checked");
                let x = self.operand(inst, &op)?;
                let x = self.select_bits(x, sel, sext);
                self.as_float(x)
            }
            _ if k == 0 && self.src0.is_some() => {
                let x = self.src0.expect("checked");
                self.as_float(x)
            }
            Operand::Vector { reg, .. } | Operand::Scalar { code: reg, .. }
                if !matches!(op, Operand::Scalar { code: NULL, .. }) =>
            {
                let r = if matches!(op, Operand::Vector { .. }) {
                    Reg::V(reg)
                } else {
                    Reg::S(reg)
                };
                let val = inst.read(r).ok_or("an unread operand")?;
                match self.floats.get(&val) {
                    Some(&f) => f,
                    None => {
                        let x = self.i32_of(val)?;
                        self.as_float(x)
                    }
                }
            }
            _ => {
                let x = self.operand(inst, &op)?;
                self.as_float(x)
            }
        };
        if v.abs >> k & 1 != 0 {
            f = self.unary(6, f);
        }
        if v.neg >> k & 1 != 0 {
            let z = self.s.m.f32(0x8000_0000);
            f = self.s.m.bin(self.cur, Bin::Sub, z, f);
        }
        Ok(f)
    }

    /// Returns true if float sources `lhs_idx` and `rhs_idx` resolve to the exact
    /// same operand, SDWA slice, and abs/neg modifiers without DPP override.
    fn same_fsrc(&self, insn: &Inst, lhs_idx: usize, rhs_idx: usize) -> bool {
        let Fields::Valu(valu) = &insn.fields else {
            return false;
        };
        if self.src0.is_some() && (lhs_idx == 0 || rhs_idx == 0) {
            return false;
        }
        let Some(lhs_op) = valu.src.get(lhs_idx) else {
            return false;
        };
        let Some(rhs_op) = valu.src.get(rhs_idx) else {
            return false;
        };
        let abs_match = ((valu.abs >> lhs_idx) & 1) == ((valu.abs >> rhs_idx) & 1);
        let neg_match = ((valu.neg >> lhs_idx) & 1) == ((valu.neg >> rhs_idx) & 1);
        lhs_op == rhs_op
            && abs_match
            && neg_match
            && Self::sdwa_src(insn, lhs_idx) == Self::sdwa_src(insn, rhs_idx)
    }

    fn src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 {
            return Err("integer operand modifiers");
        }
        match self.src0 {
            Some(x) if k == 0 => Ok(x),
            _ => {
                let x = self.operand(inst, &op)?;
                Ok(match Self::sdwa_src(inst, k) {
                    Some((sel, sext)) => self.select_bits(x, sel, sext),
                    None => x,
                })
            }
        }
    }

    fn unary(&mut self, op: u32, f: V) -> V {
        self.s.op(
            self.cur,
            "unary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            op,
            &[f],
        )
    }

    fn binary(&mut self, op: u32, a: V, b: V) -> V {
        self.s.op(
            self.cur,
            "binary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            op,
            &[a, b],
        )
    }

    /// The hardware's maximum (`max`) or minimum of two floats: as DXIL's
    /// FMax/FMin, but -0 orders below +0 (RDNA2 ISA, `v_max_f32`), where
    /// the compare and select DXIL specifies gives either zero.
    fn max_min(&mut self, max: bool, a: V, b: V) -> V {
        let c = self.cur;
        let r = self.binary(if max { 35 } else { 36 }, a, b);
        // NVIDIA fast path: use direct FMax/FMin without signed-zero tie-break.
        if (host_float_bits() & 0x01) != 0 {
            return r;
        }
        let (ia, ib) = (self.as_int(a), self.as_int(b));
        let either = self.s.m.bin(c, Bin::Or, ia, ib);
        let magnitude = self.s.m.i32(0x7FFF_FFFF);
        let either = self.s.m.bin(c, Bin::And, either, magnitude);
        let zero = self.s.m.i32(0);
        let zeros = self.s.m.cmp(c, pred::EQ, either, zero);
        // Of two zeros, +0 unless both are -0 (max), -0 unless neither (min).
        let op = if max { Bin::And } else { Bin::Or };
        let sign = self.s.m.bin(c, op, ia, ib);
        let signed = self.as_float(sign);
        self.s.m.select(c, zeros, signed, r)
    }

    fn fmad(&mut self, a: V, b: V, c: V) -> V {
        self.s.op(
            self.cur,
            "tertiary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            46,
            &[a, b, c],
        )
    }

    /// Narrows an f32 intermediate to low-16-bit binary16 respecting the active
    /// GFX10 `MODE[3:2]` rounding mode (`3` = RTZ, otherwise RNE).
    fn f16_narrow(&mut self, val_f32: V) -> V {
        let round_toward_zero = matches!(self.mode16, Some(3));
        self.f16_bits(val_f32, round_toward_zero)
    }

    /// Converts f32 to IEEE-754 binary16 bits in the low 16 bits of an `i32`
    /// using either RTZ (`round_tz = true`) or RNE (`round_tz = false`), with
    /// hardware fast paths when enabled and bit-exact software fallback otherwise.
    fn f16_bits(&mut self, val_f32: V, round_tz: bool) -> V {
        let blk = self.cur;
        let cap_bits = host_float_bits();
        if round_tz && (cap_bits & 0x10) != 0 {
            // Hardware `dx.op.legacyF32ToF16` performs RTZ in a single op.
            return self.s.op(
                blk,
                "legacyF32ToF16",
                Attr::ReadNone,
                self.s.t.i32,
                130,
                &[val_f32],
            );
        }
        if !round_tz && (cap_bits & 0x40) != 0 {
            // Native SM 6.2 `fptrunc float to half` performs RNE in hardware.
            let ty_half = self.s.m.half();
            let ty_i16 = self.s.m.int(16);
            self.s.flags |= flags::NATIVE_16BIT;
            let h16 = self.s.m.cast(blk, Cast::FpTrunc, val_f32, ty_half);
            let raw16 = self.s.m.cast(blk, Cast::Bitcast, h16, ty_i16);
            return self.s.m.cast(blk, Cast::ZExt, raw16, self.s.t.i32);
        }

        let mut math = BlockMath {
            block: blk,
            s: &mut self.s,
        };
        math.f32_to_half_bits(val_f32, round_tz)
    }

    /// `(a >> off[4:0]) & ((1 << width) - 1)`, sign-extended from the field's
    /// top bit when `signed`; widths from 32 on take every bit. A signed
    /// field that runs past bit 31 extends from bit 31, as the hardware
    /// does: the shift is arithmetic then.
    fn bfe(&mut self, a: V, off: V, width: V, signed: bool) -> V {
        let c = self.cur;
        if host_float_bits() != 0
            && let Some((_, w)) = self.s.m.int_k(width)
        {
            if w == 0 {
                return self.s.m.i32(0);
            }
            if w >= 32 {
                let k31 = self.s.m.i32(31);
                let off = self.s.m.bin(c, Bin::And, off, k31);
                return self
                    .s
                    .m
                    .bin(c, if signed { Bin::AShr } else { Bin::LShr }, a, off);
            }
            // Bit-exact hardware DXIL Ibfe (51) / Ubfe (52) for constant width in 1..=31.
            let op = if signed { 51 } else { 52 };
            return self.s.op(
                c,
                "tertiary.i32",
                Attr::ReadNone,
                self.s.t.i32,
                op,
                &[width, off, a],
            );
        }
        let (k31, k32, zero, one, ones) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(0),
            self.s.m.i32(1),
            self.s.m.i32(u32::MAX),
        );
        let off = self.s.m.bin(c, Bin::And, off, k31);
        let shift = if signed { Bin::AShr } else { Bin::LShr };
        let shifted = self.s.m.bin(c, shift, a, off);
        let full = self.s.m.cmp(c, pred::IUGE, width, k32);
        let w = self.s.m.bin(c, Bin::And, width, k31);
        let mask = self.s.m.bin(c, Bin::Shl, one, w);
        let mask = self.s.m.bin(c, Bin::Sub, mask, one);
        let mask = self.s.m.select(c, full, ones, mask);
        let r = self.s.m.bin(c, Bin::And, shifted, mask);
        if !signed {
            return r;
        }
        // Sign-extend a field narrower than 32 bits (none for width 0).
        let left = self.s.m.bin(c, Bin::Sub, k32, w);
        let left = self.s.m.bin(c, Bin::And, left, k31);
        let t = self.s.m.bin(c, Bin::Shl, r, left);
        let t = self.s.m.bin(c, Bin::AShr, t, left);
        let is0 = self.s.m.cmp(c, pred::EQ, w, zero);
        let keep = self.s.m.bin(c, Bin::Or, full, is0);
        self.s.m.select(c, keep, r, t)
    }

    /// Whether an f32 value is NaN, tested in integer arithmetic so host
    /// drivers (such as NVIDIA) do not fold `fcmp uno` away under fast-math.
    fn is_nan_f32(&mut self, f: V) -> V {
        let c = self.cur;
        let bits = self.as_int(f);
        let mask = self.s.m.i32(0x7FFF_FFFF);
        let abs = self.s.m.bin(c, Bin::And, bits, mask);
        let inf = self.s.m.i32(0x7F80_0000);
        self.s.m.cmp(c, pred::IUGT, abs, inf)
    }

    /// The median of three. With a NaN among them the hardware gives the
    /// minimum of the three instead (the host's minimum skips NaNs, so that
    /// is the smallest number among them).
    fn med3(&mut self, a: V, b: V, third: V) -> V {
        let c = self.cur;
        // Fast 2-op hardware clamp when two operands are non-NaN constants.
        let fast_med3 = (host_float_bits() & 0x04) != 0;
        if fast_med3 {
            let const_pair = match (
                self.s.m.float_k(a),
                self.s.m.float_k(b),
                self.s.m.float_k(third),
            ) {
                (None, Some(c1), Some(c2)) => Some((a, b, third, c1, c2)),
                (Some(c1), None, Some(c2)) => Some((b, a, third, c1, c2)),
                (Some(c1), Some(c2), None) => Some((third, a, b, c1, c2)),
                _ => None,
            };
            if let Some((dyn_v, v1, v2, f1, f2)) = const_pair
                && !(f1.is_nan() || f2.is_nan())
            {
                let (bound_lo, bound_hi) = if f1.total_cmp(&f2).is_le() {
                    (v1, v2)
                } else {
                    (v2, v1)
                };
                let floored = self.binary(35, dyn_v, bound_lo);
                return self.binary(36, floored, bound_hi);
            }
        }
        let lo = self.binary(36, a, b);
        let hi = self.binary(35, a, b);
        let t = self.binary(36, hi, third);
        let median = self.binary(35, lo, t);
        // Three-dynamic `med3(a, b, c)` MUST keep the NaN-to-min guard even when
        // bit `0x04` is set: `FMax(FMin(NaN, +Inf), FMin(FMax(NaN, +Inf), 0.0))`
        // evaluates to `+Inf` instead of `0.0` (only the 2-constant clamp above
        // is NaN-exact).
        let least = self.binary(36, lo, third);
        let nan_a = self.is_nan_f32(a);
        let nan_b = self.is_nan_f32(b);
        let nan_3 = self.is_nan_f32(third);
        let nan_ab = self.s.m.bin(c, Bin::Or, nan_a, nan_b);
        let nan = self.s.m.bin(c, Bin::Or, nan_ab, nan_3);
        self.s.m.select(c, nan, least, median)
    }

    /// `a - floor(a)`, which on the hardware never reaches 1.0: where it
    /// would round to it (a tiny negative `a`), the result is `below_one`,
    /// the largest value under 1.0 in the operation's width. Hosts differ
    /// here (some give 1.0). Comparing against a `threshold` distinct from
    /// `below_one` prevents drivers (observed on NVIDIA) from folding
    /// `r > k ? k : r` into `minNum` (`FMNMX`) and swallowing NaN.
    fn fract(&mut self, a: V, threshold: f32, below_one: f32) -> V {
        let c = self.cur;
        let r = self.unary(22, a);
        let limit = self.s.m.f32(threshold.to_bits());
        let k = self.s.m.f32(below_one.to_bits());
        let over = self.s.m.cmp(c, pred::OGE, r, limit);
        self.s.m.select(c, over, k, r)
    }

    /// Sine, or cosine, of an angle in turns, as the hardware takes it. The
    /// whole turns are taken off first (`x - round_even(x)`, exact, within
    /// half a turn), so a large angle keeps its fraction; scaling to radians
    /// first rounds it away. A zero passes unreduced (the sine of -0 is -0).
    /// The sine of a half turn and the cosine of a quarter turn are exactly
    /// +0 on the hardware, where the host's function of the rounded angle
    /// gives about 1e-7. Infinities and NaN give NaN.
    /// shortcut: below 2^-12 turns the hardware scales by a slightly
    /// different constant than 2π (a last-place difference).
    fn trig_turns(&mut self, x: V, cosine: bool) -> V {
        let c = self.cur;
        let zero = self.s.m.f32(0);
        let whole = self.unary(26, x);
        let part = self.s.m.bin(c, Bin::Sub, x, whole);
        let is_zero = self.s.m.cmp(c, pred::OEQ, x, zero);
        let part = self.s.m.select(c, is_zero, x, part);
        let k = self.s.m.f32(TWO_PI.to_bits());
        let angle = self.s.m.bin(c, Bin::Mul, part, k);
        let r = self.unary(if cosine { 12 } else { 13 }, angle);
        let at = if cosine { 0.25f32 } else { 0.5 };
        let at = self.s.m.f32(at.to_bits());
        let size = self.unary(6, part);
        let exact = self.s.m.cmp(c, pred::OEQ, size, at);
        self.s.m.select(c, exact, zero, r)
    }

    /// The high dword of a 32 × 32-bit product.
    fn mul_hi(&mut self, a: V, b: V, signed: bool) -> V {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let ext = if signed { Cast::SExt } else { Cast::ZExt };
        let a = self.s.m.cast(c, ext, a, i64t);
        let b = self.s.m.cast(c, ext, b, i64t);
        let m = self.s.m.bin(c, Bin::Mul, a, b);
        let k32 = self.s.m.int_const(i64t, 32);
        let hi = self.s.m.bin(c, Bin::LShr, m, k32);
        self.s.flags |= flags::INT64;
        self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32)
    }

    /// Emits D3D9-style legacy multiplication (`0 * x = 0`), collapsing to plain
    /// IEEE `FMul` when squaring a single source or permitted by host float flags.
    fn legacy_mul(&mut self, insn: &Inst, a: V, b: V) -> V {
        let c = self.cur;
        let hf = host_float_bits();
        if self.same_fsrc(insn, 0, 1) || (hf & 0x08) != 0 {
            return self.s.m.bin(c, Bin::Mul, a, b);
        }
        let m = self.s.m.bin(c, Bin::Mul, a, b);
        if (hf & 0x02) != 0 {
            let is_finite_normal = |val: V| self.s.m.float_k(val).is_some_and(f32::is_normal);
            if is_finite_normal(a) || is_finite_normal(b) {
                return m;
            }
        }
        let zero = self.s.m.f32(0);
        let az = self.s.m.cmp(c, pred::OEQ, a, zero);
        let bz = self.s.m.cmp(c, pred::OEQ, b, zero);
        let z = self.s.m.bin(c, Bin::Or, az, bz);
        self.s.m.select(c, z, zero, m)
    }

    // ---- lane booleans ----

    /// Evaluates lane predicate `pred_node` in DXIL block `blk`, preferring the
    /// reordered BDD representation when capacity allows.
    fn boolean(&mut self, pred_node: Bool, blk: usize) -> Result<V, Why> {
        let orig_table = &self.x.st.bools;
        if let Some(reord_node) = self.reordered.import(orig_table, pred_node) {
            self.eval_bool_node(reord_node, true, blk)
        } else {
            self.eval_bool_node(pred_node, false, blk)
        }
    }

    /// Recursively emits and memoizes DXIL `i1` code for a BDD node in block `blk`.
    fn eval_bool_node(
        &mut self,
        node_id: Bool,
        from_reordered: bool,
        blk: usize,
    ) -> Result<V, Why> {
        if node_id == Bool::TRUE || node_id == Bool::FALSE {
            return Ok(self.s.m.bool(node_id == Bool::TRUE));
        }
        let cache_key = (blk, from_reordered, node_id);
        if let Some(&cached) = self.bools.get(&cache_key) {
            return Ok(cached);
        }
        let bdd_entry = if from_reordered {
            self.reordered.node(node_id)
        } else {
            self.x.st.bools.node(node_id)
        };
        let (atom, lo_br, hi_br) = bdd_entry.expect("non-constant BDD node");
        let cond = self.atom(atom, blk)?;
        let lowered_v = match (lo_br, hi_br) {
            (Bool::FALSE, Bool::TRUE) => cond,
            (Bool::TRUE, Bool::FALSE) => {
                let k_true = self.s.m.bool(true);
                self.s.m.bin(blk, Bin::Xor, cond, k_true)
            }
            (Bool::FALSE, hi_node) => {
                let hi_val = self.eval_bool_node(hi_node, from_reordered, blk)?;
                self.s.m.bin(blk, Bin::And, cond, hi_val)
            }
            (lo_node, Bool::TRUE) => {
                let lo_val = self.eval_bool_node(lo_node, from_reordered, blk)?;
                self.s.m.bin(blk, Bin::Or, cond, lo_val)
            }
            (lo_node, hi_node) => {
                let lo_val = self.eval_bool_node(lo_node, from_reordered, blk)?;
                let hi_val = self.eval_bool_node(hi_node, from_reordered, blk)?;
                self.s.m.select(blk, cond, hi_val, lo_val)
            }
        };
        self.bools.insert(cache_key, lowered_v);
        Ok(lowered_v)
    }

    fn atom(&mut self, atom: Atom, at: usize) -> Result<V, Why> {
        match atom {
            Atom::Lane(v) => self.lane_bits.get(&v).copied().ok_or_else(|| {
                self.lane_fail
                    .get(&v)
                    .copied()
                    .unwrap_or("a lane mask from a carry")
            }),
            Atom::Uniform(v) => match self.get(v)? {
                Val::Bit(x) => Ok(x),
                Val::I32(x) => {
                    let z = self.s.m.i32(0);
                    Ok(self.s.m.cmp(at, pred::NE, x, z))
                }
                Val::Missing(w) => Err(w),
            },
            Atom::Phi(id) => {
                if let Some(&v) = self.mask_phis.get(&id) {
                    return Ok(v);
                }
                let &(b, i) = self
                    .phi_at
                    .get(&id)
                    .ok_or("a lane-mask join without a phi")?;
                let blk = self.block[b].ok_or("an unreachable join")?;
                let v = self.s.m.phi(blk, self.s.t.i1);
                self.mask_phis.insert(id, v);
                self.pending_masks.push((v, b, i));
                Ok(v)
            }
            // shortcut: "some lane of the quad is set" is taken as true: the
            // lanes it adds only feed derivatives, and exports keep their own
            // masks. Wrong if such a section had a side effect.
            Atom::Quad(_) => Ok(self.s.m.bool(true)),
            Atom::QuadLive(live_val) => self.quad_live(live_val),
            // Under console-lane layout, test this thread's bit directly in the
            // opaque 32/64-bit mask dwords.
            Atom::Opaque(lo_val, hi_val) if self.console_lanes => {
                let read_mask_word = |lower: &mut Self, val: Value| match lower.get(val)? {
                    Val::I32(word) => Ok(word),
                    _ => Err("an opaque lane mask"),
                };
                let lo_word = read_mask_word(self, lo_val)?;
                let hi_word = if self.x.native.wave64 {
                    Some(read_mask_word(self, hi_val)?)
                } else {
                    None
                };
                Ok(self.lane_bit(at, lo_word, hi_word))
            }
            Atom::Constant(k) if self.console_lanes => {
                let lo = self.s.m.i32(k as u32);
                let hi = self.s.m.i32((k >> 32) as u32);
                Ok(self.lane_bit(at, lo, Some(hi)))
            }
            Atom::Opaque(_, _) => Err("an opaque lane mask"),
            Atom::Constant(_) => Err("a constant lane mask"),
        }
    }

    /// Allocates a contiguous 32-thread console lane base (`0, 32, 64, ...`) per
    /// wave32 host wave via an entry-block LDS atomic counter.
    fn wave_base(&mut self) -> Option<V> {
        let slot = self.halves?;
        if let Some(v) = self.wave_base {
            return Some(v);
        }
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let lds = self.s.lds();
        let k = self.s.m.i32(slot);
        let ptr = self.s.m.element(e, lds, k);
        let zero = self.s.m.i32(0);
        self.s.m.store(e, ptr, zero);
        self.group_sync(e);
        let lane = self
            .s
            .op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let first = self.s.m.cmp(e, pred::EQ, lane, zero);
        let k32 = self.s.m.i32(32);
        let wave_step = self.s.m.select(e, first, k32, zero);
        let ptr = self.s.m.element(e, lds, k);
        let old = self.s.m.atomic(e, Rmw::Add, ptr, wave_step);
        let base = self.s.op(
            e,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[old],
        );
        self.s.flags |= flags::WAVE_OPS;
        self.wave_base = Some(base);
        Some(base)
    }

    /// Computes this thread's linear console thread index within the group.
    fn console_thread(&mut self) -> V {
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let lane = self
            .s
            .op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        if let Some(base) = self.wave_base() {
            return self.s.m.bin(e, Bin::Add, base, lane);
        }
        let flat = self.s.op(
            e,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            i32t,
            96,
            &[],
        );
        let first = self.s.op(
            e,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[flat],
        );
        let wave = self.s.wave_size.unwrap_or(32);
        let mask = self.s.m.i32(!(wave - 1));
        let base = self.s.m.bin(e, Bin::And, first, mask);
        self.s.m.bin(e, Bin::Add, base, lane)
    }

    /// Returns this thread's console lane index (`0..63` under split-wave exchange).
    fn console_lane(&mut self) -> V {
        let Some(_) = self.exchange else {
            return self.lane_index();
        };
        if let Some(v) = self.clane {
            return v;
        }
        let e = self.s.entry;
        let f = self.console_thread();
        let k63 = self.s.m.i32(63);
        let cl = self.s.m.bin(e, Bin::And, f, k63);
        self.s.flags |= flags::WAVE_OPS;
        self.clane = Some(cl);
        cl
    }

    /// Emits a threadgroup + TGSM barrier in `dxil_blk` and records its originating IR block.
    fn group_sync(&mut self, dxil_blk: usize) {
        let origin_ir = self.owning_ir_block(dxil_blk);
        self.meets.push(origin_ir);
        let flags_val = self.s.m.i32(MEETING_MODE);
        let ty_void = self.s.t.void;
        self.s.op(
            dxil_blk,
            "barrier",
            Attr::NoDuplicate,
            ty_void,
            80,
            &[flags_val],
        );
    }

    /// Maps a DXIL block back to the IR block that produced it.
    fn owning_ir_block(&self, dxil_blk: usize) -> usize {
        if dxil_blk != self.cur {
            for ir_idx in 0..self.tail.len() {
                if self.tail[ir_idx] == Some(dxil_blk) || self.block[ir_idx] == Some(dxil_blk) {
                    return ir_idx;
                }
            }
        }
        self.cur_ir
    }

    /// `exchange`: each host wave gives `mine` (the same in all its lanes) for its half; both get
    /// (lower half's, upper half's). A group with no upper half gets 0 for it.
    fn exchange_halves(&mut self, at: usize, mine: V) -> (V, V) {
        let Some((slot, small, _)) = self.exchange.as_ref().map(|(a, b, _)| (*a, *b, ())) else {
            let z = self.s.m.i32(0);
            return (mine, z);
        };
        if small {
            let z = self.s.m.i32(0);
            return (mine, z);
        }
        if self.local {
            // each host wave on its own: its half holds `mine`, the other nothing
            let cl = self.console_lane();
            let (k32, z) = (self.s.m.i32(32), self.s.m.i32(0));
            let upper = self.s.m.cmp(at, pred::IUGE, cl, k32);
            let lo = self.s.m.select(at, upper, z, mine);
            let hi = self.s.m.select(at, upper, mine, z);
            return (lo, hi);
        }
        // the pair of dwords of this thread's console wave: its half's, then both
        let pair = self.exchange_pair(slot);
        let cl = self.console_lane();
        let five = self.s.m.i32(5);
        let half = self.s.m.bin(at, Bin::LShr, cl, five);
        let index = self.s.m.bin(at, Bin::Add, pair, half);
        let lds = self.s.lds();
        let ptr = self.s.m.element(at, lds, index);
        self.s.m.store(at, ptr, mine);
        self.group_sync(at);
        let one = self.s.m.i32(1);
        let k1 = self.s.m.bin(at, Bin::Add, pair, one);
        let p0 = self.s.m.element(at, lds, pair);
        let p1 = self.s.m.element(at, lds, k1);
        let lo = self.s.m.load(at, p0);
        let hi = self.s.m.load(at, p1);
        // the slots are written again only after every thread read them
        self.group_sync(at);
        (lo, hi)
    }

    /// The first of the two exchange dwords of this thread's console wave (made in the entry
    /// block): a group of several console waves has a pair for each.
    fn exchange_pair(&mut self, slot: u32) -> V {
        if let Some(v) = self.pair {
            return v;
        }
        let e = self.s.entry;
        let thread = self.console_thread();
        let six = self.s.m.i32(6);
        let wave = self.s.m.bin(e, Bin::LShr, thread, six);
        let shift1 = self.s.m.i32(1);
        let twice = self.s.m.bin(e, Bin::Shl, wave, shift1);
        let base = self.s.m.i32(slot);
        let v = self.s.m.bin(e, Bin::Add, base, twice);
        self.pair = Some(v);
        v
    }

    /// Evaluates whether any lane in the console wave has its bit set in a mask-producing SCC.
    /// Split wave64 shaders exchange half-wave answers through LDS when converged.
    fn scc_some(&mut self, scc: Value) -> Result<V, Why> {
        let &m = self.x.st.scc_some.get(&scc).ok_or(LANE_MASK)?;
        let unexchanged_split = self.halves.is_some() && self.exchange.is_none();
        if !self.console_lanes || self.local || unexchanged_split {
            return Err(LANE_MASK);
        }
        let made = self.def_block.get(&scc).copied();
        let at = match made {
            None => self.s.entry,
            Some(def_b) if def_b == self.cur_ir => self.cur,
            Some(def_b) => self.tail[def_b].ok_or("lane mask written after its consumer")?,
        };
        let bit = self.boolean(m, at)?;
        let (i1t, i32t) = (self.s.t.i1, self.s.t.i32);
        let mut some_active = self
            .s
            .op(at, "waveAnyTrue", Attr::NoUnwind, i1t, 113, &[bit]);
        self.s.flags |= flags::WAVE_OPS;
        let has_upper_half = self.exchange.as_ref().is_some_and(|ex| !ex.1);
        if !has_upper_half {
            return Ok(some_active);
        }
        if !made.is_none_or(|blk| self.all_lanes(blk)) {
            need(made.unwrap_or(0));
            return Err("a lane mask exchanged where not every lane runs");
        }
        some_active = self.s.m.cast(at, Cast::ZExt, some_active, i32t);
        let (lo, hi) = self.exchange_halves(at, some_active);
        let both = self.s.m.bin(at, Bin::Or, lo, hi);
        let z = self.s.m.i32(0);
        Ok(self.s.m.cmp(at, pred::NE, both, z))
    }

    fn wave_wide(&mut self, b: usize, when: Bool) -> Result<V, Why> {
        const WHY: Why = "a wave-wide branch where not every lane runs";
        let any = self
            .x
            .st
            .wave_any
            .get(b)
            .copied()
            .flatten()
            .ok_or("a wave-wide branch on a scalar condition")?;
        if self.exchange.is_none()
            && self.halves.is_none()
            && self.console_lanes
            && self.mask_data == MaskData::Console
        {
            // The host's waves are the console's: the wave's own answer. The lanes that are
            // elsewhere have no bit set, as on the console, so "some lane" needs no one but
            // the lanes here, and "every lane's bit is clear" is true of the others anyway.
            let c = self.cur;
            let mine = self.boolean(when, c)?;
            let i1t = self.s.t.i1;
            self.s.flags |= flags::WAVE_OPS;
            let (name, code) = if any {
                ("waveAnyTrue", 113)
            } else {
                ("waveAllTrue", 114)
            };
            return Ok(self.s.op(c, name, Attr::NoUnwind, i1t, code, &[mine]));
        }
        if self.local || !self.exchange.as_ref().is_some_and(|e| !e.1) {
            return Err(WHY);
        }
        if !self.all_lanes(b) {
            need(b);
            return Err(WHY);
        }
        let c = self.cur;
        let mine = self.boolean(when, c)?;
        // what the halves exchange is "some lane speaks against" either way (for `any`:
        // some lane's `when` holds; else: some lane's does not), so a half with no lane says
        // nothing
        let set = if any {
            mine
        } else {
            let t = self.s.m.bool(true);
            self.s.m.bin(c, Bin::Xor, mine, t)
        };
        let (i1t, i32t) = (self.s.t.i1, self.s.t.i32);
        let some = self
            .s
            .op(c, "waveAnyTrue", Attr::NoUnwind, i1t, 113, &[set]);
        self.s.flags |= flags::WAVE_OPS;
        let some = self.s.m.cast(c, Cast::ZExt, some, i32t);
        let (lo, hi) = self.exchange_halves(c, some);
        let c = self.cur;
        let both = self.s.m.bin(c, Bin::Or, lo, hi);
        let z = self.s.m.i32(0);
        Ok(self
            .s
            .m
            .cmp(c, if any { pred::NE } else { pred::EQ }, both, z))
    }

    /// Returns true if all console wave lanes execute IR block `blk`.
    fn all_lanes(&self, blk: usize) -> bool {
        match &self.exchange {
            Some((_, _, mask)) => mask.get(blk).copied().unwrap_or(false),
            None => true,
        }
    }

    /// Extracts this thread's bit from a 32/64-bit console lane mask.
    fn lane_bit(&mut self, at: usize, lo: V, hi: Option<V>) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let lane = match (&self.exchange, self.halves) {
            (Some(_), _) => self.console_lane(),
            (None, Some(_)) => {
                let flat_thread = self.console_thread();
                let mask63 = self.s.m.i32(63);
                self.s.m.bin(self.s.entry, Bin::And, flat_thread, mask63)
            }
            (None, None) => self.s.op(
                at,
                "waveGetLaneIndex",
                Attr::ReadOnly,
                self.s.t.i32,
                111,
                &[],
            ),
        };
        let (k31, k32, one, z) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(1),
            self.s.m.i32(0),
        );
        let word = match hi {
            Some(hi) => {
                let low = self.s.m.cmp(at, pred::IULT, lane, k32);
                self.s.m.select(at, low, lo, hi)
            }
            None => lo,
        };
        let sh = self.s.m.bin(at, Bin::And, lane, k31);
        let t = self.s.m.bin(at, Bin::LShr, word, sh);
        let t = self.s.m.bin(at, Bin::And, t, one);
        self.s.m.cmp(at, pred::NE, t, z)
    }

    /// Computes the effective per-lane write/store guard at `(blk, idx)`,
    /// conjoining any enclosing stripped-branch survival predicate.
    fn guard(&mut self, blk: usize, idx: usize) -> Result<Option<V>, Why> {
        if self.bypass_exec_guard {
            return Ok(None);
        }
        let base_guard = match self.x.st.guards[blk][idx] {
            Some(pred_bool) => Some(self.boolean(pred_bool, self.cur)?),
            None => None,
        };
        let Some(StrippedWaveState { lane_kept, .. }) = self.gone(blk)? else {
            return Ok(base_guard);
        };
        let Some(g_val) = base_guard else {
            return Ok(Some(lane_kept));
        };
        let key = (self.cur, g_val);
        if let Some(&cached) = self.live_guards.get(&key) {
            return Ok(Some(cached));
        }
        let combined = self.s.m.bin(self.cur, Bin::And, g_val, lane_kept);
        self.live_guards.insert(key, combined);
        Ok(Some(combined))
    }

    /// Resolves enclosing stripped empty-EXEC branch liveness for IR block `blk`.
    fn gone(&mut self, blk: usize) -> Result<Option<StrippedWaveState>, Why> {
        match self.inner.get(blk).copied().flatten() {
            Some(site_idx) => self.materialize_gone_site(site_idx),
            None => Ok(None),
        }
    }

    /// Lazily emits wave-liveness evaluation (wave-local, console-wave, or
    /// threadgroup-wide via LDS consensus) and optional early-return termination
    /// at stripped branch `site_idx`.
    fn materialize_gone_site(&mut self, site_idx: usize) -> Result<Option<StrippedWaveState>, Why> {
        if let Some(&cached) = self.gone.get(&site_idx) {
            return Ok(Some(cached));
        }
        let branch_blk = self.left[site_idx].block;
        let enclosing = self.gone(branch_blk)?;
        let emit_blk =
            self.tail[branch_blk].ok_or("stripped branch lowered after its dominated region")?;
        let &left_pred = self
            .x
            .st
            .left
            .get(&branch_blk)
            .ok_or("stripped branch missing lane mask")?;

        let mut lane_dead = self.boolean(left_pred, emit_blk)?;
        if let Some(outer) = enclosing {
            lane_dead = self.s.m.bin(emit_blk, Bin::Or, lane_dead, outer.lane_left);
        }
        let k_true = self.s.m.bool(true);
        let lane_alive = self.s.m.bin(emit_blk, Bin::Xor, lane_dead, k_true);

        let ty_i1 = self.s.t.i1;
        let mut any_alive = self.s.op(
            emit_blk,
            "waveAnyTrue",
            Attr::NoUnwind,
            ty_i1,
            113,
            &[lane_alive],
        );
        self.s.flags |= flags::WAVE_OPS;

        let converged_at_branch = self.every.as_ref().is_some_and(|flags| flags[branch_blk]);
        let non_pixel_stage = !self.s.pixel;
        let can_early_ret = self.left[site_idx].ends
            && converged_at_branch
            && non_pixel_stage
            && matches!(self.s.m.term(emit_blk), Some(Term::Br(_)));

        if self.ask.contains(&branch_blk)
            && let Some(lds_base) = self.gone_slot
        {
            if !converged_at_branch {
                need(branch_blk);
                return Err("stripped branch precedes barrier outside wave-converged block");
            }
            let total_threads = self.s.threads.map_or(0, |dims| dims[0] * dims[1] * dims[2]);
            let per_console_wave = total_threads > 64
                && total_threads.is_multiple_of(64)
                && (can_early_ret || self.wavewise.contains(&branch_blk));
            let my_lds_slot = match self.strip_wave_slot {
                Some(slot_v) => slot_v,
                None => {
                    let entry_blk = self.s.entry;
                    let flat_id = self.console_thread();
                    let shift5 = self.s.m.i32(5);
                    let host_wave_idx = self.s.m.bin(entry_blk, Bin::LShr, flat_id, shift5);
                    let base_v = self.s.m.i32(lds_base);
                    let slot_v = self.s.m.bin(entry_blk, Bin::Add, base_v, host_wave_idx);
                    self.strip_wave_slot = Some(slot_v);
                    slot_v
                }
            };
            let ty_i32 = self.s.t.i32;
            let lds_arr = self.s.lds();
            let flag_i32 = self.s.m.cast(emit_blk, Cast::ZExt, any_alive, ty_i32);
            let store_ptr = self.s.m.element(emit_blk, lds_arr, my_lds_slot);
            self.s.m.store(emit_blk, store_ptr, flag_i32);
            self.group_sync(emit_blk);

            let mut acc_alive = self.s.m.i32(0);
            if per_console_wave {
                let base_v = self.s.m.i32(lds_base);
                let rel_wave = self.s.m.bin(emit_blk, Bin::Sub, my_lds_slot, base_v);
                let bit0 = self.s.m.i32(1);
                let peer_rel = self.s.m.bin(emit_blk, Bin::Xor, rel_wave, bit0);
                let peer_slot = self.s.m.bin(emit_blk, Bin::Add, base_v, peer_rel);
                for slot_idx in [my_lds_slot, peer_slot] {
                    let load_ptr = self.s.m.element(emit_blk, lds_arr, slot_idx);
                    let val = self.s.m.load(emit_blk, load_ptr);
                    acc_alive = self.s.m.bin(emit_blk, Bin::Or, acc_alive, val);
                }
            } else {
                let wave_count = total_threads.div_ceil(32);
                for w_idx in 0..wave_count {
                    let slot_idx = self.s.m.i32(lds_base + w_idx);
                    let load_ptr = self.s.m.element(emit_blk, lds_arr, slot_idx);
                    let val = self.s.m.load(emit_blk, load_ptr);
                    acc_alive = self.s.m.bin(emit_blk, Bin::Or, acc_alive, val);
                }
            }
            self.group_sync(emit_blk);
            let k_zero = self.s.m.i32(0);
            any_alive = self.s.m.cmp(emit_blk, pred::NE, acc_alive, k_zero);
        }

        let mut wave_dead = self.s.m.bin(emit_blk, Bin::Xor, any_alive, k_true);
        if let Some(outer) = enclosing
            && !outer.early_exit
        {
            wave_dead = self.s.m.bin(emit_blk, Bin::Or, wave_dead, outer.all_dead);
        }
        let wave_alive = self.s.m.bin(emit_blk, Bin::Xor, wave_dead, k_true);

        if can_early_ret && let Some(Term::Br(cont_blk)) = self.s.m.term(emit_blk) {
            let ret_blk = self.s.m.new_block();
            self.s.m.terminate(ret_blk, Term::Ret);
            self.s
                .m
                .terminate(emit_blk, Term::CondBr(wave_dead, ret_blk, cont_blk));
            let k_false = self.s.m.bool(false);
            let state = StrippedWaveState {
                all_dead: k_false,
                any_live: k_true,
                lane_left: lane_dead,
                lane_kept: lane_alive,
                early_exit: true,
            };
            self.gone.insert(site_idx, state);
            return Ok(Some(state));
        }

        let state = StrippedWaveState {
            all_dead: wave_dead,
            any_live: wave_alive,
            lane_left: lane_dead,
            lane_kept: lane_alive,
            early_exit: false,
        };
        self.gone.insert(site_idx, state);
        Ok(Some(state))
    }

    /// Starts a wave-guarded load span if none is currently open.
    fn begin_load_span(&mut self, wave_alive: V) {
        if self.load_span.is_some() {
            return;
        }
        let body_blk = self.s.m.new_block();
        let merge_blk = self.s.m.new_block();
        let entry_blk = self.cur;
        self.s
            .m
            .terminate(entry_blk, Term::CondBr(wave_alive, body_blk, merge_blk));
        self.load_span = Some(GuardedSpan {
            entry_blk,
            join_blk: merge_blk,
            defined: Vec::new(),
        });
        self.cur = body_blk;
    }

    /// Closes an active wave-guarded load span, merging every written SSA value
    /// with its bypass value in the join block.
    fn flush_load_span(&mut self) {
        let Some(active_span) = self.load_span.take() else {
            return;
        };
        let end_blk = self.cur;
        self.s.m.terminate(end_blk, Term::Br(active_span.join_blk));
        self.cur = active_span.join_blk;
        for (ssa_val, bypass_val) in active_span.defined {
            let (body_val, is_bit) = match self.vals.get(&ssa_val) {
                Some(&Val::I32(v)) => (v, false),
                Some(&Val::Bit(v)) => (v, true),
                _ => continue,
            };
            let phi_ty = self.s.m.type_of(body_val);
            let merged_phi = self.s.m.phi(active_span.join_blk, phi_ty);
            self.s.m.set_phi(
                merged_phi,
                vec![(body_val, end_blk), (bypass_val, active_span.entry_blk)],
            );
            let wrapped = if is_bit {
                Val::Bit(merged_phi)
            } else {
                Val::I32(merged_phi)
            };
            self.vals.insert(ssa_val, wrapped);
            self.floats.remove(&ssa_val);
        }
    }

    /// Lowers a single memory load inside a wave-guarded span so inert waves
    /// bypass the memory transaction and preserve prior VGPR contents (or 0 for SGPRs).
    fn lower_in_load_span(
        &mut self,
        insn: &Inst,
        wave_alive: V,
        emit_fn: impl FnOnce(&mut Self) -> Result<(), Why>,
    ) -> Result<(), Why> {
        self.begin_load_span(wave_alive);
        let mut pre_values = Vec::with_capacity(insn.writes.len());
        for &(reg, dst_val) in &insn.writes {
            let prev_ssa = if matches!(reg, Reg::V(_)) {
                insn.read(reg)
            } else {
                None
            };
            let active_span = self.load_span.as_ref().expect("span opened above");
            let fallback = prev_ssa.and_then(|old_v| {
                active_span
                    .defined
                    .iter()
                    .find_map(|&(k, bypass)| (k == old_v).then_some(bypass))
                    .or_else(|| match self.vals.get(&old_v) {
                        Some(&Val::I32(v)) => Some(v),
                        _ => None,
                    })
            });
            pre_values.push((dst_val, fallback));
        }
        let barriers_before = self.meets.len();
        let eval_res = emit_fn(self);
        if self.meets.len() != barriers_before {
            return Err("barrier emitted inside wave-skipped load span");
        }
        for (dst_val, fallback) in pre_values {
            let bypass_v = match self.vals.get(&dst_val) {
                Some(Val::Bit(_)) => self.s.m.bool(false),
                Some(Val::I32(_)) => fallback.unwrap_or_else(|| self.s.m.i32(0)),
                _ => continue,
            };
            if let Some(active_span) = self.load_span.as_mut() {
                active_span.defined.push((dst_val, bypass_v));
            }
        }
        eval_res
    }

    /// Post-lowering verification and refinement pass for stripped empty-EXEC
    /// branches: detects revived lanes, upgrades barrier-containing regions to
    /// group consensus (`Ask`), locks divergent loop exits, and promotes steady
    /// regions to per-console-wave consensus.
    fn finalize_stripped_branches(&mut self) -> Result<(), Stop> {
        let site_count = self.left.len();
        if site_count == 0 {
            return Ok(());
        }
        let program = self.x.p;
        let block_pc = |blk: usize| {
            program.blocks[blk]
                .insts
                .last()
                .map_or(program.blocks[blk].offset, |insn| insn.machine.offset)
        };
        for stripped in self.left {
            let has_revival = self.x.st.revived.iter().any(|&(rb, ri)| {
                stripped.region[rb]
                    && !self.sections.get(&rb).is_some_and(|secs| {
                        secs.iter().any(|(&start, sec)| ri >= start && ri < sec.end)
                    })
            });
            if has_revival || self.x.st.leaks.contains(&stripped.block) {
                return Err(unsupported(
                    block_pc(stripped.block),
                    "stripped branch region revives masked lanes",
                ));
            }
        }

        // Fixed-point closure: any stripped branch whose region contains a barrier
        // (including newly promoted consensus barriers) must itself query the group.
        let mut promote_ask = Vec::new();
        loop {
            let prev_len = promote_ask.len();
            for (idx, stripped) in self.left.iter().enumerate() {
                if !self.gone.contains_key(&idx)
                    || self.ask.contains(&stripped.block)
                    || promote_ask.contains(&stripped.block)
                {
                    continue;
                }
                let hits_barrier = self
                    .meets
                    .iter()
                    .chain(&promote_ask)
                    .any(|&meet_blk| stripped.region[meet_blk]);
                if hits_barrier {
                    promote_ask.push(stripped.block);
                }
            }
            if promote_ask.len() == prev_len {
                break;
            }
        }

        let lockstep_needed: Vec<usize> = (0..site_count)
            .filter(|&idx| {
                self.gone.contains_key(&idx) && self.alone(idx) && !self.steady(idx, &promote_ask)
            })
            .map(|idx| self.left[idx].block)
            .collect();
        if !promote_ask.is_empty() || !lockstep_needed.is_empty() {
            return Err(Stop::Ask(StrippedAsk {
                group: promote_ask,
                loops: lockstep_needed,
                wavewise: Vec::new(),
            }));
        }

        let total_threads = self.s.threads.map_or(0, |dims| dims[0] * dims[1] * dims[2]);
        let can_wavewise = total_threads > 64 && total_threads.is_multiple_of(64);
        let promote_wavewise: Vec<usize> = if can_wavewise {
            (0..site_count)
                .filter(|&idx| {
                    let blk = self.left[idx].block;
                    self.gone.contains_key(&idx)
                        && self.ask.contains(&blk)
                        && !self.wavewise.contains(&blk)
                        && self.steady(idx, &[])
                })
                .map(|idx| self.left[idx].block)
                .collect()
        } else {
            Vec::new()
        };
        if promote_wavewise.is_empty() {
            Ok(())
        } else {
            Err(Stop::Ask(StrippedAsk {
                group: Vec::new(),
                loops: Vec::new(),
                wavewise: promote_wavewise,
            }))
        }
    }

    /// Returns whether inactive lanes at stripped branch `site_idx` may exit
    /// inner loops independently without waiting for wave lockstep.
    fn alone(&self, site_idx: usize) -> bool {
        !self.console_lanes && !self.together.contains(&self.left[site_idx].block)
    }

    /// Checks whether every barrier inside stripped branch `site_idx`'s region
    /// is non-looping and post-dominates region entry (executed exactly once).
    fn steady(&self, site_idx: usize, extra_meets: &[usize]) -> bool {
        let program = self.x.p;
        let blk_count = program.blocks.len();
        let site = &self.left[site_idx];
        let Exit::Jump(region_entry) = program.blocks[site.block].exit else {
            return false;
        };
        let region_barriers: Vec<usize> = self
            .meets
            .iter()
            .chain(extra_meets)
            .copied()
            .filter(|&blk| site.region[blk])
            .collect();

        for &barrier_blk in &region_barriers {
            // Reject if `barrier_blk` can reach itself inside the region (inside a loop).
            let mut visited = vec![false; blk_count];
            let mut work: Vec<usize> = program.blocks[barrier_blk].exit.successors().collect();
            while let Some(cur) = work.pop() {
                if cur == barrier_blk {
                    return false;
                }
                if visited[cur] || !site.region[cur] {
                    continue;
                }
                visited[cur] = true;
                work.extend(program.blocks[cur].exit.successors());
            }
            // Reject if any path from `region_entry` leaves the region bypassing `barrier_blk`.
            visited.fill(false);
            work.clear();
            work.push(region_entry);
            while let Some(cur) = work.pop() {
                if cur == barrier_blk || visited[cur] {
                    continue;
                }
                let succs = program.blocks[cur].exit.successors();
                if !site.region[cur] || succs.is_empty() {
                    return false;
                }
                visited[cur] = true;
                work.extend(succs);
            }
        }
        true
    }

    // ---- results ----

    fn set(&mut self, v: Option<Value>, val: Val) {
        if let Some(v) = v {
            self.vals.insert(v, val);
        }
    }

    /// Writes VGPR `reg` (or the SGPR of a lane read), under `guard`.
    fn write(&mut self, inst: &Inst, reg: Reg, x: V, guard: Option<V>) {
        let x = match (Self::sdwa_dst(inst), reg) {
            (Some((sel, unused)), Reg::V(_)) => self.place_bits(inst, reg, x, sel, unused),
            _ => x,
        };
        self.write_placed(inst, reg, x, guard);
    }

    /// Writes a post-SDWA dword into `reg`, preserving inactive-lane register values
    /// via `select` when guarded and mirroring into `free` when lowering scalar-only ops.
    fn write_placed(&mut self, insn: &Inst, reg: Reg, val: V, guard: Option<V>) {
        let Some(dst_ssa) = insn.write(reg) else {
            return;
        };
        let was_free_mode = std::mem::replace(&mut self.broadcast_free_active, false);
        if was_free_mode && matches!(reg, Reg::V(_)) {
            self.free.insert(dst_ssa, val);
        }
        let final_val = match (guard, reg) {
            (Some(cond), Reg::V(_)) => {
                let prev_val = self.kept(insn, reg, false);
                self.s.m.select(self.cur, cond, val, prev_val)
            }
            _ => val,
        };
        self.broadcast_free_active = was_free_mode;
        self.vals.insert(dst_ssa, Val::I32(final_val));
    }

    /// Reads the prior value of VGPR `reg` preserved by inactive lanes under a guard,
    /// falling back to 0 without tainting unconsumed phis in `read_phis`.
    fn kept(&mut self, insn: &Inst, reg: Reg, as_float: bool) -> V {
        let prev_ssa = insn.read(reg);
        let already_read = prev_ssa.is_some_and(|v| self.read_phis.contains(&v));
        let loaded = prev_ssa.and_then(|v| {
            if as_float {
                self.float_of(v).ok()
            } else {
                self.i32_of(v).ok()
            }
        });
        let result = loaded.unwrap_or_else(|| {
            if as_float {
                self.s.m.f32(0)
            } else {
                self.s.m.i32(0)
            }
        });
        if !already_read && let Some(v) = prev_ssa {
            self.read_phis.remove(&v);
        }
        result
    }

    /// The SDWA destination selection: a byte or word, and what the other
    /// bits get (0 zeros, 1 the sign above the field, 2 the old bits).
    fn sdwa_dst(inst: &Inst) -> Option<(u8, u8)> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        let s = v.sdwa?;
        (s.dst_sel < 6).then_some((s.dst_sel, s.dst_unused))
    }

    /// The low byte or word of `x` placed at `sel` in VGPR `reg`.
    fn place_bits(&mut self, inst: &Inst, reg: Reg, x: V, sel: u8, unused: u8) -> V {
        let c = self.cur;
        let (width, at) = if sel < 4 {
            (8u32, 8 * u32::from(sel))
        } else {
            (16, 16 * u32::from(sel - 4))
        };
        let left = self.s.m.i32(32 - width);
        let t = self.s.m.bin(c, Bin::Shl, x, left);
        let right = self.s.m.i32(32 - width - at);
        if unused == 1 {
            // Bits below the field shift in as zeros.
            return self.s.m.bin(c, Bin::AShr, t, right);
        }
        let field = self.s.m.bin(c, Bin::LShr, t, right);
        if unused != 2 {
            return field;
        }
        let old = match inst.read(reg).map(|o| self.i32_of(o)) {
            Some(Ok(o)) => o,
            _ => self.s.m.i32(0),
        };
        let keep = self.s.m.i32(!((((1u64 << width) - 1) as u32) << at));
        let old = self.s.m.bin(c, Bin::And, old, keep);
        self.s.m.bin(c, Bin::Or, old, field)
    }

    fn write_f(&mut self, inst: &Inst, f: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let mut f = f;
        match v.omod {
            0 => {}
            k => {
                let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(k)];
                let c = self.s.m.f32(factor.to_bits());
                f = self.s.m.bin(self.cur, Bin::Mul, f, c);
            }
        }
        if v.clamp {
            f = self.unary(7, f);
        }
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a float result outside a VGPR");
        };
        let dst_reg = Reg::V(reg);
        let has_sdwa = Self::sdwa_dst(inst).is_some();
        match (guard, has_sdwa, inst.write(dst_reg)) {
            (None, false, Some(dst_ssa)) => {
                let bits = self.as_int(f);
                self.write(inst, dst_reg, bits, None);
                self.floats.insert(dst_ssa, f);
            }
            // Select directly in `f32` under a guard to eliminate redundant float/int
            // bitcasts for subsequent float consumers (unused `i32` bitcast is DCE'd).
            (Some(cond), false, Some(dst_ssa)) => {
                let was_free = std::mem::replace(&mut self.broadcast_free_active, false);
                if was_free {
                    let unmasked_bits = self.as_int(f);
                    self.free.insert(dst_ssa, unmasked_bits);
                }
                let prev_f = self.kept(inst, dst_reg, true);
                let merged_f = self.s.m.select(self.cur, cond, f, prev_f);
                let merged_bits = self.as_int(merged_f);
                self.broadcast_free_active = was_free;
                self.vals.insert(dst_ssa, Val::I32(merged_bits));
                self.floats.insert(dst_ssa, merged_f);
            }
            _ => {
                let bits = self.as_int(f);
                self.write(inst, dst_reg, bits, guard);
            }
        }
        Ok(())
    }

    fn write_i(&mut self, inst: &Inst, x: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.clamp || v.omod != 0 {
            return Err("integer output modifiers");
        }
        match v.dst {
            Some(Operand::Vector { reg, .. }) => self.write(inst, Reg::V(reg), x, guard),
            Some(Operand::Scalar { code, .. }) => self.write(inst, Reg::S(code), x, None),
            _ => return Err("a result without a register"),
        }
        Ok(())
    }

    /// Starts code only the lanes where `guard` holds run (a store under a
    /// lane guard): returns where it started and the join block.
    fn begin_guarded(&mut self, guard: Option<V>) -> Option<(usize, usize)> {
        let g = guard?;
        let (then, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(self.cur, Term::CondBr(g, then, join));
        let head = self.cur;
        self.cur = then;
        Some((head, join))
    }

    /// Ends guarded code; each (value inside, value outside) becomes a phi.
    fn end_guarded(&mut self, at: Option<(usize, usize)>, values: &[(V, V)]) -> Vec<V> {
        let Some((head, join)) = at else {
            return values.iter().map(|v| v.0).collect();
        };
        let then = self.cur;
        self.s.m.terminate(then, Term::Br(join));
        self.cur = join;
        values
            .iter()
            .map(|&(inside, outside)| {
                let ty = self.s.m.type_of(inside);
                let phi = self.s.m.phi(join, ty);
                self.s.m.set_phi(phi, vec![(inside, then), (outside, head)]);
                phi
            })
            .collect()
    }

    /// Code that depends on the lane layout: wave operations, and in compute
    /// the console's wave size (lanes are thread ids in group order there).
    /// Pixel lanes match only within a quad.
    fn cross_lane(&mut self, quad: bool) -> Result<(), Why> {
        if self.s.mesh.is_some() {
            // shortcut: no wave size for mesh shaders in SM 6.6, so host
            // lanes cannot follow the console's; emulate through group-shared
            // memory if mesh programs turn out to need these.
            return Err("a cross-lane operation in a mesh shader");
        }
        if self.s.threads.is_none() && !(quad && self.s.pixel) {
            return Err("a cross-lane operation outside compute");
        }
        debug_assert!(self.s.threads.is_none() || self.console_lanes);
        self.s.flags |= flags::WAVE_OPS;
        Ok(())
    }

    /// Computes component `c` of the threadgroup thread ID, remapping flat IDs
    /// to align host lane indices with console lanes when cross-lane ops are used.
    fn thread_id(&mut self, c: u8) -> Val {
        let flattened = self.s.flat_group();
        if !self.console_lanes && !flattened {
            return self.compute_id("threadIdInGroup.i32", 95, c);
        }
        let [gx, gy, _] = self.s.threads.expect("compute");
        let entry_blk = self.s.entry;
        let ty_i32 = self.s.t.i32;
        if !self.console_lanes {
            let flat_id = self.s.op(
                entry_blk,
                "flattenedThreadIdInGroup.i32",
                Attr::ReadNone,
                ty_i32,
                96,
                &[],
            );
            let (kx, ky, kxy) = (self.s.m.i32(gx), self.s.m.i32(gy), self.s.m.i32(gx * gy));
            return Val::I32(match c {
                0 => self.s.m.bin(entry_blk, Bin::URem, flat_id, kx),
                1 => {
                    let row = self.s.m.bin(entry_blk, Bin::UDiv, flat_id, kx);
                    self.s.m.bin(entry_blk, Bin::URem, row, ky)
                }
                _ => self.s.m.bin(entry_blk, Bin::UDiv, flat_id, kxy),
            });
        }
        if let Some(_) = self.halves {
            let f = self.console_thread();
            self.s.flags |= flags::WAVE_OPS;
            let (kx, ky, kxy) = (self.s.m.i32(gx), self.s.m.i32(gy), self.s.m.i32(gx * gy));
            return Val::I32(match c {
                0 => self.s.m.bin(entry_blk, Bin::URem, f, kx),
                1 => {
                    let row = self.s.m.bin(entry_blk, Bin::UDiv, f, kx);
                    self.s.m.bin(entry_blk, Bin::URem, row, ky)
                }
                _ => self.s.m.bin(entry_blk, Bin::UDiv, f, kxy),
            });
        }
        let flat = self.s.op(
            entry_blk,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            ty_i32,
            96,
            &[],
        );
        let first = self.s.op(
            entry_blk,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            ty_i32,
            118,
            &[flat],
        );
        let wave = self.s.wave_size.expect("set with console lanes");
        let mask = self.s.m.i32(!(wave - 1));
        let base = self.s.m.bin(entry_blk, Bin::And, first, mask);
        let lane = self.lane_index();
        let f = self.s.m.bin(entry_blk, Bin::Add, base, lane);
        self.s.flags |= flags::WAVE_OPS;
        let (kx, ky, kxy) = (self.s.m.i32(gx), self.s.m.i32(gy), self.s.m.i32(gx * gy));
        Val::I32(match c {
            0 => self.s.m.bin(entry_blk, Bin::URem, f, kx),
            1 => {
                let row = self.s.m.bin(entry_blk, Bin::UDiv, f, kx);
                self.s.m.bin(entry_blk, Bin::URem, row, ky)
            }
            _ => self.s.m.bin(entry_blk, Bin::UDiv, f, kxy),
        })
    }

    /// Mesh: the counts and the primitives no lane exports. The console's
    /// counts come from one lane's allocation request, which DXIL cannot
    /// express (one call, dominating every output write).
    // shortcut: the counts are the declared maxima and each lane first culls
    // its primitive (all indices 0, zero area), so primitives past the
    // program's count are culled and vertices past it unused; this costs
    // the host the unused vertex and primitive slots. Pass the program's own
    // counts if that shows in frame time.
    fn mesh_prologue(&mut self, mut mesh: super::shader::Mesh) -> Result<(), Why> {
        let threads = self.s.threads.expect("mesh")[0];
        if mesh.topology != 2 {
            return Err("a mesh shader not drawing triangles");
        }
        if threads > 128 || mesh.max_vertices > 256 || mesh.max_primitives > 256 {
            return Err("a mesh shader beyond the host's limits");
        }
        // D3D12 caps the outputs of the declared maxima at 32 KiB. Lane n
        // writes only vertex n and primitive n, so maxima past the lanes are
        // never reached: they come down to the lane count when the outputs
        // do not fit.
        use super::container::{MESH_OUTPUT_LIMIT, mesh_output_bytes};
        let fits = |m: super::shader::Mesh| {
            mesh_output_bytes(
                &self.s.outputs,
                &self.s.prims,
                m.max_vertices,
                m.max_primitives,
            ) <= MESH_OUTPUT_LIMIT
        };
        let needs_check = !fits(mesh);
        if needs_check {
            mesh.max_vertices = mesh.max_vertices.min(threads);
            mesh.max_primitives = mesh.max_primitives.min(threads);
            // shortcut: outputs past the cap even at the lane count are
            // still emitted with the lower maxima (drivers take them);
            // refuse them here if one hangs.
            self.s.mesh = Some(mesh);
        }
        // Always materialize `flat` in the entry block so it dominates every mesh export.
        let _ = self.mesh_thread();
        if self.dyn_mesh.is_some() {
            return Ok(());
        }
        self.emit_static_mesh_counts(mesh);
        Ok(())
    }

    /// Emits fixed-maximum `setMeshOutputCounts(max_v, max_p)` plus the multi-pass
    /// pre-cull `emitIndices(i, 0, 0, 0)` loop in `self.cur`.
    fn emit_static_mesh_counts(&mut self, mesh: super::shader::Mesh) {
        let threads = self.s.threads.expect("mesh")[0];
        let c = self.cur;
        let void = self.s.t.void;
        let (v, p) = (
            self.s.m.i32(mesh.max_vertices),
            self.s.m.i32(mesh.max_primitives),
        );
        self.s
            .op(c, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[v, p]);
        let flat = self.mesh_thread();
        let z = self.s.m.i32(0);
        // Every primitive of the declared count starts culled, also those
        // past the lanes (a count of 256 with 128 lanes): lane n culls
        // primitives n, n + lanes, ... The host draws all it was promised,
        // and one never written has whatever indices its memory held: long
        // triangles over the whole target, each pixel of them shaded.
        let passes = mesh.max_primitives.div_ceil(threads.max(1));
        for pass in 0..passes {
            let index = if pass == 0 {
                flat
            } else {
                let past = self.s.m.i32(pass * threads);
                self.s.m.bin(self.cur, Bin::Add, flat, past)
            };
            let guard = ((pass + 1) * threads > mesh.max_primitives)
                .then(|| self.s.m.cmp(self.cur, pred::IULT, index, p));
            let at = self.begin_guarded(guard);
            self.s.op(
                self.cur,
                "emitIndices",
                Attr::NoUnwind,
                void,
                169,
                &[index, z, z, z],
            );
            self.end_guarded(at, &[]);
        }
    }

    /// Resolves a dynamic mesh count source to an `i32` DXIL value, returning `None`
    /// only on unexpected `Val::Missing` (which triggers a safe static fallback).
    fn resolve_mesh_count(&mut self, src: mesh_dynamic::CountSource) -> Option<V> {
        match src {
            mesh_dynamic::CountSource::Const(k) => Some(self.s.m.i32(k)),
            mesh_dynamic::CountSource::Value(v) => match self.get(v).ok()? {
                Val::I32(x) => Some(x),
                Val::Bit(x) => Some(self.s.m.cast(self.cur, Cast::ZExt, x, self.s.t.i32)),
                Val::Missing(_) => None,
            },
            mesh_dynamic::CountSource::Packed { m0, shift } => {
                let raw = match self.get(m0).ok()? {
                    Val::I32(x) => x,
                    Val::Bit(x) => self.s.m.cast(self.cur, Cast::ZExt, x, self.s.t.i32),
                    Val::Missing(_) => return None,
                };
                let c = self.cur;
                let shifted = if shift != 0 {
                    let sh = self.s.m.i32(shift);
                    self.s.m.bin(c, Bin::LShr, raw, sh)
                } else {
                    raw
                };
                let mask = self.s.m.i32(0xFFF);
                Some(self.s.m.bin(c, Bin::And, shifted, mask))
            }
        }
    }

    /// Emits dynamic `setMeshOutputCounts(clamped_v, clamped_p)` at the proven uniform
    /// point and optionally a single dynamic pre-cull pass when total coverage is unproven.
    fn emit_dynamic_mesh_counts(&mut self) -> Result<(), Why> {
        if self.dyn_mesh_emitted {
            return Ok(());
        }
        self.dyn_mesh_emitted = true;
        let Some(mesh) = self.s.mesh else {
            return Ok(());
        };
        let Some((verts_src, prims_src, pre_cull)) = self
            .dyn_mesh
            .as_ref()
            .map(|plan| (plan.verts, plan.prims, plan.pre_cull))
        else {
            return Ok(());
        };
        let (Some(raw_v), Some(raw_p)) = (
            self.resolve_mesh_count(verts_src),
            self.resolve_mesh_count(prims_src),
        ) else {
            // Defense-in-depth: never fail a mesh shader whose dynamic count lowered to Missing.
            self.dyn_mesh = None;
            self.dyn_mesh_counts = None;
            self.emit_static_mesh_counts(mesh);
            return Ok(());
        };

        let threads = self.s.threads.expect("mesh")[0];
        let max_v = mesh.max_vertices.min(threads);
        let max_p = mesh.max_primitives.min(threads);
        let c = self.cur;
        let i32t = self.s.t.i32;
        let void = self.s.t.void;
        let z = self.s.m.i32(0);

        let clamped_v = match verts_src {
            mesh_dynamic::CountSource::Const(kv) => self.s.m.i32(kv.min(max_v)),
            _ => {
                let lim_v = self.s.m.i32(max_v);
                self.s
                    .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[raw_v, lim_v])
            }
        };
        let clamped_p = match (verts_src, prims_src) {
            (mesh_dynamic::CountSource::Const(kv), mesh_dynamic::CountSource::Const(kp)) => self
                .s
                .m
                .i32(if kv.min(max_v) == 0 { 0 } else { kp.min(max_p) }),
            _ => {
                let lim_p = self.s.m.i32(max_p);
                let p_min = match prims_src {
                    mesh_dynamic::CountSource::Const(kp) => self.s.m.i32(kp.min(max_p)),
                    _ => self
                        .s
                        .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[raw_p, lim_p]),
                };
                let v_is_zero = self.s.m.cmp(c, pred::EQ, clamped_v, z);
                self.s.m.select(c, v_is_zero, z, p_min)
            }
        };

        self.s.op(
            c,
            "setMeshOutputCounts",
            Attr::NoUnwind,
            void,
            168,
            &[clamped_v, clamped_p],
        );
        self.dyn_mesh_counts = Some((clamped_v, clamped_p));

        if pre_cull == mesh_dynamic::PreCullMode::DynamicOnce {
            let flat = self.mesh_thread();
            let in_p = self.s.m.cmp(self.cur, pred::IULT, flat, clamped_p);
            let at = self.begin_guarded(Some(in_p));
            self.s.op(
                self.cur,
                "emitIndices",
                Attr::NoUnwind,
                void,
                169,
                &[flat, z, z, z],
            );
            self.end_guarded(at, &[]);
        }
        Ok(())
    }

    /// Mesh: the thread's index in the group, which is its vertex and
    /// primitive index.
    fn mesh_thread(&mut self) -> V {
        if let Some(f) = self.flat {
            return f;
        }
        let e = self.s.entry;
        let f = self.s.op(
            e,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            self.s.t.i32,
            96,
            &[],
        );
        self.flat = Some(f);
        f
    }

    /// The console wave size.
    fn wave(&self) -> u32 {
        if self.x.native.wave64 { 64 } else { 32 }
    }

    fn lane_index(&mut self) -> V {
        if self.s.mesh.is_some() {
            // The console's lane: mesh code reads no other lanes, so host
            // waves need not match the console's.
            let f = self.mesh_thread();
            let m = self.s.m.i32(self.wave() - 1);
            return self.s.m.bin(self.s.entry, Bin::And, f, m);
        }
        self.s.op(
            self.cur,
            "waveGetLaneIndex",
            Attr::ReadOnly,
            self.s.t.i32,
            111,
            &[],
        )
    }

    /// Dynamic intra-quad lane read via 4 constant `quadReadLaneAt` selects.
    fn quad_pick(&mut self, val: V, lane_idx: V) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let blk = self.cur;
        let ty_i32 = self.s.t.i32;
        let mask3 = self.s.m.i32(3);
        let target_q = self.s.m.bin(blk, Bin::And, lane_idx, mask3);
        let mut selected = val;
        for q_idx in 0..4u32 {
            let k_q = self.s.m.i32(q_idx);
            let fetched = self.s.op(
                blk,
                "quadReadLaneAt.i32",
                Attr::NoUnwind,
                ty_i32,
                122,
                &[val, k_q],
            );
            let matches = self.s.m.cmp(blk, pred::EQ, target_q, k_q);
            selected = self.s.m.select(blk, matches, fetched, selected);
        }
        selected
    }

    /// Lowers a fixed 4-lane pixel quad permutation using `quadReadLaneAt`
    /// (broadcast), `quadOp` (uniform XOR swap), or a `pixel_quad_lane` mux.
    /// Quad intrinsics safely read helper pixels on PC GPUs.
    fn quad_read(&mut self, val: V, lane_map: [u32; 4]) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let blk = self.cur;
        let ty_i32 = self.s.t.i32;
        if lane_map[1] == lane_map[0] && lane_map[2] == lane_map[0] && lane_map[3] == lane_map[0] {
            let lane_k = self.s.m.i32(lane_map[0]);
            return self.s.op(
                blk,
                "quadReadLaneAt.i32",
                Attr::NoUnwind,
                ty_i32,
                122,
                &[val, lane_k],
            );
        }
        // XOR delta for each quad lane: 0 = self, 1 = swapX, 2 = swapY, 3 = swapDiag.
        let deltas = [
            lane_map[0] ^ 0,
            lane_map[1] ^ 1,
            lane_map[2] ^ 2,
            lane_map[3] ^ 3,
        ];
        let mut swapped = [None; 4];
        swapped[0] = Some(val);
        for &delta in &deltas {
            let slot = delta as usize;
            if swapped[slot].is_none() {
                let op_id = self.s.m.i8((delta - 1) as u8);
                swapped[slot] = Some(self.s.op(
                    blk,
                    "quadOp.i32",
                    Attr::NoUnwind,
                    ty_i32,
                    123,
                    &[val, op_id],
                ));
            }
        }
        if deltas[1] == deltas[0] && deltas[2] == deltas[0] && deltas[3] == deltas[0] {
            return swapped[deltas[0] as usize].expect("populated above");
        }
        let quad_lane = self.pixel_quad_lane();
        let mut muxed = swapped[deltas[0] as usize].expect("populated above");
        for lane_i in 1..4u32 {
            let d = deltas[lane_i as usize];
            if d != deltas[0] {
                let k_lane = self.s.m.i32(lane_i);
                let eq_lane = self.s.m.cmp(blk, pred::EQ, quad_lane, k_lane);
                let cand = swapped[d as usize].expect("populated above");
                muxed = self.s.m.select(blk, eq_lane, cand, muxed);
            }
        }
        muxed
    }

    /// Reads quad sibling lanes `(0, 1, 2)` of `ssa_val` for compute implicit-derivative
    /// sampling, hoisting the wave reads to the defining block when the current block is divergent.
    fn quad_lanes(&mut self, ssa_val: Value, cur_val: V) -> [V; 3] {
        self.s.flags |= flags::WAVE_OPS;
        let conv_flags = self
            .cs_quad_converged
            .get_or_insert_with(|| all_lane_blocks(self.x.st))
            .clone();
        let is_converged = |blk: usize| {
            conv_flags
                .as_ref()
                .is_some_and(|m| m.get(blk).copied().unwrap_or(false))
        };
        let mut emit_blk = if is_converged(self.cur_ir) {
            self.cur
        } else {
            match self.def_block.get(&ssa_val).copied() {
                None => self.s.entry,
                Some(def_b) if is_converged(def_b) => self.tail[def_b].unwrap_or(self.cur),
                _ => self.cur,
            }
        };
        let ty_i32 = self.s.t.i32;
        let src_val = if emit_blk == self.cur {
            cur_val
        } else {
            match self.vals.get(&ssa_val) {
                Some(&Val::I32(v)) => v,
                Some(&Val::Bit(b)) => self.s.m.cast(emit_blk, Cast::ZExt, b, ty_i32),
                _ => {
                    emit_blk = self.cur;
                    cur_val
                }
            }
        };
        let lane_id = self.s.op(
            emit_blk,
            "waveGetLaneIndex",
            Attr::ReadOnly,
            ty_i32,
            111,
            &[],
        );
        let quad_mask = self.s.m.i32(!3u32);
        let quad_base = self.s.m.bin(emit_blk, Bin::And, lane_id, quad_mask);
        let mut siblings = [src_val; 3];
        for lane_off in 0..3u32 {
            let target_lane = if lane_off == 0 {
                quad_base
            } else {
                let k_off = self.s.m.i32(lane_off);
                self.s.m.bin(emit_blk, Bin::Or, quad_base, k_off)
            };
            siblings[lane_off as usize] = self.s.op(
                emit_blk,
                "waveReadLaneAt.i32",
                Attr::NoUnwind,
                ty_i32,
                117,
                &[src_val, target_lane],
            );
        }
        siblings
    }

    /// Determines this pixel lane's index (`0..3`) within its 2x2 quad in the entry block.
    fn pixel_quad_lane(&mut self) -> V {
        if let Some(lane_v) = self.quad_lane_id {
            return lane_v;
        }
        let entry_blk = self.s.entry;
        let ty_i32 = self.s.t.i32;
        let my_lane = self.s.op(
            entry_blk,
            "waveGetLaneIndex",
            Attr::ReadOnly,
            ty_i32,
            111,
            &[],
        );
        let mut q_pos = self.s.m.i32(0);
        for candidate in 1..4u32 {
            let k_cand = self.s.m.i32(candidate);
            let peer_lane = self.s.op(
                entry_blk,
                "quadReadLaneAt.i32",
                Attr::NoUnwind,
                ty_i32,
                122,
                &[my_lane, k_cand],
            );
            let is_match = self.s.m.cmp(entry_blk, pred::EQ, peer_lane, my_lane);
            q_pos = self.s.m.select(entry_blk, is_match, k_cand, q_pos);
        }
        self.quad_lane_id = Some(q_pos);
        q_pos
    }

    /// Evaluates whole-quad survival (`Atom::QuadLive`) at a pixel kill branch so
    /// dead quads can exit early without breaking derivative quad convergence.
    fn quad_live(&mut self, live_ssa: Value) -> Result<V, Why> {
        if let Some(&cached) = self.quad_live.get(&live_ssa) {
            return Ok(cached);
        }
        let k_true = self.s.m.bool(true);
        if !self.s.pixel || self.def_block.get(&live_ssa).copied() != Some(self.cur_ir) {
            return Ok(k_true);
        }
        let quad_conv = self
            .quad_converged
            .get_or_insert_with(|| quad_blocks(self.x.st));
        let live_bool = self.x.st.masks.get(&live_ssa).copied();
        let can_query_quad = quad_conv.as_ref().is_some_and(|flags| flags[self.cur_ir]);
        let Some(live_pred) = live_bool.filter(|_| can_query_quad) else {
            if self.quad_live_on.insert(live_ssa) {
                LIVE_QUADS.with(|cell| {
                    let [ok_cnt, skip_cnt] = cell.get();
                    cell.set([ok_cnt, skip_cnt + 1]);
                });
            }
            return Ok(k_true);
        };
        let cur_b = self.cur;
        let lane_pred = self.boolean(live_pred, cur_b)?;
        self.s.flags |= flags::WAVE_OPS;
        let is_helper = self.s.op(
            cur_b,
            "isHelperLane.i1",
            Attr::ReadOnly,
            self.s.t.i1,
            221,
            &[],
        );
        let real_pixel = self.s.m.bin(cur_b, Bin::Xor, is_helper, k_true);
        let live_real = self.s.m.bin(cur_b, Bin::And, lane_pred, real_pixel);
        let live_i32 = self.s.m.cast(cur_b, Cast::ZExt, live_real, self.s.t.i32);
        let mut quad_any = live_i32;
        for q_lane in 0..4u32 {
            let k_lane = self.s.m.i32(q_lane);
            let peer = self.s.op(
                cur_b,
                "quadReadLaneAt.i32",
                Attr::NoUnwind,
                self.s.t.i32,
                122,
                &[live_i32, k_lane],
            );
            quad_any = self.s.m.bin(cur_b, Bin::Or, quad_any, peer);
        }
        let k_zero = self.s.m.i32(0);
        let has_live_pixel = self.s.m.cmp(cur_b, pred::NE, quad_any, k_zero);
        LIVE_QUADS.with(|cell| {
            let [ok_cnt, skip_cnt] = cell.get();
            cell.set([ok_cnt + 1, skip_cnt]);
        });
        self.quad_live.insert(live_ssa, has_live_pixel);
        Ok(has_live_pixel)
    }

    /// In pixel shaders, returns a helper lane's own value for `v_readfirstlane_b32`
    /// so waterfall loops exit immediately once only helper pixels remain active
    /// (avoiding host `WaveReadLaneFirst` helper-lane exclusion hangs).
    fn helper_reads_own(&mut self, own_val: V, first_val: V) -> V {
        if !self.s.pixel {
            return first_val;
        }
        let blk = self.cur;
        let is_helper = self.s.op(
            blk,
            "isHelperLane.i1",
            Attr::ReadOnly,
            self.s.t.i1,
            221,
            &[],
        );
        self.s.m.select(blk, is_helper, own_val, first_val)
    }

    /// Reads `x` from the lowest active guarded lane in the host wave, returning `(value, any_active)`.
    fn first_lane(&mut self, x: V, guard: Option<V>) -> (V, V) {
        let c = self.cur;
        let i32t = self.s.t.i32;
        self.s.flags |= flags::WAVE_OPS;
        let first = self
            .s
            .op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[x]);
        let Some(g) = guard else {
            return (first, self.s.m.bool(true));
        };
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let r = self
            .s
            .op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[g]);
        let (lo, hi) = (self.s.m.extract(c, r, 0), self.s.m.extract(c, r, 1));
        let (z, k32) = (self.s.m.i32(0), self.s.m.i32(32));
        // FirstbitLo (dx.op 32): the lowest set bit
        let flo = self
            .s
            .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[lo]);
        let fhi = self
            .s
            .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[hi]);
        let fhi = self.s.m.bin(c, Bin::Add, fhi, k32);
        let in_lo = self.s.m.cmp(c, pred::NE, lo, z);
        let in_hi = self.s.m.cmp(c, pred::NE, hi, z);
        let any = self.s.m.bin(c, Bin::Or, in_lo, in_hi);
        let lane = self.s.m.select(c, in_lo, flo, fhi);
        // Fallback lane when no guarded lane is active; paired-lane mode uses lane 0.
        let fallback_lane = if LANE_PAIRS.get() {
            z
        } else {
            self.s
                .op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[])
        };
        let lane = self.s.m.select(c, any, lane, fallback_lane);
        let at = self.read_lane(x, lane);
        (self.s.m.select(c, any, at, first), any)
    }

    fn read_lane(&mut self, val: V, src_lane: V) -> V {
        self.s.op(
            self.cur,
            "waveReadLaneAt.i32",
            Attr::NoUnwind,
            self.s.t.i32,
            117,
            &[val, src_lane],
        )
    }

    /// Batches multiple `v_readlane_b32` operations targeting the same console lane
    /// within a converged block across a single pair of split-wave LDS barriers.
    fn lane_reads(&mut self, insn: &Inst, src_val: V, src_lane: V) -> V {
        let ir_blk = self.cur_ir;
        if let Some(&batched_v) = self.lane_batch.get(&(ir_blk, insn.machine.offset)) {
            return batched_v;
        }
        let (lds_start, max_slots) = self.batch_slots.expect("batch_slots verified by caller");
        let blk_insts = &self.x.p.blocks[ir_blk].insts;
        let cur_pos = blk_insts
            .iter()
            .position(|cand| std::ptr::eq(cand, insn))
            .unwrap_or(blk_insts.len());
        let mut group_reads = vec![(insn.machine.offset, src_val)];
        let saved_src0 = self.src0.take();
        for (idx, next_insn) in blk_insts.iter().enumerate().skip(cur_pos + 1) {
            if group_reads.len() as u32 >= max_slots {
                break;
            }
            let inside_wave_sec = self.sections.get(&ir_blk).is_some_and(|secs| {
                secs.iter()
                    .any(|(&start, sec)| idx >= start && idx <= sec.end)
            });
            if inside_wave_sec || next_insn.name() != "v_readlane_b32" {
                continue;
            }
            if let (Ok(next_val), Ok(next_lane)) = (self.src(next_insn, 0), self.src(next_insn, 1))
                && next_lane == src_lane
            {
                group_reads.push((next_insn.machine.offset, next_val));
            }
        }
        self.src0 = saved_src0;

        // Compute per-console-wave LDS base slot in the entry block.
        let entry_blk = self.s.entry;
        let flat_id = self.console_thread();
        let shift6 = self.s.m.i32(6);
        let cwave_id = self.s.m.bin(entry_blk, Bin::LShr, flat_id, shift6);
        let stride_v = self.s.m.i32(max_slots);
        let wave_off = self.s.m.bin(entry_blk, Bin::Mul, cwave_id, stride_v);
        let base_k = self.s.m.i32(lds_start);
        let lds_base = self.s.m.bin(entry_blk, Bin::Add, base_k, wave_off);

        let my_clane = self.console_lane();
        let is_sender = self.s.m.cmp(self.cur, pred::EQ, my_clane, src_lane);
        let lds_arr = self.s.lds();
        let send_guard = self.begin_guarded(Some(is_sender));
        for (slot_i, &(_, val)) in group_reads.iter().enumerate() {
            let off_v = self.s.m.i32(slot_i as u32);
            let slot_idx = self.s.m.bin(self.cur, Bin::Add, lds_base, off_v);
            let ptr = self.s.m.element(self.cur, lds_arr, slot_idx);
            self.s.m.store(self.cur, ptr, val);
        }
        self.end_guarded(send_guard, &[]);

        let recv_blk = self.cur;
        self.group_sync(recv_blk);
        let mut first_result = src_val;
        for (slot_i, &(pc_off, _)) in group_reads.iter().enumerate() {
            let off_v = self.s.m.i32(slot_i as u32);
            let slot_idx = self.s.m.bin(recv_blk, Bin::Add, lds_base, off_v);
            let ptr = self.s.m.element(recv_blk, lds_arr, slot_idx);
            let loaded = self.s.m.load(recv_blk, ptr);
            self.lane_batch.insert((ir_blk, pc_off), loaded);
            if slot_i == 0 {
                first_result = loaded;
            }
        }
        self.group_sync(recv_blk);
        first_result
    }

    /// The float value of a register value.
    fn float_of(&mut self, v: Value) -> Result<V, Why> {
        if let Some(&f) = self.floats.get(&v) {
            return Ok(f);
        }
        let x = self.i32_of(v)?;
        Ok(self.as_float(x))
    }

    /// The values of VGPRs `reg..reg + n` as `inst` reads them.
    fn vgprs(&mut self, inst: &Inst, op: &Operand, n: u8) -> Result<Vec<V>, Why> {
        let Operand::Vector { reg, .. } = *op else {
            return Err("a vector operand");
        };
        (0..n)
            .map(|k| {
                let v = inst.read(Reg::V(reg + k)).ok_or("an unread operand")?;
                self.i32_of(v)
            })
            .collect()
    }

    /// Clean-room group-origin LDS initialization detector for compute shaders.
    ///
    /// When a compute threadgroup uses `v_cmpx_eq_u32 exec, 0, (tid.x | tid.y | tid.z)`
    /// followed by constant `v_mov_b32` address/payload loads into `ds_write*`, an earlier
    /// per-lane early-exit can mask off lane `(0,0,0)` in `EXEC` before this setup runs.
    /// On PC GPUs, uninitialized threadgroup shared memory then leaks into active lanes
    /// (for example, dark 8x8 mosaic artifacts in tiled water volumetrics). Re-keying such
    /// pure constant LDS initializations onto `flattenedThreadIdInGroup() == 0` guarantees
    /// thread `(0,0,0)` always seeds LDS before the group barrier.
    fn group_origin_lds_seed(
        &mut self,
        blk_idx: usize,
        store_idx: usize,
        addr: Option<&Operand>,
        data: &[Operand],
        elements: &[(u32, u32)],
    ) -> Option<(V, Vec<(u32, u32)>)> {
        let StageIo::Cs(cs) = self.x.native.io else {
            return None;
        };
        let prog = self.x.p;
        let block_insts = &prog.blocks[blk_idx].insts;

        // 1. Locate the immediately preceding EXEC-modifying instruction and verify it is
        //    `v_cmpx_eq_u32 exec, 0, v_tid_or`.
        let cmpx_idx = (0..store_idx)
            .rev()
            .find(|&idx| block_insts[idx].write(Reg::S(EXEC)).is_some())?;
        let Fields::Valu(cmpx_fields) = &block_insts[cmpx_idx].fields else {
            return None;
        };
        if block_insts[cmpx_idx].name() != "v_cmpx_eq_u32" {
            return None;
        }
        let tested_val = match cmpx_fields.src.as_slice() {
            [Operand::Const(128), Operand::Vector { reg, .. }]
            | [Operand::Vector { reg, .. }, Operand::Const(128)] => {
                block_insts[cmpx_idx].read(Reg::V(*reg))?
            }
            _ => return None,
        };

        // 2. Confirm `tested_val` is formed solely by bitwise-ORing all active threadgroup axes.
        let required_axes: u8 = (0..3u8).fold(0u8, |mask, axis| {
            if cs.threads[usize::from(axis)] > 1 {
                mask | (1u8 << axis)
            } else {
                mask
            }
        });
        let mut seen_axes = 0u8;
        let mut pending = vec![tested_val];
        let mut leaves = 0usize;
        while let Some(val) = pending.pop() {
            if let Some(axis) = prog.inputs.iter().find_map(|&(reg, in_val)| {
                if in_val != val {
                    return None;
                }
                match reg {
                    Reg::V(c @ 0..=2) => Some(c),
                    _ => None,
                }
            }) {
                seen_axes |= 1u8 << axis;
                leaves += 1;
                continue;
            }
            let def_inst = prog
                .blocks
                .iter()
                .flat_map(|blk| &blk.insts)
                .find(|inst| inst.writes.iter().any(|&(_, w)| w == val))?;
            let Fields::Valu(or_fields) = &def_inst.fields else {
                return None;
            };
            if def_inst.name() != "v_or_b32" || or_fields.sdwa.is_some() || or_fields.dpp.is_some()
            {
                return None;
            }
            for src_op in &or_fields.src {
                let Operand::Vector { reg, .. } = *src_op else {
                    return None;
                };
                pending.push(def_inst.read(Reg::V(reg))?);
            }
            if leaves + pending.len() > 3 {
                return None;
            }
        }
        if (seen_axes & required_axes) != required_axes {
            return None;
        }

        // 3. Resolve constant LDS base offset and constant 32-bit payloads written after `cmpx_idx`.
        let resolve_const_u32 = |op: &Operand| -> Option<u32> {
            let Operand::Vector { reg, .. } = *op else {
                return None;
            };
            let mov_idx = (cmpx_idx + 1..store_idx)
                .rev()
                .find(|&idx| block_insts[idx].write(Reg::V(reg)).is_some())?;
            let Fields::Valu(mov_fields) = &block_insts[mov_idx].fields else {
                return None;
            };
            if block_insts[mov_idx].name() != "v_mov_b32"
                || mov_fields.sdwa.is_some()
                || mov_fields.dpp.is_some()
            {
                return None;
            }
            match mov_fields.src.as_slice() {
                [Operand::Const(inline_code)] => crate::resource::inline(*inline_code),
                [Operand::Literal(imm)] => Some(*imm),
                _ => None,
            }
        };

        let base_bytes = resolve_const_u32(addr?)?;
        let lds_dwords = cs.lds_bytes() / 4;
        let mut dword_writes = Vec::with_capacity(elements.len());
        for (elem_idx, &(elem_off, elem_dwords)) in elements.iter().enumerate() {
            if elem_dwords != 1 {
                return None;
            }
            let total_bytes = base_bytes.checked_add(elem_off)?;
            if total_bytes % 4 != 0 || total_bytes / 4 >= lds_dwords {
                return None;
            }
            let payload = resolve_const_u32(data.get(elem_idx)?)?;
            dword_writes.push((total_bytes, payload));
        }

        // 4. Synthesize an unconditional `flattenedThreadIdInGroup == 0` guard.
        let flat_tid = if self.console_lanes {
            self.s.flags |= flags::WAVE_OPS;
            self.console_thread()
        } else {
            let (entry_blk, i32_ty) = (self.s.entry, self.s.t.i32);
            self.s.op(
                entry_blk,
                "flattenedThreadIdInGroup.i32",
                Attr::ReadNone,
                i32_ty,
                96,
                &[],
            )
        };
        let cur_blk = self.cur;
        let zero = self.s.m.i32(0);
        let lane0_cond = self.s.m.cmp(cur_blk, pred::EQ, flat_tid, zero);
        Some((lane0_cond, dword_writes))
    }

    /// LDS (thread-group shared memory) and `ds_swizzle`.
    fn ds(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            offset1,
            gds,
        } = &inst.fields
        else {
            unreachable!()
        };
        if *gds {
            return Err("GDS");
        }
        let name = inst.name();
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
        let dst_reg = match dst {
            Some(Operand::Vector { reg, .. }) => Some(*reg),
            _ => None,
        };
        if name == "ds_swizzle_b32" {
            let is_quad_op = quad_swizzle(offset);
            let mesh_quad = self.s.mesh.is_some() && is_quad_op;
            if !mesh_quad {
                self.cross_lane(is_quad_op)?;
            }
            let raw_src = self.vgprs(inst, addr.as_ref().ok_or("a swizzle source")?, 1)?[0];
            // Zero inactive source lanes when per-hash `swizzle_exec` is active.
            let x = if self.hash_rules.swizzle_exec
                && let Some(cond) = guard
            {
                let k_zero = self.s.m.i32(0);
                self.s.m.select(c, cond, raw_src, k_zero)
            } else {
                raw_src
            };
            if self.s.pixel && is_quad_op {
                let mut lane_map = [0u32; 4];
                for p in 0..4u32 {
                    lane_map[p as usize] = if (offset & 0x8000) != 0 {
                        (offset >> (p * 2)) & 3
                    } else {
                        let m_and = offset & 3;
                        let m_or = (offset >> 5) & 3;
                        let m_xor = (offset >> 10) & 3;
                        ((p & m_and) | m_or) ^ m_xor
                    };
                }
                let swizzled = self.quad_read(x, lane_map);
                let reg = dst_reg.ok_or("a swizzle result")?;
                self.write(inst, Reg::V(reg), swizzled, guard);
                return Ok(());
            }
            let lane = self.lane_index();
            let k = |l: &mut Self, v: u32| l.s.m.i32(v);
            let src = if offset & 0x8000 != 0 {
                let (three, one) = (k(self, 3), k(self, 1));
                let sel = self.s.m.bin(c, Bin::And, lane, three);
                let sh = self.s.m.bin(c, Bin::Shl, sel, one);
                let pattern = k(self, offset & 0xFF);
                let pick = self.s.m.bin(c, Bin::LShr, pattern, sh);
                let pick = self.s.m.bin(c, Bin::And, pick, three);
                let not3 = k(self, !3);
                let base = self.s.m.bin(c, Bin::And, lane, not3);
                self.s.m.bin(c, Bin::Or, base, pick)
            } else {
                let and = k(self, offset & 0x1F | !0x1F);
                let or = k(self, offset >> 5 & 0x1F);
                let xor = k(self, offset >> 10 & 0x1F);
                let t = self.s.m.bin(c, Bin::And, lane, and);
                let t = self.s.m.bin(c, Bin::Or, t, or);
                self.s.m.bin(c, Bin::Xor, t, xor)
            };
            let r = match mesh_quad {
                true => self.quad_pick(x, src),
                false => self.read_lane(x, src),
            };
            let reg = dst_reg.ok_or("a swizzle result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if name == "ds_bpermute_b32" {
            // Backward lane permute: reads data from lane `(addr + offset) >> 2` within
            // the current 32-lane half-wave (masking inactive source lanes to zero).
            self.cross_lane(false)?;
            let at = self.vgprs(inst, addr.as_ref().ok_or("a permute address")?, 1)?[0];
            let x = self.vgprs(inst, data.first().ok_or("a permute source")?, 1)?[0];
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, at, o);
            let two = self.s.m.i32(2);
            let raw_lane = self.s.m.bin(c, Bin::LShr, at, two);
            let mask31 = self.s.m.i32(31);
            let mut target_lane = self.s.m.bin(c, Bin::And, raw_lane, mask31);
            if self.x.native.wave64 {
                // Keep bit 5 from the host lane index so 64-lane waves stay inside each half.
                let host_lane = self.lane_index();
                let bit32 = self.s.m.i32(32);
                let half_offset = self.s.m.bin(c, Bin::And, host_lane, bit32);
                target_lane = self.s.m.bin(c, Bin::Or, target_lane, half_offset);
            }
            let x = match guard {
                Some(g) => {
                    let z = self.s.m.i32(0);
                    self.s.m.select(c, g, x, z)
                }
                None => x,
            };
            let r = self.read_lane(x, target_lane);
            let reg = dst_reg.ok_or("a permute result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if self.s.lds_dwords == 0 {
            return Err("LDS the program does not allocate");
        }
        let a = self.vgprs(inst, addr.as_ref().ok_or("an LDS address")?, 1)?[0];
        // When `IDLE_LDS_READS` is enabled, steer inactive-lane reads to dword 0
        // so garbage addresses in skipped lanes cannot fault out of shared memory.
        let clamp_idle_read = guard.filter(|_| IDLE_LDS_READS.get() && name.starts_with("ds_read"));
        let dword = |l: &mut Self, bytes: u32| -> V {
            let c = l.cur;
            let o = l.s.m.i32(bytes);
            let at = l.s.m.bin(c, Bin::Add, a, o);
            let two = l.s.m.i32(2);
            let mut slot_idx = l.s.m.bin(c, Bin::LShr, at, two);
            if let Some(active_cond) = clamp_idle_read {
                let k_zero = l.s.m.i32(0);
                slot_idx = l.s.m.select(c, active_cond, slot_idx, k_zero);
            }
            let lds = l.s.lds();
            l.s.m.element(c, lds, slot_idx)
        };
        let width = |n: &str| match n.rsplit('_').next() {
            Some("b64") => 2,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => 1,
        };
        // (byte offset, dwords) per element; read2/write2 scale their two
        // offsets by the element size (×64 for st64).
        let pair = |n: &str| -> Vec<(u32, u32)> {
            let w = width(n);
            let scale = 4 * w * if n.contains("st64") { 64 } else { 1 };
            vec![
                (u32::from(*offset0) * scale, w),
                (u32::from(*offset1) * scale, w),
            ]
        };
        // Bytes and halves: the dword holding them, and their bit position
        // in it (naturally aligned, so they never straddle dwords).
        // `_d16` reads fill a register's low half (`_d16_hi` its high half)
        // and keep the other; `_d16_hi` writes take the data's high half.
        let base = name.trim_end_matches("_hi").trim_end_matches("_d16");
        let sub = match base {
            "ds_read_u8" | "ds_read_i8" | "ds_write_b8" => Some(8u32),
            "ds_read_u16" | "ds_read_i16" | "ds_write_b16" => Some(16),
            _ => None,
        };
        let sub = sub.filter(|_| {
            base == name
                || name.ends_with("_d16") && base.starts_with("ds_read")
                || name.ends_with("_d16_hi")
        });
        if let Some(bits) = sub {
            let p = dword(self, offset);
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, a, o);
            let three = self.s.m.i32(3);
            let byte = self.s.m.bin(c, Bin::And, at, three);
            let sh = self.s.m.bin(c, Bin::Shl, byte, three);
            let mask = self.s.m.i32((1u32 << bits) - 1);
            if name.starts_with("ds_read") {
                let reg = dst_reg.ok_or("an LDS read result")?;
                let w = self.s.m.load(c, p);
                let x = self.s.m.bin(c, Bin::LShr, w, sh);
                let x = if base.contains("_i") {
                    let k = self.s.m.i32(32 - bits);
                    let x = self.s.m.bin(c, Bin::Shl, x, k);
                    self.s.m.bin(c, Bin::AShr, x, k)
                } else {
                    self.s.m.bin(c, Bin::And, x, mask)
                };
                let x = if base == name {
                    x
                } else {
                    let old = match inst.read(Reg::V(reg)) {
                        Some(v) => self.i32_of(v)?,
                        None => self.s.m.i32(0),
                    };
                    let half = self.s.m.i32(0xFFFF);
                    let x = self.s.m.bin(c, Bin::And, x, half);
                    let (x, keep) = if name.ends_with("_hi") {
                        let k16 = self.s.m.i32(16);
                        (self.s.m.bin(c, Bin::Shl, x, k16), half)
                    } else {
                        (x, self.s.m.i32(0xFFFF_0000))
                    };
                    let old = self.s.m.bin(c, Bin::And, old, keep);
                    self.s.m.bin(c, Bin::Or, old, x)
                };
                self.write(inst, Reg::V(reg), x, guard);
            } else {
                // Clear, then set: two atomics, so lanes writing other
                // bytes of the dword keep theirs.
                let mut x = self.vgprs(inst, data.first().ok_or("an LDS write")?, 1)?[0];
                if name != base {
                    // The data's high half.
                    let k16 = self.s.m.i32(16);
                    x = self.s.m.bin(c, Bin::LShr, x, k16);
                }
                let x = self.s.m.bin(c, Bin::And, x, mask);
                let x = self.s.m.bin(c, Bin::Shl, x, sh);
                let m = self.s.m.bin(c, Bin::Shl, mask, sh);
                let ones = self.s.m.i32(u32::MAX);
                let keep = self.s.m.bin(c, Bin::Xor, m, ones);
                use super::bitcode::Rmw;
                let at = self.begin_guarded(guard);
                self.s.m.atomic(self.cur, Rmw::And, p, keep);
                self.s.m.atomic(self.cur, Rmw::Or, p, x);
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_read") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS read of bytes or halves");
            };
            let reg = dst_reg.ok_or("an LDS read result")?;
            // Clamp reads beyond the highest written LDS byte offset to 0 when requested.
            let unwritten_bound = NonZeroU32::new(UNWRITTEN_LDS.get());
            let mut n = 0;
            for (off, w) in elements {
                for k in 0..w {
                    let elem_byte_off = off + 4 * k;
                    let ptr = dword(self, elem_byte_off);
                    let mut val = self.s.m.load(self.cur, ptr);
                    if let Some(bound) = unwritten_bound {
                        let cur_b = self.cur;
                        let off_v = self.s.m.i32(elem_byte_off);
                        let byte_addr = self.s.m.bin(cur_b, Bin::Add, a, off_v);
                        let limit_v = self.s.m.i32(bound.get());
                        let oob = self.s.m.cmp(cur_b, pred::IUGE, byte_addr, limit_v);
                        let zero_v = self.s.m.i32(0);
                        val = self.s.m.select(cur_b, oob, zero_v, val);
                    }
                    self.write(inst, Reg::V(reg + n), val, guard);
                    n += 1;
                }
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_write") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS write of bytes or halves");
            };
            if let Some((lane0_cond, constant_writes)) =
                self.group_origin_lds_seed(b, i, addr.as_ref(), data, &elements)
            {
                let at = self.begin_guarded(Some(lane0_cond));
                for (byte_offset, payload) in constant_writes {
                    let slot_v = self.s.m.i32(byte_offset / 4);
                    let val_v = self.s.m.i32(payload);
                    let lds = self.s.lds();
                    let cur_b = self.cur;
                    let elem_ptr = self.s.m.element(cur_b, lds, slot_v);
                    self.s.m.store(cur_b, elem_ptr, val_v);
                }
                self.end_guarded(at, &[]);
                return Ok(());
            }
            let mut stores = Vec::new();
            for (e, (off, w)) in elements.into_iter().enumerate() {
                let vals = self.vgprs(inst, data.get(e).ok_or("an LDS write")?, w as u8)?;
                for (k, x) in vals.into_iter().enumerate() {
                    stores.push((off + 4 * k as u32, x));
                }
            }
            let at = self.begin_guarded(guard);
            for (off, x) in stores {
                let p = dword(self, off);
                self.s.m.store(self.cur, p, x);
            }
            self.end_guarded(at, &[]);
            return Ok(());
        }
        // Atomics: the old value returns with `_rtn`.
        let op = name
            .strip_prefix("ds_")
            .map(|n| n.replace("_rtn", ""))
            .ok_or("an LDS operation")?;
        use super::bitcode::Rmw;
        let rmw = match op.as_str() {
            "add_u32" => Some(Rmw::Add),
            "sub_u32" => Some(Rmw::Sub),
            "and_b32" => Some(Rmw::And),
            "or_b32" => Some(Rmw::Or),
            "xor_b32" => Some(Rmw::Xor),
            "min_i32" => Some(Rmw::Min),
            "max_i32" => Some(Rmw::Max),
            "min_u32" => Some(Rmw::UMin),
            "max_u32" => Some(Rmw::UMax),
            "wrxchg_b32" => Some(Rmw::Xchg),
            "cmpst_b32" | "max_f32" | "min_f32" => None,
            _ => return Err("an LDS operation"),
        };
        let v0 = self.vgprs(inst, data.first().ok_or("an LDS atomic")?, 1)?[0];
        let v1 = match data.get(1) {
            Some(d) => Some(self.vgprs(inst, d, 1)?[0]),
            None => None,
        };
        let old_reg = dst_reg.and_then(|r| inst.read(Reg::V(r)).map(|v| (r, v)));
        let outside = match old_reg {
            Some((_, v)) => self.i32_of(v).unwrap_or(self.s.m.i32(0)),
            None => self.s.m.i32(0),
        };
        let p = dword(self, offset);
        if let Some(max) = match op.as_str() {
            "max_f32" => Some(true),
            "min_f32" => Some(false),
            _ => None,
        } {
            let at = self.begin_guarded(guard);
            let r = self.lds_float_min_max(p, v0, max);
            let r = self.end_guarded(at, &[(r, outside)])[0];
            if let Some(reg) = dst_reg {
                self.write(inst, Reg::V(reg), r, None);
            }
            return Ok(());
        }
        let at = self.begin_guarded(guard);
        let r = match rmw {
            Some(Rmw::Add) if super::by_hash::current_lowering().exchanged_adds => {
                self.lds_exchanged_add(p, v0)
            }
            Some(op) => self.s.m.atomic(self.cur, op, p, v0),
            // Compare with data0, store data1.
            None => self
                .s
                .m
                .cmpxchg(self.cur, p, v0, v1.ok_or("an LDS compare")?),
        };
        let r = self.end_guarded(at, &[(r, outside)])[0];
        if let Some(reg) = dst_reg {
            self.write(inst, Reg::V(reg), r, None);
        }
        Ok(())
    }

    /// Emits an atomic LDS integer addition via CAS loop when per-hash
    /// `exchanged_adds` is requested.
    fn lds_exchanged_add(&mut self, ptr: V, delta: V) -> V {
        let entry_blk = self.cur;
        let initial = self.s.m.load(entry_blk, ptr);
        let loop_blk = self.s.m.new_block();
        let done_blk = self.s.m.new_block();
        self.s.m.terminate(entry_blk, Term::Br(loop_blk));
        let cur_val = self.s.m.phi(loop_blk, self.s.t.i32);
        let next_val = self.s.m.bin(loop_blk, Bin::Add, cur_val, delta);
        let observed = self.s.m.cmpxchg(loop_blk, ptr, cur_val, next_val);
        let committed = self.s.m.cmp(loop_blk, pred::EQ, observed, cur_val);
        self.s
            .m
            .set_phi(cur_val, vec![(initial, entry_blk), (observed, loop_blk)]);
        self.s
            .m
            .terminate(loop_blk, Term::CondBr(committed, done_blk, loop_blk));
        self.cur = done_blk;
        cur_val
    }

    /// `ds_max_f32` (`max`) or `ds_min_f32` on the LDS dword at `p` with
    /// the float bits `data`; the old bits return.
    ///
    /// DXIL has no float atomics on group-shared memory, so this is a
    /// compare-exchange loop around [`Lower::lds_float_pick`], which gives
    /// what RDNA2 writes (measured on gfx1036, reported on the pull
    /// request): an sNaN, data first, then memory, is written quieted;
    /// otherwise a NaN loses to a number (two quiet NaNs give the data);
    /// numbers compare as floats with -0 below +0.
    // shortcut: f32 denormals compare as kept; with the console's MODE
    // flushing them they would order as ±0 first (MODE is not modelled).
    fn lds_float_min_max(&mut self, p: V, data: V, max: bool) -> V {
        let pre = self.cur;
        let init = self.s.m.load(pre, p);
        let (lp, exit) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(pre, Term::Br(lp));
        let i32t = self.s.t.i32;
        let old = self.s.m.phi(lp, i32t);
        self.cur = lp;
        let next_bits = self.lds_float_pick(old, data, max);
        let prev = self.s.m.cmpxchg(lp, p, old, next_bits);
        let done = self.s.m.cmp(lp, pred::EQ, prev, old);
        self.s.m.set_phi(old, vec![(init, pre), (prev, lp)]);
        self.s.m.terminate(lp, Term::CondBr(done, exit, lp));
        self.cur = exit;
        old
    }

    /// What `ds_max_f32` (`max`) or `ds_min_f32` writes over the dword
    /// `mem` with `data` (float bits; see [`Lower::lds_float_min_max`]).
    fn lds_float_pick(&mut self, mem: V, data: V, max: bool) -> V {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (abs_mask, inf, quiet, zero) = (
            k(self, 0x7FFF_FFFF),
            k(self, 0x7F80_0000),
            k(self, 0x40_0000),
            k(self, 0),
        );
        let nan = |l: &mut Self, x: V| {
            let m = l.s.m.bin(c, Bin::And, x, abs_mask);
            l.s.m.cmp(c, pred::IUGT, m, inf)
        };
        let snan = |l: &mut Self, x: V| {
            let n = nan(l, x);
            let q = l.s.m.bin(c, Bin::And, x, quiet);
            let sig = l.s.m.cmp(c, pred::EQ, q, zero);
            l.s.m.bin(c, Bin::And, n, sig)
        };
        // A total order of the numbers as signed integers, -0 below +0:
        // negative floats' magnitude bits reversed.
        let key = |l: &mut Self, x: V| {
            let k31 = l.s.m.i32(31);
            let sign = l.s.m.bin(c, Bin::AShr, x, k31);
            let flip = l.s.m.bin(c, Bin::And, sign, abs_mask);
            l.s.m.bin(c, Bin::Xor, x, flip)
        };
        let (dk, mk) = (key(self, data), key(self, mem));
        let take = self
            .s
            .m
            .cmp(c, if max { pred::SGT } else { pred::SLT }, dk, mk);
        let r = self.s.m.select(c, take, data, mem);
        let (dn, mn) = (nan(self, data), nan(self, mem));
        // One NaN: the number; two quiet NaNs: the data.
        let r = self.s.m.select(c, mn, data, r);
        let both = self.s.m.bin(c, Bin::And, dn, mn);
        let only_data = {
            let t = self.s.m.bool(true);
            let not_both = self.s.m.bin(c, Bin::Xor, both, t);
            self.s.m.bin(c, Bin::And, dn, not_both)
        };
        let r = self.s.m.select(c, only_data, mem, r);
        // Signalling NaNs win, quieted: the data's first.
        let qm = self.s.m.bin(c, Bin::Or, mem, quiet);
        let sm = snan(self, mem);
        let r = self.s.m.select(c, sm, qm, r);
        let qd = self.s.m.bin(c, Bin::Or, data, quiet);
        let sd = snan(self, data);
        self.s.m.select(c, sd, qd, r)
    }

    // ---- instructions ----
    // ---- instructions ----

    fn inst(&mut self, b: usize, i: usize) -> Result<(), Stop> {
        let inst: &'a Inst = &self.x.p.blocks[b].insts[i];
        let offset = inst.machine.offset;
        let name = inst.name();
        (self.cur_inst, self.cur_site) = (i, (b, i));
        self.local_ok = name.starts_with("s_bcnt1_i32_")
            || name.starts_with("s_ff1_i32_")
            || name.starts_with("v_mbcnt_");
        self.mask_ok = match self.mask_data {
            MaskData::Console => true,
            MaskData::Host => {
                name.starts_with("s_bcnt1_i32_")
                    || name.starts_with("s_ff1_i32_")
                    || name.starts_with("v_mbcnt_")
                    || matches!(
                        name,
                        "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_u64" | "s_cmp_lg_u64"
                    )
            }
            // Mesh: only "do all lanes hold the first lane's value?" (`uniform_test`), which
            // each host wave answers for itself.
            MaskData::None => self.uniform_test(inst),
        };
        let effect = matches!(inst.fields, Fields::Exp { .. })
            || matches!(inst.fields, Fields::Flat { .. }) && !name.starts_with("global_load_")
            || name.contains("store")
            || name.contains("atomic")
            || name == "s_barrier"
            || matches!(inst.fields, Fields::Ds { .. })
                && !(name.starts_with("ds_read")
                    || name.starts_with("ds_swizzle")
                    || name.contains("permute"));
        // Batch side-effect-free memory loads behind a stripped empty-EXEC branch into
        // a wave-guarded span so inert waves skip the loads cleanly.
        let is_pure_load = !effect
            && match &inst.fields {
                Fields::Smem { .. } => true,
                Fields::Buffer { .. } => true,
                Fields::Image { .. } => true,
                // Global loads among the flat-encoded ops, reads among the LDS ops.
                Fields::Flat { .. } | Fields::Ds { .. } => ["global_load_", "ds_read"]
                    .iter()
                    .any(|prefix| name.starts_with(prefix)),
                _ => false,
            };
        let span_live = if is_pure_load && !self.left.is_empty() {
            self.gone(b)
                .map_err(|reason| unsupported(offset, reason))?
                .and_then(|g| (!g.early_exit).then_some(g.any_live))
        } else {
            None
        };
        let mut emit_lds_sync = self.split_lds
            && matches!(inst.fields, Fields::Ds { .. })
            && !name.starts_with("ds_swizzle")
            && !name.contains("permute")
            && self.lds_meet.as_ref().is_none_or(|(conv, _)| conv[b]);
        if emit_lds_sync {
            let elided = self.lds_left.reads.contains(&(b, i));
            self.lds_counts[usize::from(elided)] += 1;
            emit_lds_sync = !elided;
        }
        if span_live.is_none() || emit_lds_sync {
            self.flush_load_span();
        }
        if emit_lds_sync {
            let blk_id = b;
            self.meets.push(blk_id);
            let sync_mode = self.s.m.i32(MEETING_MODE);
            let ty_void = self.s.t.void;
            self.s.op(
                self.cur,
                "barrier",
                Attr::NoDuplicate,
                ty_void,
                80,
                &[sync_mode],
            );
        }
        if let Some(wave_alive) = span_live {
            let load_res = match &inst.fields {
                Fields::Image { .. } if name.starts_with("image_bvh") => {
                    self.lower_in_load_span(inst, wave_alive, |lower| lower.bvh(inst, b, i))
                        .map_err(|reason| unsupported(offset, reason))?;
                    return Ok(());
                }
                Fields::Smem { .. } => {
                    self.lower_in_load_span(inst, wave_alive, |lower| lower.smem(inst, (b, i)))
                }
                Fields::Image { .. } => {
                    self.lower_in_load_span(inst, wave_alive, |lower| lower.image(inst, b, i))
                }
                Fields::Buffer { .. } => {
                    self.lower_in_load_span(inst, wave_alive, |lower| lower.buffer(inst, b, i))
                }
                Fields::Ds { .. } => {
                    self.lower_in_load_span(inst, wave_alive, |lower| lower.ds(inst, b, i))
                }
                _ => self.lower_in_load_span(inst, wave_alive, |lower| lower.flat(inst, b, i)),
            };
            if let Err(reason) = load_res {
                for &(_, dst_val) in &inst.writes {
                    self.vals.insert(dst_val, Val::Missing(reason));
                    self.floats.remove(&dst_val);
                }
            }
            return Ok(());
        }
        if let Some(synth) = super::sites::Synthetic::of(&inst.machine) {
            return self
                .synthetic(inst, b, i, synth)
                .map_err(|reason| unsupported(offset, reason));
        }
        let r = match &inst.fields {
            _ if self.made_of.evals.contains(&self.cur_site) => self.make(inst, b, i),
            Fields::Sop { .. } => self.sop(inst),
            Fields::Sopp { .. } if name == "s_barrier" && self.no_barrier.contains(&b) => Ok(()),
            Fields::Sopp { .. } if name == "s_barrier" => {
                // Emit threadgroup + TGSM fence (plus UAV fence when shader writes UAVs).
                let barrier_flags = if self.writes_uavs { 11u32 } else { 9u32 };
                let barrier_block = self.cur_ir;
                self.meets.push(barrier_block);
                let mode_val = self.s.m.i32(barrier_flags);
                let void = self.s.t.void;
                self.s.op(
                    self.cur,
                    "barrier",
                    Attr::NoDuplicate,
                    void,
                    80,
                    &[mode_val],
                );
                Ok(())
            }
            Fields::Sopp { .. } => Ok(()),
            Fields::Smem { .. } => self.smem(inst, (b, i)),
            Fields::Valu(_) if name.starts_with("v_interp_") => self.interp(inst, (b, i)),
            Fields::Valu(_) => self.valu(inst, b, i),
            Fields::Vintrp { .. } => self.interp(inst, (b, i)),
            // The ray and node test. A failure is a refusal at once: an
            // instruction without a side effect otherwise only stops the
            // program where its results are needed, and two trace programs
            // came out without their test that way.
            Fields::Image { .. } if name.starts_with("image_bvh") => {
                return self.bvh(inst, b, i).map_err(|why| unsupported(offset, why));
            }
            Fields::Image { .. } => self.image(inst, b, i),
            Fields::Buffer { .. } => self.buffer(inst, b, i),
            Fields::Exp { .. } => self.export(b, i),
            Fields::Ds { .. } => self.ds(inst, b, i),
            Fields::Flat { .. } if name.starts_with("global_") => self.flat(inst, b, i),
            Fields::Flat { .. } => Err("flat memory"),
        };
        match r {
            Ok(()) => Ok(()),
            Err(why) if effect => Err(unsupported(offset, why)),
            Err(why) => {
                for &(_, dst_id) in &inst.writes {
                    self.vals.insert(dst_id, Val::Missing(why));
                    self.floats.remove(&dst_id);
                }
                Ok(())
            }
        }
    }

    /// Evaluates a scalar-derived VGPR instruction unmasked on all lanes using
    /// scalar-made operand values, then blends back into the guarded VGPR result.
    fn make(&mut self, insn: &'a Inst, blk: usize, idx: usize) -> Result<(), Why> {
        let exec_guard = self.guard(blk, idx)?;
        let mut vreg_sources = Vec::new();
        match &insn.fields {
            Fields::Valu(valu) => {
                for op in &valu.src {
                    if let Operand::Vector { reg, .. } = *op {
                        vreg_sources.push(reg);
                    }
                }
            }
            Fields::Buffer {
                addr: Operand::Vector { reg, dwords },
                offen,
                idxen,
                ..
            } if *offen || *idxen => {
                vreg_sources.extend(*reg..(*reg + *dwords));
            }
            Fields::Image { addr: addr_ops, .. } => {
                for op in addr_ops {
                    if let Operand::Vector { reg, dwords } = *op {
                        vreg_sources.extend(reg..(reg + dwords));
                    }
                }
            }
            _ => {}
        }

        let mut saved_entries: Vec<(Value, Option<Val>, Option<V>)> = Vec::new();
        for reg_num in vreg_sources {
            if let Some(src_ssa) = insn.read(Reg::V(reg_num))
                && let Some(&made_v) = self.made.get(&src_ssa)
                && !saved_entries.iter().any(|entry| entry.0 == src_ssa)
            {
                let prev_val = self.vals.insert(src_ssa, Val::I32(made_v));
                let prev_flt = self.floats.remove(&src_ssa);
                saved_entries.push((src_ssa, prev_val, prev_flt));
            }
        }

        self.bypass_exec_guard = true;
        let eval_res = match &insn.fields {
            Fields::Valu(_) => self.valu(insn, blk, idx),
            Fields::Image { .. } => self.image(insn, blk, idx),
            _ => self.buffer(insn, blk, idx),
        };
        self.bypass_exec_guard = false;

        for (ssa_id, prev_val, prev_flt) in saved_entries {
            if let Some(v) = prev_val {
                self.vals.insert(ssa_id, v);
            } else {
                self.vals.remove(&ssa_id);
            }
            if let Some(f) = prev_flt {
                self.floats.insert(ssa_id, f);
            } else {
                self.floats.remove(&ssa_id);
            }
        }
        eval_res?;

        for &(reg, dst_ssa) in &insn.writes {
            let Some(&Val::I32(scalar_val)) = self.vals.get(&dst_ssa) else {
                return Err("scalar-made instruction produced non-i32 result");
            };
            self.made.insert(dst_ssa, scalar_val);
            if let Some(cond) = exec_guard {
                let prev_val = self.kept(insn, reg, false);
                let blended = self.s.m.select(self.cur, cond, scalar_val, prev_val);
                self.vals.insert(dst_ssa, Val::I32(blended));
                self.floats.remove(&dst_ssa);
            }
        }
        Ok(())
    }

    /// Emits a split-wave threadgroup + TGSM barrier in the current block.
    fn lds_meeting(&mut self) {
        let ir_blk = self.cur_ir;
        self.meets.push(ir_blk);
        let sync_flags = self.s.m.i32(MEETING_MODE);
        let ty_void = self.s.t.void;
        self.s.op(
            self.cur,
            "barrier",
            Attr::NoDuplicate,
            ty_void,
            80,
            &[sync_flags],
        );
    }

    /// Whether `v` is a register no program reads as a number: a descriptor dword without
    /// a host value ([`Self::stale`]), a lane mask's dword (outside compute, where a ballot
    /// gives the mask as data), or a join of only such values. Compiled code joins numbers
    /// with numbers: where one of these meets numbers at a join, the register is dead on
    /// that path (a variable set in one arm of a branch, its use behind a flag kept in a
    /// VGPR).
    fn dead(&self, v: Value, seen: &mut Vec<Value>) -> bool {
        if self.stale.contains(&v) {
            return true;
        }
        let st = self.x.st;
        if self.mask_data != MaskData::Console
            && (st.masks.contains_key(&v) || st.highs.contains_key(&v))
        {
            return true;
        }
        let Some(&(b, i)) = self.phi_at.get(&v) else {
            return false;
        };
        if seen.contains(&v) {
            return true;
        }
        seen.push(v);
        self.x.p.blocks[b].phis[i]
            .args
            .iter()
            .all(|&a| self.dead(a, seen))
    }

    /// `s_bcnt1_i32_b*` of the lanes that differ from the first lane's value:
    /// `v_readfirstlane_b32 s, v`, `v_cmp_eq_u32 m, s, v`, `s_xor_b* d, m, exec`. The
    /// compiler tests a value for being the same in the whole wave this way, to take a
    /// scalar path; both paths give each lane the same result, so the lanes of a host
    /// wave may ask it of their own first lane, whatever the wave's size.
    fn uniform_test(&self, inst: &Inst) -> bool {
        let p = self.x.p;
        let writer = |v: Value| -> Option<&'a Inst> {
            let b = *self.def_block.get(&v)?;
            p.blocks[b]
                .insts
                .iter()
                .find(|i| i.writes.iter().any(|w| w.1 == v))
        };
        let scalar = |i: &Inst, op: &Operand| match *op {
            Operand::Scalar { code, .. } if code != NULL && code != EXEC => i.read(Reg::S(code)),
            _ => None,
        };
        if !inst.name().starts_with("s_bcnt1_i32_") {
            return false;
        }
        let Fields::Sop { src, .. } = &inst.fields else {
            return false;
        };
        let Some(xor) = src.first().and_then(|o| scalar(inst, o)).and_then(writer) else {
            return false;
        };
        let Fields::Sop { src, .. } = &xor.fields else {
            return false;
        };
        if !matches!(xor.name(), "s_xor_b64" | "s_xor_b32")
            || !src
                .iter()
                .any(|o| matches!(o, Operand::Scalar { code: EXEC, .. }))
        {
            return false;
        }
        let Some(cmp) = src.iter().find_map(|o| scalar(xor, o)).and_then(writer) else {
            return false;
        };
        let Fields::Valu(f) = &cmp.fields else {
            return false;
        };
        if !matches!(cmp.name(), "v_cmp_eq_u32" | "v_cmp_eq_i32")
            || f.sdwa.is_some()
            || f.dpp.is_some()
        {
            return false;
        }
        let lanes = f.src.iter().find_map(|o| match *o {
            Operand::Vector { reg, .. } => cmp.read(Reg::V(reg)),
            _ => None,
        });
        let first = f.src.iter().find_map(|o| scalar(cmp, o)).and_then(writer);
        lanes.is_some()
            && first.is_some_and(|fl| {
                fl.name() == "v_readfirstlane_b32"
                    && matches!(&fl.fields, Fields::Valu(g)
                        if matches!(g.src.first(), Some(&Operand::Vector { reg, .. })
                            if fl.read(Reg::V(reg)) == lanes))
            })
    }

    fn is_mask(&self, v: Option<Value>) -> bool {
        v.is_some_and(|v| self.x.st.masks.contains_key(&v))
    }

    fn sop(&mut self, inst: &Inst) -> Result<(), Why> {
        let Fields::Sop { dst, src, imm } = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        let scc = inst.write(Reg::Scc);
        let dst_code = match dst {
            Some(Operand::Scalar { code, .. }) => Some(*code),
            _ => None,
        };
        let lo = dst_code.and_then(|c| inst.write(Reg::S(c)));
        if inst.write(Reg::S(EXEC)).is_some() || self.is_mask(lo) {
            return Err(LANE_MASK);
        }
        if matches!(
            name,
            "s_setreg_imm32_b32" | "s_setreg_b32" | "s_swappc_b64" | "s_version"
        ) || name.starts_with("s_waitcnt")
        {
            // Only FP16 rounding bits in MODE are tracked (`round16`); `s_swappc_b64`
            // performs vertex fetch whose outputs are materialized as stage inputs.
            return Err("a register the emitter does not model");
        }
        if name == "s_getpc_b64" {
            // The address of the next instruction is no number the host has: tables in
            // the code are read by their tracked address. As a number the counter is
            // that instruction's offset in the code, so an address paths join before
            // one load is the byte in the code, whichever table each path took
            // (resource tracking gives such a join as the computed term, with no base).
            let z = self.s.m.i32(0);
            let at = self.s.m.i32(inst.machine.offset as u32 + 4);
            let hi = dst_code.and_then(|c| inst.write(Reg::S(c + 1)));
            self.set(lo, Val::I32(at));
            self.set(hi, Val::I32(z));
            return Ok(());
        }
        let c = self.cur;
        let src32 = |l: &mut Self, k: usize| -> Result<V, Why> {
            // SOPK arithmetic reads its destination as the first source.
            if k == 0 && matches!(name, "s_addk_i32" | "s_mulk_i32") {
                let d = dst.as_ref().ok_or("a missing operand")?;
                return l.operand(inst, d);
            }
            let op = src.get(k).ok_or("a missing operand")?;
            l.operand(inst, op)
        };
        let sext16 = |l: &mut Self| l.s.m.i32(i32::from(imm.unwrap_or(0) as i16) as u32);
        // Dword `h` of 64-bit source `k` (inline constants sign-extend).
        let half = |l: &mut Self, k: usize, h: u8| -> Result<V, Why> {
            match src.get(k) {
                Some(&Operand::Scalar { code, .. }) if code != NULL => {
                    let v = inst.read(Reg::S(code + h)).ok_or("an unread operand")?;
                    l.i32_of(v)
                }
                Some(op) if h == 0 => l.operand(inst, op),
                Some(Operand::Const(k)) => {
                    let x = crate::resource::inline(*k).ok_or("a special operand")?;
                    Ok(l.s.m.i32(if (x as i32) < 0 { u32::MAX } else { 0 }))
                }
                _ => Ok(l.s.m.i32(0)),
            }
        };
        if let Some(op) = name.strip_prefix("s_bitcmp") {
            // SCC is whether bit src1 (mod 32, or mod 64 for the 64-bit form)
            // of src0 is clear (bitcmp0) or set (bitcmp1).
            let (bit, k31) = (src32(self, 1)?, self.s.m.i32(31));
            let idx = self.s.m.bin(c, Bin::And, bit, k31);
            let word = if op.ends_with("_b64") {
                let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                let k32 = self.s.m.i32(32);
                let upper = self.s.m.bin(c, Bin::And, bit, k32);
                let z = self.s.m.i32(0);
                let upper = self.s.m.cmp(c, pred::NE, upper, z);
                self.s.m.select(c, upper, b, a)
            } else {
                src32(self, 0)?
            };
            let shifted = self.s.m.bin(c, Bin::LShr, word, idx);
            let one = self.s.m.i32(1);
            let tested = self.s.m.bin(c, Bin::And, shifted, one);
            let want = self.s.m.i32(u32::from(op.starts_with('1')));
            let r = self.s.m.cmp(c, pred::EQ, tested, want);
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        if let Some(op) = name.strip_prefix("s_cmp_").filter(|o| o.ends_with("_u64")) {
            // eq and lg only: both dwords.
            let mut r = None;
            for h in 0..2 {
                let (a, b) = (half(self, 0, h)?, half(self, 1, h)?);
                let e = self.s.m.cmp(c, pred::EQ, a, b);
                r = Some(match r {
                    Some(x) => self.s.m.bin(c, Bin::And, x, e),
                    None => e,
                });
            }
            let mut r = r.expect("two dwords");
            if op.starts_with("lg") {
                let t = self.s.m.bool(true);
                r = self.s.m.bin(c, Bin::Xor, r, t);
            }
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        if let Some(op) = name.strip_prefix("s_cmp_").or(name.strip_prefix("s_cmpk_")) {
            let (a, b) = if name.starts_with("s_cmpk_") {
                let b = if op.ends_with("_i32") {
                    sext16(self)
                } else {
                    self.s.m.i32(u32::from(imm.unwrap_or(0)))
                };
                (src32(self, 0)?, b)
            } else {
                if op.ends_with("64") {
                    return Err("a 64-bit scalar compare");
                }
                (src32(self, 0)?, src32(self, 1)?)
            };
            let signed = op.ends_with("_i32");
            let p = match &op[..2] {
                "eq" => pred::EQ,
                "lg" => pred::NE,
                "gt" if signed => pred::SGT,
                "ge" if signed => pred::SGE,
                "lt" if signed => pred::SLT,
                "le" if signed => pred::SLE,
                "gt" => pred::IUGT,
                "ge" => pred::IUGE,
                "lt" => pred::IULT,
                "le" => pred::IULE,
                _ => return Err("a scalar compare"),
            };
            let r = self.s.m.cmp(c, p, a, b);
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        let wide = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
        if wide {
            let hi = dst_code.and_then(|c| inst.write(Reg::S(c + 1)));
            let nonzero = |l: &mut Self, a: V, b: V| {
                let o = l.s.m.bin(c, Bin::Or, a, b);
                let z = l.s.m.i32(0);
                l.s.m.cmp(c, pred::NE, o, z)
            };
            return match name {
                "s_bcnt1_i32_b64" | "s_bcnt0_i32_b64" => {
                    let lo_half = half(self, 0, 0)?;
                    let hi_half = half(self, 0, 1)?;
                    let i32_ty = self.s.t.i32;
                    let lo_pop =
                        self.s
                            .op(c, "unaryBits.i32", Attr::ReadNone, i32_ty, 31, &[lo_half]);
                    let hi_pop =
                        self.s
                            .op(c, "unaryBits.i32", Attr::ReadNone, i32_ty, 31, &[hi_half]);
                    let total_set = self.s.m.bin(c, Bin::Add, lo_pop, hi_pop);
                    let count_val = if name == "s_bcnt0_i32_b64" {
                        let bits64 = self.s.m.i32(64);
                        self.s.m.bin(c, Bin::Sub, bits64, total_set)
                    } else {
                        total_set
                    };
                    self.set(lo, Val::I32(count_val));
                    let zero = self.s.m.i32(0);
                    let nz = self.s.m.cmp(c, pred::NE, count_val, zero);
                    self.set(scc, Val::Bit(nz));
                    Ok(())
                }
                "s_ff1_i32_b64" => {
                    // The lowest set bit; -1 for none (as DXIL's first bit low).
                    let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                    let i32t = self.s.t.i32;
                    let fa = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[a]);
                    let fb = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[b]);
                    let (z, k32) = (self.s.m.i32(0), self.s.m.i32(32));
                    let fb32 = self.s.m.bin(c, Bin::Add, fb, k32);
                    let none = self.s.m.cmp(c, pred::EQ, b, z);
                    let fb = self.s.m.select(c, none, fb, fb32);
                    let low = self.s.m.cmp(c, pred::NE, a, z);
                    let r = self.s.m.select(c, low, fa, fb);
                    self.set(lo, Val::I32(r));
                    Ok(())
                }
                "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64"
                | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" | "s_not_b64" => {
                    let ones = self.s.m.i32(u32::MAX);
                    let mut r = Vec::new();
                    for h in 0..2u8 {
                        let a = half(self, 0, h)?;
                        let x = if name == "s_not_b64" {
                            self.s.m.bin(c, Bin::Xor, a, ones)
                        } else {
                            let mut b = half(self, 1, h)?;
                            if name.contains("n2") {
                                b = self.s.m.bin(c, Bin::Xor, b, ones);
                            }
                            let op = match &name[2..5] {
                                "and" | "nan" => Bin::And,
                                "or_" | "orn" | "nor" => Bin::Or,
                                _ => Bin::Xor,
                            };
                            let x = self.s.m.bin(c, op, a, b);
                            if matches!(name, "s_nand_b64" | "s_nor_b64" | "s_xnor_b64") {
                                self.s.m.bin(c, Bin::Xor, x, ones)
                            } else {
                                x
                            }
                        };
                        r.push(x);
                    }
                    self.set(lo, Val::I32(r[0]));
                    self.set(hi, Val::I32(r[1]));
                    let s = nonzero(self, r[0], r[1]);
                    self.set(scc, Val::Bit(s));
                    Ok(())
                }
                "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                    let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                    let n = src32(self, 1)?;
                    let i64t = self.s.m.int(64);
                    self.s.flags |= flags::INT64;
                    let a = self.s.m.cast(c, Cast::ZExt, a, i64t);
                    let b = self.s.m.cast(c, Cast::ZExt, b, i64t);
                    let k32 = self.s.m.int_const(i64t, 32);
                    let b = self.s.m.bin(c, Bin::Shl, b, k32);
                    let x = self.s.m.bin(c, Bin::Or, a, b);
                    let k63 = self.s.m.i32(63);
                    let n = self.s.m.bin(c, Bin::And, n, k63);
                    let n = self.s.m.cast(c, Cast::ZExt, n, i64t);
                    let op = match name {
                        "s_lshl_b64" => Bin::Shl,
                        "s_lshr_b64" => Bin::LShr,
                        _ => Bin::AShr,
                    };
                    let r = self.s.m.bin(c, op, x, n);
                    let rl = self.s.m.cast(c, Cast::Trunc, r, self.s.t.i32);
                    let rh = self.s.m.bin(c, Bin::LShr, r, k32);
                    let rh = self.s.m.cast(c, Cast::Trunc, rh, self.s.t.i32);
                    self.set(lo, Val::I32(rl));
                    self.set(hi, Val::I32(rh));
                    let s = nonzero(self, rl, rh);
                    self.set(scc, Val::Bit(s));
                    Ok(())
                }
                "s_mov_b64" => {
                    // Each half by itself: two numbers that travel as a pair (two scalars
                    // parked in neighbouring VGPR lanes, say) need not both have a value.
                    for (h, v) in [(0, lo), (1, hi)] {
                        let val = match half(self, 0, h) {
                            Ok(a) => Val::I32(a),
                            Err(why) => Val::Missing(why),
                        };
                        self.set(v, val);
                    }
                    Ok(())
                }
                "s_cselect_b64" => {
                    let cond = self.scc_in(inst)?;
                    for (h, v) in [(0, lo), (1, hi)] {
                        let (a, b) = (half(self, 0, h)?, half(self, 1, h)?);
                        let r = self.s.m.select(c, cond, a, b);
                        self.set(v, Val::I32(r));
                    }
                    Ok(())
                }
                _ => Err(name),
            };
        }
        let m = &mut self.s.m;
        let _ = m;
        let (r, carry): (V, Option<V>) = match name {
            "s_mov_b32" => (src32(self, 0)?, None),
            "s_movk_i32" => (sext16(self), None),
            "s_cselect_b32" => {
                let cond = self.scc_in(inst)?;
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                (self.s.m.select(c, cond, a, b), None)
            }
            "s_sext_i32_i16" | "s_sext_i32_i8" => {
                let raw_src = src32(self, 0)?;
                let mode_sel = if name == "s_sext_i32_i8" { 0 } else { 4 };
                (self.select_bits(raw_src, mode_sel, true), None)
            }
            "s_brev_b32" => {
                let a = src32(self, 0)?;
                let r = self
                    .s
                    .op(c, "unary.i32", Attr::ReadNone, self.s.t.i32, 30, &[a]);
                (r, None)
            }
            "s_not_b32" => {
                let a = src32(self, 0)?;
                let ones = self.s.m.i32(u32::MAX);
                (self.s.m.bin(c, Bin::Xor, a, ones), None)
            }
            "s_add_u32" | "s_add_i32" | "s_addk_i32" => {
                let a = src32(self, 0)?;
                let b = if name == "s_addk_i32" {
                    sext16(self)
                } else {
                    src32(self, 1)?
                };
                let r = self.s.m.bin(c, Bin::Add, a, b);
                let carry = if name == "s_add_u32" {
                    Some(self.s.m.cmp(c, pred::IULT, r, a))
                } else {
                    None
                };
                (r, carry)
            }
            "s_sub_u32" | "s_sub_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let r = self.s.m.bin(c, Bin::Sub, a, b);
                let carry = (name == "s_sub_u32").then(|| self.s.m.cmp(c, pred::IULT, a, b));
                (r, carry)
            }
            "s_addc_u32" | "s_subb_u32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let cin = self.scc_in(inst)?;
                let (r, carry) = self.add_sub_carry(c, name == "s_addc_u32", a, b, Some(cin));
                (r, Some(carry))
            }
            "s_mul_i32" | "s_mulk_i32" => {
                let a = src32(self, 0)?;
                let b = if name == "s_mulk_i32" {
                    sext16(self)
                } else {
                    src32(self, 1)?
                };
                (self.s.m.bin(c, Bin::Mul, a, b), None)
            }
            "s_mul_hi_u32" | "s_mul_hi_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                (self.mul_hi(a, b, name.ends_with("i32")), None)
            }
            "s_flbit_i32_b32" | "s_flbit_i32" => {
                // The first bit from the top (differing from the sign for
                // the signed form), -1 for none: DXIL's first-bit-high.
                let a = src32(self, 0)?;
                let op = if name == "s_flbit_i32_b32" { 33 } else { 34 };
                let r = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, op, &[a]);
                (r, None)
            }
            "s_bcnt0_i32_b32" | "s_bcnt1_i32_b32" if name == "s_bcnt0_i32_b32" => {
                let raw_src = src32(self, 0)?;
                let set_bits = self.s.op(
                    c,
                    "unaryBits.i32",
                    Attr::ReadNone,
                    self.s.t.i32,
                    31,
                    &[raw_src],
                );
                let bits32 = self.s.m.i32(32);
                (self.s.m.bin(c, Bin::Sub, bits32, set_bits), None)
            }
            "s_ff1_i32_b32" | "s_bcnt1_i32_b32" => {
                // First set bit (-1 for zero, as DXIL's), or the bit count.
                let a = src32(self, 0)?;
                let op = if name == "s_ff1_i32_b32" { 32 } else { 31 };
                let r = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, op, &[a]);
                (r, None)
            }
            "s_bfe_u32" | "s_bfe_i32" => {
                // src1: offset in bits 0-4, width in bits 16-22.
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let (off, w) = if let Some((_, kb)) = self.s.m.int_k(b) {
                    (
                        self.s.m.i32((kb & 31) as u32),
                        self.s.m.i32(((kb >> 16) & 0x7F) as u32),
                    )
                } else {
                    let (k16, k127) = (self.s.m.i32(16), self.s.m.i32(0x7F));
                    let w = self.s.m.bin(c, Bin::LShr, b, k16);
                    let w = self.s.m.bin(c, Bin::And, w, k127);
                    (b, w)
                };
                (self.bfe(a, off, w, name == "s_bfe_i32"), None)
            }
            "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32"
            | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" => {
                let (a, mut b) = (src32(self, 0)?, src32(self, 1)?);
                let ones = self.s.m.i32(u32::MAX);
                if name.contains("n2") {
                    b = self.s.m.bin(c, Bin::Xor, b, ones);
                }
                let op = match &name[2..5] {
                    "and" | "nan" => Bin::And,
                    "or_" | "orn" | "nor" => Bin::Or,
                    _ => Bin::Xor,
                };
                let mut r = self.s.m.bin(c, op, a, b);
                if matches!(name, "s_nand_b32" | "s_nor_b32" | "s_xnor_b32") {
                    r = self.s.m.bin(c, Bin::Xor, r, ones);
                }
                (r, None)
            }
            "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let k31 = self.s.m.i32(31);
                let b = self.s.m.bin(c, Bin::And, b, k31);
                let op = match name {
                    "s_lshl_b32" => Bin::Shl,
                    "s_lshr_b32" => Bin::LShr,
                    _ => Bin::AShr,
                };
                (self.s.m.bin(c, op, a, b), None)
            }
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let (lhs, rhs) = (src32(self, 0)?, src32(self, 1)?);
                let sh_amt = match name {
                    "s_lshl1_add_u32" => 1u32,
                    "s_lshl2_add_u32" => 2,
                    "s_lshl3_add_u32" => 3,
                    _ => 4,
                };
                let sh_const = self.s.m.i32(sh_amt);
                let scaled = self.s.m.bin(c, Bin::Shl, lhs, sh_const);
                let sum = self.s.m.bin(c, Bin::Add, scaled, rhs);
                // Unsigned 32-bit overflow occurs if any high bit shifted out of `lhs`
                // was nonzero or if adding `rhs` wrapped past `u32::MAX`.
                let dropped_shift = self.s.m.i32(32 - sh_amt);
                let dropped_bits = self.s.m.bin(c, Bin::LShr, lhs, dropped_shift);
                let zero = self.s.m.i32(0);
                let lost_high = self.s.m.cmp(c, pred::NE, dropped_bits, zero);
                let sum_wrapped = self.s.m.cmp(c, pred::IULT, sum, scaled);
                let ov_flag = self.s.m.bin(c, Bin::Or, lost_high, sum_wrapped);
                (sum, Some(ov_flag))
            }
            "s_min_u32" | "s_max_u32" | "s_min_i32" | "s_max_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let (p, op_code) = match name {
                    "s_min_u32" => (pred::IULT, 40u32),
                    "s_max_u32" => (pred::IUGT, 39u32),
                    "s_min_i32" => (pred::SLT, 38u32),
                    _ => (pred::SGT, 37u32),
                };
                let t = self.s.m.cmp(c, p, a, b);
                // SCC records whether the first source strictly satisfied the comparison.
                let r = if host_float_bits() != 0 {
                    super::pegasus_lower::emit_int_minmax(&mut self.s, c, op_code, a, b)
                } else {
                    self.s.m.select(c, t, a, b)
                };
                (r, Some(t))
            }
            "s_abs_i32" => {
                let a = src32(self, 0)?;
                let z = self.s.m.i32(0);
                let neg = self.s.m.cmp(c, pred::SLT, a, z);
                let n = self.s.m.bin(c, Bin::Sub, z, a);
                (self.s.m.select(c, neg, n, a), None)
            }
            "s_bitset0_b32" | "s_bitset1_b32" => {
                // Sets (clears) bit src[4:0] of the destination it reads.
                let old = self.operand(inst, dst.as_ref().ok_or("a missing operand")?)?;
                let a = src32(self, 0)?;
                let (k31, one) = (self.s.m.i32(31), self.s.m.i32(1));
                let a = self.s.m.bin(c, Bin::And, a, k31);
                let bit = self.s.m.bin(c, Bin::Shl, one, a);
                if name == "s_bitset1_b32" {
                    (self.s.m.bin(c, Bin::Or, old, bit), None)
                } else {
                    let ones = self.s.m.i32(u32::MAX);
                    let nb = self.s.m.bin(c, Bin::Xor, bit, ones);
                    (self.s.m.bin(c, Bin::And, old, nb), None)
                }
            }
            "s_bfm_b32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let k31 = self.s.m.i32(31);
                let one = self.s.m.i32(1);
                let a = self.s.m.bin(c, Bin::And, a, k31);
                let b = self.s.m.bin(c, Bin::And, b, k31);
                let m = self.s.m.bin(c, Bin::Shl, one, a);
                let m = self.s.m.bin(c, Bin::Sub, m, one);
                (self.s.m.bin(c, Bin::Shl, m, b), None)
            }
            _ => return Err(name),
        };
        self.set(lo, Val::I32(r));
        if let Some(scc) = scc {
            let val = match carry {
                Some(k) => Val::Bit(k),
                None if matches!(
                    name,
                    "s_mov_b32"
                        | "s_movk_i32"
                        | "s_cselect_b32"
                        | "s_brev_b32"
                        | "s_mul_i32"
                        | "s_mulk_i32"
                ) =>
                {
                    return Ok(());
                }
                None if name.starts_with("s_add") || name.starts_with("s_sub") => {
                    Val::Missing("the carry of a scalar operation")
                }
                None => {
                    let z = self.s.m.i32(0);
                    Val::Bit(self.s.m.cmp(c, pred::NE, r, z))
                }
            };
            self.vals.insert(scc, val);
        }
        Ok(())
    }

    /// `a + b (+ cin)` or `a - b (- cin)` with the carry (borrow) out, as the
    /// scalar and vector add-with-carry instructions set it.
    fn add_sub_carry(&mut self, c: usize, add: bool, a: V, b: V, cin: Option<V>) -> (V, V) {
        let op = if add { Bin::Add } else { Bin::Sub };
        let mut r = self.s.m.bin(c, op, a, b);
        // Without a carry in: a + b wraps below a; a - b borrows when a < b.
        let mut carry = if add {
            self.s.m.cmp(c, pred::IULT, r, a)
        } else {
            self.s.m.cmp(c, pred::IULT, a, b)
        };
        if let Some(cin) = cin {
            let one = self.s.m.cast(c, Cast::ZExt, cin, self.s.t.i32);
            let t = r;
            r = self.s.m.bin(c, op, t, one);
            // The carry in carries on when the partial result is all ones
            // (add) or zero (sub).
            let edge = self.s.m.i32(if add { u32::MAX } else { 0 });
            let at_edge = self.s.m.cmp(c, pred::EQ, t, edge);
            let more = self.s.m.bin(c, Bin::And, cin, at_edge);
            carry = self.s.m.bin(c, Bin::Or, carry, more);
        }
        (r, carry)
    }

    fn scc_in(&mut self, inst: &Inst) -> Result<V, Why> {
        let v = inst.read(Reg::Scc).ok_or("an unread SCC")?;
        match self.get(v)? {
            Val::Bit(x) => Ok(x),
            _ => Err("SCC without a value"),
        }
    }

    fn smem(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        let Fields::Smem {
            data,
            offset,
            soffset,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        if let Some(a) = self.scalar.get(&site).copied().filter(|a| a.param == CODE) {
            return self.code_smem(inst, a);
        }
        if self.scalar.get(&site).is_some_and(|a| a.param == MEMORY) {
            return self.memory_smem(inst);
        }
        let Some(rest) = name.strip_prefix("s_buffer_load_dword") else {
            return self.descriptor_dwords_as_data(inst, site);
        };
        let count = match rest {
            "" => 1,
            "x2" => 2,
            "x4" => 4,
            "x8" => 8,
            "x16" => 16,
            _ => return Err("a scalar buffer load"),
        };
        let Some(Operand::Scalar { code, .. }) = *data else {
            return Err("a scalar buffer load");
        };
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked descriptor")?;
        let kind = self.used_kind(src);
        let c = self.cur;
        let (base, extra) = self.built_offset(src)?;
        let offset = &((*offset as u32).wrapping_add(base) as i32);
        let mut addr = self.s.m.i32(*offset as u32);
        if let Some(x) = extra {
            addr = self.s.m.bin(c, Bin::Add, addr, x);
        }
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(inst, soffset)?;
            addr = self.s.m.bin(c, Bin::Add, addr, so);
        }
        if matches!(src, Source::Built { address, .. } if address.param == CODE) {
            // A descriptor built around a table in the code.
            for k in 0..count {
                let off = self.s.m.i32(4 * k);
                let a = self.s.m.bin(c, Bin::Add, addr, off);
                let x = self.code_dword(a)?;
                self.write(inst, Reg::S(code + k as u8), x, None);
            }
            return Ok(());
        }
        // A buffer the program picks from the view heap by an index it
        // computes (`ResourceHeap`) has no used-resource entry, and the
        // heap holds a buffer view there, not a constant buffer: read as
        // raw bytes, as a table's SRV is below. Read as a constant buffer
        // (the host's validation: "Descriptor Type in Heap: SRV, Register
        // Type: CBV", heap index 17) the loads gave nothing:
        // the title's meshlet culling (BatchCullMeshlets,
        // BatchCullPreSkinnedMeshlets, BatchCullBatchCSMeshlets) reads its
        // batch records, mesh headers and instance transforms this way, so
        // it passed no meshlet and every indirect mesh draw ran empty.
        // The host's table of strides by heap slot tells a buffer view
        // (not 0) from anything else, which is still read as a constant
        // buffer; only the load that fits the slot runs.
        let picked = match kind {
            None => self.slot_stride(src)?,
            Some(_) => None,
        };
        if let Some(stride) = picked {
            let zero = self.s.m.i32(0);
            let is_buffer = self.s.m.cmp(self.cur, pred::NE, stride, zero);
            let at = self.begin_guarded(Some(is_buffer));
            let h = self.handle(site, src, false, (11, 0))?;
            // Account for any leading byte bias on the host raw buffer view.
            let view_bias = self.raw_view_bias(src)?;
            let loaded_raw =
                self.emit_shifted_raw_dwords(h, addr, view_bias, count, host_float_bits() != 0);
            let guarded_raw: Vec<(V, V)> = loaded_raw.into_iter().map(|v| (v, zero)).collect();
            let raw = self.end_guarded(at, &guarded_raw);
            let other = self.s.m.cmp(self.cur, pred::EQ, stride, zero);
            let at = self.begin_guarded(Some(other));
            let h = self.handle(site, src, false, (13, 0x1_0000))?;
            let mut both = Vec::new();
            for (k, &r) in raw.iter().enumerate() {
                let b = self.cur;
                let off = self.s.m.i32(4 * k as u32);
                let a = self.s.m.bin(b, Bin::Add, addr, off);
                let x = self.cbuffer_dword(h, a);
                both.push((x, r));
            }
            let both = self.end_guarded(at, &both);
            for (k, x) in both.into_iter().enumerate() {
                self.write(inst, Reg::S(code + k as u8), x, None);
            }
            return Ok(());
        }
        if matches!(kind, Some(u) if u.kind == ResourceType::Srv) {
            let h = self.handle(site, src, false, (11, 0))?;
            // Account for any leading byte bias on the host raw buffer view.
            let view_bias = self.raw_view_bias(src)?;
            let loaded_srv =
                self.emit_shifted_raw_dwords(h, addr, view_bias, count, host_float_bits() != 0);
            for (idx, word) in loaded_srv.into_iter().enumerate() {
                self.write(inst, Reg::S(code + idx as u8), word, None);
            }
            return Ok(());
        }
        let constant = match addr {
            V::Const(_)
                if matches!(soffset, Operand::Scalar { code: NULL, .. }) && extra.is_none() =>
            {
                Some(*offset as u32)
            }
            _ => None,
        };
        // Table-backed constant buffers resolve directly to a raw buffer slice.
        if let Some((cbuf_handle, slice_base)) = self.table_constant_view(src)? {
            let end_byte = constant.map(|start| start.saturating_add(count * 4));
            self.count_constant_read(src, end_byte);
            if constant.is_none() && count > 1 && host_float_bits() != 0 {
                let align_mask = self.s.m.i32(!3u32);
                let dword_aligned = self.s.m.bin(c, Bin::And, addr, align_mask);
                let byte_addr = self.s.m.bin(c, Bin::Add, slice_base, dword_aligned);
                let loaded = super::pegasus_lower::emit_raw_load_dwords(
                    &mut self.s,
                    c,
                    cbuf_handle,
                    byte_addr,
                    count,
                );
                for (idx, word) in loaded.into_iter().enumerate() {
                    self.write(inst, Reg::S(code + idx as u8), word, None);
                }
                return Ok(());
            }
            let mut row_cache: HashMap<u32, V> = HashMap::new();
            for idx in 0..count {
                let word = if let Some(base_byte) = constant {
                    let cur_byte = base_byte + idx * 4;
                    let row_idx = cur_byte >> 4;
                    let row_vec = if let Some(&cached) = row_cache.get(&row_idx) {
                        cached
                    } else {
                        let loaded_row = self.constants_row(cbuf_handle, slice_base, row_idx);
                        row_cache.insert(row_idx, loaded_row);
                        loaded_row
                    };
                    let comp_f = self.s.m.extract(c, row_vec, (cur_byte >> 2) & 3);
                    self.as_int(comp_f)
                } else {
                    let elem_off = self.s.m.i32(idx * 4);
                    let elem_addr = self.s.m.bin(c, Bin::Add, addr, elem_off);
                    self.constants_dword(cbuf_handle, slice_base, elem_addr)
                };
                self.write(inst, Reg::S(code + idx as u8), word, None);
            }
            return Ok(());
        }
        if let Some(binding) = self.promoted_cbv_for(src) {
            let end_byte = constant.map(|start| start.saturating_add(count * 4));
            self.count_constant_read(src, end_byte);
            if binding.kind == super::promote::PromotedKind::RawCbvSrv {
                let h = self.s.promoted_raw_cbv_srv_handle(binding.register);
                if let Some((slot, dword)) = self.table_place(src) {
                    self.promoted_emitted
                        .entry((slot, dword))
                        .or_insert(binding);
                }
                if let Some(base_byte) = constant {
                    let mut done = 0u32;
                    while done < count {
                        let rem = count - done;
                        let width = if rem >= 4 {
                            4
                        } else if rem >= 2 {
                            2
                        } else {
                            1
                        };
                        let at = self.s.m.i32(base_byte + done * 4);
                        let mask = (1u8 << width) - 1;
                        let loaded = self.raw_load(h, at, mask);
                        for lane in 0..width {
                            let f = self.s.m.extract(c, loaded, lane);
                            let dw = self.as_int(f);
                            self.write(inst, Reg::S(code + (done + lane) as u8), dw, None);
                        }
                        done += width;
                    }
                } else {
                    let mask_dw = self.s.m.i32(!3u32);
                    let aligned_base = self.s.m.bin(c, Bin::And, addr, mask_dw);
                    let mut done = 0u32;
                    while done < count {
                        let rem = count - done;
                        let width = if rem >= 4 {
                            4
                        } else if rem >= 2 {
                            2
                        } else {
                            1
                        };
                        let at = if done == 0 {
                            aligned_base
                        } else {
                            let delta = self.s.m.i32(done * 4);
                            self.s.m.bin(c, Bin::Add, aligned_base, delta)
                        };
                        let mask = (1u8 << width) - 1;
                        let loaded = self.raw_load(h, at, mask);
                        for lane in 0..width {
                            let f = self.s.m.extract(c, loaded, lane);
                            let dw = self.as_int(f);
                            self.write(inst, Reg::S(code + (done + lane) as u8), dw, None);
                        }
                        done += width;
                    }
                }
                return Ok(());
            }
        }
        let h = self.handle(site, src, false, (13, 0x1_0000))?;
        let mut rows: HashMap<u32, V> = HashMap::new();
        for k in 0..count {
            let x = match constant {
                Some(base) => {
                    let byte = base + 4 * k;
                    let row = match rows.get(&(byte >> 4)) {
                        Some(&r) => r,
                        None => {
                            let ri = self.s.m.i32(byte >> 4);
                            let r = self.s.op(
                                c,
                                "cbufferLoadLegacy.i32",
                                Attr::ReadOnly,
                                self.s.t.cbuf_ret,
                                59,
                                &[h, ri],
                            );
                            rows.insert(byte >> 4, r);
                            r
                        }
                    };
                    self.s.m.extract(c, row, (byte >> 2) & 3)
                }
                None => {
                    let off = self.s.m.i32(4 * k);
                    let a = self.s.m.bin(c, Bin::Add, addr, off);
                    self.cbuffer_dword(h, a)
                }
            };
            self.write(inst, Reg::S(code + k as u8), x, None);
        }
        Ok(())
    }

    /// Handle properties for sizing the buffer whose descriptor `load` reads, from the access
    /// `user` that takes it as a descriptor: a formatted access reads a typed view (unsigned
    /// words when that view is read as 16-bit halves), any other access a raw one. A constant
    /// buffer's descriptor holds no numbers, so its dwords are left stale.
    fn sized_buffer_props(
        &mut self,
        src: &Source,
        user: &Inst,
        used: Option<&UsedResource>,
        uav_bit: u32,
        load: &Inst,
    ) -> Result<(u32, u32), Why> {
        if used.is_some_and(|entry| entry.kind == ResourceType::Cbv) {
            self.stale
                .extend(load.writes.iter().map(|&(_, value)| value));
            return Err("a constant buffer's descriptor read as data");
        }
        let access = user.name();
        let formatted = ["buffer_load_format", "buffer_store_format"]
            .iter()
            .any(|prefix| access.starts_with(prefix));
        Ok(match (formatted, self.half_place(src, user).is_some()) {
            (false, _) => (11 | uav_bit, 0),
            (true, true) => (10 | uav_bit, ELEMENTS_U32X4),
            (true, false) => (10 | uav_bit, ELEMENTS_F32X4),
        })
    }

    /// Emits `count` consecutive 32-bit raw buffer loads from `handle` starting at `base_addr`,
    /// optionally applying a view byte bias and chunking into 4/2/1-wide vector loads.
    fn emit_shifted_raw_dwords(
        &mut self,
        view: V,
        base_addr: V,
        view_bias: Option<V>,
        count: u32,
        vectorize: bool,
    ) -> Vec<V> {
        let mut loaded = Vec::with_capacity(count as usize);
        let mut emitted = 0u32;
        while emitted < count {
            let at_block = self.cur;
            let remaining = count - emitted;
            let width = if !vectorize {
                1
            } else if remaining >= 4 {
                4
            } else if remaining >= 2 {
                2
            } else {
                1
            };
            let delta = self.s.m.i32(emitted * 4);
            let raw_off = self.s.m.bin(at_block, Bin::Add, base_addr, delta);
            let final_off = match view_bias {
                Some(bias) => self.shifted(raw_off, bias),
                None => raw_off,
            };
            let mask_val = self.s.m.i8((1u8 << width) - 1);
            let undef_i32 = self.s.m.undef(self.s.t.i32);
            let align4 = self.s.m.i32(4);
            let packed = self.s.op(
                at_block,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[view, final_off, undef_i32, mask_val, align4],
            );
            for lane in 0..width {
                let comp_f = self.s.m.extract(at_block, packed, lane);
                loaded.push(self.as_int(comp_f));
            }
            emitted += width;
        }
        loaded
    }

    /// Synthesizes GFX10 descriptor bitfields when shader code reads descriptor dwords
    /// arithmetically (e.g., querying image dimensions/mip count or buffer element count).
    /// Base mip level reports 0; non-dimension fields remain missing and fail if consumed.
    fn descriptor_dwords_as_data(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        const OTHER: Why = "a descriptor's address or format read as data";
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            ..
        } = inst.fields
        else {
            return Err("a scalar memory read as data");
        };
        let count = match inst.name().strip_prefix("s_load_dword") {
            Some("") => 1u32,
            Some("x2") => 2,
            Some("x4") => 4,
            Some("x8") => 8,
            Some("x16") => 16,
            _ => return Err("a scalar memory read as data"),
        };
        // How the program uses the descriptor tells the view's kind: an image or buffer
        // instruction before a scalar buffer load, which reads any buffer.
        let x = self.x;
        let load_consumers = &self.readers.loaded_uses;
        let uses = |load_site: Site| {
            load_consumers
                .get(&load_site)
                .into_iter()
                .flatten()
                .copied()
        };
        let by_scalar_load =
            |u: &(Site, u8)| matches!(x.p.blocks[u.0.0].insts[u.0.1].fields, Fields::Smem { .. });
        let use_of = |of: Site| {
            uses(of)
                .find(|u| !by_scalar_load(u))
                .or_else(|| uses(of).next())
        };
        // The console compiler loads a descriptor again wherever it needs it, and for a
        // size it reads the dwords of a load that nothing uses as a descriptor (a texture
        // picked from the heap by an index held per lane: one load for its width, one for
        // its base level, one for each read of the image). Another load of as many dwords
        // from the same address reads the same descriptor, so what uses that one tells
        // this one's kind. The handle is still made from this load's own operands, which
        // hold here.
        let address = self.scalar.get(&site).copied();
        let twin = || {
            let a = address?;
            let same = |s: Site| x.p.blocks[s.0].insts[s.1].name() == inst.name();
            x.res
                .scalar
                .iter()
                .filter(|(s, b)| *s != site && *b == a && same(*s))
                .find_map(|(s, _)| use_of(*s))
        };
        let consumer_site = use_of(site).or_else(twin);
        let view = if let Some((at, first)) = consumer_site {
            let src = Source::Loaded { load: site, first };
            let used = self.used_kind(&src);
            let ui: &Inst = &self.x.p.blocks[at.0].insts[at.1];
            let un = ui.name();
            let uav = un.contains("store")
                || un.contains("atomic")
                || used.is_some_and(|u| u.kind == ResourceType::Uav);
            let u = if uav { 0x1000 } else { 0 };
            let (props, image) = match &ui.fields {
                // A ray-tracing structure in a buffer of the host: read raw.
                Fields::Image { .. } if un.starts_with("image_bvh") => ((11, 0), None),
                Fields::Image { dim, .. } => {
                    let kind = match dim {
                        0 => 1,
                        1 => 2,
                        2 => 4,
                        4 => 6,
                        5 => 7,
                        _ => return Err("an image dimension (cube or MSAA)"),
                    };
                    ((kind | u, 0x409), Some(kind))
                }
                Fields::Buffer { .. } => (self.sized_buffer_props(&src, ui, used, u, inst)?, None),
                // Read by scalar buffer loads alone: the raw view `smem` reads it through.
                Fields::Smem { .. } if used.is_some_and(|u| u.kind == ResourceType::Srv) => {
                    ((11, 0), None)
                }
                // A constant buffer: nothing of its descriptor is a number.
                Fields::Smem { .. } => {
                    self.stale.extend(inst.writes.iter().map(|w| w.1));
                    return Err("a constant buffer's descriptor read as data");
                }
                _ => return Err("a scalar memory read as data"),
            };
            MeasuredView {
                first,
                src,
                props,
                image,
                writable: uav,
                used,
            }
        } else if let Some(counted_entry) = self.counted_view(site, count) {
            // A buffer view a per-program rule says is read only for its element count.
            MeasuredView {
                first: 0,
                src: Source::Loaded {
                    load: site,
                    first: 0,
                },
                props: RAW_BUFFER_PROPS,
                image: None,
                writable: false,
                used: Some(counted_entry),
            }
        } else {
            // A descriptor kept per lane in VGPRs (`Resources::lane_copied`): the code only
            // copies its dwords and compares them, lane against first lane, and every load
            // that reaches those lanes reads one address. Each dword stands in as its place
            // in the table, so the lanes compare equal as they do on the console.
            if self.x.res.lane_copied.contains(&site)
                && let Some(a) = self.scalar.get(&site).copied()
            {
                for k in 0..count {
                    let x = self.s.m.i32(a.offset / 4 + k);
                    self.write(inst, Reg::S(code + k as u8), x, None);
                }
                return Ok(());
            }
            // A sampler's descriptor: no program reads its dwords as numbers, so where one
            // meets numbers at a join the register is dead on that path (`dead`), as a
            // descriptor's address or format is.
            let is_sampler_load = self.readers.sampler_loads.contains(&site);
            if is_sampler_load {
                self.stale.extend(inst.writes.iter().map(|w| w.1));
                return Err("a sampler's descriptor read as data");
            }
            // A buffer view the code only takes the address of, to walk
            // the memory behind it (a ray-tracing structure): the address
            // from the host, the other dwords have no value.
            if count <= 4 {
                if let Some((lo, hi)) = self.view_address(site) {
                    for k in 0..count {
                        let reg = Reg::S(code + k as u8);
                        match k {
                            0 => self.write(inst, reg, lo, None),
                            1 => self.write(inst, reg, hi, None),
                            _ => {
                                if let Some(v) = inst.write(reg) {
                                    self.vals.insert(v, Val::Missing(OTHER));
                                    self.stale.insert(v);
                                }
                            }
                        }
                    }
                    return Ok(());
                }
            }
            // Fallback for shaders that inspect 8-dword SRV image descriptors solely for
            // dimensions without sampling them (`with_measured_descriptors`).
            let whole = Source::Loaded {
                load: site,
                first: 0,
            };
            let used = self.used_kind(&whole);
            let only_srv = !used.is_some_and(|entry| entry.kind != ResourceType::Srv);
            (MEASURED.get() && count == 8 && only_srv)
                .then_some(())
                .ok_or(ONLY_DATA)?;
            let props = (2, ELEMENTS_F32X4);
            MeasuredView {
                first: 0,
                src: whole,
                props,
                image: Some(2),
                writable: false,
                used,
            }
        };
        let MeasuredView {
            first,
            src,
            props,
            image,
            writable: uav,
            used,
        } = view;
        // Skip dimension synthesis when loaded descriptor dwords are never read as numbers.
        if !self.dwords_used_as_numbers(site, inst) {
            for &(_, val_id) in &inst.writes {
                self.vals.insert(val_id, Val::Missing(OTHER));
                self.stale.insert(val_id);
            }
            return Ok(());
        }
        // Record that this table slot is bound as a sized host view.
        self.require_slot_views(&src);
        let h = self.dimension_query_handle(site, first, &src, props, image.is_none())?;
        let c = self.cur;
        let i32t = self.s.t.i32;
        let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let mip = if image.is_some() && !uav {
            self.s.m.i32(0)
        } else {
            self.s.m.undef(i32t)
        };
        let d = self
            .s
            .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, mip]);
        let field = |l: &mut Self, k: u32| l.s.m.extract(c, d, k);
        let words: Vec<(u32, V)> = match image {
            Some(kind) => {
                let one = self.s.m.i32(1);
                let w = field(self, 0);
                let (height, depth) = match kind {
                    1 => (one, one),
                    2 => (field(self, 1), one),
                    6 => (one, field(self, 1)),
                    _ => (field(self, 1), field(self, 2)),
                };
                let levels = if uav { one } else { field(self, 3) };
                let less = |l: &mut Self, x: V| l.s.m.bin(c, Bin::Sub, x, one);
                let (w, height, depth, levels) = (
                    less(self, w),
                    less(self, height),
                    less(self, depth),
                    less(self, levels),
                );
                let k = |l: &mut Self, v: u32| l.s.m.i32(v);
                let (k30, k2, k14, k16, mask) = (
                    k(self, 30),
                    k(self, 2),
                    k(self, 14),
                    k(self, 16),
                    k(self, 0x3FFF),
                );
                let d1 = self.s.m.bin(c, Bin::Shl, w, k30);
                let hi = self.s.m.bin(c, Bin::LShr, w, k2);
                let hi = self.s.m.bin(c, Bin::And, hi, mask);
                let ht = self.s.m.bin(c, Bin::Shl, height, k14);
                let d2 = self.s.m.bin(c, Bin::Or, hi, ht);
                let ty = [0, 8, 9, 0, 10, 0, 12, 13][kind as usize];
                let base = k(self, 0xFAC | ty << 28);
                let last = self.s.m.bin(c, Bin::Shl, levels, k16);
                let d3 = self.s.m.bin(c, Bin::Or, base, last);
                vec![(1, d1), (2, d2), (3, d3), (4, depth)]
            }
            None => {
                // Convert raw buffer byte length to element count after subtracting any leading bias.
                let mut byte_len = field(self, 0);
                if (props.0 & 0xFF) == 11 {
                    if let Some(bias_bytes) = self.raw_view_bias(&src)? {
                        let clamped_len = self.s.op(
                            c,
                            "binary.i32",
                            Attr::ReadNone,
                            self.s.t.i32,
                            39,
                            &[byte_len, bias_bytes],
                        );
                        byte_len = self.s.m.bin(c, Bin::Sub, clamped_len, bias_bytes);
                    }
                }
                let stride = used.map_or(0, |u| u.stride);
                let elem_count = if (props.0 & 0xFF) == 11 && stride > 1 {
                    let stride_const = self.s.m.i32(stride);
                    self.s.m.bin(c, Bin::UDiv, byte_len, stride_const)
                } else {
                    byte_len
                };
                let mut words = vec![(2, elem_count)];
                // Its address too, where the code computes with it and the
                // host can tell it.
                let addr_used = (0..2u8).any(|k| {
                    inst.write(Reg::S(code + first + k))
                        .is_some_and(|v| self.computed_with(v, 6))
                });
                if first == 0 && addr_used {
                    if let Some((lo, hi)) = self.view_address(site) {
                        words.extend([(0, lo), (1, hi)]);
                    }
                }
                words
            }
        };
        for k in 0..count {
            let rel = k.wrapping_sub(u32::from(first));
            match words.iter().find(|w| w.0 == rel) {
                Some(&(_, x)) => self.write(inst, Reg::S(code + k as u8), x, None),
                None => {
                    if let Some(v) = inst.write(Reg::S(code + k as u8)) {
                        self.vals.insert(v, Val::Missing(OTHER));
                        self.stale.insert(v);
                    }
                }
            }
        }
        Ok(())
    }

    /// `s_load_dword*` from the program's constant table.
    fn code_smem(&mut self, inst: &Inst, a: Address) -> Result<(), Why> {
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            ..
        } = inst.fields
        else {
            return Err("a scalar load");
        };
        let count = match inst.name().strip_prefix("s_load_dword") {
            Some("") => 1u32,
            Some("x2") => 2,
            Some("x4") => 4,
            Some("x8") => 8,
            Some("x16") => 16,
            _ => return Err("a scalar load from the code"),
        };
        let c = self.cur;
        let mut addr = self.s.m.i32(a.offset);
        if let Some(value) = a.dynamic {
            let mut d = self.i32_of(value)?;
            // A term held per lane reached the address through
            // `v_readfirstlane_b32`: the first lane's.
            let per_lane = self.def_block.get(&value).is_some_and(|&b| {
                let writes = |i: &Inst| {
                    i.writes
                        .iter()
                        .any(|w| w.1 == value && matches!(w.0, Reg::V(_)))
                };
                self.x.p.blocks[b].insts.iter().any(writes)
            });
            if per_lane {
                self.s.flags |= flags::WAVE_OPS;
                let i32t = self.s.t.i32;
                d = self
                    .s
                    .op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d]);
            }
            addr = self.s.m.bin(c, Bin::Add, addr, d);
        }
        for k in 0..count {
            let off = self.s.m.i32(4 * k);
            let at = self.s.m.bin(c, Bin::Add, addr, off);
            let x = self.code_dword(at)?;
            self.write(inst, Reg::S(code + k as u8), x, None);
        }
        Ok(())
    }

    /// The dword at a computed byte address of a constant buffer.
    fn cbuffer_dword(&mut self, h: V, a: V) -> V {
        let c = self.cur;
        let four = self.s.m.i32(4);
        let ri = self.s.m.bin(c, Bin::LShr, a, four);
        let r = self.s.op(
            c,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            self.s.t.cbuf_ret,
            59,
            &[h, ri],
        );
        let two = self.s.m.i32(2);
        let three = self.s.m.i32(3);
        let comp = self.s.m.bin(c, Bin::LShr, a, two);
        let comp = self.s.m.bin(c, Bin::And, comp, three);
        let mut x = self.s.m.extract(c, r, 0);
        for j in 1..4 {
            let e = self.s.m.extract(c, r, j);
            let jc = self.s.m.i32(j);
            let is = self.s.m.cmp(c, pred::EQ, comp, jc);
            x = self.s.m.select(c, is, e, x);
        }
        x
    }

    /// `channels` channels of the element at byte `off` of raw buffer `h`,
    /// converted from the GFX10 buffer format `format` as the hardware's
    /// typed loads do (channels past the format's read 0, 0, 0, 1).
    // Channel swizzle defaults to identity; >= 4-byte elements are dword-aligned.
    // Narrow normalized integers (<= 16 bits) round to nearest IEEE-754 float via `unorm_to_float_bits`.
    fn format_load(&mut self, h: V, off: V, format: u8, channels: u32) -> Result<Vec<V>, Why> {
        let (bits, numeric) = buffer_format(format).ok_or("a buffer format")?;
        let c = self.cur;
        let total: u32 = bits.iter().sum();
        let (u, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let load = |l: &mut Self, at: V, n: u32| -> Vec<V> {
            let mask = l.s.m.i8((1u8 << n) - 1);
            let r = l.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                l.s.t.res_ret,
                139,
                &[h, at, u, mask, align],
            );
            (0..n)
                .map(|k| {
                    let x = l.s.m.extract(c, r, k);
                    l.as_int(x)
                })
                .collect()
        };
        let words = if total < 32 {
            // A byte or half inside the dword that holds it.
            let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
            let at = self.s.m.bin(c, Bin::And, off, not3);
            let w = load(self, at, 1)[0];
            let byte = self.s.m.bin(c, Bin::And, off, three);
            let sh = self.s.m.bin(c, Bin::Shl, byte, three);
            vec![self.s.m.bin(c, Bin::LShr, w, sh)]
        } else {
            load(self, off, total / 32)
        };
        let float = |l: &mut Self, f: V| l.as_int(f);
        let mut out = Vec::new();
        let mut at = 0;
        for &w in bits {
            let word = words[(at / 32) as usize];
            let field = if w == 32 {
                word
            } else {
                let sh = self.s.m.i32(at % 32);
                let t = self.s.m.bin(c, Bin::LShr, word, sh);
                let m = self.s.m.i32((1 << w) - 1);
                self.s.m.bin(c, Bin::And, t, m)
            };
            at += w;
            // Sign-extended from the field's top bit.
            let signed = |l: &mut Self| {
                if w == 32 {
                    return field;
                }
                let k = l.s.m.i32(32 - w);
                let t = l.s.m.bin(c, Bin::Shl, field, k);
                l.s.m.bin(c, Bin::AShr, t, k)
            };
            let f32t = self.s.t.f32;
            // Normalized formats clamp endpoints strictly to +/-1.0 and convert
            // interior codes to the nearest IEEE-754 float matching console buffer hardware.
            let x = match numeric {
                Numeric::Unorm => {
                    if w <= 16 && (host_float_bits() & 0x100) != 0 {
                        let q = super::pegasus_lower::emit_unorm_fma(&mut self.s, c, field, w);
                        float(self, q)
                    } else {
                        let max_code = (1u64 << w) - 1;
                        let interior_f = if w <= 16 {
                            let bits_i32 = self.unorm_to_float_bits(field, w);
                            self.as_float(bits_i32)
                        } else {
                            let raw_f = self.s.m.cast(c, Cast::UiToFp, field, f32t);
                            let denom_f = self.s.m.f32((max_code as f32).to_bits());
                            self.s.m.bin(c, Bin::SDiv, raw_f, denom_f)
                        };
                        let max_i32 = self.s.m.i32(max_code as u32);
                        let one_f = self.s.m.f32(1.0f32.to_bits());
                        let is_max = self.s.m.cmp(c, pred::EQ, field, max_i32);
                        let clamped = self.s.m.select(c, is_max, one_f, interior_f);
                        float(self, clamped)
                    }
                }
                Numeric::Snorm => {
                    let s = signed(self);
                    if (2..=17).contains(&w) && (host_float_bits() & 0x100) != 0 {
                        let q = super::pegasus_lower::emit_snorm_fma(&mut self.s, c, s, w);
                        float(self, q)
                    } else {
                        let pos_max = (1u32 << (w - 1)) - 1;
                        let interior_f = if w <= 17 {
                            let zero_i32 = self.s.m.i32(0);
                            let sign_bit = self.s.m.i32(0x8000_0000);
                            let is_neg = self.s.m.cmp(c, pred::SLT, s, zero_i32);
                            let neg_val = self.s.m.bin(c, Bin::Sub, zero_i32, s);
                            let abs_code = self.s.m.select(c, is_neg, neg_val, s);
                            let mag_bits = self.unorm_to_float_bits(abs_code, w - 1);
                            let applied_sign = self.s.m.select(c, is_neg, sign_bit, zero_i32);
                            let signed_bits = self.s.m.bin(c, Bin::Or, mag_bits, applied_sign);
                            self.as_float(signed_bits)
                        } else {
                            let raw_f = self.s.m.cast(c, Cast::SiToFp, s, f32t);
                            let denom_f = self.s.m.f32((pos_max as f32).to_bits());
                            self.s.m.bin(c, Bin::SDiv, raw_f, denom_f)
                        };
                        let hi_limit = self.s.m.i32(pos_max);
                        let pos_one = self.s.m.f32(1.0f32.to_bits());
                        let hit_hi = self.s.m.cmp(c, pred::SGE, s, hi_limit);
                        let hi_clamped = self.s.m.select(c, hit_hi, pos_one, interior_f);
                        let lo_limit = self.s.m.i32(pos_max.wrapping_neg());
                        let neg_one = self.s.m.f32((-1.0f32).to_bits());
                        let hit_lo = self.s.m.cmp(c, pred::SLE, s, lo_limit);
                        let final_f = self.s.m.select(c, hit_lo, neg_one, hi_clamped);
                        float(self, final_f)
                    }
                }
                Numeric::Uscaled => {
                    let f = self.s.m.cast(c, Cast::UiToFp, field, f32t);
                    float(self, f)
                }
                Numeric::Sscaled => {
                    let s = signed(self);
                    let f = self.s.m.cast(c, Cast::SiToFp, s, f32t);
                    float(self, f)
                }
                Numeric::Uint => field,
                Numeric::Sint => signed(self),
                Numeric::Float if w == 32 => field,
                Numeric::Float => {
                    let h = match half_shift(w) {
                        0 => field,
                        k => {
                            let sh = self.s.m.i32(k);
                            self.s.m.bin(c, Bin::Shl, field, sh)
                        }
                    };
                    let f = self
                        .s
                        .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
                    float(self, f)
                }
            };
            out.push(x);
        }
        let one = match numeric {
            Numeric::Uint | Numeric::Sint => 1,
            _ => 1.0f32.to_bits(),
        };
        for k in out.len() as u32..channels {
            out.push(self.s.m.i32(if k == 3 { one } else { 0 }));
        }
        out.truncate(channels as usize);
        Ok(out)
    }

    /// The bits of the float nearest to `a / d`, `d = 2^w - 1`, for codes `0 <= a < d` and
    /// `w <= 16`: the value the console's buffer unit returns for a normalized code. The
    /// host's float division can land an ulp off, and titles turn `x * d` back into the code
    /// (an index packed into a colour channel, say), so the quotient has to be the nearest
    /// float exactly.
    ///
    /// Works on `Q = floor(a * 2^32 / d)` ([`BlockMath::unit_quotient`]). For `0 < a < d` the
    /// quotient never terminates in binary, so rounding `Q` to 24 bits by its highest dropped
    /// bit is correct rounding (a dropped half is always more than half), and the result of
    /// at most 2^24 converts exactly and is scaled by a power of two. That holds for every
    /// code of every width up to 16 except widths 11 and 12, which take the all-integer
    /// [`Self::unorm_to_float_bits_exact`]. Integers above 2^24 are never handed to the host's conversion.
    fn unorm_to_float_bits(&mut self, a: V, w: u32) -> V {
        if (11..=12).contains(&w) {
            return self.unorm_to_float_bits_exact(a, w);
        }
        let mut math = BlockMath {
            block: self.cur,
            s: &mut self.s,
        };
        let one = math.k(1);
        let q = math.unit_quotient(a, w, None).q;
        let (dropped, k23) = math.bits_past_24_from_exponent(q);
        let rounded = math.round_off_half_up(q, dropped, one);
        // `rounded * 2^(dropped - 32)`: the scale is built as float bits.
        let rounded = math.uint_to_float(rounded);
        let exponent_offset = math.k(127 - 32);
        let exponent = math.op(Bin::Add, dropped, exponent_offset);
        let scale_bits = math.op(Bin::Shl, exponent, k23);
        let scale = math.bits_float(scale_bits);
        let value = math.op(Bin::Mul, rounded, scale);
        math.float_bits(value)
    }

    /// [`Self::unorm_to_float_bits`] in integers only, for any width up to 16: `Q` as there, widened
    /// by 8 more quotient bits when it has fewer than 25 (wide formats near 0), rounded to 24
    /// bits to nearest even with the division's remainder as sticky bit, and put together as
    /// float bits.
    fn unorm_to_float_bits_exact(&mut self, a: V, w: u32) -> V {
        let d = unorm_max(w);
        let mut math = BlockMath {
            block: self.cur,
            s: &mut self.s,
        };
        let one = math.k(1);
        let zero = math.k(0);
        let divisor = math.k(d);
        let k8 = math.k(8);
        let quotient = math.unit_quotient(a, w, Some(divisor));
        let mut q = quotient.q;
        let mut rem = quotient
            .scaled_rest
            .map_or(a, |(product, divisor)| math.op(Bin::URem, product, divisor));
        // The float exponent less the shift found below: 127 + 23 minus the fraction bits.
        let mut exponent_base = math.k(127 + 23 - 32);
        if quotient.few_bits_possible {
            let next = math.op(Bin::Shl, rem, k8);
            let next_bits = math.op(Bin::UDiv, next, divisor);
            let next_rem = math.op(Bin::URem, next, divisor);
            let wide = math.op(Bin::Shl, q, k8);
            let wide = math.op(Bin::Or, wide, next_bits);
            let limit = math.k(1 << 24);
            let short = math.test(pred::IULT, q, limit);
            q = math.pick(short, wide, q);
            rem = math.pick(short, next_rem, rem);
            let wide_base = math.k(127 + 23 - 40);
            exponent_base = math.pick(short, wide_base, exponent_base);
        }
        let shift = math.bits_past_24_by_compares(q, one, zero);
        let mantissa = math.round_off_nearest_even(q, rem, shift, one, zero);
        // A mantissa rounded up to 2^24 carries into the exponent.
        let k24 = math.k(24);
        let carry = math.op(Bin::LShr, mantissa, k24);
        let mantissa = math.op(Bin::LShr, mantissa, carry);
        let exponent = math.op(Bin::Add, exponent_base, shift);
        let exponent = math.op(Bin::Add, exponent, carry);
        let k23 = math.k(23);
        let exponent = math.op(Bin::Shl, exponent, k23);
        let fraction_mask = math.k(0x7F_FFFF);
        let fraction = math.op(Bin::And, mantissa, fraction_mask);
        let bits = math.op(Bin::Or, exponent, fraction);
        let is_zero = math.test(pred::EQ, a, zero);
        math.pick(is_zero, zero, bits)
    }

    /// The byte offset a buffer descriptor built around a root descriptor adds
    /// (constant and computed parts); none for other descriptors.
    fn built_offset(&mut self, src: &Source) -> Result<(u32, Option<V>), Why> {
        match src {
            Source::Built { address, .. } => {
                let mut x = match address.dynamic {
                    Some(v) => Some(self.i32_of(v)?),
                    None => None,
                };
                if let Some(bias) = self.root_bias(address.param) {
                    x = Some(match x {
                        Some(d) => self.s.m.bin(self.cur, Bin::Add, d, bias),
                        None => bias,
                    });
                }
                Ok((address.offset, x))
            }
            _ => Ok((0, None)),
        }
    }

    /// For a root view the host binds as a raw view that may begin before
    /// the title's address (`shader.rs` `USER_VIEW_BIAS`): the bytes to add
    /// to offsets through it. Every root UAV, and the root SRVs of programs
    /// with a spilled user-data table (the others keep the views they
    /// have).
    fn root_bias(&mut self, param: usize) -> Option<V> {
        use super::shader::USER_VIEW_BIAS;
        let rp = *self.x.native.layout.get(param)?;
        if rp.root != RootType::Descriptor {
            return None;
        }
        let kind = self
            .x
            .native
            .used
            .iter()
            .find(|u| u.user_data == rp.user_data)
            .map(|u| u.kind);
        let biased = match kind {
            Some(ResourceType::Uav) => true,
            Some(ResourceType::Srv) => crate::spill::is_spilled(self.x.native),
            _ => false,
        };
        biased.then(|| self.host_word(RootType::Other(USER_VIEW_BIAS), rp.slot, 0))
    }

    /// The used-resource entry a descriptor loaded from a table falls in.
    fn used_kind(&self, src: &Source) -> Option<&'a UsedResource> {
        if let Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } =
            src
        {
            return self.used_kind(args.first()?);
        }
        if let Source::LanePhi { args, .. } = src {
            return args.iter().flatten().find_map(|a| self.used_kind(a));
        }
        if let Source::Built { address, .. } = src {
            let rp = self.x.native.layout.get(address.param)?;
            return self
                .x
                .native
                .used
                .iter()
                .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data);
        }
        let (Source::Loaded { load, first } | Source::Fetched { load, first }) = src else {
            return None;
        };
        let a = self.scalar.get(load)?;
        let rp = self.x.native.layout.get(a.param)?;
        if rp.root != RootType::Table {
            return None;
        }
        let dword = (a.offset / 4) + u32::from(*first);
        self.x
            .native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && u.user_data == rp.user_data
                    && u.table_offset_dwords <= dword
            })
            .max_by_key(|u| u.table_offset_dwords)
    }

    /// Allocates a resource handle specifically for `dx.op.getDimensions`.
    ///
    /// On AMD RDNA4 (`amdxc64`, RX 9060 / 9070 series), sharing a cached uniform
    /// `ResourceDescriptorHeap` handle between a buffer's data loads and its `getDimensions`
    /// query triggers a null-pointer crash (`0xC0000005`) during driver shader compilation.
    /// Emitting an uncached, non-uniform heap handle for non-waterfall buffer dimension
    /// queries keeps the two handle objects distinct across every PC GPU vendor.
    fn dimension_query_handle(
        &mut self,
        site: Site,
        first_dword: u8,
        src: &Source,
        props: (u32, u32),
        is_buffer: bool,
    ) -> Result<V, Why> {
        if !is_buffer || self.x.res.waterfall.loads.contains(&site) {
            return self.handle(site, src, false, props);
        }
        let raw_slot = self.heap_index(site, first_dword, false)?;
        let resolved_slot = self.listed(src, raw_slot, false, props);
        Ok(self
            .s
            .heap_handle(self.cur, resolved_slot, false, true, props))
    }

    /// Records whether a UAV descriptor handle (`props.0 & 0x1000 != 0`) originates
    /// outside statically enumerated `RootType::Table` / `RootType::Descriptor`
    /// (such as a dynamic `RootType::ResourceHeap` index).
    fn note_uav_access(&mut self, src: &Source, props: (u32, u32)) {
        if (props.0 & 0x1000) == 0 || self.writes_resource_heap {
            return;
        }
        let has_heap_leaf = src.leaves().into_iter().any(|leaf| match leaf {
            Source::Loaded { load, .. } | Source::Fetched { load, .. } => self
                .load_param(load)
                .is_none_or(|p| !matches!(p.root, RootType::Table | RootType::Descriptor)),
            Source::Built { address, .. } => self
                .x
                .native
                .layout
                .get(address.param)
                .is_none_or(|p| !matches!(p.root, RootType::Table | RootType::Descriptor)),
            Source::Constant(_) => false,
            _ => true,
        });
        if has_heap_leaf {
            self.writes_resource_heap = true;
        }
    }

    /// A handle for the descriptor `src`. The reading site is part of the call so every
    /// descriptor access names where it happens; no case needs it yet.
    fn handle(
        &mut self,
        _site: Site,
        src: &Source,
        sampler: bool,
        props: (u32, u32),
    ) -> Result<V, Why> {
        if !sampler {
            self.note_uav_access(src, props);
        }
        match src {
            Source::Loaded { load, first } => {
                if !sampler
                    && !self.promote_plan.is_empty()
                    && !self.x.res.waterfall.loads.contains(load)
                    && let Some((slot, dword)) = self.table_place(src)
                    && let Some(binding) = self.promote_plan.get(slot, dword)
                    && binding.matches_props(props)
                {
                    let h = match binding.kind {
                        super::promote::PromotedKind::Cbv => self
                            .s
                            .promoted_cbv_handle(binding.register, binding.cbv_bytes),
                        super::promote::PromotedKind::RawCbvSrv => {
                            self.s.promoted_raw_cbv_srv_handle(binding.register)
                        }
                        super::promote::PromotedKind::Srv => self.s.promoted_srv_handle(
                            binding.register,
                            binding.dxil_shape,
                            binding.comp_ty,
                        ),
                        super::promote::PromotedKind::Uav => self.s.promoted_uav_handle(
                            binding.register,
                            binding.dxil_shape,
                            binding.comp_ty,
                        ),
                    };
                    self.promoted_emitted
                        .entry((slot, dword))
                        .or_insert(binding);
                    return Ok(h);
                }
                let key = (self.cur, *load, *first, sampler, props);
                if let Some(&h) = self.handles.get(&key) {
                    return Ok(h);
                }
                let index = self.heap_index(*load, *first, sampler)?;
                let resolved_idx = self.listed(src, index, sampler, props);
                // A waterfall loop's load at the first lane's offset reads
                // each lane's own entry (see `resource::Waterfall`).
                let per_lane = self.x.res.waterfall.loads.contains(load);
                let h = self
                    .s
                    .heap_handle(self.cur, resolved_idx, sampler, per_lane, props);
                self.handles.insert(key, h);
                Ok(h)
            }
            Source::Constant(words) if sampler => {
                let words: [u32; 4] = words
                    .get(..4)
                    .and_then(|w| w.try_into().ok())
                    .ok_or("a sampler constant")?;
                // Deduplicate static samplers by both descriptor words and comparison-filter bit
                // so a sampler used in both regular and shadow-compare ops gets distinct slots.
                let is_cmp = (props.0 & 0x8000) != 0;
                let cmp_mask = self.s.cmp_samplers;
                let slot_idx = match self
                    .samplers
                    .iter()
                    .enumerate()
                    .position(|(idx, existing)| {
                        *existing == words && (((cmp_mask >> idx) & 1) != 0) == is_cmp
                    }) {
                    Some(existing_idx) => existing_idx,
                    None => {
                        let next_idx = self.samplers.len();
                        if next_idx >= 64 {
                            return Err("immediate samplers past the 64 a shader may bind");
                        }
                        self.samplers.push(words);
                        if is_cmp {
                            self.s.cmp_samplers |= 1u64 << next_idx;
                        }
                        next_idx
                    }
                };
                Ok(self.s.sampler_handle(self.cur, slot_idx as u32))
            }
            Source::Constant(_) => Err("a constant resource descriptor"),
            Source::Built { address, .. } => {
                let rp = *self
                    .x
                    .native
                    .layout
                    .get(address.param)
                    .ok_or("a descriptor built around a table in the code")?;
                let kind = self
                    .x
                    .native
                    .used
                    .iter()
                    .find(|u| u.user_data == rp.user_data)
                    .map(|u| u.kind);
                match (rp.root, kind, props.0) {
                    (RootType::Descriptor, Some(ResourceType::Cbv) | None, 13) => {
                        Ok(self.s.root_cbv_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 11) => {
                        Ok(self.s.root_srv_handle(rp.slot))
                    }
                    // A root UAV: a raw buffer whether the access reads
                    // (11) or writes (11 with the UAV bit). Indexed
                    // accesses reach here as raw ones at index times the
                    // entry's stride (`buffer`).
                    (RootType::Descriptor, Some(ResourceType::Uav), 11 | 0x100b) => {
                        Ok(self.s.root_uav_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 0x100b) => {
                        Err("a write through a root SRV")
                    }
                    _ => Err("a typed root view"),
                }
            }
            Source::Phi { .. }
            | Source::Select { .. }
            | Source::Fetched { .. }
            | Source::Lanes { .. }
            | Source::LanePhi { .. } => {
                let (word, lanes_differ) = self
                    .merged_heap_word(src, sampler, true)?
                    .ok_or("a descriptor chosen by control flow")?;
                let slot = self.listed(src, word, sampler, props);
                Ok(self
                    .s
                    .heap_handle(self.cur, slot, sampler, lanes_differ, props))
            }
        }
    }

    /// Walks the phis and SCC selects that pick the descriptor `src` and collects what can make
    /// lanes disagree on it: join predecessors that not every lane runs, in the order a
    /// wave-wide retry queues them, and leaves each lane loads for itself.
    fn join_divergence(&self, src: &Source) -> JoinDivergence {
        let lane_map = self
            .whole_blocks
            .get_or_init(|| all_lane_blocks(self.x.st))
            .as_deref();
        let every_lane_runs = |b: usize| {
            lane_map
                .and_then(|runs| runs.get(b).copied())
                .unwrap_or(false)
        };
        let mut found = JoinDivergence {
            lane_map_known: lane_map.is_some(),
            ..JoinDivergence::default()
        };
        let mut seen_nodes = HashSet::<*const Source>::new();
        let mut pending: Vec<&Source> = vec![src];
        while let Some(node) = pending.pop() {
            if !seen_nodes.insert(std::ptr::from_ref(node)) {
                continue;
            }
            match node {
                Source::Phi { block, args } => {
                    let preds = &self.x.p.blocks[*block].preds;
                    found
                        .partial_preds
                        .extend(preds.iter().copied().filter(|&b| !every_lane_runs(b)));
                    pending.extend(args);
                }
                Source::Select { args, .. } => pending.extend(args),
                Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
                    found.per_lane_leaf = true;
                }
                Source::Loaded { .. } | Source::Built { .. } | Source::Constant(_) => {}
            }
        }
        found
    }

    /// Whether the descriptor `src` needs a non-uniform heap handle; one every lane agrees on
    /// does not. A compute shader of a single console wave can instead have its partially run
    /// join predecessors lowered for the whole wave: they are queued for that retry and the
    /// retry flag is latched, while this attempt still takes the non-uniform handle.
    fn needs_lane_handle(&self, src: &Source) -> bool {
        let divergence = self.join_divergence(src);
        if divergence.partial_preds.is_empty() && !divergence.per_lane_leaf {
            return false;
        }
        let native = self.x.native;
        let console_lanes: u32 = if native.wave64 { 64 } else { 32 };
        let one_console_wave = matches!(&native.io,
            StageIo::Cs(cs) if cs.threads.iter().copied().product::<u32>() <= console_lanes);
        let paired_or_local = LANE_PAIRS.get() || LOCAL_WAVES.get();
        let widenable = one_console_wave
            && !(native.wave64 && host_uses_wave32())
            && !paired_or_local
            && divergence.lane_map_known;
        if widenable && !SPLIT_JOINS.get() {
            for pred_blk in divergence.partial_preds {
                need(pred_blk);
            }
            self.need_split_join_retry.set(true);
        }
        true
    }

    /// The heap slot for the descriptor word `word` read for a view with `props`. Sampler words
    /// and words from outside descriptor tables are slots already. Only a raw buffer view can
    /// sit inline in the title's memory heap view, so a table word read for any other view is a
    /// slot whose table entries the host must bind as real views; a raw view's table word may
    /// carry the inline tag instead.
    fn listed(&mut self, src: &Source, word: V, sampler: bool, props: (u32, u32)) -> V {
        let raw_view = props == RAW_BUFFER_PROPS;
        match (sampler, raw_view) {
            (true, _) => word,
            (false, false) => {
                self.require_slot_views(src);
                word
            }
            (false, true) if self.leaf_origins(src).any_table() => self.in_heap(word).1,
            (false, true) => word,
        }
    }

    /// Whether code reads a dword the descriptor load `inst` at `site` wrote (directly or
    /// through phis) as a number: as an operand of anything but the resource accesses that
    /// take it as a descriptor.
    fn dwords_used_as_numbers(&self, site: Site, inst: &Inst) -> bool {
        let as_descriptor = self.readers.taken.get(&site);
        let seeds = inst.writes.iter().map(|&(_, value)| value);
        self.walk_operand_uses(seeds, |user_site, _, _| {
            if as_descriptor.is_some_and(|sites| sites.contains(&user_site)) {
                UseFlow::Next
            } else {
                UseFlow::Stop
            }
        })
    }

    /// Follows values forward from `seeds` through phis and hands `on_use` every instruction
    /// that reads a reached value as an operand, with the registers it reads it through.
    /// `on_use` decides whether to look past the instruction, to follow its register results
    /// as well, or to stop; returns whether some call stopped the walk.
    fn walk_operand_uses(
        &self,
        seeds: impl IntoIterator<Item = Value>,
        mut on_use: impl FnMut(Site, &Inst, &[Reg]) -> UseFlow,
    ) -> bool {
        let prog = self.x.p;
        let mut reached: HashSet<Value> = HashSet::new();
        let mut pending: Vec<Value> = Vec::new();
        for value in seeds {
            if reached.insert(value) {
                pending.push(value);
            }
        }
        while let Some(value) = pending.pop() {
            for &joined in self.readers.phis.get(&value).into_iter().flatten() {
                if reached.insert(joined) {
                    pending.push(joined);
                }
            }
            for &user_site in self.readers.insts.get(&value).into_iter().flatten() {
                let user = &prog.blocks[user_site.0].insts[user_site.1];
                let operand_regs = crate::ir::operand_reads(prog, user);
                let through: Vec<Reg> = user
                    .reads
                    .iter()
                    .filter(|&&(reg, read)| read == value && operand_regs.contains(&reg))
                    .map(|&(reg, _)| reg)
                    .collect();
                if through.is_empty() {
                    continue;
                }
                match on_use(user_site, user, &through) {
                    UseFlow::Next => {}
                    UseFlow::Through => {
                        for &(reg, result) in &user.writes {
                            if matches!(reg, Reg::V(_) | Reg::S(_)) && reached.insert(result) {
                                pending.push(result);
                            }
                        }
                    }
                    UseFlow::Stop => return true,
                }
            }
        }
        false
    }

    /// Records the descriptor-table entries `src` reads so the host binds them as real heap
    /// slots rather than inline heap offsets. A fixed scalar load names its own 8-dword entry;
    /// a load at a dynamic offset, a waterfall load or a per-lane fetch could read any entry
    /// of its table.
    fn require_slot_views(&mut self, src: &Source) {
        let entries: Vec<(u8, u32)> = src
            .leaves()
            .into_iter()
            .filter_map(|leaf| {
                let (Source::Loaded { load, .. } | Source::Fetched { load, .. }) = leaf else {
                    return None;
                };
                let param = self
                    .load_param(load)
                    .filter(|p| p.root == RootType::Table)?;
                let entry = match self.table_place(leaf) {
                    Some((_, dword)) if !self.x.res.waterfall.loads.contains(load) => dword / 8,
                    _ => super::EVERY_ENTRY,
                };
                Some((param.slot, entry))
            })
            .collect();
        self.slot_entries.extend(entries);
    }

    /// The root parameter the scalar load at `load` reads its descriptor through, when the
    /// load's address is known.
    fn load_param(&self, load: &Site) -> Option<&'a crate::native::RootParam> {
        let address = self.scalar.get(load)?;
        self.x.native.layout.get(address.param)
    }

    /// Unpacks a descriptor-table list word that may encode either a direct heap slot (bit 31 = 0)
    /// or a 16-byte-aligned offset inside the global title-memory heap view (bit 31 = 1).
    /// Returns `(is_inline_heap, resolved_heap_slot, inline_byte_offset)`.
    fn in_heap(&mut self, entry_word: V) -> (V, V, V) {
        let blk = self.cur;
        let zero = self.s.m.i32(0);
        let sh31 = self.s.m.i32(31);
        let sign_bit = self.s.m.bin(blk, Bin::LShr, entry_word, sh31);
        let is_inline = self.s.m.cmp(blk, pred::NE, sign_bit, zero);
        let global_slot = self.s.m.i32(super::shader::heap_view_slot());
        let resolved_slot = self.s.m.select(blk, is_inline, global_slot, entry_word);
        let sh4 = self.s.m.i32(4);
        let byte_offset = self.s.m.bin(blk, Bin::Shl, entry_word, sh4);
        (is_inline, resolved_slot, byte_offset)
    }

    /// Counts the leaves of the descriptor tree `src` (through phis, selects and per-lane picks)
    /// that a descriptor table supplies, and those that anything else supplies.
    fn leaf_origins(&self, src: &Source) -> LeafOrigins {
        let mut origins = LeafOrigins::default();
        let mut pending: Vec<&Source> = vec![src];
        while let Some(node) = pending.pop() {
            match node {
                Source::Phi { args, .. }
                | Source::Select { args, .. }
                | Source::Lanes { args, .. } => pending.extend(args),
                Source::LanePhi { args, .. } => pending.extend(args.iter().flatten()),
                Source::Loaded { load, .. } | Source::Fetched { load, .. }
                    if self
                        .load_param(load)
                        .is_some_and(|p| p.root == RootType::Table) =>
                {
                    origins.table += 1;
                }
                _ => origins.other += 1,
            }
        }
        origins
    }

    /// Returns the promoted `space2` CBV (`Cbv` on compute, `RawCbvSrv` on graphics) binding for `src` when eligible.
    fn promoted_cbv_for(&self, src: &Source) -> Option<super::promote::PromotedBinding> {
        if self.promote_plan.is_empty() {
            return None;
        }
        let Source::Loaded { load, .. } = src else {
            return None;
        };
        if self.x.res.waterfall.loads.contains(load) {
            return None;
        }
        let (slot, dword) = self.table_place(src)?;
        self.promote_plan.get(slot, dword).filter(|b| {
            matches!(
                b.kind,
                super::promote::PromotedKind::Cbv | super::promote::PromotedKind::RawCbvSrv
            )
        })
    }

    /// A constant buffer whose descriptor comes from a descriptor table is read as a raw view:
    /// returns that view's handle and the byte where the buffer starts in it. `None` when no
    /// leaf of `src` is a table entry (a root CBV or a heap-indexed buffer) or when promoted
    /// to a direct `space2` CBV; an error when only some are, since one access cannot read both ways.
    fn table_constant_view(&mut self, src: &Source) -> Result<Option<(V, V)>, Why> {
        if self.promoted_cbv_for(src).is_some() {
            return Ok(None);
        }
        let origins = self.leaf_origins(src);
        if !origins.any_table() {
            return Ok(None);
        }
        if !origins.only_tables() {
            return Err("a constant buffer picked both from a table and from elsewhere");
        }
        let (word, lanes_differ) = match *src {
            Source::Loaded { load, first } => {
                if let Some(&known) = self.constants.get(&(self.cur, load, first)) {
                    return Ok(Some(known));
                }
                let word = self.heap_index(load, first, false)?;
                (word, self.x.res.waterfall.loads.contains(&load))
            }
            _ => match self.merged_heap_word(src, false, true)? {
                Some(merged) => merged,
                None => return Ok(None),
            },
        };
        let blk = self.cur;
        let zero = self.s.m.i32(0);
        let (is_inline, view_slot, inline_off) = self.in_heap(word);
        let start_byte = self.s.m.select(blk, is_inline, inline_off, zero);
        let view = self
            .s
            .heap_handle(blk, view_slot, false, lanes_differ, RAW_BUFFER_PROPS);
        if let Source::Loaded { load, first } = *src {
            self.constants
                .insert((blk, load, first), (view, start_byte));
        }
        Ok(Some((view, start_byte)))
    }

    /// The heap word of a descriptor that is not a single scalar load: a phi of the loads'
    /// words at the join, an SCC select between two loads, or each lane's own word. The flag
    /// says whether lanes can disagree on it; it is worked out (with the retry bookkeeping of
    /// [`Self::needs_lane_handle`]) only when `weigh_lanes` is set. `None` for a scalar load,
    /// a view built in the code or a constant.
    fn merged_heap_word(
        &mut self,
        src: &Source,
        sampler: bool,
        weigh_lanes: bool,
    ) -> Result<Option<(V, bool)>, Why> {
        let merged = match src {
            Source::Phi { block, args } => {
                let lanes_differ = weigh_lanes && self.needs_lane_handle(src);
                (self.descriptor_phi(*block, args, sampler, 8)?, lanes_differ)
            }
            // An SCC select between two scalar loads: both words, picked by the bit.
            Source::Select { scc, args } => {
                let lanes_differ = weigh_lanes && self.needs_lane_handle(src);
                let &[
                    Source::Loaded {
                        load: set_load,
                        first: set_first,
                    },
                    Source::Loaded {
                        load: clear_load,
                        first: clear_first,
                    },
                ] = args.as_slice()
                else {
                    return Err("a descriptor chosen by a condition");
                };
                let Val::Bit(bit) = self.get(*scc)? else {
                    return Err("SCC without a value");
                };
                let if_set = self.heap_index(set_load, set_first, sampler)?;
                let if_clear = self.heap_index(clear_load, clear_first, sampler)?;
                (
                    self.s.m.select(self.cur, bit, if_set, if_clear),
                    lanes_differ,
                )
            }
            Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
                (self.lane_heap_index(src, sampler)?, true)
            }
            Source::Loaded { .. } | Source::Built { .. } | Source::Constant(_) => return Ok(None),
        };
        Ok(Some(merged))
    }

    /// Loads one 16-byte aligned row (`4 x f32` ResRet) from a table-backed constant buffer slice.
    fn constants_row(&mut self, raw_handle: V, base_byte: V, row_idx: u32) -> V {
        let row_off = self.s.m.i32(row_idx << 4);
        let addr = self.s.m.bin(self.cur, Bin::Add, base_byte, row_off);
        self.raw_load(raw_handle, addr, 0xF)
    }

    /// A `rawBufferLoad.f32` of the channels in `channels` (a 4-bit mask) at byte `at` of the
    /// raw view `view`, 4-byte aligned, in the current block.
    fn raw_load(&mut self, view: V, at: V, channels: u8) -> V {
        let i32t = self.s.t.i32;
        let no_element = self.s.m.undef(i32t);
        let channel_mask = self.s.m.i8(channels);
        let alignment = self.s.m.i32(4);
        let result_type = self.s.t.res_ret;
        self.s.op(
            self.cur,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            result_type,
            139,
            &[view, at, no_element, channel_mask, alignment],
        )
    }

    /// Loads one dword at dynamic byte offset `dyn_off` (aligned down to 4 bytes) from a
    /// table-backed constant buffer slice.
    fn constants_dword(&mut self, raw_handle: V, base_byte: V, dyn_off: V) -> V {
        let blk = self.cur;
        let mask_dw = self.s.m.i32(!3u32);
        let aligned = self.s.m.bin(blk, Bin::And, dyn_off, mask_dw);
        let addr = self.s.m.bin(blk, Bin::Add, base_byte, aligned);
        let res = self.raw_load(raw_handle, addr, 1);
        let lane0 = self.s.m.extract(blk, res, 0);
        self.as_int(lane0)
    }

    /// Accumulates static high-water byte extent and dynamic read counts for fixed table CBVs.
    fn count_constant_read(&mut self, src: &Source, static_end: Option<u32>) {
        let Some(slot_key) = self.table_place(src) else {
            return;
        };
        let stats = self.constant_reads.entry(slot_key).or_insert((0, 0));
        if let Some(end_byte) = static_end {
            stats.0 = stats.0.max(end_byte);
        } else {
            stats.1 += 1;
        }
    }

    /// Builds an SSA phi merging descriptor heap indices from dominating predecessors, recursing
    /// up to `depth` nested descriptor phis.
    fn descriptor_phi(
        &mut self,
        block: usize,
        args: &[Source],
        sampler: bool,
        depth: u32,
    ) -> Result<V, Why> {
        const ERR_CF: Why = "a descriptor chosen by control flow";
        let prog = self.x.p;
        let mut incoming = Vec::new();
        for (&pred_blk, arg) in prog.blocks[block].preds.iter().zip(args) {
            if self.block[pred_blk].is_none() {
                continue;
            }
            let pred_tail = self.tail[pred_blk].ok_or(ERR_CF)?;
            let emit_blk = self
                .edges
                .get(&(pred_blk, block))
                .copied()
                .unwrap_or(pred_tail);
            let idx_val = match arg {
                Source::Loaded { load, first } => {
                    let saved = std::mem::replace(&mut self.cur, emit_blk);
                    let computed = self.heap_index(*load, *first, sampler);
                    self.cur = saved;
                    computed?
                }
                Source::Phi {
                    block: inner_blk,
                    args: inner_args,
                } if depth > 0 => {
                    self.descriptor_phi(*inner_blk, inner_args, sampler, depth - 1)?
                }
                _ => return Err(ERR_CF),
            };
            incoming.push((idx_val, emit_blk));
        }
        let join_blk = self.block[block].ok_or(ERR_CF)?;
        let phi_val = self.s.m.phi(join_blk, self.s.t.i32);
        self.s.m.set_phi(phi_val, incoming);
        Ok(phi_val)
    }

    /// For programs whose per-program rules ask for it, a sampler picked by control flow among
    /// immediate samplers is lowered as one sample per distinct sampler and a choice between
    /// the results. Returns the distinct samplers' handles, in the order the join's edges first
    /// name them, and a phi giving each edge's position in that list. `None` for any other
    /// sampler.
    fn immediate_sampler_choice(
        &mut self,
        site: Site,
        src: &Source,
        props: (u32, u32),
    ) -> Result<Option<SamplerChoice>, Why> {
        const BY_FLOW: Why = "a descriptor chosen by control flow";
        let immediate = |arg: &Source| matches!(arg, Source::Constant(words) if words.len() >= 4);
        let (join, args) = match src {
            Source::Phi { block, args }
                if super::by_hash::current_lowering().chosen_samplers
                    && args.iter().all(immediate) =>
            {
                (*block, args)
            }
            _ => return Ok(None),
        };
        let prog = self.x.p;
        let mut distinct: Vec<(&Source, V)> = Vec::new();
        let mut edge_positions: Vec<(V, usize)> = Vec::new();
        for (&pred, arg) in prog.blocks[join].preds.iter().zip(args) {
            if self.block[pred].is_none() {
                continue;
            }
            let pred_end = self.tail[pred].ok_or(BY_FLOW)?;
            let edge_block = self.edges.get(&(pred, join)).copied().unwrap_or(pred_end);
            let position = match distinct.iter().position(|&(seen, _)| seen == arg) {
                Some(position) => position,
                None => {
                    let sampler = self.handle(site, arg, true, props)?;
                    distinct.push((arg, sampler));
                    distinct.len() - 1
                }
            };
            edge_positions.push((self.s.m.i32(position as u32), edge_block));
        }
        let join_block = match self.block[join] {
            Some(emitted) if !distinct.is_empty() => emitted,
            _ => return Err(BY_FLOW),
        };
        let selector = self.s.m.phi(join_block, self.s.t.i32);
        self.s.m.set_phi(selector, edge_positions);
        let handles = distinct.into_iter().map(|(_, sampler)| sampler).collect();
        Ok(Some(SamplerChoice { handles, selector }))
    }

    /// Reads one 32-bit metadata dword from a host-maintained root SRV table (`SLOT_TABLES`,
    /// `SLOT_STRIDES`, or `SLOT_SHIFTS`) indexed by `slot_idx`, optionally clamping `slot_idx`
    /// with `UMin` before converting to a byte offset.
    fn read_host_slot_table(
        &mut self,
        root_srv_slot: u8,
        slot_idx: V,
        clamp_max: Option<u32>,
    ) -> V {
        let blk = self.cur;
        let clamped_idx = match clamp_max {
            Some(max_idx) => {
                let bound = self.s.m.i32(max_idx);
                self.s.op(
                    blk,
                    "binary.i32",
                    Attr::ReadNone,
                    self.s.t.i32,
                    40,
                    &[slot_idx, bound],
                )
            }
            None => slot_idx,
        };
        let sh2 = self.s.m.i32(2);
        let byte_off = self.s.m.bin(blk, Bin::Shl, clamped_idx, sh2);
        let srv_handle = self.s.root_srv_handle(root_srv_slot);
        let loaded = self.raw_load(srv_handle, byte_off, 1);
        let raw_f = self.s.m.extract(blk, loaded, 0);
        self.as_int(raw_f)
    }

    /// Extracts the element stride (in bytes) for a heap-indexed buffer descriptor from `SLOT_STRIDES`.
    fn slot_stride(&mut self, src: &Source) -> Result<Option<V>, Why> {
        let Some(meta_word) = self.heap_view_format_word(src)? else {
            return Ok(None);
        };
        let stride_mask = self.s.m.i32(super::shader::VIEW_STRIDE_BITS);
        Ok(Some(self.s.m.bin(
            self.cur,
            Bin::And,
            meta_word,
            stride_mask,
        )))
    }

    /// Extracts `(is_integer_format, is_signed_format)` flags for a heap-indexed typed buffer
    /// descriptor from `SLOT_STRIDES`.
    fn heap_view_integer_flags(&mut self, src: &Source) -> Result<Option<(V, V)>, Why> {
        let Some(format_word) = self.heap_view_format_word(src)? else {
            return Ok(None);
        };
        let mut math = BlockMath {
            block: self.cur,
            s: &mut self.s,
        };
        let zero = math.k(0);
        let integer_bit = math.k(u64::from(super::shader::VIEW_INTEGER));
        let signed_bit = math.k(u64::from(super::shader::VIEW_SIGNED));
        let integer = math.op(Bin::And, format_word, integer_bit);
        let signed = math.op(Bin::And, format_word, signed_bit);
        let integer = math.test(pred::NE, integer, zero);
        let signed = math.test(pred::NE, signed, zero);
        Ok(Some((integer, signed)))
    }

    /// The host's `SLOT_STRIDES` word (stride and format bits) for a view the scalar load in
    /// `src` picks from the resource heap; `None` for any other descriptor. Read once per block
    /// and load.
    fn heap_view_format_word(&mut self, src: &Source) -> Result<Option<V>, Why> {
        let &Source::Loaded { load, first } = src else {
            return Ok(None);
        };
        if self
            .load_param(&load)
            .is_none_or(|p| p.root != RootType::ResourceHeap)
        {
            return Ok(None);
        }
        let key = (self.cur, load, first);
        if let Some(&known) = self.strides.get(&key) {
            return Ok(Some(known));
        }
        let slot = self.heap_index(load, first, false)?;
        let last_slot = super::shader::SLOT_STRIDES_COUNT - 1;
        let word = self.read_host_slot_table(super::shader::SLOT_STRIDES, slot, Some(last_slot));
        self.strides.insert(key, word);
        Ok(Some(word))
    }

    /// The byte bias to add to offsets into a raw buffer view taken from a descriptor table or
    /// the resource heap: the inline offset of a table word that points into the title's
    /// memory view, else the slot's leading shift from `SLOT_SHIFTS`. `None` for root views
    /// and constants, which start where the title says.
    fn raw_view_bias(&mut self, src: &Source) -> Result<Option<V>, Why> {
        if let Source::Loaded { load, first } = *src {
            let key = (self.cur, load, first);
            if let Some(&known) = self.shifts.get(&key) {
                return Ok(Some(known));
            }
            let word = self.heap_index(load, first, false)?;
            let bias = self.listed_shift(src, word);
            self.shifts.insert(key, bias);
            return Ok(Some(bias));
        }
        let Some((word, _)) = self.merged_heap_word(src, false, false)? else {
            return Ok(None);
        };
        Ok(Some(self.listed_shift(src, word)))
    }

    /// The leading byte bias of heap word `word`: words from outside descriptor tables are
    /// slots and read their shift; a table word picks its inline offset when tagged.
    fn listed_shift(&mut self, src: &Source, word: V) -> V {
        if !self.leaf_origins(src).any_table() {
            return self.shift_at(word);
        }
        let (is_inline, _, inline_off) = self.in_heap(word);
        let slot_shift = self.shift_at(word);
        self.s.m.select(self.cur, is_inline, inline_off, slot_shift)
    }

    /// Reads the leading byte shift for view-heap slot `slot_idx` from host root SRV `SLOT_SHIFTS`.
    fn shift_at(&mut self, slot_idx: V) -> V {
        self.read_host_slot_table(
            super::shader::SLOT_SHIFTS,
            slot_idx,
            Some(super::shader::SLOT_STRIDES_COUNT - 1),
        )
    }

    /// Adds leading view byte bias `bias` to `byte_off` while guarding against 32-bit unsigned
    /// wraparound (out-of-bounds negative offsets near `u32::MAX` stay unshifted so they miss).
    fn shifted(&mut self, byte_off: V, bias: V) -> V {
        let blk = self.cur;
        let sum = self.s.m.bin(blk, Bin::Add, byte_off, bias);
        let did_wrap = self.s.m.cmp(blk, pred::IULT, sum, bias);
        self.s.m.select(blk, did_wrap, byte_off, sum)
    }

    /// The heap index of a descriptor that may differ between lanes,
    /// computed in the current block (or, chosen by control flow, at the
    /// join).
    fn lane_heap_index(&mut self, src: &Source, sampler: bool) -> Result<V, Why> {
        match src {
            Source::Loaded { load, first } => self.heap_index(*load, *first, sampler),
            Source::Fetched { load, first } => self.fetched_index(*load, *first, sampler),
            Source::Lanes { mask, args } | Source::Select { scc: mask, args } => {
                let [a, b] = &args[..] else {
                    return Err("a descriptor chosen per lane");
                };
                let cond = if matches!(src, Source::Lanes { .. }) {
                    let &m = self
                        .x
                        .st
                        .masks
                        .get(mask)
                        .ok_or("a descriptor chosen per lane by an untracked mask")?;
                    self.boolean(m, self.cur)?
                } else {
                    match self.get(*mask)? {
                        Val::Bit(x) => x,
                        _ => return Err("SCC without a value"),
                    }
                };
                let set = self.lane_heap_index(a, sampler)?;
                let clear = self.lane_heap_index(b, sampler)?;
                Ok(self.s.m.select(self.cur, cond, set, clear))
            }
            Source::LanePhi { block, args } => {
                // Each predecessor computes its heap index at its end (what
                // it reads is there: the dwords are, on that edge); the join
                // picks the one of the edge the lane came by. An edge no
                // lane reading it takes gives index 0.
                let join =
                    self.block[*block].ok_or("a per-lane descriptor chosen by control flow")?;
                let mut incoming = Vec::new();
                for (&q, arg) in self.x.p.blocks[*block].preds.iter().zip(args) {
                    if self.block[q].is_none() {
                        continue;
                    }
                    let tail =
                        self.tail[q].ok_or("a per-lane descriptor joined from a later block")?;
                    let at = self.edges.get(&(q, *block)).copied().unwrap_or(tail);
                    let index = match arg {
                        Some(arg) => {
                            let here = std::mem::replace(&mut self.cur, at);
                            let index = self.lane_heap_index(arg, sampler);
                            self.cur = here;
                            index?
                        }
                        None => self.s.m.i32(0),
                    };
                    incoming.push((index, at));
                }
                let phi = self.s.m.phi(join, self.s.t.i32);
                self.s.m.set_phi(phi, incoming);
                Ok(phi)
            }
            _ => Err("a per-lane descriptor from neither a heap load nor a choice of them"),
        }
    }

    /// The heap index of the descriptor at dword `first` of what the global
    /// load at `load` reads, in each lane: its address (base plus offsets)
    /// over the descriptor size.
    fn fetched_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        const WHY: Why = "a per-lane descriptor load";
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        let root_kind = match self.x.native.layout.get(a.param).map(|entry| entry.root) {
            Some(kind @ (RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap)) => kind,
            _ => return Err("a descriptor outside the heaps"),
        };
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Flat {
            addr: Some(Operand::Vector { reg, .. }),
            saddr,
            offset,
            ..
        } = li.fields
        else {
            return Err(WHY);
        };
        let c = self.cur;
        // The low dword of the address: SGPR base plus VGPR offset, or the
        // VGPR pair's low half (heap addresses fit in 32 bits).
        let mut at = self.i32_of(li.read(Reg::V(reg)).ok_or(WHY)?)?;
        if let Some(Operand::Scalar { code, .. }) = saddr
            && code != NULL
        {
            let base = self.i32_of(li.read(Reg::S(code)).ok_or(WHY)?)?;
            at = self.s.m.bin(c, Bin::Add, base, at);
        }
        let k = self
            .s
            .m
            .i32((offset as i32 as u32).wrapping_add(4 * u32::from(first)));
        at = self.s.m.bin(c, Bin::Add, at, k);
        Ok(self.heap_slot(root_kind, at, sampler))
    }

    /// The heap index of the descriptor at dword `first` of what the scalar
    /// load at `load` reads, computed in the current block.
    fn heap_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        let root_kind = match self.x.native.layout.get(a.param).map(|entry| entry.root) {
            Some(kind @ (RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap)) => kind,
            _ => return Err("a descriptor outside the heaps"),
        };
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Smem {
            base,
            offset,
            soffset,
            ..
        } = &li.fields
        else {
            return Err("a descriptor load");
        };
        let Operand::Scalar { code, .. } = *base else {
            return Err("a descriptor load");
        };
        let c = self.cur;
        let base = li.read(Reg::S(code)).ok_or("a descriptor load")?;
        let mut addr = self.i32_of(base)?;
        let k = self
            .s
            .m
            .i32((*offset as u32).wrapping_add(4 * u32::from(first)));
        addr = self.s.m.bin(c, Bin::Add, addr, k);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(li, soffset)?;
            addr = self.s.m.bin(c, Bin::Add, addr, so);
        }
        Ok(self.heap_slot(root_kind, addr, sampler))
    }

    /// Converts a byte address `byte_addr` within root parameter kind `root_kind` into a host
    /// descriptor slot index (translating `Table` entries via `SLOT_TABLES` and clamping dynamic
    /// `ResourceHeap` indices to `view_title_limit` when configured).
    fn heap_slot(&mut self, root_kind: RootType, byte_addr: V, sampler: bool) -> V {
        let blk = self.cur;
        let desc_shift = self.s.m.i32(if sampler { 4 } else { 5 });
        let slot_idx = self.s.m.bin(blk, Bin::LShr, byte_addr, desc_shift);
        if sampler {
            return slot_idx;
        }
        match root_kind {
            RootType::Table => {
                self.read_host_slot_table(super::shader::SLOT_TABLES, slot_idx, None)
            }
            RootType::ResourceHeap => {
                let title_limit = super::shader::view_title_limit();
                if title_limit == 0 {
                    slot_idx
                } else {
                    let cap = self.s.m.i32(title_limit);
                    self.s.op(
                        blk,
                        "binary.i32",
                        Attr::ReadNone,
                        self.s.t.i32,
                        40,
                        &[slot_idx, cap],
                    )
                }
            }
            _ => slot_idx,
        }
    }

    fn valu(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        if self.x.res.waterfall.compares.contains(&(b, i)) {
            // The first lane's dwords of a waterfall loop are each lane's
            // own (see `resource::Waterfall`).
            self.lane(inst, Some(true));
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("v_cmp_").or(name.strip_prefix("v_cmpx_")) {
            // Evaluate scalar-derived comparisons using their broadcast scalar copies so every
            // thread observes the same predicate even outside the active EXEC mask.
            let broadcast =
                self.scalars.compares.contains(&(b, i)) && self.vector_reads_have_broadcast(inst);
            let r = self.with_broadcast_free(broadcast, |l| match v.dpp {
                Some(_) => Err("a compare with DPP"),
                None => l.compare(inst, rest),
            });
            if broadcast && r.is_ok() {
                if let Some(Operand::Scalar { code, .. }) = v.dst {
                    if let Some(dst_val) = inst.write(Reg::S(code)) {
                        self.free_bits.insert(dst_val);
                    }
                }
            }
            if let Err(why) = r {
                for &(_, w) in &inst.writes {
                    self.lane_fail.insert(w, why);
                }
            }
            return r;
        }
        let mut guard = self.guard(b, i)?;
        if let Some(d) = v.dpp {
            let (x, enable) = self.dpp(inst, d)?;
            guard = match (guard, enable) {
                (Some(g), Some(e)) => Some(self.s.m.bin(self.cur, Bin::And, g, e)),
                (g, e) => g.or(e),
            };
            self.src0 = Some(x);
        }
        // Track scalar-derived vector instructions so their broadcast value stays available in `self.free`.
        let broadcast = match inst.writes.as_slice() {
            &[(Reg::V(_), dst_val)] => {
                self.scalars.needed.contains(&dst_val) && self.vector_reads_have_broadcast(inst)
            }
            _ => false,
        };
        let r = self.with_broadcast_free(broadcast, |l| l.valu_op(inst, guard));
        self.src0 = None;
        r
    }

    /// Whether every VGPR `inst` reads already has a broadcast (EXEC-independent) copy.
    fn vector_reads_have_broadcast(&self, inst: &Inst) -> bool {
        let operand_regs = super::made::operands(self.x.p, inst);
        operand_regs.into_iter().all(|reg| {
            !matches!(reg, Reg::V(_))
                || inst
                    .read(reg)
                    .is_some_and(|value| self.free.contains_key(&value))
        })
    }

    /// Runs `body` with broadcast-free lowering switched to `on`, always leaving it off after.
    fn with_broadcast_free<T>(&mut self, on: bool, body: impl FnOnce(&mut Self) -> T) -> T {
        self.broadcast_free_active = on;
        let out = body(self);
        self.broadcast_free_active = false;
        out
    }

    /// The lane-invariant copy of the VGPR a `v_readfirstlane_b32` reads, when one exists: the
    /// scalar value it was made from (`made`) where this read was planned to use it, else its
    /// broadcast copy (`free`) where the scalar pass marked the read.
    fn first_lane_copy(&self, inst: &Inst, v: &crate::gfx10::Valu) -> Option<V> {
        let &Operand::Vector { reg, .. } = v.src.first()? else {
            return None;
        };
        let value = inst.read(Reg::V(reg))?;
        let planned = self.made_of.reads.contains(&self.cur_site);
        let marked = self.scalars.reads.contains(&(self.cur_ir, self.cur_inst));
        let made_copy = planned.then(|| self.made.get(&value).copied()).flatten();
        made_copy.or_else(|| marked.then(|| self.free.get(&value).copied()).flatten())
    }

    /// DPP: src0 as read from another lane, and which lanes write their
    /// result (none: all).
    fn dpp(&mut self, inst: &Inst, dpp: Dpp) -> Result<(V, Option<V>), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(&Operand::Vector { reg, .. }) = v.src.first() else {
            return Err("a DPP operand");
        };
        let x = self.i32_of(inst.read(Reg::V(reg)).ok_or("a DPP operand")?)?;
        // Quad permutations and DPP8 stay in groups the pixel layout shares.
        let quad = matches!(dpp, Dpp::Row { ctrl: 0..=0xFF, .. });
        let mesh_quad = self.s.mesh.is_some() && quad;
        if !mesh_quad {
            self.cross_lane(quad)?;
        }
        // Pixel-stage quad permutations lower via DXIL quad intrinsics (`quad_read`).
        let ps_quad_perm: Option<[u32; 4]> = if self.s.pixel {
            match dpp {
                Dpp::Row { ctrl, .. } if ctrl <= 0xFF => {
                    Some([0, 1, 2, 3].map(|slot| (u32::from(ctrl) >> (slot * 2)) & 3))
                }
                _ => None,
            }
        } else {
            None
        };
        if let Some(perm) = ps_quad_perm {
            if matches!(
                dpp,
                Dpp::Row {
                    row_mask: 0xF,
                    bank_mask: 0xF,
                    ..
                }
            ) {
                return Ok((self.quad_read(x, perm), None));
            }
        }
        let c = self.cur;
        let lane = self.lane_index();
        let k = |l: &mut Self, n: u32| l.s.m.i32(n);
        let (sixteen_mask, low) = (k(self, !15), k(self, 15));
        let row = self.s.m.bin(c, Bin::And, lane, sixteen_mask);
        let pos = self.s.m.bin(c, Bin::And, lane, low);
        // Source lane, and whether it lies in the row.
        let (src, inside, masks, zero) = match dpp {
            Dpp::Lanes { sel, .. } => {
                let (seven, not7, three) = (k(self, 7), k(self, !7), k(self, 3));
                let p = self.s.m.bin(c, Bin::And, lane, seven);
                let sh = self.s.m.bin(c, Bin::Mul, p, three);
                let sel = k(self, sel);
                let pick = self.s.m.bin(c, Bin::LShr, sel, sh);
                let pick = self.s.m.bin(c, Bin::And, pick, seven);
                let base = self.s.m.bin(c, Bin::And, lane, not7);
                (self.s.m.bin(c, Bin::Or, base, pick), None, None, false)
            }
            Dpp::Row {
                ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                ..
            } => {
                let n = u32::from(ctrl & 15);
                let (src, inside) = match ctrl {
                    0..=0xFF => {
                        let (three, one, not3) = (k(self, 3), k(self, 1), k(self, !3));
                        let p = self.s.m.bin(c, Bin::And, lane, three);
                        let sh = self.s.m.bin(c, Bin::Shl, p, one);
                        let perm = k(self, u32::from(ctrl));
                        let pick = self.s.m.bin(c, Bin::LShr, perm, sh);
                        let pick = self.s.m.bin(c, Bin::And, pick, three);
                        let base = self.s.m.bin(c, Bin::And, lane, not3);
                        (self.s.m.bin(c, Bin::Or, base, pick), None)
                    }
                    0x101..=0x10F | 0x111..=0x11F => {
                        let nn = k(self, n);
                        let left = ctrl < 0x110;
                        let (op, p) = if left {
                            (Bin::Add, pred::IULT)
                        } else {
                            (Bin::Sub, pred::IUGE)
                        };
                        let s = self.s.m.bin(c, op, lane, nn);
                        // Left: pos + n < 16; right: pos >= n.
                        let bound = if left { k(self, 16 - n) } else { nn };
                        (s, Some(self.s.m.cmp(c, p, pos, bound)))
                    }
                    0x121..=0x12F => {
                        let nn = k(self, n);
                        let t = self.s.m.bin(c, Bin::Sub, pos, nn);
                        let t = self.s.m.bin(c, Bin::And, t, low);
                        (self.s.m.bin(c, Bin::Or, row, t), None)
                    }
                    0x140 | 0x141 => {
                        let m = k(self, if ctrl == 0x140 { 15 } else { 7 });
                        let t = self.s.m.bin(c, Bin::Xor, lane, m);
                        (t, None)
                    }
                    0x150..=0x15F => {
                        let nn = k(self, n);
                        (self.s.m.bin(c, Bin::Or, row, nn), None)
                    }
                    0x160..=0x16F => {
                        let nn = k(self, n);
                        (self.s.m.bin(c, Bin::Xor, lane, nn), None)
                    }
                    _ => return Err("a DPP lane pattern"),
                };
                let masks = (row_mask != 0xF || bank_mask != 0xF).then_some((row_mask, bank_mask));
                (src, inside, masks, bound_ctrl)
            }
        };
        let mut r = match (ps_quad_perm, mesh_quad) {
            (Some(perm), _) => self.quad_read(x, perm),
            (None, true) => self.quad_pick(x, src),
            (None, false) => self.read_lane(x, src),
        };
        let mut enable = None;
        if let Some(inside) = inside {
            if zero {
                let z = k(self, 0);
                r = self.s.m.select(c, inside, r, z);
            } else {
                enable = Some(inside);
            }
        }
        if let Some((rows, banks)) = masks {
            // Row (16 lanes) and bank (4 lanes of a row) write masks.
            let (four, two, three) = (k(self, 4), k(self, 2), k(self, 3));
            let row_idx = self.s.m.bin(c, Bin::LShr, lane, four);
            let row_idx = self.s.m.bin(c, Bin::And, row_idx, three);
            let bi = self.s.m.bin(c, Bin::LShr, lane, two);
            let bi = self.s.m.bin(c, Bin::And, bi, three);
            let (rm, bm) = (k(self, u32::from(rows)), k(self, u32::from(banks)));
            let rb = self.s.m.bin(c, Bin::LShr, rm, row_idx);
            let bb = self.s.m.bin(c, Bin::LShr, bm, bi);
            let both = self.s.m.bin(c, Bin::And, rb, bb);
            let (one, z) = (k(self, 1), k(self, 0));
            let both = self.s.m.bin(c, Bin::And, both, one);
            let on = self.s.m.cmp(c, pred::NE, both, z);
            enable = Some(match enable {
                Some(e) => self.s.m.bin(c, Bin::And, e, on),
                None => on,
            });
        }
        Ok((r, enable))
    }

    fn valu_op(&mut self, inst: &Inst, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        let c = self.cur;
        let f = |l: &mut Self, k| l.fsrc(inst, k);
        let s = |l: &mut Self, k| l.src(inst, k);
        let float = |l: &mut Self, r: V| l.write_f(inst, r, guard);
        let int = |l: &mut Self, r: V| l.write_i(inst, r, guard);
        if let Some(r) = self.valu16(inst, name, guard) {
            return r;
        }
        if let Some(op) = name.strip_prefix("v_pk_") {
            return self.packed16(inst, op, guard);
        }
        match name {
            "v_mad_u64_u32" => {
                // a * b + c, c and the result 64 bits wide; the carry out
                // of the sum is this lane's bit of the mask it names.
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let x = self.src64(inst, 2)?;
                let i64t = self.s.m.int(64);
                self.s.flags |= flags::INT64;
                let a = self.s.m.cast(c, Cast::ZExt, a, i64t);
                let b = self.s.m.cast(c, Cast::ZExt, b, i64t);
                let product = self.s.m.bin(c, Bin::Mul, a, b);
                let r = self.s.m.bin(c, Bin::Add, product, x);
                let carry = self.s.m.cmp(c, pred::IULT, r, x);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 64-bit result");
                };
                let (lo, hi) = self.split64(r);
                self.write(inst, Reg::V(reg), lo, guard);
                self.write(inst, Reg::V(reg + 1), hi, guard);
                if let Some(Operand::Scalar { code, .. }) = v.carry
                    && let Some(w) = inst.write(Reg::S(code))
                {
                    self.lane_bits.insert(w, carry);
                }
                for &(_, w) in &inst.writes {
                    self.vals
                        .entry(w)
                        .or_insert(Val::Missing("a lane mask read as data"));
                }
                Ok(())
            }
            "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => {
                let n = s(self, 0)?;
                let x = self.src64(inst, 1)?;
                let i64t = self.s.m.int(64);
                let k63 = self.s.m.i32(63);
                let n = self.s.m.bin(c, Bin::And, n, k63);
                let n = self.s.m.cast(c, Cast::ZExt, n, i64t);
                let op = match name {
                    "v_lshlrev_b64" => Bin::Shl,
                    "v_lshrrev_b64" => Bin::LShr,
                    _ => Bin::AShr,
                };
                let r = self.s.m.bin(c, op, x, n);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 64-bit result");
                };
                let (lo, hi) = self.split64(r);
                self.write(inst, Reg::V(reg), lo, guard);
                self.write(inst, Reg::V(reg + 1), hi, guard);
                Ok(())
            }
            "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubema_f32" => {
                // Cube-map face coordinates (AMD's ISA): the major axis is z
                // when |z| >= |x| and |z| >= |y|, else y when |y| >= |x|,
                // else x.
                let (x, y, z) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let (ax, ay, az) = (self.unary(6, x), self.unary(6, y), self.unary(6, z));
                let zx = self.s.m.cmp(c, pred::OGE, az, ax);
                let zy = self.s.m.cmp(c, pred::OGE, az, ay);
                let zmaj = self.s.m.bin(c, Bin::And, zx, zy);
                let ymaj = self.s.m.cmp(c, pred::OGE, ay, ax);
                let zero = self.s.m.f32(0);
                let neg = |l: &mut Self, v: V| l.s.m.cmp(c, pred::OLT, v, zero);
                let minus = |l: &mut Self, v: V| {
                    let z = l.s.m.f32(0x8000_0000);
                    l.s.m.bin(c, Bin::Sub, z, v)
                };
                let pick = |l: &mut Self, zv: V, yv: V, xv: V| {
                    let t = l.s.m.select(c, ymaj, yv, xv);
                    l.s.m.select(c, zmaj, zv, t)
                };
                let r = match name {
                    "v_cubeid_f32" => {
                        let k = |l: &mut Self, v: f32| l.s.m.f32(v.to_bits());
                        let (nz, ny, nx) = (neg(self, z), neg(self, y), neg(self, x));
                        let (f5, f4, f3, f2, f1, f0) = (
                            k(self, 5.0),
                            k(self, 4.0),
                            k(self, 3.0),
                            k(self, 2.0),
                            k(self, 1.0),
                            k(self, 0.0),
                        );
                        let zf = self.s.m.select(c, nz, f5, f4);
                        let yf = self.s.m.select(c, ny, f3, f2);
                        let xf = self.s.m.select(c, nx, f1, f0);
                        pick(self, zf, yf, xf)
                    }
                    "v_cubesc_f32" => {
                        let (nz, nx) = (neg(self, z), neg(self, x));
                        let (mx, mz) = (minus(self, x), minus(self, z));
                        let zf = self.s.m.select(c, nz, mx, x);
                        let xf = self.s.m.select(c, nx, z, mz);
                        pick(self, zf, x, xf)
                    }
                    "v_cubetc_f32" => {
                        let ny = neg(self, y);
                        let (my, mz) = (minus(self, y), minus(self, z));
                        let yf = self.s.m.select(c, ny, mz, z);
                        pick(self, my, yf, my)
                    }
                    _ => {
                        let t = pick(self, z, y, x);
                        let two = self.s.m.f32(2.0f32.to_bits());
                        self.s.m.bin(c, Bin::Mul, t, two)
                    }
                };
                float(self, r)
            }
            "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" => {
                // M0 indexes the source (movrels), the destination (movreld)
                // or both, from the encoded register up to the program's
                // VGPR count (the registers the instruction reads or writes).
                let m0 = self.i32_of(inst.read(Reg::S(crate::ir::M0)).ok_or("M0")?)?;
                let (
                    Some(&Operand::Vector { reg: sreg, .. }),
                    Some(Operand::Vector { reg: dreg, .. }),
                ) = (v.src.first(), v.dst)
                else {
                    return Err("an M0-relative move");
                };
                let indexed_src = name != "v_movreld_b32";
                let value = if indexed_src {
                    let mut source_regs = Vec::new();
                    for k in 0..=255u8.saturating_sub(sreg) {
                        let Some(x) = inst.read(Reg::V(sreg + k)) else {
                            break;
                        };
                        source_regs.push(self.i32_of(x)?);
                    }
                    self.indexed_read(c, m0, source_regs)
                } else {
                    s(self, 0)?
                };
                if name == "v_movrels_b32" {
                    return int(self, value);
                }
                for k in 0..=255u8.saturating_sub(dreg) {
                    let Some(_) = inst.write(Reg::V(dreg + k)) else {
                        break;
                    };
                    let old = match inst.read(Reg::V(dreg + k)) {
                        Some(o) => self.i32_of(o)?,
                        None => self.s.m.i32(0),
                    };
                    let kk = self.s.m.i32(u32::from(k));
                    let is = self.s.m.cmp(c, pred::EQ, m0, kk);
                    let x = self.s.m.select(c, is, value, old);
                    self.write_placed(inst, Reg::V(dreg + k), x, guard);
                }
                Ok(())
            }
            "v_swap_b32" => {
                let (
                    Some(&Operand::Vector { reg: sreg, .. }),
                    Some(Operand::Vector { reg: dreg, .. }),
                ) = (v.src.first(), v.dst)
                else {
                    return Err("v_swap_b32");
                };
                let a = self.i32_of(inst.read(Reg::V(dreg)).ok_or("v_swap_b32")?)?;
                let b = self.i32_of(inst.read(Reg::V(sreg)).ok_or("v_swap_b32")?)?;
                self.write_placed(inst, Reg::V(dreg), b, guard);
                if dreg != sreg {
                    self.write_placed(inst, Reg::V(sreg), a, guard);
                }
                Ok(())
            }
            "v_ffbh_u32" | "v_ffbh_i32" => {
                // Counted from the top bit, -1 when none (DXIL's too).
                let a = s(self, 0)?;
                let op = if name == "v_ffbh_u32" { 33 } else { 34 };
                let r = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, op, &[a]);
                int(self, r)
            }
            "v_mov_b32" => {
                if v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 {
                    let a = f(self, 0)?;
                    return float(self, a);
                }
                let a = s(self, 0)?;
                int(self, a)
            }
            "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32"
            | "v_max_f32" | "v_min_f32" => {
                let (a, bb) = (f(self, 0)?, f(self, 1)?);
                let r = match name {
                    "v_add_f32" => self.s.m.bin(c, Bin::Add, a, bb),
                    "v_sub_f32" => self.s.m.bin(c, Bin::Sub, a, bb),
                    "v_subrev_f32" => self.s.m.bin(c, Bin::Sub, bb, a),
                    "v_mul_f32" => self.s.m.bin(c, Bin::Mul, a, bb),
                    "v_mul_legacy_f32" => {
                        let prod = self.legacy_mul(inst, a, bb);
                        prod
                    }
                    "v_max_f32" => self.max_min(true, a, bb),
                    _ => self.max_min(false, a, bb),
                };
                float(self, r)
            }
            "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" => {
                // shortcut: DXIL has no fused f32 multiply-add; FMad lets the driver fuse.
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let r = self.fmad(a, bb, cc);
                float(self, r)
            }
            "v_div_scale_f32" => {
                // RDNA2 ISA: src0 = value to scale, src1 = denominator, src2 = numerator.
                let (a, den, num) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let (ai, ni, di) = (self.as_int(a), self.as_int(num), self.as_int(den));
                let (k23, k255, kabs) = (
                    self.s.m.i32(23),
                    self.s.m.i32(0xFF),
                    self.s.m.i32(0x7FFF_FFFF),
                );
                let (zero, k23_exp, k232_exp, k96) = (
                    self.s.m.i32(0),
                    self.s.m.i32(23),
                    self.s.m.i32(232),
                    self.s.m.i32(96),
                );
                let exp_of = |l: &mut Self, x: V| {
                    let s = l.s.m.bin(c, Bin::LShr, x, k23);
                    l.s.m.bin(c, Bin::And, s, k255)
                };
                let (e1, e2) = (exp_of(self, ni), exp_of(self, di));
                let n_abs = self.s.m.bin(c, Bin::And, ni, kabs);
                let d_abs = self.s.m.bin(c, Bin::And, di, kabs);
                let z1 = self.s.m.cmp(c, pred::EQ, n_abs, zero);
                let z2 = self.s.m.cmp(c, pred::EQ, d_abs, zero);
                let any_zero = self.s.m.bin(c, Bin::Or, z1, z2);
                let special = {
                    let s1 = self.s.m.cmp(c, pred::EQ, e1, k255);
                    let s2 = self.s.m.cmp(c, pred::EQ, e2, k255);
                    let a12 = self.s.m.bin(c, Bin::Or, s1, s2);
                    self.s.m.bin(c, Bin::Or, a12, any_zero)
                };
                let is_den = self.s.m.cmp(c, pred::EQ, ai, di);
                let diff = self.s.m.bin(c, Bin::Sub, e2, e1);
                let den_tiny = self.s.m.cmp(c, pred::IULE, e2, k23_exp);
                let den_huge = self.s.m.cmp(c, pred::IUGE, e2, k232_exp);
                let num_tiny_exp = self.s.m.cmp(c, pred::IULE, e1, k23_exp);
                let num_huge = self.s.m.cmp(c, pred::IUGE, e1, k232_exp);
                let num_gap = self.s.m.cmp(c, pred::SGE, diff, k96);
                let not_den_huge = {
                    let t = self.s.m.bool(true);
                    self.s.m.bin(c, Bin::Xor, den_huge, t)
                };
                let num_gap = self.s.m.bin(c, Bin::And, num_gap, not_den_huge);
                let num_tiny = self.s.m.bin(c, Bin::Or, num_tiny_exp, num_gap);
                let up_raw = self.s.m.select(c, is_den, den_tiny, num_tiny);
                let dn_raw = self.s.m.select(c, is_den, den_huge, num_huge);
                let not_special = {
                    let t = self.s.m.bool(true);
                    self.s.m.bin(c, Bin::Xor, special, t)
                };
                let up = self.s.m.bin(c, Bin::And, up_raw, not_special);
                let dn = self.s.m.bin(c, Bin::And, dn_raw, not_special);
                let uncancelled = {
                    let x_tiny = self.s.m.bin(c, Bin::Xor, den_tiny, num_tiny);
                    let x_huge = self.s.m.bin(c, Bin::Xor, den_huge, num_huge);
                    self.s.m.bin(c, Bin::Or, x_tiny, x_huge)
                };
                let flag_raw = self.s.m.select(c, is_den, uncancelled, up_raw);
                let flag = self.s.m.bin(c, Bin::And, flag_raw, not_special);
                let k_up = self.s.m.f32(0x5F80_0000);
                let k_dn = self.s.m.f32(0x1F80_0000);
                let a_up = self.s.m.bin(c, Bin::Mul, a, k_up);
                let a_dn = self.s.m.bin(c, Bin::Mul, a, k_dn);
                let r = self.s.m.select(c, dn, a_dn, a);
                let r = self.s.m.select(c, up, a_up, r);
                let qnan = self.s.m.f32(0x7FC0_0000);
                let r = self.s.m.select(c, any_zero, qnan, r);
                float(self, r)?;
                if let Some(Operand::Scalar { code, .. }) = v.carry
                    && let Some(w) = inst.write(Reg::S(code))
                {
                    self.lane_bits.insert(w, flag);
                }
                for &(_, w) in &inst.writes {
                    self.vals
                        .entry(w)
                        .or_insert(Val::Missing("a lane mask read as data"));
                }
                Ok(())
            }
            "v_div_fmas_f32" => {
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let m = inst
                    .read(Reg::S(crate::ir::VCC))
                    .and_then(|v| self.x.st.masks.get(&v).copied())
                    .ok_or("v_div_fmas_f32 without VCC")?;
                let vcc = self.boolean(m, c)?;
                let tmp = self.fmad(a, bb, cc);
                let ci = self.as_int(cc);
                let (k23, k255, k128) = (self.s.m.i32(23), self.s.m.i32(0xFF), self.s.m.i32(128));
                let sh = self.s.m.bin(c, Bin::LShr, ci, k23);
                let exp = self.s.m.bin(c, Bin::And, sh, k255);
                let exp_ge = self.s.m.cmp(c, pred::IUGE, exp, k128);
                let (k_up, k_dn) = (self.s.m.f32(0x5F80_0000), self.s.m.f32(0x1F80_0000));
                let scale = self.s.m.select(c, exp_ge, k_up, k_dn);
                let scaled = self.s.m.bin(c, Bin::Mul, tmp, scale);
                let r = self.s.m.select(c, vcc, scaled, tmp);
                float(self, r)
            }
            "v_div_fixup_f32" => {
                let (q, den, num) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let (qi, di, ni) = (self.as_int(q), self.as_int(den), self.as_int(num));
                let (ksign, kabs, kinf) = (
                    self.s.m.i32(0x8000_0000),
                    self.s.m.i32(0x7FFF_FFFF),
                    self.s.m.i32(0x7F80_0000),
                );
                let (kqnan_bit, kneg_qnan, zero) = (
                    self.s.m.i32(0x0040_0000),
                    self.s.m.i32(0xFFC0_0000),
                    self.s.m.i32(0),
                );
                let sign = {
                    let x = self.s.m.bin(c, Bin::Xor, ni, di);
                    self.s.m.bin(c, Bin::And, x, ksign)
                };
                let q_abs = self.s.m.bin(c, Bin::And, qi, kabs);
                let d_abs = self.s.m.bin(c, Bin::And, di, kabs);
                let n_abs = self.s.m.bin(c, Bin::And, ni, kabs);
                let q_nan = self.s.m.cmp(c, pred::IUGT, q_abs, kinf);
                let d_nan = self.s.m.cmp(c, pred::IUGT, d_abs, kinf);
                let n_nan = self.s.m.cmp(c, pred::IUGT, n_abs, kinf);
                let d_inf = self.s.m.cmp(c, pred::EQ, d_abs, kinf);
                let n_inf = self.s.m.cmp(c, pred::EQ, n_abs, kinf);
                let d_zero = self.s.m.cmp(c, pred::EQ, d_abs, zero);
                let n_zero = self.s.m.cmp(c, pred::EQ, n_abs, zero);
                let both_inf = self.s.m.bin(c, Bin::And, n_inf, d_inf);
                let both_zero = self.s.m.bin(c, Bin::And, n_zero, d_zero);
                let invalid = self.s.m.bin(c, Bin::Or, both_inf, both_zero);
                let produce_inf = self.s.m.bin(c, Bin::Or, n_inf, d_zero);
                let produce_zero = self.s.m.bin(c, Bin::Or, d_inf, n_zero);
                let signed_q = self.s.m.bin(c, Bin::Or, sign, q_abs);
                let signed_inf = self.s.m.bin(c, Bin::Or, sign, kinf);
                let n_qnan = self.s.m.bin(c, Bin::Or, ni, kqnan_bit);
                let d_qnan = self.s.m.bin(c, Bin::Or, di, kqnan_bit);
                // Precedence order (highest wins): numerator NaN > denominator NaN > invalid
                // (0/0, Inf/Inf) > signed Inf > signed zero > quotient-NaN overflow > signed_q.
                // `produce_zero` overrides `q_nan` so `0 / x` and `x / Inf` yield signed zero
                // even when intermediate `v_div_scale_f32` / FMA terms produced qNaN.
                let res = self.s.m.select(c, q_nan, signed_inf, signed_q);
                let res = self.s.m.select(c, produce_zero, sign, res);
                let res = self.s.m.select(c, produce_inf, signed_inf, res);
                let res = self.s.m.select(c, invalid, kneg_qnan, res);
                let res = self.s.m.select(c, d_nan, d_qnan, res);
                let res = self.s.m.select(c, n_nan, n_qnan, res);
                let rf = self.as_float(res);
                float(self, rf)
            }
            "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32" => {
                let (a, bb) = (f(self, 0)?, f(self, 1)?);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("an accumulator");
                };
                let acc = inst.read(Reg::V(reg)).ok_or("an accumulator")?;
                let acc = match self.floats.get(&acc) {
                    Some(&x) => x,
                    None => {
                        let x = self.i32_of(acc)?;
                        self.as_float(x)
                    }
                };
                let r = match name {
                    "v_fmac_f32" => self.fmad(a, bb, acc),
                    "v_mac_f32" => {
                        let m = self.s.m.bin(c, Bin::Mul, a, bb);
                        self.s.m.bin(c, Bin::Add, m, acc)
                    }
                    _ => {
                        let prod = self.legacy_mul(inst, a, bb);
                        self.s.m.bin(c, Bin::Add, prod, acc)
                    }
                };
                float(self, r)
            }
            "v_mad_f32" | "v_madak_f32" | "v_madmk_f32" | "v_mad_legacy_f32" => {
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let m = match name {
                    "v_mad_legacy_f32" => self.legacy_mul(inst, a, bb),
                    _ => self.s.m.bin(c, Bin::Mul, a, bb),
                };
                let r = self.s.m.bin(c, Bin::Add, m, cc);
                float(self, r)
            }
            "v_max3_f32" | "v_min3_f32" | "v_med3_f32" => {
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let r = match name {
                    "v_max3_f32" => {
                        let t = self.max_min(true, a, bb);
                        self.max_min(true, t, cc)
                    }
                    "v_min3_f32" => {
                        let t = self.max_min(false, a, bb);
                        self.max_min(false, t, cc)
                    }
                    _ => self.med3(a, bb, cc),
                };
                float(self, r)
            }
            "v_rcp_f32" | "v_rcp_iflag_f32" => {
                // shortcut: the hardware reciprocal is approximate (1 ULP); this divides.
                let a = f(self, 0)?;
                let one = self.s.m.f32(1.0f32.to_bits());
                let r = self.s.m.bin(c, Bin::SDiv, one, a);
                float(self, r)
            }
            "v_rsq_f32" | "v_sqrt_f32" | "v_log_f32" | "v_exp_f32" | "v_fract_f32"
            | "v_trunc_f32" | "v_floor_f32" | "v_ceil_f32" | "v_rndne_f32" | "v_sin_f32"
            | "v_cos_f32" => {
                let a = f(self, 0)?;
                let op = match name {
                    "v_rsq_f32" => 25,
                    "v_sqrt_f32" => 24,
                    "v_log_f32" => 23,
                    "v_exp_f32" => 21,
                    "v_fract_f32" => 22,
                    "v_trunc_f32" => 29,
                    "v_floor_f32" => 27,
                    "v_ceil_f32" => 28,
                    "v_rndne_f32" => 26,
                    "v_sin_f32" => 13,
                    _ => 12,
                };
                let r = match op {
                    12 | 13 => self.trig_turns(a, op == 12),
                    22 => self.fract(a, 1.0, f32::from_bits(0x3F7F_FFFF)),
                    _ => self.unary(op, a),
                };
                float(self, r)
            }
            "v_cvt_i32_f32" | "v_cvt_u32_f32" | "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32" => {
                let mut a = f(self, 0)?;
                if name == "v_cvt_rpi_i32_f32" {
                    let h = self.s.m.f32(0.5f32.to_bits());
                    a = self.s.m.bin(c, Bin::Add, a, h);
                }
                if name != "v_cvt_i32_f32" && name != "v_cvt_u32_f32" {
                    a = self.unary(27, a);
                }
                // D3D's conversions saturate and give 0 for NaN, as the
                // hardware does (checked on the RX 6700 XT and WARP).
                let op = if name == "v_cvt_u32_f32" {
                    Cast::FpToUi
                } else {
                    Cast::FpToSi
                };
                let r = self.s.m.cast(c, op, a, self.s.t.i32);
                int(self, r)
            }
            "v_permlane16_b32" | "v_permlanex16_b32" => {
                // Each lane reads src0 of a lane of its own 32-lane half,
                // picked by nibble (lane & 15) of {src2, src1}: within its
                // own row of 16 (`v_permlane16`) or the other row of its
                // half (`v_permlanex16`). The pick stays inside a half, so a
                // console wave of 64 run as two host waves of 32 needs no
                // exchange.
                // shortcut: a source lane with EXEC clear is read as the host
                // gives it (the console keeps vdst unless op_sel's fetch
                // inactive bit is set).
                self.cross_lane(false)?;
                let x = s(self, 0)?;
                let (s1, s2) = (s(self, 1)?, s(self, 2)?);
                let i32t = self.s.t.i32;
                let lane = self
                    .s
                    .op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
                let [k15, k8, k7, k2, k16, not31, not15] =
                    [15, 8, 7, 2, 16, !31, !15].map(|x| self.s.m.i32(x));
                let low = self.s.m.bin(c, Bin::And, lane, k15);
                // nibble `low` of the 64-bit selector: src1 holds lanes 0-7
                let hi_word = self.s.m.cmp(c, pred::IUGE, low, k8);
                let word = self.s.m.select(c, hi_word, s2, s1);
                let n = self.s.m.bin(c, Bin::And, low, k7);
                let sh = self.s.m.bin(c, Bin::Shl, n, k2);
                let pick = self.s.m.bin(c, Bin::LShr, word, sh);
                let pick = self.s.m.bin(c, Bin::And, pick, k15);
                let row = if name == "v_permlanex16_b32" {
                    // the other row of this half
                    let half = self.s.m.bin(c, Bin::And, lane, not31);
                    let other = self.s.m.bin(c, Bin::And, lane, k16);
                    let other = self.s.m.bin(c, Bin::Xor, other, k16);
                    self.s.m.bin(c, Bin::Or, half, other)
                } else {
                    self.s.m.bin(c, Bin::And, lane, not15)
                };
                let from = self.s.m.bin(c, Bin::Or, row, pick);
                let r = self.read_lane(x, from);
                int(self, r)
            }
            "v_cvt_f32_f64" => self
                .f64_source_as_f32(inst)
                .and_then(|narrowed| float(self, narrowed)),
            "v_cvt_f32_i32" | "v_cvt_f32_u32" | "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1"
            | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                let mut a = s(self, 0)?;
                if let Some(n) = name.strip_prefix("v_cvt_f32_ubyte") {
                    let sh = self.s.m.i32(8 * u32::from(n.as_bytes()[0] - b'0'));
                    let ff = self.s.m.i32(0xff);
                    a = self.s.m.bin(c, Bin::LShr, a, sh);
                    a = self.s.m.bin(c, Bin::And, a, ff);
                }
                let op = if name == "v_cvt_f32_i32" {
                    Cast::SiToFp
                } else {
                    Cast::UiToFp
                };
                let r = self.s.m.cast(c, op, a, self.s.t.f32);
                float(self, r)
            }
            "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                // Each source is f32, or with op_sel_hi the low (op_sel: high)
                // f16 half; neg_hi is the absolute value here.
                let mut xs = Vec::new();
                for i in 0..3 {
                    let op = v.src.get(i).ok_or("a missing operand")?;
                    let mut x = if v.opsel_hi >> i & 1 != 0 {
                        let x = self.f16_operand(inst, op)?;
                        let h = if v.opsel >> i & 1 != 0 {
                            let k16 = self.s.m.i32(16);
                            self.s.m.bin(c, Bin::LShr, x, k16)
                        } else {
                            x
                        };
                        self.s
                            .op(c, "legacyF16ToF32", Attr::ReadNone, self.s.t.f32, 131, &[h])
                    } else {
                        let x = self.operand(inst, op)?;
                        self.as_float(x)
                    };
                    if v.neg_hi >> i & 1 != 0 {
                        x = self.unary(6, x);
                    }
                    if v.neg >> i & 1 != 0 {
                        let z = self.s.m.f32(0x8000_0000);
                        x = self.s.m.bin(c, Bin::Sub, z, x);
                    }
                    xs.push(x);
                }
                let mut r = self.fmad(xs[0], xs[1], xs[2]);
                if name == "v_fma_mix_f32" {
                    return float(self, r);
                }
                if v.clamp {
                    r = self.unary(7, r);
                }
                // The f16 result goes to one half; the other half stays.
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a mixed-precision result");
                };
                // Fallback to zero if the untouched half had no prior lowered value.
                let prev_dword = inst
                    .read(Reg::V(reg))
                    .and_then(|val_id| self.i32_of(val_id).ok())
                    .unwrap_or_else(|| self.s.m.i32(0));
                let packed_half = self.f16_narrow(r);
                let (keep, h) = if name == "v_fma_mixhi_f16" {
                    let k16 = self.s.m.i32(16);
                    (0xFFFF, self.s.m.bin(c, Bin::Shl, packed_half, k16))
                } else {
                    (0xFFFF_0000, packed_half)
                };
                let keep = self.s.m.i32(keep);
                let old = self.s.m.bin(c, Bin::And, prev_dword, keep);
                let x = self.s.m.bin(c, Bin::Or, old, h);
                self.write(inst, Reg::V(reg), x, guard);
                Ok(())
            }
            "v_cvt_pkrtz_f16_f32" => {
                let (a, bb) = (f(self, 0)?, f(self, 1)?);
                // Always rounds toward zero regardless of MODE.
                let lo_h = self.f16_bits(a, true);
                let hi_h = self.f16_bits(bb, true);
                let sh = self.s.m.i32(16);
                let hi = self.s.m.bin(c, Bin::Shl, hi_h, sh);
                let r = self.s.m.bin(c, Bin::Or, lo_h, hi);
                int(self, r)
            }
            "v_cvt_f16_f32" if v.opsel == 0 => {
                // Uses active MODE FP16 rounding into the destination's low 16 bits.
                let src_f = f(self, 0)?;
                let narrowed = self.f16_narrow(src_f);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 16-bit result outside a VGPR");
                };
                let r = self.low_half(inst, reg, narrowed);
                int(self, r)
            }
            "v_pack_b32_f16" => {
                // Two f16 sources (op_sel: their high halves; abs and neg on
                // the sign bit) into the low and high half.
                let mut halves = Vec::new();
                for k in 0..2 {
                    let op = v.src.get(k).ok_or("a missing operand")?;
                    let mut x = self.f16_operand(inst, op)?;
                    if v.opsel >> k & 1 != 0 {
                        let k16 = self.s.m.i32(16);
                        x = self.s.m.bin(c, Bin::LShr, x, k16);
                    }
                    let mask = if v.abs >> k & 1 != 0 { 0x7FFF } else { 0xFFFF };
                    let mask = self.s.m.i32(mask);
                    x = self.s.m.bin(c, Bin::And, x, mask);
                    if v.neg >> k & 1 != 0 {
                        let sign = self.s.m.i32(0x8000);
                        x = self.s.m.bin(c, Bin::Xor, x, sign);
                    }
                    halves.push(x);
                }
                let k16 = self.s.m.i32(16);
                let hi = self.s.m.bin(c, Bin::Shl, halves[1], k16);
                let r = self.s.m.bin(c, Bin::Or, halves[0], hi);
                int(self, r)
            }
            "v_cvt_f32_f16" if v.opsel == 0 => {
                let a = s(self, 0)?;
                let r = self
                    .s
                    .op(c, "legacyF16ToF32", Attr::ReadNone, self.s.t.f32, 131, &[a]);
                float(self, r)
            }
            "v_cndmask_b32" => {
                let mask = match v.src.get(2) {
                    Some(&Operand::Scalar { code, .. }) => inst.read(Reg::S(code)),
                    _ => None,
                };
                const UNTRACKED: Why = "a select on an untracked mask";
                // When selecting between scalar-derived values, consume the broadcast comparison
                // predicate directly rather than masking it with EXEC.
                let broadcast_pred = if self.broadcast_free_active {
                    mask.filter(|m_id| self.free_bits.contains(m_id))
                        .and_then(|m_id| self.lane_bits.get(&m_id).copied())
                } else {
                    None
                };
                // An EXEC-masked select has no broadcast copy of its result.
                self.broadcast_free_active &= broadcast_pred.is_some();
                let cond = if let Some(pred_val) = broadcast_pred {
                    pred_val
                } else {
                    match mask.and_then(|m| self.x.st.masks.get(&m).copied()) {
                        Some(m) => self.boolean(m, c)?,
                        // A mask the code holds as a number (a constant bit
                        // pattern: every other lane, every other pair...):
                        // this lane's bit of it. Exact where host lanes are
                        // the console's.
                        None if self.mask_data == MaskData::Console => {
                            // Each host wave taken as a wave of its own has no
                            // console lane numbers to pick the bits by.
                            if self.local {
                                return Err("a constant lane mask in a half-wave");
                            }
                            let m = mask.ok_or(UNTRACKED)?;
                            let lo = self.i32_of(m).map_err(|_| UNTRACKED)?;
                            // wave64: the register after it holds lanes 32-63.
                            let high = match v.src.get(2) {
                                Some(&Operand::Scalar { code, .. }) if self.x.native.wave64 => {
                                    Some(inst.read(Reg::S(code + 1)).ok_or(UNTRACKED)?)
                                }
                                _ => None,
                            };
                            let hi = match high {
                                Some(h) => Some(self.i32_of(h).map_err(|_| UNTRACKED)?),
                                None => None,
                            };
                            self.cross_lane(false)?;
                            self.lane_bit(c, lo, hi)
                        }
                        None => return Err(UNTRACKED),
                    }
                };
                if v.abs != 0 || v.neg != 0 {
                    let (a, bb) = (f(self, 0)?, f(self, 1)?);
                    let r = self.s.m.select(c, cond, bb, a);
                    return float(self, r);
                }
                let (a, bb) = (s(self, 0)?, s(self, 1)?);
                let r = self.s.m.select(c, cond, bb, a);
                int(self, r)
            }
            "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32"
            | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
                // The carry (borrow) out is a lane mask: this lane's bit.
                let (mut a, mut bb) = (s(self, 0)?, s(self, 1)?);
                if name.contains("subrev") {
                    std::mem::swap(&mut a, &mut bb);
                }
                let cin = if name.ends_with("_ci_u32") {
                    let m = match v.src.get(2) {
                        Some(&Operand::Scalar { code, .. }) => inst.read(Reg::S(code)),
                        _ => None,
                    };
                    let m = m
                        .and_then(|m| self.x.st.masks.get(&m).copied())
                        .ok_or("a carry-in from an untracked mask")?;
                    Some(self.boolean(m, c)?)
                } else {
                    None
                };
                let (r, carry) = self.add_sub_carry(c, name.starts_with("v_add"), a, bb, cin);
                int(self, r)?;
                if let Some(Operand::Scalar { code, .. }) = v.carry
                    && let Some(w) = inst.write(Reg::S(code))
                {
                    self.lane_bits.insert(w, carry);
                }
                for &(_, w) in &inst.writes {
                    self.vals
                        .entry(w)
                        .or_insert(Val::Missing("a lane mask read as data"));
                }
                Ok(())
            }
            "v_readlane_b32" => {
                let (a, lane) = (s(self, 0)?, s(self, 1)?);
                // A computed lane in a pixel or vertex program is a host lane
                // (from a mask or `v_mbcnt`); a constant one is the console's.
                if self.mask_data == MaskData::Host && !matches!(lane, V::Const(_)) {
                    self.s.flags |= flags::WAVE_OPS;
                } else {
                    self.cross_lane(false)?;
                }
                if let Some(slot) = self.exchange.as_ref().map(|e| e.0) {
                    if self.local && self.local_any {
                        // this host wave's lane of that number (lanes 32..63 are 0..31 here)
                        let k31 = self.s.m.i32(31);
                        let here = self.s.m.bin(self.cur, Bin::And, lane, k31);
                        let r = self.read_lane(a, here);
                        return int(self, r);
                    }
                    if self.local {
                        return Err("a lane read in a half-wave");
                    }
                    if self.exchange.as_ref().is_some_and(|e| e.1) {
                        // a group of 32 or fewer: the lane is in this host wave
                        let r = self.read_lane(a, lane);
                        return int(self, r);
                    }
                    // the lane that holds it may be in the other host wave: it gives it through LDS
                    if !self.all_lanes(self.cur_ir) {
                        need(self.cur_ir);
                        return Err("a lane read where not every lane runs");
                    }
                    if matches!(self.batch_slots, Some(_)) {
                        let fetched = self.lane_reads(inst, a, lane);
                        return int(self, fetched);
                    }
                    let cl = self.console_lane();
                    let is = self.s.m.cmp(self.cur, pred::EQ, cl, lane);
                    let k = self.exchange_pair(slot);
                    let at = self.begin_guarded(Some(is));
                    let lds = self.s.lds();
                    let ptr = self.s.m.element(self.cur, lds, k);
                    self.s.m.store(self.cur, ptr, a);
                    self.end_guarded(at, &[]);
                    let c2 = self.cur;
                    self.group_sync(c2);
                    let ptr = self.s.m.element(c2, lds, k);
                    let r = self.s.m.load(c2, ptr);
                    self.group_sync(c2);
                    return int(self, r);
                }
                let r = self.read_lane(a, lane);
                int(self, r)
            }
            "v_writelane_b32" => {
                // The lane given takes the scalar; the others keep their value.
                let (a, lane) = (s(self, 0)?, s(self, 1)?);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a lane write");
                };
                let old = match inst.read(Reg::V(reg)) {
                    Some(o) => self.i32_of(o)?,
                    None => self.s.m.i32(0),
                };
                self.cross_lane(false)?;
                if self.local && !self.local_any {
                    return Err("a lane write in a half-wave");
                }
                let me = self.console_lane();
                let is = self.s.m.cmp(c, pred::EQ, me, lane);
                let r = self.s.m.select(c, is, a, old);
                int(self, r)
            }
            "v_readfirstlane_b32"
                if inst
                    .writes
                    .first()
                    .is_some_and(|w| self.x.res.waterfall.reads.contains(&w.1)) =>
            {
                // A waterfall loop's read of a descriptor dword: the lane's own.
                let a = s(self, 0)?;
                int(self, a)
            }
            "v_readfirstlane_b32"
                if matches!(v.src.first(), Some(&Operand::Vector { reg, .. })
                    if inst.read(Reg::V(reg)).is_some_and(|x| self.own_bits.alike.contains(&x))) =>
            {
                // The bits a loop over a wave OR has still to visit (`own_bits`): every lane of
                // the host wave holds the same, so the first lane's is the lane's own.
                let a = s(self, 0)?;
                int(self, a)
            }
            // A first-lane read of a value this lowering already holds in a form every lane
            // agrees on: that copy, with no wave operation.
            "v_readfirstlane_b32" if self.first_lane_copy(inst, v).is_some() => {
                let copy = self.first_lane_copy(inst, v).expect("checked by the guard");
                int(self, copy)
            }
            "v_readfirstlane_b32" => {
                let first = s(self, 0)?;
                // two host waves that exchange: the console's first lane may be in the other
                // one, unless every lane holds the same value
                let is_uniform_val = match v.src.first() {
                    Some(&Operand::Vector { reg, .. }) => {
                        inst.read(Reg::V(reg)).is_some_and(|v_id| {
                            if let Some(ref alike_map) = self.alike {
                                alike_map.holds(v_id, self.cur_ir)
                            } else {
                                self.uniform.contains(&v_id)
                            }
                        })
                    }
                    _ => true,
                };
                if is_uniform_val && self.alike.is_some() {
                    // Proven wave-uniform at this block; return the local value without wave shuffle.
                    return int(self, first);
                }
                let (mine, any) = self.first_lane(first, guard);
                let split_wave = self.exchange.as_ref().is_some_and(|ex| !ex.1) && !self.local;
                let r = if split_wave && !is_uniform_val {
                    if !self.all_lanes(self.cur_ir) {
                        // Divergent split-wave fallback: use this host wave's own first lane.
                        return int(self, mine);
                    }
                    let c = self.cur;
                    if guard.is_none() && super::shader_opt() & super::bitcode::opt::FIRST != 0 {
                        // Every lane is in EXEC: the console's first lane is
                        // lane 0, which the lower half of every console wave
                        // has. No half needs to ask the other whether it has
                        // a lane (an exchange of the constant 1: two group
                        // barriers), and the lower half's value is the answer.
                        let (lo, _) = self.exchange_halves(c, mine);
                        lo
                    } else {
                        let i32t = self.s.t.i32;
                        let has = self.s.m.cast(c, Cast::ZExt, any, i32t);
                        let (lo_has, hi_has) = self.exchange_halves(c, has);
                        let (lo, hi) = self.exchange_halves(c, mine);
                        let z = self.s.m.i32(0);
                        let in_lo = self.s.m.cmp(c, pred::NE, lo_has, z);
                        let in_hi = self.s.m.cmp(c, pred::NE, hi_has, z);
                        // neither half has a lane in EXEC: the console reads lane 0
                        let hi = self.s.m.select(c, in_hi, hi, lo);
                        self.s.m.select(c, in_lo, lo, hi)
                    }
                } else {
                    mine
                };
                let r = self.helper_reads_own(first, r);
                int(self, r)
            }
            _ => {
                let r = self.integer(inst, name)?;
                int(self, r)
            }
        }
    }

    /// Source 0 of `inst`, a double, narrowed to a float.
    fn f64_source_as_f32(&mut self, inst: &Inst) -> Result<V, Why> {
        let (low, high) = self.f64_pair(inst, 0)?;
        let narrowed = self.f64_to_f32_bits(low, high);
        Ok(self.as_float(narrowed))
    }

    /// Records a typed access through a table entry read as 16-bit halves.
    fn count_half_access(&mut self, slot: TableSlot) {
        self.half_views.insert(slot);
        self.half_accesses = self.half_accesses.wrapping_add(1);
    }

    /// A 64-bit source (a register pair; inline constants sign-extend).
    fn src64(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 || v.sdwa.is_some() || v.dpp.is_some() {
            return Err("64-bit operand modifiers");
        }
        let c = self.cur;
        let i64t = self.s.m.int(64);
        self.s.flags |= flags::INT64;
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let pair = |l: &mut Self, r: Reg, r1: Reg| -> Result<V, Why> {
            let lo = l.i32_of(inst.read(r).ok_or("an unread operand")?)?;
            let hi = l.i32_of(inst.read(r1).ok_or("an unread operand")?)?;
            Ok(l.join64(lo, hi))
        };
        match op {
            Operand::Vector { reg, .. } => pair(self, Reg::V(reg), Reg::V(reg + 1)),
            Operand::Scalar { code, .. } if code != NULL => {
                pair(self, Reg::S(code), Reg::S(code + 1))
            }
            Operand::Const(k @ 128..=208) => {
                let x = crate::resource::inline(k).ok_or("a special operand")?;
                Ok(self.s.m.int_const(i64t, i64::from(x as i32)))
            }
            _ => {
                // Literals and the null register: zero-extended.
                let x = self.operand(inst, &op)?;
                Ok(self.s.m.cast(c, Cast::ZExt, x, i64t))
            }
        }
    }

    /// Reads an IEEE-754 binary64 operand as `(lo, hi)` 32-bit words, applying
    /// `abs` and `neg` input modifiers on operand `k`.
    fn f64_pair(&mut self, inst: &Inst, k: usize) -> Result<(V, V), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.sdwa.is_some() || v.dpp.is_some() {
            return Err("64-bit operand modifiers");
        }
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let pair = |l: &mut Self, r: Reg, r1: Reg| -> Result<(V, V), Why> {
            let lo = l.i32_of(inst.read(r).ok_or("an unread operand")?)?;
            let hi = l.i32_of(inst.read(r1).ok_or("an unread operand")?)?;
            Ok((lo, hi))
        };
        let (lo, mut hi) = match op {
            Operand::Vector { reg, .. } => pair(self, Reg::V(reg), Reg::V(reg + 1))?,
            Operand::Scalar { code, .. } if code != NULL => {
                pair(self, Reg::S(code), Reg::S(code + 1))?
            }
            Operand::Const(128) => (self.s.m.i32(0), self.s.m.i32(0)),
            Operand::Const(c @ 240..=248) => {
                const INLINE_F64: [f64; 9] = [
                    0.5,
                    -0.5,
                    1.0,
                    -1.0,
                    2.0,
                    -2.0,
                    4.0,
                    -4.0,
                    std::f64::consts::FRAC_1_PI * 0.5,
                ];
                let bits = INLINE_F64[(c - 240) as usize].to_bits();
                (self.s.m.i32(bits as u32), self.s.m.i32((bits >> 32) as u32))
            }
            // GFX10 places a 32-bit literal in the high 32 bits of a 64-bit float operand.
            Operand::Literal(x) => (self.s.m.i32(0), self.s.m.i32(x)),
            _ => return Err("a 64-bit float operand"),
        };
        let c = self.cur;
        if v.abs >> k & 1 != 0 {
            let mask = self.s.m.i32(0x7FFF_FFFF);
            hi = self.s.m.bin(c, Bin::And, hi, mask);
        }
        if v.neg >> k & 1 != 0 {
            let sign = self.s.m.i32(0x8000_0000);
            hi = self.s.m.bin(c, Bin::Xor, hi, sign);
        }
        Ok((lo, hi))
    }

    /// Converts IEEE-754 binary64 `(lo, hi)` to binary32 bits with round-to-nearest-even,
    /// without requiring host `DOUBLES` (`f64`) support.
    fn f64_to_f32_bits(&mut self, lo: V, hi: V) -> V {
        let c = self.cur;
        let k0 = self.s.m.i32(0);
        let k1 = self.s.m.i32(1);
        let sign_mask = self.s.m.i32(0x8000_0000);
        let sign = self.s.m.bin(c, Bin::And, hi, sign_mask);

        let k20 = self.s.m.i32(20);
        let k7ff = self.s.m.i32(0x7FF);
        let exp64 = self.s.m.bin(c, Bin::LShr, hi, k20);
        let exp64 = self.s.m.bin(c, Bin::And, exp64, k7ff);

        let frac_mask = self.s.m.i32(0x000F_FFFF);
        let frac_hi = self.s.m.bin(c, Bin::And, hi, frac_mask);
        let frac_any = self.s.m.bin(c, Bin::Or, frac_hi, lo);
        let frac_nz = self.s.m.cmp(c, pred::NE, frac_any, k0);

        let k3 = self.s.m.i32(3);
        let k29 = self.s.m.i32(29);
        let m23_hi = self.s.m.bin(c, Bin::Shl, frac_hi, k3);
        let m23_lo = self.s.m.bin(c, Bin::LShr, lo, k29);
        let m23 = self.s.m.bin(c, Bin::Or, m23_hi, m23_lo);

        let rem_mask = self.s.m.i32(0x1FFF_FFFF);
        let rem = self.s.m.bin(c, Bin::And, lo, rem_mask);
        let half_rem = self.s.m.i32(0x1000_0000);
        let gt_half = self.s.m.cmp(c, pred::IUGT, rem, half_rem);
        let eq_half = self.s.m.cmp(c, pred::EQ, rem, half_rem);
        let m23_odd_bit = self.s.m.bin(c, Bin::And, m23, k1);
        let m23_odd = self.s.m.cmp(c, pred::NE, m23_odd_bit, k0);
        let tie_up = self.s.m.bin(c, Bin::And, eq_half, m23_odd);
        let norm_round = self.s.m.bin(c, Bin::Or, gt_half, tie_up);
        let norm_inc = self.s.m.select(c, norm_round, k1, k0);

        // Normal range: exp64 in [897, 1150] -> exp32 in [1, 254].
        let k896 = self.s.m.i32(896);
        let k23 = self.s.m.i32(23);
        let exp32 = self.s.m.bin(c, Bin::Sub, exp64, k896);
        let exp32_sh = self.s.m.bin(c, Bin::Shl, exp32, k23);
        let norm_body = self.s.m.bin(c, Bin::Add, exp32_sh, m23);
        let norm_body = self.s.m.bin(c, Bin::Add, norm_body, norm_inc);
        let norm_res = self.s.m.bin(c, Bin::Or, sign, norm_body);

        // Subnormal range: exp64 in [874, 896] -> shift in [1, 23].
        let k897 = self.s.m.i32(897);
        let k32 = self.s.m.i32(32);
        let k31 = self.s.m.i32(31);
        let imp = self.s.m.i32(0x0080_0000);
        let sig24 = self.s.m.bin(c, Bin::Or, imp, m23);
        let raw_shift = self.s.m.bin(c, Bin::Sub, k897, exp64);
        // Clamp shift to [1, 23] so shifts never produce poison outside the subnormal branch.
        let lt1 = self.s.m.cmp(c, pred::IULT, raw_shift, k1);
        let shift = self.s.m.select(c, lt1, k1, raw_shift);
        let gt23 = self.s.m.cmp(c, pred::IUGT, shift, k23);
        let shift = self.s.m.select(c, gt23, k23, shift);
        let sub_m = self.s.m.bin(c, Bin::LShr, sig24, shift);
        let inv_shift = self.s.m.bin(c, Bin::Sub, k32, shift);
        let lost = self.s.m.bin(c, Bin::Shl, sig24, inv_shift);
        let round_bit = self.s.m.bin(c, Bin::LShr, lost, k31);
        let round_on = self.s.m.cmp(c, pred::NE, round_bit, k0);
        let low31 = self.s.m.i32(0x7FFF_FFFF);
        let lost_lo = self.s.m.bin(c, Bin::And, lost, low31);
        let sticky = self.s.m.bin(c, Bin::Or, lost_lo, rem);
        let sticky_on = self.s.m.cmp(c, pred::NE, sticky, k0);
        let sub_odd_bit = self.s.m.bin(c, Bin::And, sub_m, k1);
        let sub_odd = self.s.m.cmp(c, pred::NE, sub_odd_bit, k0);
        let sub_tie = self.s.m.bin(c, Bin::Or, sticky_on, sub_odd);
        let sub_round = self.s.m.bin(c, Bin::And, round_on, sub_tie);
        let sub_inc = self.s.m.select(c, sub_round, k1, k0);
        let sub_body = self.s.m.bin(c, Bin::Add, sub_m, sub_inc);
        let sub_res = self.s.m.bin(c, Bin::Or, sign, sub_body);

        // Underflow range: exp64 < 874. Only exp64 == 873 with non-zero fraction rounds up to min subnormal (1).
        let k873 = self.s.m.i32(873);
        let eq873 = self.s.m.cmp(c, pred::EQ, exp64, k873);
        let round_min = self.s.m.bin(c, Bin::And, eq873, frac_nz);
        let min_bit = self.s.m.select(c, round_min, k1, k0);
        let under_res = self.s.m.bin(c, Bin::Or, sign, min_bit);

        // Overflow / Inf / NaN: exp64 >= 1151.
        let is_exp_all = self.s.m.cmp(c, pred::EQ, exp64, k7ff);
        let is_nan = self.s.m.bin(c, Bin::And, is_exp_all, frac_nz);
        let inf_bits = self.s.m.i32(0x7F80_0000);
        let qnan_bits = self.s.m.i32(0x7FC0_0000);
        let nan_body = self.s.m.bin(c, Bin::Or, qnan_bits, m23);
        let over_body = self.s.m.select(c, is_nan, nan_body, inf_bits);
        let over_res = self.s.m.bin(c, Bin::Or, sign, over_body);

        // Select final result by exponent range.
        let k874 = self.s.m.i32(874);
        let k1151 = self.s.m.i32(1151);
        let is_under = self.s.m.cmp(c, pred::IULT, exp64, k874);
        let is_sub = self.s.m.cmp(c, pred::IULT, exp64, k897);
        let is_over = self.s.m.cmp(c, pred::IUGE, exp64, k1151);
        let r = self.s.m.select(c, is_over, over_res, norm_res);
        let r = self.s.m.select(c, is_sub, sub_res, r);
        self.s.m.select(c, is_under, under_res, r)
    }

    fn join64(&mut self, lo: V, hi: V) -> V {
        let c = self.cur;
        let ty = self.s.m.int(64);
        let lo = self.s.m.cast(c, Cast::ZExt, lo, ty);
        let hi = self.s.m.cast(c, Cast::ZExt, hi, ty);
        let shift = self.s.m.int_const(ty, 32);
        let hi = self.s.m.bin(c, Bin::Shl, hi, shift);
        self.s.m.bin(c, Bin::Or, lo, hi)
    }

    /// The low and high dwords of an i64.
    fn split64(&mut self, x: V) -> (V, V) {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let k32 = self.s.m.int_const(i64t, 32);
        let lo = self.s.m.cast(c, Cast::Trunc, x, self.s.t.i32);
        let hi = self.s.m.bin(c, Bin::LShr, x, k32);
        let hi = self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32);
        (lo, hi)
    }

    /// Source `k` of a 16-bit operation in the low 16 bits (the rest 0):
    /// op_sel (or an SDWA word select) picks the high half; inline float
    /// constants are f16 values here.
    fn half_src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let mut high = v.opsel >> k & 1 != 0;
        if let Some(sd) = v.sdwa {
            match sd.src_sel.get(k).copied().unwrap_or(6) {
                4 => {}
                5 => high = true,
                6 => {}
                _ => return Err("a byte select on a 16-bit operation"),
            }
        }
        let x = match self.src0 {
            Some(x) if k == 0 => x,
            _ => self.f16_operand(inst, &op)?,
        };
        let c = self.cur;
        let x = if high {
            let k16 = self.s.m.i32(16);
            self.s.m.bin(c, Bin::LShr, x, k16)
        } else {
            x
        };
        let m = self.s.m.i32(0xFFFF);
        Ok(self.s.m.bin(c, Bin::And, x, m))
    }

    /// An f16 source as an f32 (exact), with its abs/neg modifiers.
    fn half_fsrc(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let h = self.half_src(inst, k)?;
        let f32t = self.s.t.f32;
        let mut f = self
            .s
            .op(self.cur, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
        if v.abs >> k & 1 != 0 {
            f = self.unary(6, f);
        }
        if v.neg >> k & 1 != 0 {
            let z = self.s.m.f32(0x8000_0000);
            f = self.s.m.bin(self.cur, Bin::Sub, z, f);
        }
        Ok(f)
    }

    /// Writes a 16-bit result (low bits of `x`) into the destination's low
    /// half, or its high half with op_sel bit 3 (or an SDWA WORD_1 select);
    /// the other half is kept (GFX10).
    fn write_half(&mut self, inst: &Inst, x: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a 16-bit result outside a VGPR");
        };
        let mut high = v.opsel >> 3 & 1 != 0;
        // SDWA: the word written, the other one kept (preserve) or zero
        // (pad; a sign extension above the high word adds nothing).
        let mut keep = true;
        if let Some(sd) = v.sdwa {
            match (sd.dst_sel, sd.dst_unused) {
                (4, 2) => {}
                (5, 2) => high = true,
                (4 | 6, _) => keep = false,
                (5, _) => (high, keep) = (true, false),
                _ => return Err("an SDWA destination of a 16-bit operation"),
            }
        }
        let c = self.cur;
        let old = match inst.read(Reg::V(reg)).map(|o| self.i32_of(o)) {
            Some(Ok(o)) if keep => o,
            _ => self.s.m.i32(0),
        };
        let (k16, low) = (self.s.m.i32(16), self.s.m.i32(0xFFFF));
        let x = self.s.m.bin(c, Bin::And, x, low);
        let r = if high {
            let o = self.s.m.bin(c, Bin::And, old, low);
            let x = self.s.m.bin(c, Bin::Shl, x, k16);
            self.s.m.bin(c, Bin::Or, o, x)
        } else {
            let keep = self.s.m.i32(0xFFFF_0000);
            let o = self.s.m.bin(c, Bin::And, old, keep);
            self.s.m.bin(c, Bin::Or, o, x)
        };
        self.write_placed(inst, Reg::V(reg), r, guard);
        Ok(())
    }

    /// 16-bit operations, computed in f32 or i32: f16 sums, differences and
    /// products are exact there and round once to f16 (f32 has the 2 x 11 +
    /// 2 bits that make double rounding harmless); `None` if `name` is none.
    fn valu16(&mut self, inst: &Inst, name: &str, guard: Option<V>) -> Option<Result<(), Why>> {
        const FLOAT2: &[&str] = &[
            "v_add_f16",
            "v_sub_f16",
            "v_subrev_f16",
            "v_mul_f16",
            "v_max_f16",
            "v_min_f16",
        ];
        const FLOAT3: &[&str] = &[
            "v_fma_f16",
            "v_mad_f16",
            "v_fmac_f16",
            "v_mac_f16",
            "v_max3_f16",
            "v_min3_f16",
            "v_med3_f16",
        ];
        const FLOAT1: &[&str] = &[
            "v_rcp_f16",
            "v_sqrt_f16",
            "v_rsq_f16",
            "v_log_f16",
            "v_exp_f16",
            "v_fract_f16",
            "v_trunc_f16",
            "v_floor_f16",
            "v_ceil_f16",
            "v_rndne_f16",
            "v_sin_f16",
            "v_cos_f16",
            "v_cvt_f16_u16",
            "v_cvt_f16_i16",
        ];
        const INT: &[&str] = &[
            "v_add_nc_u16",
            "v_sub_nc_u16",
            "v_subrev_nc_u16",
            "v_mul_lo_u16",
            "v_lshlrev_b16",
            "v_lshrrev_b16",
            "v_ashrrev_i16",
            "v_max_u16",
            "v_max_i16",
            "v_min_u16",
            "v_min_i16",
            "v_cvt_u16_f16",
            "v_cvt_i16_f16",
            "v_cvt_norm_i16_f16",
            "v_cvt_norm_u16_f16",
        ];
        let all = [FLOAT1, FLOAT2, FLOAT3, INT];
        if !all.iter().any(|l| l.contains(&name))
            && !matches!(name, "v_cvt_f16_f32" | "v_cvt_f32_f16")
        {
            return None;
        }
        Some(self.valu16_op(inst, name, guard, FLOAT1, FLOAT2, FLOAT3))
    }

    #[allow(clippy::too_many_arguments)]
    fn valu16_op(
        &mut self,
        inst: &Inst,
        name: &str,
        guard: Option<V>,
        float1: &[&str],
        float2: &[&str],
        float3: &[&str],
    ) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let c = self.cur;
        let i32t = self.s.t.i32;
        let f32t = self.s.t.f32;
        if name == "v_cvt_f32_f16" {
            if host_float_bits() & 0x200 != 0 {
                let raw = self.half_src(inst, 0)?;
                let h = super::pegasus_lower::half_from_i32(
                    &mut self.s,
                    c,
                    raw,
                    v.abs & 1 != 0,
                    v.neg & 1 != 0,
                );
                let f = self.s.m.cast(c, Cast::FpExt, h, f32t);
                return self.write_f(inst, f, guard);
            }
            let f = self.half_fsrc(inst, 0)?;
            return self.write_f(inst, f, guard);
        }
        let float_result = |l: &mut Self, mut f: V| -> Result<(), Why> {
            match v.omod {
                0 => {}
                k => {
                    let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(k)];
                    let k = l.s.m.f32(factor.to_bits());
                    f = l.s.m.bin(l.cur, Bin::Mul, f, k);
                }
            }
            if v.clamp {
                f = l.unary(7, f);
            }
            // Narrow to FP16 honoring the current MODE rounding setting.
            let narrowed = l.f16_narrow(f);
            l.write_half(inst, narrowed, guard)
        };
        if name == "v_cvt_f16_f32" {
            let f = self.fsrc(inst, 0)?;
            return float_result(self, f);
        }
        let native_half = host_float_bits() & 0x200 != 0 && self.mode16 != Some(3);
        if float2.contains(&name) {
            if native_half {
                let raw_a = self.half_src(inst, 0)?;
                let raw_b = self.half_src(inst, 1)?;
                let a = super::pegasus_lower::half_from_i32(
                    &mut self.s,
                    c,
                    raw_a,
                    v.abs & 1 != 0,
                    v.neg & 1 != 0,
                );
                let b = super::pegasus_lower::half_from_i32(
                    &mut self.s,
                    c,
                    raw_b,
                    v.abs >> 1 & 1 != 0,
                    v.neg >> 1 & 1 != 0,
                );
                let r = super::pegasus_lower::emit_half_bin(&mut self.s, c, name, a, b);
                let h = super::pegasus_lower::half_to_i32(&mut self.s, c, r, v.omod, v.clamp);
                return self.write_half(inst, h, guard);
            }
            let (a, b) = (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?);
            let r = match name {
                "v_add_f16" => self.s.m.bin(c, Bin::Add, a, b),
                "v_sub_f16" => self.s.m.bin(c, Bin::Sub, a, b),
                "v_subrev_f16" => self.s.m.bin(c, Bin::Sub, b, a),
                "v_mul_f16" => self.s.m.bin(c, Bin::Mul, a, b),
                "v_max_f16" => self.max_min(true, a, b),
                _ => self.max_min(false, a, b),
            };
            return float_result(self, r);
        }
        if float3.contains(&name) {
            // Keep `v_med3_f16` on the NaN-exact `self.med3` path so a NaN
            // operand returns the minimum of the remaining lanes.
            if native_half && name != "v_med3_f16" {
                let raw_a = self.half_src(inst, 0)?;
                let raw_b = self.half_src(inst, 1)?;
                let a = super::pegasus_lower::half_from_i32(
                    &mut self.s,
                    c,
                    raw_a,
                    v.abs & 1 != 0,
                    v.neg & 1 != 0,
                );
                let b = super::pegasus_lower::half_from_i32(
                    &mut self.s,
                    c,
                    raw_b,
                    v.abs >> 1 & 1 != 0,
                    v.neg >> 1 & 1 != 0,
                );
                let acc = if matches!(name, "v_fmac_f16" | "v_mac_f16") {
                    let Some(Operand::Vector { reg, .. }) = v.dst else {
                        return Err("an accumulator");
                    };
                    let x = self.i32_of(inst.read(Reg::V(reg)).ok_or("an accumulator")?)?;
                    let x = if v.opsel >> 3 & 1 != 0 {
                        let k16 = self.s.m.i32(16);
                        self.s.m.bin(c, Bin::LShr, x, k16)
                    } else {
                        x
                    };
                    super::pegasus_lower::half_from_i32(&mut self.s, c, x, false, false)
                } else {
                    let raw_c = self.half_src(inst, 2)?;
                    super::pegasus_lower::half_from_i32(
                        &mut self.s,
                        c,
                        raw_c,
                        v.abs >> 2 & 1 != 0,
                        v.neg >> 2 & 1 != 0,
                    )
                };
                let r = super::pegasus_lower::emit_half_tri(&mut self.s, c, name, a, b, acc);
                let h = super::pegasus_lower::half_to_i32(&mut self.s, c, r, v.omod, v.clamp);
                return self.write_half(inst, h, guard);
            }
            let (a, b) = (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?);
            let acc = if matches!(name, "v_fmac_f16" | "v_mac_f16") {
                // The accumulator is the destination's half that is written.
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("an accumulator");
                };
                let x = self.i32_of(inst.read(Reg::V(reg)).ok_or("an accumulator")?)?;
                let x = if v.opsel >> 3 & 1 != 0 {
                    let k16 = self.s.m.i32(16);
                    self.s.m.bin(c, Bin::LShr, x, k16)
                } else {
                    x
                };
                let m = self.s.m.i32(0xFFFF);
                let x = self.s.m.bin(c, Bin::And, x, m);
                self.s
                    .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x])
            } else {
                self.half_fsrc(inst, 2)?
            };
            let r = match name {
                // shortcut: fused f16 multiply-adds as FMad in f32 (the
                // product is exact; the sum rounds twice).
                "v_fma_f16" | "v_fmac_f16" | "v_mad_f16" | "v_mac_f16" => self.fmad(a, b, acc),
                "v_max3_f16" => {
                    let t = self.max_min(true, a, b);
                    self.max_min(true, t, acc)
                }
                "v_min3_f16" => {
                    let t = self.max_min(false, a, b);
                    self.max_min(false, t, acc)
                }
                _ => self.med3(a, b, acc),
            };
            return float_result(self, r);
        }
        if float1.contains(&name) {
            let r = match name {
                "v_cvt_f16_u16" | "v_cvt_f16_i16" => {
                    let mut x = self.half_src(inst, 0)?;
                    let op = if name == "v_cvt_f16_i16" {
                        let k16 = self.s.m.i32(16);
                        let t = self.s.m.bin(c, Bin::Shl, x, k16);
                        x = self.s.m.bin(c, Bin::AShr, t, k16);
                        Cast::SiToFp
                    } else {
                        Cast::UiToFp
                    };
                    self.s.m.cast(c, op, x, f32t)
                }
                "v_rcp_f16" => {
                    let a = self.half_fsrc(inst, 0)?;
                    let one = self.s.m.f32(1.0f32.to_bits());
                    self.s.m.bin(c, Bin::SDiv, one, a)
                }
                _ => {
                    let a = self.half_fsrc(inst, 0)?;
                    let op = match name {
                        "v_sqrt_f16" => 24,
                        "v_rsq_f16" => 25,
                        "v_log_f16" => 23,
                        "v_exp_f16" => 21,
                        "v_fract_f16" => 22,
                        "v_trunc_f16" => 29,
                        "v_floor_f16" => 27,
                        "v_ceil_f16" => 28,
                        "v_rndne_f16" => 26,
                        "v_sin_f16" => 13,
                        _ => 12,
                    };
                    match op {
                        12 | 13 => self.trig_turns(a, op == 12),
                        // Any f16 in (-2^-11, 0) has fract >= 1 - 2^-12; clamp to 0x3bff (1 - 2^-11).
                        22 => self.fract(a, 1.0 - 1.0 / 4096.0, 1.0 - 1.0 / 2048.0),
                        _ => self.unary(op, a),
                    }
                }
            };
            return float_result(self, r);
        }
        if matches!(name, "v_cvt_u16_f16" | "v_cvt_i16_f16") {
            if v.clamp || v.omod != 0 {
                return Err("modifiers on a 16-bit integer operation");
            }
            // Toward zero, saturating at the 16-bit range (infinities
            // included); NaN gives 0. Clamped in f32 first, where every
            // f16 is exact, so the conversion never leaves i32's range
            // (upstream PR #384's arithmetic; the source's abs and neg
            // modifiers are applied by `half_fsrc`, as before).
            let a = self.half_fsrc(inst, 0)?;
            let (lo, hi) = if name == "v_cvt_u16_f16" {
                (0.0f32, 65535.0f32)
            } else {
                (-32768.0, 32767.0)
            };
            let (lo, hi) = (self.s.m.f32(lo.to_bits()), self.s.m.f32(hi.to_bits()));
            let t = self.binary(35, a, lo);
            let t = self.binary(36, t, hi);
            let r = self.s.m.cast(c, Cast::FpToSi, t, i32t);
            let nan = self.s.m.cmp(c, pred::UNO, a, a);
            let z = self.s.m.i32(0);
            let r = self.s.m.select(c, nan, z, r);
            return self.write_half(inst, r, guard);
        }
        if matches!(name, "v_cvt_norm_i16_f16" | "v_cvt_norm_u16_f16") {
            if v.clamp || v.omod != 0 {
                return Err("modifiers on a 16-bit integer operation");
            }
            let r = self.cvt_norm16(inst, name == "v_cvt_norm_i16_f16")?;
            return self.write_half(inst, r, guard);
        }
        // 16-bit integers: computed on the low halves, the low 16 bits kept.
        if v.clamp || v.omod != 0 || v.abs != 0 || v.neg != 0 {
            return Err("modifiers on a 16-bit integer operation");
        }
        let r = {
            let (mut a, mut b) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
            let k16 = self.s.m.i32(16);
            let sext = |l: &mut Self, x: V| {
                let t = l.s.m.bin(c, Bin::Shl, x, k16);
                l.s.m.bin(c, Bin::AShr, t, k16)
            };
            if name.ends_with("_i16") {
                a = sext(self, a);
                b = sext(self, b);
            }
            let k15 = self.s.m.i32(15);
            match name {
                "v_add_nc_u16" => self.s.m.bin(c, Bin::Add, a, b),
                "v_sub_nc_u16" => self.s.m.bin(c, Bin::Sub, a, b),
                "v_subrev_nc_u16" => self.s.m.bin(c, Bin::Sub, b, a),
                "v_mul_lo_u16" => self.s.m.bin(c, Bin::Mul, a, b),
                "v_lshlrev_b16" | "v_lshrrev_b16" | "v_ashrrev_i16" => {
                    // src0 is the shift (4 bits), src1 the value.
                    let sh = self.s.m.bin(c, Bin::And, a, k15);
                    let x = if name == "v_ashrrev_i16" {
                        sext(self, b)
                    } else {
                        b
                    };
                    let op = match name {
                        "v_lshlrev_b16" => Bin::Shl,
                        "v_lshrrev_b16" => Bin::LShr,
                        _ => Bin::AShr,
                    };
                    self.s.m.bin(c, op, x, sh)
                }
                _ => {
                    let p = match name {
                        "v_max_u16" => pred::IUGT,
                        "v_min_u16" => pred::IULT,
                        "v_max_i16" => pred::SGT,
                        _ => pred::SLT,
                    };
                    let t = self.s.m.cmp(c, p, a, b);
                    self.s.m.select(c, t, a, b)
                }
            }
        };
        self.write_half(inst, r, guard)
    }

    /// `v_cvt_norm_i16_f16` / `v_cvt_norm_u16_f16`: the f16 source (with its
    /// abs/neg modifiers) clamped to [-1, 1] or [0, 1], times 32767 or 65535,
    /// rounded to nearest even once from the exact product; NaN gives 0.
    /// Worked on the f16's bits in integers, because in f32 the product
    /// (up to 26 significant bits) would round before the rounding to an
    /// integer.
    fn cvt_norm16(&mut self, inst: &Inst, signed: bool) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let mut h = self.half_src(inst, 0)?;
        if v.abs & 1 != 0 {
            let m = k(self, 0x7FFF);
            h = self.s.m.bin(c, Bin::And, h, m);
        }
        if v.neg & 1 != 0 {
            let m = k(self, 0x8000);
            h = self.s.m.bin(c, Bin::Xor, h, m);
        }
        let scale = if signed { 0x7FFF } else { 0xFFFF };
        let (k0, k1, k10) = (k(self, 0), k(self, 1), k(self, 10));
        let mag_mask = k(self, 0x7FFF);
        let mag = self.s.m.bin(c, Bin::And, h, mag_mask);
        let k15 = k(self, 15);
        let neg = self.s.m.bin(c, Bin::LShr, h, k15);
        let neg = self.s.m.cmp(c, pred::NE, neg, k0);
        // |x| < 1: x = m * 2^-s with m < 2^11 and 11 <= s <= 24.
        let exp = self.s.m.bin(c, Bin::LShr, mag, k10);
        let man_mask = k(self, 0x3FF);
        let man = self.s.m.bin(c, Bin::And, mag, man_mask);
        let implicit = k(self, 0x400);
        let normal = self.s.m.bin(c, Bin::Or, man, implicit);
        let sub = self.s.m.cmp(c, pred::EQ, exp, k0);
        let m = self.s.m.select(c, sub, man, normal);
        let k25 = k(self, 25);
        let s_norm = self.s.m.bin(c, Bin::Sub, k25, exp);
        let k24 = k(self, 24);
        let sh = self.s.m.select(c, sub, k24, s_norm);
        let ks = k(self, scale);
        let p = self.s.m.bin(c, Bin::Mul, m, ks);
        let q = self.s.m.bin(c, Bin::LShr, p, sh);
        let one_s = self.s.m.bin(c, Bin::Shl, k1, sh);
        let low_mask = self.s.m.bin(c, Bin::Sub, one_s, k1);
        let rem = self.s.m.bin(c, Bin::And, p, low_mask);
        let half = self.s.m.bin(c, Bin::LShr, one_s, k1);
        let above = self.s.m.cmp(c, pred::IUGT, rem, half);
        let tie = self.s.m.cmp(c, pred::EQ, rem, half);
        let odd = self.s.m.bin(c, Bin::And, q, k1);
        let odd = self.s.m.cmp(c, pred::NE, odd, k0);
        let tie_up = self.s.m.bin(c, Bin::And, tie, odd);
        let up = self.s.m.bin(c, Bin::Or, above, tie_up);
        let r = self.s.m.select(c, up, k1, k0);
        let r = self.s.m.bin(c, Bin::Add, q, r);
        // |x| >= 1 (and infinity) saturates; NaN gives 0.
        let one_h = k(self, 0x3C00);
        let big = self.s.m.cmp(c, pred::IUGE, mag, one_h);
        let r = self.s.m.select(c, big, ks, r);
        let inf = k(self, 0x7C00);
        let nan = self.s.m.cmp(c, pred::IUGT, mag, inf);
        let r = self.s.m.select(c, nan, k0, r);
        let r = if signed {
            let n = self.s.m.bin(c, Bin::Sub, k0, r);
            self.s.m.select(c, neg, n, r)
        } else {
            self.s.m.select(c, neg, k0, r)
        };
        let m16 = k(self, 0xFFFF);
        Ok(self.s.m.bin(c, Bin::And, r, m16))
    }

    /// Half `high` of source `k` of a packed (VOP3P) operation, in the low
    /// 16 bits: op_sel picks the half the low result reads, op_sel_hi the
    /// half the high result reads. Packed integer instructions see the f32
    /// bits of an inline float constant.
    fn packed_src(&mut self, inst: &Inst, k: usize, high: bool, float: bool) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let sel = if high { v.opsel_hi } else { v.opsel } >> k & 1 != 0;
        let x = if float {
            self.f16_operand(inst, &op)?
        } else {
            self.operand(inst, &op)?
        };
        let c = self.cur;
        let x = if sel {
            let k16 = self.s.m.i32(16);
            self.s.m.bin(c, Bin::LShr, x, k16)
        } else {
            x
        };
        let m = self.s.m.i32(0xFFFF);
        Ok(self.s.m.bin(c, Bin::And, x, m))
    }

    /// Packed 16-bit operations (`v_pk_*`): each half computed as the
    /// 16-bit operation does, f16 through f32 as in [`Self::valu16`].
    fn packed16(&mut self, inst: &Inst, op: &str, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let float = op.ends_with("_f16");
        let n = match op {
            "fma_f16" | "mad_u16" | "mad_i16" => 3,
            "add_f16" | "mul_f16" | "min_f16" | "max_f16" | "add_u16" | "sub_u16" | "add_i16"
            | "sub_i16" | "mul_lo_u16" | "lshlrev_b16" | "lshrrev_b16" | "ashrrev_i16"
            | "max_u16" | "min_u16" | "max_i16" | "min_i16" => 2,
            _ => return Err("a packed 16-bit operation"),
        };
        if v.omod != 0 || !float && (v.clamp || v.neg != 0 || v.neg_hi != 0) {
            return Err("modifiers on a packed integer operation");
        }
        let c = self.cur;
        let f32t = self.s.t.f32;
        let native_half = float && host_float_bits() & 0x200 != 0 && self.mode16 != Some(3);
        let mut halves = Vec::new();
        for high in [false, true] {
            if native_half {
                let mut xs = Vec::new();
                for k in 0..n {
                    let raw = self.packed_src(inst, k, high, true)?;
                    let neg = (if high { v.neg_hi } else { v.neg } >> k & 1) != 0;
                    xs.push(super::pegasus_lower::half_from_i32(
                        &mut self.s,
                        c,
                        raw,
                        false,
                        neg,
                    ));
                }
                let r = if n == 3 {
                    super::pegasus_lower::emit_half_tri(&mut self.s, c, op, xs[0], xs[1], xs[2])
                } else {
                    super::pegasus_lower::emit_half_bin(&mut self.s, c, op, xs[0], xs[1])
                };
                halves.push(super::pegasus_lower::half_to_i32(
                    &mut self.s,
                    c,
                    r,
                    0,
                    v.clamp,
                ));
                continue;
            }
            let mut xs = Vec::new();
            for k in 0..n {
                let h = self.packed_src(inst, k, high, float)?;
                if float {
                    let mut f = self
                        .s
                        .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
                    let neg = if high { v.neg_hi } else { v.neg };
                    if neg >> k & 1 != 0 {
                        let z = self.s.m.f32(0x8000_0000);
                        f = self.s.m.bin(c, Bin::Sub, z, f);
                    }
                    xs.push(f);
                } else {
                    xs.push(h);
                }
            }
            let r = if float {
                let mut f = match op {
                    "add_f16" => self.s.m.bin(c, Bin::Add, xs[0], xs[1]),
                    "mul_f16" => self.s.m.bin(c, Bin::Mul, xs[0], xs[1]),
                    "min_f16" => self.max_min(false, xs[0], xs[1]),
                    "max_f16" => self.max_min(true, xs[0], xs[1]),
                    // shortcut: FMad in f32, as v_fma_f16.
                    _ => self.fmad(xs[0], xs[1], xs[2]),
                };
                if v.clamp {
                    f = self.unary(7, f);
                }
                let narrowed = self.f16_narrow(f);
                narrowed
            } else {
                let k16 = self.s.m.i32(16);
                let sext = |l: &mut Self, x: V| {
                    let t = l.s.m.bin(c, Bin::Shl, x, k16);
                    l.s.m.bin(c, Bin::AShr, t, k16)
                };
                if op.ends_with("_i16") {
                    for x in &mut xs {
                        *x = sext(self, *x);
                    }
                }
                let k15 = self.s.m.i32(15);
                match op {
                    "add_u16" | "add_i16" => self.s.m.bin(c, Bin::Add, xs[0], xs[1]),
                    "sub_u16" | "sub_i16" => self.s.m.bin(c, Bin::Sub, xs[0], xs[1]),
                    "mul_lo_u16" => self.s.m.bin(c, Bin::Mul, xs[0], xs[1]),
                    "mad_u16" | "mad_i16" => {
                        let m = self.s.m.bin(c, Bin::Mul, xs[0], xs[1]);
                        self.s.m.bin(c, Bin::Add, m, xs[2])
                    }
                    "lshlrev_b16" | "lshrrev_b16" | "ashrrev_i16" => {
                        let sh = self.s.m.bin(c, Bin::And, xs[0], k15);
                        let o = match op {
                            "lshlrev_b16" => Bin::Shl,
                            "lshrrev_b16" => Bin::LShr,
                            _ => Bin::AShr,
                        };
                        let x = if op == "ashrrev_i16" {
                            sext(self, xs[1])
                        } else {
                            xs[1]
                        };
                        self.s.m.bin(c, o, x, sh)
                    }
                    _ => {
                        let p = match op {
                            "max_u16" => pred::IUGT,
                            "min_u16" => pred::IULT,
                            "max_i16" => pred::SGT,
                            _ => pred::SLT,
                        };
                        let t = self.s.m.cmp(c, p, xs[0], xs[1]);
                        self.s.m.select(c, t, xs[0], xs[1])
                    }
                }
            };
            let m = self.s.m.i32(0xFFFF);
            halves.push(self.s.m.bin(c, Bin::And, r, m));
        }
        let k16 = self.s.m.i32(16);
        let hi = self.s.m.bin(c, Bin::Shl, halves[1], k16);
        let r = self.s.m.bin(c, Bin::Or, halves[0], hi);
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a packed result outside a VGPR");
        };
        self.write(inst, Reg::V(reg), r, guard);
        Ok(())
    }

    fn integer(&mut self, inst: &Inst, name: &'static str) -> Result<V, Why> {
        let c = self.cur;
        let s = |l: &mut Self, k| l.src(inst, k);
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let m31 = |l: &mut Self, x: V| {
            let k31 = l.s.m.i32(31);
            l.s.m.bin(c, Bin::And, x, k31)
        };
        Ok(match name {
            "v_and_b32" | "v_or_b32" | "v_xor_b32" | "v_add_nc_u32" | "v_sub_nc_u32"
            | "v_subrev_nc_u32" | "v_mul_lo_u32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let (op, a, b) = match name {
                    "v_and_b32" => (Bin::And, a, b),
                    "v_or_b32" => (Bin::Or, a, b),
                    "v_xor_b32" => (Bin::Xor, a, b),
                    "v_add_nc_u32" => (Bin::Add, a, b),
                    "v_sub_nc_u32" => (Bin::Sub, a, b),
                    "v_subrev_nc_u32" => (Bin::Sub, b, a),
                    _ => (Bin::Mul, a, b),
                };
                self.s.m.bin(c, op, a, b)
            }
            "v_xnor_b32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let x = self.s.m.bin(c, Bin::Xor, a, b);
                let ones = k(self, u32::MAX);
                self.s.m.bin(c, Bin::Xor, x, ones)
            }
            "v_not_b32" => {
                let a = s(self, 0)?;
                let ones = k(self, u32::MAX);
                self.s.m.bin(c, Bin::Xor, a, ones)
            }
            "v_lshlrev_b32" | "v_lshrrev_b32" | "v_ashrrev_i32" => {
                let (sh, a) = (s(self, 0)?, s(self, 1)?);
                let sh = m31(self, sh);
                let op = match name {
                    "v_lshlrev_b32" => Bin::Shl,
                    "v_lshrrev_b32" => Bin::LShr,
                    _ => Bin::AShr,
                };
                self.s.m.bin(c, op, a, sh)
            }
            "v_lshl_add_u32" | "v_lshl_or_b32" | "v_add_lshl_u32" | "v_and_or_b32"
            | "v_or3_b32" | "v_xad_u32" | "v_add3_u32" | "v_xor3_b32" => {
                let (a, b, d) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                match name {
                    "v_lshl_add_u32" | "v_lshl_or_b32" => {
                        let b = m31(self, b);
                        let t = self.s.m.bin(c, Bin::Shl, a, b);
                        let op = if name == "v_lshl_add_u32" {
                            Bin::Add
                        } else {
                            Bin::Or
                        };
                        self.s.m.bin(c, op, t, d)
                    }
                    "v_add_lshl_u32" => {
                        let t = self.s.m.bin(c, Bin::Add, a, b);
                        let d = m31(self, d);
                        self.s.m.bin(c, Bin::Shl, t, d)
                    }
                    _ => {
                        let (o1, o2) = match name {
                            "v_and_or_b32" => (Bin::And, Bin::Or),
                            "v_or3_b32" => (Bin::Or, Bin::Or),
                            "v_xad_u32" => (Bin::Xor, Bin::Add),
                            "v_add3_u32" => (Bin::Add, Bin::Add),
                            _ => (Bin::Xor, Bin::Xor),
                        };
                        let t = self.s.m.bin(c, o1, a, b);
                        self.s.m.bin(c, o2, t, d)
                    }
                }
            }
            "v_mul_u32_u24" | "v_mul_i32_i24" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                if name == "v_mul_u32_u24" && host_float_bits() != 0 {
                    let m24 = k(self, 0x00FF_FFFF);
                    let a = self.s.m.bin(c, Bin::And, a, m24);
                    let b = self.s.m.bin(c, Bin::And, b, m24);
                    self.s.m.bin(c, Bin::Mul, a, b)
                } else {
                    let (sh, op) = (
                        k(self, 8),
                        if name == "v_mul_i32_i24" {
                            Bin::AShr
                        } else {
                            Bin::LShr
                        },
                    );
                    let a = self.s.m.bin(c, Bin::Shl, a, sh);
                    let a = self.s.m.bin(c, op, a, sh);
                    let b = self.s.m.bin(c, Bin::Shl, b, sh);
                    let b = self.s.m.bin(c, op, b, sh);
                    self.s.m.bin(c, Bin::Mul, a, b)
                }
            }
            "v_bfe_u32" | "v_bfe_i32" => {
                let (a, off, w) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                if host_float_bits() != 0 {
                    // RDNA2 v_bfe masks width & offset to 5 bits [4:0], matching DXIL Ibfe (51) / Ubfe (52) bit-for-bit.
                    let op = if name == "v_bfe_i32" { 51 } else { 52 };
                    self.s.op(
                        c,
                        "tertiary.i32",
                        Attr::ReadNone,
                        self.s.t.i32,
                        op,
                        &[w, off, a],
                    )
                } else {
                    let w = m31(self, w);
                    self.bfe(a, off, w, name == "v_bfe_i32")
                }
            }
            "v_bfi_b32" => {
                let (m, a, b) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let ones = k(self, u32::MAX);
                let nm = self.s.m.bin(c, Bin::Xor, m, ones);
                let x = self.s.m.bin(c, Bin::And, m, a);
                let y = self.s.m.bin(c, Bin::And, nm, b);
                self.s.m.bin(c, Bin::Or, x, y)
            }
            "v_max_i32" | "v_min_i32" | "v_max_u32" | "v_min_u32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                if host_float_bits() != 0 {
                    let op_code = match name {
                        "v_max_i32" => 37,
                        "v_min_i32" => 38,
                        "v_max_u32" => 39,
                        _ => 40,
                    };
                    super::pegasus_lower::emit_int_minmax(&mut self.s, c, op_code, a, b)
                } else {
                    let p = match name {
                        "v_max_i32" => pred::SGT,
                        "v_min_i32" => pred::SLT,
                        "v_max_u32" => pred::IUGT,
                        _ => pred::IULT,
                    };
                    let t = self.s.m.cmp(c, p, a, b);
                    self.s.m.select(c, t, a, b)
                }
            }
            "v_mul_hi_u32" | "v_mul_hi_i32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                self.mul_hi(a, b, name == "v_mul_hi_i32")
            }
            "v_alignbit_b32" | "v_alignbyte_b32" => {
                // The low dword of {a, b} >> shift.
                let (a, b, sh) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let sh = if name == "v_alignbyte_b32" {
                    let three = k(self, 3);
                    let t = self.s.m.bin(c, Bin::And, sh, three);
                    let k3 = k(self, 3);
                    self.s.m.bin(c, Bin::Shl, t, k3)
                } else {
                    m31(self, sh)
                };
                let k32 = k(self, 32);
                let lo = self.s.m.bin(c, Bin::LShr, b, sh);
                let left = self.s.m.bin(c, Bin::Sub, k32, sh);
                let left = m31(self, left);
                let hi = self.s.m.bin(c, Bin::Shl, a, left);
                let zero = k(self, 0);
                let none = self.s.m.cmp(c, pred::EQ, sh, zero);
                let hi = self.s.m.select(c, none, zero, hi);
                self.s.m.bin(c, Bin::Or, lo, hi)
            }
            "v_bfrev_b32" => {
                let a = s(self, 0)?;
                self.s
                    .op(c, "unary.i32", Attr::ReadNone, self.s.t.i32, 30, &[a])
            }
            "v_bcnt_u32_b32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let n = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 31, &[a]);
                self.s.m.bin(c, Bin::Add, n, b)
            }
            "v_mad_u32_u24" | "v_mad_i32_i24" => {
                let (a, b, d) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                if name == "v_mad_u32_u24" && host_float_bits() != 0 {
                    let m24 = k(self, 0x00FF_FFFF);
                    let a = self.s.m.bin(c, Bin::And, a, m24);
                    let b = self.s.m.bin(c, Bin::And, b, m24);
                    let m = self.s.m.bin(c, Bin::Mul, a, b);
                    self.s.m.bin(c, Bin::Add, m, d)
                } else {
                    let (sh, op) = (
                        k(self, 8),
                        if name == "v_mad_i32_i24" {
                            Bin::AShr
                        } else {
                            Bin::LShr
                        },
                    );
                    let a = self.s.m.bin(c, Bin::Shl, a, sh);
                    let a = self.s.m.bin(c, op, a, sh);
                    let b = self.s.m.bin(c, Bin::Shl, b, sh);
                    let b = self.s.m.bin(c, op, b, sh);
                    let m = self.s.m.bin(c, Bin::Mul, a, b);
                    self.s.m.bin(c, Bin::Add, m, d)
                }
            }
            "v_min3_i32" | "v_max3_i32" | "v_min3_u32" | "v_max3_u32" | "v_med3_i32"
            | "v_med3_u32" => {
                let (a, b, d) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let signed = name.ends_with("i32");
                if host_float_bits() != 0 {
                    let (min_op, max_op) = if signed {
                        (38u32, 37u32)
                    } else {
                        (40u32, 39u32)
                    };
                    match &name[2..6] {
                        "min3" => {
                            let t =
                                super::pegasus_lower::emit_int_minmax(&mut self.s, c, min_op, a, b);
                            super::pegasus_lower::emit_int_minmax(&mut self.s, c, min_op, t, d)
                        }
                        "max3" => {
                            let t =
                                super::pegasus_lower::emit_int_minmax(&mut self.s, c, max_op, a, b);
                            super::pegasus_lower::emit_int_minmax(&mut self.s, c, max_op, t, d)
                        }
                        _ => {
                            let lo =
                                super::pegasus_lower::emit_int_minmax(&mut self.s, c, min_op, a, b);
                            let hi =
                                super::pegasus_lower::emit_int_minmax(&mut self.s, c, max_op, a, b);
                            let t = super::pegasus_lower::emit_int_minmax(
                                &mut self.s,
                                c,
                                min_op,
                                hi,
                                d,
                            );
                            super::pegasus_lower::emit_int_minmax(&mut self.s, c, max_op, lo, t)
                        }
                    }
                } else {
                    let (lt, gt) = if signed {
                        (pred::SLT, pred::SGT)
                    } else {
                        (pred::IULT, pred::IUGT)
                    };
                    let pick = |l: &mut Self, p, x, y| {
                        let t = l.s.m.cmp(c, p, x, y);
                        l.s.m.select(c, t, x, y)
                    };
                    match &name[2..6] {
                        "min3" => {
                            let t = pick(self, lt, a, b);
                            pick(self, lt, t, d)
                        }
                        "max3" => {
                            let t = pick(self, gt, a, b);
                            pick(self, gt, t, d)
                        }
                        _ => {
                            let lo = pick(self, lt, a, b);
                            let hi = pick(self, gt, a, b);
                            let t = pick(self, lt, hi, d);
                            pick(self, gt, lo, t)
                        }
                    }
                }
            }
            "v_perm_b32" => {
                // Byte i of the result is byte S of {src0, src1} (src1 the
                // low dword) for selector byte S below 8; 8-11 repeat the
                // sign of bytes 1 and 3 of src1, then of src0; 12 is 0x00,
                // higher 0xFF.
                let Fields::Valu(v) = &inst.fields else {
                    unreachable!()
                };
                let imm_sel = match v.src.get(2) {
                    Some(&Operand::Literal(lit)) => Some(lit),
                    Some(&Operand::Const(code)) => Some(crate::resource::inline(code).ok_or(name)?),
                    _ => None,
                };
                let (hi_src, lo_src) = (s(self, 0)?, s(self, 1)?);
                if let Some(const_sel) = imm_sel {
                    self.perm_constant(hi_src, lo_src, const_sel)
                } else {
                    let dyn_sel = s(self, 2)?;
                    if let Some((32, const_sel)) = self.s.m.int_k(dyn_sel) {
                        self.perm_constant(hi_src, lo_src, const_sel as u32)
                    } else {
                        self.perm_dynamic(hi_src, lo_src, dyn_sel)
                    }
                }
            }
            "v_bfm_b32" => {
                // ((1 << src0[4:0]) - 1) << src1[4:0]
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let one = k(self, 1);
                let (a, b) = (m31(self, a), m31(self, b));
                let m = self.s.m.bin(c, Bin::Shl, one, a);
                let m = self.s.m.bin(c, Bin::Sub, m, one);
                self.s.m.bin(c, Bin::Shl, m, b)
            }
            "v_cvt_pk_u8_f32" => {
                // src0 rounded to nearest even and saturated to a byte, into
                // byte src1[1:0] of src2.
                let f = self.fsrc(inst, 0)?;
                let (b, d) = (s(self, 1)?, s(self, 2)?);
                let f = self.unary(26, f);
                let (zero, max) = (self.s.m.f32(0), self.s.m.f32(255.0f32.to_bits()));
                let f = self.binary(35, f, zero);
                let f = self.binary(36, f, max);
                let x = self.s.m.cast(c, Cast::FpToUi, f, self.s.t.i32);
                let (three, k3) = (k(self, 3), k(self, 3));
                let sh = self.s.m.bin(c, Bin::And, b, three);
                let sh = self.s.m.bin(c, Bin::Shl, sh, k3);
                let x = self.s.m.bin(c, Bin::Shl, x, sh);
                let ff = k(self, 0xFF);
                let hole = self.s.m.bin(c, Bin::Shl, ff, sh);
                let ones = k(self, u32::MAX);
                let hole = self.s.m.bin(c, Bin::Xor, hole, ones);
                let d = self.s.m.bin(c, Bin::And, d, hole);
                self.s.m.bin(c, Bin::Or, d, x)
            }
            "v_ffbl_b32" => {
                // -1 for zero, as DXIL's first-bit-low.
                let a = s(self, 0)?;
                self.s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 32, &[a])
            }
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                // Bits of the mask's low (high) half below this lane, plus src1:
                // with an all-ones mask, the lane index.
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                // Mesh lanes are the console's by construction; pixel and
                // vertex lanes are the host's, as their masks are.
                let mut all_ones_mask = false;
                if self.mask_data == MaskData::Host {
                    // Host lanes: the mask must be one (a ballot) or all lanes.
                    let Fields::Valu(v) = &inst.fields else {
                        unreachable!()
                    };
                    let host = match v.src.first() {
                        Some(&Operand::Const(code)) if code == 193 => {
                            all_ones_mask = true;
                            true
                        }
                        Some(&Operand::Scalar { code, .. }) => {
                            inst.read(Reg::S(code)).is_some_and(|m| {
                                self.x.st.masks.contains_key(&m) || self.x.st.highs.contains_key(&m)
                            })
                        }
                        _ => false,
                    };
                    if !host {
                        return Err("v_mbcnt of a mask that is no ballot (console lane layout)");
                    }
                    self.s.flags |= flags::WAVE_OPS;
                } else if self.s.mesh.is_none() {
                    self.cross_lane(false)?;
                }
                // For wave32 shaders executing inside a wider host wave (e.g. RADV wave64 PS),
                // wrap the all-ones lane counter modulo 32 so lanes 32..63 mirror 0..31.
                let lane_raw = self.console_lane();
                let lane = if all_ones_mask && !self.x.native.wave64 {
                    m31(self, lane_raw)
                } else {
                    lane_raw
                };
                let below = if name == "v_mbcnt_lo_u32_b32" {
                    lane
                } else {
                    let (k32, z) = (k(self, 32), k(self, 0));
                    let t = self.s.m.bin(c, Bin::Sub, lane, k32);
                    let low = self.s.m.cmp(c, pred::IULT, lane, k32);
                    self.s.m.select(c, low, z, t)
                };
                // (1 << below) - 1, all ones from 32 on.
                let (one, k32, ones) = (k(self, 1), k(self, 32), k(self, u32::MAX));
                let sh = m31(self, below);
                let m = self.s.m.bin(c, Bin::Shl, one, sh);
                let m = self.s.m.bin(c, Bin::Sub, m, one);
                let full = self.s.m.cmp(c, pred::IUGE, below, k32);
                let m = self.s.m.select(c, full, ones, m);
                let x = self.s.m.bin(c, Bin::And, a, m);
                let n = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 31, &[x]);
                self.s.m.bin(c, Bin::Add, n, b)
            }
            _ => return Err(name),
        })
    }

    fn compare(&mut self, inst: &Inst, rest: &str) -> Result<(), Why> {
        let (op, ty) = rest.rsplit_once('_').ok_or("a compare")?;
        let c = self.cur;
        let r = match ty {
            "f32" | "f16" if op == "class" => {
                // Bit k of src1 tests class k: signalling NaN, quiet NaN,
                // -inf, -normal, -denormal, -0, +0, +denormal, +normal, +inf.
                let f16 = ty == "f16";
                let x = if f16 {
                    let Fields::Valu(v) = &inst.fields else {
                        unreachable!()
                    };
                    let mut h = self.half_src(inst, 0)?;
                    if v.abs & 1 != 0 {
                        let m = self.s.m.i32(0x7FFF);
                        h = self.s.m.bin(c, Bin::And, h, m);
                    }
                    if v.neg & 1 != 0 {
                        let s = self.s.m.i32(0x8000);
                        h = self.s.m.bin(c, Bin::Xor, h, s);
                    }
                    h
                } else {
                    let x = self.fsrc(inst, 0)?;
                    self.as_int(x)
                };
                let mask = self.src(inst, 1)?;
                let k = |l: &mut Self, v: u32| l.s.m.i32(v);
                let (exp_sh, sign_sh, exp_mask, mant_mask, quiet_bit) = if f16 {
                    (10, 15, 0x1F, 0x03FF, 0x0200)
                } else {
                    (23, 31, 0xFF, 0x7F_FFFF, 0x40_0000)
                };
                let (k_exp, k_sign, k_emax, mant, quiet) = (
                    k(self, exp_sh),
                    k(self, sign_sh),
                    k(self, exp_mask),
                    k(self, mant_mask),
                    k(self, quiet_bit),
                );
                let e = self.s.m.bin(c, Bin::LShr, x, k_exp);
                let e = self.s.m.bin(c, Bin::And, e, k_emax);
                let m = self.s.m.bin(c, Bin::And, x, mant);
                let neg = self.s.m.bin(c, Bin::LShr, x, k_sign);
                let zero = k(self, 0);
                let (e0, emax) = (
                    self.s.m.cmp(c, pred::EQ, e, zero),
                    self.s.m.cmp(c, pred::EQ, e, k_emax),
                );
                let m0 = self.s.m.cmp(c, pred::EQ, m, zero);
                let q = self.s.m.bin(c, Bin::And, x, quiet);
                let q = self.s.m.cmp(c, pred::NE, q, zero);
                // Positive classes 6-9; negative ones are 11 minus those.
                let (normal, inf, zero_c, denorm) =
                    (k(self, 8), k(self, 9), k(self, 6), k(self, 7));
                let t = self.s.m.select(c, m0, zero_c, denorm);
                let t = self.s.m.select(c, e0, t, normal);
                let t = self.s.m.select(c, emax, inf, t);
                let eleven = k(self, 11);
                let mirrored = self.s.m.bin(c, Bin::Sub, eleven, t);
                let is_neg = self.s.m.cmp(c, pred::NE, neg, zero);
                let t = self.s.m.select(c, is_neg, mirrored, t);
                let (one, snan) = (k(self, 1), k(self, 0));
                let nan_class = self.s.m.select(c, q, one, snan);
                let yes = self.s.m.bool(true);
                let nan = self.s.m.bin(c, Bin::Xor, m0, yes);
                let nan = self.s.m.bin(c, Bin::And, nan, emax);
                let t = self.s.m.select(c, nan, nan_class, t);
                let bit = self.s.m.bin(c, Bin::LShr, mask, t);
                let bit = self.s.m.bin(c, Bin::And, bit, one);
                self.s.m.cmp(c, pred::NE, bit, zero)
            }
            "f32" | "f16" => {
                // Constant-fold trivial false/true float predicates to avoid emitting
                // `fcmp false`/`fcmp true`, which triggers device removal on WARP.
                if matches!(op, "f" | "tru") {
                    let const_val = op == "tru";
                    self.lane(inst, Some(const_val));
                    return Ok(());
                }
                let (a, b) = if ty == "f16" {
                    (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?)
                } else {
                    (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?)
                };
                if op == "lg" {
                    // Ordered and not equal, false for a NaN, as `olt | ogt`.
                    // `fcmp one` means the same, but the AMD D3D12 driver
                    // runs it as unordered (true for a NaN) where NVIDIA
                    // and WARP do not; olt and ogt agree on all three.
                    let lt = self.s.m.cmp(c, pred::OLT, a, b);
                    let gt = self.s.m.cmp(c, pred::OGT, a, b);
                    self.s.m.bin(c, Bin::Or, lt, gt)
                } else {
                    let p = match op {
                        "lt" => pred::OLT,
                        "eq" => pred::OEQ,
                        "le" => pred::OLE,
                        "gt" => pred::OGT,
                        "ge" => pred::OGE,
                        "o" => pred::ORD,
                        "u" => pred::UNO,
                        "nge" => pred::ULT,
                        "nlg" => pred::UEQ,
                        "ngt" => pred::ULE,
                        "nle" => pred::UGT,
                        "neq" => pred::UNE,
                        "nlt" => pred::UGE,
                        _ => return Err(inst.name()),
                    };
                    self.s.m.cmp(c, p, a, b)
                }
            }
            "u64" | "i64" => {
                let (a, b) = (self.src64(inst, 0)?, self.src64(inst, 1)?);
                let signed = ty == "i64";
                let p = match op {
                    "eq" => pred::EQ,
                    "ne" | "lg" => pred::NE,
                    "lt" if signed => pred::SLT,
                    "le" if signed => pred::SLE,
                    "gt" if signed => pred::SGT,
                    "ge" if signed => pred::SGE,
                    "lt" => pred::IULT,
                    "le" => pred::IULE,
                    "gt" => pred::IUGT,
                    "ge" => pred::IUGE,
                    _ => return Err("a 64-bit compare"),
                };
                self.s.m.cmp(c, p, a, b)
            }
            "u32" | "i32" | "u16" | "i16" => {
                let (a, b) = if ty.ends_with("16") {
                    let (mut a, mut b) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
                    if ty == "i16" {
                        let k16 = self.s.m.i32(16);
                        for x in [&mut a, &mut b] {
                            let t = self.s.m.bin(c, Bin::Shl, *x, k16);
                            *x = self.s.m.bin(c, Bin::AShr, t, k16);
                        }
                    }
                    (a, b)
                } else {
                    (self.src(inst, 0)?, self.src(inst, 1)?)
                };
                let signed = ty == "i32" || ty == "i16";
                let p = match op {
                    "eq" => pred::EQ,
                    "ne" | "lg" => pred::NE,
                    "lt" if signed => pred::SLT,
                    "le" if signed => pred::SLE,
                    "gt" if signed => pred::SGT,
                    "ge" if signed => pred::SGE,
                    "lt" => pred::IULT,
                    "le" => pred::IULE,
                    "gt" => pred::IUGT,
                    "ge" => pred::IUGE,
                    "f" | "t" => {
                        self.lane(inst, Some(op == "t"));
                        return Ok(());
                    }
                    _ => return Err("an integer compare"),
                };
                self.s.m.cmp(c, p, a, b)
            }
            _ => return Err(inst.name()),
        };
        self.lane_bits_for(inst, r);
        Ok(())
    }

    fn lane(&mut self, inst: &Inst, value: Option<bool>) {
        let b = self.s.m.bool(value == Some(true));
        self.lane_bits_for(inst, b);
    }

    fn lane_bits_for(&mut self, inst: &Inst, r: V) {
        let Fields::Valu(v) = &inst.fields else {
            return;
        };
        let code = if inst.name().starts_with("v_cmpx") {
            Some(EXEC)
        } else {
            match v.dst {
                Some(Operand::Scalar { code, .. }) => Some(code),
                _ => None,
            }
        };
        if let Some(lo) = code.and_then(|c| inst.write(Reg::S(c))) {
            self.lane_bits.insert(lo, r);
        }
        for &(_, w) in &inst.writes {
            self.vals
                .entry(w)
                .or_insert(Val::Missing("a lane mask read as data"));
        }
    }

    fn interp(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        let interp = self
            .interps
            .get(&site)
            .copied()
            .ok_or("the first half of an interpolation")?;
        let name = inst.name();
        let (dst, src) = match &inst.fields {
            Fields::Vintrp { dst, src, .. } => (*dst, Some(*src)),
            Fields::Valu(v) => {
                if v.abs != 0 || v.neg != 0 {
                    return Err("interpolation operand modifiers");
                }
                (v.dst.ok_or("an interpolation")?, v.src.get(1).copied())
            }
            _ => unreachable!(),
        };
        let Operand::Vector { reg, .. } = dst else {
            return Err("an interpolation");
        };
        // A float operand of the instruction.
        let float = |l: &mut Self, op: Option<Operand>| -> Result<V, Why> {
            let x = l.operand(inst, &op.ok_or("an interpolation operand")?)?;
            Ok(l.as_float(x))
        };
        // What the result adds to the evaluated channel (a second half's
        // first half, when the halves evaluate on their own).
        let mut add = None;
        let (attribute, eval) = match *interp {
            Interp::Interpolated {
                attribute,
                barycentric,
                ..
            } => {
                let mode = interp_mode(barycentric).ok_or("pull-model interpolation")?;
                let eval = if self.per_vertex(attribute.row) {
                    // The element is read per vertex elsewhere, so it is
                    // constant: weigh its vertices with SV_Barycentrics.
                    let mut ij = [None; 2];
                    for (index, w) in ij.iter_mut().enumerate() {
                        let x = match self.barycentric(barycentric, index as u8) {
                            Val::I32(x) => x,
                            Val::Missing(w) => return Err(w),
                            Val::Bit(_) => unreachable!(),
                        };
                        *w = Some(self.as_float(x));
                    }
                    Eval::Weights {
                        p0: true,
                        i: ij[0],
                        j: ij[1],
                    }
                } else {
                    Eval::Mode(mode)
                };
                (attribute, eval)
            }
            // P0, the provoking vertex: a flat (nointerpolation) input.
            Interp::Vertex {
                attribute,
                vertex: 2,
            } => (attribute, Eval::Mode(1)),
            // P10 and P20: what the first and second halves weigh, P1 - P0
            // and P2 - P0, which is what the hardware holds for an
            // attribute the program also interpolates.
            Interp::Vertex { attribute, vertex } if self.interpolated(attribute.row) => {
                let one = Some(self.s.m.f32(1f32.to_bits()));
                let (i, j) = if vertex == 0 {
                    (one, None)
                } else {
                    (None, one)
                };
                (attribute, Eval::Weights { p0: false, i, j })
            }
            Interp::Vertex { .. } => return Err("a non-provoking vertex value"),
            // A half of an interpolation with computed i or j: P0 + i P10,
            // or the old dst (f16: the third operand) + j P20.
            Interp::Weighted { attribute } if name.starts_with("v_interp_p1") => {
                let i = Some(float(self, src)?);
                (
                    attribute,
                    Eval::Weights {
                        p0: true,
                        i,
                        j: None,
                    },
                )
            }
            Interp::Weighted { attribute } => {
                let old = match &inst.fields {
                    Fields::Valu(v) => v.src.get(2).copied(),
                    _ => Some(dst),
                };
                add = Some(float(self, old)?);
                let j = Some(float(self, src)?);
                (
                    attribute,
                    Eval::Weights {
                        p0: false,
                        i: None,
                        j,
                    },
                )
            }
        };
        let packing = match &self.x.native.io {
            StageIo::Ps { inputs, .. } => inputs
                .iter()
                .find(|i| i.row == attribute.row && i.fp16)
                .map(|i| {
                    let packs = if i.pack2 {
                        input_packs(&self.x.native.io, &self.s.inputs)
                    } else {
                        Vec::new()
                    };
                    (i.pack2, packs)
                }),
            _ => None,
        };
        let f16 = name.ends_with("_f16");
        // The evaluated channel plus `add`, as a float.
        let total = |l: &mut Self, row: u8, ch: u8| -> Result<V, Why> {
            let x = l.eval_channel(row, ch, eval)?;
            let x = l.as_float(x);
            Ok(match add {
                Some(a) => l.s.m.bin(l.cur, Bin::Add, a, x),
                None => x,
            })
        };
        let x = match packing {
            None if f16 || attribute.high => return Err("a 16-bit read of a 32-bit input"),
            None => {
                let x = total(self, attribute.row, attribute.channel)?;
                self.as_int(x)
            }
            Some((pack2, packs)) => {
                // 16-bit values: one in the low half of each dword, or two
                // per dword (`packed_half`); the host's are 32-bit floats.
                let half = |l: &mut Self, h: u8| -> Result<Option<V>, Why> {
                    let src = if pack2 {
                        packed_half(&l.s.inputs, &packs, attribute.row, h)
                    } else {
                        h.is_multiple_of(2).then_some((attribute.row, h / 2))
                    };
                    match src {
                        Some((row, ch)) => total(l, row, ch).map(Some),
                        None => Ok(None),
                    }
                };
                let narrow_f16 = |ctx: &mut Self, val: V| ctx.f16_narrow(val);
                let h = 2 * attribute.channel + u8::from(attribute.high);
                let c = self.cur;
                if name == "v_interp_p1ll_f16" {
                    // An f32 result from 16-bit vertex values.
                    let f = half(self, h)?.ok_or("a packed input half no element holds")?;
                    self.as_int(f)
                } else if f16 {
                    let f = half(self, h)?.ok_or("a packed input half no element holds")?;
                    let lo = narrow_f16(self, f);
                    self.low_half(inst, reg, lo)
                } else if matches!(eval, Eval::Mode(1)) {
                    // The whole dword of a flat input: both halves.
                    let h = 2 * attribute.channel;
                    let z = self.s.m.i32(0);
                    let lo = match half(self, h)? {
                        Some(f) => narrow_f16(self, f),
                        None => z,
                    };
                    let hi = match half(self, h + 1)? {
                        Some(f) => narrow_f16(self, f),
                        None => z,
                    };
                    let k16 = self.s.m.i32(16);
                    let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                    self.s.m.bin(c, Bin::Or, lo, hi)
                } else {
                    return Err("32-bit interpolation of a 16-bit input");
                }
            }
        };
        // A pixel interpolates in every lane; guards only hide inactive ones.
        self.write(inst, Reg::V(reg), x, None);
        Ok(())
    }

    /// Whether the program reads attribute row `row` per vertex (an
    /// interpolation with computed barycentrics, or P10 or P20): then its
    /// element is declared constant and read with `attributeAtVertex`.
    fn per_vertex(&self, row: u8) -> bool {
        self.x.io.interps.iter().any(|(_, i)| match *i {
            Interp::Weighted { attribute } => attribute.row == row,
            Interp::Vertex { attribute, vertex } => {
                attribute.row == row && vertex != 2 && self.interpolated(row)
            }
            Interp::Interpolated { .. } => false,
        })
    }

    /// Whether the program interpolates attribute row `row` (so the
    /// hardware holds P1 - P0 and P2 - P0 for it).
    fn interpolated(&self, row: u8) -> bool {
        self.x.io.interps.iter().any(|(_, i)| match *i {
            Interp::Interpolated { attribute, .. } | Interp::Weighted { attribute } => {
                attribute.row == row
            }
            Interp::Vertex { .. } => false,
        })
    }

    /// Channel `ch` of input row `row` evaluated as `eval` says, as raw bits.
    fn eval_channel(&mut self, row: u8, ch: u8, eval: Eval) -> Result<V, Why> {
        let (id, col) = self
            .find_input(row, ch)
            .ok_or("an input the signature lacks")?;
        let mode = match eval {
            Eval::Mode(mode) => mode,
            Eval::Weights { .. } => 1,
        };
        let e = &mut self.s.inputs[id];
        if e.interp != mode && e.usage != 0 {
            return Err("one input interpolated two ways");
        }
        e.interp = mode;
        let Eval::Weights { p0, i, j } = eval else {
            return match self.load_any_input(id, col) {
                Val::I32(x) => Ok(x),
                _ => Err("an input"),
            };
        };
        let v0 = self.vertex_input(id, col, 0);
        let c = self.cur;
        let mut acc = p0.then_some(v0);
        for (k, w) in [(1, i), (2, j)] {
            let Some(w) = w else { continue };
            let vk = self.vertex_input(id, col, k);
            let d = self.s.m.bin(c, Bin::Sub, vk, v0);
            acc = Some(match acc {
                Some(a) => self.fmad(w, d, a),
                None => self.s.m.bin(c, Bin::Mul, w, d),
            });
        }
        let acc = acc.ok_or("an interpolation")?;
        Ok(self.as_int(acc))
    }

    /// Vertex `k` (0 the provoking vertex, as `barycentric` orders them)
    /// of a constant input element's channel, as a float.
    fn vertex_input(&mut self, id: usize, col: u8, k: u8) -> V {
        let e = &mut self.s.inputs[id];
        e.usage |= 1 << col;
        let int = e.comp != 9;
        let (ty, suffix) = if int {
            (self.s.t.i32, ".i32")
        } else {
            (self.s.t.f32, ".f32")
        };
        self.s.flags |= flags::BARYCENTRICS;
        let entry = self.s.entry;
        let elem_id = self.s.m.i32(id as u32);
        let args = [elem_id, self.s.m.i32(0), self.s.m.i8(col), self.s.m.i8(k)];
        let v = self.s.op(
            entry,
            &format!("attributeAtVertex{suffix}"),
            Attr::ReadNone,
            ty,
            137,
            &args,
        );
        if int {
            self.s.m.cast(entry, Cast::Bitcast, v, self.s.t.f32)
        } else {
            v
        }
    }

    /// `x` (an f16 in the low bits) as the low half of VGPR `reg`: 16-bit
    /// results keep the register's high half (GFX10).
    fn low_half(&mut self, inst: &Inst, reg: u8, x: V) -> V {
        let c = self.cur;
        let old = match inst.read(Reg::V(reg)).map(|o| self.i32_of(o)) {
            Some(Ok(o)) => o,
            _ => self.s.m.i32(0),
        };
        let (high, low) = (self.s.m.i32(0xFFFF_0000), self.s.m.i32(0xFFFF));
        let old = self.s.m.bin(c, Bin::And, old, high);
        let x = self.s.m.bin(c, Bin::And, x, low);
        self.s.m.bin(c, Bin::Or, old, x)
    }

    fn image(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            dmask,
            dim,
            unorm,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *tfe || *lwe {
            return Err("an image access with tfe or lwe");
        }
        let name = inst.name();
        // A load or sample with no channel enabled returns the first.
        let dmask = if *dmask == 0 { &1 } else { dmask };
        let site = (b, i);
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let (kind, coords) = match dim {
            0 => (1, 1),
            1 => (2, 2),
            2 => (4, 3),
            // Sampled (face coordinates and face, see `cube_direction`) or
            // sized only.
            3 if name.starts_with("image_sample")
                || name.starts_with("image_gather")
                || name == "image_get_resinfo" =>
            {
                (5, 3)
            }
            4 => (6, 2),
            5 => (7, 3),
            _ => return Err("an image dimension (cube loads or MSAA)"),
        };
        // Address VGPRs in order.
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        // Full 32-bit address VGPR at `reg_idx` (offset, bias, z-compare).
        let addr_u32 = |l: &mut Self, reg_idx: usize| -> Result<V, Why> {
            let r = *regs.get(reg_idx).ok_or("an image address")?;
            let v = inst.read(Reg::V(r)).ok_or("an image address")?;
            l.i32_of(v)
        };
        // With a16, two 16-bit components per VGPR starting at `base_reg`, low half first.
        let addr_packed = |l: &mut Self, base_reg: usize, k: usize| -> Result<V, Why> {
            let x = addr_u32(l, base_reg + if *a16 { k / 2 } else { k })?;
            if !*a16 {
                return Ok(x);
            }
            let c = l.cur;
            let (sh, mask) = (l.s.m.i32(16 * (k as u32 % 2)), l.s.m.i32(0xFFFF));
            let x = l.s.m.bin(c, Bin::LShr, x, sh);
            Ok(l.s.m.bin(c, Bin::And, x, mask))
        };
        let addr_val = |l: &mut Self, k: usize| -> Result<V, Why> { addr_packed(l, 0, k) };
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked image")?;
        let store = name.starts_with("image_store");
        let uav = store
            || self
                .used_kind(src)
                .is_some_and(|u| u.kind == ResourceType::Uav);
        let props = (kind | if uav { 0x1000 } else { 0 }, 0x409);
        if let Some(op) = name.strip_prefix("image_atomic_") {
            // GLC returns the old value. DXIL implements subtraction by adding
            // the two's complement of the operand at the same width.
            let code = match op {
                "add" | "sub" => 0,
                "and" => 1,
                "or" => 2,
                "xor" => 3,
                "smin" => 4,
                "smax" => 5,
                "umin" => 6,
                "umax" => 7,
                "swap" => 8,
                "cmpswap" => u32::MAX,
                _ => return Err(name),
            };
            let Fields::Image { cache, .. } = &inst.fields else {
                unreachable!()
            };
            if *d16 || *a16 {
                return Err("a 16-bit image atomic");
            }
            // Compare-exchange consumes a replacement followed by a comparand.
            let compare = code == u32::MAX;
            let wide = match (compare, *dmask) {
                (false, 1) | (true, 3) => false,
                (false, 3) | (true, 15) => true,
                _ => return Err("an image atomic data mask"),
            };
            let iu = self.s.m.undef(self.s.t.i32);
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let Operand::Vector { reg, .. } = *data else {
                return Err("image atomic data");
            };
            let width = if wide { 2 } else { 1 };
            let vals = self.vgprs(inst, data, if compare { 2 * width } else { width })?;
            let (ty, component) = if wide {
                self.s.flags |= flags::INT64 | flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64;
                (self.s.m.int(64), 0x107) // one uint64_t in an R32G32_UINT view
            } else {
                (self.s.t.i32, 0x105)
            };
            let original = if wide {
                self.join64(vals[0], vals[1])
            } else {
                vals[0]
            };
            let value = if op == "sub" {
                let zero = self.s.m.int_const(ty, 0);
                self.s.m.bin(c, Bin::Sub, zero, original)
            } else {
                original
            };
            let h = self.handle(site, src, false, (kind | 0x1000, component))?;
            let mut args = vec![h];
            let (intrinsic, opcode) = if compare {
                let comparand = if wide {
                    self.join64(vals[2], vals[3])
                } else {
                    vals[1]
                };
                args.extend(cs);
                args.extend([comparand, value]);
                let intrinsic = if wide {
                    "atomicCompareExchange.i64"
                } else {
                    "atomicCompareExchange.i32"
                };
                (intrinsic, 79)
            } else {
                args.push(self.s.m.i32(code));
                args.extend(cs);
                args.push(value);
                (
                    if wide {
                        "atomicBinOp.i64"
                    } else {
                        "atomicBinOp.i32"
                    },
                    78,
                )
            };
            let at = self.begin_guarded(guard);
            let r = self
                .s
                .op(self.cur, intrinsic, Attr::NoUnwind, ty, opcode, &args);
            if cache.glc {
                let old = self.end_guarded(at, &[(r, original)])[0];
                if wide {
                    let (lo, hi) = self.split64(old);
                    self.write(inst, Reg::V(reg), lo, None);
                    self.write(inst, Reg::V(reg + 1), hi, None);
                } else {
                    self.write(inst, Reg::V(reg), old, None);
                }
            } else {
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        if store {
            if name != "image_store" {
                return Err("an image store to a mip level");
            }
            // shortcut: stores are taken to write all four channels of a
            // float format (the console converts by the view's format).
            if *dmask != 0xF {
                return Err("an image store of some channels");
            }
            let iu = self.s.m.undef(self.s.t.i32);
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let Operand::Vector { reg, .. } = *data else {
                return Err("image store data");
            };
            let mut vals = Vec::new();
            for k in 0..4u8 {
                // d16: two f16 channels per VGPR, low half first.
                let r = if *d16 { k / 2 } else { k };
                let v = inst.read(Reg::V(reg + r)).ok_or("image store data")?;
                vals.push(if *d16 {
                    let mut x = self.i32_of(v)?;
                    if k % 2 == 1 {
                        let k16 = self.s.m.i32(16);
                        x = self.s.m.bin(self.cur, Bin::LShr, x, k16);
                    }
                    let f32t = self.s.t.f32;
                    self.s
                        .op(self.cur, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x])
                } else {
                    self.float_of(v)?
                });
            }
            let h = self.handle(site, src, false, props)?;
            let at = self.begin_guarded(guard);
            let mut args = vec![h];
            args.extend(cs);
            args.extend(vals);
            args.push(self.s.m.i8(0xF));
            let void = self.s.t.void;
            self.s.op(
                self.cur,
                "textureStore.f32",
                Attr::NoUnwind,
                void,
                67,
                &args,
            );
            self.end_guarded(at, &[]);
            return Ok(());
        }
        let has_cl = name.ends_with("_cl");
        let (op, sample) = match name {
            "image_sample" | "image_sample_o" | "image_sample_cl" => (60, true),
            "image_sample_lz" | "image_sample_l" | "image_sample_lz_o" => (62, true),
            "image_sample_b" | "image_sample_b_cl" => (61, true),
            "image_sample_c_lz" => (65, true),
            "image_sample_d" | "image_sample_d_cl" => (63, true),
            "image_get_lod" if self.s.pixel => (81, true),
            // Implicit derivatives: pixel shaders only.
            "image_sample_c" if self.s.pixel => (64, true),
            "image_sample_c_cl" if self.s.pixel => (64, true),
            "image_gather4" | "image_gather4_lz" | "image_gather4_lz_o" | "image_gather4_l"
            | "image_gather4_l_o" => (73, true),
            "image_load" | "image_load_mip" => (66, false),
            "image_get_resinfo" => (72, false),
            _ => return Err(name),
        };
        if op == 72 {
            // Width, height, depth or layers, levels (per dmask) of the level
            // in the first address: DXIL's dimensions; a channel DXIL leaves
            // out reads 1 (UAVs: one level).
            let h = self.handle(site, src, false, props)?;
            let mip = if uav {
                self.s.m.undef(self.s.t.i32)
            } else {
                addr_val(self, 0)?
            };
            let i32t = self.s.t.i32;
            let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
            let d = self
                .s
                .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, mip]);
            let one = self.s.m.i32(1);
            let present = match kind {
                1 => [true, false, false, true],
                2 | 5 | 6 => [true, true, false, true],
                _ => [true, true, true, true],
            };
            let Operand::Vector { reg, .. } = *data else {
                return Err("an image result");
            };
            for (k, ch) in (0..4u32).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
                let x = if ch == 3 && uav || !present[ch as usize] {
                    one
                } else {
                    self.s.m.extract(c, d, ch)
                };
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        if uav && op != 66 {
            return Err("sampling a UAV");
        }
        let is_int_texel = !sample && !*d16 && self.texel_only_read_as_integer(inst);
        let uav_bit = if uav { 0x1000 } else { 0 };
        let view_props = if is_int_texel {
            (kind | uav_bit, ELEMENTS_U32X4)
        } else {
            props
        };
        let h = self.handle(site, src, false, view_props)?;
        let fu = self.s.m.undef(self.s.t.f32);
        let iu = self.s.m.undef(self.s.t.i32);
        // A gather at a named level, done as four texel reads (below).
        let mut gathered: Option<[V; 4]> = None;
        // When control flow selects among multiple constant samplers (`chosen_samplers`),
        // `sampler_choice` carries the edge index used to pick the matching sample result.
        let mut sampler_choice: Option<V> = None;
        let sample_results = if sample {
            let ss = self
                .descriptors
                .get(&(site, true))
                .copied()
                .ok_or("an untracked sampler")?;
            // Comparison: the reference value is the first address after
            // the bias, and the sampler is a comparison sampler.
            let cmp = matches!(op, 64 | 65);
            if cmp && (*a16 || dmask.count_ones() != 1) {
                return Err("a comparison sample of 16-bit coordinates or several channels");
            }
            let samp_props = (14 | if cmp { 0x8000 } else { 0 }, 0);
            let sampler_handles =
                if let Some(choice) = self.immediate_sampler_choice(site, ss, samp_props)? {
                    sampler_choice = Some(choice.selector);
                    choice.handles
                } else {
                    vec![self.handle(site, ss, true, samp_props)?]
                };
            let sh = sampler_handles[0];
            // Texel offsets (`_o`) come first: x in bits 0-5, y in 8-13,
            // signed (programmable offsets: gathers only).
            let offset_word = name.ends_with("_o");
            let first = usize::from(offset_word)
                + usize::from(name.starts_with("image_sample_b"))
                + usize::from(cmp);
            // Coordinates the size divides (not the array slice); explicit
            // gradients (x then y) come before the coordinates.
            let spatial = coords - usize::from(kind == 6 || kind == 7);
            // A cube's gradients are the two of its face coordinates.
            let grads = if kind == 5 { 2 } else { spatial };
            let deriv_regs = if op == 63 {
                if *a16 { grads.div_ceil(2) } else { grads }
            } else {
                0
            };
            let coord_base = first + 2 * deriv_regs;
            // With a16, sampling coordinates, gradients, LOD and clamp are f16.
            let to_float = |l: &mut Self, x: V| {
                if *a16 {
                    let f = l.s.t.f32;
                    l.s.op(l.cur, "legacyF16ToF32", Attr::ReadNone, f, 131, &[x])
                } else {
                    l.as_float(x)
                }
            };
            if kind == 5 && (*unorm || op == 81) {
                return Err("a cube sample with texel coordinates or a level query");
            }
            // Unpacks raw coordinate VGPRs into host sampler coordinates (handling a16 halves,
            // cubemap direction reconstruction, and unnormalized texel-coordinate scaling).
            let unpack_sample_coords = |ctx: &mut Self, raw_words: &[V]| -> Vec<V> {
                let mut out_coords = vec![fu; 4];
                for (axis, dst_slot) in out_coords.iter_mut().enumerate().take(coords) {
                    let word_idx = if *a16 { axis / 2 } else { axis };
                    let mut raw_val = raw_words[word_idx];
                    if *a16 {
                        let blk = ctx.cur;
                        let bit_shift = ctx.s.m.i32(((axis & 1) as u32) * 16);
                        let half_mask = ctx.s.m.i32(0xFFFF);
                        let shifted = ctx.s.m.bin(blk, Bin::LShr, raw_val, bit_shift);
                        raw_val = ctx.s.m.bin(blk, Bin::And, shifted, half_mask);
                    }
                    *dst_slot = to_float(ctx, raw_val);
                }
                if kind == 5 {
                    let cube_vec = ctx.cube_direction(out_coords[0], out_coords[1], out_coords[2]);
                    out_coords[0] = cube_vec[0];
                    out_coords[1] = cube_vec[1];
                    out_coords[2] = cube_vec[2];
                }
                if *unorm {
                    // Convert unnormalized texel coordinates to normalized UVs via mip-0 size.
                    let dim_ty = ctx
                        .s
                        .m
                        .named_struct("dx.types.Dimensions", vec![ctx.s.t.i32; 4]);
                    let mip0 = ctx.s.m.i32(0);
                    let dims_res =
                        ctx.s
                            .op(c, "getDimensions", Attr::ReadOnly, dim_ty, 72, &[h, mip0]);
                    for (axis, dst_slot) in out_coords.iter_mut().enumerate().take(spatial) {
                        let extent_i = ctx.s.m.extract(c, dims_res, axis as u32);
                        let extent_f = ctx.s.m.cast(c, Cast::UiToFp, extent_i, ctx.s.t.f32);
                        *dst_slot = ctx.s.m.bin(c, Bin::SDiv, *dst_slot, extent_f);
                    }
                }
                out_coords
            };
            let num_coord_vgprs = if *a16 { coords.div_ceil(2) } else { coords };
            let mut raw_coords = Vec::with_capacity(num_coord_vgprs);
            for offset_idx in 0..num_coord_vgprs {
                raw_coords.push(addr_u32(self, coord_base + offset_idx)?);
            }
            let mut cs = unpack_sample_coords(self, &raw_coords);
            if op == 81 && sampler_handles.len() > 1 {
                return Err("a level-of-detail query through a sampler that control flow picks");
            }
            if op == 81 {
                // The clamped then the unclamped level of detail.
                let Operand::Vector { reg, .. } = *data else {
                    return Err("an image result");
                };
                // Strip non-spatial components (DXIL requires undef array slice for calculateLOD).
                for unused in &mut cs[spatial..] {
                    *unused = fu;
                }
                let f32t = self.s.t.f32;
                let [cx, cy, cz] = [cs[0], cs[1], cs[2]];
                for (k, ch) in (0..2u32).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
                    let clamped = self.s.m.bool(ch == 0);
                    let lod = self.s.op(
                        c,
                        "calculateLOD.f32",
                        Attr::ReadOnly,
                        f32t,
                        81,
                        &[h, sh, cx, cy, cz, clamped],
                    );
                    let x = self.as_int(lod);
                    self.write(inst, Reg::V(reg + k as u8), x, guard);
                }
                return Ok(());
            }
            let offsets = if kind == 5 {
                0
            } else {
                (coords - usize::from(kind == 6 || kind == 7)).min(3)
            };
            let zero = self.s.m.i32(0);
            let mut os = vec![iu; 3];
            for o in os.iter_mut().take(offsets) {
                *o = zero;
            }
            if offset_word && offsets > 0 {
                // Packed texel offsets occupy 6-bit signed fields in bits [5:0], [13:8], [21:16].
                // Fold immediate offsets in DXIL's legal [-8, 7] range directly to constants;
                // fall back to dynamic sign-extension for runtime gather offsets.
                let packed_off = addr_u32(self, 0)?;
                let imm_offsets = self.s.m.int_value(packed_off).and_then(|val| {
                    let raw = val as u32;
                    let mut signed = [0i32; 3];
                    for axis in 0..offsets {
                        let raw6 = ((raw >> (axis * 8)) & 0x3F) as i32;
                        let val_i = if raw6 >= 32 { raw6 - 64 } else { raw6 };
                        if !(-8..=7).contains(&val_i) {
                            return None;
                        }
                        signed[axis] = val_i;
                    }
                    Some(signed)
                });
                if let Some(const_offs) = imm_offsets {
                    for axis in 0..offsets {
                        os[axis] = self.s.m.i32(const_offs[axis] as u32);
                    }
                } else {
                    for (axis, shl_bits) in [(0usize, 26u32), (1, 18), (2, 10)]
                        .into_iter()
                        .take(offsets)
                    {
                        let shl_k = self.s.m.i32(shl_bits);
                        let moved = self.s.m.bin(c, Bin::Shl, packed_off, shl_k);
                        let shr_k = self.s.m.i32(26);
                        os[axis] = self.s.m.bin(c, Bin::AShr, moved, shr_k);
                    }
                }
            }
            let mut args = vec![h, sh];
            args.extend(&cs);
            let clamp = if has_cl {
                let x = addr_packed(self, coord_base, coords)?;
                to_float(self, x)
            } else {
                fu
            };
            // Under a16, LOD bias occupies the lower 16 bits of the address register.
            let load_lod_bias = |ctx: &mut Self| -> Result<V, Why> {
                let raw_bias = addr_u32(ctx, usize::from(offset_word))?;
                if *a16 {
                    let mask16 = ctx.s.m.i32(0xFFFF);
                    let low16 = ctx.s.m.bin(c, Bin::And, raw_bias, mask16);
                    Ok(to_float(ctx, low16))
                } else {
                    Ok(ctx.as_float(raw_bias))
                }
            };
            // Select the DXIL sample intrinsic, or emit explicit texel loads for leveled gathers.
            let sample_intrinsic: Option<(&'static str, u32)> = match op {
                // Compute-stage implicit-derivative sampling synthesizes quad-local finite
                // differences (lane 1 - lane 0 for ddx, lane 2 - lane 0 for ddy) and scales
                // them by 2^bias when a LOD bias is present.
                60 | 61 if self.s.mesh.is_none() && self.s.threads.is_some() => {
                    self.cross_lane(false)?;
                    let bias_val = if op == 61 {
                        Some(load_lod_bias(self)?)
                    } else {
                        None
                    };
                    let mut quad_raw: [Vec<V>; 3] = [
                        Vec::with_capacity(raw_coords.len()),
                        Vec::with_capacity(raw_coords.len()),
                        Vec::with_capacity(raw_coords.len()),
                    ];
                    for (idx, &coord_word) in raw_coords.iter().enumerate() {
                        let vgpr_num = *regs.get(coord_base + idx).ok_or("an image address")?;
                        let ssa_val = inst.read(Reg::V(vgpr_num)).ok_or("an image address")?;
                        let [q0, q1, q2] = self.quad_lanes(ssa_val, coord_word);
                        quad_raw[0].push(q0);
                        quad_raw[1].push(q1);
                        quad_raw[2].push(q2);
                    }
                    let c0 = unpack_sample_coords(self, &quad_raw[0]);
                    let c1 = unpack_sample_coords(self, &quad_raw[1]);
                    let c2 = unpack_sample_coords(self, &quad_raw[2]);
                    let bias_scale = bias_val.map(|b_val| self.unary(21, b_val));
                    let deriv_axes = if kind == 5 { 3 } else { spatial };
                    let mut grads_vec = vec![fu; 6];
                    for axis in 0..deriv_axes {
                        let mut ddx = self.s.m.bin(c, Bin::Sub, c1[axis], c0[axis]);
                        let mut ddy = self.s.m.bin(c, Bin::Sub, c2[axis], c0[axis]);
                        if let Some(scale_f) = bias_scale {
                            ddx = self.s.m.bin(c, Bin::Mul, ddx, scale_f);
                            ddy = self.s.m.bin(c, Bin::Mul, ddy, scale_f);
                        }
                        grads_vec[axis] = ddx;
                        grads_vec[3 + axis] = ddy;
                    }
                    args.extend(&os);
                    args.extend(grads_vec);
                    args.push(clamp);
                    Some(DX_SAMPLE_GRAD)
                }
                // Vertex and mesh stages lack screen-space derivatives; sample mip 0 explicitly.
                60 if !self.s.pixel => {
                    args.extend(&os);
                    args.push(self.s.m.f32(0));
                    Some(DX_SAMPLE_LEVEL)
                }
                60 => {
                    args.extend(&os);
                    args.push(clamp);
                    Some(DX_SAMPLE)
                }
                61 => {
                    let bias_val = load_lod_bias(self)?;
                    args.extend(&os);
                    if self.s.pixel {
                        args.extend([bias_val, clamp]);
                        Some(DX_SAMPLE_BIAS)
                    } else {
                        args.push(bias_val);
                        Some(DX_SAMPLE_LEVEL)
                    }
                }
                63 if kind == 5 => {
                    // A cube with explicit gradients: the host wants them
                    // as changes of the direction, the console gives the
                    // changes of the face coordinates (the face is one
                    // unit wide). The level they select is taken from the
                    // longer of the two, in texels, and sampled directly.
                    // shortcut: no anisotropic filtering for these samples
                    // (the longer axis alone decides the level).
                    let mut len = [fu; 2];
                    for (axis, slot) in len.iter_mut().enumerate() {
                        let mut sum = self.s.m.f32(0);
                        for k in 0..2 {
                            let x = addr_packed(self, first + axis * deriv_regs, k)?;
                            let x = to_float(self, x);
                            let sq = self.s.m.bin(c, Bin::Mul, x, x);
                            sum = self.s.m.bin(c, Bin::Add, sum, sq);
                        }
                        *slot = self.unary(24, sum); // square root
                    }
                    let longer = self.binary(35, len[0], len[1]); // maximum
                    let i32t = self.s.t.i32;
                    let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                    let z = self.s.m.i32(0);
                    let d = self
                        .s
                        .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, z]);
                    let width = self.s.m.extract(c, d, 0);
                    let width = self.s.m.cast(c, Cast::UiToFp, width, self.s.t.f32);
                    let texels = self.s.m.bin(c, Bin::Mul, longer, width);
                    // DXIL unary op 23 computes log2; zero texel footprint yields -inf (clamped to mip 0).
                    let mip_lod = self.unary(23, texels);
                    args.extend(&os);
                    args.push(mip_lod);
                    Some(DX_SAMPLE_LEVEL)
                }
                63 => {
                    let mut g = vec![fu; 6];
                    for k in 0..spatial {
                        let x = addr_packed(self, first, k)?;
                        g[k] = to_float(self, x);
                        let y = addr_packed(self, first + deriv_regs, k)?;
                        g[3 + k] = to_float(self, y);
                    }
                    args.extend(&os);
                    args.extend(g);
                    args.push(clamp);
                    Some(DX_SAMPLE_GRAD)
                }
                64 | 65 => {
                    let reference = addr_u32(self, first - 1)?;
                    let reference = self.as_float(reference);
                    args.extend(&os);
                    args.push(reference);
                    let op_sym = if op == 64 {
                        args.push(clamp);
                        "sampleCmp.f32"
                    } else {
                        "sampleCmpLevelZero.f32"
                    };
                    Some((op_sym, op))
                }
                62 => {
                    let lod = if name == "image_sample_l" {
                        let x = addr_packed(self, coord_base, coords)?;
                        to_float(self, x)
                    } else {
                        self.s.m.f32(0)
                    };
                    args.extend(&os);
                    args.push(lod);
                    Some(DX_SAMPLE_LEVEL)
                }
                _ => {
                    if name == "image_gather4" {
                        return Err("a gather with implicit level");
                    }
                    if dmask.count_ones() != 1 {
                        return Err("a gather of several channels");
                    }
                    if matches!(name, "image_gather4_l" | "image_gather4_l_o")
                        && coords == 2
                        && spatial == 2
                    {
                        // The host's gather has no level: it read level 0
                        // where the title names one (the depth pyramid its
                        // occlusion tests read: most of the world was
                        // culled against the wrong depths). The four texels
                        // are read at the level instead, in the gather's
                        // order: (u0,v1) (u1,v1) (u1,v0) (u0,v0).
                        // With an offset too (`image_gather4_l_o`): the
                        // offset is in texels of that level.
                        // The title's meshlet culling takes a 4x4 block of
                        // the pyramid as one gather and three offset ones
                        // ((2,0), (0,2), (2,2)); the three read level 0,
                        // two texels beside the first one's place, so a
                        // meshlet three or four texels wide was tested
                        // against a quarter of what it covers.
                        // shortcut: the level is rounded to a whole one and
                        // coordinates past the edge are clamped, whatever
                        // the sampler says.
                        let lod = addr_packed(self, coord_base, coords)?;
                        let lod = to_float(self, lod);
                        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
                        let zero = self.s.m.f32(0);
                        let lod = self.binary(35, lod, zero); // maximum
                        let lod = self.unary(26, lod); // round to nearest
                        let mip = self.s.m.cast(c, Cast::FpToUi, lod, i32t);
                        let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                        let d = self
                            .s
                            .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, mip]);
                        let half = self.s.m.f32(0.5f32.to_bits());
                        let one = self.s.m.f32(1.0f32.to_bits());
                        let (mut lo, mut hi) = ([iu; 2], [iu; 2]);
                        for k in 0..2 {
                            let n = self.s.m.extract(c, d, k as u32);
                            let n = self.s.m.cast(c, Cast::UiToFp, n, f32t);
                            let last = self.s.m.bin(c, Bin::Sub, n, one);
                            let t = self.s.m.bin(c, Bin::Mul, cs[k], n);
                            let t = self.s.m.bin(c, Bin::Sub, t, half);
                            let first = self.unary(27, t); // round down
                            // The offset word's field (0 without one).
                            let by = self.s.m.cast(c, Cast::SiToFp, os[k], f32t);
                            let first = self.s.m.bin(c, Bin::Add, first, by);
                            let next = self.s.m.bin(c, Bin::Add, first, one);
                            for (slot, x) in [(&mut lo[k], first), (&mut hi[k], next)] {
                                let x = self.binary(35, x, zero); // maximum
                                let x = self.binary(36, x, last); // minimum
                                *slot = self.s.m.cast(c, Cast::FpToSi, x, i32t);
                            }
                        }
                        let ch = dmask.trailing_zeros();
                        let mut g = [fu; 4];
                        let texels = [
                            (lo[0], hi[1]),
                            (hi[0], hi[1]),
                            (hi[0], lo[1]),
                            (lo[0], lo[1]),
                        ];
                        for (slot, (x, y)) in g.iter_mut().zip(texels) {
                            let r = self.s.op(
                                c,
                                "textureLoad.f32",
                                Attr::ReadOnly,
                                self.s.t.res_ret,
                                66,
                                &[h, mip, x, y, iu, iu, iu, iu],
                            );
                            *slot = self.s.m.extract(c, r, ch);
                        }
                        gathered = Some(g);
                        None
                    } else {
                        args.extend(&os[..2]);
                        args.push(self.s.m.i32(dmask.trailing_zeros()));
                        Some(DX_TEXTURE_GATHER)
                    }
                }
            };
            if let Some((op_sym, opcode_num)) = sample_intrinsic {
                let mut sample_rets = Vec::with_capacity(sampler_handles.len());
                for &samp_h in &sampler_handles {
                    args[1] = samp_h;
                    let ret_val = self.s.op(
                        c,
                        op_sym,
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        opcode_num,
                        &args,
                    );
                    sample_rets.push(ret_val);
                }
                sample_rets
            } else {
                Vec::new()
            }
        } else {
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let mip = if name == "image_load_mip" {
                addr_val(self, coords)?
            } else if uav {
                // Our declarations have four channels.
                self.s.flags |= flags::TYPED_UAV_LOADS;
                iu
            } else {
                self.s.m.i32(0)
            };
            let mut args = vec![h, mip];
            args.extend(&cs);
            args.extend([iu, iu, iu]);
            if is_int_texel {
                let i32_ty = self.s.t.i32;
                let int_ret_ty = self
                    .s
                    .m
                    .named_struct("dx.types.ResRet.i32", vec![i32_ty; 5]);
                let loaded = self
                    .s
                    .op(c, "textureLoad.i32", Attr::ReadOnly, int_ret_ty, 66, &args);
                vec![loaded]
            } else {
                let loaded = self.s.op(
                    c,
                    "textureLoad.f32",
                    Attr::ReadOnly,
                    self.s.t.res_ret,
                    66,
                    &args,
                );
                vec![loaded]
            }
        };
        let Operand::Vector { reg, .. } = *data else {
            return Err("an image result");
        };
        let channels: Vec<u32> = if op == 73 {
            vec![0, 1, 2, 3]
        } else {
            (0..4).filter(|ch| dmask >> ch & 1 != 0).collect()
        };
        let mut xs = Vec::new();
        for ch in channels {
            let x = if let Some(g) = gathered {
                g[ch as usize]
            } else {
                // Extract the channel from the sole result or multiplex across chosen samplers.
                let (&tail_ret, head_rets) = sample_results
                    .split_last()
                    .ok_or("an image access without a result")?;
                let mut selected = self.s.m.extract(c, tail_ret, ch);
                if let Some(choice_idx) = sampler_choice {
                    for (idx, &ret_val) in head_rets.iter().enumerate().rev() {
                        let alt_comp = self.s.m.extract(c, ret_val, ch);
                        let idx_const = self.s.m.i32(idx as u32);
                        let is_match = self.s.m.cmp(c, pred::EQ, choice_idx, idx_const);
                        selected = self.s.m.select(c, is_match, alt_comp, selected);
                    }
                }
                selected
            };
            let encoded = if *d16 {
                // Hardware memory unit rounds d16 texels to nearest-even FP16 independent of MODE.
                let toward_zero = false;
                self.f16_bits(x, toward_zero)
            } else if is_int_texel {
                x
            } else {
                self.as_int(x)
            };
            xs.push(encoded);
        }
        if *d16 {
            // Two channels per VGPR, low half first (an odd last high half 0).
            let k16 = self.s.m.i32(16);
            xs = xs
                .chunks(2)
                .map(|p| match *p {
                    [lo, hi] => {
                        let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                        self.s.m.bin(c, Bin::Or, lo, hi)
                    }
                    _ => p[0],
                })
                .collect();
        }
        for (k, x) in xs.into_iter().enumerate() {
            self.write(inst, Reg::V(reg + k as u8), x, guard);
        }
        Ok(())
    }

    /// Whether a full-precision `image_load`/`image_load_mip` result is only ever used as
    /// integer bits: followed through phis and through moves, bit operations and lane
    /// shuffles that keep it as it is, it meets at least one integer consumer and nothing that
    /// could take it as a float. Such a load is emitted as `textureLoad.i32` on an unsigned
    /// view, which keeps integer texels exact where a float fetch of a `*_UINT` view is not.
    fn texel_only_read_as_integer(&self, inst: &Inst) -> bool {
        let Fields::Image {
            data: Operand::Vector { reg: first, .. },
            dmask,
            d16,
            ..
        } = inst.fields
        else {
            return false;
        };
        if d16 || !matches!(inst.name(), "image_load" | "image_load_mip") {
            return false;
        }
        let channels = dmask.count_ones() as u8;
        let seeds = (0..channels).filter_map(|k| inst.write(Reg::V(first + k)));
        let mut integer_use = false;
        let float_use = self.walk_operand_uses(seeds, |_, user, regs| {
            match classify_texel_use(user, regs) {
                TexelConsumer::Passthrough => UseFlow::Through,
                TexelConsumer::IntOnly => {
                    integer_use = true;
                    UseFlow::Next
                }
                TexelConsumer::FloatOrUnknown => UseFlow::Stop,
            }
        });
        integer_use && !float_use
    }

    /// The direction a cube sample's face coordinates stand for: the
    /// console takes s and t in [1, 2] (`v_cubesc`/`v_cubetc` over
    /// `|v_cubema|`, plus 1.5) and the face id (`v_cubeid`), which the
    /// host's cube sampling turns back into the same texel.
    // shortcut: the view is taken as a cube, not a cube array (whose face
    // operand adds 8 × the slice).
    fn cube_direction(&mut self, s: V, t: V, face: V) -> [V; 3] {
        let c = self.cur;
        let k = |l: &mut Self, v: f32| l.s.m.f32(v.to_bits());
        let (two, three) = (k(self, 2.0), k(self, 3.0));
        let u = self.s.m.bin(c, Bin::Mul, s, two);
        let u = self.s.m.bin(c, Bin::Sub, u, three);
        let v = self.s.m.bin(c, Bin::Mul, t, two);
        let v = self.s.m.bin(c, Bin::Sub, v, three);
        let z = self.s.m.f32(0x8000_0000);
        let (nu, nv) = (
            self.s.m.bin(c, Bin::Sub, z, u),
            self.s.m.bin(c, Bin::Sub, z, v),
        );
        let (one, mone) = (k(self, 1.0), k(self, -1.0));
        let f = self.s.m.cast(c, Cast::FpToUi, face, self.s.t.i32);
        // Per face +x, -x, +y, -y, +z, -z.
        let table = [
            [one, mone, u, u, u, nu],
            [nv, nv, one, mone, nv, nv],
            [nu, u, v, nv, one, mone],
        ];
        table.map(|row| {
            let mut r = row[0];
            for (n, &x) in row.iter().enumerate().skip(1) {
                let kn = self.s.m.i32(n as u32);
                let is = self.s.m.cmp(c, pred::EQ, f, kn);
                r = self.s.m.select(c, is, x, r);
            }
            r
        })
    }

    /// Emits a DXIL buffer atomic (`atomicCompareExchange.i32` for `u32::MAX`, otherwise
    /// `atomicBinOp.i32` with operation code `atomic_op`) on `handle` at `coords`.
    fn buffer_atomic(&mut self, atomic_op: u32, handle: V, coords: [V; 3], operands: &[V]) -> V {
        let i32_ty = self.s.t.i32;
        if atomic_op == u32::MAX {
            let args = [
                handle,
                coords[0],
                coords[1],
                coords[2],
                operands[1],
                operands[0],
            ];
            self.s.op(
                self.cur,
                "atomicCompareExchange.i32",
                Attr::NoUnwind,
                i32_ty,
                79,
                &args,
            )
        } else {
            let op_id = self.s.m.i32(atomic_op);
            let args = [handle, op_id, coords[0], coords[1], coords[2], operands[0]];
            self.s.op(
                self.cur,
                "atomicBinOp.i32",
                Attr::NoUnwind,
                i32_ty,
                78,
                &args,
            )
        }
    }

    fn buffer(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Buffer {
            data,
            addr,
            soffset,
            offset,
            offen,
            idxen,
            format,
            lds,
            tfe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        if name == "buffer_gl0_inv" || name == "buffer_gl1_inv" {
            // The host has no console buffer cache to invalidate.
            return Ok(());
        }
        if *lds || *tfe {
            return Err("a buffer access to LDS or with tfe");
        }
        if format.is_some() && !name.starts_with("tbuffer_load_format_") {
            return Err(name);
        }
        let site = (b, i);
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let store = name.starts_with("buffer_store_");
        // DXIL atomic operations: add, and, or, xor, signed and unsigned
        // min and max, exchange; compare-exchange apart.
        let atomic = match name.strip_prefix("buffer_atomic_") {
            None => None,
            Some("add") => Some(0),
            Some("and") => Some(1),
            Some("or") => Some(2),
            Some("xor") => Some(3),
            Some("smin") => Some(4),
            Some("smax") => Some(5),
            Some("umin") => Some(6),
            Some("umax") => Some(7),
            Some("swap") => Some(8),
            Some("cmpswap") => Some(u32::MAX),
            Some(_) => return Err(name),
        };
        // Byte and 16-bit accesses: bits, and whether a load sign-extends.
        let narrow = match name {
            "buffer_load_ubyte" | "buffer_store_byte" => Some((8, false)),
            "buffer_load_sbyte" => Some((8, true)),
            "buffer_load_ushort" | "buffer_store_short" => Some((16, false)),
            "buffer_load_sshort" => Some((16, true)),
            _ => None,
        };
        // d16: two 16-bit channels per VGPR, low half first.
        let d16 = name.starts_with("buffer_") && name.contains("_format_d16_");
        let plain = name.replace("_format_d16_", "_format_");
        let (typed, count) = match plain
            .strip_prefix("buffer_load_")
            .or(plain.strip_prefix("buffer_store_"))
            .or(plain.strip_prefix("tbuffer_load_"))
        {
            _ if atomic.is_some() || narrow.is_some() => (false, 1),
            Some("dword") => (false, 1),
            Some("dwordx2") => (false, 2),
            Some("dwordx3") => (false, 3),
            Some("dwordx4") => (false, 4),
            Some("format_x") => (true, 1),
            Some("format_xy") => (true, 2),
            Some("format_xyz") => (true, 3),
            Some("format_xyzw") => (true, 4),
            _ => return Err(name),
        };
        let Operand::Vector { reg: areg, .. } = *addr else {
            return Err("a buffer address");
        };
        let vaddr = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::V(areg + k)).ok_or("a buffer address")?;
            l.i32_of(v)
        };
        let index = if *idxen { Some(vaddr(self, 0)?) } else { None };
        let mut off = self.s.m.i32(u32::from(*offset));
        if *offen {
            let o = vaddr(self, u8::from(*idxen))?;
            off = self.s.m.bin(c, Bin::Add, off, o);
        }
        if !matches!(
            soffset,
            Operand::Scalar { code: NULL, .. } | Operand::Const(128)
        ) {
            let so = self.operand(inst, soffset)?;
            off = self.s.m.bin(c, Bin::Add, off, so);
        }
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked buffer")?;
        let used = self.used_kind(src);
        let is_scalar_u32_uav = typed
            && !d16
            && used.is_some_and(|entry| {
                let target_uav = super::by_hash::current_lowering().uint_buffer;
                entry.kind == ResourceType::Uav
                    && target_uav == Some((entry.user_data, entry.table_offset_dwords))
                    && self
                        .table_place(src)
                        .is_some_and(|(_, dw_off)| dw_off == entry.table_offset_dwords)
            });
        // Fixed table entries accessed strictly as 16-bit halves pass raw uint16 bits through
        // an unsigned typed handle and are registered in `half_views`.
        let half_slot = if typed {
            self.half_place(src, inst)
        } else {
            None
        };
        let use_half_bits = half_slot.is_some();
        let (base, extra) = self.built_offset(src)?;
        if base != 0 {
            let b = self.s.m.i32(base);
            off = self.s.m.bin(c, Bin::Add, off, b);
        }
        if let Some(x) = extra {
            off = self.s.m.bin(c, Bin::Add, off, x);
        }
        // A buffer the program picks from the view heap by an index it
        // computes: no used-resource entry gives its stride, the host's
        // table by heap slot does; the access becomes a raw one at the
        // element's byte. (Also tells the host this shader reads such
        // buffers.)
        let mut index = index;
        let dyn_heap_stride = self.slot_stride(src)?;
        if let Some(stride_val) = dyn_heap_stride
            && let Some(element) = index
            && !typed
            && used.is_none()
        {
            let at = self.s.m.bin(c, Bin::Mul, element, stride_val);
            off = self.s.m.bin(c, Bin::Add, at, off);
            index = None;
        }
        // A structured buffer by its used-resource entry's stride: raw
        // bytes too. The host makes its buffer views raw (a raw read
        // through a structured view gives zeros on NVIDIA), and one kind
        // of view can then serve every shader that reads the buffer.
        if let (Some(element), Some(u)) = (index, used)
            && !typed
            && u.kind != ResourceType::Cbv
            && u.stride >= 4
            && u.stride.is_multiple_of(4)
        {
            let k = self.s.m.i32(u.stride);
            let at = self.s.m.bin(c, Bin::Mul, element, k);
            off = self.s.m.bin(c, Bin::Add, at, off);
            index = None;
        }
        if used.is_some_and(|u| u.kind == ResourceType::Cbv) && !typed {
            // A constant buffer read per lane (a dynamically indexed array).
            // shortcut: the console's CBV descriptor is taken to have a 16-byte
            // stride, as the vector loads of whole rows suggest.
            let byte = match index {
                Some(i) => {
                    let sixteen = self.s.m.i32(16);
                    let rows = self.s.m.bin(c, Bin::Mul, i, sixteen);
                    self.s.m.bin(c, Bin::Add, rows, off)
                }
                None => off,
            };
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err("a buffer result");
            };
            // Table-sourced constant buffers read directly from the mapped raw buffer slice.
            let table_slice = self.table_constant_view(src)?;
            let cbuf_h = match table_slice {
                Some((raw_h, _)) => {
                    // A read at an offset only known at run time.
                    let dynamic_read = None;
                    self.count_constant_read(src, dynamic_read);
                    raw_h
                }
                None => self.handle(site, src, false, CONSTANT_BUFFER_PROPS)?,
            };
            if let Some((_, slice_base)) = table_slice {
                if count > 1 && host_float_bits() != 0 {
                    let dw_mask = self.s.m.i32(!3u32);
                    let aligned_off = self.s.m.bin(c, Bin::And, byte, dw_mask);
                    let base_addr = self.s.m.bin(c, Bin::Add, slice_base, aligned_off);
                    let dwords = super::pegasus_lower::emit_raw_load_dwords(
                        &mut self.s,
                        c,
                        cbuf_h,
                        base_addr,
                        count,
                    );
                    for (idx, dw) in dwords.into_iter().enumerate() {
                        self.write(inst, Reg::V(reg + idx as u8), dw, guard);
                    }
                    return Ok(());
                }
            }
            for idx in 0..count {
                let elem_off = self.s.m.i32(idx * 4);
                let elem_addr = self.s.m.bin(c, Bin::Add, byte, elem_off);
                let word = match table_slice {
                    Some((_, slice_base)) => self.constants_dword(cbuf_h, slice_base, elem_addr),
                    None => self.cbuffer_dword(cbuf_h, elem_addr),
                };
                self.write(inst, Reg::V(reg + idx as u8), word, guard);
            }
            return Ok(());
        }
        let uav = store || atomic.is_some() || used.is_some_and(|u| u.kind == ResourceType::Uav);
        let u = if uav { 0x1000 } else { 0 };
        let iu = self.s.m.undef(self.s.t.i32);
        // Byte-stride (stride == 1) structured buffers fold element index straight into byte offset.
        if !typed {
            if let Some(elem_idx) = index {
                if used.is_some_and(|entry| entry.stride == 1) {
                    off = self.s.m.bin(c, Bin::Add, elem_idx, off);
                    index = None;
                }
            }
        }
        // Apply leading host view byte bias (`SLOT_SHIFTS`) on all untyped/tbuffer raw-handle accesses.
        if (!typed || format.is_some()) && index.is_none() {
            if let Some(bias_bytes) = self.raw_view_bias(src)? {
                off = self.shifted(off, bias_bytes);
            }
        }
        if let Some((bits, signed)) = narrow {
            // Below a dword: raw buffers are read and written in dwords on
            // 4 bytes, so the dword that holds the value is read and
            // shifted, or changed with two atomic operations that touch
            // only the value's own bits (other lanes may write the rest of
            // the dword at the same time). A 16-bit value at a dword's
            // last byte continues in the next dword.
            let byte = match index {
                None => off,
                Some(_) => return Err("a byte or 16-bit buffer access by index"),
            };
            let h = self.handle(site, src, false, (11 | u, 0))?;
            let k3 = self.s.m.i32(3);
            let within = self.s.m.bin(c, Bin::And, byte, k3);
            let aligned = self.s.m.bin(c, Bin::Sub, byte, within);
            let shift = self.s.m.bin(c, Bin::Shl, within, k3);
            let four = self.s.m.i32(4);
            let next = self.s.m.bin(c, Bin::Add, aligned, four);
            let ones = self.s.m.i32(if bits == 8 { 0xff } else { 0xffff });
            let zero = self.s.m.i32(0);
            let k8 = self.s.m.i32(8);
            let straddles = self.s.m.cmp(c, pred::EQ, within, k3);
            if !store {
                let mask = self.s.m.i8(1);
                let align = self.s.m.i32(4);
                let dword = |l: &mut Self, at: V| {
                    let r = l.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        l.s.t.res_ret,
                        139,
                        &[h, at, iu, mask, align],
                    );
                    let f = l.s.m.extract(c, r, 0);
                    l.as_int(f)
                };
                let low = dword(self, aligned);
                let mut x = self.s.m.bin(c, Bin::LShr, low, shift);
                if bits == 16 {
                    let high = dword(self, next);
                    let high = self.s.m.bin(c, Bin::Shl, high, k8);
                    let high = self.s.m.select(c, straddles, high, zero);
                    x = self.s.m.bin(c, Bin::Or, x, high);
                }
                x = self.s.m.bin(c, Bin::And, x, ones);
                if signed {
                    let up = self.s.m.i32(32 - bits);
                    x = self.s.m.bin(c, Bin::Shl, x, up);
                    x = self.s.m.bin(c, Bin::AShr, x, up);
                }
                let Some(Operand::Vector { reg, .. }) = *data else {
                    return Err("a buffer result");
                };
                self.write(inst, Reg::V(reg), x, guard);
                return Ok(());
            }
            let d = data.as_ref().ok_or("buffer store data")?;
            let v = self.vgprs(inst, d, 1)?[0];
            let v = self.s.m.bin(c, Bin::And, v, ones);
            let all = self.s.m.i32(u32::MAX);
            let clear = self.s.m.bin(c, Bin::Shl, ones, shift);
            let keep = self.s.m.bin(c, Bin::Xor, clear, all);
            let set = self.s.m.bin(c, Bin::Shl, v, shift);
            let keep_next = self.s.m.i32(0xffff_ff00);
            let set_next = self.s.m.bin(c, Bin::LShr, v, k8);
            let (and, or) = (self.s.m.i32(1), self.s.m.i32(2));
            let i32t = self.s.t.i32;
            let at = self.begin_guarded(guard);
            for (op, x) in [(and, keep), (or, set)] {
                let args = [h, op, aligned, iu, iu, x];
                self.s
                    .op(self.cur, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args);
            }
            if bits == 16 {
                let second = self.begin_guarded(Some(straddles));
                for (op, x) in [(and, keep_next), (or, set_next)] {
                    let args = [h, op, next, iu, iu, x];
                    self.s
                        .op(self.cur, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args);
                }
                self.end_guarded(second, &[]);
            }
            self.end_guarded(at, &[]);
            return Ok(());
        }
        if let Some(op) = atomic {
            let d = data.as_ref().ok_or("buffer atomic data")?;
            let vals = self.vgprs(inst, d, if op == u32::MAX { 2 } else { 1 })?;
            if index.is_some() {
                return Err("a structured buffer of unknown stride");
            }
            let h = self.handle(site, src, false, (11 | u, 0))?;
            let coords = [off, iu, iu];
            let Operand::Vector { reg, .. } = *d else {
                return Err("buffer atomic data");
            };
            let returns = matches!(inst.fields, Fields::Buffer { cache, .. } if cache.glc);
            let old = match inst.read(Reg::V(reg)) {
                Some(v) if returns => self.i32_of(v)?,
                _ => self.s.m.i32(0),
            };
            // Heap-indexed 32-bit integer typed UAVs (stride == 4 with VIEW_INTEGER set) must
            // dispatch typed atomics with matching UINT/SINT component type to satisfy D3D12
            // validation; all other heap slots execute as raw buffer atomics.
            let typed_dispatch = if let (Some(stride_val), Some((is_int, is_signed))) =
                (dyn_heap_stride, self.heap_view_integer_flags(src)?)
            {
                let four_const = self.s.m.i32(4);
                let stride_eq_4 = self.s.m.cmp(c, pred::EQ, stride_val, four_const);
                let use_typed = self.s.m.bin(c, Bin::And, is_int, stride_eq_4);
                let sh2 = self.s.m.i32(2);
                let elem_idx = self.s.m.bin(c, Bin::LShr, off, sh2);
                Some((use_typed, is_signed, elem_idx))
            } else {
                None
            };
            let at = self.begin_guarded(guard);
            let r = if let Some((use_typed, is_signed, elem_idx)) = typed_dispatch {
                let blk_typed = self.s.m.new_block();
                let blk_u32 = self.s.m.new_block();
                let blk_i32 = self.s.m.new_block();
                let blk_raw = self.s.m.new_block();
                let blk_merge = self.s.m.new_block();
                self.s
                    .m
                    .terminate(self.cur, Term::CondBr(use_typed, blk_typed, blk_raw));
                self.s
                    .m
                    .terminate(blk_typed, Term::CondBr(is_signed, blk_i32, blk_u32));
                let mut branch_vals = Vec::with_capacity(3);
                for (branch_blk, comp_props) in [(blk_u32, 0x105u32), (blk_i32, 0x104u32)] {
                    self.cur = branch_blk;
                    let typed_h = self.handle(site, src, false, (10 | 0x1000, comp_props))?;
                    let res = self.buffer_atomic(op, typed_h, [elem_idx, iu, iu], &vals);
                    branch_vals.push((res, self.cur));
                    self.s.m.terminate(self.cur, Term::Br(blk_merge));
                }
                self.cur = blk_raw;
                let raw_res = self.buffer_atomic(op, h, coords, &vals);
                branch_vals.push((raw_res, self.cur));
                self.s.m.terminate(self.cur, Term::Br(blk_merge));
                self.cur = blk_merge;
                let merged_phi = self.s.m.phi(blk_merge, self.s.t.i32);
                self.s.m.set_phi(merged_phi, branch_vals);
                merged_phi
            } else {
                self.buffer_atomic(op, h, coords, &vals)
            };
            let r = self.end_guarded(at, &[(r, old)])[0];
            if returns {
                self.write(inst, Reg::V(reg), r, None);
            }
            return Ok(());
        }
        if store {
            let regs = if d16 { count.div_ceil(2) } else { count };
            let mut vals =
                self.vgprs(inst, data.as_ref().ok_or("buffer store data")?, regs as u8)?;
            if d16 {
                // Unpack paired 16-bit channels from VGPRs: pass raw low 16 bits for `half_views`,
                // otherwise widen via FP16->FP32 (or zero/sign-extend 16-bit ints when dynamically
                // targeting an integer-format heap buffer).
                let heap_int_flags = if typed && !use_half_bits {
                    self.heap_view_integer_flags(src)?
                } else {
                    None
                };
                let mut unpacked = Vec::with_capacity(count as usize);
                for ch_idx in 0..count {
                    let mut lane_word = vals[(ch_idx / 2) as usize];
                    if (ch_idx & 1) != 0 {
                        let sh16 = self.s.m.i32(16);
                        lane_word = self.s.m.bin(c, Bin::LShr, lane_word, sh16);
                    }
                    if use_half_bits {
                        let mask16 = self.s.m.i32(0xFFFF);
                        unpacked.push(self.s.m.bin(c, Bin::And, lane_word, mask16));
                        continue;
                    }
                    let widened_f = self.s.op(
                        c,
                        "legacyF16ToF32",
                        Attr::ReadNone,
                        self.s.t.f32,
                        131,
                        &[lane_word],
                    );
                    let mut widened_bits = self.as_int(widened_f);
                    if let Some((is_int, is_signed)) = heap_int_flags {
                        let sh16 = self.s.m.i32(16);
                        let mask16 = self.s.m.i32(0xFFFF);
                        let u16_ext = self.s.m.bin(c, Bin::And, lane_word, mask16);
                        let shifted_up = self.s.m.bin(c, Bin::Shl, lane_word, sh16);
                        let s16_ext = self.s.m.bin(c, Bin::AShr, shifted_up, sh16);
                        let int_ext = self.s.m.select(c, is_signed, s16_ext, u16_ext);
                        widened_bits = self.s.m.select(c, is_int, int_ext, widened_bits);
                    }
                    unpacked.push(widened_bits);
                }
                vals = unpacked;
            }
            let mut args = Vec::new();
            let (op, name) = if typed {
                // shortcut: typed stores are taken to write all four channels
                // of a float format.
                if count != 4 || *offen || *offset != 0 {
                    return Err("a typed buffer store of some channels or at an offset");
                }
                let elem_coord = index.unwrap_or_else(|| self.s.m.i32(0));
                if is_scalar_u32_uav {
                    // DXIL requires a full 4-channel write mask even on scalar typed UAV stores.
                    args.push(self.handle(site, src, false, (10 | u, ELEMENTS_U32X1))?);
                    args.extend([elem_coord, iu]);
                    args.extend(vals);
                    DX_BUFFER_STORE_I32
                } else if let Some(slot_key) = half_slot {
                    self.count_half_access(slot_key);
                    args.push(self.handle(site, src, false, (10 | u, ELEMENTS_U32X4))?);
                    args.extend([elem_coord, iu]);
                    args.extend(vals);
                    DX_BUFFER_STORE_I32
                } else {
                    args.push(self.handle(site, src, false, (10 | u, 0x409))?);
                    args.extend([elem_coord, iu]);
                    for val_bits in vals {
                        args.push(self.as_float(val_bits));
                    }
                    (69, "bufferStore.f32")
                }
            } else {
                if index.is_some() {
                    return Err("a structured buffer of unknown stride");
                }
                args.push(self.handle(site, src, false, (11 | u, 0))?);
                args.extend([off, iu]);
                args.extend(&vals);
                args.resize(7, iu);
                (140, "rawBufferStore.i32")
            };
            args.push(self.s.m.i8(if typed { 0xF } else { (1u8 << count) - 1 }));
            if !typed {
                args.push(self.s.m.i32(4));
            }
            let at = self.begin_guarded(guard);
            let void = self.s.t.void;
            self.s.op(self.cur, name, Attr::NoUnwind, void, op, &args);
            self.end_guarded(at, &[]);
            return Ok(());
        }
        if let Some(f) = *format {
            if index.is_some() {
                return Err("a typed-format load by index");
            }
            let h = self.handle(site, src, false, (11 | u, 0))?;
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err("a buffer result");
            };
            for (k, x) in self.format_load(h, off, f, count)?.into_iter().enumerate() {
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        let r = if typed {
            if *offen || matches!(off, V::Inst(_)) || *offset != 0 {
                return Err("a typed buffer load at an offset");
            }
            if uav {
                self.s.flags |= flags::TYPED_UAV_LOADS;
            }
            let elem_coord = index.unwrap_or_else(|| self.s.m.i32(0));
            if is_scalar_u32_uav || use_half_bits {
                if let Some(slot_key) = half_slot {
                    self.count_half_access(slot_key);
                }
                let fmt_props = if is_scalar_u32_uav { 0x105 } else { 0x405 };
                let typed_h = self.handle(site, src, false, (10 | u, fmt_props))?;
                let i32_ty = self.s.t.i32;
                let int_ret_ty = self
                    .s
                    .m
                    .named_struct("dx.types.ResRet.i32", vec![i32_ty; 5]);
                self.s.op(
                    c,
                    "bufferLoad.i32",
                    Attr::ReadOnly,
                    int_ret_ty,
                    68,
                    &[typed_h, elem_coord, iu],
                )
            } else {
                let typed_h = self.handle(site, src, false, (10 | u, 0x409))?;
                self.s.op(
                    c,
                    "bufferLoad.f32",
                    Attr::ReadOnly,
                    self.s.t.res_ret,
                    68,
                    &[typed_h, elem_coord, iu],
                )
            }
        } else {
            let mask = self.s.m.i8((1u8 << count) - 1);
            let align = self.s.m.i32(4);
            if index.is_some() {
                return Err("a structured buffer of unknown stride");
            }
            let h = self.handle(site, src, false, (11 | u, 0))?;
            self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[h, off, iu, mask, align],
            )
        };
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err("a buffer result");
        };
        if d16 {
            // Pack two 16-bit channels per destination VGPR (zero-filling an odd high half).
            // Preserves raw 16-bit integers for `half_views` and heap-indexed integer buffers.
            let heap_int_flags = if typed && !use_half_bits {
                self.heap_view_integer_flags(src)?
            } else {
                None
            };
            let sh16 = self.s.m.i32(16);
            for reg_idx in 0..count.div_ceil(2) {
                let mut packed_word: Option<V> = None;
                let ch_start = reg_idx * 2;
                let ch_end = (ch_start + 2).min(count);
                for ch_idx in (ch_start..ch_end).rev() {
                    let raw_ch = self.s.m.extract(c, r, ch_idx);
                    let half_bits = if use_half_bits {
                        let mask16 = self.s.m.i32(0xFFFF);
                        self.s.m.bin(c, Bin::And, raw_ch, mask16)
                    } else {
                        let f16_rne = self.f16_bits(raw_ch, false);
                        if let Some((is_int, _)) = heap_int_flags {
                            let as_i32 = self.as_int(raw_ch);
                            let mask16 = self.s.m.i32(0xFFFF);
                            let low16 = self.s.m.bin(c, Bin::And, as_i32, mask16);
                            self.s.m.select(c, is_int, low16, f16_rne)
                        } else {
                            f16_rne
                        }
                    };
                    packed_word = Some(match packed_word {
                        Some(hi_half) => {
                            let shifted_hi = self.s.m.bin(c, Bin::Shl, hi_half, sh16);
                            self.s.m.bin(c, Bin::Or, half_bits, shifted_hi)
                        }
                        None => half_bits,
                    });
                }
                self.write(
                    inst,
                    Reg::V(reg + reg_idx as u8),
                    packed_word.expect("a channel"),
                    guard,
                );
            }
            return Ok(());
        }
        for ch_idx in 0..count {
            let extracted = self.s.m.extract(c, r, ch_idx);
            let out_bits = if is_scalar_u32_uav || use_half_bits {
                extracted
            } else {
                self.as_int(extracted)
            };
            self.write(inst, Reg::V(reg + ch_idx as u8), out_bits, guard);
        }
        Ok(())
    }

    fn export(&mut self, b: usize, i: usize) -> Result<(), Why> {
        let e = *self
            .exports
            .get(&(b, i))
            .ok_or("an export I/O raising did not see")?;
        if e.compressed {
            return Err("a compressed export");
        }
        let guard = self.guard(b, i)?;
        let mesh = self.s.mesh.is_some();
        let c = self.cur;
        if let Some(g) = guard
            && !mesh
        {
            // Permit non-final pixel exports guarded by the exact same EXEC mask as a later
            // `done` export in the same block, discarding inactive lanes early.
            let cur_guard = self.x.st.guards[b][i];
            let matches_final_export = ((i + 1)..self.x.p.blocks[b].insts.len()).any(|later| {
                self.exports
                    .get(&(b, later))
                    .is_some_and(|later_exp| later_exp.done)
                    && self.x.st.guards[b][later] == cur_guard
            });
            if !self.s.pixel || (!e.done && !matches_final_export) {
                return Err("a conditional export");
            }
            let true_bit = self.s.m.bool(true);
            let kill_cond = self.s.m.bin(c, Bin::Xor, g, true_bit);
            self.s.op(
                c,
                "discard",
                Attr::NoUnwind,
                self.s.t.void,
                82,
                &[kill_cond],
            );
        }
        if mesh && e.target == Target::Primitive {
            return self.emit_indices((b, i), e, guard);
        }
        let param_row = |usage: Usage, row: u8| match usage {
            // The 2020 compiler leaves a mesh program's first entry zeroed
            // (usage "position"): its row is the one no other entry names.
            Usage::Other(0) if mesh => self.unnamed_row(),
            _ => Some(row),
        };
        // (output element, channel) per exported channel; per-primitive
        // outputs are elements of `prims`.
        let mut stores = Vec::new();
        let primitive = matches!(e.target, Target::PrimitiveParam { .. });
        let outputs = if primitive {
            &self.s.prims
        } else {
            &self.s.outputs
        };
        let by_kind = |kind: u8| outputs.iter().position(|o| o.kind == kind);
        // 16-bit vertex outputs: the halves each dword carries, as (output
        // element, channel, high half) per channel.
        let halves = match e.target {
            Target::Param { usage, row } => {
                param_row(usage, row).and_then(|r| self.half_outputs.get(&r).map(|&h| (r, h)))
            }
            _ => None,
        };
        if let Some((row, (pack2, _))) = halves {
            let packs: Vec<(u8, Option<u8>)> = self
                .half_outputs
                .iter()
                .filter(|(_, h)| h.0)
                .map(|(&r, h)| (r, h.1))
                .collect();
            for ch in 0..4u8 {
                let Some(value) = e.values[usize::from(ch)] else {
                    continue;
                };
                for high in [false, true] {
                    let h = 2 * ch + u8::from(high);
                    let src = if pack2 {
                        packed_half(outputs, &packs, row, h)
                    } else {
                        (!high).then_some((row, ch))
                    };
                    let found = src.and_then(|(r, c)| {
                        outputs.iter().position(|o| {
                            o.row == Some(u32::from(r)) && c >= o.col && c < o.col + o.cols
                        })
                    });
                    if let Some(id) = found {
                        let col = src.expect("found").1 - outputs[id].col;
                        stores.push((id, col, value, Some(high)));
                    }
                }
            }
        }
        for ch in 0..4u8 {
            let Some(value) = e.values[usize::from(ch)] else {
                continue;
            };
            if halves.is_some() {
                break;
            }
            let found = match e.target {
                Target::Color(n) => outputs
                    .iter()
                    .position(|o| o.kind == 16 && o.row == Some(u32::from(n)))
                    .map(|id| (id, ch)),
                Target::Position(0) => by_kind(3).map(|id| (id, ch)),
                Target::Depth => match ch {
                    0 => by_kind(17)
                        .or(by_kind(18))
                        .or(by_kind(19))
                        .map(|id| (id, 0)),
                    1 => by_kind(20).map(|id| (id, 0)),
                    2 => by_kind(14).map(|id| (id, 0)),
                    _ => None,
                },
                Target::Param { usage, row } | Target::PrimitiveParam { usage, row } => {
                    let row = param_row(usage, row);
                    outputs
                        .iter()
                        .position(|o| {
                            row.is_some_and(|r| o.row == Some(u32::from(r)))
                                && ch >= o.col
                                && ch < o.col + o.cols
                        })
                        .map(|id| (id, ch - outputs[id].col))
                }
                Target::Null | Target::Unread => None,
                Target::Position(n @ 1..=2) => {
                    // shortcut: without the misc vector (point size, render
                    // target or viewport index) pos1 and pos2 carry the clip
                    // then cull distances, in semantic order.
                    if outputs.iter().any(|o| matches!(o.kind, 4 | 5)) {
                        return Err("render-target or viewport index exports");
                    }
                    let mut dists: Vec<usize> = (0..outputs.len())
                        .filter(|&i| matches!(outputs[i].kind, 6 | 7))
                        .collect();
                    dists.sort_by_key(|&i| (outputs[i].kind, outputs[i].index));
                    let flat: Vec<(usize, u8)> = dists
                        .iter()
                        .flat_map(|&i| (0..outputs[i].cols).map(move |c| (i, c)))
                        .collect();
                    // Channels past the distances the signature declares are
                    // ones the clipper does not enable (`PA_CL_VS_OUT_CNTL`).
                    let k = usize::from(n - 1) * 4 + usize::from(ch);
                    flat.get(k).copied()
                }
                Target::Position(_) => return Err("clip, cull or point-size exports"),
                Target::Primitive => return Err("a primitive export"),
            };
            if let Some((id, col)) = found {
                stores.push((id, col, value, None));
            }
        }
        fn elements<'l>(l: &'l mut Lower, primitive: bool) -> &'l mut Vec<SigElement> {
            if primitive {
                &mut l.s.prims
            } else {
                &mut l.s.outputs
            }
        }
        if stores
            .iter()
            .any(|s| s.3.is_none() && elements(self, primitive)[s.0].half)
        {
            return Err("a 16-bit output the stage data does not mark");
        }
        // A mesh lane writes its own vertex or primitive, where it exports.
        let at = if mesh {
            let flat = self.mesh_thread();
            let mesh_guard = if let Some((dyn_v, dyn_p)) = self.dyn_mesh_counts {
                let dyn_lim = if primitive { dyn_p } else { dyn_v };
                let in_bounds = self.s.m.cmp(self.cur, pred::IULT, flat, dyn_lim);
                match guard {
                    Some(g) => Some(self.s.m.bin(self.cur, Bin::And, g, in_bounds)),
                    None => Some(in_bounds),
                }
            } else {
                let limit = if let Some(m) = self.s.mesh {
                    if primitive {
                        m.max_primitives
                    } else {
                        m.max_vertices
                    }
                } else {
                    0
                };
                let threads = self.s.threads.map(|t| t[0]).unwrap_or(u32::MAX);
                if limit > 0 && threads > limit {
                    let lim = self.s.m.i32(limit);
                    let in_bounds = self.s.m.cmp(self.cur, pred::IULT, flat, lim);
                    match guard {
                        Some(g) => Some(self.s.m.bin(self.cur, Bin::And, g, in_bounds)),
                        None => Some(in_bounds),
                    }
                } else {
                    guard
                }
            };
            self.begin_guarded(mesh_guard)
        } else {
            None
        };
        let (name, opcode) = match (mesh, primitive) {
            (false, _) => ("storeOutput", 5),
            (true, false) => ("storeVertexOutput", 171),
            (true, true) => ("storePrimitiveOutput", 172),
        };
        for (id, col, value, half) in stores {
            let mut x = self.i32_of(value)?;
            if let Some(high) = half {
                // An f16 half, declared a 32-bit float on the host.
                let c = self.cur;
                if high {
                    let k16 = self.s.m.i32(16);
                    x = self.s.m.bin(c, Bin::LShr, x, k16);
                }
                let f32t = self.s.t.f32;
                let f = self
                    .s
                    .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x]);
                x = self.as_int(f);
            }
            let el = &mut elements(self, primitive)[id];
            el.usage |= 1 << col;
            let comp_code = el.comp;
            let (suffix, x) = match comp_code {
                9 if half.is_some() => (".f32", self.as_float(x)),
                9 => {
                    let f = match self.floats.get(&value) {
                        Some(&f) => f,
                        None => self.as_float(x),
                    };
                    (".f32", f)
                }
                _ => (".i32", x),
            };
            let elem_id = self.s.m.i32(id as u32);
            let mut args = vec![elem_id, self.s.m.i32(0), self.s.m.i8(col), x];
            if mesh {
                args.push(self.mesh_thread());
            }
            let void = self.s.t.void;
            self.s.op(
                self.cur,
                &format!("{name}{suffix}"),
                Attr::NoUnwind,
                void,
                opcode,
                &args,
            );
        }
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// Mesh: `exp prim` as the lane's primitive. Bit 31 culls it (all
    /// indices 0: no area).
    fn emit_indices(&mut self, site: Site, e: &Export, guard: Option<V>) -> Result<(), Why> {
        let v = e.values[0].ok_or("a primitive export without its indices")?;
        let flat = self.mesh_thread();
        let dyn_counts = self.dyn_mesh_counts;
        let check_mode = dyn_counts.map(|_| {
            self.dyn_mesh
                .as_ref()
                .and_then(|plan| plan.prim_checks.get(&site).copied())
                .unwrap_or(mesh_dynamic::PrimCheckMode::CheckDynamic)
        });
        let guard = if let Some((_, dyn_p)) = dyn_counts {
            let in_bounds = self.s.m.cmp(self.cur, pred::IULT, flat, dyn_p);
            match guard {
                Some(g) => Some(self.s.m.bin(self.cur, Bin::And, g, in_bounds)),
                None => Some(in_bounds),
            }
        } else if let Some(mesh) = self.s.mesh {
            let threads = self.s.threads.map(|t| t[0]).unwrap_or(u32::MAX);
            if threads > mesh.max_primitives {
                let p = self.s.m.i32(mesh.max_primitives);
                let in_bounds = self.s.m.cmp(self.cur, pred::IULT, flat, p);
                match guard {
                    Some(g) => Some(self.s.m.bin(self.cur, Bin::And, g, in_bounds)),
                    None => Some(in_bounds),
                }
            } else {
                guard
            }
        } else {
            guard
        };
        if check_mode == Some(mesh_dynamic::PrimCheckMode::AlwaysCulled) {
            let at = self.begin_guarded(guard);
            let c = self.cur;
            let z = self.s.m.i32(0);
            let void = self.s.t.void;
            self.s.op(
                c,
                "emitIndices",
                Attr::NoUnwind,
                void,
                169,
                &[flat, z, z, z],
            );
            self.end_guarded(at, &[]);
            return Ok(());
        }
        let x = self.i32_of(v)?;
        let at = self.begin_guarded(guard);
        let c = self.cur;
        let z = self.s.m.i32(0);
        let mut culled = self.s.m.cmp(c, pred::SLT, x, z);
        // A primitive that names a vertex past the declared count, or one
        // no lane writes (lane n writes vertex n alone), is culled too: the
        // host would read a vertex nothing set, at any position.
        // Under dynamic counts, compare against `dyn_v` unless the shader already
        // bounds-checked all 3 corners against the proven `dyn_v`.
        let written_v: Option<V> = match (dyn_counts, check_mode) {
            (Some(_), Some(mesh_dynamic::PrimCheckMode::AlreadyChecked)) => None,
            (Some((dyn_v, _)), _) => Some(dyn_v),
            (None, _) => self.s.mesh.map(|m| {
                self.s.m.i32(
                    m.max_vertices
                        .min(self.s.threads.map_or(u32::MAX, |t| t[0])),
                )
            }),
        };
        let mut indices = [z; 3];
        for (k, slot) in indices.iter_mut().enumerate() {
            let bit_off = self.s.m.i32((k as u32) * 10);
            let idx_mask = self.s.m.i32(super::mesh_corner_bits());
            let i = self.s.m.bin(c, Bin::LShr, x, bit_off);
            let i = self.s.m.bin(c, Bin::And, i, idx_mask);
            if let Some(n) = written_v {
                let past = self.s.m.cmp(c, pred::IUGE, i, n);
                culled = self.s.m.bin(c, Bin::Or, culled, past);
            }
            *slot = i;
        }
        let mut args = vec![flat];
        for i in indices {
            args.push(self.s.m.select(c, culled, z, i));
        }
        let void = self.s.t.void;
        self.s
            .op(c, "emitIndices", Attr::NoUnwind, void, 169, &args);
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// The per-vertex arbitrary row no mesh output entry names but one
    /// (the 2020 compiler's zeroed entry).
    fn unnamed_row(&self) -> Option<u8> {
        let StageIo::Ms(ms) = &self.x.native.io else {
            return None;
        };
        let named = |r: u32| {
            ms.outputs
                .iter()
                .any(|o| o.param & 0x80 == 0 && o.usage != Usage::Other(0) && u32::from(o.row) == r)
        };
        let free: std::collections::BTreeSet<u32> = self
            .s
            .outputs
            .iter()
            .filter(|o| o.kind == 0)
            .filter_map(|o| o.row)
            .filter(|&r| !named(r))
            .collect();
        match free.into_iter().collect::<Vec<_>>()[..] {
            [r] => u8::try_from(r).ok(),
            _ => None,
        }
    }

    fn exit(&mut self, b: usize) -> Result<(), Stop> {
        let offset = self.x.p.blocks[b]
            .insts
            .last()
            .map_or(self.x.p.blocks[b].offset, |i| i.machine.offset);
        let term = match self.x.st.exits[b] {
            LaneExit::Jump(t) if self.counters.contains_key(&t) && self.rpo[t] <= self.rpo[b] => {
                let ok = self.count_iteration(t, pred::IULT);
                let abort = self.abort_block();
                Term::CondBr(ok, self.block[t].expect("reachable"), abort)
            }
            LaneExit::Jump(t) => {
                self.enter_loop(b, t, self.cur);
                Term::Br(self.block[t].expect("reachable"))
            }
            LaneExit::Branch {
                when,
                taken,
                not_taken,
            } => {
                // A negated condition branches the other way round.
                let (cond, taken, not_taken) = match self.x.st.bools.node(when) {
                    _ if self.x.st.wide.contains(&b) => {
                        let c = self
                            .wave_wide(b, when)
                            .map_err(|w| unsupported(offset, w))?;
                        (c, taken, not_taken)
                    }
                    Some((atom, Bool::TRUE, Bool::FALSE)) => {
                        let a = self
                            .atom(atom, self.cur)
                            .map_err(|w| unsupported(offset, w))?;
                        (a, not_taken, taken)
                    }
                    _ => {
                        let c = self
                            .boolean(when, self.cur)
                            .map_err(|w| unsupported(offset, w))?;
                        (c, taken, not_taken)
                    }
                };
                // Inside a stripped-branch region, any wave that has no remaining active lanes
                // takes the statically identified loop-escape edge (`ir::ways`). Select the
                // innermost stripped branch whose region contains both `b` and the loop header.
                let escape_way = self.ways.get(b).copied().flatten();
                let escape_site = escape_way.and_then(|w| {
                    self.left
                        .iter()
                        .enumerate()
                        .filter(|(_, left_info)| {
                            left_info.region[b]
                                && left_info.region[w.header]
                                && self.rpo[left_info.block] != usize::MAX
                        })
                        .max_by_key(|(_, left_info)| self.rpo[left_info.block])
                        .map(|(idx, _)| idx)
                });
                // The escape only applies when the stripped site materializes a wave state and,
                // for a site that ended an empty wave outright, only per lane.
                let escape = match escape_site {
                    Some(site_idx) => self
                        .materialize_gone_site(site_idx)
                        .map_err(|msg| unsupported(offset, msg))?
                        .filter(|state| self.alone(site_idx) || !state.early_exit)
                        .map(|state| (site_idx, state)),
                    None => None,
                };
                let cond = match (escape_way, escape) {
                    (Some(way), Some((site_idx, state))) => {
                        let per_lane_escape = self.alone(site_idx);
                        if way.against && !(per_lane_escape && self.left[site_idx].ends) {
                            return Err(unsupported(
                                offset,
                                "a loop a lane outside its masks cannot leave by them",
                            ));
                        }
                        let force_exit = if per_lane_escape {
                            state.lane_left
                        } else {
                            state.all_dead
                        };
                        self.reflect_forced_escape_into_scc(b, when, way.to, force_exit);
                        self.merge_forced_escape(cond, force_exit, way.to == taken)
                    }
                    (_, _) => cond,
                };
                // A back edge is taken only below the iteration limit.
                let back =
                    |l: &Self, to: usize| l.counters.contains_key(&to) && l.rpo[to] <= l.rpo[b];
                // (No `xor` of a compare: a loop exit testing one hung the
                // AMD driver.)
                let cond = if back(self, taken) {
                    let ok = self.count_iteration(taken, pred::IULT);
                    self.s.m.bin(self.cur, Bin::And, cond, ok)
                } else if back(self, not_taken) {
                    let stop = self.count_iteration(not_taken, pred::IUGE);
                    self.s.m.bin(self.cur, Bin::Or, cond, stop)
                } else {
                    cond
                };
                // Critical edges get a block of their own, so loops have
                // dedicated exits and preheaders as DXC emits them.
                let (t, f) = (self.edge(b, taken), self.edge(b, not_taken));
                for (to, via) in [(taken, t), (not_taken, f)] {
                    if !back(self, to) {
                        // From an edge block, or from here.
                        let from = if Some(via) == self.block[to] {
                            self.cur
                        } else {
                            via
                        };
                        self.enter_loop(b, to, from);
                    }
                }
                Term::CondBr(cond, t, f)
            }
            LaneExit::End => {
                if self.s.pixel && !self.exported[b] && !self.has_done_export(b) {
                    // A lane leaving without its final export was killed.
                    let t = self.s.m.bool(true);
                    self.s
                        .op(self.cur, "discard", Attr::NoUnwind, self.s.t.void, 82, &[t]);
                }
                Term::Ret
            }
            LaneExit::Indirect => return Err(unsupported(offset, "an indirect jump")),
        };
        let _ = Exit::End;
        // Loop-report guards split the latch block inside `count_iteration`, which moves
        // `self.cur`; the block that finally terminates is then the real tail of `b`.
        let latch_was_split = super::loop_report();
        if latch_was_split {
            self.tail[b] = Some(self.cur);
        }
        self.s.m.terminate(self.cur, term);
        Ok(())
    }

    /// A forced stripped-region loop escape on a branch that tests a uniform SCC bit defined
    /// in block `b` itself is written back into that bit, so later readers of the SCC see
    /// the same decision the branch took.
    fn reflect_forced_escape_into_scc(
        &mut self,
        b: usize,
        when: Bool,
        escape_to: usize,
        force_exit: V,
    ) {
        let Some((Atom::Uniform(scc_val), lo, hi)) = self.x.st.bools.node(when) else {
            return;
        };
        let bit_selects_taken = match (lo, hi) {
            (Bool::FALSE, Bool::TRUE) => true,
            (Bool::TRUE, Bool::FALSE) => false,
            _ => return,
        };
        if self.def_block.get(&scc_val) != Some(&b) || self.phi_at.contains_key(&scc_val) {
            return;
        }
        let Some(&Val::Bit(original)) = self.vals.get(&scc_val) else {
            return;
        };
        let taken_target = match self.x.st.exits[b] {
            LaneExit::Branch { taken: target, .. } => target,
            _ => escape_to,
        };
        let escape_is_taken = escape_to == taken_target;
        let forced = self.s.m.bool(bit_selects_taken == escape_is_taken);
        let rewritten = self.s.m.select(self.cur, force_exit, forced, original);
        self.vals.insert(scc_val, Val::Bit(rewritten));
    }

    /// Folds a forced escape into a branch condition: an escape along the taken edge ORs into
    /// the condition; one along the fall-through edge masks the condition off.
    fn merge_forced_escape(&mut self, cond: V, force_exit: V, escape_on_taken: bool) -> V {
        let c = self.cur;
        if escape_on_taken {
            return self.s.m.bin(c, Bin::Or, cond, force_exit);
        }
        let all_ones = self.s.m.bool(true);
        let stay_in_loop = self.s.m.bin(c, Bin::Xor, force_exit, all_ones);
        self.s.m.bin(c, Bin::And, cond, stay_in_loop)
    }

    /// A forward edge into loop header `to` (from DXIL block `via`) starts
    /// its count at 0.
    fn enter_loop(&mut self, _from: usize, to: usize, via: usize) {
        if let Some((_, incoming)) = self.counters.get_mut(&to) {
            let z = self.s.m.i32(0);
            incoming.push((z, via));
        }
    }

    /// A back edge to header `to` (a back edge keeps its block, no
    /// critical-edge block): the count goes up; the result compares it with
    /// [`LOOP_LIMIT`] by `p` (below: go on; at or above: stop).
    fn count_iteration(&mut self, to: usize, p: u8) -> V {
        let c = self.cur;
        let (phi, _) = self.counters[&to];
        let one = self.s.m.i32(1);
        let next = self.s.m.bin(c, Bin::Add, phi, one);
        // Cap per-stage iteration counts to avoid GPU TDR hangs when uninitialized buffers cause
        // runaway loops (128 PS, 256 VS/MS, 4096 CS unless overridden via `loop_limit`).
        let cap = match super::loop_limit() {
            LOOP_LIMIT if self.s.pixel => 128,
            LOOP_LIMIT if self.s.mesh.is_some() || self.s.threads.is_none() => 256,
            LOOP_LIMIT => 4096,
            explicit => explicit,
        };
        let limit = self.s.m.i32(cap);
        let over = self.s.m.cmp(c, p, next, limit);
        let at_cap = if p == pred::IUGE { Some(over) } else { None };
        self.report_capped_loop(to, next, limit, at_cap);
        self.counters
            .get_mut(&to)
            .expect("header")
            .1
            .push((next, self.cur));
        over
    }

    /// Diagnostic hook: when loop reporting is enabled, records a lane whose iteration count
    /// `next` reached `limit` for the loop headed by `to`. `at_cap` reuses an existing
    /// `next >= limit` compare when the caller already built one.
    fn report_capped_loop(&mut self, to: usize, next: V, limit: V, at_cap: Option<V>) {
        if !super::loop_report() {
            return;
        }
        let reached = at_cap.unwrap_or_else(|| self.s.m.cmp(self.cur, pred::IUGE, next, limit));
        let guard = self.begin_guarded(Some(reached));
        let header_offset = self.x.p.blocks[to].offset as u32;
        self.s
            .report_loop(self.cur, super::by_hash::current_hash(), header_offset);
        self.end_guarded(guard, &[]);
    }

    /// The block a lane stopped by [`LOOP_LIMIT`] leaves through.
    fn abort_block(&mut self) -> usize {
        if let Some(a) = self.abort {
            return a;
        }
        let a = self.s.m.new_block();
        if self.s.pixel {
            let t = self.s.m.bool(true);
            self.s
                .op(a, "discard", Attr::NoUnwind, self.s.t.void, 82, &[t]);
        }
        self.s.m.terminate(a, Term::Ret);
        self.abort = Some(a);
        a
    }

    /// The DXIL block a branch from IR block `from` to `to` goes to.
    fn edge(&mut self, from: usize, to: usize) -> usize {
        let target = self.block[to].expect("reachable");
        let preds = self.x.p.blocks[to]
            .preds
            .iter()
            .filter(|&&q| self.block[q].is_some())
            .count();
        // Back edges stay as they are: the exiting block is the latch.
        if preds < 2 || self.rpo[to] <= self.rpo[from] {
            return target;
        }
        let e = self.s.m.new_block();
        self.s.m.terminate(e, Term::Br(target));
        self.edges.insert((from, to), e);
        e
    }

    /// Backward path-sensitive reachability analysis over SSA phis: returns the set of
    /// `(phi_value, pred_index)` incoming edges that can actually carry a value to a live read.
    ///
    /// Tracks a bounded conjunction of forward per-lane branch conditions
    /// ([`MAX_PATH_CONDS`]) to prune contradictory paths, resets branch context across
    /// back-edges/loop-exits/wave-wide branches, and honors per-shader `unread` overrides.
    fn collect_live_phi_edges(&self) -> LiveEdgeSet {
        let prog = self.x.p;
        let structured = self.x.st;
        let mut stack: Vec<(Value, Vec<(Bool, bool)>)> = self
            .read_phis
            .iter()
            .copied()
            .map(|val_id| (val_id, Vec::new()))
            .collect();
        let mut reachable = LiveEdgeSet::new();
        let mut seen_states = PathSetCache::default();

        while let Some((phi_val, path_conds)) = stack.pop() {
            let Some(&(blk_idx, phi_idx)) = self.phi_at.get(&phi_val) else {
                continue;
            };
            if !seen_states.first(phi_val, &path_conds) {
                continue;
            }
            let blk = &prog.blocks[blk_idx];
            let phi_node = &blk.phis[phi_idx];
            let join_off = blk.offset;
            let phi_reg = phi_node.reg;

            for (edge_idx, &pred_blk) in blk.preds.iter().enumerate() {
                if self.tail[pred_blk].is_none() {
                    continue;
                }
                let pred_off = prog.blocks[pred_blk].offset;
                let suppressed = self.hash_rules.unread.iter().any(|rule| {
                    rule.join == join_off && rule.from == pred_off && rule.regs.contains(&phi_reg)
                });
                if suppressed {
                    continue;
                }

                let mut next_conds = Vec::new();
                let is_forced_escape = self
                    .ways
                    .get(pred_blk)
                    .copied()
                    .flatten()
                    .is_some_and(|way| way.to == blk_idx);
                let pred_rpo = self.rpo[pred_blk];

                if let LaneExit::Branch {
                    when,
                    taken,
                    not_taken,
                } = structured.exits[pred_blk]
                {
                    let forward_lane_branch = taken != not_taken
                        && self.rpo[taken] > pred_rpo
                        && self.rpo[not_taken] > pred_rpo
                        && !structured.wide.contains(&pred_blk)
                        && !is_forced_escape;
                    if forward_lane_branch {
                        next_conds.clone_from(&path_conds);
                        next_conds.push((when, taken == blk_idx));
                        // Keep only the most recent clauses: older context is the cheapest
                        // to forget and the memo table is sized for this bound.
                        if let Some(excess) = next_conds.len().checked_sub(MAX_PATH_CONDS) {
                            next_conds.drain(..excess);
                        }
                        if !structured.bools.meet(&next_conds) {
                            continue;
                        }
                    } else if pred_rpo < self.rpo[blk_idx] {
                        next_conds.clone_from(&path_conds);
                    }
                } else if pred_rpo < self.rpo[blk_idx] {
                    next_conds.clone_from(&path_conds);
                }

                reachable.insert((phi_val, edge_idx));
                let incoming_val = phi_node.args[edge_idx];
                if self.phi_at.contains_key(&incoming_val) {
                    stack.push((incoming_val, next_conds));
                }
            }
        }
        reachable
    }

    /// Populates all deferred mask, scalar-made, data, free, and loop-counter SSA phis to fixpoint.
    /// Re-checks previously zeroed dead phi edges if filling triggers new reads (e.g. mask ballots).
    fn fill_phis(&mut self) -> Result<(), Stop> {
        let mut ledger = PhiFillLedger::default();
        loop {
            self.drain_deferred_phis(&mut ledger)?;
            if !self.deferred_phis_pending() {
                break;
            }
        }
        if ledger
            .reads_when_first_drained
            .is_some_and(|prev| prev != self.read_phis.len())
        {
            let live_set = self.collect_live_phi_edges();
            if let Some(&(phi_val, _, reason)) = ledger
                .zeroed
                .iter()
                .find(|(phi_val, edge_idx, _)| live_set.contains(&(*phi_val, *edge_idx)))
            {
                return Err(Stop::Retry(phi_val, reason));
            }
        }
        let counters = std::mem::take(&mut self.counters);
        for (_, (phi_v, edges)) in counters {
            self.s.m.set_phi(phi_v, edges);
        }
        Ok(())
    }

    /// Whether any of the four deferred phi queues still holds work.
    fn deferred_phis_pending(&self) -> bool {
        [
            self.pending_masks.len(),
            self.made_phis.len(),
            self.data_phis.len(),
            self.free_phis.len(),
        ]
        .iter()
        .any(|&queued| queued != 0)
    }

    /// Runs one pass of deferred phi resolution across mask, made, data, and free phis.
    fn drain_deferred_phis(&mut self, ledger: &mut PhiFillLedger) -> Result<(), Stop> {
        let prog = self.x.p;
        let structured = self.x.st;

        // 1. Resolve lane-mask phis first since they may materialize further data/mask phis.
        while let Some((phi_v, blk_idx, phi_idx)) = self.pending_masks.pop() {
            let phi_node = &prog.blocks[blk_idx].phis[phi_idx];
            let blk_off = prog.blocks[blk_idx].offset;
            let mask_args = structured
                .phi_masks
                .get(&phi_node.value)
                .ok_or_else(|| unsupported(blk_off, "a lane-mask join of an untracked mask"))?;
            let is_exec_phi = matches!(phi_node.reg, Reg::S(r) if r == EXEC || r == EXEC + 1);
            let mut incoming = Vec::new();
            for (edge_idx, &pred_blk) in prog.blocks[blk_idx].preds.iter().enumerate() {
                let Some(pred_tail) = self.tail[pred_blk] else {
                    continue;
                };
                let emit_blk = self
                    .edges
                    .get(&(pred_blk, blk_idx))
                    .copied()
                    .unwrap_or(pred_tail);
                let mut bit_val = self
                    .boolean(mask_args[edge_idx], emit_blk)
                    .map_err(|msg| unsupported(blk_off, msg))?;
                // Strip inactive lanes exiting a stripped-branch region from propagated EXEC phis.
                if is_exec_phi {
                    if let Some(site_idx) = self.inner[pred_blk] {
                        if !self.left[site_idx].region[blk_idx] {
                            if let Some(g_info) = self
                                .gone(pred_blk)
                                .map_err(|msg| unsupported(blk_off, msg))?
                            {
                                bit_val =
                                    self.s.m.bin(emit_blk, Bin::And, bit_val, g_info.lane_kept);
                            }
                        }
                    }
                }
                incoming.push((bit_val, emit_blk));
            }
            self.s.m.set_phi(phi_v, incoming);
        }

        // 2. Resolve scalar-made vector companion phis.
        let made_batch = std::mem::take(&mut self.made_phis);
        for (phi_v, blk_idx, phi_idx) in made_batch {
            let phi_node = &prog.blocks[blk_idx].phis[phi_idx];
            let blk_off = prog.blocks[blk_idx].offset;
            let mut incoming = Vec::new();
            for (edge_idx, &pred_blk) in prog.blocks[blk_idx].preds.iter().enumerate() {
                let Some(pred_tail) = self.tail[pred_blk] else {
                    continue;
                };
                let emit_blk = self
                    .edges
                    .get(&(pred_blk, blk_idx))
                    .copied()
                    .unwrap_or(pred_tail);
                let val_v = self
                    .made
                    .get(&phi_node.args[edge_idx])
                    .copied()
                    .ok_or_else(|| {
                        unsupported(blk_off, "a join of values made of scalars without a number")
                    })?;
                incoming.push((val_v, emit_blk));
            }
            self.s.m.set_phi(phi_v, incoming);
        }

        // 3. Resolve regular i32 and SCC i1 data phis using path-sensitive liveness.
        let live_set = self.collect_live_phi_edges();
        ledger
            .reads_when_first_drained
            .get_or_insert(self.read_phis.len());
        let data_batch = std::mem::take(&mut self.data_phis);
        for (phi_v, blk_idx, phi_idx) in data_batch {
            let phi_node = &prog.blocks[blk_idx].phis[phi_idx];
            let is_scc = phi_node.reg == Reg::Scc;
            let has_numeric_arg = !is_scc
                && !structured.masks.contains_key(&phi_node.value)
                && !structured.highs.contains_key(&phi_node.value)
                && phi_node
                    .args
                    .iter()
                    .any(|arg_id| matches!(self.vals.get(arg_id), Some(Val::I32(_))));
            let mut incoming = Vec::new();
            for (edge_idx, &pred_blk) in prog.blocks[blk_idx].preds.iter().enumerate() {
                let Some(pred_tail) = self.tail[pred_blk] else {
                    continue;
                };
                let emit_blk = self
                    .edges
                    .get(&(pred_blk, blk_idx))
                    .copied()
                    .unwrap_or(pred_tail);
                let arg_id = phi_node.args[edge_idx];
                let edge_live = live_set.contains(&(phi_node.value, edge_idx));
                if edge_live && !self.vals.contains_key(&arg_id) {
                    let _ = self.lazy_barycentric(arg_id);
                    if !self.vals.contains_key(&arg_id) {
                        if let Some(&(param_idx, dw_idx)) = self.params.get(&arg_id) {
                            let loaded_user = self.user(param_idx, dw_idx);
                            self.vals.insert(arg_id, loaded_user);
                        }
                    }
                }
                let lowered_arg = self.vals.get(&arg_id).copied();
                let resolved_v = match (lowered_arg, is_scc) {
                    (Some(Val::I32(v)), false) | (Some(Val::Bit(v)), true) => v,
                    (Some(Val::Missing(_)) | None, false)
                        if has_numeric_arg && self.dead(arg_id, &mut Vec::new()) =>
                    {
                        self.s.m.i32(0)
                    }
                    // Console lane mask merged into a numeric phi: materialize its ballot dword.
                    (Some(Val::Missing(_)) | None, false)
                        if edge_live
                            && self.mask_data == MaskData::Console
                            && (structured.masks.contains_key(&arg_id)
                                || structured.highs.contains_key(&arg_id)) =>
                    {
                        match self.mask_dword(arg_id) {
                            Ok(ballot_dw) => ballot_dw,
                            Err(why) => return Err(Stop::Retry(phi_node.value, why)),
                        }
                    }
                    // Mask-test SCC merged with a scalar predicate: requires a wave-wide branch.
                    (Some(Val::Missing(_)) | None, true)
                        if edge_live
                            && self.mask_data == MaskData::Console
                            && structured.scc_some.contains_key(&arg_id) =>
                    {
                        let divergent_branch = !structured.wide.contains(&pred_blk)
                            && matches!(
                                structured.exits[pred_blk],
                                LaneExit::Branch { when, .. }
                                    if !structured
                                        .bools
                                        .support(when)
                                        .iter()
                                        .all(|atom| matches!(atom, Atom::Uniform(_)))
                            );
                        if divergent_branch {
                            for &sibling in &prog.blocks[blk_idx].preds {
                                if sibling != pred_blk {
                                    need(sibling);
                                }
                            }
                            return Err(Stop::Retry(phi_node.value, LANE_MASK));
                        }
                        match self.scc_some(arg_id) {
                            Ok(any_bit) => any_bit,
                            Err(why) => return Err(Stop::Retry(phi_node.value, why)),
                        }
                    }
                    _ if edge_live => {
                        return Err(Stop::Retry(
                            phi_node.value,
                            unjoinable_reason(lowered_arg, is_scc),
                        ));
                    }
                    (unlowered, _) => {
                        // Dead edge: zero it now, but remember why in case a later round
                        // makes it live after all.
                        ledger.zeroed.push((
                            phi_node.value,
                            edge_idx,
                            unjoinable_reason(unlowered, is_scc),
                        ));
                        if is_scc {
                            self.s.m.bool(false)
                        } else {
                            self.s.m.i32(0)
                        }
                    }
                };
                incoming.push((resolved_v, emit_blk));
            }
            self.s.m.set_phi(phi_v, incoming);
        }

        // 4. Resolve broadcast-free scalar-derived companion phis.
        let free_batch = std::mem::take(&mut self.free_phis);
        for (phi_v, blk_idx, phi_idx) in free_batch {
            let phi_node = &prog.blocks[blk_idx].phis[phi_idx];
            let blk_off = prog.blocks[blk_idx].offset;
            let mut incoming = Vec::new();
            for (edge_idx, &pred_blk) in prog.blocks[blk_idx].preds.iter().enumerate() {
                let Some(pred_tail) = self.tail[pred_blk] else {
                    continue;
                };
                let emit_blk = self
                    .edges
                    .get(&(pred_blk, blk_idx))
                    .copied()
                    .unwrap_or(pred_tail);
                let free_v = self
                    .free
                    .get(&phi_node.args[edge_idx])
                    .copied()
                    .ok_or_else(|| {
                        unsupported(
                            blk_off,
                            "a join of values made of scalars that did not lower",
                        )
                    })?;
                incoming.push((free_v, emit_blk));
            }
            self.s.m.set_phi(phi_v, incoming);
        }
        Ok(())
    }
}

/// The DXIL interpolation mode of a kind of barycentrics (none for the
/// pull model).
fn interp_mode(kind: Barycentric) -> Option<u8> {
    Some(match kind {
        Barycentric::PerspectiveCenter => 2,
        Barycentric::PerspectiveCentroid => 3,
        Barycentric::PerspectiveSample => 6,
        Barycentric::LinearCenter => 4,
        Barycentric::LinearCentroid => 5,
        Barycentric::LinearSample => 7,
        Barycentric::PerspectivePullModel => return None,
    })
}

/// Classification of how an instruction consumes a set of registers originating from an `image_load`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TexelConsumer {
    /// Copies, selects, bitwise ops, or lane shuffles that preserve raw bit semantics without
    /// constraining whether the bits represent floats or integers.
    Passthrough,
    /// Strictly integer ALU, comparison, conversion, shift/bitfield, or address/index operand.
    IntOnly,
    /// Float arithmetic, float modifiers, memory data payload, or unrecognized consumer.
    FloatOrUnknown,
}

fn op_covers_reg(op: Operand, target: Reg) -> bool {
    match (op, target) {
        (Operand::Vector { reg, dwords }, Reg::V(idx)) => {
            idx >= reg && idx < reg.saturating_add(dwords)
        }
        (Operand::Scalar { code, dwords }, Reg::S(idx)) => {
            idx >= code && idx < code.saturating_add(dwords)
        }
        _ => false,
    }
}

fn all_in_operand(op: Operand, regs: &[Reg]) -> bool {
    regs.iter().all(|&r| op_covers_reg(op, r))
}

fn any_in_operand(op: Operand, regs: &[Reg]) -> bool {
    regs.iter().any(|&r| op_covers_reg(op, r))
}

/// Classifies how `inst` consumes the register subset `regs` for integer texture-load inference.
fn classify_texel_use(inst: &Inst, regs: &[Reg]) -> TexelConsumer {
    const VALU_PASSTHROUGH: &[&str] = &[
        "v_mov_b32",
        "v_cndmask_b32",
        "v_readfirstlane_b32",
        "v_and_b32",
        "v_or_b32",
        "v_xor_b32",
        "v_not_b32",
        "v_or3_b32",
        "v_xor3_b32",
        "v_and_or_b32",
        "v_bfi_b32",
    ];
    const SOP_PASSTHROUGH: &[&str] = &[
        "s_mov_b32",
        "s_cmov_b32",
        "s_cselect_b32",
        "s_and_b32",
        "s_andn2_b32",
        "s_or_b32",
        "s_orn2_b32",
        "s_xor_b32",
        "s_xnor_b32",
        "s_nand_b32",
        "s_nor_b32",
        "s_not_b32",
    ];
    const VALU_INT_EXACT: &[&str] = &[
        "v_lshlrev_b32",
        "v_lshlrev_b16",
        "v_lshlrev_b64",
        "v_lshrrev_b32",
        "v_lshrrev_b16",
        "v_lshrrev_b64",
        "v_lshl_or_b32",
        "v_bfm_b32",
        "v_bfrev_b32",
        "v_ffbl_b32",
        "v_bcnt_u32_b32",
        "v_alignbit_b32",
        "v_alignbyte_b32",
        "v_perm_b32",
    ];
    const SOP_INT_EXACT: &[&str] = &[
        "s_lshl_b32",
        "s_lshr_b32",
        "s_lshl_b64",
        "s_lshr_b64",
        "s_bitcmp0_b32",
        "s_bitcmp1_b32",
        "s_bitset0_b32",
        "s_bitset1_b32",
        "s_ff0_i32_b32",
        "s_ff1_i32_b32",
        "s_bcnt0_i32_b32",
        "s_bcnt1_i32_b32",
        "s_flbit_i32_b32",
    ];
    const VALU_INT_TAILS: &[&str] = &[
        "_u8", "_u16", "_u24", "_u32", "_u64", "_ubyte0", "_ubyte1", "_i8", "_i16", "_i24", "_i32",
        "_i64", "_ubyte2", "_ubyte3",
    ];
    const SOP_INT_TAILS: &[&str] = &["_u32", "_i32", "_u64", "_i64"];

    let op_name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            // Source modifiers and output clamps or multipliers treat the bits as a float.
            let float_modifiers =
                v.clamp || v.omod != 0 || v.abs != 0 || v.neg != 0 || v.neg_hi != 0;
            if float_modifiers {
                return TexelConsumer::FloatOrUnknown;
            }
            if matches!(
                op_name,
                "v_permlane16_b32" | "v_permlanex16_b32" | "v_readlane_b32"
            ) {
                let in_src0 = v.src.first().is_some_and(|&op| any_in_operand(op, regs));
                let all_src0 = v.src.first().is_some_and(|&op| all_in_operand(op, regs));
                let in_lane_sel = v.src.iter().skip(1).any(|&op| any_in_operand(op, regs));
                let all_lane_sel = v.src.iter().skip(1).any(|&op| all_in_operand(op, regs));
                if all_src0 && !in_lane_sel {
                    return TexelConsumer::Passthrough;
                }
                if all_lane_sel && !in_src0 {
                    return TexelConsumer::IntOnly;
                }
                return TexelConsumer::FloatOrUnknown;
            }
            by_name_tables(op_name, VALU_PASSTHROUGH, VALU_INT_EXACT, VALU_INT_TAILS)
        }
        Fields::Sop { .. } => {
            by_name_tables(op_name, SOP_PASSTHROUGH, SOP_INT_EXACT, SOP_INT_TAILS)
        }
        Fields::Ds { data, addr, .. } => {
            let in_addr = addr.is_some_and(|op| any_in_operand(op, regs));
            let in_data = data.iter().any(|&op| any_in_operand(op, regs));
            if matches!(op_name, "ds_swizzle_b32" | "ds_bpermute_b32")
                && !in_addr
                && regs
                    .iter()
                    .all(|&r| data.iter().any(|&d| op_covers_reg(d, r)))
            {
                return TexelConsumer::Passthrough;
            }
            if !in_data && addr.is_some_and(|op| all_in_operand(op, regs)) {
                return TexelConsumer::IntOnly;
            }
            TexelConsumer::FloatOrUnknown
        }
        Fields::Image {
            addr,
            data,
            rsrc,
            sampler,
            ..
        } => {
            let coord_int_op = matches!(op_name, "image_load" | "image_load_mip" | "image_store")
                || op_name.starts_with("image_atomic_");
            let only_in_addr = regs.iter().all(|&r| {
                addr.iter().any(|&a| op_covers_reg(a, r))
                    && !op_covers_reg(*data, r)
                    && !op_covers_reg(*rsrc, r)
                    && !sampler.is_some_and(|s| op_covers_reg(s, r))
            });
            if coord_int_op && only_in_addr {
                TexelConsumer::IntOnly
            } else {
                TexelConsumer::FloatOrUnknown
            }
        }
        Fields::Buffer {
            addr,
            soffset,
            data,
            rsrc,
            ..
        } => {
            let only_offset = regs.iter().all(|&r| {
                (op_covers_reg(*addr, r) || op_covers_reg(*soffset, r))
                    && !data.is_some_and(|d| op_covers_reg(d, r))
                    && !op_covers_reg(*rsrc, r)
            });
            if only_offset {
                TexelConsumer::IntOnly
            } else {
                TexelConsumer::FloatOrUnknown
            }
        }
        Fields::Smem {
            soffset,
            base,
            data,
            ..
        } => {
            let only_soff = regs.iter().all(|&r| {
                op_covers_reg(*soffset, r)
                    && !op_covers_reg(*base, r)
                    && !data.is_some_and(|d| op_covers_reg(d, r))
            });
            if only_soff {
                TexelConsumer::IntOnly
            } else {
                TexelConsumer::FloatOrUnknown
            }
        }
        Fields::Flat {
            addr, saddr, data, ..
        } => {
            let only_addr = regs.iter().all(|&r| {
                (addr.is_some_and(|a| op_covers_reg(a, r))
                    || saddr.is_some_and(|s| op_covers_reg(s, r)))
                    && !data.is_some_and(|d| op_covers_reg(d, r))
            });
            if only_addr {
                TexelConsumer::IntOnly
            } else {
                TexelConsumer::FloatOrUnknown
            }
        }
        _ => TexelConsumer::FloatOrUnknown,
    }
}

/// Classifies an instruction by name alone: one that passes bits through, one that reads them
/// as integers (by exact name or by an integer type suffix), else possibly a float reader.
fn by_name_tables(
    name: &str,
    passthrough: &[&str],
    integer_names: &[&str],
    integer_tails: &[&str],
) -> TexelConsumer {
    if passthrough.contains(&name) {
        return TexelConsumer::Passthrough;
    }
    let integer =
        integer_names.contains(&name) || integer_tails.iter().any(|tail| name.ends_with(tail));
    if integer {
        TexelConsumer::IntOnly
    } else {
        TexelConsumer::FloatOrUnknown
    }
}

#[cfg(test)]
mod lowering_probe_tests {
    //! Small hand-assembled GFX10 programs run through the whole lowering. The emitted DXIL is
    //! inspected with a minimal reader of LLVM's bitstream that understands only unabbreviated
    //! records, which is all the module writer produces.

    use crate::native::{
        ComputeIo, HwStage, MeshIo, NativeProgram, ResourceType, RootParam, RootType, StageIo,
        UsedResource,
    };
    use crate::{io, ir, resource, structure};

    /// Inline constant operand 0 in a scalar or vector source field.
    const ZERO: u8 = 0x80;
    /// Source-field offset of VGPR 0 in vector instructions.
    const VGPR: u16 = 256;

    /// A GFX10 program assembled word by word. Each method appends one instruction in its
    /// hardware encoding (field positions from the RDNA ISA manual).
    #[derive(Default)]
    struct Gfx10 {
        words: Vec<u32>,
    }

    impl Gfx10 {
        fn word(&mut self, w: u32) -> &mut Self {
            self.words.push(w);
            self
        }

        /// SOP1 `s_mov_b32 s[dst], src`.
        fn s_mov(&mut self, dst: u8, src: u8) -> &mut Self {
            const SOP1: u32 = 0x17D << 23;
            const MOV_OPCODE: u32 = 0x03; // s_mov_b32
            self.word(SOP1 | u32::from(dst) << 16 | MOV_OPCODE << 8 | u32::from(src))
        }

        /// SOP2 `op s[dst], s[src0], s[src1]`.
        fn sop2(&mut self, op: u8, dst: u8, src0: u8, src1: u8) -> &mut Self {
            const SOP2: u32 = 0b10 << 30;
            self.word(
                SOP2 | u32::from(op) << 23
                    | u32::from(dst) << 16
                    | u32::from(src1) << 8
                    | u32::from(src0),
            )
        }

        /// SOPC `s_cmp_eq_u32 src0, src1`.
        fn s_cmp_eq(&mut self, src0: u8, src1: u8) -> &mut Self {
            const SOPC: u32 = 0x17E << 23;
            const CMP_EQ_OPCODE: u32 = 0x06; // s_cmp_eq_u32
            self.word(SOPC | CMP_EQ_OPCODE << 16 | u32::from(src1) << 8 | u32::from(src0))
        }

        /// SOPP `s_cbranch_scc0` over `skip` words.
        fn s_cbranch_scc0(&mut self, skip: i16) -> &mut Self {
            const SOPP: u32 = 0x17F << 23;
            const S_CBRANCH_SCC0: u32 = 0x04;
            self.word(SOPP | S_CBRANCH_SCC0 << 16 | u32::from(skip as u16))
        }

        /// SOPP `s_endpgm`.
        fn s_endpgm(&mut self) -> &mut Self {
            const SOPP: u32 = 0x17F << 23;
            self.word(SOPP | 0x01 << 16)
        }

        /// SMEM load `op` into `s[dst..]` from the address in `s[base..base+1]`, no offset.
        fn s_load(&mut self, op: u32, dst: u8, base: u8) -> &mut Self {
            const SMEM: u32 = 0x3D << 26;
            const SOFFSET_NULL: u32 = 125 << 25;
            self.word(SMEM | op << 18 | u32::from(dst) << 6 | u32::from(base) >> 1)
                .word(SOFFSET_NULL)
        }

        /// VOP1 `op v[dst], src0`.
        fn vop1(&mut self, op: u16, dst: u8, src0: u16) -> &mut Self {
            const VOP1: u32 = 0x3F << 25;
            self.word(VOP1 | u32::from(dst) << 17 | u32::from(op) << 9 | u32::from(src0 & 0x1FF))
        }

        /// VOP2 `op v[dst], src0, v[src1]`.
        fn vop2(&mut self, op: u8, dst: u8, src1: u8, src0: u16) -> &mut Self {
            self.word(
                u32::from(op) << 25
                    | u32::from(dst) << 17
                    | u32::from(src1) << 9
                    | u32::from(src0 & 0x1FF),
            )
        }

        /// VOP3 `op v[dst], src0, src1, src2`.
        fn vop3(&mut self, op: u16, dst: u8, src0: u16, src1: u16, src2: u16) -> &mut Self {
            const VOP3: u32 = 0x35 << 26;
            let field = |s: u16| u32::from(s & 0x1FF);
            self.word(VOP3 | u32::from(op & 0x3FF) << 16 | u32::from(dst))
                .word(field(src2) << 18 | field(src1) << 9 | field(src0))
        }

        /// MIMG 2D `image_load` (`op` 0) or `image_load_mip` (`op` 1) of the `dmask` channels
        /// into `v[vdata..]` at `v[vaddr..]`, descriptor in `s[srsrc..]`.
        fn image_load_2d(
            &mut self,
            op: u32,
            vdata: u8,
            vaddr: u8,
            srsrc: u8,
            dmask: u8,
        ) -> &mut Self {
            const MIMG: u32 = 0x3C << 26;
            const DIM_2D: u32 = 1 << 3;
            self.word(MIMG | op << 18 | u32::from(dmask & 0xF) << 8 | DIM_2D)
                .word(
                    (u32::from(srsrc) >> 2 & 0x1F) << 16 | u32::from(vdata) << 8 | u32::from(vaddr),
                )
        }

        /// MUBUF `buffer_store_dword v[vdata]` through `s[srsrc..]` at immediate `offset`.
        fn buffer_store_dword(&mut self, vdata: u8, srsrc: u8, offset: u16) -> &mut Self {
            const MUBUF: u32 = 0x38 << 26;
            const BUFFER_STORE_DWORD: u32 = 0x1C;
            const SOFFSET_ZERO: u32 = 0x80 << 24;
            self.word(MUBUF | BUFFER_STORE_DWORD << 18 | u32::from(offset & 0xFFF))
                .word(SOFFSET_ZERO | (u32::from(srsrc) >> 2 & 0x1F) << 16 | u32::from(vdata) << 8)
        }

        /// VOPC `op src0, v[vsrc1]`.
        fn vopc(&mut self, op: u8, src0: u16, vsrc1: u8) -> &mut Self {
            const VOPC: u32 = 0x3E << 25;
            self.word(VOPC | u32::from(op) << 17 | u32::from(vsrc1) << 9 | u32::from(src0 & 0x1FF))
        }

        /// DS `ds_write_b32 v[addr], v[data0]` with immediate byte `offset0`.
        fn ds_write_b32(&mut self, addr: u8, data0: u8, offset0: u8) -> &mut Self {
            const DS: u32 = 0x36 << 26;
            const DS_WRITE_B32: u32 = 0x0D;
            self.word(DS | DS_WRITE_B32 << 18 | u32::from(offset0))
                .word(u32::from(data0) << 8 | u32::from(addr))
        }

        /// SMEM `s_buffer_load_dword s[dst], s[base..base+3], offset=0`.
        fn s_buffer_load_dword(&mut self, dst: u8, base: u8) -> &mut Self {
            const SMEM: u32 = 0x3D << 26;
            const S_BUFFER_LOAD_DWORD: u32 = 0x08;
            const SOFFSET_NULL: u32 = 125 << 25;
            self.word(SMEM | S_BUFFER_LOAD_DWORD << 18 | u32::from(dst) << 6 | u32::from(base) >> 1)
                .word(SOFFSET_NULL)
        }

        fn bytes(&self) -> Vec<u8> {
            self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
        }
    }

    /// Root layout of the test compute shaders: four root constants, then a UAV table read
    /// through user data 4 and an SRV table read through user data 6.
    fn two_table_layout() -> (Vec<RootParam>, Vec<UsedResource>) {
        let param = |root, sgprs, user_data, slot| RootParam {
            root,
            table_offset_dwords: 0,
            sgprs,
            base_register: 0,
            user_data,
            slot,
        };
        let layout = vec![
            param(RootType::Constants, 4, 0, 0),
            param(RootType::Table, 1, 4, 1),
            param(RootType::Table, 1, 6, 2),
        ];
        let used = |kind, dwords, user_data, slot| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords,
            user_data,
            slot,
        };
        (
            layout,
            vec![
                used(ResourceType::Uav, 4, 4, 1),
                used(ResourceType::Srv, 8, 6, 2),
            ],
        )
    }

    /// A single-thread compute program over [`two_table_layout`], with the SRV descriptor
    /// `srv_dwords` long.
    fn table_compute(srv_dwords: u8, code: &Gfx10) -> NativeProgram {
        let (layout, mut used) = two_table_layout();
        used[1].dwords = srv_dwords;
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout,
            used,
            io: StageIo::Cs(ComputeIo {
                rsrc2: 7 << 1,
                threads: [1, 1, 1],
            }),
            code: code.bytes(),
        }
    }

    /// Runs the whole pipeline (IR, structure, resources, IO, lowering) and returns the DXIL.
    fn lower_native(native: &NativeProgram, outputs: Vec<super::SigElement>) -> Vec<u8> {
        let prog = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&prog).expect("structure");
        let res = resource::track(&prog, &native.layout, native.stage, Some(&st))
            .expect("resource tracking");
        let raised_io = io::raise(&prog, native).expect("io::raise");
        let parts = super::Parts {
            native,
            p: &prog,
            st: &st,
            io: &raised_io,
            res: &res,
            inputs: Vec::new(),
            outputs,
            prims: Vec::new(),
            mesh_stride: 0,
        };
        super::lower(&parts).expect("lower").dxil
    }

    /// The image-load probe: loads the UAV descriptor into s[8..12] and the SRV descriptor
    /// into s[16..24], copies v0..v3 up by one, runs `load`, then `body`, and stores v0 to the
    /// UAV. The image result lands in v5.
    fn image_load_probe(load: impl FnOnce(&mut Gfx10), body: impl FnOnce(&mut Gfx10)) -> Vec<u8> {
        let mut code = Gfx10::default();
        code.s_mov(5, ZERO)
            .s_mov(7, ZERO)
            .s_load(0x02, 8, 4)
            .s_load(0x03, 16, 6);
        for reg in 0..4u8 {
            code.vop1(0x001, reg + 1, u16::from(reg));
        }
        load(&mut code);
        body(&mut code);
        code.buffer_store_dword(0, 8, 0).s_endpgm();
        lower_native(&table_compute(8, &code), Vec::new())
    }

    /// [`image_load_probe`] with a 2D `image_load` of channel x into v5 at v1.
    fn plain_image_load(body: impl FnOnce(&mut Gfx10)) -> Vec<u8> {
        image_load_probe(
            |c| {
                c.image_load_2d(0, 5, 1, 16, 1);
            },
            body,
        )
    }

    /// One unabbreviated record and the block it sits in.
    struct BitcodeRecord {
        block: Option<u64>,
        code: u64,
        ops: Vec<u64>,
    }

    /// A cursor over an LLVM bitstream, least significant bit first.
    struct Bits<'a> {
        data: &'a [u8],
        at: usize,
    }

    impl Bits<'_> {
        fn left(&self) -> usize {
            (self.data.len() * 8).saturating_sub(self.at)
        }

        /// A fixed-width field, taken a byte's worth at a time.
        fn fixed(&mut self, width: usize) -> u64 {
            let mut value = 0u64;
            let mut got = 0usize;
            while got < width {
                let in_byte = self.at % 8;
                let take = (8 - in_byte).min(width - got);
                let chunk = (self.data[self.at / 8] >> in_byte) & ((1u16 << take) - 1) as u8;
                value |= u64::from(chunk) << got;
                got += take;
                self.at += take;
            }
            value
        }

        /// A variable-width field: `width - 1` payload bits per chunk, top bit set while more
        /// chunks follow.
        fn vbr(&mut self, chunk_bits: usize) -> u64 {
            let payload = chunk_bits - 1;
            let mut value = 0u64;
            for chunk_index in 0.. {
                let chunk = self.fixed(chunk_bits);
                value |= (chunk & ((1 << payload) - 1)) << (chunk_index * payload);
                if chunk >> payload == 0 {
                    break;
                }
            }
            value
        }

        fn skip_to_word(&mut self) {
            self.at = self.at.next_multiple_of(32);
        }
    }

    /// Reads the bitstream after the bitcode magic of `dxil` into a flat list of records,
    /// stopping where the outermost block ends or at the first abbreviation.
    fn bitcode_records(dxil: &[u8]) -> Vec<BitcodeRecord> {
        const MAGIC: &[u8; 4] = b"BC\xc0\xde";
        let body = dxil
            .windows(MAGIC.len())
            .position(|w| w == MAGIC)
            .map(|at| at + MAGIC.len());
        let mut bits = Bits {
            data: &dxil[body.expect("no bitcode in the DXIL part")..],
            at: 0,
        };
        let mut records: Vec<BitcodeRecord> = Vec::new();
        // Open blocks, innermost last: (block id, abbreviation id width).
        let mut open: Vec<(u64, usize)> = Vec::new();
        while bits.left() >= 2 {
            const END_BLOCK: u64 = 0;
            const ENTER_SUBBLOCK: u64 = 1;
            const UNABBREV_RECORD: u64 = 3;
            match bits.fixed(open.last().map_or(2, |&(_, w)| w)) {
                END_BLOCK => {
                    bits.skip_to_word();
                    if open.pop().is_none() {
                        break;
                    }
                }
                ENTER_SUBBLOCK => {
                    let id = bits.vbr(8);
                    let width = bits.vbr(4) as usize;
                    bits.skip_to_word();
                    bits.fixed(32);
                    open.push((id, width));
                }
                UNABBREV_RECORD => {
                    let code = bits.vbr(6);
                    let count = bits.vbr(6) as usize;
                    let ops = (0..count).map(|_| bits.vbr(6)).collect();
                    records.push(BitcodeRecord {
                        block: open.last().map(|&(id, _)| id),
                        code,
                        ops,
                    });
                }
                _ => break,
            }
        }
        records
    }

    /// LLVM block ids the checks below read.
    const MODULE_BLOCK: u64 = 8;
    const CONSTANTS_BLOCK: u64 = 11;
    const FUNCTION_BLOCK: u64 = 12;
    const VALUE_SYMTAB_BLOCK: u64 = 14;
    const TYPE_BLOCK: u64 = 17;

    fn chars(ops: &[u64]) -> String {
        ops.iter().map(|&c| c as u8 as char).collect()
    }

    /// Value names from the symbol table and named struct types.
    fn names(dxil: &[u8]) -> Vec<String> {
        bitcode_records(dxil)
            .into_iter()
            .filter_map(|r| match (r.block, r.code) {
                (Some(VALUE_SYMTAB_BLOCK), 1) if r.ops.len() > 1 => Some(chars(&r.ops[1..])),
                (Some(TYPE_BLOCK), 19) if !r.ops.is_empty() => Some(chars(&r.ops)),
                _ => None,
            })
            .collect()
    }

    fn has(names: &[String], wanted: &str) -> bool {
        names.iter().any(|n| n == wanted)
    }

    /// Integer `and` instructions (binary-op records with opcode 10).
    fn and_count(dxil: &[u8]) -> usize {
        bitcode_records(dxil)
            .iter()
            .filter(|r| r.block == Some(FUNCTION_BLOCK) && r.code == 2 && r.ops.get(2) == Some(&10))
            .count()
    }

    /// Calls whose callee type is that of `dx.op.rawBufferLoad.f32`.
    fn raw_load_calls(dxil: &[u8]) -> usize {
        let records = bitcode_records(dxil);
        let in_block = |block: u64, code: u64| {
            records
                .iter()
                .filter(move |r| r.block == Some(block) && r.code == code)
        };
        let globals = in_block(MODULE_BLOCK, 7).count() as u64;
        let function_types: Vec<u64> = in_block(MODULE_BLOCK, 8)
            .filter_map(|r| r.ops.first().copied())
            .collect();
        let load_value = in_block(VALUE_SYMTAB_BLOCK, 1)
            .filter(|r| r.ops.len() > 1 && chars(&r.ops[1..]) == "dx.op.rawBufferLoad.f32")
            .map(|r| r.ops[0])
            .last()
            .expect("rawBufferLoad.f32 symbol");
        let load_type = function_types[(load_value - globals) as usize];
        in_block(FUNCTION_BLOCK, 34)
            .filter(|r| r.ops.len() == 10 && r.ops[2] == load_type)
            .count()
    }

    /// Whether the constants include the i8 literal `value`.
    fn has_i8_constant(dxil: &[u8], value: u64) -> bool {
        let mut next_type = 0u64;
        let mut i8_type = None;
        let mut current_type = None;
        bitcode_records(dxil)
            .iter()
            .any(|r| match (r.block, r.code) {
                // Entry counts and struct names do not define types.
                (Some(TYPE_BLOCK), 1 | 19) => false,
                (Some(TYPE_BLOCK), code) => {
                    if code == 7 && r.ops.first() == Some(&8) {
                        i8_type = Some(next_type);
                    }
                    next_type += 1;
                    false
                }
                (Some(CONSTANTS_BLOCK), 1) => {
                    current_type = r.ops.first().copied();
                    false
                }
                // Integer constants are stored sign-rotated: the value shifted up one bit.
                (Some(CONSTANTS_BLOCK), 4) => {
                    current_type == i8_type && r.ops.first() == Some(&(value << 1))
                }
                _ => false,
            })
    }

    /// Validates with `dxil.dll` when the Windows SDK provides one.
    fn validate_if_possible(dxil: &mut Vec<u8>, what: &str) {
        let validator = crate::emit::validator::Validator::default_path()
            .and_then(|path| crate::emit::validator::Validator::load(Some(&path)).ok());
        if let Some(mut validator) = validator {
            validator
                .validate(dxil)
                .unwrap_or_else(|e| panic!("{what}: {e:?}"));
        }
    }

    /// A pixel program that writes its lane number (`v_mbcnt_lo/hi` of all ones) as a float
    /// to render target 0, with either half of the count left out on request.
    fn lane_number_pixel(wave64: bool, low_half: bool, high_half: bool) -> Vec<u8> {
        const ALL_ONES: u16 = 193;
        const V_MBCNT_LO_U32_B32: u16 = 0x365;
        const V_MBCNT_HI_U32_B32: u16 = 0x366;
        const V_CVT_F32_U32: u16 = 0x006;
        let zero = u16::from(ZERO);
        let mut code = Gfx10::default();
        if low_half {
            code.vop3(V_MBCNT_LO_U32_B32, 4, ALL_ONES, zero, zero);
        }
        if high_half {
            let running = if low_half { VGPR + 4 } else { zero };
            code.vop3(V_MBCNT_HI_U32_B32, 4, ALL_ONES, running, zero);
        }
        // `exp mrt0 v4, v4, v4, v4 done vm`.
        code.vop1(V_CVT_F32_U32, 4, VGPR + 4)
            .word(0xF800_180F)
            .word(0x0404_0404)
            .s_endpgm();
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: code.bytes(),
        };
        let target0 = super::SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        lower_native(&native, vec![target0])
    }

    #[test]
    fn wave32_lane_number_is_masked_to_the_console_wave() {
        let low32 = lane_number_pixel(false, true, false);
        let low64 = lane_number_pixel(true, true, false);
        assert_ne!(low32, low64, "wave32 low half must mask lane to 0..31");
        assert!(
            and_count(&low32) >= 1,
            "wave32 low half must keep lane & 31 mask"
        );

        let high32 = and_count(&lane_number_pixel(false, false, true));
        let high64 = and_count(&lane_number_pixel(true, false, true));
        assert_eq!(
            high32,
            high64 + 1,
            "high half `and` count mismatch: wave32={high32}, wave64={high64}"
        );

        let both32 = lane_number_pixel(false, true, true);
        let both64 = lane_number_pixel(true, true, true);
        assert_ne!(
            both32, both64,
            "wave32 combined lo+hi must differ from wave64"
        );
        assert!(
            and_count(&both32) >= and_count(&both64),
            "wave32 combined lo+hi must preserve lane masking"
        );
    }

    /// Asserts which `textureLoad` overload the probe emitted.
    fn assert_texture_load(dxil: &[u8], integer: bool) {
        let found = names(dxil);
        let (wanted, unwanted) = if integer {
            ("dx.op.textureLoad.i32", "dx.op.textureLoad.f32")
        } else {
            ("dx.op.textureLoad.f32", "dx.op.textureLoad.i32")
        };
        assert!(has(&found, wanted), "{found:?}");
        assert!(!has(&found, unwanted), "{found:?}");
    }

    // VOP encodings the texel-consumer probes use.
    const V_CVT_F32_I32: u16 = 0x005;
    const V_CVT_F32_U32: u16 = 0x006;
    const V_MOV_B32: u16 = 0x001;
    const V_ADD_F32: u8 = 0x03;
    const V_LSHRREV_B32: u8 = 0x16;
    const V_AND_B32: u8 = 0x1b;
    const V_OR_B32: u8 = 0x1c;
    const V_CVT_PKRTZ_F16_F32: u8 = 0x2f;
    const V_ADD_NC_U32: u8 = 0x25;
    const LITERAL: u16 = 255;

    #[test]
    fn texel_converted_from_unsigned_loads_as_integer() {
        let dxil = plain_image_load(|c| {
            c.vop1(V_CVT_F32_U32, 0, VGPR + 5);
        });
        assert_texture_load(&dxil, true);
        assert!(has(&names(&dxil), "dx.types.ResRet.i32"));
    }

    #[test]
    fn texel_converted_from_signed_loads_as_integer() {
        assert_texture_load(
            &plain_image_load(|c| {
                c.vop1(V_CVT_F32_I32, 0, VGPR + 5);
            }),
            true,
        );
    }

    #[test]
    fn mip_texel_converted_from_unsigned_loads_as_integer() {
        let dxil = image_load_probe(
            |c| {
                c.image_load_2d(1, 5, 1, 16, 1);
            },
            |c| {
                c.vop1(V_CVT_F32_U32, 0, VGPR + 5);
            },
        );
        assert_texture_load(&dxil, true);
    }

    #[test]
    fn sparse_channel_texel_added_as_integer_loads_as_integer() {
        let dxil = image_load_probe(
            |c| {
                c.image_load_2d(0, 5, 1, 16, 0xA);
            },
            |c| {
                c.vop2(V_ADD_NC_U32, 0, 6, VGPR + 5);
            },
        );
        assert_texture_load(&dxil, true);
    }

    #[test]
    fn texel_masked_to_a_byte_loads_as_integer() {
        let dxil = plain_image_load(|c| {
            c.vop2(V_AND_B32, 6, 5, LITERAL)
                .word(0xff)
                .vop1(V_CVT_F32_U32, 0, VGPR + 6);
        });
        assert_texture_load(&dxil, true);
    }

    #[test]
    fn texel_or_reduced_across_lanes_loads_as_integer() {
        const V_PERMLANEX16_B32: u16 = 0x378;
        const V_READLANE_B32: u16 = 0x360;
        let zero = u16::from(ZERO);
        let dxil = plain_image_load(|c| {
            c.vop2(V_OR_B32, 6, 3, VGPR + 5)
                .vop3(V_PERMLANEX16_B32, 7, VGPR + 6, zero, zero)
                .vop2(V_OR_B32, 6, 6, VGPR + 7)
                .vop3(V_READLANE_B32, 2, VGPR + 6, zero, 0)
                .s_cmp_eq(2, ZERO)
                .vop1(V_CVT_F32_U32, 0, 2);
        });
        assert_texture_load(&dxil, true);
    }

    #[test]
    fn texel_joined_at_a_branch_loads_as_integer() {
        let dxil = plain_image_load(|c| {
            c.s_cmp_eq(0, ZERO)
                .s_cbranch_scc0(1)
                .vop1(V_MOV_B32, 5, VGPR + 3)
                .vop1(V_CVT_F32_U32, 0, VGPR + 5);
        });
        assert_texture_load(&dxil, true);
    }

    #[test]
    fn texel_added_as_float_loads_as_float() {
        assert_texture_load(
            &plain_image_load(|c| {
                c.vop2(V_ADD_F32, 0, 3, VGPR + 5);
            }),
            false,
        );
    }

    #[test]
    fn texel_with_sign_bit_cleared_then_added_loads_as_float() {
        let dxil = plain_image_load(|c| {
            c.vop2(V_AND_B32, 6, 5, LITERAL)
                .word(0x7fff_ffff)
                .vop2(V_ADD_F32, 0, 3, VGPR + 6);
        });
        assert_texture_load(&dxil, false);
    }

    #[test]
    fn texel_through_bfi_or_and_or_then_added_loads_as_float() {
        const V_BFI_B32: u16 = 0x14a;
        const V_AND_OR_B32: u16 = 0x371;
        let bfi = plain_image_load(|c| {
            c.vop3(V_BFI_B32, 6, LITERAL, VGPR + 5, VGPR + 3)
                .word(0x7fff_ffff)
                .vop2(V_ADD_F32, 0, 4, VGPR + 6);
        });
        assert_texture_load(&bfi, false);
        let and_or = plain_image_load(|c| {
            c.vop3(V_AND_OR_B32, 6, VGPR + 5, LITERAL, VGPR + 3)
                .word(0x7fff_ffff)
                .vop2(V_ADD_F32, 0, 4, VGPR + 6);
        });
        assert_texture_load(&and_or, false);
    }

    #[test]
    fn texel_shifted_and_added_as_float_loads_as_float() {
        let dxil = plain_image_load(|c| {
            c.vop2(V_LSHRREV_B32, 6, 5, u16::from(ZERO) + 16)
                .vop2(V_ADD_F32, 0, 6, VGPR + 5);
        });
        assert_texture_load(&dxil, false);
    }

    #[test]
    fn host_float_ops_round_to_half_and_extract_bits_validly() {
        const V_CVT_F16_F32: u16 = 0x00a;
        const V_BFE_U32: u16 = 0x148;
        const V_BFE_I32: u16 = 0x149;
        let previous = super::set_test_host_float_bits(Some(super::HOST_FLOAT_ALL));
        let mut dxil = plain_image_load(|c| {
            c.vop1(V_CVT_F16_F32, 6, VGPR + 5)
                .vop2(V_CVT_PKRTZ_F16_F32, 7, 3, VGPR + 5)
                .vop3(V_BFE_U32, 8, VGPR + 6, VGPR + 3, u16::from(ZERO) + 7)
                .vop3(V_BFE_I32, 9, VGPR + 7, VGPR + 3, u16::from(ZERO) + 9)
                .vop2(V_ADD_NC_U32, 0, 9, VGPR + 8);
        });
        super::set_test_host_float_bits(previous);
        let found = names(&dxil);
        assert!(
            has(&found, "dx.op.legacyF32ToF16"),
            "missing legacyF32ToF16: {found:?}"
        );
        assert!(
            has(&found, "dx.op.tertiary.i32"),
            "missing Ubfe/Ibfe: {found:?}"
        );
        validate_if_possible(
            &mut dxil,
            "DXIL validation must pass for fptrunc half + legacyF32ToF16 + Ubfe/Ibfe",
        );
    }

    /// Bit-field extracts and a four-dword scalar buffer load, lowered with host float
    /// capabilities `caps` (0 stands for a non-NVIDIA host).
    fn bfe_and_scalar_buffer_probe(caps: u32) -> Vec<u8> {
        const S_LOAD_DWORDX4: u32 = 0x02;
        const S_BUFFER_LOAD_DWORDX4: u32 = 0x0A;
        const S_BFE_U32: u8 = 0x27;
        const S_BFE_I32: u8 = 0x28;
        const V_BFE_U32: u16 = 0x148;
        const V_BFE_I32: u16 = 0x149;
        let mut code = Gfx10::default();
        code.s_mov(5, ZERO)
            .s_mov(7, ZERO)
            .s_load(S_LOAD_DWORDX4, 8, 4)
            .s_load(S_LOAD_DWORDX4, 16, 6);
        for reg in 0..4u8 {
            code.vop1(V_MOV_B32, reg + 1, u16::from(reg));
        }
        // Field (offset, width) literals follow each scalar BFE: (4, 8) and (3, 9).
        code.s_load(S_BUFFER_LOAD_DWORDX4, 20, 16)
            .sop2(S_BFE_U32, 24, 20, 255)
            .word(8 << 16 | 4)
            .sop2(S_BFE_I32, 25, 21, 255)
            .word(9 << 16 | 3)
            .vop3(V_BFE_U32, 6, VGPR + 1, VGPR + 2, u16::from(ZERO) + 7)
            .vop3(V_BFE_I32, 7, VGPR + 3, VGPR + 4, u16::from(ZERO) + 9)
            .vop2(V_ADD_NC_U32, 0, 6, VGPR + 7);
        for scalar in [24, 25, 22, 23] {
            code.vop2(V_ADD_NC_U32, 0, 0, scalar);
        }
        code.buffer_store_dword(0, 8, 0).s_endpgm();
        let native = table_compute(4, &code);
        let previous = super::set_test_host_float_bits(Some(caps));
        let dxil = lower_native(&native, Vec::new());
        super::set_test_host_float_bits(previous);
        dxil
    }

    #[test]
    fn non_nvidia_hosts_get_no_bfe_ops_and_scalar_buffer_loads_split() {
        let mut other = bfe_and_scalar_buffer_probe(0);
        let other_names = names(&other);
        assert!(
            !has(&other_names, "dx.op.tertiary.i32"),
            "non-NVIDIA lowering must not emit dx.op.tertiary.i32: {other_names:?}"
        );
        let mut nvidia = bfe_and_scalar_buffer_probe(super::HOST_FLOAT_DEFAULT);
        let nvidia_names = names(&nvidia);
        assert!(
            has(&nvidia_names, "dx.op.tertiary.i32"),
            "NVIDIA lowering must emit dx.op.tertiary.i32: {nvidia_names:?}"
        );

        let (other_loads, nvidia_loads) = (raw_load_calls(&other), raw_load_calls(&nvidia));
        assert_eq!(
            other_loads,
            nvidia_loads + 3,
            "expected non-NVIDIA s_buffer_load_dwordx4 to emit 3 more scalar rawBufferLoad.f32 calls than NVIDIA (amd={other_loads}, nv={nvidia_loads})"
        );
        assert!(
            !has_i8_constant(&other, 15),
            "non-NVIDIA must not emit mask=15 load"
        );
        assert!(
            has_i8_constant(&nvidia, 15),
            "NVIDIA must emit mask=15 load"
        );

        validate_if_possible(&mut other, "non-NVIDIA DXIL validation must pass");
        validate_if_possible(&mut nvidia, "NVIDIA DXIL validation must pass");
    }

    #[test]
    fn default_host_float_keeps_dynamic_legacy_mul_and_med3_nan_guards() {
        const V_MUL_LEGACY_F32: u8 = 0x07;
        const V_MED3_F32: u16 = 0x157;
        const FLOAT_ONE: u16 = 0xF2;

        let build_probe = |caps: u32, mode: u8| {
            let prev = super::set_test_host_float_bits(Some(caps));
            let mut dxil = plain_image_load(|c| match mode {
                0 => {
                    // Dynamic v_mul_legacy_f32(v3, v4): 0 * Inf = 0 guard MUST remain under 0x3F7.
                    c.vop2(V_MUL_LEGACY_F32, 0, 4, VGPR + 3);
                }
                1 => {
                    // 3 dynamic operands (v3, v4, v5): NaN-to-min guard MUST remain under 0x3F7.
                    c.vop3(V_MED3_F32, 0, VGPR + 3, VGPR + 4, VGPR + 5);
                }
                _ => {
                    // 2-constant clamp med3(v3, 0.0, 1.0): NaN-exact 2-op clamp under bit 0x04.
                    c.vop3(V_MED3_F32, 0, VGPR + 3, u16::from(ZERO), FLOAT_ONE);
                }
            });
            super::set_test_host_float_bits(prev);
            validate_if_possible(&mut dxil, "probe DXIL validation must pass");
            dxil
        };

        // Under HOST_FLOAT_DEFAULT (0x3F7), dynamic legacy_mul keeps its zero-guard
        // (producing larger bitcode than unsafe 0x3FF which strips the guard).
        let safe_mul = build_probe(super::HOST_FLOAT_DEFAULT, 0);
        let unsafe_mul = build_probe(super::HOST_FLOAT_ALL, 0);
        assert!(
            safe_mul.len() > unsafe_mul.len(),
            "HOST_FLOAT_DEFAULT must preserve dynamic legacy_mul zero-guard (safe={} B, unsafe={} B)",
            safe_mul.len(),
            unsafe_mul.len()
        );

        // `is_nan_f32` compares `(abs_bits > 0x7F80_0000)`: verify the infinity bit pattern
        // constant (0x7F80_0000, sign-rotated in CONSTANTS_BLOCK) is present for 3-dynamic med3
        // under HOST_FLOAT_DEFAULT, and absent for the NaN-exact 2-constant clamp.
        let has_inf_mask = |dxil: &[u8]| {
            bitcode_records(dxil).iter().any(|r| {
                r.block == Some(CONSTANTS_BLOCK)
                    && r.code == 4
                    && r.ops.first() == Some(&(0x7F80_0000u64 << 1))
            })
        };
        let safe_med3_dyn = build_probe(super::HOST_FLOAT_DEFAULT, 1);
        let fast_med3_const = build_probe(super::HOST_FLOAT_DEFAULT, 2);
        assert!(
            has(&names(&safe_med3_dyn), "dx.op.binary.f32"),
            "3-dynamic med3 must emit FMin/FMax ops"
        );
        assert!(
            has_inf_mask(&safe_med3_dyn),
            "3-dynamic med3 under HOST_FLOAT_DEFAULT must keep the NaN-to-min guard (0x7F80_0000)"
        );
        assert!(
            !has_inf_mask(&fast_med3_const),
            "2-constant clamp med3(v, 0.0, 1.0) should still take the NaN-exact 2-op clamp"
        );
    }

    #[test]
    fn group_origin_lds_seed_emits_flat_tid_zero_for_water_lds_init() {
        const V_OR_B32: u8 = 0x1C;
        const V_MOV_B32: u16 = 0x01;
        const V_CMPX_EQ_U32: u8 = 0xD2;
        const INLINE_ONE: u16 = 0x81;

        // 8x8 compute shader initializing LDS[0] = 1 under `v_cmpx_eq_u32 exec, 0, (v0 | v1)`.
        let mut code = Gfx10::default();
        code.s_mov(5, ZERO)
            .s_load(0x02, 8, 4) // UAV descriptor in s[8..12]
            .vop2(V_OR_B32, 3, 1, VGPR) // v3 = v0 | v1 (tid.x | tid.y)
            .vopc(V_CMPX_EQ_U32, u16::from(ZERO), 3) // exec &= (v3 == 0)
            .vop1(V_MOV_B32, 4, u16::from(ZERO)) // addr = 0
            .vop1(V_MOV_B32, 5, INLINE_ONE) // payload = 1
            .ds_write_b32(4, 5, 0)
            .buffer_store_dword(5, 8, 0)
            .s_endpgm();

        let (layout, used) = two_table_layout();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout,
            used,
            io: StageIo::Cs(ComputeIo {
                // Enable tid.x + tid.y (bits 1..=2) and 512 bytes of LDS (1 << 15).
                rsrc2: (7 << 1) | (1 << 15),
                threads: [8, 8, 1],
            }),
            code: code.bytes(),
        };

        let mut dxil = lower_native(&native, Vec::new());
        let syms = names(&dxil);
        assert!(
            has(&syms, "dx.op.flattenedThreadIdInGroup.i32"),
            "group_origin_lds_seed must emit flattenedThreadIdInGroup.i32 for constant LDS seed: {syms:?}"
        );
        validate_if_possible(&mut dxil, "group_origin_lds_seed DXIL must validate");
    }

    #[test]
    fn buffer_dimension_query_allocates_isolated_non_uniform_handle() {
        const V_ADD_NC_U32: u8 = 0x25;

        // Load a 4-dword SRV buffer descriptor into s[16..20], read both its data
        // (`s_buffer_load_dword s20, s[16..20], 0`) AND its word-2 `num_records` (`s18`)
        // as an integer so lowering synthesizes `dx.op.getDimensions` alongside the load.
        let mut code = Gfx10::default();
        code.s_mov(5, ZERO)
            .s_mov(7, ZERO)
            .s_load(0x02, 8, 4) // UAV descriptor in s[8..12]
            .s_load(0x02, 16, 6) // 4-dword SRV buffer descriptor in s[16..20]
            .s_buffer_load_dword(20, 16) // uniform buffer load using s[16..20]
            .vop2(V_ADD_NC_U32, 2, 0, 18) // v2 = s18 (num_records) + v0 -> triggers getDimensions
            .vop2(V_ADD_NC_U32, 2, 2, 20) // v2 += s20 (loaded dword) so both stay live
            .buffer_store_dword(2, 8, 0)
            .s_endpgm();

        let mut dxil = lower_native(&table_compute(4, &code), Vec::new());
        let syms = names(&dxil);
        assert!(
            has(&syms, "dx.op.getDimensions"),
            "buffer word-2 arithmetic must synthesize dx.op.getDimensions: {syms:?}"
        );
        assert!(
            has(&syms, "dx.op.createHandleFromHeap"),
            "descriptor heap handle creation expected: {syms:?}"
        );

        // Count `dx.op.createHandleFromHeap` calls: we must have at least 3 distinct calls
        // (UAV store handle + uniform SRV buffer load handle + isolated non-uniform
        // getDimensions handle), proving the size query did NOT reuse the uniform load handle.
        let records = bitcode_records(&dxil);
        let in_block = |block: u64, code: u64| {
            records
                .iter()
                .filter(move |r| r.block == Some(block) && r.code == code)
        };
        let globals = in_block(MODULE_BLOCK, 7).count() as u64;
        let function_types: Vec<u64> = in_block(MODULE_BLOCK, 8)
            .filter_map(|r| r.ops.first().copied())
            .collect();
        let heap_fn = in_block(VALUE_SYMTAB_BLOCK, 1)
            .filter(|r| r.ops.len() > 1 && chars(&r.ops[1..]) == "dx.op.createHandleFromHeap")
            .map(|r| r.ops[0])
            .last()
            .expect("createHandleFromHeap symbol");
        let heap_ty = function_types[(heap_fn - globals) as usize];
        let heap_calls = in_block(FUNCTION_BLOCK, 34)
            .filter(|r| r.ops.get(2) == Some(&heap_ty))
            .count();
        assert!(
            heap_calls >= 3,
            "buffer getDimensions must allocate a separate non-uniform heap handle (got {heap_calls} createHandleFromHeap calls)"
        );
        validate_if_possible(
            &mut dxil,
            "isolated buffer getDimensions DXIL must validate",
        );
    }

    /// Builds a minimal Wave64 mesh shader (`threads = 64`, `max_vertices = 64`,
    /// `max_primitives = 64`) with two root constants (`s8` = vertex count, `s9` = prim count).
    fn mesh_native(code: &Gfx10) -> (NativeProgram, Vec<super::SigElement>) {
        let layout = vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }];
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: true,
            vgprs: 8,
            layout,
            used: Vec::new(),
            io: StageIo::Ms(MeshIo {
                outputs: Vec::new(),
                clip_cntl: 0,
                threads: 64,
                max_vertices: 64,
                max_primitives: 64,
                topology: 2,
                lds_bytes: 0,
            }),
            code: code.bytes(),
        };
        let pos0 = super::SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        };
        (native, vec![pos0])
    }

    fn count_dxil_calls(dxil: &[u8], fn_name: &str) -> usize {
        let records = bitcode_records(dxil);
        let in_block = |block: u64, code: u64| {
            records
                .iter()
                .filter(move |r| r.block == Some(block) && r.code == code)
        };
        let globals = in_block(MODULE_BLOCK, 7).count() as u64;
        let function_types: Vec<u64> = in_block(MODULE_BLOCK, 8)
            .filter_map(|r| r.ops.first().copied())
            .collect();
        let Some(fn_id) = in_block(VALUE_SYMTAB_BLOCK, 1)
            .filter(|r| r.ops.len() > 1 && chars(&r.ops[1..]) == fn_name)
            .map(|r| r.ops[0])
            .last()
        else {
            return 0;
        };
        let Some(&fn_ty) = function_types.get((fn_id - globals) as usize) else {
            return 0;
        };
        in_block(FUNCTION_BLOCK, 34)
            .filter(|r| r.ops.get(2) == Some(&fn_ty))
            .count()
    }

    #[test]
    fn mesh_dynamic_counts_emits_umin_and_skips_precull_when_proven() {
        // Wave64 MS: computes flat thread id in v0, packs `m0 = s8 | (s9 << 12)` in lane-0
        // alloc block, then exports primitives for `v0 < s9` and vertices for `v0 < s8`.
        let mut code = Gfx10::default();
        code.vop3(0x365, 0, 0xC1, 0x80, 0) // v_mbcnt_lo_u32_b32 v0, -1, 0
            .vop3(0x366, 0, 0xC1, VGPR, 0) // v_mbcnt_hi_u32_b32 v0, -1, v0
            .word(0xBE80_047E) // s_mov_b64 s[0:1], exec
            .word(0x7DA4_0080) // v_cmpx_eq_u32 exec, 0, v0
            .word(0xBF88_0004) // s_cbranch_execz +4
            .sop2(0x1E, 7, 9, 128 + 12) // s_lshl_b32 s7, s9, 12
            .sop2(0x10, 6, 7, 8) // s_or_b32 s6, s7, s8
            .s_mov(124, 6) // s_mov_b32 m0, s6
            .word(0xBF90_0009) // s_sendmsg(GS_ALLOC_REQ)
            .word(0xBEFE_0400) // s_mov_b64 exec, s[0:1]
            .word(0xBE80_047E) // s_mov_b64 s[0:1], exec
            .vopc(0xD4, 9, 0) // v_cmpx_gt_u32 exec, s9, v0
            .word(0xBF88_0003) // s_cbranch_execz +3
            .vop1(0x001, 1, u16::from(ZERO)) // v_mov_b32 v1, 0
            .word(0xF800_0941)
            .word(0x0000_0001) // exp prim, v1, off, off, off done
            .word(0xBEFE_0400) // s_mov_b64 exec, s[0:1]
            .word(0xBE80_047E) // s_mov_b64 s[0:1], exec
            .vopc(0xD4, 8, 0) // v_cmpx_gt_u32 exec, s8, v0
            .word(0xBF88_0003) // s_cbranch_execz +3
            .vop1(0x001, 2, u16::from(ZERO)) // v_mov_b32 v2, 0
            .word(0xF800_08CF)
            .word(0x0202_0202) // exp pos0, v2, v2, v2, v2 done
            .word(0xBEFE_0400) // s_mov_b64 exec, s[0:1]
            .s_endpgm();

        let (native, outputs) = mesh_native(&code);
        let mut dxil_dyn =
            super::super::with_ms_dynamic_counts(true, || lower_native(&native, outputs.clone()));
        assert_eq!(
            count_dxil_calls(&dxil_dyn, "dx.op.setMeshOutputCounts"),
            1,
            "dynamic mesh path must emit exactly one setMeshOutputCounts"
        );
        assert!(
            count_dxil_calls(&dxil_dyn, "dx.op.binary.i32") >= 2,
            "dynamic mesh path must clamp both raw_v and raw_p via UMin"
        );
        assert_eq!(
            count_dxil_calls(&dxil_dyn, "dx.op.emitIndices"),
            1,
            "proven total primitive coverage must eliminate pre-cull emitIndices loop"
        );
        validate_if_possible(&mut dxil_dyn, "dynamic mesh shader DXIL must validate");

        // Kill-switch (`PEGASUS_MS_DYNAMIC_COUNTS=0`) restores fixed-max prologue + pre-cull loop.
        let mut dxil_static =
            super::super::with_ms_dynamic_counts(false, || lower_native(&native, outputs));
        assert_eq!(
            count_dxil_calls(&dxil_static, "dx.op.setMeshOutputCounts"),
            1
        );
        assert_eq!(
            count_dxil_calls(&dxil_static, "dx.op.binary.i32"),
            0,
            "static fallback must not emit dynamic UMin clamps"
        );
        assert_eq!(
            count_dxil_calls(&dxil_static, "dx.op.emitIndices"),
            2,
            "static fallback must keep pre-cull emitIndices plus exp prim"
        );
        validate_if_possible(&mut dxil_static, "static mesh fallback DXIL must validate");
    }

    #[test]
    fn mesh_dynamic_counts_falls_back_on_nonuniform_or_multiple_allocs() {
        // Case A: Non-uniform count (`s3` = MergedWaveInfo varies across waves in a group!).
        let mut non_unif = Gfx10::default();
        non_unif
            .vop3(0x365, 0, 0xC1, 0x80, 0)
            .vop3(0x366, 0, 0xC1, VGPR, 0)
            .word(0xBE80_047E)
            .word(0x7DA4_0080)
            .word(0xBF88_0004)
            .sop2(0x1E, 7, 9, 128 + 12)
            .sop2(0x10, 6, 7, 3) // s3 = MergedWaveInfo (NOT threadgroup-uniform!)
            .s_mov(124, 6)
            .word(0xBF90_0009)
            .word(0xBEFE_0400)
            .vop1(0x001, 1, u16::from(ZERO))
            .word(0xF800_0941)
            .word(0x0000_0001)
            .word(0xF800_08CF)
            .word(0x0101_0101)
            .s_endpgm();
        let (nat_nu, out_nu) = mesh_native(&non_unif);
        let dxil_nu = super::super::with_ms_dynamic_counts(true, || lower_native(&nat_nu, out_nu));
        assert_eq!(
            count_dxil_calls(&dxil_nu, "dx.op.emitIndices"),
            2,
            "MergedWaveInfo count must fall back to static pre-cull + exp prim"
        );

        // Case B: Multiple `s_sendmsg(GS_ALLOC_REQ)` messages -> must fall back conservatively.
        let mut multi = Gfx10::default();
        multi
            .vop3(0x365, 0, 0xC1, 0x80, 0)
            .vop3(0x366, 0, 0xC1, VGPR, 0)
            .sop2(0x1E, 7, 9, 128 + 12)
            .sop2(0x10, 6, 7, 8)
            .s_mov(124, 6)
            .word(0xBF90_0009) // alloc #1
            .word(0xBF90_0009) // alloc #2
            .vop1(0x001, 1, u16::from(ZERO))
            .word(0xF800_0941)
            .word(0x0000_0001)
            .word(0xF800_08CF)
            .word(0x0101_0101)
            .s_endpgm();
        let (nat_m, out_m) = mesh_native(&multi);
        let dxil_m = super::super::with_ms_dynamic_counts(true, || lower_native(&nat_m, out_m));
        assert_eq!(
            count_dxil_calls(&dxil_m, "dx.op.emitIndices"),
            2,
            "multiple GS_ALLOC_REQ messages must fall back to static prologue"
        );
        assert_eq!(count_dxil_calls(&dxil_m, "dx.op.binary.i32"), 0);
    }

    #[test]
    fn space2_promotes_static_table_cbv_and_honors_baseline_kill_switch() {
        let param = |root, sgprs, user_data, slot| RootParam {
            root,
            table_offset_dwords: 0,
            sgprs,
            base_register: 0,
            user_data,
            slot,
        };
        let layout = vec![
            param(RootType::Table, 1, 0, 0), // UAV table
            param(RootType::Table, 1, 2, 1), // CBV table
        ];
        let used = vec![
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Cbv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 2,
                slot: 1,
            },
        ];
        let mut code = Gfx10::default();
        code.s_mov(1, ZERO)
            .s_mov(3, ZERO)
            .s_load(0x02, 8, 0) // UAV desc in s[8..12]
            .s_load(0x02, 12, 2) // CBV desc in s[12..16]
            .s_buffer_load_dword(16, 12) // static offset 0 CBV load -> s16
            .vop1(0x001, 0, 16) // v0 = s16
            .buffer_store_dword(0, 8, 0)
            .s_endpgm();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout,
            used,
            io: StageIo::Cs(ComputeIo {
                rsrc2: 4 << 1,
                threads: [1, 1, 1],
            }),
            code: code.bytes(),
        };
        let prog = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&prog).expect("structure");
        let res = resource::track(&prog, &native.layout, native.stage, Some(&st))
            .expect("resource tracking");
        let raised_io = io::raise(&prog, &native).expect("io::raise");
        let parts = super::Parts {
            native: &native,
            p: &prog,
            st: &st,
            io: &raised_io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        };

        let mut promoted = super::super::promote::with_promote_override(true, || {
            super::lower(&parts).expect("lower")
        });
        assert_eq!(promoted.promoted.len(), 1);
        assert_eq!(
            promoted.promoted[0],
            super::super::promote::PromotedBinding {
                table_slot: 1,
                table_dword: 0,
                kind: super::super::promote::PromotedKind::Cbv,
                register: 0,
                dxil_shape: 13,
                comp_ty: 16,
                cbv_bytes: 16,
            }
        );
        assert!(
            count_dxil_calls(&promoted.dxil, "dx.op.cbufferLoadLegacy.i32") >= 1,
            "promoted CBV must lower via native cbufferLoadLegacy"
        );
        validate_if_possible(&mut promoted.dxil, "promoted space2 CBV DXIL must validate");

        let baseline =
            super::super::with_baseline_bindings(|| super::lower(&parts).expect("lower"));
        assert!(
            baseline.promoted.is_empty(),
            "with_baseline_bindings must emit zero promoted space2 bindings"
        );
    }

    #[test]
    fn direct_iron_promotes_graphics_table_cbv_as_raw_srv_and_elides_t253() {
        let layout = vec![RootParam {
            root: RootType::Table,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
            table_offset_dwords: 0,
        }];
        let used = vec![UsedResource {
            kind: ResourceType::Cbv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }];
        let mut code = Gfx10::default();
        // Load table CBV descriptor into s[8..12], read dword at offset 0 -> s16, export to mrt0.
        code.s_mov(1, ZERO)
            .s_load(0x02, 8, 0)
            .s_buffer_load_dword(16, 8)
            .vop1(0x001, 4, 16) // v4 = s16
            .word(0xF800_180F) // exp mrt0 v4, v4, v4, v4 done vm
            .word(0x0404_0404)
            .s_endpgm();
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout,
            used,
            io: StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: code.bytes(),
        };
        let target0 = super::SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        let prog = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&prog).expect("structure");
        let res = resource::track(&prog, &native.layout, native.stage, Some(&st))
            .expect("resource tracking");
        let raised_io = io::raise(&prog, &native).expect("io::raise");
        let parts = super::Parts {
            native: &native,
            p: &prog,
            st: &st,
            io: &raised_io,
            res: &res,
            inputs: Vec::new(),
            outputs: vec![target0],
            prims: Vec::new(),
            mesh_stride: 0,
        };

        let mut promoted = super::super::promote::with_promote_override(true, || {
            super::lower(&parts).expect("lower")
        });
        assert_eq!(promoted.promoted.len(), 1);
        assert_eq!(
            promoted.promoted[0],
            super::super::promote::PromotedBinding {
                table_slot: 0,
                table_dword: 0,
                kind: super::super::promote::PromotedKind::RawCbvSrv,
                register: 0,
                dxil_shape: 11,
                comp_ty: 0,
                cbv_bytes: 16,
            }
        );
        assert!(
            count_dxil_calls(&promoted.dxil, "dx.op.rawBufferLoad.f32") >= 1,
            "promoted graphics RawCbvSrv must lower via rawBufferLoad.f32"
        );
        assert!(
            !promoted.root_srvs.contains(&super::super::SLOT_SHIFTS),
            "graphics shader with no raw-bias accesses must elide t253 SLOT_SHIFTS"
        );
        assert!(
            !promoted.root_srvs.contains(&super::super::SLOT_TABLES),
            "graphics shader whose only table view was promoted must elide t252 SLOT_TABLES"
        );
        assert!(!promoted.writes_resource_heap);
        validate_if_possible(
            &mut promoted.dxil,
            "promoted graphics space2 RawCbvSrv DXIL must validate",
        );

        let baseline =
            super::super::with_baseline_bindings(|| super::lower(&parts).expect("lower"));
        assert!(
            baseline.promoted.is_empty(),
            "with_baseline_bindings must disable graphics RawCbvSrv promotion"
        );
        assert!(
            baseline.root_srvs.contains(&super::super::SLOT_TABLES),
            "baseline graphics shader must retain t252 SLOT_TABLES"
        );
    }

    #[test]
    fn shader_finish_elides_dead_slot_shifts_and_keeps_live_slot_shifts() {
        use super::super::bitcode::{Attr, Term};
        use super::super::shader::{SLOT_SHIFTS, Shader};

        // Dead `t253` load: optimizer DCE removes the load + handle -> `SLOT_SHIFTS` pruned.
        let mut dead_sh = Shader::new(false);
        dead_sh.threads = Some([1, 1, 1]);
        let blk = dead_sh.entry;
        let h = dead_sh.root_srv_handle(SLOT_SHIFTS);
        let zero = dead_sh.m.i32(0);
        let undef = dead_sh.m.undef(dead_sh.t.i32);
        let mask = dead_sh.m.i8(1);
        let align = dead_sh.m.i32(4);
        let res_ret = dead_sh.t.res_ret;
        let _dead_load = dead_sh.op(
            blk,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res_ret,
            139,
            &[h, zero, undef, mask, align],
        );
        dead_sh.m.terminate(blk, Term::Ret);
        let (mut dead_dxil, dead_srvs) = dead_sh.finish_with_root_srvs();
        assert!(
            !dead_srvs.contains(&SLOT_SHIFTS),
            "dead t253 SLOT_SHIFTS must be pruned from root_srvs"
        );
        validate_if_possible(&mut dead_dxil, "pruned dead t253 shader must validate");

        // Live `t253` load feeding a UAV store: `SLOT_SHIFTS` MUST be retained.
        let mut live_sh = Shader::new(false);
        live_sh.threads = Some([1, 1, 1]);
        let blk = live_sh.entry;
        let h_shifts = live_sh.root_srv_handle(SLOT_SHIFTS);
        let h_uav = live_sh.root_uav_handle(0);
        let zero = live_sh.m.i32(0);
        let undef = live_sh.m.undef(live_sh.t.i32);
        let mask = live_sh.m.i8(1);
        let align = live_sh.m.i32(4);
        let res_ret = live_sh.t.res_ret;
        let loaded = live_sh.op(
            blk,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res_ret,
            139,
            &[h_shifts, zero, undef, mask, align],
        );
        let val_f = live_sh.m.extract(blk, loaded, 0);
        let undef_f = live_sh.m.undef(live_sh.t.f32);
        let void_ty = live_sh.t.void;
        live_sh.op(
            blk,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            void_ty,
            140,
            &[
                h_uav, zero, undef, val_f, undef_f, undef_f, undef_f, mask, align,
            ],
        );
        live_sh.m.terminate(blk, Term::Ret);
        let (mut live_dxil, live_srvs) = live_sh.finish_with_root_srvs();
        assert!(
            live_srvs.contains(&SLOT_SHIFTS),
            "live t253 SLOT_SHIFTS must be preserved in root_srvs"
        );
        validate_if_possible(&mut live_dxil, "live t253 shader must validate");
    }
}

#[cfg(test)]
mod path_set_cache_tests {
    use {
        super::{MAX_PATH_CONDS, PathSetCache},
        crate::ir::Value,
        std::collections::HashMap,
    };

    /// A 64-bit linear congruential generator with a mixed output, so the low bits the test
    /// takes are as random as the high ones.
    struct Lcg(u64);

    impl Lcg {
        fn draw(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let mixed = self.0 ^ (self.0 >> 33);
            mixed.wrapping_mul(0xFF51_AFD7_ED55_8CCD) ^ (mixed >> 29)
        }
    }

    /// The cache must accept a (value, conditions) pair exactly when no list accepted before
    /// for that value is a subset of it. Checked against a plain list of accepted lists.
    #[test]
    fn accepts_exactly_the_lists_no_kept_subset_covers() {
        let mut rng = Lcg(0x2545_F491_4F6C_DD1D);
        let mut cache = PathSetCache::default();
        let mut accepted: HashMap<Value, Vec<Vec<(u32, bool)>>> = HashMap::new();
        let (mut fresh, mut covered) = (0usize, 0usize);
        for _round in 0..20_000 {
            let value = Value((rng.draw() % 64) as u32);
            let roll = rng.draw() as usize;
            let len = if roll % 64 == 0 {
                0
            } else {
                1 + roll % MAX_PATH_CONDS
            };
            let conds: Vec<(u32, bool)> = (0..len)
                .map(|_| {
                    let r = rng.draw();
                    ((r % 8) as u32, r >> 32 & 1 == 1)
                })
                .collect();
            let kept = accepted.entry(value).or_default();
            let expect = !kept.iter().any(|old| old.iter().all(|c| conds.contains(c)));
            if expect {
                kept.push(conds.clone());
                fresh += 1;
            } else {
                covered += 1;
            }
            assert_eq!(cache.first(value, &conds), expect, "{value:?} {conds:?}");
        }
        assert!(
            fresh > 100 && covered > 100,
            "{fresh} fresh, {covered} covered"
        );
    }

    /// Conditions are a set: order and repeats do not matter, a superset of a kept set is
    /// covered, a smaller set is new and then covers its supersets, and each value has its
    /// own sets.
    #[test]
    fn conditions_are_compared_as_sets() {
        let steps: &[(u32, &[(u32, bool)], bool)] = &[
            (1, &[(3, true), (1, false)], true),
            (1, &[(1, false), (3, true), (1, false)], false),
            (1, &[(1, false), (2, true), (3, true)], false),
            (2, &[(1, false), (3, true)], true),
            (1, &[(3, true)], true),
            (1, &[(3, true), (0, true)], false),
            (1, &[], true),
            (1, &[(0, false)], false),
        ];
        let mut cache = PathSetCache::default();
        for (n, &(value, conds, expect)) in steps.iter().enumerate() {
            assert_eq!(cache.first(Value(value), conds), expect, "step {n}");
        }
    }
}
