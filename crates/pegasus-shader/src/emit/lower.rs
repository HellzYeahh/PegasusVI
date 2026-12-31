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
type FxMap<K, V> = HashMap<K, V, FxBuildHasher>;
type FxSet<K> = HashSet<K, FxBuildHasher>;
#[cfg(all(test, windows))]
type TypedAccessRecord = (String, [i64; 2], Option<i64>);
type ConstantReadSpan = (u8, u32, u32, u32);
type MeetingCounters = [u32; 2];
type ValuePhiMap = FxMap<Value, Vec<Value>>;
type ValueSiteMap = FxMap<Value, Vec<Site>>;
type SiteSetMap = FxMap<Site, FxSet<Site>>;
type SiteUseListMap = FxMap<Site, Vec<(Site, u8)>>;
type SiteFlagSet = FxSet<Site>;
type BoolCacheKey = (usize, bool, Bool);
type ParamBindMap = FxMap<Value, (usize, u32)>;
type DescSourceMap<'a> = FxMap<(Site, bool), &'a Source>;
type SiteAddrMap = FxMap<Site, Address>;
type SiteExportMap<'a> = FxMap<Site, &'a Export>;
type SiteInterpMap<'a> = FxMap<Site, &'a Interp>;
type HalfOutputMap = FxMap<u8, (bool, Option<u8>)>;
type DefBlockMap = FxMap<Value, usize>;
type LiveGuardMap = FxMap<(usize, V), V>;
type OpenQueryMap = FxMap<u32, rayquery::OpenQuery>;
type LdsMeetPlan = Option<(Vec<bool>, Vec<LdsMeeting>)>;
type BatchWindow = Option<(u32, u32)>;
type OptMaskVec = Option<Vec<bool>>;
type BlockIdxSet = FxSet<usize>;
/// `(phi_value, pred_index)` incoming edges proven to reach a live read.
type LiveEdgeSet = FxSet<(Value, usize)>;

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
    /// Direct `RTS0` static sampler overrides `(slot, StaticSampler)` for `ImmediateSampler`s.
    pub direct_samplers: Vec<(usize, super::StaticSampler)>,
    /// Required host wave size, when wave-sensitive ops are lowered.
    pub wave_size: Option<u32>,
    /// Compiler 3.0 promoted `space2` bindings emitted in DXIL/PSV0.
    pub promoted: Vec<super::promote::PromotedBinding>,
    /// True iff any UAV handle (`props.0 & 0x1000 != 0`) targeted a non-Table/non-Descriptor
    /// source (e.g. `RootType::ResourceHeap` dynamic heap index).
    pub writes_resource_heap: bool,
    /// True iff any inline DXR ray-query site resolved its TLAS dynamically from
    /// `ResourceDescriptorHeap` (`RootType::ResourceHeap`) rather than static `t248+`.
    pub uses_heap_rtas: bool,
    /// Exact emitted `[lds_dwords x i32]` global size in bytes (`0` when no LDS global emitted).
    #[cfg(test)]
    pub lds_allocated_bytes: u32,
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
    /// Static samplers parsed from the container's `RTS0` chunk (`(shader_register, desc)`).
    pub rts_samplers: Vec<(u32, super::StaticSampler)>,
}

/// Immediate sampler backing entry in [`Lower::samplers`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum LowerSampler {
    Words([u32; 4]),
    Direct(super::StaticSampler),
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
    let mut missing_phis = FxMap::default();
    let mut group_ask = BlockIdxSet::default();
    let mut lockstep_loops = BlockIdxSet::default();
    let mut wavewise_ask = BlockIdxSet::default();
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
    // Resolve the one-based numbering once at compile time. The sentinel
    // also covers zero and the unused tail of the eight-bit field.
    static INDEX: [(u8, u8); 256] = {
        let mut slots = [(u8::MAX, 0); 256];
        let mut code = 1;
        let mut family = 0;
        while family < FAMILIES.len() {
            let mut kind = 0;
            while kind < FAMILIES[family].1.len() {
                slots[code] = (family as u8, kind as u8);
                code += 1;
                kind += 1;
            }
            family += 1;
        }
        slots
    };
    let (family, kind) = INDEX[usize::from(format)];
    let &(bits, kinds) = FAMILIES.get(usize::from(family))?;
    Some((bits, kinds[usize::from(kind)]))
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
    /// Reachable blocks and inverse ranks stay fixed across lowering retries.
    order: Vec<usize>,
    ranks: Vec<usize>,
    phi_at: FxMap<Value, (usize, usize)>,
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
        let mut phi_locations = FxMap::default();
        let mut def_blocks = DefBlockMap::default();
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

        let order = crate::ir::reverse_postorder(&program.blocks);
        let mut ranks = vec![usize::MAX; program.blocks.len()];
        for (rank, &block) in order.iter().enumerate() {
            ranks[block] = rank;
        }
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
            fp16_modes: compute_f16_round_modes(program, &order),
            order,
            ranks,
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
    /// Sign affects extension only. Logical shifting followed by truncation
    /// extracts the same bit range for both kinds of product.
    fn product_high_word(&mut self, a: V, b: V, signed: bool) -> V {
        let wide = self.s.m.int(2 * u32::BITS);
        let extend = match signed {
            true => Cast::SExt,
            false => Cast::ZExt,
        };
        let left = self.s.m.cast(self.block, extend, a, wide);
        let right = self.s.m.cast(self.block, extend, b, wide);
        let product = self.op(Bin::Mul, left, right);
        let distance = self.s.m.int_const(wide, i64::from(u32::BITS));
        let upper = self.op(Bin::LShr, product, distance);
        self.s.flags |= flags::INT64;
        self.s.m.cast(self.block, Cast::Trunc, upper, self.s.t.i32)
    }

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
    use_sites.is_empty() && false
}

struct Lower<'a> {
    s: Shader,
    x: &'a Parts<'a>,
    bad: &'a FxMap<Value, Why>,
    lane_fail: FxMap<Value, Why>,
    vals: FxMap<Value, Val>,
    floats: FxMap<Value, V>,
    /// DXIL block per IR block (unreachable: none).
    block: Vec<Option<usize>>,
    cur: usize,
    /// Cached DXIL `i1` values for lane booleans keyed by `(dxil_block, from_reordered, bool_id)`.
    bools: FxMap<BoolCacheKey, V>,
    /// Reordered lane-predicate DAG built during lowering.
    reordered: crate::structure::ReorderedDag,
    lane_bits: FxMap<Value, V>,
    /// Precomputed phi lookup table borrowed from [`SharedAnalysis`].
    phi_at: &'a FxMap<Value, Site>,
    /// Precomputed def-use and descriptor-load index borrowed from [`SharedAnalysis`].
    readers: &'a ReaderIndex,
    /// Descriptor dwords with no host value (addresses, formats, all of a constant
    /// buffer's): no program reads them as numbers ([`Self::dead`]).
    stale: FxSet<Value>,
    mask_phis: FxMap<Value, V>,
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
    samplers: Vec<LowerSampler>,
    descriptors: &'a DescSourceMap<'a>,
    scalar: &'a SiteAddrMap,
    exports: &'a SiteExportMap<'a>,
    interps: &'a SiteInterpMap<'a>,
    handles: FxMap<(usize, Site, u8, bool, (u32, u32)), V>,
    /// Element strides read from the host's table by heap slot
    /// ([`super::shader::SLOT_STRIDES`]), by block and descriptor load.
    strides: FxMap<SlotLookupKey, V>,
    /// Cached per-slot view shifts fetched from `SLOT_SHIFTS`.
    shifts: FxMap<SlotLookupKey, V>,
    /// Cached `(raw_handle, byte_offset)` pairs for descriptor-table constant buffers.
    constants: FxMap<SlotLookupKey, (V, V)>,
    /// Blocks splitting the edge from one IR block to another.
    edges: FxMap<(usize, usize), usize>,
    /// Per IR block: a `done` export is behind every lane entering it.
    exported: Vec<bool>,
    /// Reverse-postorder index per IR block.
    rpo: &'a [usize],
    order: &'a [usize],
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
    /// Minimum byte offset at or above which pure `ds_write*` ops are provably dead after
    /// BVH walk removal (`Some(0)` when zero LDS readers remain; `Some(max_read_end)` when all
    /// surviving readers are statically bounded below `max_read_end`).
    dead_lds_write_min_offset: Option<u32>,
    /// Split-wave LDS convergence metadata: `(whole_block_flags, per_block_meetings)`.
    lds_meet: LdsMeetPlan,
    /// Elidable split-wave LDS barrier sites with no intervening LDS write.
    lds_left: LdsDeferred,
    /// Telemetry counters for split-wave LDS meetings: `[emitted, elided]`.
    lds_counts: MeetingCounters,
    /// Deferred failure requesting CFG convergence for a single-wave shader with both
    /// LDS reads and writes inside a divergent region.
    intra_wave_lds_divergent: bool,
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
    /// Active `0aa7934094794dbf` RADV/AMD 4,096-dword `groupshared` intermediate cache mode.
    radv_anim_cache: bool,
    /// Base LDS dword offset reserved for the 4,096-dword `0aa7934094794dbf` cache.
    anim_cache_lds_base: Option<u32>,
    /// Dominating `u5` base index (`s21 << 3`) captured from `b0` offset 16 in block 0.
    anim_cache_base: Option<V>,
    /// True when any UAV handle (`props.0 & 0x1000 != 0`) originated outside statically
    /// enumerated `RootType::Table` / `RootType::Descriptor` (e.g. `RootType::ResourceHeap`).
    writes_resource_heap: bool,
    /// True when any inline DXR ray-query site resolved a dynamic TLAS from
    /// `ResourceDescriptorHeap` (`RootType::ResourceHeap`).
    uses_heap_rtas: bool,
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
fn compute_f16_round_modes(program: &Program, order: &[usize]) -> Vec<Option<u8>> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Lattice {
        Unvisited,
        Known(u8),
        Mixed,
    }

    let mut state = vec![Lattice::Unvisited; program.blocks.len()];
    state[0] = Lattice::Known(0);

    loop {
        let mut dirty = false;
        for &blk_idx in order {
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

/// Default per-loop iteration cap: `0` (uncapped).
///
/// Translated loops execute faithfully without artificial iteration limits or
/// lane-killing abort blocks unless an explicit positive cap is requested via
/// `PEGASUS_SHADER_LOOP_LIMIT` (`super::loop_limit() > 0`).
pub(super) const LOOP_LIMIT: u32 = 0;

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
/// Convergence error when a single-wave compute shader has both LDS reads and writes
/// inside a divergent region so enclosing branches must be widened or early-out-stripped.
pub(super) const INTRA_WAVE_LDS_DIVERGENT: Why = "intra-wave LDS access where not every lane runs";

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
        let mut frontier = Vec::with_capacity(8);
        frontier.push(start);
        while let Some(cur) = frontier.pop() {
            if visited[cur] || mask.is_some_and(|m| !m[cur]) {
                continue;
            }
            visited[cur] = true;
            if reverse {
                for cand in 0..self.block_count {
                    if self.targets(cand).contains(&cur) {
                        frontier.push(cand);
                    }
                }
            } else {
                frontier.extend_from_slice(self.targets(cur));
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
    // Even an unreachable indirect exit prevents a complete postdominator graph.
    if st
        .exits
        .iter()
        .any(|exit| matches!(exit, LaneExit::Indirect))
    {
        return None;
    }
    let mut candidate_branches = Vec::new();
    for (blk, &exit) in st.exits.iter().enumerate() {
        let LaneExit::Branch { when, .. } = exit else {
            continue;
        };
        if include_all
            || (!st.wide.contains(&blk)
                && st
                    .bools
                    .support(when)
                    .iter()
                    .any(|a| !matches!(a, Atom::Uniform(_))))
        {
            candidate_branches.push(blk);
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

fn tracked_mask_word(st: &Structured, value: Value) -> bool {
    st.masks.contains_key(&value) || st.highs.contains_key(&value)
}

/// Finds `(writer_offset, reader_offset)` pairs where a non-mask scalar (SGPR or
/// non-mask SCC) is written inside a per-lane divergent region and consumed outside.
pub(super) fn scalar_escapes(program: &Program, st: &Structured) -> Option<Vec<(usize, usize)>> {
    let is_plain_scalar = |reg: Reg, val: Value| match reg {
        Reg::V(_) => false,
        Reg::Scc => !st.scc_some.contains_key(&val),
        Reg::S(idx) => idx != EXEC && idx != EXEC + 1 && !tracked_mask_word(st, val),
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
    static ALLOW_DIVERGENT_INTRA_WAVE_LDS: Cell<bool> = const { Cell::new(false) };
    static LIVE_QUADS: Cell<[u32; 2]> = const { Cell::new([0, 0]) };
}

/// Executes `body` permitting non-uniform per-lane descriptor joins instead of
/// requesting branch widening.
pub(super) fn with_split_joins<T>(body: impl FnOnce() -> T) -> T {
    let _guard = CellBoolGuard::enter(&SPLIT_JOINS, true);
    body()
}

/// Executes `body` allowing converged-only LDS barrier fallback when a single-wave
/// shader's divergent LDS region cannot be widened or early-out-stripped.
pub(super) fn with_divergent_intra_wave_lds<T>(body: impl FnOnce() -> T) -> T {
    let _guard = CellBoolGuard::enter(&ALLOW_DIVERGENT_INTRA_WAVE_LDS, true);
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
    request_convergence(std::iter::once(block));
}

fn request_convergence(blocks: impl IntoIterator<Item = usize>) {
    NEEDS.with_borrow_mut(|pending| {
        for id in blocks {
            if pending.contains(&id) {
                continue;
            }
            pending.push(id);
        }
    });
}

/// VGPR values that are the same in every lane holding them (`all` is [`all_lane_blocks`]):
/// written by an instruction every arriving lane runs (no guard), lane by lane, from scalars,
/// constants and such values; or loaded from an address made of them. The compiler keeps
/// wave-uniform data in VGPRs and fetches it with `v_readfirstlane`.
/// shortcut: a value joined by a phi counts only where every predecessor is a block all lanes
/// run (no lane branch can have split the arriving lanes); loop-carried values never do.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "Standalone analysis for callers without a lowering plan"
    )
)]
pub(super) fn lane_uniform(p: &Program, st: &Structured, all: &[bool]) -> HashSet<Value> {
    uniform_in_order(p, st, all, &crate::ir::reverse_postorder(&p.blocks))
}

fn uniform_in_order(p: &Program, st: &Structured, all: &[bool], order: &[usize]) -> HashSet<Value> {
    let mut same = HashSet::new();
    for &b in order {
        let block = &p.blocks[b];
        if block.preds.iter().all(|&pred| all.get(pred) == Some(&true)) {
            // Commit each join immediately: later phis can refer to earlier ones.
            for join in block.phis.iter().filter(|phi| matches!(phi.reg, Reg::V(_))) {
                if join.args.iter().all(|arg| same.contains(arg)) {
                    same.insert(join.value);
                }
            }
        }
        let vector_ops = block.insts.iter().enumerate().filter_map(|(i, inst)| {
            if let Fields::Valu(v) = &inst.fields {
                Some((i, inst, v))
            } else {
                None
            }
        });
        for (i, inst, v) in vector_ops {
            let name = inst.name();
            if v.dpp.is_some()
                || v.sdwa.is_some()
                || name.starts_with("v_mbcnt")
                || name.starts_with("v_cmpx")
                || name.contains("lane")
                || st.guards[b][i].is_some()
            {
                continue;
            }

            let uniform = v.src.iter().all(|operand| match *operand {
                Operand::Vector { reg, .. } => {
                    // Wide operands require every higher VGPR read and at least one word.
                    let mut found = false;
                    for &(source, value) in &inst.reads {
                        if matches!(source, Reg::V(n) if n >= reg) {
                            found = true;
                            if !same.contains(&value) {
                                return false;
                            }
                        }
                    }
                    found
                }
                Operand::Scalar { code, .. } if code != NULL => inst
                    .read(Reg::S(code))
                    .is_none_or(|value| !tracked_mask_word(st, value) || same.contains(&value)),
                Operand::Scalar { .. }
                | Operand::Const(_)
                | Operand::Literal(_)
                | Operand::Attr { .. } => true,
            });
            if uniform {
                for &(reg, value) in &inst.writes {
                    if reg != Reg::Scc {
                        same.insert(value);
                    }
                }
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
    order: &[usize],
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

    loop {
        let mut grew = false;
        for &blk_idx in order {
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
                if section_interior(&wave_secs[blk_idx], inst_idx).is_some() {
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
                    is_plain_scalar_reg(r) && (tainted.contains(&v) || tracked_mask_word(st, v))
                });
                let writes_only_vgpr = !insn.writes.is_empty()
                    && insn.writes.iter().all(|&(r, _)| matches!(r, Reg::V(_)));
                if has_bad_scalar || !writes_only_vgpr {
                    continue;
                }

                let made_words = |reg: u8, dwords: u8| (0..dwords).all(|k| vreg_is_made(reg + k));
                let eligible = match &insn.fields {
                    Fields::Valu(valu) => {
                        is_scalar_pure_valu(op_name)
                            && valu.dpp.is_none()
                            && valu.sdwa.is_none()
                            && insn.writes.len() == 1
                            && matches!(valu.dst, Some(Operand::Vector { dwords: 1, .. }))
                            && valu.src.iter().all(|src_op| match *src_op {
                                Operand::Vector { reg, dwords: 1 } => vreg_is_made(reg),
                                Operand::Vector { .. } | Operand::Attr { .. } => false,
                                Operand::Scalar { .. } | Operand::Const(_) | Operand::Literal(_) => true,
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
                                made_words(reg, dwords)
                            }
                            _ => true,
                        };
                        ok_flags && ok_soff && ok_addr
                    }
                    Fields::Image { addr, .. } if matches!(op_name, "image_load" | "image_load_mip") =>
                        addr.iter().all(|coord| matches!(*coord, Operand::Vector { reg, dwords } if made_words(reg, dwords))),
                    _ => continue,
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

/// Section markers are lowered as ordinary instructions. Only the open interval
/// between them uses the simulated wave shapes.
fn section_interior(
    sections: &HashMap<usize, super::wave::Section>,
    index: usize,
) -> Option<&super::wave::Section> {
    sections
        .iter()
        .find_map(|(&begin, section)| (begin < index && index < section.end).then_some(section))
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

impl Wave {
    fn dependency(self) -> Option<Why> {
        match self {
            Self::Plain | Self::Base => None,
            Self::First => Some(FIRST_LANE_DATA),
            Self::Total(_) => Some(TOTAL_AS_DATA),
            Self::Prefix => {
                Some("a count or sum over the lanes below used without a reserved base")
            }
            Self::Mixed => Some(MIXED_WAVE),
        }
    }

    fn join(self, other: Self) -> Self {
        use Wave::{Base, Mixed, Plain, Prefix};
        match (self, other) {
            (Plain, Base) | (Base, Plain) => Base,
            (Plain, Prefix) | (Prefix, Plain) => Prefix,
            _ if self == other => self,
            _ => Mixed,
        }
    }

    /// Arithmetic that preserves a reservation count or computes a slot in it.
    /// The caller has already handled all-plain and base-only operands.
    fn reservation_math(name: &str, args: &[Self], zero_lhs: bool) -> Option<Self> {
        use Wave::{Base, Plain, Prefix};
        const SUM: Wave = Wave::Total(super::wave::Op::AddU);
        Some(match (name, args) {
            ("v_mov_b32" | "s_mov_b32", [value]) => *value,
            ("v_add_nc_u32" | "s_add_i32", [Prefix, Base] | [Base, Prefix])
            | ("v_sub_nc_u32" | "s_sub_i32", [Base, Prefix]) => Base,
            ("v_add_nc_u32" | "s_add_i32", [Prefix, Plain | Prefix] | [Plain, Prefix])
            | ("v_sub_nc_u32" | "s_sub_i32", [Prefix, Plain]) => Prefix,
            ("v_add_nc_u32" | "s_add_i32", [SUM, SUM]) => SUM,
            ("v_sub_nc_u32" | "s_sub_i32", [Plain, SUM]) if zero_lhs => SUM,
            ("s_mul_i32" | "v_mul_lo_u32" | "v_mul_u32_u24", [x, Plain] | [Plain, x])
            | ("s_lshl_b32", [x, Plain])
            | ("v_lshlrev_b32", [Plain, x])
                if matches!(*x, SUM | Prefix) =>
            {
                *x
            }
            // Fused base + prefix * stride in scan kernels.
            ("v_lshl_add_u32", [Prefix, Plain, acc])
            | ("v_mad_u32_u24", [Prefix, Plain, acc] | [Plain, Prefix, acc]) => match acc {
                Base => Base,
                Plain => Prefix,
                _ => return None,
            },
            _ => return None,
        })
    }
}

const FIRST_LANE_DATA: Why = "a wave's first-lane number used as data";
const TOTAL_AS_DATA: Why = "a count or sum over the wave used as data";
const MIXED_WAVE: Why = "a value that depends on the wave on some paths only";

/// Missing entries are plain, including operands that have no SSA definition.
#[derive(Default, PartialEq, Eq)]
struct WaveFacts(HashMap<Value, Wave>);

impl WaveFacts {
    fn read(&self, source: Option<Value>) -> Wave {
        match source {
            Some(id) => self.0.get(&id).copied().unwrap_or(Wave::Plain),
            None => Wave::Plain,
        }
    }

    fn define(&mut self, id: Value, fact: Wave) {
        match fact {
            Wave::Plain => {
                self.0.remove(&id);
            }
            other => {
                self.0.insert(id, other);
            }
        }
    }

    fn join_inputs(&mut self, block: &crate::ir::Block) {
        for join in &block.phis {
            let mut incoming = join.args.iter().map(|&id| self.read(Some(id)));
            // Plain isn't a neutral element for every join.
            let initial = incoming.next().unwrap_or(Wave::Plain);
            self.define(join.value, incoming.fold(initial, Wave::join));
        }
    }

    fn write_outputs(
        &mut self,
        inst: &Inst,
        fact: Wave,
        active: Option<(usize, Bool)>,
        guarded: &mut HashMap<Value, (usize, Bool)>,
    ) {
        for &(reg, id) in &inst.writes {
            let result = match (reg, fact, active) {
                // Only the count's SCC can carry the count itself.
                (Reg::Scc, _, _) if inst.name().starts_with("s_bcnt1") => fact,
                (Reg::Scc, _, _) if fact.dependency().is_some() => Wave::Mixed,
                (Reg::Scc, _, _) => Wave::Plain,
                (Reg::V(_), Wave::Plain, Some(site)) => {
                    // Inactive lanes preserve the old VGPR. Only the same guard
                    // can ignore this dependence when reading the new value.
                    let old = inst.read(reg);
                    let retained = match self.read(old) {
                        Wave::Plain | Wave::Base => false,
                        Wave::Mixed => old.is_some_and(|v| guarded.contains_key(&v)),
                        Wave::First | Wave::Total(_) | Wave::Prefix => true,
                    };
                    if retained {
                        guarded.insert(id, site);
                        Wave::Mixed
                    } else {
                        Wave::Plain
                    }
                }
                (_, value, _) => value,
            };
            self.define(id, result);
        }
    }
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
    const EFFECT: Why = "first-lane write outside wave reservation";
    // Allow LDS reservation counter when configured by per-hash `own_barriers` rule.
    let allow_lds_counter = super::by_hash::current_lowering().own_barriers.is_some();
    // Only a low mask word can name EXEC here. A lane test anywhere in
    // its support counts, regardless of polarity or other conditions.
    let first_mask = |firsts: &HashSet<Value>, mask: Option<Value>| {
        let Some(&test) = mask.and_then(|id| st.masks.get(&id)) else {
            return false;
        };
        st.bools.support(test).into_iter().any(|atom| match atom {
            Atom::Lane(id) => firsts.contains(&id),
            _ => false,
        })
    };
    // A barrier alone is not a first-lane write.
    fn writes_outside_wave(inst: &Inst) -> bool {
        let op = inst.name();
        match &inst.fields {
            Fields::Exp { .. } => true,
            _ if op.contains("store") || op.contains("atomic") => true,
            Fields::Flat { .. } => !op.starts_with("global_load_"),
            Fields::Ds { .. } => classify_lds_op(inst) == LdsAccess::StoreOrAtomic,
            _ => false,
        }
    }
    // A count may control the exit if structurisation replaced the SCC
    // test with a lane predicate. Other uniform inputs are immaterial.
    let check_exit = |b: usize, kind: &WaveFacts| {
        let Some(last) = p.blocks[b].insts.last() else {
            return Ok(());
        };
        if !last.name().starts_with("s_cbranch_scc") {
            return Ok(());
        }
        let Some(scc) = last
            .read(Reg::Scc)
            .filter(|&id| kind.read(Some(id)).dependency().is_some())
        else {
            return Ok(());
        };
        if let LaneExit::Branch { when, .. } = st.exits[b]
            && !st.bools.support(when).contains(&Atom::Uniform(scc))
        {
            return Ok(());
        }
        Err((last.machine.offset, TOTAL_AS_DATA))
    };
    // Reuse the operand scratch space across instructions and fixpoint passes.
    let mut args = Vec::new();
    let mut step = |inst: &Inst,
                    kind: &WaveFacts,
                    firsts: &mut HashSet<Value>,
                    guarded: &HashMap<Value, (usize, Bool)>,
                    active: Option<(usize, Bool)>|
     -> Result<(Wave, bool), Why> {
        let name = inst.name();
        // A same-guard use sees only the newly written lanes. Keep the stored
        // facts intact for other uses, including the old VGPR of a later write.
        let read = |v: Value| match kind.read(Some(v)) {
            Wave::Mixed if active.is_some() && guarded.get(&v) == active.as_ref() => Wave::Plain,
            k => k,
        };
        let value = |op: &Operand| {
            let register = match *op {
                Operand::Vector { reg: index, .. } => Reg::V(index),
                Operand::Scalar { code: index, .. } if index != NULL => Reg::S(index),
                _ => return None,
            };
            inst.read(register)
        };
        let (src, extra): (&[Operand], Option<&Operand>) = match &inst.fields {
            Fields::Valu(v) => (&v.src, None),
            Fields::Sop { dst, src, .. } => {
                let acc = dst
                    .as_ref()
                    .filter(|_| matches!(name, "s_addk_i32" | "s_mulk_i32"));
                (src, acc)
            }
            Fields::Buffer { data, .. }
                if name.contains("_atomic_") || name.contains("_store_") =>
            {
                (data.as_slice(), None)
            }
            Fields::Ds { data, .. } if allow_lds_counter && name == "ds_add_rtn_u32" => {
                (data, None)
            }
            _ => (&[], None),
        };
        let operands = || src.iter().chain(extra);
        // Only named operands, EXEC and the preserved part of a VGPR may
        // depend on the wave. Check indirect reads in diagnostic order.
        for &(reg, v) in &inst.reads {
            if matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                continue;
            }
            let Some(reason) = read(v).dependency() else {
                continue;
            };
            if matches!(reg, Reg::V(_)) && inst.write(reg).is_some() {
                continue;
            }
            if !operands().filter_map(value).any(|source| source == v) {
                return Err(reason);
            }
        }
        args.clear();
        args.extend(operands().map(|op| value(op).map_or(Wave::Plain, read)));
        let args = args.as_slice();
        let mask_source = || {
            src.first()
                .and_then(value)
                .is_some_and(|v| tracked_mask_word(st, v))
        };
        match (name, args) {
            ("s_ff1_i32_b64" | "s_ff1_i32_b32", _) if mask_source() => {
                return Ok((Wave::First, false));
            }
            ("s_bcnt1_i32_b64" | "s_bcnt1_i32_b32", _) if mask_source() => {
                return Ok((Wave::Total(Op::AddU), false));
            }
            ("v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32", [_, carry]) => {
                let count = match carry {
                    Wave::Prefix => Wave::Prefix,
                    Wave::Plain | Wave::Base if matches!(src[0], Operand::Scalar { .. }) => {
                        Wave::Prefix
                    }
                    Wave::Plain | Wave::Base => Wave::Plain,
                    k => return Err(k.dependency().unwrap_or(MIXED_WAVE)),
                };
                return Ok((count, false));
            }
            _ => {}
        }
        let Some(invalid) = args.iter().copied().find_map(Wave::dependency) else {
            let alu = matches!(inst.fields, Fields::Valu(_) | Fields::Sop { .. });
            let k = if alu && args.contains(&Wave::Base) {
                Wave::Base
            } else {
                Wave::Plain
            };
            return Ok((k, false));
        };
        if let ("v_cmp_eq_i32" | "v_cmp_eq_u32" | "v_cmpx_eq_i32" | "v_cmpx_eq_u32", [a, b]) =
            (name, args)
        {
            let lane = match (*a, *b) {
                (Wave::First, other) if other.dependency().is_none() => src[1],
                (other, Wave::First) if other.dependency().is_none() => src[0],
                _ => return Err(invalid),
            };
            if !matches!(lane, Operand::Vector { .. }) {
                return Err(FIRST_LANE_DATA);
            }
            let destination = if name.starts_with("v_cmpx") {
                Some(EXEC)
            } else if let Fields::Valu(v) = &inst.fields
                && let Some(Operand::Scalar { code, .. }) = v.dst
            {
                Some(code)
            } else {
                None
            };
            firsts.extend(destination.and_then(|reg| inst.write(Reg::S(reg))));
            return Ok((Wave::Plain, false));
        }

        if let [Wave::Total(op)] = args {
            // A reservation must carry the exact reduction into the matching
            // atomic. Group-shared counters require the per-program LDS rule.
            let matches_op = match name {
                "ds_add_rtn_u32" => allow_lds_counter && *op == Op::AddU,
                "buffer_atomic_add" => *op == Op::AddU,
                "buffer_atomic_umin" => *op == Op::MinU,
                "buffer_atomic_umax" => *op == Op::MaxU,
                "buffer_atomic_smin" => *op == Op::MinI,
                "buffer_atomic_smax" => *op == Op::MaxI,
                "buffer_atomic_or" => *op == Op::Or,
                "buffer_atomic_and" => *op == Op::And,
                "buffer_atomic_xor" => *op == Op::Xor,
                _ => false,
            };
            if matches_op && first_mask(firsts, inst.read(Reg::S(EXEC))) {
                return Ok((Wave::Base, true));
            }
        }
        let zero_lhs = matches!(src.first(), Some(Operand::Const(128)));
        let result = Wave::reservation_math(name, args, zero_lhs).ok_or(invalid)?;
        Ok((result, false))
    };
    let walk: Vec<_> = crate::ir::reverse_postorder(&p.blocks)
        .into_iter()
        .map(|id| (id, &p.blocks[id], super::wave::sections(p, id)))
        .collect();
    let mut pass = |kind: &mut WaveFacts,
                    firsts: &mut HashSet<Value>,
                    check: bool|
     -> Result<(), (usize, Why)> {
        // Tracks values written as plain under a specific `(block, guard)` while
        // inactive lanes retain a prior wave-dependent value.
        let mut guarded_plain: HashMap<Value, (usize, Bool)> = HashMap::new();
        for &(b, block, ref sections) in &walk {
            kind.join_inputs(block);
            for (index, inst) in block.insts.iter().enumerate() {
                if let Some(sec) = section_interior(sections, index) {
                    // Simulated shapes take precedence even for control instructions.
                    for w in inst.writes.iter().map(|&(_, value)| value) {
                        let reduction = |op, src, mask, result| match kind.read(Some(src)) {
                            Wave::Plain | Wave::Base => result,
                            // A first lane reducing its own total leaves it unchanged.
                            Wave::Total(prev) if prev == op && first_mask(firsts, Some(mask)) => {
                                result
                            }
                            _ => Wave::Mixed,
                        };
                        let result = match sec.shapes.get(&w).copied() {
                            Some(Shape::K(_)) => Wave::Plain,
                            Some(Shape::Value(v) | Shape::Masked(v, _, _)) => kind.read(Some(v)),
                            Some(Shape::Active(op, src, mask, _)) => {
                                reduction(op, src, mask, Wave::Total(op))
                            }
                            Some(Shape::Prefix(Op::AddU, src, mask, _, _)) => {
                                reduction(Op::AddU, src, mask, Wave::Prefix)
                            }
                            _ => Wave::Mixed,
                        };
                        kind.define(w, result);
                    }
                    continue;
                }
                // Scalar branches are checked against the structured exit below.
                if inst.name().starts_with("s_cbranch") {
                    continue;
                }
                let active = st.guards[b][index].map(|guard| (b, guard));
                let result = step(inst, kind, firsts, &guarded_plain, active);
                let at_instruction = |reason| (inst.machine.offset, reason);
                let fact = if check {
                    let (value, reserved) = result.map_err(at_instruction)?;
                    if !reserved
                        && !firsts.is_empty()
                        && writes_outside_wave(inst)
                        && first_mask(firsts, inst.read(Reg::S(EXEC)))
                    {
                        return Err(at_instruction(EFFECT));
                    }
                    value
                } else {
                    result.map_or(Wave::Mixed, |(value, _)| value)
                };
                kind.write_outputs(inst, fact, active, &mut guarded_plain);
            }
            if check {
                check_exit(b, kind)?;
            }
        }
        Ok(())
    };
    // A loop can refine an earlier mixed fact. Report diagnostics only after a
    // stable pass. First-lane masks are monotone, so their size is sufficient.
    const MAX_PROPAGATION_PASSES: usize = 16;
    let mut facts = WaveFacts::default();
    let mut firsts = HashSet::new();
    let mut snapshot = WaveFacts::default();
    for _ in 0..MAX_PROPAGATION_PASSES {
        snapshot.0.clone_from(&facts.0);
        let mask_count = firsts.len();
        pass(&mut facts, &mut firsts, false)?;
        if facts == snapshot && firsts.len() == mask_count {
            return pass(&mut facts, &mut firsts, true);
        }
    }
    Err((0, MIXED_WAVE))
}

/// DXIL `dx.op.barrier` flags for synthetic wave-half synchronization:
/// `SyncThreadGroup` (1) | `TGSMFence` (8).
const MEETING_MODE: u32 = 9;

/// Per-block synthetic barrier requirements for split-wave and intra-wave LDS ordering.
#[derive(Clone, Copy, Default)]
struct LdsMeeting {
    /// Emit a barrier at block entry (entered from a divergent LDS region).
    on_entry: bool,
    /// Emit a barrier before block exit (exiting into a divergent LDS region).
    on_exit: bool,
    /// At least one target divergent LDS region performs LDS writes.
    target_writes: bool,
    /// At least one target divergent LDS region performs LDS reads.
    target_reads: bool,
}

/// Synthetic LDS barriers provably redundant because no conflicting LDS access occurred
/// since the previous retained synchronization point.
#[derive(Default)]
struct LdsDeferred {
    /// Elidable per-instruction read barriers in converged blocks.
    reads: HashSet<Site>,
    /// Elidable per-instruction write/atomic barriers in converged blocks.
    stores: HashSet<Site>,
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
    dead_lds_write_min_offset: Option<u32>,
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
            if is_dead_lds_write(insn, dead_lds_write_min_offset) {
                continue;
            }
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
        // Only one divergent block with a direct skip to its join can be
        // excused. Check its shape before asking the BDD about either half.
        let ([blk], Some((low, high))) = (members.as_slice(), half_preds.as_ref()) else {
            return None;
        };
        let blk = *blk;
        let ([pred], LaneExit::Jump(join)) = (program.blocks[blk].preds.as_slice(), st.exits[blk])
        else {
            return None;
        };
        if !converged[*pred] || !converged[join] {
            return None;
        }
        targets.clear();
        push_exit_targets(st.exits[*pred], &mut targets);
        if !targets.contains(&join)
            || !low
                .iter()
                .chain(high)
                .any(|&atom| bdd_implies_atom(st, st.reach[blk], atom, &mut implies_cache))
        {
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
                if reg_reads[rep] {
                    schedule[blk].target_reads = true;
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
        stores: HashSet::new(),
        on_entry: vec![false; blk_count],
        on_exit: vec![false; blk_count],
    };
    for blk in 0..blk_count {
        eval_block(blk, dirty_entry[blk], Some(&mut elided));
    }
    elided
}

/// Plans converged-only (`once_mask`) entry/exit barriers around any divergent LDS
/// region for single-wave console shaders whose divergent blocks perform both reads
/// and writes (never placing barriers inside divergent regions).
fn plan_lds_meetings_converged_only(
    program: &Program,
    st: &Structured,
    converged: &[bool],
    dead_lds_write_min_offset: Option<u32>,
) -> Vec<LdsMeeting> {
    let blk_count = st
        .exits
        .len()
        .min(converged.len())
        .min(program.blocks.len());
    let mut dsu = RegionDsu::new(blk_count);
    let mut targets = Vec::with_capacity(2);
    for blk in 0..blk_count {
        targets.clear();
        push_exit_targets(st.exits[blk], &mut targets);
        if !converged[blk] {
            for &succ in &targets {
                if succ < blk_count && !converged[succ] {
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
            if is_dead_lds_write(insn, dead_lds_write_min_offset) {
                continue;
            }
            match classify_lds_op(insn) {
                LdsAccess::Load => reg_reads[rep] = true,
                LdsAccess::StoreOrAtomic => reg_writes[rep] = true,
                LdsAccess::Barrier | LdsAccess::Other => {}
            }
        }
    }
    let mut schedule = vec![LdsMeeting::default(); blk_count];
    for blk in 0..blk_count {
        targets.clear();
        push_exit_targets(st.exits[blk], &mut targets);
        for &succ in &targets {
            if succ >= blk_count {
                continue;
            }
            if converged[blk] && !converged[succ] {
                let rep = dsu.root(succ);
                if reg_reads[rep] || reg_writes[rep] {
                    schedule[blk].on_exit = true;
                }
                if reg_writes[rep] {
                    schedule[blk].target_writes = true;
                }
                if reg_reads[rep] {
                    schedule[blk].target_reads = true;
                }
            } else if !converged[blk] && converged[succ] {
                let rep = dsu.root(blk);
                if reg_reads[rep] || reg_writes[rep] {
                    schedule[succ].on_entry = true;
                }
            }
        }
    }
    schedule
}

/// Forward RAW (`dirty_write`) + WAR (`dirty_read`) dataflow pass identifying minimal
/// synthetic LDS barriers for single-wave console compute shaders on non-lockstep hosts
/// (e.g., NVIDIA Independent Thread Scheduling). Consecutive stores, consecutive loads,
/// and paths already separated by `s_barrier` elide redundant barriers cleanly.
fn lds_left_out_rw(
    program: &Program,
    st: &Structured,
    converged: &[bool],
    plan: Option<&[LdsMeeting]>,
    dead_lds_write_min_offset: Option<u32>,
) -> LdsDeferred {
    let blk_count = program
        .blocks
        .len()
        .min(st.exits.len())
        .min(converged.len());
    let skipped_insts: Vec<HashSet<usize>> = (0..blk_count)
        .map(|blk_id| {
            super::wave::sections(program, blk_id)
                .iter()
                .flat_map(|(&start, sec)| (start + 1)..sec.end)
                .collect()
        })
        .collect();

    // Backward reachability: a converged `on_entry` barrier is useless if no subsequent
    // LDS load or store is reachable from `blk` (e.g., shader return blocks).
    let mut lds_reachable: Vec<bool> = (0..blk_count)
        .map(|blk| {
            program.blocks[blk]
                .insts
                .iter()
                .enumerate()
                .any(|(idx, insn)| {
                    !skipped_insts[blk].contains(&idx)
                        && !is_dead_lds_write(insn, dead_lds_write_min_offset)
                        && matches!(
                            classify_lds_op(insn),
                            LdsAccess::Load | LdsAccess::StoreOrAtomic
                        )
                })
        })
        .collect();
    let mut back_targets = Vec::with_capacity(2);
    loop {
        let mut changed = false;
        for blk in (0..blk_count).rev() {
            if lds_reachable[blk] {
                continue;
            }
            back_targets.clear();
            push_exit_targets(st.exits[blk], &mut back_targets);
            if back_targets
                .iter()
                .any(|&succ| succ < blk_count && lds_reachable[succ])
            {
                lds_reachable[blk] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let eval_block = |blk: usize,
                      (mut has_write, mut has_read): (bool, bool),
                      mut record: Option<&mut LdsDeferred>|
     -> (bool, bool) {
        let meet = plan.and_then(|p| p.get(blk)).copied().unwrap_or_default();
        if meet.on_entry {
            // Re-entering converged code from a divergent LDS region: keep the entry
            // barrier whenever a divergent write must become visible before later
            // reachable reads/writes. Divergent read-only exits propagate `has_read` to
            // guard any subsequent write without adding an unnecessary barrier.
            if !has_write || !lds_reachable[blk] {
                if let Some(out) = record.as_deref_mut() {
                    out.on_entry[blk] = true;
                }
            } else {
                has_write = false;
                has_read = false;
            }
        }
        let per_inst_barriers = plan.is_none() || converged[blk];
        for (idx, insn) in program.blocks[blk].insts.iter().enumerate() {
            if is_dead_lds_write(insn, dead_lds_write_min_offset) {
                continue;
            }
            let emitted = !skipped_insts[blk].contains(&idx);
            match classify_lds_op(insn) {
                LdsAccess::StoreOrAtomic => {
                    if emitted && per_inst_barriers {
                        if !has_read {
                            if let Some(out) = record.as_deref_mut() {
                                out.stores.insert((blk, idx));
                            }
                        } else {
                            has_read = false;
                        }
                    }
                    has_write = true;
                }
                LdsAccess::Load => {
                    if emitted && per_inst_barriers {
                        if !has_write {
                            if let Some(out) = record.as_deref_mut() {
                                out.reads.insert((blk, idx));
                            }
                        } else {
                            has_write = false;
                        }
                    }
                    has_read = true;
                }
                LdsAccess::Barrier if emitted && converged[blk] => {
                    has_write = false;
                    has_read = false;
                }
                _ => {}
            }
        }
        if meet.on_exit {
            let need_exit = (meet.target_reads && has_write) || (meet.target_writes && has_read);
            if !need_exit {
                if let Some(out) = record.as_deref_mut() {
                    out.on_exit[blk] = true;
                }
            } else {
                has_write = false;
                has_read = false;
            }
        }
        (has_write, has_read)
    };

    let mut dirty_entry = vec![(false, false); blk_count];
    let mut targets = Vec::with_capacity(2);
    loop {
        let mut propagated = false;
        for blk in 0..blk_count {
            let (out_w, out_r) = eval_block(blk, dirty_entry[blk], None);
            if !(out_w || out_r) {
                continue;
            }
            targets.clear();
            push_exit_targets(st.exits[blk], &mut targets);
            for &succ in &targets {
                if succ < blk_count {
                    let prev = dirty_entry[succ];
                    let next = (prev.0 || out_w, prev.1 || out_r);
                    if next != prev {
                        dirty_entry[succ] = next;
                        propagated = true;
                    }
                }
            }
        }
        if !propagated {
            break;
        }
    }

    let mut elided = LdsDeferred {
        reads: HashSet::new(),
        stores: HashSet::new(),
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
    let mut work: Vec<_> = structured
        .guards
        .iter()
        .flatten()
        .flatten()
        .copied()
        .collect();
    for &exit in &structured.exits {
        if let LaneExit::Branch { when, .. } = exit {
            work.push(when);
        }
    }
    // Through lane-mask joins too: an edge that brings a number or a constant lane set needs
    // the lane's own bit of it.
    // shortcut: masks only selects read (`v_cndmask_b32`, carries in) are not followed; such
    // a program still stops with "a constant lane mask" or "an opaque lane mask".
    // Walk shared boolean nodes once across all roots. A phi can occur
    // in several nodes, and its inputs can lead back to the phi itself.
    let mut visited = HashSet::new();
    let mut expanded = HashSet::new();
    while let Some(test) = work.pop() {
        let Some((atom, low, high)) = structured.bools.node(test) else {
            continue;
        };
        if !visited.insert(test) {
            continue;
        }
        match atom {
            Atom::Opaque(..) | Atom::Constant(_) => return true,
            Atom::Phi(id) if expanded.insert(id) => {
                if let Some(inputs) = structured.phi_masks.get(&id) {
                    work.extend_from_slice(inputs);
                }
            }
            _ => {}
        }
        work.extend([low, high]);
    }
    false
}

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Maximum wave width reported by the host D3D12 device (`0` = unknown).
static HOST_MAX_WAVE: AtomicU32 = AtomicU32::new(0);
/// Minimum wave width reported by the host D3D12 device (`32` = default for NVIDIA/AMD/tests).
static HOST_MIN_WAVE: AtomicU32 = AtomicU32::new(32);
static HOST_IS_NVIDIA: AtomicBool = AtomicBool::new(false);
static HOST_SM62_16BIT: AtomicBool = AtomicBool::new(true);
static HOST_AMD_RDNA2: AtomicBool = AtomicBool::new(false);
static HOST_AMD_RDNA3: AtomicBool = AtomicBool::new(false);
static HOST_RADV: AtomicBool = AtomicBool::new(false);
static HOST_MIN_FILTER: AtomicBool = AtomicBool::new(true);

/// Configures NVIDIA-specific shader fast paths (kept disabled on AMD/Intel GPUs).
pub fn set_host_nvidia(enabled: bool) {
    HOST_IS_NVIDIA.store(enabled, Ordering::Relaxed);
}

/// Returns whether the host adapter is configured as NVIDIA.
#[inline]
pub fn host_is_nvidia() -> bool {
    HOST_IS_NVIDIA.load(Ordering::Relaxed)
}

/// Configures AMD RDNA 2 (`RX 6000`) / AMD safety shader workarounds.
pub fn set_host_amd_rdna2(enabled: bool) {
    HOST_AMD_RDNA2.store(enabled, Ordering::Relaxed);
}

/// Returns whether explicit AMD RDNA 2 host safety mode was set.
#[inline]
pub fn host_amd_rdna2() -> bool {
    HOST_AMD_RDNA2.load(Ordering::Relaxed)
}

/// Configures AMD RDNA 3 (`RX 7000`) conservative-rasterization / cable workarounds.
pub fn set_host_amd_rdna3(enabled: bool) {
    HOST_AMD_RDNA3.store(enabled, Ordering::Relaxed);
}

/// Returns whether explicit AMD RDNA 3 host mode was set.
#[inline]
pub fn host_amd_rdna3() -> bool {
    HOST_AMD_RDNA3.load(Ordering::Relaxed)
}

/// Configures whether the host adapter supports minimum/maximum reduction sampler filters
/// (`D3D12_FEATURE_DATA_D3D12_OPTIONS::MinMaxFiltering`, used by `C61_LEAST_TEXEL`).
pub fn set_host_min_filter(enabled: bool) {
    HOST_MIN_FILTER.store(enabled, Ordering::Relaxed);
}

/// Returns whether minimum-reduction static samplers are supported on the host adapter.
#[inline]
pub fn host_min_filter() -> bool {
    HOST_MIN_FILTER.load(Ordering::Relaxed)
}

/// Configures Linux/Proton RADV host workarounds (e.g. `0aa7934094794dbf` LDS cache).
pub fn set_host_radv(enabled: bool) {
    HOST_RADV.store(enabled, Ordering::Relaxed);
}

/// Returns whether explicit Linux/Proton RADV host mode was set.
#[inline]
pub fn host_radv() -> bool {
    HOST_RADV.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NvMeshPsCbvMode {
    Off,
    MeshOnly,
    All,
}

fn parse_nv_mesh_ps_cbv_mode(raw: Option<&str>) -> Option<NvMeshPsCbvMode> {
    let trimmed = raw?.trim();
    if trimmed == "0" || trimmed.eq_ignore_ascii_case("off") {
        Some(NvMeshPsCbvMode::Off)
    } else if trimmed.eq_ignore_ascii_case("mesh") || trimmed.eq_ignore_ascii_case("mesh-only") {
        Some(NvMeshPsCbvMode::MeshOnly)
    } else if trimmed == "1"
        || trimmed.eq_ignore_ascii_case("on")
        || trimmed.eq_ignore_ascii_case("all")
    {
        Some(NvMeshPsCbvMode::All)
    } else {
        None
    }
}

fn nv_mesh_ps_cbv_env_mode() -> Option<NvMeshPsCbvMode> {
    static ENV_MODE: std::sync::OnceLock<Option<NvMeshPsCbvMode>> = std::sync::OnceLock::new();
    *ENV_MODE.get_or_init(|| {
        parse_nv_mesh_ps_cbv_mode(crate::env_var("PEGASUS_NV_MESH_PS_CBV_FIX").ok().as_deref())
    })
}

/// Returns the active NVIDIA mesh-PS CBV fix mode tag for shader cache keys and
/// variant selection: `0` = Off, `1` = MeshOnly (default on NVIDIA), `2` = All.
#[inline]
pub fn nv_mesh_ps_cbv_mode_tag() -> u8 {
    match nv_mesh_ps_cbv_env_mode() {
        Some(NvMeshPsCbvMode::Off) => 0,
        Some(NvMeshPsCbvMode::All) => 2,
        Some(NvMeshPsCbvMode::MeshOnly) | None => u8::from(host_is_nvidia()),
    }
}

/// Returns whether the NVIDIA mesh-pipeline pixel-shader CBV row-offset guard (`USER_ZERO`)
/// is active for the current translation (`PEGASUS_NV_MESH_PS_CBV_FIX=0|1|mesh|all`).
/// Defaults to `MeshOnly` on NVIDIA (instrumenting only pixel shaders paired with mesh
/// shaders) and `Off` on non-NVIDIA hosts.
#[inline]
pub fn nv_mesh_ps_cbv_fix() -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_NV_MESH_PS_CBV_FIX.get() {
        return forced;
    }
    match nv_mesh_ps_cbv_env_mode() {
        Some(NvMeshPsCbvMode::Off) => false,
        Some(NvMeshPsCbvMode::All) => true,
        Some(NvMeshPsCbvMode::MeshOnly) | None => host_is_nvidia() && MESH_PS_PAIRED.get(),
    }
}

/// Returns whether AMD RDNA 2 / AMD post-opt heap clamp & plain boolean branch lowering
/// are active (`PEGASUS_AMD_RDNA2_SAFE=0|1`; defaults to `host_amd_rdna2() || !host_is_nvidia()`).
#[inline]
pub fn amd_rdna2_safe() -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_AMD_RDNA2_SAFE.get() {
        return forced;
    }
    static ENV_FLAG: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let env = *ENV_FLAG.get_or_init(|| {
        let raw = crate::env_var("PEGASUS_AMD_RDNA2_SAFE").ok()?;
        let t = raw.trim();
        if t == "0" || t.eq_ignore_ascii_case("off") {
            Some(false)
        } else if t == "1" || t.eq_ignore_ascii_case("on") {
            Some(true)
        } else {
            None
        }
    });
    env.unwrap_or_else(|| host_amd_rdna2() || !host_is_nvidia())
}

/// Returns whether the Linux/Proton RADV & AMD `0aa7934094794dbf` 4,096-dword `groupshared`
/// animation-graph cache is active (`PEGASUS_HOST_RADV=0|1`; defaults to `host_radv() || !host_is_nvidia()`).
#[inline]
pub fn radv_anim_cache() -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_RADV_ANIM_CACHE.get() {
        return forced;
    }
    static ENV_FLAG: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let env = *ENV_FLAG.get_or_init(|| {
        let raw = crate::env_var("PEGASUS_HOST_RADV").ok()?;
        let t = raw.trim();
        if t == "0" || t.eq_ignore_ascii_case("off") {
            Some(false)
        } else if t == "1" || t.eq_ignore_ascii_case("on") {
            Some(true)
        } else {
            None
        }
    });
    env.unwrap_or_else(|| host_radv() || !host_is_nvidia())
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
    static TEST_NV_MESH_PS_CBV_FIX: Cell<Option<bool>> = const { Cell::new(None) };
    static TEST_AMD_RDNA2_SAFE: Cell<Option<bool>> = const { Cell::new(None) };
    static TEST_RADV_ANIM_CACHE: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn with_nv_mesh_ps_cbv_fix<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_NV_MESH_PS_CBV_FIX.set(self.0);
        }
    }
    let prev = TEST_NV_MESH_PS_CBV_FIX.replace(Some(enabled));
    let _reset = Reset(prev);
    f()
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn with_amd_rdna2_safe<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_AMD_RDNA2_SAFE.set(self.0);
        }
    }
    let prev = TEST_AMD_RDNA2_SAFE.replace(Some(enabled));
    let _reset = Reset(prev);
    f()
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn with_radv_anim_cache<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_RADV_ANIM_CACHE.set(self.0);
        }
    }
    let prev = TEST_RADV_ANIM_CACHE.replace(Some(enabled));
    let _reset = Reset(prev);
    f()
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
    let cleaned = raw.trim();
    if cleaned == "0" || cleaned.eq_ignore_ascii_case("off") {
        Some(0u32)
    } else if cleaned == "1" || cleaned.eq_ignore_ascii_case("on") {
        Some(HOST_FLOAT_DEFAULT)
    } else if let Some(hex) = cleaned
        .strip_prefix("0x")
        .or_else(|| cleaned.strip_prefix("0X"))
    {
        u32::from_str_radix(hex, 16)
            .ok()
            .map(|v| v & HOST_FLOAT_ALL)
    } else {
        cleaned.parse::<u32>().ok().map(|v| v & HOST_FLOAT_ALL)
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

/// Records the host adapter's `WaveLaneCountMin` (`< 32` on Intel Arc Alchemist/Battlemage,
/// where the driver may choose `SIMD8`/`SIMD16` unless DXIL declares `WaveSize(32)`).
pub fn set_host_min_wave(lanes: u32) {
    HOST_MIN_WAVE.store(lanes, Ordering::Relaxed);
}

/// Returns the host adapter's `WaveLaneCountMin` (defaults to `32`).
#[inline]
pub fn host_min_wave() -> u32 {
    HOST_MIN_WAVE.load(Ordering::Relaxed)
}

/// Returns `true` strictly when translation targets Wave32 (`host_uses_wave32()`) AND the host
/// adapter advertises sub-32 wave execution (`0 < WaveLaneCountMin < 32`, i.e. Intel Arc
/// Alchemist `8..32` and Battlemage `16..32`). Always `false` on NVIDIA (`32..32`) and AMD (`32..64`).
#[inline]
pub fn host_needs_wave32_pin() -> bool {
    let min = host_min_wave();
    host_uses_wave32() && min > 0 && min < 32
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
    static MESH_PS_PAIRED: Cell<bool> = const { Cell::new(false) };
    static MESH_TRIM_MASK: RefCell<Option<super::PixelInputMask>> = const { RefCell::new(None) };
}

/// Runs `body` marking the current pixel shader as paired with a mesh shader for
/// [`nv_mesh_ps_cbv_fix`].
pub(super) fn with_mesh_ps_paired<R>(body: impl FnOnce() -> R) -> R {
    let _guard = CellBoolGuard::enter(&MESH_PS_PAIRED, true);
    body()
}

/// Runs `body` supplying a paired pixel shader's input mask for Compiler 4.1 mesh
/// output signature trimming (`C41_MESH_TRIM`).
pub(super) fn with_mesh_trim<R>(mask: super::PixelInputMask, body: impl FnOnce() -> R) -> R {
    struct Reset(Option<super::PixelInputMask>);
    impl Drop for Reset {
        fn drop(&mut self) {
            MESH_TRIM_MASK.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }
    let prev = MESH_TRIM_MASK.with(|slot| slot.borrow_mut().replace(mask));
    let _reset = Reset(prev);
    body()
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
    let reads_numeric_mask = |op: &Operand| {
        let Operand::Scalar { code, .. } = *op else {
            return false;
        };
        code != NULL
            && i.read(Reg::S(code))
                .is_some_and(|v| tracked_mask_word(st, v))
    };
    match &i.fields {
        Fields::Sop { src, .. } => {
            // A scalar mask producer consumes its arguments as masks.
            let produces_mask = i
                .writes
                .iter()
                .any(|&(reg, id)| matches!(reg, Reg::S(_)) && tracked_mask_word(st, id));
            !produces_mask && src.iter().any(reads_numeric_mask)
        }
        Fields::Valu(v) => {
            i.name() != "v_cndmask_b32"
                && !i.name().contains("_co_ci_")
                && v.src.iter().any(reads_numeric_mask)
        }
        _ => false,
    }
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
    // Index once. Equal columns retain signature order when choosing a lead.
    let mut rows: Vec<_> = elements
        .iter()
        .filter_map(|e| Some((u8::try_from(e.row?).ok()?, e.col, e.cols)))
        .collect();
    rows.sort_by_key(|&(row, col, _)| (row, col));
    let mut keys = packs.to_vec();
    keys.sort_unstable();
    keys.dedup_by_key(|p| p.0);

    let mut layout = Vec::with_capacity(keys.len());
    let mut spill = Vec::new();
    for (first, second) in keys {
        let mut fields = Vec::new();
        let mut next = 0;
        for row in [Some(first), second].into_iter().flatten() {
            let start = rows.partition_point(|e| e.0 < row);
            let mut group = rows[start..].iter().take_while(|e| e.0 == row);
            // A missing first row leaves the whole parameter available for spill.
            let Some(&(_, col, cols)) = group.next() else {
                break;
            };
            fields.push((next, row, col, cols));
            next += cols.div_ceil(2);
            spill.extend(group.copied());
        }
        layout.push((first, fields));
    }

    spill.sort_unstable();
    for (row, col, cols) in spill {
        for (_, fields) in &mut layout {
            let next = fields.last().map_or(0, |&(d, _, _, n)| d + n.div_ceil(2));
            if next + cols.div_ceil(2) <= 4 {
                fields.push((next, row, col, cols));
                break;
            }
        }
    }
    layout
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
    let rows = packed_layout(elements, packs);
    let slot = rows.binary_search_by_key(&a, |&(first, _)| first).ok()?;
    // Stop at padding before the next field, including the unused half
    // after an odd-width row. Avoid evaluating later column arithmetic.
    for &(word, row, col, width) in &rows[slot].1 {
        match h.checked_sub(2 * word) {
            Some(offset) if offset < width => return Some((row, col + offset)),
            Some(_) => continue,
            None => break,
        }
    }
    None
}

/// The pixel inputs packing two 16-bit rows per dword, as (first row,
/// second row) ([`packed_layout`]).
fn input_packs(io: &StageIo, inputs: &[SigElement]) -> Vec<(u8, Option<u8>)> {
    let entries = match io {
        StageIo::Ps { inputs, .. } => inputs.as_slice(),
        _ => return Vec::new(),
    };
    let partners = half_input_partners(entries, inputs);
    entries
        .iter()
        .filter(|entry| entry.fp16 && entry.pack2)
        .map(|entry| {
            let row = entry.row;
            let partner = (entry.row2 != row)
                .then_some(entry.row2)
                .or_else(|| partners.get(&row).copied());
            (row, partner)
        })
        .collect()
}

/// Visit unclaimed half rows once in ascending order. Both producers and consumers
/// request partners in row order, so a skipped row cannot satisfy a later request.
fn free_half_rows(
    elements: &[SigElement],
    claimed: impl Iterator<Item = u8>,
) -> impl Iterator<Item = u8> {
    let mut available = [false; 256];
    for e in elements.iter().filter(|e| e.half && e.kind == 0) {
        if let Some(row) = e.row.and_then(|r| u8::try_from(r).ok()) {
            available[usize::from(row)] = true;
        }
    }
    for row in claimed {
        available[usize::from(row)] = false;
    }
    (0..=u8::MAX).filter(move |&row| available[usize::from(row)])
}

/// Vertex or mesh outputs of 16-bit values (see [`Lower::half_outputs`]):
/// a packed row's partner is the next 16-bit row of the signature that no
/// output entry names, taken in row order.
fn half_outputs(io: &StageIo, outputs: &[SigElement]) -> HalfOutputMap {
    let entries = match io {
        StageIo::Vs { outputs, .. } | StageIo::Ms(crate::native::MeshIo { outputs, .. }) => outputs,
        StageIo::None | StageIo::Cs(_) | StageIo::Ps { .. } => return HalfOutputMap::default(),
    };
    let vertices = entries.iter().filter(|e| e.param & 0x80 == 0);
    let mut halves: Vec<_> = vertices.clone().filter(|e| e.fp16).collect();
    if halves.is_empty() {
        return HalfOutputMap::default();
    }
    let mut free = free_half_rows(outputs, vertices.map(|e| e.row));
    halves.sort_by_key(|e| e.row);
    let mut result =
        HalfOutputMap::with_capacity_and_hasher(halves.len(), FxBuildHasher::default());
    for entry in halves {
        let partner = if entry.pack2 {
            free.find(|&row| row > entry.row)
        } else {
            None
        };
        result.insert(entry.row, (entry.pack2, partner));
    }
    result
}

/// True when `inst` is a pure LDS write (`ds_write*`, no register outputs) at or above
/// `min_off` that is provably unreadable after BVH walk removal.
fn is_dead_lds_write(inst: &Inst, min_off: Option<u32>) -> bool {
    let Some(min_off) = min_off else {
        return false;
    };
    let name = inst.name();
    if !name.starts_with("ds_write") || !inst.writes.is_empty() {
        return false;
    }
    let Fields::Ds {
        offset0,
        offset1,
        gds: false,
        ..
    } = &inst.fields
    else {
        return false;
    };
    if min_off == 0 {
        return true;
    }
    if name == "ds_write_b32" {
        let off = u32::from(*offset0) | (u32::from(*offset1) << 8);
        return off >= min_off;
    }
    false
}

/// Decodes an RDNA2 inline/literal integer constant operand to its `u32` value.
fn decode_lds_u32_const(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some((192i32 - i32::from(c)) as u32),
        Operand::Literal(v) => Some(v),
        _ => None,
    }
}

/// Finds the latest instruction before `before_idx` in `blk` that writes `Reg::V(reg)`.
fn prev_vgpr_def(blk: &crate::ir::Block, before_idx: usize, reg: u8) -> Option<(usize, &Inst)> {
    (0..before_idx).rev().find_map(|idx| {
        let insn = &blk.insts[idx];
        insn.write(Reg::V(reg)).map(|_| (idx, insn))
    })
}

/// Analyzes remaining LDS instructions after ray-site substitution (when `lds_init` is absent)
/// to compact dead BVH-stack LDS allocation:
/// - Returns `Some((0, 0))` when zero LDS readers/atomics remain (every remaining `ds_write*`
///   is write-only dead scratch, dropping Wave32 LDS to `0 B` and Wave64-on-Wave32 to `<= 12 B`).
/// - Returns `Some((max_read_end.div_ceil(4), max_read_end))` when every surviving LDS reader
///   is a statically bounded `ds_read_b32` below `max_read_end` and every `ds_write*` at or above
///   `max_read_end` is a bounded-lane-offset `ds_write_b32` (`v_lshlrev_b32 2, v_mbcnt_*` <= 252)
///   that cannot wrap below `max_read_end`.
fn analyze_post_ray_lds_compaction(p: &Program) -> Option<(u32, u32)> {
    let mut readers: Vec<(usize, usize)> = Vec::new();
    let mut writes: Vec<(usize, usize)> = Vec::new();
    for (b_idx, blk) in p.blocks.iter().enumerate() {
        for (i_idx, inst) in blk.insts.iter().enumerate() {
            let name = inst.name();
            match &inst.fields {
                Fields::Ds { gds: true, .. } => return None,
                Fields::Ds { .. } if name.starts_with("ds_swizzle") || name.contains("permute") => {
                }
                Fields::Ds { .. } if name.starts_with("ds_write") && inst.writes.is_empty() => {
                    writes.push((b_idx, i_idx));
                }
                Fields::Ds { .. } => readers.push((b_idx, i_idx)),
                Fields::Buffer { lds: true, .. } | Fields::Flat { lds: true, .. } => return None,
                _ => {}
            }
        }
    }
    if readers.is_empty() {
        return Some((0, 0));
    }

    // Bounded-read case (e.g. `4e816e1e`: 1-dword real LDS at offset 0 + dead BVH stack at offset 4).
    let mut max_read_end = 0u32;
    for &(rb, ri) in &readers {
        let blk = &p.blocks[rb];
        let inst = &blk.insts[ri];
        if inst.name() != "ds_read_b32" {
            return None;
        }
        let Fields::Ds {
            addr:
                Some(Operand::Vector {
                    reg: addr_v,
                    dwords: 1,
                }),
            offset0,
            offset1: 0,
            gds: false,
            ..
        } = &inst.fields
        else {
            return None;
        };
        let (_, def) = prev_vgpr_def(blk, ri, *addr_v)?;
        let Fields::Valu(v) = &def.fields else {
            return None;
        };
        if def.name() != "v_mov_b32" {
            return None;
        }
        let base = v.src.first().and_then(decode_lds_u32_const)?;
        let end = base.checked_add(u32::from(*offset0))?.checked_add(4)?;
        max_read_end = max_read_end.max(end);
    }

    let mut has_dead_high_write = false;
    for &(wb, wi) in &writes {
        let blk = &p.blocks[wb];
        let inst = &blk.insts[wi];
        let Fields::Ds {
            addr,
            offset0,
            offset1,
            gds: false,
            ..
        } = &inst.fields
        else {
            return None;
        };
        let off = u32::from(*offset0) | (u32::from(*offset1) << 8);
        if off < max_read_end {
            continue;
        }
        if inst.name() != "ds_write_b32" || off > u32::MAX - 256 {
            return None;
        }
        let Some(Operand::Vector {
            reg: addr_v,
            dwords: 1,
        }) = addr
        else {
            return None;
        };
        let (shl_idx, shl_def) = prev_vgpr_def(blk, wi, *addr_v)?;
        let Fields::Valu(sv) = &shl_def.fields else {
            return None;
        };
        if shl_def.name() != "v_lshlrev_b32"
            || sv.src.first().and_then(decode_lds_u32_const) != Some(2)
        {
            return None;
        }
        let Some(Operand::Vector {
            reg: lane_v,
            dwords: 1,
        }) = sv.src.get(1)
        else {
            return None;
        };
        let (_, lane_def) = prev_vgpr_def(blk, shl_idx, *lane_v)?;
        if !lane_def.name().starts_with("v_mbcnt_") {
            return None;
        }
        has_dead_high_write = true;
    }

    if has_dead_high_write {
        Some((max_read_end.div_ceil(4), max_read_end))
    } else {
        None
    }
}

/// Pixel inputs packing two 16-bit rows per dword whose second row the
/// metadata leaves out (`row2` = `row`): as for outputs
/// ([`half_outputs`]), the next 16-bit row of the signature that no input
/// entry names, taken in row order (rows the metadata does give are taken
/// first).
fn half_input_partners(
    entries: &[crate::native::PsInput],
    inputs: &[SigElement],
) -> HashMap<u8, u8> {
    let packed = entries.iter().filter(|e| e.fp16 && e.pack2);
    let mut missing: Vec<_> = packed
        .clone()
        .filter(|e| e.row == e.row2)
        .map(|e| e.row)
        .collect();
    if missing.is_empty() {
        return HashMap::new();
    }
    let named = entries.iter().map(|e| e.row);
    let explicit = packed.map(|e| e.row2);
    let mut free = free_half_rows(inputs, named.chain(explicit));
    missing.sort_unstable();
    missing
        .into_iter()
        .filter_map(|row| Some((row, free.find(|&other| other > row)?)))
        .collect()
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

#[cfg(test)]
mod lowering_contract_tests {
    use super::*;

    fn scalar_move_program() -> Program {
        // v_mov_b32 v0, s0 followed by s_endpgm.
        let code: Vec<_> = [0x7e00_0200u32, 0xbf81_0000]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        crate::ir::build(&code, false, 4).unwrap()
    }

    #[test]
    fn mask_words_require_uniformity_proof_when_read_as_data() {
        let program = scalar_move_program();
        let mut st = crate::structure::structure(&program).unwrap();
        let mov = &program.blocks[0].insts[0];
        let source = mov.read(Reg::S(0)).unwrap();
        let output = mov.write(Reg::V(0)).unwrap();
        let check = |st: &Structured, masked: bool| {
            assert_eq!(reads_mask_as_data(st, mov), masked);
            assert_eq!(
                lane_uniform(&program, st, &[true]).contains(&output),
                !masked
            );
        };
        check(&st, false);
        st.masks.insert(source, Bool::TRUE);
        check(&st, true);
        st.masks.clear();
        st.highs.insert(source, Value(99));
        check(&st, true);
    }

    #[test]
    fn wave_facts_for_partial_writes_keep_the_guard_and_forget_plain_values() {
        let mut program = scalar_move_program();
        let mov = &mut program.blocks[0].insts[0];
        let before = Value(40);
        let after = Value(41);
        mov.reads = vec![(Reg::V(0), before)];
        mov.writes = vec![(Reg::V(0), after)];
        let mut facts = WaveFacts::default();
        let mut guarded = HashMap::new();
        let site = (2, Bool::TRUE);
        facts.define(before, Wave::Prefix);
        facts.write_outputs(mov, Wave::Plain, Some(site), &mut guarded);
        assert_eq!(facts.read(Some(after)), Wave::Mixed);
        assert_eq!(guarded.get(&after), Some(&site));
        facts.write_outputs(mov, Wave::Plain, None, &mut guarded);
        assert!(!facts.0.contains_key(&after));
        assert_eq!(facts.read(Some(after)), Wave::Plain);
        assert_eq!(facts.read(None), Wave::Plain);
    }

    #[test]
    fn wave_markers_stay_outside_the_simulated_interval() {
        let section = super::super::wave::Section {
            end: 6,
            shapes: HashMap::new(),
        };
        let sections = HashMap::from([(4, section)]);
        assert_eq!(
            [3, 4, 5, 6, 7].map(|i| section_interior(&sections, i).is_some()),
            [false, false, true, false, false]
        );
    }

    #[test]
    fn group_dimensions_ignore_repetitions_and_unrelated_inputs() {
        let x = (Value(1), Input::GroupId(0));
        let y = (Value(2), Input::GroupId(1));
        let z = (Value(3), Input::GroupId(2));
        let thread = (Value(4), Input::ThreadIdInGroup(2));
        assert!(!reads_group_x_only(&[]));
        assert!(!reads_group_x_only(&[thread]));
        assert!(reads_group_x_only(&[thread, x, x]));
        assert!(!reads_group_x_only(&[y, x]));
        assert!(!reads_group_x_only(&[x, thread, z]));
    }

    #[test]
    fn global_access_widths_and_address_error_precedence() {
        for (suffix, count) in [("dword", 1), ("dwordx2", 2), ("dwordx3", 3), ("dwordx4", 4)] {
            assert_eq!(global_word_count(suffix), Some(count));
        }
        for suffix in ["dwordx1", "dwordx8", "ushort", "sbyte", ""] {
            assert_eq!(global_word_count(suffix), None);
        }
        assert_eq!(global_atomic_code("global_atomic_sub"), Ok(Some(0)));
        assert_eq!(global_atomic_code("global_atomic_fmax"), Ok(None));
        assert_eq!(
            global_atomic_code("global_atomic_x"),
            Err("global_atomic_x")
        );
        let address = Some(Operand::Vector { reg: 3, dwords: 2 });
        let scalar = Some(Operand::Scalar { code: 2, dwords: 2 });
        let null = Some(Operand::Scalar {
            code: NULL,
            dwords: 1,
        });
        assert_eq!(global_address_pair(false, None, address), Ok(3));
        assert_eq!(global_address_pair(false, null, address), Ok(3));
        assert_eq!(
            global_address_pair(false, None, scalar),
            Err("a global address not in VGPRs")
        );
        for (lds, base) in [(true, None), (true, null), (false, scalar), (true, scalar)] {
            assert_eq!(
                global_address_pair(lds, base, None),
                Err("a global address with a scalar base")
            );
        }
    }

    #[test]
    fn explicit_partner_rows_are_reserved_before_inference() {
        let input = |row, row2| crate::native::PsInput {
            usage: Usage::Generic,
            row,
            row2,
            mask: 1,
            attr: 0,
            flat: false,
            fp16: true,
            pack2: true,
        };
        let io = StageIo::Ps {
            inputs: vec![input(3, 3), input(0, 1), input(2, 2)],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        };
        let sig = (0..6)
            .map(|row| SigElement {
                name: "TEXCOORD".into(),
                index: row,
                row: Some(row),
                col: 0,
                cols: 1,
                kind: 0,
                comp: 9,
                interp: 0,
                usage: 1,
                half: true,
            })
            .collect::<Vec<_>>();
        assert!(input_packs(&StageIo::None, &sig).is_empty());
        let packs = input_packs(&io, &sig);
        assert_eq!(packs, [(3, Some(5)), (0, Some(1)), (2, Some(4))]);
        assert_eq!(packed_half(&sig, &packs, 2, 0), Some((2, 0)));
        assert_eq!(packed_half(&sig, &packs, 2, 1), None);
        assert_eq!(packed_half(&sig, &packs, 2, 2), Some((4, 0)));
    }

    #[test]
    fn early_alu_validation_and_wave_vote_metadata() {
        let p = scalar_move_program();
        let st = crate::structure::structure(&p).unwrap();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: p.vgprs,
            io: StageIo::Cs(crate::native::ComputeIo {
                rsrc2: 1 << 7,
                threads: [32, 1, 1],
            }),
            code: vec![],
            layout: vec![],
            used: vec![],
        };
        let io = crate::io::raise(&p, &native).unwrap();
        let res = crate::resource::track(&p, &[], native.stage, Some(&st)).unwrap();
        let x = Parts {
            p: &p,
            st: &st,
            native: &native,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
            rts_samplers: vec![],
        };
        let shared = SharedAnalysis::build(&x);
        let (bad, pending) = (FxMap::default(), BlockIdxSet::default());
        let mut lower = Lower::new(&x, &shared, &bad, &pending, &pending, &pending);
        let mut mov = p.blocks[0].insts[0].clone();
        let reg = Reg::V(0);
        mov.reads = vec![(reg, Value(77))];
        let word = lower.s.m.i32(1);
        assert_eq!(
            lower.merge_lds_half(&mov, reg, word, true),
            Err("a value defined after its use")
        );
        mov.reads.clear();
        assert!(lower.merge_lds_half(&mov, reg, word, false).is_ok());
        let Fields::Valu(fields) = &mut mov.fields else {
            panic!()
        };
        fields.src = vec![Operand::Const(128)];
        fields.neg = 1;
        fields.clamp = true;
        assert_eq!(lower.src(&mov, 0), Err("integer operand modifiers"));
        assert_eq!(lower.src(&mov, 1), Err("a missing operand"));
        assert_eq!(
            lower.write_i(&mov, word, None),
            Err("integer output modifiers")
        );
        let float = lower.fsrc(&mov, 0).unwrap();
        lower.write_f(&mov, float, None).unwrap();
        let Fields::Valu(fields) = &mut mov.fields else {
            panic!()
        };
        fields.neg = 0;
        fields.clamp = false;
        let source = lower.src(&mov, 0).unwrap();
        lower.write_i(&mov, source, None).unwrap();
        mov.fields = Fields::Sopp { imm: 0 };
        assert!(std::panic::catch_unwind(|| Lower::valu_fields(&mov.fields)).is_err());

        let entry = lower.s.entry;
        let bit = lower.s.m.bool(true);
        for (any, opcode) in [(true, 113), (false, 114)] {
            lower.s.flags &= !flags::WAVE_OPS;
            let vote = lower.wave_vote(entry, any, bit);
            assert_ne!(lower.s.flags & flags::WAVE_OPS, 0);
            assert_eq!(lower.s.m.block_dx_ops(entry).last(), Some(&(vote, opcode)));
        }
    }
}

/// How much of the console lane numbering compute needs. Once a lane
/// operation is found, only a split host needs to keep looking for an
/// operation that could communicate between the two halves.
#[derive(PartialEq, Eq)]
enum ComputeLaneUse {
    Independent,
    Indexed,
    CrossHalf,
}

fn compute_lane_use(x: &Parts, split_host: bool) -> ComputeLaneUse {
    use ComputeLaneUse::*;
    if !x.st.wide.is_empty() {
        return CrossHalf;
    }
    let mut usage = Independent;
    for inst in x.p.blocks.iter().flat_map(|block| &block.insts) {
        let op = inst.name();
        if op.starts_with("v_mbcnt")
            || matches!(op, "v_readlane_b32" | "v_writelane_b32")
            || op.starts_with("ds_permute")
            || reads_mask_as_data(x.st, inst)
        {
            return CrossHalf;
        }
        // In particular, ds_bpermute by itself does not require exchange.
        if usage == Independent
            && (implicit_derivatives(op)
                || op.starts_with("ds_swizzle")
                || op.contains("permute")
                || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some()))
        {
            if !split_host {
                return Indexed;
            }
            usage = Indexed;
        }
    }
    if lane_constant_masks(x.st) {
        CrossHalf
    } else {
        usage
    }
}

/// None selects the floating-point retry loop. Unsupported names must
/// fail before emitting a guard or touching the atomic operand.
fn global_atomic_code(name: Why) -> Result<Option<u32>, Why> {
    match name {
        "global_atomic_add" | "global_atomic_sub" => Ok(Some(0)),
        "global_atomic_and" => Ok(Some(1)),
        "global_atomic_or" => Ok(Some(2)),
        "global_atomic_xor" => Ok(Some(3)),
        "global_atomic_smin" => Ok(Some(4)),
        "global_atomic_smax" => Ok(Some(5)),
        "global_atomic_umin" => Ok(Some(6)),
        "global_atomic_umax" => Ok(Some(7)),
        "global_atomic_swap" => Ok(Some(8)),
        "global_atomic_fmin" | "global_atomic_fmax" => Ok(None),
        _ => Err(name),
    }
}

fn reads_group_x_only(inputs: &[(Value, Input)]) -> bool {
    let mut x = false;
    for &(_, input) in inputs {
        match input {
            Input::GroupId(0) => x = true,
            Input::GroupId(1 | 2) => return false,
            _ => {}
        }
    }
    x
}

fn global_word_count(size: &str) -> Option<u8> {
    match size {
        "dword" => Some(1),
        "dwordx2" => Some(2),
        "dwordx3" => Some(3),
        "dwordx4" => Some(4),
        _ => None,
    }
}

fn vector_base(op: Operand) -> Option<u8> {
    match op {
        Operand::Vector { reg, .. } => Some(reg),
        _ => None,
    }
}

fn global_address_pair(
    lds: bool,
    scalar: Option<Operand>,
    address: Option<Operand>,
) -> Result<u8, Why> {
    // Routing to LDS and addressing through an SGPR are both outside this
    // path. Preserve the public diagnostic and reject either before the VGPR.
    let has_base = !matches!(scalar, None | Some(Operand::Scalar { code: NULL, .. }));
    match (lds, has_base) {
        (false, false) => address
            .and_then(vector_base)
            .ok_or("a global address not in VGPRs"),
        _ => Err("a global address with a scalar base"),
    }
}

/// Reserve contiguous scratch after the shader's own LDS. Only stripped
/// branches use saturating growth and are accounted for separately.
fn reserve_lds_words(used: &mut u32, count: u32) -> u32 {
    let base = *used;
    *used += count;
    base
}

impl<'a> Lower<'a> {
    fn new(
        x: &'a Parts<'a>,
        invariant: &'a SharedAnalysis<'a>,
        bad: &'a FxMap<Value, Why>,
        group_ask: &'a BlockIdxSet,
        lockstep_loops: &'a BlockIdxSet,
        wavewise_ask: &'a BlockIdxSet,
    ) -> Lower<'a> {
        let p = x.p;
        let (pixel, mask_data) = match x.native.stage {
            HwStage::Cs => (false, MaskData::Console),
            HwStage::Ps => (true, MaskData::Host),
            HwStage::Vs => (false, MaskData::Host),
            HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs | HwStage::Ms => {
                (false, MaskData::None)
            }
        };
        let mut s = Shader::new(pixel);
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
            s.flags |= flags::EARLY_DEPTH;
        }
        let lowering_cfg = super::by_hash::current_lowering();
        s.ordered_views = lowering_cfg.ordered_views;
        let mut console_lanes = false;
        let mut split_lds = false;
        let mut intra_wave_lds_divergent = false;
        let mut dead_lds_write_min_offset: Option<u32> = None;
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
            if let Some(ray_sites) = p.ray_sites.as_deref() {
                if let Some(init) = &ray_sites.lds_init {
                    s.lds_dwords = s.lds_dwords.max(init.start_dword + init.count_dwords);
                } else if let Some((compacted_dwords, min_dead_off)) =
                    analyze_post_ray_lds_compaction(p)
                {
                    s.lds_dwords = s.lds_dwords.min(compacted_dwords);
                    dead_lds_write_min_offset = Some(min_dead_off);
                }
            }
            let use_own_barriers = lowering_cfg.own_barriers.is_some() && LOCAL_WAVES.get();
            let native_width = if x.native.wave64 { 64 } else { 32 };
            let split_host = x.native.wave64 && host_uses_wave32();
            let usage = compute_lane_use(x, split_host);
            console_lanes = usage != ComputeLaneUse::Independent;
            let group = cs_io.threads.iter().product::<u32>();
            // Even after splitting, the single-wave test is against the console width.
            let needs_width = |lds| console_lanes || (group <= native_width && lds != 0);
            let mut wave = native_width;
            // Wave32-capped hosts (e.g. NVIDIA) reject `WaveSize(64)`: run wave64 compute
            // shaders in wave32 either natively when cross-lane ops stay within 32-lane halves
            // or via LDS half-wave exchange + synthetic barriers when crossing halves.
            if split_host && needs_width(s.lds_dwords) {
                let crosses = usage == ComputeLaneUse::CrossHalf;
                let has_split_lds = group > 32 && s.lds_dwords != 0;
                if !crosses && !has_split_lds {
                    wave = 32;
                } else {
                    let uncovered_lds = |mask: &[bool], b: usize| {
                        mask.get(b) != Some(&true)
                            && p.blocks[b].insts.iter().any(|inst| {
                                // The scheduler also classifies flat/buffer writes. Only
                                // DS accesses require convergence in this check.
                                matches!(inst.fields, Fields::Ds { .. })
                                    && classify_lds_op(inst) != LdsAccess::Other
                                    && !is_dead_lds_write(inst, dead_lds_write_min_offset)
                            })
                    };
                    if lowering_cfg.alike {
                        alike_info = super::alike::find(p, x.st, &x.res.waterfall.reads);
                    }
                    let converged_opt = match &alike_info {
                        Some(info) => Some(info.all.clone()),
                        None => invariant.converged_blocks(x.st).map(|slice| slice.to_vec()),
                    };
                    if let Some(converged) = converged_opt {
                        let all_lds_inside =
                            |mask: &[bool]| !(0..p.blocks.len()).any(|b| uncovered_lds(mask, b));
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
                            if let Some(plan) = plan_lds_meetings(
                                p,
                                x.st,
                                &once_mask,
                                lane_v,
                                dead_lds_write_min_offset,
                            ) {
                                lds_meet_plan = Some((once_mask, plan));
                                lds_safe = true;
                            } else if !lds_safe
                                && let Some(plan) = plan_lds_meetings(
                                    p,
                                    x.st,
                                    &converged,
                                    lane_v,
                                    dead_lds_write_min_offset,
                                )
                            {
                                lds_meet_plan = Some((converged.clone(), plan));
                                lds_safe = true;
                            }
                        }
                        if !lds_safe && !use_own_barriers {
                            request_convergence(
                                (0..p.blocks.len()).filter(|&b| uncovered_lds(&converged, b)),
                            );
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
                            if usage == ComputeLaneUse::CrossHalf {
                                let waves = group.div_ceil(64);
                                let pair_words = if use_own_barriers { 0 } else { 2 * waves };
                                let base = reserve_lds_words(&mut s.lds_dwords, pair_words);
                                exchange = Some((base, group <= 32, converged));
                                if lowering_cfg.batch && group > 32 {
                                    let peak = p
                                        .blocks
                                        .iter()
                                        .map(|block| {
                                            block
                                                .insts
                                                .iter()
                                                .filter(|op| op.name() == "v_readlane_b32")
                                                .count()
                                        })
                                        .max()
                                        .unwrap_or(0);
                                    if peak > 1 {
                                        let slots = peak as u32;
                                        let base =
                                            reserve_lds_words(&mut s.lds_dwords, slots * waves);
                                        readlane_batch = Some((base, slots));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            halves = (wave < native_width).then(|| reserve_lds_words(&mut s.lds_dwords, 1));
            // Single-wave console compute shaders (`group <= native_width`, e.g., RDNA2
            // Wave32 groups `[2,2,8]`, `[4,8,1]`, `[8,4,1]`, `[32,1,1]`) rely on hardware
            // SIMD lockstep and omit `s_barrier` between intra-wave LDS writes and reads.
            // Under DXIL and Independent Thread Scheduling (NVIDIA Volta+/Blackwell, Intel
            // Arc), cross-lane shared-memory access without `dx.op.barrier(80, 9)` is a live
            // data race. Synthesize minimal RAW/WAR barriers strictly in group-converged
            // (`once_mask`) blocks so every thread reaches each barrier unconditionally.
            if !split_lds && group > 1 && group <= native_width && s.lds_dwords != 0 {
                let mut has_lds_write = false;
                let mut has_lds_read = false;
                for block in &p.blocks {
                    for inst in &block.insts {
                        if is_dead_lds_write(inst, dead_lds_write_min_offset) {
                            continue;
                        }
                        match classify_lds_op(inst) {
                            LdsAccess::Load => has_lds_read = true,
                            LdsAccess::StoreOrAtomic => has_lds_write = true,
                            LdsAccess::Barrier | LdsAccess::Other => {}
                        }
                    }
                }
                if has_lds_write
                    && has_lds_read
                    && let Some(converged) = invariant.converged_blocks(x.st)
                {
                    let loop_test_mask = own_loop_tests(x.st).unwrap_or_default();
                    let once_mask: Vec<bool> = converged
                        .iter()
                        .enumerate()
                        .map(|(idx, &flag)| {
                            flag && !loop_test_mask.get(idx).copied().unwrap_or(false)
                        })
                        .collect();
                    let all_inside_once = !(0..p.blocks.len()).any(|b| {
                        !once_mask.get(b).copied().unwrap_or(false)
                            && p.blocks[b].insts.iter().any(|inst| {
                                matches!(inst.fields, Fields::Ds { .. })
                                    && classify_lds_op(inst) != LdsAccess::Other
                                    && !is_dead_lds_write(inst, dead_lds_write_min_offset)
                            })
                    });
                    if all_inside_once {
                        lds_elided =
                            lds_left_out_rw(p, x.st, &once_mask, None, dead_lds_write_min_offset);
                        split_lds = true;
                    } else if let Some(plan) =
                        plan_lds_meetings(p, x.st, &once_mask, None, dead_lds_write_min_offset)
                    {
                        lds_elided = lds_left_out_rw(
                            p,
                            x.st,
                            &once_mask,
                            Some(&plan),
                            dead_lds_write_min_offset,
                        );
                        lds_meet_plan = Some((once_mask, plan));
                        split_lds = true;
                    } else if !ALLOW_DIVERGENT_INTRA_WAVE_LDS.get() {
                        // A divergent region contains both LDS reads and LDS writes
                        // (e.g. after a per-lane screen-edge early return). Request
                        // branch widening / early-out predication so all active lanes
                        // converge before inserting threadgroup barriers.
                        request_convergence((0..p.blocks.len()).filter(|&b| {
                            !once_mask.get(b).copied().unwrap_or(false)
                                && p.blocks[b].insts.iter().any(|inst| {
                                    matches!(inst.fields, Fields::Ds { .. })
                                        && classify_lds_op(inst) != LdsAccess::Other
                                        && !is_dead_lds_write(inst, dead_lds_write_min_offset)
                                })
                        }));
                        intra_wave_lds_divergent = true;
                    } else {
                        let plan = plan_lds_meetings_converged_only(
                            p,
                            x.st,
                            &once_mask,
                            dead_lds_write_min_offset,
                        );
                        lds_elided = lds_left_out_rw(
                            p,
                            x.st,
                            &once_mask,
                            Some(&plan),
                            dead_lds_write_min_offset,
                        );
                        lds_meet_plan = Some((once_mask, plan));
                        split_lds = true;
                    }
                }
            }
            if group > 32 && !invariant.left.is_empty() {
                stripped_lds_base = Some(s.lds_dwords);
                s.lds_dwords = s.lds_dwords.saturating_add(group.div_ceil(32));
            }
            s.wave_size = needs_width(s.lds_dwords).then_some(wave);
            // Intel Arc Alchemist/Battlemage (`WaveLaneCountMin < 32`, `WaveLaneCountMax == 32`):
            // when `s.wave_size` is left `None`, IGC compiles `cs_6_6` at SIMD16 (or SIMD8 on
            // Alchemist), causing `stripped_lds_base` (`flat_id >> 5`), `console_thread()`
            // (`first & !31`), `split_lds`, and wave-scoped lowering/optimizer passes to collide
            // across sub-32 waves and deadlock (`0x887A0006`). Pin `WaveSize(32)` up front
            // (before `flat_group()` / `thread_id()` lowering) strictly when `host_needs_wave32_pin()`
            // is active — 100% no-op on NVIDIA (`32..32`) and AMD (`32..64`).
            if s.wave_size.is_none() && host_needs_wave32_pin() {
                s.wave_size = Some(32);
            }
        }
        // Linux/Proton RADV & AMD deformed-faces fix (`0aa7934094794dbf`): reserve a clean-room
        // 4,096-dword (16 KiB) `groupshared` intermediate cache across multi-round animation-graph
        // compute passes AFTER wave/split-LDS analysis so Wave32 never inserts bogus barriers.
        const RADV_ANIM_GRAPH_HASH: u64 = 0x0aa7_9340_9479_4dbf;
        let radv_anim_cache = x.native.stage == HwStage::Cs
            && super::by_hash::current_hash() == RADV_ANIM_GRAPH_HASH
            && super::radv_anim_cache();
        let anim_cache_lds_base =
            radv_anim_cache.then(|| reserve_lds_words(&mut s.lds_dwords, 4096));
        let mut no_barrier = HashSet::new();
        let mut dyn_mesh = None;
        if let StageIo::Ms(ms) = &x.native.io {
            s.m.opt_is_mesh = true;
            s.mesh_trim_mask = MESH_TRIM_MASK.with(|slot| slot.borrow().clone());
            s.prims = x.prims.clone();
            s.threads = Some([ms.threads, 1, 1]);
            s.lds_dwords = ms.lds_bytes.div_ceil(u32::BITS / 8);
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
            if s.lds_dwords == 0 {
                no_barrier.extend(invariant.order.iter().copied());
            } else {
                let idom = crate::ir::idoms(&p.blocks, &invariant.order, &invariant.ranks);
                // A strict dominator precedes its children in reverse postorder.
                // Inherit its decision instead of walking each path to the root.
                for &b in &invariant.order {
                    if no_barrier.contains(&idom[b]) || p.blocks[b].insts.iter().any(|inst| {
                        inst.name() == "s_sendmsg"
                            && matches!(inst.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
                    }) {
                        no_barrier.insert(b);
                    }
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
                    bad,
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
                scalar_made(p, x.st, conv, &tainted_vals, &invariant.order)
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
            lane_fail: FxMap::default(),
            vals: FxMap::default(),
            floats: FxMap::default(),
            block: vec![None; blk_len],
            cur: 0,
            bools: FxMap::default(),
            reordered: reordered_dag,
            lane_bits: FxMap::default(),
            phi_at: &invariant.phi_at,
            readers: &invariant.readers,
            mask_phis: FxMap::default(),
            pending_masks: Vec::new(),
            data_phis: Vec::new(),
            read_phis: HashSet::new(),
            stale: FxSet::default(),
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
            handles: FxMap::default(),
            strides: FxMap::default(),
            shifts: FxMap::default(),
            constants: FxMap::default(),
            edges: FxMap::default(),
            exported: vec![false; blk_len],
            rpo: &invariant.ranks,
            order: &invariant.order,
            tail: vec![None; blk_len],
            writes_uavs: invariant.writes_uavs,
            src0: None,
            console_lanes,
            split_lds,
            dead_lds_write_min_offset,
            lds_meet: lds_meet_plan,
            lds_left: lds_elided,
            lds_counts: [0u32, 0u32],
            intra_wave_lds_divergent,
            local: exchange.is_some() && is_local_mode,
            local_ok: false,
            local_any: LOCAL_ANY.get(),
            uniform: match &exchange {
                Some((_, false, conv)) if !is_local_mode => {
                    uniform_in_order(p, x.st, conv, &invariant.order)
                }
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
            mask_data,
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
            radv_anim_cache,
            anim_cache_lds_base,
            anim_cache_base: None,
            writes_resource_heap: false,
            uses_heap_rtas: false,
        }
    }

    /// Materialize the referenced constant pool once, in address order.
    fn build_code_table(&mut self) -> Result<(V, u32, u32), Why> {
        let resources = self.x.res;
        let scalar = resources.scalar.iter().map(|(_, address)| address);
        let built = resources.descriptors.iter().flat_map(|descriptor| {
            descriptor.source.leaves().into_iter().filter_map(|leaf| {
                if let Source::Built { address, .. } = leaf {
                    Some(address)
                } else {
                    None
                }
            })
        });
        let mut first = scalar
            .chain(built)
            .filter(|a| a.param == CODE)
            .map(|a| a.offset & !3)
            .min()
            .ok_or("a code table")?;

        // A PC-relative base can precede the pool. Keep the instruction prefix
        // out of local storage only when the program has a trailing payload.
        let code = &self.x.native.code;
        let end = self
            .x
            .p
            .blocks
            .iter()
            .flat_map(|block| &block.insts)
            .map(|inst| inst.machine.offset + inst.machine.words.len() * 4)
            .max()
            .unwrap_or(0);
        if end < code.len() {
            first = first.max((end as u32) & !3);
        }
        let data = code
            .get(first as usize..)
            .filter(|bytes| !bytes.is_empty())
            .ok_or("a code table past the code")?;
        let mut words = Vec::with_capacity(data.len().div_ceil(4));
        let (chunks, tail) = data.as_chunks::<4>();
        words.extend(
            chunks
                .iter()
                .map(|&bytes| self.s.m.i32(u32::from_le_bytes(bytes))),
        );
        if !tail.is_empty() {
            let mut bytes = [0; 4];
            bytes[..tail.len()].copy_from_slice(tail);
            words.push(self.s.m.i32(u32::from_le_bytes(bytes)));
        }
        let len = words.len() as u32;
        let ty = self.s.m.array(len, self.s.t.i32);
        let init = self.s.m.aggregate(ty, &words);
        Ok((self.s.m.constant_global("code", init), first, len))
    }

    /// Read a dword from the compiler's appended constant pool.
    // shortcut: an index outside the table reads its last dword (the
    // console would read whatever memory follows the code).
    fn code_dword(&mut self, byte: V) -> Result<V, Why> {
        let (table, base, len) = if let Some(table) = self.code_table {
            table
        } else {
            let table = self.build_code_table()?;
            self.code_table = Some(table);
            table
        };

        let block = self.cur;
        let m = &mut self.s.m;
        let start = m.i32(base);
        let delta = m.bin(block, Bin::Sub, byte, start);
        let shift = m.i32(2);
        let word = m.bin(block, Bin::LShr, delta, shift);
        let last = m.i32(len - 1);
        let outside = m.cmp(block, pred::IUGT, word, last);
        let index = m.select(block, outside, last, word);
        let ptr = m.element(block, table, index);
        Ok(m.load(block, ptr))
    }

    fn flat_word(&mut self, handle: Option<V>, byte: V) -> Result<V, Why> {
        let Some(handle) = handle else {
            return self.code_dword(byte);
        };
        let block = self.cur;
        let args = [
            handle,
            byte,
            self.s.m.undef(self.s.t.i32),
            self.s.m.i8(1),
            self.s.m.i32(4),
        ];
        let raw = self.s.op(
            block,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &args,
        );
        let lane = self.s.m.extract(block, raw, 0);
        Ok(self.as_int(lane))
    }

    /// Emit the byte address before acquiring a view. Code uses the byte
    /// offset directly. Only a root view can introduce an alignment bias.
    fn flat_load_source(&mut self, site: Site, address: Address) -> Result<(V, Option<V>), Why> {
        let block = self.cur;
        let base = self.s.m.i32(address.offset);
        let byte = match address.dynamic {
            None => base,
            Some(id) => {
                let delta = self.i32_of(id)?;
                self.s.m.bin(block, Bin::Add, base, delta)
            }
        };
        if address.param == CODE {
            return Ok((byte, None));
        }

        let byte = match self.root_bias(address.param) {
            Some(bias) => self.s.m.bin(block, Bin::Add, byte, bias),
            None => byte,
        };
        let root = Source::Built {
            address,
            bits: 0,
            words: [0, 0],
        };
        let handle = self.handle(site, &root, false, (11, 0))?;
        Ok((byte, Some(handle)))
    }

    /// A global memory load (`global_load_*`): from the program's constant
    /// table, or from a root SRV at the address the title sets.
    fn flat(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        enum Load {
            Words(u32),
            Field(u32, Bin),
        }
        let Fields::Flat { dst, .. } = &inst.fields else {
            unreachable!()
        };
        let address = self.scalar.get(&(b, i)).copied();
        if address.is_some_and(|a| a.param == MEMORY) {
            return self.memory_flat(inst, b, i);
        }
        // Diagnose the instruction before requiring a tracked root or destination.
        let name = inst.name();
        let load = match name.strip_prefix("global_load_") {
            None => return Err("a global memory write"),
            Some("ubyte") => Load::Field(8, Bin::LShr),
            Some("sbyte") => Load::Field(8, Bin::AShr),
            Some("ushort") => Load::Field(16, Bin::LShr),
            Some("sshort") => Load::Field(16, Bin::AShr),
            Some(size) => Load::Words(u32::from(global_word_count(size).ok_or(name)?)),
        };
        let a = address.ok_or("an untracked global address")?;
        let guard = self.guard(b, i)?;
        let reg = match *dst {
            Some(Operand::Vector { reg, .. }) => reg,
            _ => return Err("a global load result"),
        };
        let c = self.cur;
        let (off, h) = self.flat_load_source((b, i), a)?;
        let batch = matches!(load, Load::Words(2..)) && host_float_bits() != 0;
        match (load, h) {
            (Load::Words(n), Some(handle)) if batch => {
                let vals =
                    super::pegasus_lower::emit_raw_load_dwords(&mut self.s, c, handle, off, n);
                for (k, x) in vals.into_iter().enumerate() {
                    self.write(inst, Reg::V(reg + k as u8), x, guard);
                }
            }
            (Load::Words(n), _) => {
                for k in 0..n {
                    let delta = self.s.m.i32(4 * k);
                    let address = self.s.m.bin(c, Bin::Add, off, delta);
                    let word = self.flat_word(h, address)?;
                    self.write(inst, Reg::V(reg + k as u8), word, guard);
                }
            }
            (Load::Field(width, extend), _) => {
                // The field is assumed to fit in one aligned word.
                let aligned = self.s.m.i32(!3);
                let three = self.s.m.i32(3);
                let address = self.s.m.bin(c, Bin::And, off, aligned);
                let word = self.flat_word(h, address)?;
                let m = &mut self.s.m;
                let byte = m.bin(c, Bin::And, off, three);
                let shift = m.bin(c, Bin::Shl, byte, three);
                let field = m.bin(c, Bin::LShr, word, shift);
                let pad = m.i32(32 - width);
                let high = m.bin(c, Bin::Shl, field, pad);
                let value = m.bin(c, extend, high, pad);
                self.write(inst, Reg::V(reg), value, guard);
            }
        }
        Ok(())
    }

    /// Finds the whole-wave sections and the values they leave.
    fn find_sections(&mut self) {
        for (b, block) in self.x.p.blocks.iter().enumerate() {
            let sections = super::wave::sections(self.x.p, b);
            if sections.is_empty() {
                continue;
            }
            for (&start, section) in &sections {
                let body = start + 1..section.end;
                // A phi is always outside the section. Other uses escape only
                // across a block boundary or at/after the restoring instruction.
                for inst in &block.insts[body.clone()] {
                    for &(_, value) in &inst.writes {
                        let escapes = self.readers.phis.contains_key(&value)
                            || self.readers.insts.get(&value).is_some_and(|uses| {
                                uses.iter()
                                    .any(|&(block, i)| block != b || !body.contains(&i))
                            });
                        if escapes {
                            self.section_out.insert(value);
                        }
                    }
                }
            }
            self.sections.insert(b, sections);
        }
    }

    /// An instruction inside a whole-wave section: the values that leave
    /// the section are made from what the simulation found them to be.
    fn section_inst(&mut self, b: usize, i: usize, start: usize) {
        const UNKNOWN: Why = "a whole-wave section step the simulation does not follow";
        for &(_, value) in &self.x.p.blocks[b].insts[i].writes {
            let shape = self
                .section_out
                .contains(&value)
                .then(|| self.sections[&b][&start].shapes.get(&value).copied())
                .flatten();
            let result = match shape {
                Some(shape) => self.shape(shape, self.own_bits.totals.contains(&value)),
                None => Err(UNKNOWN),
            };
            self.vals
                .insert(value, result.map_or_else(Val::Missing, Val::I32));
        }
    }

    fn reduction_predicate(&mut self, mask: Value) -> Result<V, Why> {
        let Some(&predicate) = self.x.st.masks.get(&mask) else {
            return Err("a wave reduction's untracked mask");
        };
        self.boolean(predicate, self.cur)
    }

    fn wave_operand(&mut self, src: Value, mask: Value, identity: u32) -> Result<V, Why> {
        let block = self.cur;
        let enabled = self.reduction_predicate(mask)?;
        let value = self.i32_of(src)?;
        let inactive = self.s.m.i32(identity);
        Ok(self.s.m.select(block, enabled, value, inactive))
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
        use super::wave::Shape;
        match shape {
            Shape::K(k) => Ok(self.s.m.i32(k)),
            Shape::Value(v) => self.i32_of(v),
            Shape::Masked(src, mask, ident) => self.wave_operand(src, mask, ident),
            Shape::ActiveF64(lo, hi, mask, high) => self.reduce_f64_wave_sum(lo, hi, mask, high),
            Shape::Active(op, src, mask, ident) => {
                self.reduce_wave_word(op, src, mask, ident, None, own)
            }
            Shape::Prefix(op, src, mask, ident, inclusive) => {
                self.reduce_wave_word(op, src, mask, ident, Some(inclusive), own)
            }
        }
    }

    fn reduce_wave_word(
        &mut self,
        op: super::wave::Op,
        src: Value,
        mask: Value,
        ident: u32,
        prefix: Option<bool>,
        own: bool,
    ) -> Result<V, Why> {
        use super::wave::Op;
        // Mesh: no host wave size can be declared, so a reduction is over this host wave
        // only. A minimum or maximum is taken that way: the compiler's "next distinct
        // value" loop (the wave's minimum, then the lanes that hold it) serves every
        // lane however the lanes are divided into waves. A sum, a bit reduction or a
        // prefix would be of part of a console wave: still refused.
        let host_extreme = prefix.is_none()
            && matches!(
                op,
                Op::MinU | Op::MaxU | Op::MinI | Op::MaxI | Op::MinF | Op::MaxF
            );
        if !host_extreme {
            self.require_reduction_wave()?;
        }
        let block = self.cur;
        let value = self.wave_operand(src, mask, ident)?;
        self.s.flags |= flags::WAVE_OPS;
        const BAD_PREFIX: Why = "a wave prefix of an operation other than a sum";
        let (arg, ty, active, scan, binary) = match op {
            Op::AddH if prefix.is_some() => return Err(BAD_PREFIX),
            Op::AddH => return self.half_sum(value),
            Op::AddF | Op::MinF | Op::MaxF => (
                self.as_float(value),
                self.s.t.f32,
                "waveActiveOp.f32",
                "wavePrefixOp.f32",
                "binary.f32",
            ),
            _ => (
                value,
                self.s.t.i32,
                "waveActiveOp.i32",
                "wavePrefixOp.i32",
                "binary.i32",
            ),
        };
        let float = ty == self.s.t.f32;
        // Use the same total for an ordinary reduction and for the carry
        // between two host waves implementing a console prefix.
        let total = |s: &mut Shader| {
            let (code, unsigned) = match op {
                Op::AddU => (0, 1),
                Op::AddF => (0, 0),
                Op::MinU => (2, 1),
                Op::MaxU => (3, 1),
                Op::MinI | Op::MinF => (2, 0),
                Op::MaxI | Op::MaxF => (3, 0),
                Op::And | Op::Or | Op::Xor => {
                    let code = s.m.i8(match op {
                        Op::And => 0,
                        Op::Or => 1,
                        _ => 2,
                    });
                    return s.op(
                        block,
                        "waveActiveBit.i32",
                        Attr::NoUnwind,
                        ty,
                        120,
                        &[arg, code],
                    );
                }
                Op::AddH => unreachable!(),
            };
            let args = [arg, s.m.i8(code), s.m.i8(unsigned)];
            s.op(block, active, Attr::NoUnwind, ty, 119, &args)
        };
        let reduced = if let Some(inclusive) = prefix {
            if !matches!(op, Op::AddU | Op::AddF) {
                return Err(BAD_PREFIX);
            }
            let args = [arg, self.s.m.i8(0), self.s.m.i8(1)];
            let before = self.s.op(block, scan, Attr::NoUnwind, ty, 121, &args);
            if inclusive {
                self.s.m.bin(block, Bin::Add, before, arg)
            } else {
                before
            }
        } else {
            total(&mut self.s)
        };
        let to_bits = |l: &mut Self, x| if float { l.as_int(x) } else { x };
        let from_bits = |l: &mut Self, x| if float { l.as_float(x) } else { x };
        if self.local || !matches!(self.exchange, Some((_, false, _))) {
            return Ok(to_bits(self, reduced));
        }
        if !self.all_lanes(self.cur_ir) {
            if own && op == Op::Or && prefix.is_none() {
                return Ok(to_bits(self, reduced));
            }
            need(self.cur_ir);
            return Err("a wave reduction where not every lane runs");
        }

        let partial = if prefix.is_some() {
            total(&mut self.s)
        } else {
            reduced
        };
        let bits = to_bits(self, partial);
        let block = self.cur;
        let (lo, hi) = self.exchange_halves(block, bits);
        let lo = from_bits(self, lo);
        let result = if prefix.is_some() {
            // Only lanes in the upper half receive the lower half's total.
            let lane = self.console_lane();
            let split = self.s.m.i32(32);
            let upper = self.s.m.cmp(block, pred::IUGE, lane, split);
            let zero = if float {
                self.s.m.f32(0)
            } else {
                self.s.m.i32(0)
            };
            let carry = self.s.m.select(block, upper, lo, zero);
            self.s.m.bin(block, Bin::Add, reduced, carry)
        } else {
            let hi = from_bits(self, hi);
            let binary_op =
                |s: &mut Shader, code| s.op(block, binary, Attr::ReadNone, ty, code, &[lo, hi]);
            match op {
                Op::AddU | Op::AddF => self.s.m.bin(block, Bin::Add, lo, hi),
                Op::Or => self.s.m.bin(block, Bin::Or, lo, hi),
                Op::And => self.s.m.bin(block, Bin::And, lo, hi),
                Op::Xor => self.s.m.bin(block, Bin::Xor, lo, hi),
                Op::MaxF => binary_op(&mut self.s, 35),
                Op::MinF => binary_op(&mut self.s, 36),
                Op::MaxI => binary_op(&mut self.s, 37),
                Op::MinI => binary_op(&mut self.s, 38),
                Op::MaxU => binary_op(&mut self.s, 39),
                Op::MinU => binary_op(&mut self.s, 40),
                Op::AddH => unreachable!(),
            }
        };
        Ok(to_bits(self, result))
    }

    fn require_reduction_wave(&self) -> Result<(), Why> {
        match self.mask_data {
            MaskData::Console | MaskData::Host => Ok(()),
            MaskData::None => Err("a wave reduction in a mesh shader"),
        }
    }

    fn require_sum_lanes(&self, reason: Why) -> Result<(), Why> {
        if self.all_lanes(self.cur_ir) {
            return Ok(());
        }
        need(self.cur_ir);
        Err(reason)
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
        self.require_reduction_wave()?;
        let blk = self.cur;
        let active = self.reduction_predicate(mask_ir)?;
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

        if self.exchange.is_some() {
            self.require_sum_lanes("a wave reduction where not every lane runs")?;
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
        let block = self.cur;
        let low = self.s.m.i32(0xFFFF);
        let [left, right] = [a, b].map(|word| {
            let bits = self.s.m.bin(block, Bin::And, word, low);
            self.widen_half_at(block, bits)
        });
        let sum = self.s.m.bin(block, Bin::Add, left, right);
        self.f16_narrow(sum)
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
    fn require_native_converged(&self, blk: usize, reason: Why) -> Result<(), Why> {
        let converged = self.whole_blocks.get_or_init(|| all_lane_blocks(self.x.st));
        if converged.as_ref().and_then(|all| all.get(blk)) == Some(&true) {
            return Ok(());
        }
        need(blk);
        Err(reason)
    }

    fn half_sum(&mut self, x: V) -> Result<V, Why> {
        const WHERE: Why = "a wave sum of 16-bit floats where not every lane runs";
        let threads = self
            .s
            .threads
            .ok_or("a wave sum of 16-bit floats outside compute")?;
        match threads.iter().product::<u32>() % 64 {
            0 if self.local => return Err("a wave sum of 16-bit floats in a half-wave"),
            0 => {}
            _ => return Err("a wave sum of 16-bit floats in a wave that is not full"),
        }
        let width = if matches!(self.exchange, Some((_, false, _))) {
            self.require_sum_lanes(WHERE)?;
            32
        } else if self.exchange.is_none() && self.s.wave_size == Some(64) && self.x.p.wave64 {
            self.require_native_converged(self.cur_ir, WHERE)?;
            64
        } else {
            return Err("a wave sum of 16-bit floats on these waves");
        };
        let c = self.cur;
        let lane = self.s.op(
            c,
            "waveGetLaneIndex",
            Attr::ReadOnly,
            self.s.t.i32,
            111,
            &[],
        );
        // Double the span after each rounded addition. The last pair is
        // exchanged through LDS only when the host wave covers half the tree.
        let mut sum = x;
        let mut span = 1;
        while span < width {
            let distance = self.s.m.i32(span);
            let other = self.s.m.bin(c, Bin::Xor, lane, distance);
            let term = self.read_lane(sum, other);
            sum = self.add_halves(sum, term);
            span *= 2;
        }
        let (high, low, zero) = (
            self.s.m.i32(0xFFFF_0000),
            self.s.m.i32(0xFFFF),
            self.s.m.i32(0),
        );
        let lane_zero = self.read_lane(x, zero);
        let mut upper = self.s.m.bin(c, Bin::And, lane_zero, high);
        let mut lower = self.s.m.bin(c, Bin::And, sum, low);
        if width == 32 {
            // Only the low wave carries console lane zero after exchange.
            let packed = self.s.m.bin(c, Bin::Or, upper, lower);
            let (lo, hi) = self.exchange_halves(c, packed);
            let rounded = self.add_halves(lo, hi);
            lower = self.s.m.bin(self.cur, Bin::And, rounded, low);
            upper = self.s.m.bin(self.cur, Bin::And, lo, high);
        }
        Ok(self.s.m.bin(self.cur, Bin::Or, upper, lower))
    }

    fn run(mut self) -> Result<Lowered, Stop> {
        if self.intra_wave_lds_divergent {
            return Err(Stop::Fail(ShaderError::Unsupported {
                offset: 0,
                what: INTRA_WAVE_LDS_DIVERGENT,
            }));
        }
        #[cfg(test)]
        super::shader::HEAP_HANDLES.with(|handles| handles.borrow_mut().clear());
        let p = self.x.p;
        let detected_halves = self.places_read_as_halves();
        self.halves_only = detected_halves;
        // Resolve all targets before testing any backedge.
        let order = self.order;
        for &id in order {
            self.block[id] = Some(if self.rpo[id] == 0 {
                self.s.entry
            } else {
                self.s.m.new_block()
            });
        }
        // Attach safety iteration counters only when an explicit positive
        // `PEGASUS_SHADER_LOOP_LIMIT` cap is configured (default `0` = uncapped),
        // and only to unbounded, non-RayQuery loops.
        if super::loop_limit() > 0 {
            let mut counted_loops = None;
            for &b in order {
                let is_rq_proceed = p.blocks[b].insts.first().is_some_and(|inst| {
                    matches!(
                        super::sites::Synthetic::of(&inst.machine),
                        Some(syn) if syn.kind == super::sites::Kind::Proceed
                    )
                });
                let is_backedge = |pred_blk: usize| {
                    self.block[pred_blk].is_some() && self.rpo[b] <= self.rpo[pred_blk]
                };
                if is_rq_proceed || !p.blocks[b].preds.iter().copied().any(is_backedge) {
                    continue;
                }
                let counted = counted_loops.get_or_insert_with(|| super::counted::Counted::new(p));
                if counted.passes(b, is_backedge).is_none() {
                    let target = self.block[b].expect("reachable");
                    let counter = self.s.m.phi(target, self.s.t.i32);
                    self.counters.insert(b, (counter, Vec::new()));
                }
            }
        }
        if !self.left.is_empty() {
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
            && self
                .sections
                .get(&block)
                .and_then(|sections| section_interior(sections, inst_idx))
                .is_some()
        {
            self.dyn_mesh = None;
        }
        self.inputs()?;
        if let Some(init) = p.ray_sites.as_deref().and_then(|rs| rs.lds_init.as_ref()) {
            let entry_blk = self.s.entry;
            let lds = self.s.lds();
            let fill_v = self.s.m.i32(init.value);
            for dw in init.start_dword..init.start_dword + init.count_dwords {
                let slot_v = self.s.m.i32(dw);
                let elem_ptr = self.s.m.element(entry_blk, lds, slot_v);
                self.s.m.store(entry_blk, elem_ptr, fill_v);
            }
        }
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
            // A guarded mesh prologue can leave the body in a new block.
            self.block[order[0]] = Some(self.cur);
        }
        for &b in order {
            (self.cur_ir, self.cur) = (b, self.block[b].expect("reachable"));
            let mut preds = p.blocks[b]
                .preds
                .iter()
                .copied()
                .filter(|&q| self.block[q].is_some());
            let done = |q: usize| self.exported[q] || self.has_done_export(q);
            self.exported[b] = preds.next().is_some_and(done) && preds.all(done);
            self.bind_block_phis(b);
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
            self.emit_block_body(b)?;
            if self
                .dyn_mesh
                .as_ref()
                .is_some_and(|plan| plan.emit_at == mesh_dynamic::EmitPoint::BlockEnd(b))
            {
                self.emit_dynamic_mesh_counts()
                    .map_err(|w| unsupported(p.blocks[b].offset, w))?;
            }
            // Host ballot permission belongs to the instruction just lowered.
            self.mask_ok = matches!(self.mask_data, MaskData::Console);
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
        if LANE_PAIRS.get() {
            self.s
                .pair_lanes(MEETING_MODE)
                .map_err(|reason| unsupported(0, reason))?;
        }
        let user_data = self.user_reads.into_values().collect();
        self.s.samplers = self.samplers.len() as u32;
        self.s.prog_hash = super::by_hash::current_hash();
        self.s.static_sampler_descs = self
            .samplers
            .iter()
            .enumerate()
            .map(|(slot, entry)| match *entry {
                LowerSampler::Words(words) => {
                    let mut desc = super::StaticSampler::from_words(words);
                    if (self.s.cmp_samplers >> slot) & 1 != 0 {
                        desc.filter |= 0x80;
                    }
                    desc
                }
                LowerSampler::Direct(desc) => desc,
            })
            .collect();
        let slots =
            |bindings: &[(u8, V)]| bindings.iter().map(|&(slot, _)| slot).collect::<Vec<_>>();
        let (root_cbvs, root_uavs) = (slots(&self.s.root_cbvs), slots(&self.s.root_uavs));
        let (cmp_samplers, wave_size) = (self.s.cmp_samplers, self.s.wave_size);
        #[cfg(all(test, windows))]
        let typed_buf_ops: Vec<_> = self
            .s
            .m
            .typed_buffer_accesses()
            .map(|(op_name, props, mask)| (String::from(op_name), props, mask))
            .collect();
        let (dxil_bytes, root_srvs, added_samplers, post_lds_allocated_bytes) = {
            let _tracy_write = pegasus_tracy::zone!("shader: write DXIL");
            self.s.finish_with_lowering_state()
        };
        #[cfg(test)]
        let lds_allocated_bytes = post_lds_allocated_bytes;
        #[cfg(not(test))]
        let _ = post_lds_allocated_bytes;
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
        let mut raw_samplers = Vec::with_capacity(self.samplers.len() + added_samplers.len());
        let mut direct_samplers = Vec::new();
        for (slot, entry) in self.samplers.into_iter().enumerate() {
            match entry {
                LowerSampler::Words(words) => raw_samplers.push(words),
                LowerSampler::Direct(desc) => {
                    raw_samplers.push([0; 4]);
                    direct_samplers.push((slot, desc));
                }
            }
        }
        for (slot, desc) in added_samplers {
            if slot >= raw_samplers.len() {
                raw_samplers.resize(slot + 1, [0; 4]);
            }
            direct_samplers.push((slot, desc));
        }
        Ok(Lowered {
            dxil: dxil_bytes,
            wave_size,
            user_data,
            samplers: raw_samplers,
            direct_samplers,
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
            uses_heap_rtas: self.uses_heap_rtas,
            #[cfg(test)]
            lds_allocated_bytes,
            #[cfg(all(test, windows))]
            typed_buffer_accesses: typed_buf_ops,
        })
    }

    fn bind_block_phis(&mut self, block: usize) {
        for (index, join) in self.x.p.blocks[block].phis.iter().enumerate() {
            let id = join.value;
            let failure = self.bad.get(&id).copied();
            let binding = match (join.reg, failure) {
                (Reg::S(n), _) if n == EXEC || n == EXEC + 1 => Val::Missing("a lane mask"),
                (_, Some(reason)) => Val::Missing(reason),
                (reg, None) => {
                    let bit = reg == Reg::Scc;
                    let ty = if bit { self.s.t.i1 } else { self.s.t.i32 };
                    let slot = self.s.m.phi(self.cur, ty);
                    self.data_phis.push((slot, block, index));
                    if bit { Val::Bit(slot) } else { Val::I32(slot) }
                }
            };
            if self.made_of.derived.contains(&id) {
                let slot = self.s.m.phi(self.cur, self.s.t.i32);
                self.made_phis.push((slot, block, index));
                self.made.insert(id, slot);
            }
            self.vals.insert(id, binding);
            if failure.is_none() && self.scalars.needed.contains(&id) {
                let slot = self.s.m.phi(self.cur, self.s.t.i32);
                self.free_phis.push((slot, block, index));
                self.free.insert(id, slot);
            }
        }
    }

    fn emit_block_body(&mut self, block: usize) -> Result<(), Stop> {
        let ir = &self.x.p.blocks[block];
        self.mode16 = self.fp16_modes[block];
        let mut instructions = ir.insts.iter().enumerate().peekable();
        while let Some((index, inst)) = instructions.next() {
            let site = mesh_dynamic::EmitPoint::BeforeInst {
                block,
                inst_idx: index,
            };
            if self
                .dyn_mesh
                .as_ref()
                .is_some_and(|plan| plan.emit_at == site)
            {
                self.flush_load_span();
                self.emit_dynamic_mesh_counts()
                    .map_err(|why| unsupported(ir.offset, why))?;
            }
            self.inst(block, index)?;
            self.mode16 = f16_round_mode_step(inst, self.mode16);
            let Some(section) = self.sections.get(&block).and_then(|s| s.get(&index)) else {
                continue;
            };
            let restore = section.end;
            self.flush_load_span();
            // Consume the interior only. The restore goes through normal lowering.
            while let Some((inner, op)) = instructions.next_if(|&(i, _)| i < restore) {
                self.section_inst(block, inner, index);
                self.mode16 = f16_round_mode_step(op, self.mode16);
            }
        }
        self.flush_load_span();
        Ok(())
    }

    fn has_done_export(&self, b: usize) -> bool {
        if self.exports.is_empty() {
            return false;
        }
        self.x.p.blocks[b]
            .insts
            .iter()
            .enumerate()
            .any(|(index, _)| {
                self.exports
                    .get(&(b, index))
                    .is_some_and(|export| export.done)
            })
    }

    /// Values of the program's input registers.
    fn inputs(&mut self) -> Result<(), Stop> {
        let io = self.x.io;
        let bindings: HashMap<_, _> = io.inputs.iter().copied().collect();
        for &(reg, value) in &self.x.p.inputs {
            let initial = match (reg, bindings.get(&value).copied()) {
                // User data and barycentrics are materialized by get on demand.
                (Reg::S(_), _) if self.params.contains_key(&value) => continue,
                (Reg::V(_), Some(Input::Barycentric { .. })) => continue,
                (Reg::Scc, _) => Val::Missing("SCC on entry"),
                (_, Some(input)) => self.input(input),
                // Unbound VGPRs, parked scalars and uninitialized hardware SGPRs
                // can be read on dead paths. Only an expected live SGPR is missing.
                (Reg::S(n), None)
                    if n < crate::ir::PARKED
                        && (n > 105 || io.initialized_sgprs.is_none_or(|end| n < end)) =>
                {
                    Val::Missing("a hardware SGPR input")
                }
                (Reg::V(_) | Reg::S(_), None) => Val::I32(self.s.m.i32(0)),
            };
            self.vals.insert(value, initial);
        }
        Ok(())
    }

    fn input(&mut self, input: Input) -> Val {
        let entry = self.s.entry;
        match input {
            Input::VertexId => self.system_input(1, 0),
            Input::InstanceId => self.system_input(2, 0),
            Input::Position(col) => self.system_input(3, col),
            Input::FrontFace => self.system_input(13, 0),
            Input::Attribute { row, channel } => self.find_input(row, channel).map_or(
                Val::Missing("a vertex input the signature lacks"),
                |(id, col)| self.load_input(id, col),
            ),
            Input::Barycentric { kind, index } => self.barycentric(kind, index),
            Input::PrimitiveId => Val::Missing("the primitive id"),
            Input::ThreadIdInGroup(c) => self.thread_id(c),
            Input::GroupId(c) => {
                let group = self.compute_id("groupId.i32", 94, c);
                let id = if self.one_dimensional() {
                    let base =
                        self.host_word(RootType::Other(super::shader::USER_GROUP_BASE), 0, 0);
                    self.s.m.bin(entry, Bin::Add, group, base)
                } else {
                    group
                };
                Val::I32(id)
            }
            Input::GroupInfo => Val::Missing("thread-group info SGPR"),
            Input::MeshGroup => {
                let group = self.compute_id("groupId.i32", 94, 0);
                let stride = self.s.m.i32(self.x.mesh_stride);
                Val::I32(self.s.m.bin(entry, Bin::Mul, group, stride))
            }
            Input::MergedWaveInfo => {
                // Convert the thread to a wave ordinal before placing bits 24..27.
                let thread = self.mesh_thread();
                let log_width = self.wave().trailing_zeros();
                let mut math = BlockMath {
                    s: &mut self.s,
                    block: entry,
                };
                let shift = math.k(u64::from(log_width));
                let ordinal = math.op(Bin::LShr, thread, shift);
                let position = math.k(24);
                Val::I32(math.op(Bin::Shl, ordinal, position))
            }
            _ => Val::Missing("a pixel system input"),
        }
    }

    fn system_input(&mut self, kind: u8, col: u8) -> Val {
        let inputs = &mut self.s.inputs;
        let next_row =
            |sig: &[SigElement]| sig.iter().filter_map(|e| e.row).max().map_or(0, |r| r + 1);
        let id = if let Some(id) = inputs.iter().position(|e| e.kind == kind) {
            if kind != 3 && inputs[id].row.is_none() {
                inputs[id].row = Some(next_row(inputs));
            }
            id
        } else {
            // Only the two implicit vertex semantics can be synthesized.
            let name = match kind {
                1 => "SV_VertexID",
                2 => "SV_InstanceID",
                _ => return Val::Missing("a pixel system input the signature lacks"),
            };
            let id = inputs.len();
            inputs.push(SigElement {
                name: name.into(),
                index: 0,
                kind,
                comp: 5,
                interp: 0,
                row: Some(next_row(inputs)),
                col: 0,
                cols: 1,
                usage: 0,
                half: false,
            });
            id
        };
        self.load_input(id, col)
    }

    /// Whether the program is a compute program that reads its group's
    /// number in x alone, with room for a dword of the host's among its user data
    /// (the host's root signature holds 64 dwords, views included).
    fn one_dimensional(&self) -> bool {
        const MOST: u32 = 20;
        let words = self
            .x
            .native
            .layout
            .iter()
            .map(|e| u32::from(e.user_data) + e.sgprs)
            .max()
            .unwrap_or(0);
        matches!(self.x.native.io, StageIo::Cs(_))
            && reads_group_x_only(&self.x.io.inputs)
            && words <= MOST
            && !crate::spill::is_spilled(self.x.native)
    }

    fn compute_id(&mut self, name: &str, opcode: u32, component: u8) -> V {
        let axis = self.s.m.i32(u32::from(component));
        self.s.op(
            self.s.entry,
            name,
            Attr::ReadNone,
            self.s.t.i32,
            opcode,
            &[axis],
        )
    }

    fn find_input(&self, row: u8, channel: u8) -> Option<(usize, u8)> {
        let id = self.s.inputs.iter().position(|e| {
            e.row == Some(u32::from(row)) && channel >= e.col && channel < e.col + e.cols
        })?;
        Some((id, channel - self.s.inputs[id].col))
    }

    fn load_input(&mut self, id: usize, col: u8) -> Val {
        // Only pixel interpolation has a half unpacking path.
        match self.s.inputs[id].half {
            true => Val::Missing("a 16-bit input"),
            false => self.load_any_input(id, col),
        }
    }

    /// An input element's channel as declared (16-bit ones as 32-bit floats).
    fn load_any_input(&mut self, id: usize, col: u8) -> Val {
        let sig = &mut self.s.inputs[id];
        sig.usage |= 1 << col;
        // Each overload carries its conversion back to a register dword.
        let t = &self.s.t;
        let (name, ty, cast) = match sig.comp {
            1 => ("loadInput.i1", t.i1, Some(Cast::ZExt)),
            9 => ("loadInput.f32", t.f32, Some(Cast::Bitcast)),
            _ => ("loadInput.i32", t.i32, None),
        };
        let entry = self.s.entry;
        let row = u32::try_from(id).expect("signature row fits in u32");
        let args = [
            self.s.m.i32(row),
            self.s.m.i32(0),
            self.s.m.i8(col),
            self.s.m.undef(t.i32),
        ];
        let value = self.s.op(entry, name, Attr::ReadNone, ty, 4, &args);
        Val::I32(match cast {
            Some(op) => self.s.m.cast(entry, op, value, self.s.t.i32),
            None => value,
        })
    }

    /// The DXIL form of an IR value.
    fn get(&mut self, v: Value) -> Result<Val, Why> {
        // A broadcast override still consumes its original phi. Record the
        // dependency before checking cached values.
        if let Some((&phi, _)) = self.phi_at.get_key_value(&v) {
            self.read_phis.insert(phi);
        }
        if self.broadcast_free_active
            && let Some(&word) = self.free.get(&v)
        {
            return Ok(Val::I32(word));
        }
        // A materialized register wins even if the IR also tracks it as a mask.
        let missing = match self.vals.get(&v).copied() {
            Some(Val::Missing(why)) => Some(why),
            Some(value) => return Ok(value),
            None => None,
        };
        if self.mask_ok && self.is_lane_mask_word(v) {
            return self.mask_dword(v).map(Val::I32);
        }
        if let Some(why) = missing {
            return Err(why);
        }
        let Some(&(param, dword)) = self.params.get(&v) else {
            self.lazy_barycentric(v)
                .unwrap_or(Err("a value defined after its use"))?;
            return Ok(self.vals[&v]);
        };
        // Preserve a missing root descriptor as a value on its first read.
        let loaded = self.user(param, dword);
        self.vals.insert(v, loaded);
        Ok(loaded)
    }

    /// Loads `v` if it is a barycentric input VGPR not loaded yet (see
    /// `inputs`): `None` if it is not one.
    fn lazy_barycentric(&mut self, v: Value) -> Option<Result<(), Why>> {
        for &(id, input) in &self.x.io.inputs {
            if id == v
                && let Input::Barycentric { kind, index } = input
            {
                let loaded = self.barycentric(kind, index);
                self.vals.insert(id, loaded);
                return Some(match loaded {
                    Val::Missing(reason) => Err(reason),
                    Val::Bit(_) | Val::I32(_) => Ok(()),
                });
            }
        }
        None
    }

    /// Reuse the first matching or unclaimed slot in signature order. A
    /// later exact match must not win over an earlier unused declaration.
    fn barycentric_slot(&mut self, mode: u8) -> Result<usize, Why> {
        let mut ordinal = 0;
        for (id, element) in self.s.inputs.iter_mut().enumerate() {
            if element.kind != 28 {
                continue;
            }
            if element.usage != 0 && element.interp != mode {
                ordinal += 1;
                continue;
            }
            if element.col != 0 || element.cols < 3 {
                return Err("a console barycentrics element without i and j");
            }
            element.row = None;
            element.interp = mode;
            return Ok(id);
        }
        if ordinal >= 2 {
            return Err("barycentrics of a third interpolation mode");
        }
        let id = self.s.inputs.len();
        self.s.inputs.push(SigElement {
            name: "SV_Barycentrics".into(),
            index: ordinal,
            kind: 28,
            comp: 9,
            interp: mode,
            row: None,
            col: 0,
            cols: 3,
            usage: 0,
            half: false,
        });
        Ok(id)
    }

    /// For triangles, P0 is the provoking vertex. GFX10 i and j weight
    /// P1 and P2, hence the y and z channels of SV_Barycentrics. Lines
    /// and points have not been checked against this mapping.
    fn barycentric(&mut self, kind: Barycentric, index: u8) -> Val {
        let slot = interp_mode(kind)
            .filter(|_| index < 2)
            .ok_or("pull-model barycentrics")
            .and_then(|mode| self.barycentric_slot(mode));
        let id = match slot {
            Ok(id) => id,
            Err(reason) => return Val::Missing(reason),
        };
        self.s.flags |= flags::BARYCENTRICS;
        self.load_any_input(id, 1 + index)
    }

    fn i32_of(&mut self, v: Value) -> Result<V, Why> {
        let value = self.get(v)?;
        let mut math = BlockMath {
            block: self.cur,
            s: &mut self.s,
        };
        match value {
            Val::Missing(why) => Err(why),
            Val::I32(word) => Ok(word),
            Val::Bit(bit) => Ok(math.widen(bit)),
        }
    }

    /// A user-data dword: a root parameter's value.
    fn user(&mut self, param: usize, dword: u32) -> Val {
        let param = self.x.native.layout[param];
        match param.root {
            RootType::Table | RootType::Constants => {
                let index = u32::from(param.user_data) + dword - self.user_first();
                let binding = UserData {
                    index,
                    slot: param.slot,
                    root: param.root,
                    dword,
                };
                self.user_reads.insert(index, binding);
                Val::I32(self.user_at(index))
            }
            RootType::ResourceHeap | RootType::SamplerHeap => Val::I32(self.s.m.i32(0)),
            _ => Val::Missing("a root descriptor"),
        }
    }

    /// The user-data index that is dword 0 of the host's user data: 0, or
    /// 16 for a program with a spilled user-data table, whose parameters
    /// all sit at 16 and above. (The host's root signature has 64 dwords:
    /// a builder stage with constants up to index 45, eight root views,
    /// their biases and the memory directory would not fit with 16 dwords
    /// nothing reads in front.)
    fn user_first(&self) -> u32 {
        16 * u32::from(crate::spill::is_spilled(self.x.native))
    }

    /// A user-data dword no register of the console's holds: one the host
    /// computes when it binds (`root` says what, an `Other` code of
    /// `shader.rs`), placed after the layout's own dwords.
    fn host_word(&mut self, root: RootType, slot: u8, dword: u32) -> V {
        if let Some(binding) = self
            .user_reads
            .values()
            .find(|u| (u.root, u.slot, u.dword) == (root, slot, dword))
        {
            return self.user_at(binding.index);
        }

        // Reserve even unread parameters. Walk the ordered occupied suffix
        // once to find its first hole, including holes left by a spill.
        let end = self.x.native.layout.iter().fold(0, |end, param| {
            end.max(u32::from(param.user_data) + param.sgprs)
        });
        let mut index = end.saturating_sub(self.user_first());
        for (&taken, _) in self.user_reads.range(index..) {
            if taken != index {
                break;
            }
            index += 1;
        }
        self.user_reads.insert(
            index,
            UserData {
                index,
                root,
                slot,
                dword,
            },
        );
        self.user_at(index)
    }

    /// User-data dword `index`, loaded in the entry block.
    fn user_at(&mut self, index: u32) -> V {
        let end = index + 1;
        if end > self.s.user_data {
            self.s.user_data = end;
        }
        let h = *self
            .user_data
            .get_or_insert_with(|| self.s.user_data_handle());
        let row = self.s.m.i32(index / 4);
        let packed = self.legacy_cbuffer_row(self.s.entry, h, row);
        self.s.m.extract(self.s.entry, packed, index % 4)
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
        let load = self.scalar.get(&site)?;
        if load.dynamic.is_some() || load.offset & 31 != 0 {
            return None;
        }
        let rp = self.x.native.layout.get(load.param)?;
        if rp.root != RootType::Table {
            return None;
        }
        let dword = load.offset / 4;
        // A nearer incompatible entry shadows any earlier buffer. On a tie
        // the last resource in layout order describes the slot.
        let table = self.x.native.used.iter().filter(|r| {
            r.root == rp.root && r.user_data == rp.user_data && r.table_offset_dwords <= dword
        });
        let nearest = table.max_by_key(|r| r.table_offset_dwords)?;
        match (nearest.kind, nearest.dwords) {
            (ResourceType::Srv | ResourceType::Uav, 4) => {}
            _ => return None,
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

    /// Add the low word once and propagate either an unsigned carry or
    /// a borrow. Register offsets are unsigned even with bit 31 set.
    fn add_address_word(
        &mut self,
        at: usize,
        (lo, hi): (V, V),
        delta: V,
        negative: bool,
    ) -> (V, V) {
        let (wrap, adjust) = if negative {
            (pred::IUGT, Bin::Sub)
        } else {
            (pred::IULT, Bin::Add)
        };
        let mut math = BlockMath {
            s: &mut self.s,
            block: at,
        };
        let low = math.op(Bin::Add, lo, delta);
        let crossed = math.test(wrap, low, lo);
        let step = math.widen(crossed);
        (low, math.op(adjust, hi, step))
    }

    fn address_plus(&mut self, lo: V, hi: V, off: i32) -> (V, V) {
        let address = (lo, hi);
        match off {
            0 => address,
            displacement => {
                let delta = self.s.m.i32(displacement as u32);
                self.add_address_word(self.cur, address, delta, displacement < 0)
            }
        }
    }

    /// Clamp even inactive lanes to the reserved last directory entry.
    fn directory_page(&mut self, lo: V, hi: V) -> (V, V) {
        let mut math = BlockMath {
            s: &mut self.s,
            block: self.cur,
        };
        let shift = math.k(16);
        let mask = math.k(0xff);
        let lower = math.op(Bin::LShr, lo, shift);
        let bank = math.op(Bin::And, hi, mask);
        let upper = math.op(Bin::Shl, bank, shift);
        let number = math.op(Bin::Or, lower, upper);
        let limit = self.s.m.i32(super::shader::MEMORY_PAGES - 1);
        let page = self.s.op(
            self.cur,
            "binary.i32",
            Attr::ReadNone,
            self.s.t.i32,
            40,
            &[number, limit],
        );
        let stride = self.s.m.i32(3);
        (page, self.s.m.bin(self.cur, Bin::Shl, page, stride))
    }

    /// Use the same raw load for directory entries, data and the initial
    /// compare/exchange value. The caller interns operands in instruction order.
    fn memory_read(&mut self, (handle, byte): (V, V), unused: V, channels: V, align: V) -> V {
        self.s.op(
            self.cur,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[handle, byte, unused, channels, align],
        )
    }

    /// Resolves a 40-bit guest memory address `(lo, hi)` through the host page
    /// directory (`SLOT_MEMORY`), recording guarded page faults into `SLOT_FAULTS`
    /// and advancing `self.cur` to the post-fault merge block.
    fn memory(&mut self, lo: V, hi: V, guard: Option<V>) -> (V, V) {
        use super::shader::{MEMORY_FAULTS, SLOT_FAULTS, SLOT_MEMORY, USER_MEMORY_BASE};
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (page, byte) = self.directory_page(lo, hi);
        let directory = self.s.root_srv_handle(SLOT_MEMORY);
        let iu = self.s.m.undef(self.s.t.i32);
        let channels = self.s.m.i8(3);
        let align = self.s.m.i32(4);
        let entry = self.memory_read((directory, byte), iu, channels, align);
        let [copy, start] = [0, 1]
            .map(|field| self.s.m.extract(c, entry, field))
            .map(|word| self.as_int(word));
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

    /// Both memory instruction families address consecutive registers.
    /// Resolve the page before loading, then interleave extraction and writes.
    fn load_memory_words(
        &mut self,
        inst: &Inst,
        address: (V, V),
        count: u8,
        destination: impl Fn(u8) -> Reg,
        guard: Option<V>,
        (unused, align): (V, V),
    ) {
        let location = self.memory(address.0, address.1, guard);
        let block = self.cur;
        let mask = self.s.m.i8((1 << count) - 1);
        let raw = self.memory_read(location, unused, mask, align);
        for channel in 0..count {
            let word = self.s.m.extract(block, raw, u32::from(channel));
            let bits = self.as_int(word);
            self.write(inst, destination(channel), bits, guard);
        }
    }

    /// Global instructions carry a per-lane address in a VGPR pair.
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
        let areg = global_address_pair(*lds, *saddr, *addr)?;
        let lo = self.register_word(inst, Reg::V(areg), "a global address")?;
        let hi = self.register_word(inst, Reg::V(areg + 1), "a global address")?;
        let address = self.address_plus(lo, hi, i32::from(*offset));
        let guard = self.guard(b, i)?;
        let unused = self.s.m.undef(self.s.t.i32);
        let align = self.s.m.i32(4);
        let name = inst.name();
        match name.strip_prefix("global_").and_then(|s| s.split_once('_')) {
            Some(("load", suffix)) => {
                let count = global_word_count(suffix).ok_or(name)?;
                let Some(Operand::Vector { reg, .. }) = *dst else {
                    return Err("a global load result");
                };
                self.load_memory_words(
                    inst,
                    address,
                    count,
                    |k| Reg::V(reg + k),
                    guard,
                    (unused, align),
                );
            }
            Some(("store", suffix)) => {
                let count = global_word_count(suffix).ok_or(name)?;
                let source = data.as_ref().ok_or("global store data")?;
                let words = self.vgprs(inst, source, count)?;
                let (view, byte) = self.memory(address.0, address.1, guard);
                let mask = self.s.m.i8((1 << count) - 1);
                let mut args = [
                    view, byte, unused, unused, unused, unused, unused, mask, align,
                ];
                args[3..3 + words.len()].copy_from_slice(&words);
                let branch = self.begin_guarded(guard);
                self.s.op(
                    self.cur,
                    "rawBufferStore.i32",
                    Attr::NoUnwind,
                    self.s.t.void,
                    140,
                    &args,
                );
                self.end_guarded(branch, &[]);
            }
            Some(("atomic", _)) => {
                let source = data.as_ref().ok_or("global atomic data")?;
                let reg = vector_base(*source).ok_or("a vector operand")?;
                let operand = self.register_word(inst, Reg::V(reg), "an unread operand")?;
                let result = match *dst {
                    Some(Operand::Vector { reg, .. }) if cache.glc => Some(Reg::V(reg)),
                    _ => None,
                };
                // Even discarded returns retain the same guard join.
                let prior = result
                    .and_then(|reg| inst.read(reg))
                    .map(|value| self.i32_of(value))
                    .transpose()?
                    .unwrap_or_else(|| self.s.m.i32(0));
                let location = self.memory(address.0, address.1, guard);
                let previous =
                    self.global_atomic(name, location, operand, (unused, align), (guard, prior))?;
                if let Some(reg) = result {
                    self.write(inst, reg, previous, None);
                }
            }
            _ => return Err(name),
        }
        Ok(())
    }

    fn global_atomic(
        &mut self,
        name: Why,
        location: (V, V),
        mut operand: V,
        (unused, align): (V, V),
        (guard, prior): (Option<V>, V),
    ) -> Result<V, Why> {
        let code = global_atomic_code(name)?;
        // DXIL subtract is add with a negated operand. Negate before the guard.
        if name == "global_atomic_sub" {
            let zero = self.s.m.i32(0);
            operand = self.s.m.bin(self.cur, Bin::Sub, zero, operand);
        }
        let branch = self.begin_guarded(guard);
        let previous = if let Some(code) = code {
            let opcode = self.s.m.i32(code);
            self.s.op(
                self.cur,
                "atomicBinOp.i32",
                Attr::NoUnwind,
                self.s.t.i32,
                78,
                &[location.0, opcode, location.1, unused, unused, operand],
            )
        } else {
            self.atomic_float_extreme(
                location,
                unused,
                align,
                operand,
                name == "global_atomic_fmin",
            )
        };
        Ok(self.end_guarded(branch, &[(previous, prior)])[0])
    }

    /// Retry a floating min/max from the value observed by the failed CAS.
    /// Bound contention to 65536 attempts and return the last observation.
    fn atomic_float_extreme(
        &mut self,
        location: (V, V),
        unused: V,
        align: V,
        operand: V,
        min: bool,
    ) -> V {
        let start = self.cur;
        let mask = self.s.m.i8(1);
        let load = self.memory_read(location, unused, mask, align);
        let initial = self.s.m.extract(start, load, 0);
        let initial = self.as_int(initial);

        let retry = self.s.m.new_block();
        let exit = self.s.m.new_block();
        self.s.m.terminate(start, Term::Br(retry));
        self.cur = retry;
        let ty = self.s.t.i32;
        let expected = self.s.m.phi(retry, ty);
        let attempts = self.s.m.phi(retry, ty);
        let rhs = self.as_float(operand);
        let lhs = self.as_float(expected);
        let replacement = self.binary(if min { 36 } else { 35 }, lhs, rhs);
        let bits = self.as_int(replacement);
        let observed = self.s.op(
            retry,
            "atomicCompareExchange.i32",
            Attr::NoUnwind,
            ty,
            79,
            &[location.0, location.1, unused, unused, expected, bits],
        );

        let mut math = BlockMath {
            s: &mut self.s,
            block: retry,
        };
        let one = math.k(1);
        let next = math.op(Bin::Add, attempts, one);
        let changed = math.test(pred::NE, observed, expected);
        let limit = math.k(1 << 16);
        let budget = math.test(pred::IULT, next, limit);
        let repeat = math.op(Bin::And, changed, budget);
        self.s.m.terminate(retry, Term::CondBr(repeat, retry, exit));
        let zero = self.s.m.i32(0);
        self.s
            .m
            .set_phi(expected, vec![(initial, start), (observed, retry)]);
        self.s
            .m
            .set_phi(attempts, vec![(zero, start), (next, retry)]);
        self.cur = exit;
        observed
    }

    /// `s_load_dword*` from title memory by address (`resource::MEMORY`):
    /// the SGPR pair plus the instruction's offsets.
    fn memory_smem(&mut self, inst: &Inst) -> Result<(), Why> {
        const BAD_LOAD: Why = "a scalar load from memory";
        let Fields::Smem {
            data,
            base,
            offset,
            soffset,
            ..
        } = inst.fields
        else {
            return Err(BAD_LOAD);
        };
        let scalar_code = |operand| match operand {
            Operand::Scalar { code, .. } => Some(code),
            _ => None,
        };
        let code = data.and_then(scalar_code).ok_or(BAD_LOAD)?;
        let base = scalar_code(base).ok_or(BAD_LOAD)?;
        let count = inst
            .name()
            .strip_prefix("s_load_dword")
            .and_then(Self::scalar_load_width)
            .ok_or("a scalar memory access by address")? as u8;
        let lo = self.register_word(inst, Reg::S(base), "an address not in SGPRs")?;
        let hi = self.register_word(inst, Reg::S(base + 1), "an address not in SGPRs")?;
        let block = self.cur;
        let (lo, hi) = match soffset {
            Operand::Scalar { code: NULL, .. } => (lo, hi),
            _ => {
                let delta = self.operand(inst, &soffset)?;
                self.add_address_word(block, (lo, hi), delta, false)
            }
        };
        let unused = self.s.m.undef(self.s.t.i32);
        let align = self.s.m.i32(4);
        let mut first = 0;
        while first < count {
            let width = (count - first).min(4);
            let address = self.address_plus(lo, hi, offset + i32::from(first) * 4);
            self.load_memory_words(
                inst,
                address,
                width,
                |k| Reg::S(code + first + k),
                None,
                (unused, align),
            );
            first += width;
        }
        Ok(())
    }

    /// Inputs dominate the entry block. A completed definition can have
    /// a different tail from its original block after guarded operations.
    fn mask_site(&self, definition: Option<usize>, missing: Why) -> Result<usize, Why> {
        match definition {
            Some(b) if b == self.cur_ir => Ok(self.cur),
            Some(b) => self.tail[b].ok_or(missing),
            None => Ok(self.s.entry),
        }
    }

    fn ballot_words(&mut self, at: usize, predicate: V) -> (V, V) {
        let ty = self
            .s
            .m
            .named_struct("dx.types.fouri32", vec![self.s.t.i32; 4]);
        let ballot = self.s.op(
            at,
            "waveActiveBallot",
            Attr::NoUnwind,
            ty,
            116,
            &[predicate],
        );
        self.s.flags |= flags::WAVE_OPS;
        (
            self.s.m.extract(at, ballot, 0),
            self.s.m.extract(at, ballot, 1),
        )
    }

    fn require_exchange_lanes(&self, definition: Option<usize>) -> Result<(), Why> {
        if let Some(block) = definition
            && !self.all_lanes(block)
        {
            need(block);
            return Err("a lane mask exchanged where not every lane runs");
        }
        Ok(())
    }

    /// Low and high SSA names share one ballot, taken at the low word's definition.
    fn mask_dword(&mut self, v: Value) -> Result<V, Why> {
        let low_word = self.x.st.highs.get(&v).copied();
        let lo = low_word.unwrap_or(v);
        let &predicate = self.x.st.masks.get(&lo).ok_or(LANE_MASK)?;
        // A converged definition block guarantees all lanes of the console-width wave
        // participate in the ballot even if the mask includes inactive lanes.
        let made = self.def_block.get(&lo).copied();
        if !self.x.st.active.contains(&lo) {
            if self.local {
                return Err(MASK_ELSEWHERE);
            }
            if self.exchange.is_some() {
                self.require_exchange_lanes(made)
                    .map_err(|_| MASK_ELSEWHERE)?;
            } else if self.mask_data == MaskData::Console
                && self.s.wave_size == Some(if self.x.p.wave64 { 64 } else { 32 })
            {
                if let Some(block) = made {
                    self.require_native_converged(block, MASK_ELSEWHERE)?;
                }
            } else {
                return Err(MASK_ELSEWHERE);
            }
        }
        let words = if let Some(&cached) = self.ballots.get(&lo) {
            cached
        } else {
            let at = self.mask_site(made, "a lane mask written after its use")?;
            if !self.balloting.insert(lo) {
                return Err("a lane mask whose lanes depend on its own value");
            }
            // Always release the recursion guard, including on an unsupported predicate.
            let lowered = self.boolean(predicate, at);
            self.balloting.remove(&lo);
            let native = self.ballot_words(at, lowered?);
            let pair = match &self.exchange {
                None => native,
                Some((_, single_half, _)) => {
                    if self.local && !self.local_ok && !self.local_any {
                        return Err("a lane mask read as data in a half-wave");
                    }
                    if !self.local && !single_half {
                        self.require_exchange_lanes(made)?;
                    }
                    self.exchange_halves(at, native.0)
                }
            };
            self.ballots.insert(lo, pair);
            pair
        };
        Ok(if low_word.is_some() { words.1 } else { words.0 })
    }

    // ---- operands ----

    fn register_word(&mut self, inst: &Inst, reg: Reg, missing: Why) -> Result<V, Why> {
        self.i32_of(inst.read(reg).ok_or(missing)?)
    }

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Result<V, Why> {
        self.operand_as(inst, *op, false)
    }

    /// Registers can supply their cached float directly. Immediate operands
    /// are register bits even when the consumer asks for a float.
    fn operand_as(&mut self, inst: &Inst, op: Operand, float: bool) -> Result<V, Why> {
        let register = |lower: &mut Self, reg| {
            let value = inst.read(reg).ok_or("an unread operand")?;
            if float {
                lower.float_of(value)
            } else {
                lower.i32_of(value)
            }
        };
        let bits = match op {
            Operand::Scalar { code: NULL, .. } => 0,
            Operand::Scalar { code, .. } => return register(self, Reg::S(code)),
            Operand::Vector { reg, .. } => return register(self, Reg::V(reg)),
            Operand::Const(253) => {
                let bit = self.scc_in(inst)?;
                let word = self.s.m.cast(self.cur, Cast::ZExt, bit, self.s.t.i32);
                return Ok(if float { self.as_float(word) } else { word });
            }
            Operand::Const(code) => crate::resource::inline(code)
                .ok_or("a special operand (vccz, execz, scc, lds_direct)")?,
            Operand::Literal(bits) => bits,
            Operand::Attr { .. } => return Err("an attribute operand"),
        };
        let word = self.s.m.i32(bits);
        Ok(if float { self.as_float(word) } else { word })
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

    fn sdwa(inst: &Inst) -> Option<crate::gfx10::Sdwa> {
        match &inst.fields {
            Fields::Valu(valu) => valu.sdwa,
            _ => None,
        }
    }

    fn sdwa_src(inst: &Inst, k: usize) -> Option<(u8, bool)> {
        let controls = Self::sdwa(inst)?;
        let &selector = controls.src_sel.get(k)?;
        (selector < 6).then_some((selector, controls.sext & (1 << k) != 0))
    }

    /// Distances from the field's top bit and from a low-aligned field's
    /// top bit to bit 31. Reading and placing use them in opposite order.
    fn sdwa_shifts(selector: u8) -> (u32, u32) {
        match selector {
            0..=3 => (24 - 8 * u32::from(selector), 24),
            4 => (16, 16),
            5 => (0, 16),
            _ => unreachable!("full dword bypasses SDWA selection"),
        }
    }

    fn shift_field(&mut self, x: V, left: u32, right: u32, signed: bool) -> V {
        let shift = self.s.m.i32(left);
        let aligned = self.s.m.bin(self.cur, Bin::Shl, x, shift);
        let shift = self.s.m.i32(right);
        let extend = if signed { Bin::AShr } else { Bin::LShr };
        self.s.m.bin(self.cur, extend, aligned, shift)
    }

    fn select_bits(&mut self, x: V, sel: u8, sext: bool) -> V {
        let (from, to) = Self::sdwa_shifts(sel);
        self.shift_field(x, from, to, sext)
    }

    /// A float source with its abs/neg modifiers.
    fn fsrc(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let v = Self::valu_fields(&inst.fields);
        let op = v.src.get(k).ok_or("a missing operand")?;
        // A selected float reads the original bits even when DPP supplies
        // src0. Integer sources below give DPP priority instead.
        let raw = if let Some((sel, signed)) = Self::sdwa_src(inst, k) {
            let bits = self.operand(inst, op)?;
            let part = self.select_bits(bits, sel, signed);
            self.as_float(part)
        } else if let (0, Some(bits)) = (k, self.src0) {
            self.as_float(bits)
        } else {
            self.operand_as(inst, *op, true)?
        };
        let magnitude = if (v.abs >> k) & 1 == 0 {
            raw
        } else {
            self.unary(6, raw)
        };
        if (v.neg >> k) & 1 == 0 {
            return Ok(magnitude);
        }
        let minus_zero = self.s.m.f32((-0.0f32).to_bits());
        Ok(self.s.m.bin(self.cur, Bin::Sub, minus_zero, magnitude))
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
        let v = Self::valu_fields(&inst.fields);
        let source = match v.src.get(k) {
            None => return Err("a missing operand"),
            Some(_) if ((v.abs | v.neg) >> k) & 1 != 0 => return Err("integer operand modifiers"),
            Some(source) => source,
        };
        if let (0, Some(override_word)) = (k, self.src0) {
            return Ok(override_word);
        }
        let word = self.operand(inst, source)?;
        Ok(Self::sdwa_src(inst, k)
            .map_or(word, |(sel, signed)| self.select_bits(word, sel, signed)))
    }

    fn float_op(&mut self, name: &'static str, op: u32, args: &[V]) -> V {
        self.s
            .op(self.cur, name, Attr::ReadNone, self.s.t.f32, op, args)
    }

    fn unary(&mut self, op: u32, f: V) -> V {
        self.float_op("unary.f32", op, &[f])
    }

    fn binary(&mut self, op: u32, a: V, b: V) -> V {
        self.float_op("binary.f32", op, &[a, b])
    }

    fn magnitude_bits(&mut self, bits: V) -> V {
        let mask = self.s.m.i32(0x7fff_ffff);
        self.s.m.bin(self.cur, Bin::And, bits, mask)
    }

    /// RDNA2 orders -0 below +0. DXIL may return either zero on a tie.
    fn max_min(&mut self, max: bool, a: V, b: V) -> V {
        let c = self.cur;
        let r = self.binary(if max { 35 } else { 36 }, a, b);
        // NVIDIA fast path: use direct FMax/FMin without signed-zero tie-break.
        if (host_float_bits() & 0x01) != 0 {
            return r;
        }
        let [lhs, rhs] = [a, b].map(|value| self.as_int(value));
        let merged = self.s.m.bin(c, Bin::Or, lhs, rhs);
        let magnitude = self.magnitude_bits(merged);
        let zero = self.s.m.i32(0);
        let tie = self.s.m.cmp(c, pred::EQ, magnitude, zero);
        // For a zero pair AND keeps a common minus, OR keeps either minus.
        let signs = self
            .s
            .m
            .bin(c, if max { Bin::And } else { Bin::Or }, lhs, rhs);
        let resolved = self.as_float(signs);
        self.s.m.select(c, tie, resolved, r)
    }

    fn fmad(&mut self, a: V, b: V, c: V) -> V {
        self.float_op("tertiary.f32", 46, &[a, b, c])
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
        // Materialize the constants in the same order for both signednesses.
        // Keep *every* shift below 32, including the unselected paths.
        let mut math = BlockMath {
            s: &mut self.s,
            block: c,
        };
        let [low_five, bits, zero, one, all] = [31, 32, 0, 1, u32::MAX].map(|k| math.k(k.into()));
        let start = math.op(Bin::And, off, low_five);
        let shift = if signed { Bin::AShr } else { Bin::LShr };
        let window = math.op(shift, a, start);
        let whole = math.test(pred::IUGE, width, bits);
        let length = math.op(Bin::And, width, low_five);
        let end_bit = math.op(Bin::Shl, one, length);
        let low_mask = math.op(Bin::Sub, end_bit, one);
        let mask = math.pick(whole, all, low_mask);
        let field = math.op(Bin::And, window, mask);
        if signed {
            let padding = math.op(Bin::Sub, bits, length);
            let distance = math.op(Bin::And, padding, low_five);
            let aligned = math.op(Bin::Shl, field, distance);
            let extended = math.op(Bin::AShr, aligned, distance);
            let empty = math.test(pred::EQ, length, zero);
            let bypass = math.op(Bin::Or, whole, empty);
            math.pick(bypass, field, extended)
        } else {
            field
        }
    }

    /// Whether an f32 value is NaN, tested in integer arithmetic so host
    /// drivers (such as NVIDIA) do not fold `fcmp uno` away under fast-math.
    fn is_nan_f32(&mut self, f: V) -> V {
        let c = self.cur;
        let bits = self.as_int(f);
        let magnitude = self.magnitude_bits(bits);
        let infinity = self.s.m.i32(f32::INFINITY.to_bits());
        self.s.m.cmp(c, pred::IUGT, magnitude, infinity)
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
        // Clamp the smaller of the upper pair and the third value from
        // below. Reuse the lower bound for the NaN fallback.
        let [lower, upper] = [36, 35].map(|op| self.binary(op, a, b));
        let capped = self.binary(36, upper, third);
        let median = self.binary(35, lower, capped);
        // Three-dynamic `med3(a, b, c)` MUST keep the NaN-to-min guard even when
        // bit `0x04` is set: `FMax(FMin(NaN, +Inf), FMin(FMax(NaN, +Inf), 0.0))`
        // evaluates to `+Inf` instead of `0.0` (only the 2-constant clamp above
        // is NaN-exact).
        let least = self.binary(36, lower, third);
        let [first, second, last] = [a, b, third].map(|x| self.is_nan_f32(x));
        let pair = self.s.m.bin(c, Bin::Or, first, second);
        let any_nan = self.s.m.bin(c, Bin::Or, pair, last);
        self.s.m.select(c, any_nan, least, median)
    }

    // Keep ordered comparisons explicit so unordered inputs retain the computed result.
    fn correct_float_result(&mut self, result: V, test: (u8, V, V), replacement: V) -> V {
        let (predicate, lhs, rhs) = test;
        let replace = self.s.m.cmp(self.cur, predicate, lhs, rhs);
        self.s.m.select(self.cur, replace, replacement, result)
    }

    /// `a - floor(a)`, which on the hardware never reaches 1.0: where it
    /// would round to it (a tiny negative `a`), the result is `below_one`,
    /// the largest value under 1.0 in the operation's width. Hosts differ
    /// here (some give 1.0). Comparing against a `threshold` distinct from
    /// `below_one` prevents drivers (observed on NVIDIA) from folding
    /// `r > k ? k : r` into `minNum` (`FMNMX`) and swallowing NaN.
    fn fract(&mut self, a: V, threshold: f32, below_one: f32) -> V {
        let fraction = self.unary(22, a);
        let [limit, cap] = [threshold, below_one].map(|x| self.s.m.f32(x.to_bits()));
        self.correct_float_result(fraction, (pred::OGE, fraction, limit), cap)
    }

    /// Reduce in turns before scaling. Subtracting round-to-even is exact
    /// here, but would lose the sign of a negative zero.
    fn trig_argument(&mut self, x: V, zero: V) -> (V, V) {
        let integral = self.unary(26, x);
        let mut math = BlockMath {
            s: &mut self.s,
            block: self.cur,
        };
        let remainder = math.op(Bin::Sub, x, integral);
        let unchanged = math.test(pred::OEQ, x, zero);
        let turns = math.pick(unchanged, x, remainder);
        let scale = math.s.m.f32(TWO_PI.to_bits());
        let radians = math.op(Bin::Mul, turns, scale);
        (turns, radians)
    }

    /// The hardware gives exact +0 at the nontrivial roots. Below 2^-12
    /// turns the hardware scale can differ from 2π in the last place.
    fn trig_turns(&mut self, x: V, cosine: bool) -> V {
        let (opcode, root) = if cosine { (12, 0.25f32) } else { (13, 0.5) };
        let zero = self.s.m.f32(0);
        let (part, radians) = self.trig_argument(x, zero);
        let r = self.unary(opcode, radians);
        let at = self.s.m.f32(root.to_bits());
        let magnitude = self.unary(6, part);
        self.correct_float_result(r, (pred::OEQ, magnitude, at), zero)
    }

    /// The high dword of a 32 × 32-bit product.
    fn mul_hi(&mut self, a: V, b: V, signed: bool) -> V {
        let mut math = BlockMath {
            s: &mut self.s,
            block: self.cur,
        };
        math.product_high_word(a, b, signed)
    }

    /// Emits D3D9-style legacy multiplication (`0 * x = 0`), collapsing to plain
    /// IEEE `FMul` when squaring a single source or permitted by host float flags.
    fn legacy_mul(&mut self, insn: &Inst, a: V, b: V) -> V {
        let c = self.cur;
        let hf = host_float_bits();
        let ordinary = self.same_fsrc(insn, 0, 1) || hf & 0x08 != 0;
        let product = self.s.m.bin(c, Bin::Mul, a, b);
        if ordinary
            || (hf & 0x02 != 0
                && [a, b]
                    .into_iter()
                    .any(|x| self.s.m.float_k(x).is_some_and(f32::is_normal)))
        {
            return product;
        }
        let zero = self.s.m.f32(0);
        let [left_zero, right_zero] = [a, b].map(|x| self.s.m.cmp(c, pred::OEQ, x, zero));
        let either_zero = self.s.m.bin(c, Bin::Or, left_zero, right_zero);
        self.s.m.select(c, either_zero, zero, product)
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
                if super::amd_rdna2_safe() {
                    // Plain boolean lowering (`(cond & hi) | (!cond & lo)`): avoids AMD
                    // shader compiler miscompilations on chained `select i1` lane masks.
                    let k_true = self.s.m.bool(true);
                    let not_cond = self.s.m.bin(blk, Bin::Xor, cond, k_true);
                    let t_part = self.s.m.bin(blk, Bin::And, cond, hi_val);
                    let f_part = self.s.m.bin(blk, Bin::And, not_cond, lo_val);
                    self.s.m.bin(blk, Bin::Or, t_part, f_part)
                } else {
                    self.s.m.select(blk, cond, hi_val, lo_val)
                }
            }
        };
        self.bools.insert(cache_key, lowered_v);
        Ok(lowered_v)
    }

    fn mask_phi(&mut self, id: Value) -> Result<V, Why> {
        if let Some(&existing) = self.mask_phis.get(&id) {
            return Ok(existing);
        }
        let &(join, index) = self
            .phi_at
            .get(&id)
            .ok_or("a lane-mask join without a phi")?;
        let block = self.block[join].ok_or("an unreachable join")?;
        // Publish before resolving predecessors so a backedge sees the same phi.
        let node = self.s.m.phi(block, self.s.t.i1);
        self.mask_phis.insert(id, node);
        self.pending_masks.push((node, join, index));
        Ok(node)
    }

    fn atom(&mut self, atom: Atom, at: usize) -> Result<V, Why> {
        let (lo, hi) = match atom {
            Atom::Lane(v) => {
                if let Some(&bit) = self.lane_bits.get(&v) {
                    return Ok(bit);
                }
                return Err(self
                    .lane_fail
                    .get(&v)
                    .copied()
                    .unwrap_or("a lane mask from a carry"));
            }
            Atom::Uniform(v) => {
                return match self.get(v)? {
                    Val::Bit(bit) => Ok(bit),
                    Val::Missing(why) => Err(why),
                    Val::I32(word) => {
                        let zero = self.s.m.i32(0);
                        Ok(self.s.m.cmp(at, pred::NE, word, zero))
                    }
                };
            }
            Atom::Phi(id) => return self.mask_phi(id),
            // Extra quad lanes participate in derivatives. Effects keep their
            // own guards, and live-quad tests still need the actual lane value.
            Atom::QuadLive(id) => return self.quad_live(id),
            Atom::Quad(_) => return Ok(self.s.m.bool(true)),
            Atom::Opaque(_, _) if !self.console_lanes => return Err("an opaque lane mask"),
            Atom::Constant(_) if !self.console_lanes => return Err("a constant lane mask"),
            Atom::Opaque(low, high) => {
                let wide = self.x.native.wave64;
                let mut word = |id| match self.get(id)? {
                    Val::I32(bits) => Ok(bits),
                    Val::Bit(_) | Val::Missing(_) => Err("an opaque lane mask"),
                };
                let lo = word(low)?;
                let hi = wide.then(|| word(high)).transpose()?;
                (lo, hi)
            }
            Atom::Constant(bits) => {
                // Keep both words even on wave32: lane_bit emits a word select
                // for constant masks and its instruction stream is observable.
                let [low, high] = [bits, bits >> u32::BITS].map(|word| self.s.m.i32(word as u32));
                (low, Some(high))
            }
        };
        Ok(self.lane_bit(at, lo, hi))
    }

    fn host_lane_at(&mut self, block: usize) -> V {
        self.s.op(
            block,
            "waveGetLaneIndex",
            Attr::ReadOnly,
            self.s.t.i32,
            111,
            &[],
        )
    }

    fn flat_thread_id(&mut self) -> V {
        self.s.op(
            self.s.entry,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            self.s.t.i32,
            96,
            &[],
        )
    }

    fn host_first_at(&mut self, block: usize, value: V) -> V {
        self.s.op(
            block,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            self.s.t.i32,
            118,
            &[value],
        )
    }

    /// Allocates a contiguous 32-thread console lane base (`0, 32, 64, ...`) per
    /// wave32 host wave via an entry-block LDS atomic counter.
    fn wave_base(&mut self) -> Option<V> {
        let slot = self.halves?;
        if self.wave_base.is_none() {
            let reservation = self.reserve_wave_base(slot);
            self.wave_base = Some(reservation);
        }
        self.wave_base
    }

    fn reserve_wave_base(&mut self, slot: u32) -> V {
        let e = self.s.entry;
        let lds = self.s.lds();
        let counter = self.s.m.i32(slot);
        let init = self.s.m.element(e, lds, counter);
        let zero = self.s.m.i32(0);
        self.s.m.store(e, init, zero);
        self.group_sync(e);

        // Only lane zero reserves space. All lanes execute the atomic
        // so the broadcast takes place in uniform control flow.
        let lane = self.host_lane_at(e);
        let leader = self.s.m.cmp(e, pred::EQ, lane, zero);
        let width = self.s.m.i32(32);
        let step = self.s.m.select(e, leader, width, zero);
        let ptr = self.s.m.element(e, lds, counter);
        let old = self.s.m.atomic(e, Rmw::Add, ptr, step);
        let base = self.host_first_at(e, old);
        self.s.flags |= flags::WAVE_OPS;
        base
    }

    fn aligned_wave_base(&mut self, width: u32) -> V {
        let flat = self.flat_thread_id();
        let first = self.host_first_at(self.s.entry, flat);
        let mask = self.s.m.i32(!(width - 1));
        self.s.m.bin(self.s.entry, Bin::And, first, mask)
    }

    /// Compute the linear console thread index in the entry block.
    fn console_thread(&mut self) -> V {
        let lane = self.host_lane_at(self.s.entry);
        let base = self
            .wave_base()
            .unwrap_or_else(|| self.aligned_wave_base(self.s.wave_size.unwrap_or(32)));
        self.s.m.bin(self.s.entry, Bin::Add, base, lane)
    }

    fn split_lane_id(&mut self) -> V {
        let thread = self.console_thread();
        let mask = self.s.m.i32(63);
        self.s.m.bin(self.s.entry, Bin::And, thread, mask)
    }

    /// Cache the console lane only when halves exchange data.
    fn console_lane(&mut self) -> V {
        match (&self.exchange, self.clane) {
            (None, _) => self.lane_index(),
            (_, Some(lane)) => lane,
            (Some(_), None) => {
                let lane = self.split_lane_id();
                self.s.flags |= flags::WAVE_OPS;
                self.clane = Some(lane);
                lane
            }
        }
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
        let slot = match (&self.exchange, self.local) {
            (Some((base, false, _)), false) => *base,
            (Some((_, false, _)), true) => {
                let lane = self.console_lane();
                let boundary = self.s.m.i32(32);
                let empty = self.s.m.i32(0);
                let upper = self.s.m.cmp(at, pred::IUGE, lane, boundary);
                let low = self.s.m.select(at, upper, empty, mine);
                let high = self.s.m.select(at, upper, mine, empty);
                return (low, high);
            }
            _ => return (mine, self.s.m.i32(0)),
        };

        let pair = self.exchange_pair(slot);
        let lane = self.console_lane();
        let shift = self.s.m.i32(5);
        let half = self.s.m.bin(at, Bin::LShr, lane, shift);
        let target = self.s.m.bin(at, Bin::Add, pair, half);
        let lds = self.s.lds();
        let writer = self.s.m.element(at, lds, target);
        self.s.m.store(at, writer, mine);
        self.group_sync(at);

        // Form both addresses before loading. The second barrier prevents
        // a faster half from recycling the pair while its peer is reading.
        let one = self.s.m.i32(1);
        let next = self.s.m.bin(at, Bin::Add, pair, one);
        let [lo, hi] = [pair, next]
            .map(|i| self.s.m.element(at, lds, i))
            .map(|ptr| self.s.m.load(at, ptr));
        self.group_sync(at);
        (lo, hi)
    }

    /// The first of the two exchange dwords of this thread's console wave (made in the entry
    /// block): a group of several console waves has a pair for each.
    fn exchange_pair(&mut self, slot: u32) -> V {
        if let Some(pair) = self.pair {
            return pair;
        }
        let thread = self.console_thread();
        let mut math = BlockMath {
            block: self.s.entry,
            s: &mut self.s,
        };
        let wave_shift = math.k(6);
        let wave = math.op(Bin::LShr, thread, wave_shift);
        let pair_shift = math.k(1);
        let offset = math.op(Bin::Shl, wave, pair_shift);
        let base = math.k(u64::from(slot));
        *self.pair.insert(math.op(Bin::Add, base, offset))
    }

    /// Evaluates whether any lane in the console wave has its bit set in a mask-producing SCC.
    /// Split wave64 shaders exchange half-wave answers through LDS when converged.
    fn scc_some(&mut self, scc: Value) -> Result<V, Why> {
        let unexchanged_split = self.halves.is_some() && self.exchange.is_none();
        let m = match self.x.st.scc_some.get(&scc) {
            Some(&mask) if self.console_lanes && !self.local && !unexchanged_split => mask,
            _ => return Err(LANE_MASK),
        };
        let made = self.def_block.get(&scc).copied();
        let at = self.mask_site(made, "lane mask written after its consumer")?;
        let bit = self.boolean(m, at)?;
        let some_active = self.wave_vote(at, true, bit);
        let has_upper_half = self.exchange.as_ref().is_some_and(|ex| !ex.1);
        if !has_upper_half {
            return Ok(some_active);
        }
        self.require_exchange_lanes(made)?;
        Ok(self.combine_half_votes(at, some_active, true))
    }

    fn wave_vote(&mut self, at: usize, any: bool, bit: V) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let (name, opcode) = if any {
            ("waveAnyTrue", 113)
        } else {
            ("waveAllTrue", 114)
        };
        self.s
            .op(at, name, Attr::NoUnwind, self.s.t.i1, opcode, &[bit])
    }

    /// The halves send evidence for an ANY test or counterexamples to ALL.
    /// An absent half contributes zero in both cases.
    fn combine_half_votes(&mut self, at: usize, vote: V, any: bool) -> V {
        let word = self.s.m.cast(at, Cast::ZExt, vote, self.s.t.i32);
        let (lo, hi) = self.exchange_halves(at, word);
        let combined = self.s.m.bin(at, Bin::Or, lo, hi);
        let zero = self.s.m.i32(0);
        self.s
            .m
            .cmp(at, if any { pred::NE } else { pred::EQ }, combined, zero)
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
            // Each host wave is a console wave. Absent lanes do not vote.
            let at = self.cur;
            let bit = self.boolean(when, at)?;
            return Ok(self.wave_vote(at, any, bit));
        }
        if self.local || !matches!(self.exchange, Some((_, false, _))) {
            return Err(WHY);
        }
        self.require_exchange_lanes(Some(b)).map_err(|_| WHY)?;

        let at = self.cur;
        let mut bit = self.boolean(when, at)?;
        if !any {
            let invert = self.s.m.bool(true);
            bit = self.s.m.bin(at, Bin::Xor, bit, invert);
        }
        let vote = self.wave_vote(at, true, bit);
        Ok(self.combine_half_votes(at, vote, any))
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
            (None, Some(_)) => self.split_lane_id(),
            (None, None) => self.host_lane_at(at),
        };
        let mut math = BlockMath {
            s: &mut self.s,
            block: at,
        };
        let [mask, split, one, zero] = [31, 32, 1, 0].map(|k| math.k(k));
        let word = hi.map_or(lo, |upper| {
            let lower = math.test(pred::IULT, lane, split);
            math.pick(lower, lo, upper)
        });
        let position = math.op(Bin::And, lane, mask);
        let shifted = math.op(Bin::LShr, word, position);
        let bit = math.op(Bin::And, shifted, one);
        math.test(pred::NE, bit, zero)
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

        let mut any_alive = self.wave_vote(emit_blk, true, lane_alive);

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

    /// Only values with a materialized DXIL body can acquire a bypass phi.
    fn span_output(&self, id: Value) -> Option<(V, bool)> {
        match self.vals.get(&id)? {
            Val::I32(value) => Some((*value, false)),
            Val::Bit(value) => Some((*value, true)),
            Val::Missing(_) => None,
        }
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
            let Some((body_val, is_bit)) = self.span_output(ssa_val) else {
                continue;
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
            let Some((_, is_bit)) = self.span_output(dst_val) else {
                continue;
            };
            let bypass_v = if is_bit {
                self.s.m.bool(false)
            } else {
                fallback.unwrap_or_else(|| self.s.m.i32(0))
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
        let mut word = x;
        if matches!(reg, Reg::V(_))
            && let Some((sel, unused)) = Self::sdwa_dst(inst)
        {
            word = self.place_bits(inst, reg, x, sel, unused);
        }
        self.write_placed(inst, reg, word, guard);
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
        let controls = Self::sdwa(inst)?;
        match controls.dst_sel {
            sel @ 0..=5 => Some((sel, controls.dst_unused)),
            _ => None,
        }
    }

    /// Move the low byte/word into its destination. Preservation reads the
    /// old register only for mode 2, after the shifted field is available.
    fn place_bits(&mut self, inst: &Inst, reg: Reg, x: V, sel: u8, unused: u8) -> V {
        let c = self.cur;
        let (top, padding) = Self::sdwa_shifts(sel);
        let field = self.shift_field(x, padding, top, unused == 1);
        if unused != 2 {
            return field;
        }
        let old = inst
            .read(reg)
            .and_then(|v| self.i32_of(v).ok())
            .unwrap_or_else(|| self.s.m.i32(0));
        let occupied = (u32::MAX >> padding) << (padding - top);
        let keep = self.s.m.i32(!occupied);
        self.replace_word_field(c, old, keep, field)
    }

    fn replace_word_field(&mut self, block: usize, original: V, keep: V, field: V) -> V {
        let preserved = self.s.m.bin(block, Bin::And, original, keep);
        self.s.m.bin(block, Bin::Or, preserved, field)
    }

    fn write_f(&mut self, inst: &Inst, f: V, guard: Option<V>) -> Result<(), Why> {
        let v = Self::valu_fields(&inst.fields);
        let scaled = if v.omod == 0 {
            f
        } else {
            let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(v.omod)];
            let scale = self.s.m.f32(factor.to_bits());
            self.s.m.bin(self.cur, Bin::Mul, f, scale)
        };
        let f = if v.clamp {
            self.unary(7, scaled)
        } else {
            scaled
        };
        let dst_reg = v
            .dst
            .and_then(vector_base)
            .map(Reg::V)
            .ok_or("a float result outside a VGPR")?;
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
        let v = Self::valu_fields(&inst.fields);
        let (reg, active) = match (v.clamp, v.omod, v.dst) {
            (true, _, _) | (_, 1.., _) => return Err("integer output modifiers"),
            (false, 0, Some(Operand::Vector { reg, .. })) => (Reg::V(reg), guard),
            (false, 0, Some(Operand::Scalar { code, .. })) => (Reg::S(code), None),
            (false, 0, _) => return Err("a result without a register"),
        };
        self.write(inst, reg, x, active);
        Ok(())
    }

    /// Return the bypass predecessor and continuation for a guarded region.
    fn begin_guarded(&mut self, guard: Option<V>) -> Option<(usize, usize)> {
        let condition = guard?;
        let body = self.s.m.new_block();
        let merge = self.s.m.new_block();
        let bypass = std::mem::replace(&mut self.cur, body);
        self.s
            .m
            .terminate(bypass, Term::CondBr(condition, body, merge));
        Some((bypass, merge))
    }

    /// Use the actual tail of the body. An atomic retry loop or nested
    /// guard may have moved it since the conditional branch was opened.
    fn end_guarded(&mut self, at: Option<(usize, usize)>, values: &[(V, V)]) -> Vec<V> {
        let mut results = Vec::with_capacity(values.len());
        if let Some((bypass, merge)) = at {
            let tail = std::mem::replace(&mut self.cur, merge);
            self.s.m.terminate(tail, Term::Br(merge));
            for &(active, inactive) in values {
                let ty = self.s.m.type_of(active);
                let joined = self.s.m.phi(merge, ty);
                self.s
                    .m
                    .set_phi(joined, vec![(active, tail), (inactive, bypass)]);
                results.push(joined);
            }
        } else {
            results.extend(values.iter().map(|&(active, _)| active));
        }
        results
    }

    /// Code that depends on the lane layout: wave operations, and in compute
    /// the console's wave size (lanes are thread ids in group order there).
    /// Pixel lanes match only within a quad.
    fn cross_lane(&mut self, quad: bool) -> Result<(), Why> {
        match (self.s.mesh.is_some(), self.s.threads) {
            // SM 6.6 cannot require a mesh wave size.
            (true, _) => Err("a cross-lane operation in a mesh shader"),
            (_, None) if !quad || !self.s.pixel => Err("a cross-lane operation outside compute"),
            _ => {
                debug_assert!(self.s.threads.is_none() || self.console_lanes);
                self.s.flags |= flags::WAVE_OPS;
                Ok(())
            }
        }
    }

    /// Computes component `c` of the threadgroup thread ID, remapping flat IDs
    /// to align host lane indices with console lanes when cross-lane ops are used.
    fn thread_id(&mut self, c: u8) -> Val {
        if !self.console_lanes && !self.s.flat_group() {
            return Val::I32(self.compute_id("threadIdInGroup.i32", 95, c));
        }
        let [gx, gy, _] = self.s.threads.expect("compute");
        let entry = self.s.entry;
        let linear = if !self.console_lanes {
            self.flat_thread_id()
        } else {
            let id = if self.halves.is_some() {
                self.console_thread()
            } else {
                let base =
                    self.aligned_wave_base(self.s.wave_size.expect("set with console lanes"));
                let lane = self.lane_index();
                self.s.m.bin(entry, Bin::Add, base, lane)
            };
            self.s.flags |= flags::WAVE_OPS;
            id
        };

        // The physical layout affects only the linear index. All paths
        // unpack it against the original console group dimensions.
        let [width, height, plane] = [gx, gy, gx * gy].map(|size| self.s.m.i32(size));
        let component = match c {
            0 => self.s.m.bin(entry, Bin::URem, linear, width),
            1 => {
                let row = self.s.m.bin(entry, Bin::UDiv, linear, width);
                self.s.m.bin(entry, Bin::URem, row, height)
            }
            _ => self.s.m.bin(entry, Bin::UDiv, linear, plane),
        };
        Val::I32(component)
    }

    /// DXIL requires one counts declaration dominating every mesh export.
    /// Only the static fallback must pre-cull all declared primitives.
    fn mesh_prologue(&mut self, mut mesh: super::shader::Mesh) -> Result<(), Why> {
        use super::container::{MESH_OUTPUT_LIMIT, mesh_output_bytes};

        let threads = self.s.threads.expect("mesh")[0];
        match (
            mesh.topology,
            threads,
            mesh.max_vertices,
            mesh.max_primitives,
        ) {
            (2, 0..=128, 0..=256, 0..=256) => {}
            (2, ..) => return Err("a mesh shader beyond the host's limits"),
            _ => return Err("a mesh shader not drawing triangles"),
        }

        let bytes = if self.s.m.opt_c41_mask & super::C41_MESH_TRIM != 0
            && let Some(mask) = self.s.mesh_trim_mask.as_ref()
        {
            let kept_out: Vec<_> = self
                .s
                .outputs
                .iter()
                .filter(|e| mask.keeps_sig(e))
                .cloned()
                .collect();
            let kept_prims: Vec<_> = self
                .s
                .prims
                .iter()
                .filter(|e| mask.keeps_sig(e))
                .cloned()
                .collect();
            mesh_output_bytes(
                &kept_out,
                &kept_prims,
                mesh.max_vertices,
                mesh.max_primitives,
            )
        } else {
            mesh_output_bytes(
                &self.s.outputs,
                &self.s.prims,
                mesh.max_vertices,
                mesh.max_primitives,
            )
        };
        if bytes > MESH_OUTPUT_LIMIT {
            // Lanes export at most one of each. Retain the capped counts
            // even if the resulting signature still exceeds 32 KiB.
            mesh.max_vertices = threads.min(mesh.max_vertices);
            mesh.max_primitives = threads.min(mesh.max_primitives);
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
        let counts = [mesh.max_vertices, mesh.max_primitives].map(|count| self.s.m.i32(count));
        self.s
            .op(c, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &counts);

        // Stride by the group size. Full rounds have no branch. The tail
        // checks the absolute primitive index against the declared count.
        let lane = self.mesh_thread();
        let zero = self.s.m.i32(0);
        let rounds = mesh.max_primitives.div_ceil(threads.max(1));
        for round in 0..rounds {
            let base = round * threads;
            let index = match round {
                0 => lane,
                _ => {
                    let offset = self.s.m.i32(base);
                    self.s.m.bin(self.cur, Bin::Add, lane, offset)
                }
            };
            let partial = base + threads > mesh.max_primitives;
            let active = partial.then(|| self.s.m.cmp(self.cur, pred::IULT, index, counts[1]));
            let region = self.begin_guarded(active);
            self.s.op(
                self.cur,
                "emitIndices",
                Attr::NoUnwind,
                void,
                169,
                &[index, zero, zero, zero],
            );
            self.end_guarded(region, &[]);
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
        match self.flat {
            Some(lane) => lane,
            None => {
                let lane = self.flat_thread_id();
                self.flat = Some(lane);
                lane
            }
        }
    }

    /// The console wave size.
    fn wave(&self) -> u32 {
        if self.x.native.wave64 { 64 } else { 32 }
    }

    fn lane_index(&mut self) -> V {
        if self.s.mesh.is_none() {
            return self.host_lane_at(self.cur);
        }
        // Mesh lane numbering follows the console even when the host
        // schedules a different wave size.
        let flat = self.mesh_thread();
        let mask = self.s.m.i32(self.wave() - 1);
        self.s.m.bin(self.s.entry, Bin::And, flat, mask)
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
            lane_map[0],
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
        let convergence = self
            .cs_quad_converged
            .get_or_insert_with(|| all_lane_blocks(self.x.st))
            .as_deref();
        let converged = |index| convergence.and_then(|blocks| blocks.get(index)) == Some(&true);
        let mut emit_blk = if converged(self.cur_ir) {
            self.cur
        } else {
            self.def_block.get(&ssa_val).map_or(self.s.entry, |&def| {
                if converged(def) {
                    self.tail[def].unwrap_or(self.cur)
                } else {
                    self.cur
                }
            })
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
        self.s.flags |= flags::WAVE_OPS;
        let first = self.host_first_at(c, x);
        match guard {
            None => (first, self.s.m.bool(true)),
            Some(predicate) => self.first_in_ballot(x, first, predicate),
        }
    }

    fn first_in_ballot(&mut self, x: V, first: V, predicate: V) -> (V, V) {
        let c = self.cur;
        let (lo, hi) = self.ballot_words(c, predicate);
        let zero = self.s.m.i32(0);
        let half = self.s.m.i32(32);
        let [low_bit, high_bit] = [lo, hi].map(|word| {
            self.s.op(
                c,
                "unaryBits.i32",
                Attr::ReadNone,
                self.s.t.i32,
                32,
                &[word],
            )
        });
        let upper_lane = self.s.m.bin(c, Bin::Add, high_bit, half);
        let [lower_set, upper_set] = [lo, hi].map(|word| self.s.m.cmp(c, pred::NE, word, zero));
        let any = self.s.m.bin(c, Bin::Or, lower_set, upper_set);
        let index = self.s.m.select(c, lower_set, low_bit, upper_lane);
        // Never feed the empty-ballot sentinel to the lane read. Paired
        // waves use lane zero, otherwise the current lane is safe.
        let fallback = if LANE_PAIRS.get() {
            zero
        } else {
            self.host_lane_at(c)
        };
        let safe = self.s.m.select(c, any, index, fallback);
        let selected = self.read_lane(x, safe);
        (self.s.m.select(c, any, selected, first), any)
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
        match self.floats.get(&v) {
            Some(&cached) => Ok(cached),
            None => self.i32_of(v).map(|bits| self.as_float(bits)),
        }
    }

    /// The values of VGPRs `reg..reg + n` as `inst` reads them.
    fn vgprs(&mut self, inst: &Inst, op: &Operand, n: u8) -> Result<Vec<V>, Why> {
        let first = vector_base(*op).ok_or("a vector operand")?;
        let mut words = Vec::with_capacity(usize::from(n));
        for reg in (0..n).map(|offset| Reg::V(first + offset)) {
            words.push(self.register_word(inst, reg, "an unread operand")?);
        }
        Ok(words)
    }

    /// Detects pure constant LDS seed writes guarded by a threadgroup-origin
    /// `v_cmpx_eq_u32 exec, 0, (tid.x | tid.y | tid.z)` sequence and re-emits
    /// them unconditionally under `flattenedThreadIdInGroup() == 0`.
    ///
    /// When an earlier per-lane exit masks lane `(0,0,0)` out of `EXEC`, PC GPUs
    /// observe uninitialized shared memory after the group barrier. Re-keying
    /// constant LDS initialization onto group thread 0 ensures every tile begins
    /// with deterministic shared state.
    fn try_emit_group_origin_lds_seed(
        &mut self,
        block_id: usize,
        ds_pos: usize,
        base_op: Option<&Operand>,
        payload_ops: &[Operand],
        write_spans: &[(u32, u32)],
    ) -> bool {
        let StageIo::Cs(cs_io) = self.x.native.io else {
            return false;
        };
        let program = self.x.p;
        let inst_slice = &program.blocks[block_id].insts;

        // Step 1: find nearest preceding EXEC write and verify it compares 0 against a VGPR.
        let Some(guard_pos) = (0..ds_pos)
            .rev()
            .find(|&pos| inst_slice[pos].write(Reg::S(EXEC)).is_some())
        else {
            return false;
        };
        let guard_inst = &inst_slice[guard_pos];
        let Fields::Valu(ref guard_valu) = guard_inst.fields else {
            return false;
        };
        if !guard_inst.name().eq("v_cmpx_eq_u32") {
            return false;
        }
        let Some(tid_root) = (match guard_valu.src.as_slice() {
            [Operand::Const(128), Operand::Vector { reg, .. }]
            | [Operand::Vector { reg, .. }, Operand::Const(128)] => guard_inst.read(Reg::V(*reg)),
            _ => None,
        }) else {
            return false;
        };

        // Step 2: verify `tid_root` is an OR-tree covering every non-unit threadgroup axis.
        let needed_axis_mask = cs_io
            .threads
            .iter()
            .enumerate()
            .fold(0u8, |acc, (axis, &dim)| {
                acc | if dim > 1 { 1u8 << axis } else { 0 }
            });
        let mut covered_axes = 0u8;
        let mut stack = vec![tid_root];
        let mut leaf_count = 0usize;
        while let Some(curr_val) = stack.pop() {
            let input_axis = program.inputs.iter().find_map(|&(reg, val_id)| {
                (val_id == curr_val).then_some(reg).and_then(|r| match r {
                    Reg::V(axis @ 0..=2) => Some(axis),
                    _ => None,
                })
            });
            if let Some(axis_idx) = input_axis {
                covered_axes |= 1u8 << axis_idx;
                leaf_count += 1;
                continue;
            }
            let Some(producer) = program
                .blocks
                .iter()
                .flat_map(|blk| blk.insts.iter())
                .find(|candidate| candidate.writes.iter().any(|&(_, wv)| wv == curr_val))
            else {
                return false;
            };
            let Fields::Valu(ref or_valu) = producer.fields else {
                return false;
            };
            let plain_or =
                producer.name() == "v_or_b32" && or_valu.sdwa.is_none() && or_valu.dpp.is_none();
            if !plain_or {
                return false;
            }
            for operand in &or_valu.src {
                let Operand::Vector { reg, .. } = *operand else {
                    return false;
                };
                let Some(arg_val) = producer.read(Reg::V(reg)) else {
                    return false;
                };
                stack.push(arg_val);
            }
            if leaf_count + stack.len() > 3 {
                return false;
            }
        }
        if (covered_axes & needed_axis_mask) != needed_axis_mask {
            return false;
        }

        // Step 3: decode constant LDS offset and 32-bit payloads written between guard and store.
        let decode_const_vgpr = |op: &Operand| -> Option<u32> {
            let Operand::Vector { reg, .. } = *op else {
                return None;
            };
            let mov_pos = (guard_pos + 1..ds_pos)
                .rev()
                .find(|&pos| inst_slice[pos].write(Reg::V(reg)).is_some())?;
            let mov_inst = &inst_slice[mov_pos];
            let Fields::Valu(ref mov_valu) = mov_inst.fields else {
                return None;
            };
            let is_plain_mov =
                mov_inst.name() == "v_mov_b32" && mov_valu.sdwa.is_none() && mov_valu.dpp.is_none();
            if !is_plain_mov {
                return None;
            }
            match mov_valu.src.as_slice() {
                [Operand::Const(code)] => crate::resource::inline(*code),
                [Operand::Literal(lit)] => Some(*lit),
                _ => None,
            }
        };

        let Some(base_byte_off) = base_op.and_then(decode_const_vgpr) else {
            return false;
        };
        let lds_word_cap = cs_io.lds_bytes() / 4;
        let mut const_stores = Vec::with_capacity(write_spans.len());
        for (idx, &(span_off, span_words)) in write_spans.iter().enumerate() {
            let Some(total_byte_off) = (span_words == 1)
                .then(|| base_byte_off.checked_add(span_off))
                .flatten()
            else {
                return false;
            };
            if (total_byte_off & 3) != 0 || (total_byte_off >> 2) >= lds_word_cap {
                return false;
            }
            let Some(const_word) = payload_ops.get(idx).and_then(decode_const_vgpr) else {
                return false;
            };
            const_stores.push((total_byte_off >> 2, const_word));
        }

        // Step 4: emit stores behind an unconditional group-origin (`flat_tid == 0`) guard.
        let flat_tid_val = match self.console_lanes {
            true => {
                self.s.flags |= flags::WAVE_OPS;
                Lower::console_thread(self)
            }
            false => {
                let entry_id = self.s.entry;
                let int_ty = self.s.t.i32;
                self.s.op(
                    entry_id,
                    "flattenedThreadIdInGroup.i32",
                    Attr::ReadNone,
                    int_ty,
                    96,
                    &[],
                )
            }
        };
        let blk_now = self.cur;
        let zero_i32 = self.s.m.i32(0);
        let is_origin_lane = self.s.m.cmp(blk_now, pred::EQ, flat_tid_val, zero_i32);
        let guard_ctx = self.begin_guarded(Some(is_origin_lane));
        let lds_sym = self.s.lds();
        let active_blk = self.cur;
        for (word_idx, imm_word) in const_stores {
            let idx_val = self.s.m.i32(word_idx);
            let imm_val = self.s.m.i32(imm_word);
            let slot_ptr = self.s.m.element(active_blk, lds_sym, idx_val);
            self.s.m.store(active_blk, slot_ptr, imm_val);
        }
        self.end_guarded(guard_ctx, &[]);
        true
    }

    /// LDS (thread-group shared memory) and `ds_swizzle`.
    fn ds(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let (dst, addr, data, offset0, offset1) = match &inst.fields {
            Fields::Ds { gds: true, .. } => return Err("GDS"),
            Fields::Ds {
                dst,
                addr,
                data,
                offset0,
                offset1,
                ..
            } => (dst, addr, data, offset0, offset1),
            _ => unreachable!(),
        };

        let name = inst.name();
        let guard = self.guard(b, i)?;
        let offset = u32::from(u16::from_le_bytes([*offset0, *offset1]));
        let c = self.cur;
        let dst_reg = dst.and_then(vector_base);
        let read_result = || dst_reg.ok_or("an LDS read result");

        // Validate the destination only after reading the source lanes.
        let write_permutation = |lower: &mut Self, value, missing| {
            let reg = dst_reg.ok_or(missing)?;
            lower.write(inst, Reg::V(reg), value, guard);
            Ok(())
        };
        // Permutes do not access LDS. Check lane availability before reading
        // any source, except for the dedicated mesh quad path.
        let is_quad_op = name == "ds_swizzle_b32" && quad_swizzle(offset);
        let mesh_quad = is_quad_op && self.s.mesh.is_some();
        if matches!(name, "ds_swizzle_b32" | "ds_bpermute_b32") && !mesh_quad {
            self.cross_lane(is_quad_op)?;
        }
        if name == "ds_swizzle_b32" {
            let raw_src = self.ds_input(inst, addr.as_ref(), "a swizzle source")?;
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
                return write_permutation(self, swizzled, "a swizzle result");
            }
            let src = self.swizzle_lane(offset);
            let r = match mesh_quad {
                true => self.quad_pick(x, src),
                false => self.read_lane(x, src),
            };
            return write_permutation(self, r, "a swizzle result");
        }
        if name == "ds_bpermute_b32" {
            // Backward lane permute: reads data from lane `(addr + offset) >> 2` within
            // the current 32-lane half-wave (masking inactive source lanes to zero).
            let at = self.ds_input(inst, addr.as_ref(), "a permute address")?;
            let x = self.ds_input(inst, data.first(), "a permute source")?;
            let at = self.byte_displacement(at, offset);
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
            let x = self.zero_inactive(x, guard);
            let r = self.read_lane(x, target_lane);
            return write_permutation(self, r, "a permute result");
        }
        match self.s.lds_dwords {
            _ if is_dead_lds_write(inst, self.dead_lds_write_min_offset) => return Ok(()),
            0 => return Err("LDS the program does not allocate"),
            _ => {}
        }
        let a = self.ds_input(inst, addr.as_ref(), "an LDS address")?;
        // When `IDLE_LDS_READS` is enabled, steer inactive-lane reads to dword 0
        // so garbage addresses in skipped lanes cannot fault out of shared memory.
        let clamp_idle_read = guard.filter(|_| IDLE_LDS_READS.get() && name.starts_with("ds_read"));
        let dword = |l: &mut Self, bytes| l.lds_pointer(a, bytes, clamp_idle_read);

        let read = name.strip_prefix("ds_read");
        let Some(suffix) = read.or_else(|| name.strip_prefix("ds_write")) else {
            return self.lds_atomic(inst, dst_reg, guard, a, offset);
        };

        // D16 selects a register half. The access width still comes from the base opcode.
        let (size, high) = if let Some(size) = suffix.strip_suffix("_d16_hi") {
            (size, Some(true))
        } else if let Some(size) = suffix.strip_suffix("_d16")
            && read.is_some()
        {
            (size, Some(false))
        } else {
            (suffix, None)
        };
        let subword = match (read.is_some(), size) {
            (true, "_u8" | "_i8") | (false, "_b8") => Some((8, u32::from(u8::MAX))),
            (true, "_u16" | "_i16") | (false, "_b16") => Some((16, u32::from(u16::MAX))),
            _ => None,
        };
        if let Some((bits, field_mask)) = subword {
            let ptr = dword(self, offset);
            let address = self.byte_displacement(a, offset);
            let three = self.s.m.i32(3);
            let within = self.s.m.bin(c, Bin::And, address, three);
            let shift = self.s.m.bin(c, Bin::Shl, within, three);
            let mask = self.s.m.i32(field_mask);
            if read.is_some() {
                let reg = Reg::V(read_result()?);
                let packed = self.s.m.load(c, ptr);
                let field = self.s.m.bin(c, Bin::LShr, packed, shift);
                let value = if size.starts_with("_i") {
                    self.signed_field(field, bits)
                } else {
                    self.s.m.bin(c, Bin::And, field, mask)
                };
                let value = match high {
                    None => value,
                    Some(upper) => self.merge_lds_half(inst, reg, value, upper)?,
                };
                self.write(inst, reg, value, guard);
            } else {
                let mut value = self.ds_input(inst, data.first(), "an LDS write")?;
                if high == Some(true) {
                    let half = self.s.m.i32(16);
                    value = self.s.m.bin(c, Bin::LShr, value, half);
                }
                self.store_lds_field(ptr, value, mask, shift, guard);
            }
            return Ok(());
        }

        // Single-element offsets are bytes. Paired offsets count elements, with
        // an extra factor of 64 in the strided encoding.
        let width = match suffix.rsplit('_').next() {
            Some("b64") => 2,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => 1,
        };
        let pair;
        let single = (offset, width);
        let elements = if suffix.starts_with('2') {
            let stride = width * if suffix.contains("st64") { 256 } else { 4 };
            pair = [*offset0, *offset1].map(|n| (u32::from(n) * stride, width));
            &pair[..]
        } else if matches!(suffix, "_b32" | "_b64" | "_b96" | "_b128") {
            std::slice::from_ref(&single)
        } else if read.is_some() {
            return Err("an LDS read of bytes or halves");
        } else {
            return Err("an LDS write of bytes or halves");
        };
        if read.is_some() {
            let first = read_result()?;
            let unwritten_bound = NonZeroU32::new(UNWRITTEN_LDS.get());
            // Flatten both elements in instruction order, with one contiguous VGPR
            // sequence even when the two memory offsets use the long stride.
            let offsets = elements
                .iter()
                .flat_map(|&(base, words)| (0..words).map(move |index| base + 4 * index));
            for (word, byte) in offsets.enumerate() {
                let ptr = dword(self, byte);
                let loaded = self.s.m.load(self.cur, ptr);
                let value = if let Some(bound) = unwritten_bound {
                    let block = self.cur;
                    let displacement = self.s.m.i32(byte);
                    let address = self.s.m.bin(block, Bin::Add, a, displacement);
                    let limit = self.s.m.i32(bound.get());
                    let unwritten = self.s.m.cmp(block, pred::IUGE, address, limit);
                    let zero = self.s.m.i32(0);
                    self.s.m.select(block, unwritten, zero, loaded)
                } else {
                    loaded
                };
                self.write(inst, Reg::V(first + word as u8), value, guard);
            }
            return Ok(());
        }
        if self.try_emit_group_origin_lds_seed(b, i, addr.as_ref(), data, elements) {
            return Ok(());
        }
        // Read the entire payload before entering the store-only block.
        let mut pending_stores = Vec::with_capacity(elements.len() * width as usize);
        for (elem_idx, &(byte_off, width_dwords)) in elements.iter().enumerate() {
            let operand = data.get(elem_idx).ok_or("an LDS write")?;
            let vals = self.vgprs(inst, operand, width_dwords as u8)?;
            for (lane_k, val_v) in vals.into_iter().enumerate() {
                pending_stores.push((byte_off + 4 * lane_k as u32, val_v));
            }
        }
        let at = self.begin_guarded(guard);
        for (off, x) in pending_stores {
            let ptr = dword(self, off);
            self.s.m.store(self.cur, ptr, x);
        }
        self.end_guarded(at, &[]);
        Ok(())
    }

    // A one-word DS input needs no temporary vector.
    fn ds_input(&mut self, inst: &Inst, operand: Option<&Operand>, missing: Why) -> Result<V, Why> {
        let Operand::Vector { reg, .. } = *operand.ok_or(missing)? else {
            return Err("a vector operand");
        };
        self.i32_of(inst.read(Reg::V(reg)).ok_or("an unread operand")?)
    }

    fn zero_inactive(&mut self, value: V, guard: Option<V>) -> V {
        let Some(active) = guard else { return value };
        let zero = self.s.m.i32(0);
        self.s.m.select(self.cur, active, value, zero)
    }

    fn swizzle_lane(&mut self, control: u32) -> V {
        let lane = self.lane_index();
        let c = self.cur;
        if control & 0x8000 == 0 {
            // Preserve the wave half while applying the three five-bit masks.
            let [keep, force, toggle] = [control | !31, (control >> 5) & 31, (control >> 10) & 31]
                .map(|mask| self.s.m.i32(mask));
            let kept = self.s.m.bin(c, Bin::And, lane, keep);
            let forced = self.s.m.bin(c, Bin::Or, kept, force);
            return self.s.m.bin(c, Bin::Xor, forced, toggle);
        }
        let [mask, step] = [3, 1].map(|n| self.s.m.i32(n));
        let local = self.s.m.bin(c, Bin::And, lane, mask);
        let shift = self.s.m.bin(c, Bin::Shl, local, step);
        self.permuted_lane(lane, control & 0xff, shift, mask, None)
    }

    fn byte_displacement(&mut self, base: V, bytes: u32) -> V {
        let delta = self.s.m.i32(bytes);
        self.s.m.bin(self.cur, Bin::Add, base, delta)
    }

    fn lds_pointer(&mut self, base: V, offset: u32, active: Option<V>) -> V {
        let address = self.byte_displacement(base, offset);
        let shift = self.s.m.i32(2);
        let index = self.s.m.bin(self.cur, Bin::LShr, address, shift);
        let index = self.zero_inactive(index, active);
        let shared = self.s.lds();
        self.s.m.element(self.cur, shared, index)
    }

    fn merge_lds_half(&mut self, inst: &Inst, reg: Reg, value: V, high: bool) -> Result<V, Why> {
        let prior = inst
            .read(reg)
            .map(|id| self.i32_of(id))
            .transpose()?
            .unwrap_or_else(|| self.s.m.i32(0));
        let c = self.cur;
        let low = self.s.m.i32(0xffff);
        let half = self.s.m.bin(c, Bin::And, value, low);
        let (keep, insert) = if high {
            let shift = self.s.m.i32(16);
            (low, self.s.m.bin(c, Bin::Shl, half, shift))
        } else {
            (self.s.m.i32(0xffff_0000), half)
        };
        Ok(self.replace_word_field(c, prior, keep, insert))
    }

    fn store_lds_field(&mut self, ptr: V, value: V, mask: V, shift: V, guard: Option<V>) {
        use super::bitcode::Rmw;
        let c = self.cur;
        let field = self.s.m.bin(c, Bin::And, value, mask);
        let [insert, clear] = [field, mask].map(|v| self.s.m.bin(c, Bin::Shl, v, shift));
        let all = self.s.m.i32(u32::MAX);
        let preserve = self.s.m.bin(c, Bin::Xor, clear, all);
        // Separate atomics let other lanes update disjoint fields in the same word.
        let block = self.begin_guarded(guard);
        self.s.m.atomic(self.cur, Rmw::And, ptr, preserve);
        self.s.m.atomic(self.cur, Rmw::Or, ptr, insert);
        self.end_guarded(block, &[]);
    }

    fn lds_atomic(
        &mut self,
        inst: &Inst,
        dst: Option<u8>,
        guard: Option<V>,
        base: V,
        offset: u32,
    ) -> Result<(), Why> {
        use super::bitcode::Rmw;
        enum Atomic {
            Native(Rmw),
            CompareStore,
            Float { max: bool },
        }
        let Fields::Ds { data, .. } = &inst.fields else {
            unreachable!()
        };
        // Decode both return forms without constructing a temporary opcode string.
        let operation = match inst.name() {
            "ds_add_u32" | "ds_add_rtn_u32" => Atomic::Native(Rmw::Add),
            "ds_sub_u32" | "ds_sub_rtn_u32" => Atomic::Native(Rmw::Sub),
            "ds_and_b32" | "ds_and_rtn_b32" => Atomic::Native(Rmw::And),
            "ds_or_b32" | "ds_or_rtn_b32" => Atomic::Native(Rmw::Or),
            "ds_xor_b32" | "ds_xor_rtn_b32" => Atomic::Native(Rmw::Xor),
            "ds_min_i32" | "ds_min_rtn_i32" => Atomic::Native(Rmw::Min),
            "ds_max_i32" | "ds_max_rtn_i32" => Atomic::Native(Rmw::Max),
            "ds_min_u32" | "ds_min_rtn_u32" => Atomic::Native(Rmw::UMin),
            "ds_max_u32" | "ds_max_rtn_u32" => Atomic::Native(Rmw::UMax),
            "ds_wrxchg_b32" | "ds_wrxchg_rtn_b32" => Atomic::Native(Rmw::Xchg),
            "ds_cmpst_b32" | "ds_cmpst_rtn_b32" => Atomic::CompareStore,
            "ds_min_f32" | "ds_min_rtn_f32" => Atomic::Float { max: false },
            "ds_max_f32" | "ds_max_rtn_f32" => Atomic::Float { max: true },
            _ => return Err("an LDS operation"),
        };
        let input = self.ds_input(inst, data.first(), "an LDS atomic")?;
        let replacement = data
            .get(1)
            .map(|op| self.ds_input(inst, Some(op), "an LDS atomic"))
            .transpose()?;
        let output = dst.map(Reg::V);
        let old = output
            .and_then(|reg| inst.read(reg))
            .and_then(|id| self.i32_of(id).ok());
        let inactive = old.unwrap_or(self.s.m.i32(0));
        let ptr = self.lds_pointer(base, offset, None);
        let block = self.begin_guarded(guard);
        let previous = match operation {
            Atomic::Float { max } => self.lds_float_min_max(ptr, input, max),
            Atomic::Native(Rmw::Add) if super::by_hash::current_lowering().exchanged_adds => {
                self.lds_exchanged_add(ptr, input)
            }
            Atomic::Native(op) => self.s.m.atomic(self.cur, op, ptr, input),
            Atomic::CompareStore => {
                self.s
                    .m
                    .cmpxchg(self.cur, ptr, input, replacement.ok_or("an LDS compare")?)
            }
        };
        let merged = self.end_guarded(block, &[(previous, inactive)])[0];
        if let Some(reg) = output {
            self.write(inst, reg, merged, None);
        }
        Ok(())
    }

    /// Emits an atomic LDS integer addition via CAS loop when per-hash
    /// `exchanged_adds` is requested.
    fn lds_exchanged_add(&mut self, ptr: V, delta: V) -> V {
        self.lds_retry(ptr, |lower, old| {
            lower.s.m.bin(lower.cur, Bin::Add, old, delta)
        })
    }

    /// Feed a failed compare-exchange's observed bits into the next attempt.
    fn lds_retry(&mut self, ptr: V, update: impl FnOnce(&mut Self, V) -> V) -> V {
        let entry_blk = self.cur;
        let initial = self.s.m.load(entry_blk, ptr);
        let loop_blk = self.s.m.new_block();
        let done_blk = self.s.m.new_block();
        self.s.m.terminate(entry_blk, Term::Br(loop_blk));
        let cur_val = self.s.m.phi(loop_blk, self.s.t.i32);
        self.cur = loop_blk;
        let next_val = update(self, cur_val);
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
        self.lds_retry(p, |lower, old| lower.lds_float_pick(old, data, max))
    }

    /// What `ds_max_f32` (`max`) or `ds_min_f32` writes over the dword
    /// `mem` with `data` (float bits; see [`Lower::lds_float_min_max`]).
    fn lds_float_pick(&mut self, mem: V, data: V, max: bool) -> V {
        let c = self.cur;
        let [magnitude, infinity, quiet, zero] =
            [0x7fff_ffff, 0x7f80_0000, 0x0040_0000, 0].map(|bits| self.s.m.i32(bits));

        // Mirror negative magnitudes so signed integer comparison orders -0 below +0.
        let [incoming, resident] = [data, mem].map(|bits| {
            let sign_bit = self.s.m.i32(31);
            let sign = self.s.m.bin(c, Bin::AShr, bits, sign_bit);
            let reverse = self.s.m.bin(c, Bin::And, sign, magnitude);
            self.s.m.bin(c, Bin::Xor, bits, reverse)
        });
        let order = if max { pred::SGT } else { pred::SLT };
        let wins = self.s.m.cmp(c, order, incoming, resident);
        let ordered = self.s.m.select(c, wins, data, mem);

        let is_nan = |lower: &mut Self, bits| {
            let abs = lower.s.m.bin(c, Bin::And, bits, magnitude);
            lower.s.m.cmp(c, pred::IUGT, abs, infinity)
        };
        let [data_nan, mem_nan] = [data, mem].map(|bits| is_nan(self, bits));
        let prefer_data = self.s.m.select(c, mem_nan, data, ordered);
        let pair = self.s.m.bin(c, Bin::And, data_nan, mem_nan);
        let yes = self.s.m.bool(true);
        let single = self.s.m.bin(c, Bin::Xor, pair, yes);
        let prefer_mem = self.s.m.bin(c, Bin::And, data_nan, single);
        let number_or_quiet = self.s.m.select(c, prefer_mem, mem, prefer_data);

        // Override in priority order. A signalling input beats even a signalling resident.
        [mem, data]
            .into_iter()
            .fold(number_or_quiet, |fallback, bits| {
                let quieted = self.s.m.bin(c, Bin::Or, bits, quiet);
                let nan = is_nan(self, bits);
                let flag = self.s.m.bin(c, Bin::And, bits, quiet);
                let clear = self.s.m.cmp(c, pred::EQ, flag, zero);
                let signalling = self.s.m.bin(c, Bin::And, nan, clear);
                self.s.m.select(c, signalling, quieted, fallback)
            })
    }

    // ---- instructions ----

    fn inst(&mut self, b: usize, i: usize) -> Result<(), Stop> {
        let inst: &'a Inst = &self.x.p.blocks[b].insts[i];
        let offset = inst.machine.offset;
        let name = inst.name();
        (self.cur_inst, self.cur_site) = (i, (b, i));
        self.local_ok = ["s_bcnt1_i32_", "s_ff1_i32_", "v_mbcnt_"]
            .iter()
            .any(|prefix| name.starts_with(prefix));
        self.mask_ok = match (self.mask_data, self.local_ok) {
            // Mesh waves may only evaluate first-lane uniformity locally.
            (MaskData::None, _) => self.uniform_test(inst),
            (MaskData::Host, false) => matches!(
                name,
                "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_u64" | "s_cmp_lg_u64"
            ),
            (MaskData::Host, true) | (MaskData::Console, _) => true,
        };

        // Only ordinary LDS accesses can require a split-wave rendezvous.
        let lds_access = matches!(inst.fields, Fields::Ds { .. })
            && !name.starts_with("ds_swizzle")
            && !name.contains("permute");
        let global_load = name.starts_with("global_load_");
        let lds_read = name.starts_with("ds_read");
        let effect = match inst.fields {
            Fields::Exp { .. } => true,
            _ if name == "s_barrier"
                || ["store", "atomic"].iter().any(|part| name.contains(part)) =>
            {
                true
            }
            Fields::Flat { .. } => !global_load,
            Fields::Ds { .. } => lds_access && !lds_read,
            _ => false,
        };
        // Inert waves can skip a span only if every operation is a pure load.
        let is_pure_load = !effect
            && match inst.fields {
                Fields::Smem { .. } | Fields::Buffer { .. } | Fields::Image { .. } => true,
                Fields::Flat { .. } | Fields::Ds { .. } => global_load || lds_read,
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
            && lds_access
            && !is_dead_lds_write(inst, self.dead_lds_write_min_offset)
            && self.lds_meet.as_ref().is_none_or(|(conv, _)| conv[b]);
        if emit_lds_sync {
            let elided = if lds_read {
                self.lds_left.reads.contains(&(b, i))
            } else {
                self.lds_left.stores.contains(&(b, i))
            };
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
        // A failed ray test must stop immediately, even if its result is dead.
        let bvh = matches!(inst.fields, Fields::Image { .. }) && name.starts_with("image_bvh");
        if let Some(alive) = span_live {
            let result = self.lower_in_load_span(inst, alive, |lower| match inst.fields {
                Fields::Smem { .. } => lower.smem(inst, (b, i)),
                Fields::Image { .. } if bvh => lower.bvh(inst, b, i),
                Fields::Image { .. } => lower.image(inst, b, i),
                Fields::Buffer { .. } => lower.buffer(inst, b, i),
                Fields::Ds { .. } => lower.ds(inst, b, i),
                _ => lower.flat(inst, b, i),
            });
            return self.finish_instruction(inst, result, bvh);
        }
        if let Some(synth) = super::sites::Synthetic::of(&inst.machine) {
            return self
                .synthetic(inst, b, i, synth)
                .map_err(|reason| unsupported(offset, reason));
        }
        let r = match &inst.fields {
            _ if self.made_of.evals.contains(&self.cur_site) => self.make(inst, b, i),
            Fields::Sop { .. } => self.sop(inst),
            Fields::Sopp { .. } => {
                if name == "s_barrier" && !self.no_barrier.contains(&b) {
                    // Threadgroup and TGSM, plus the UAV fence when needed.
                    self.meets.push(self.cur_ir);
                    let flags = self.s.m.i32(if self.writes_uavs { 11 } else { 9 });
                    self.s.op(
                        self.cur,
                        "barrier",
                        Attr::NoDuplicate,
                        self.s.t.void,
                        80,
                        &[flags],
                    );
                }
                Ok(())
            }
            Fields::Valu(_) if !name.starts_with("v_interp_") => self.valu(inst, b, i),
            Fields::Valu(_) | Fields::Vintrp { .. } => self.interp(inst, self.cur_site),
            Fields::Smem { .. } => self.smem(inst, self.cur_site),
            _ if bvh => return self.bvh(inst, b, i).map_err(|why| unsupported(offset, why)),
            Fields::Image { .. } => self.image(inst, b, i),
            Fields::Buffer { .. } => self.buffer(inst, b, i),
            Fields::Exp { .. } => self.export(b, i),
            Fields::Ds { .. } => self.ds(inst, b, i),
            Fields::Flat { .. } => match name.strip_prefix("global_") {
                Some(_) => self.flat(inst, b, i),
                None => Err("flat memory"),
            },
        };
        self.finish_instruction(inst, r, effect)
    }

    /// Defer a pure instruction's failure until a consumer needs the result.
    fn finish_instruction(
        &mut self,
        inst: &Inst,
        result: Result<(), Why>,
        effect: bool,
    ) -> Result<(), Stop> {
        let Err(reason) = result else { return Ok(()) };
        if effect {
            return Err(unsupported(inst.machine.offset, reason));
        }
        for &(_, value) in &inst.writes {
            self.vals.insert(value, Val::Missing(reason));
            self.floats.remove(&value);
        }
        Ok(())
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
        if self.stale.contains(&v)
            || (self.mask_data != MaskData::Console && self.is_lane_mask_word(v))
        {
            return true;
        }
        match self.phi_at.get(&v) {
            None => false,
            Some(_) if seen.contains(&v) => true,
            Some(&(block, index)) => {
                seen.push(v);
                for &input in &self.x.p.blocks[block].phis[index].args {
                    if !self.dead(input, seen) {
                        return false;
                    }
                }
                true
            }
        }
    }

    /// `s_bcnt1_i32_b*` of the lanes that differ from the first lane's value:
    /// `v_readfirstlane_b32 s, v`, `v_cmp_eq_u32 m, s, v`, `s_xor_b* d, m, exec`. The
    /// compiler tests a value for being the same in the whole wave this way, to take a
    /// scalar path; both paths give each lane the same result, so the lanes of a host
    /// wave may ask it of their own first lane, whatever the wave's size.
    fn uniform_test(&self, inst: &Inst) -> bool {
        let scalar = |owner: &Inst, operand: &Operand| match *operand {
            Operand::Scalar {
                code: NULL | EXEC, ..
            } => None,
            Operand::Scalar { code, .. } => owner.read(Reg::S(code)),
            _ => None,
        };
        let definition = |id: Value| {
            let &block = self.def_block.get(&id)?;
            self.x.p.blocks[block]
                .insts
                .iter()
                .find(|op| op.writes.iter().any(|&(_, dst)| dst == id))
        };
        let count = match &inst.fields {
            Fields::Sop { src, .. } if inst.name().starts_with("s_bcnt1_i32_") => src,
            _ => return false,
        };
        let Some(xor) = count
            .first()
            .and_then(|o| scalar(inst, o))
            .and_then(definition)
        else {
            return false;
        };
        let Fields::Sop { src: inputs, .. } = &xor.fields else {
            return false;
        };
        let has_exec = inputs
            .iter()
            .any(|op| matches!(op, Operand::Scalar { code: EXEC, .. }));
        if !has_exec || !matches!(xor.name(), "s_xor_b32" | "s_xor_b64") {
            return false;
        }
        let predicate = inputs.iter().find_map(|op| scalar(xor, op));
        let Some(cmp) = predicate.and_then(definition) else {
            return false;
        };
        let f = match (&cmp.fields, cmp.name()) {
            (Fields::Valu(v), "v_cmp_eq_u32" | "v_cmp_eq_i32")
                if v.sdwa.is_none() && v.dpp.is_none() =>
            {
                v
            }
            _ => return false,
        };
        let vector = |owner: &Inst, operand: &Operand| match *operand {
            Operand::Vector { reg, .. } => owner.read(Reg::V(reg)),
            _ => None,
        };
        let Some(lanes) = f.src.iter().find_map(|op| vector(cmp, op)) else {
            return false;
        };
        let origin = f
            .src
            .iter()
            .find_map(|op| scalar(cmp, op))
            .and_then(definition);
        let Some(first) = origin.filter(|op| op.name() == "v_readfirstlane_b32") else {
            return false;
        };
        let Fields::Valu(read) = &first.fields else {
            return false;
        };
        read.src.first().and_then(|op| vector(first, op)) == Some(lanes)
    }

    // Numeric uses include either word. SOP mask producers test the low word alone.
    fn is_lane_mask_word(&self, value: Value) -> bool {
        let st = self.x.st;
        st.masks.contains_key(&value) || st.highs.contains_key(&value)
    }

    fn sop(&mut self, inst: &Inst) -> Result<(), Why> {
        let Fields::Sop { dst, src, imm } = &inst.fields else {
            unreachable!()
        };
        const UNMODELED: Why = "a register the emitter does not model";
        let name = inst.name();
        let scc = inst.write(Reg::Scc);
        let output = |half| match *dst {
            Some(Operand::Scalar { code, .. }) => inst.write(Reg::S(code + half)),
            _ => None,
        };
        let lo = output(0);
        // Only a low mask word identifies a producer. The high word can be data.
        if lo.and_then(|id| self.x.st.masks.get(&id)).is_some()
            || inst.write(Reg::S(EXEC)).is_some()
        {
            return Err(LANE_MASK);
        }
        match name {
            "s_getpc_b64" => {
                // Keep the program-relative address as a low/high pair across joins.
                let high = self.s.m.i32(0);
                let next = self.s.m.i32(inst.machine.offset as u32 + 4);
                for (dst, word) in [(lo, next), (output(1), high)] {
                    self.set(dst, Val::I32(word));
                }
                return Ok(());
            }
            "s_setreg_imm32_b32" | "s_setreg_b32" | "s_swappc_b64" | "s_version" => {
                return Err(UNMODELED);
            }
            _ if name.starts_with("s_waitcnt") => return Err(UNMODELED),
            _ => {}
        }
        if name.starts_with("s_bitcmp") || name.starts_with("s_cmp_") || name.starts_with("s_cmpk_")
        {
            let test = self.sop_test(inst, src, imm.unwrap_or_default())?;
            self.set(scc, Val::Bit(test));
            return Ok(());
        }
        if matches!(name.rsplit_once('_'), Some((_, "b64" | "i64" | "u64"))) {
            return self.sop_wide(inst, src, lo, output(1), scc);
        }

        let c = self.cur;
        let literal = i32::from(imm.unwrap_or_default() as i16) as u32;
        // SOPK arithmetic consumes the old destination, then the signed immediate.
        let previous = |l: &mut Self| l.operand(inst, dst.as_ref().ok_or("a missing operand")?);
        let updates_dst = matches!(name, "s_addk_i32" | "s_mulk_i32");
        let src32 = |l: &mut Self, k: usize| {
            if updates_dst {
                if k == 0 {
                    return previous(l);
                }
                return Ok(l.s.m.i32(literal));
            }
            l.operand(inst, src.get(k).ok_or("a missing operand")?)
        };
        let pair = |l: &mut Self| -> Result<_, Why> { Ok((src32(l, 0)?, src32(l, 1)?)) };
        let (r, carry) = match name {
            "s_mov_b32" => (src32(self, 0)?, None),
            "s_movk_i32" => (self.s.m.i32(literal), None),
            "s_cselect_b32" => {
                let select = self.scc_in(inst)?;
                let (yes, no) = pair(self)?;
                (self.s.m.select(c, select, yes, no), None)
            }
            "s_sext_i32_i16" | "s_sext_i32_i8" => {
                let raw_src = src32(self, 0)?;
                let mode_sel = if name == "s_sext_i32_i8" { 0 } else { 4 };
                (self.select_bits(raw_src, mode_sel, true), None)
            }
            "s_brev_b32" => {
                let input = src32(self, 0)?;
                (
                    self.s
                        .op(c, "unary.i32", Attr::ReadNone, self.s.t.i32, 30, &[input]),
                    None,
                )
            }
            "s_add_u32" | "s_sub_u32" | "s_addc_u32" | "s_subb_u32" => {
                let (a, b) = pair(self)?;
                let incoming = match name {
                    "s_addc_u32" | "s_subb_u32" => Some(self.scc_in(inst)?),
                    _ => None,
                };
                let (sum, flag) = self.add_sub_carry(c, name.starts_with("s_add"), a, b, incoming);
                (sum, Some(flag))
            }
            "s_add_i32" | "s_addk_i32" | "s_sub_i32" | "s_mul_i32" | "s_mulk_i32" => {
                let (a, b) = pair(self)?;
                let op = match name {
                    "s_sub_i32" => Bin::Sub,
                    "s_mul_i32" | "s_mulk_i32" => Bin::Mul,
                    _ => Bin::Add,
                };
                (self.s.m.bin(c, op, a, b), None)
            }
            "s_mul_hi_u32" | "s_mul_hi_i32" => {
                let (a, b) = pair(self)?;
                (self.mul_hi(a, b, name == "s_mul_hi_i32"), None)
            }
            "s_flbit_i32_b32" | "s_flbit_i32" | "s_ff1_i32_b32" | "s_bcnt1_i32_b32" => {
                let opcode = match name {
                    "s_bcnt1_i32_b32" => 31,
                    "s_ff1_i32_b32" => 32,
                    "s_flbit_i32_b32" => 33,
                    _ => 34,
                };
                let word = src32(self, 0)?;
                (self.scalar_bit_op(word, opcode), None)
            }
            "s_bcnt0_i32_b32" => {
                let raw_src = src32(self, 0)?;
                let set_bits = self.scalar_bit_op(raw_src, 31);
                let bits32 = self.s.m.i32(32);
                (self.s.m.bin(c, Bin::Sub, bits32, set_bits), None)
            }
            "s_bfe_u32" | "s_bfe_i32" => {
                // src1: offset in bits 0-4, width in bits 16-22.
                let (a, b) = pair(self)?;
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
            "s_not_b32" => {
                let word = src32(self, 0)?;
                let ones = self.s.m.i32(u32::MAX);
                (self.s.m.bin(c, Bin::Xor, word, ones), None)
            }
            "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" => {
                let (word, count) = pair(self)?;
                let amount = self.masked_scalar(count, 31);
                let shift = Self::scalar_shift_op(name);
                (self.s.m.bin(c, shift, word, amount), None)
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
                let (a, b) = pair(self)?;
                let (p, op_code) = match name {
                    "s_min_u32" => (pred::IULT, 40u32),
                    "s_max_u32" => (pred::IUGT, 39u32),
                    "s_min_i32" => (pred::SLT, 38u32),
                    _ => (pred::SGT, 37u32),
                };
                // The strict comparison drives SCC on both backends, including ties.
                let take_first = self.s.m.cmp(c, p, a, b);
                let value = match host_float_bits() {
                    0 => self.s.m.select(c, take_first, a, b),
                    _ => super::pegasus_lower::emit_int_minmax(&mut self.s, c, op_code, a, b),
                };
                (value, Some(take_first))
            }
            "s_abs_i32" => {
                let input = src32(self, 0)?;
                let zero = self.s.m.i32(0);
                let negative = self.s.m.cmp(c, pred::SLT, input, zero);
                let magnitude = self.s.m.bin(c, Bin::Sub, zero, input);
                (self.s.m.select(c, negative, magnitude, input), None)
            }
            "s_bitset0_b32" | "s_bitset1_b32" => {
                let old = previous(self)?;
                let index = src32(self, 0)?;
                let [wrap, one] = [31, 1].map(|n| self.s.m.i32(n));
                let shift = self.s.m.bin(c, Bin::And, index, wrap);
                let bit = self.s.m.bin(c, Bin::Shl, one, shift);
                let (op, mask) = if name == "s_bitset0_b32" {
                    let all = self.s.m.i32(u32::MAX);
                    (Bin::And, self.s.m.bin(c, Bin::Xor, bit, all))
                } else {
                    (Bin::Or, bit)
                };
                (self.s.m.bin(c, op, old, mask), None)
            }
            "s_bfm_b32" => {
                let (width, base) = pair(self)?;
                let [wrap, one] = [31, 1].map(|n| self.s.m.i32(n));
                let [length, position] = [width, base].map(|v| self.s.m.bin(c, Bin::And, v, wrap));
                let end = self.s.m.bin(c, Bin::Shl, one, length);
                let field = self.s.m.bin(c, Bin::Sub, end, one);
                (self.s.m.bin(c, Bin::Shl, field, position), None)
            }
            _ => {
                let logic = Self::scalar_logic(name).ok_or(name)?;
                let (a, b) = pair(self)?;
                let ones = self.s.m.i32(u32::MAX);
                (self.logic_word(logic, a, b, ones), None)
            }
        };

        self.set(lo, Val::I32(r));
        let Some(flag) = scc else { return Ok(()) };
        let status = match (carry, name) {
            (Some(bit), _) => Val::Bit(bit),
            (
                None,
                "s_mov_b32" | "s_movk_i32" | "s_cselect_b32" | "s_brev_b32" | "s_mul_i32"
                | "s_mulk_i32",
            ) => return Ok(()),
            (None, "s_add_i32" | "s_addk_i32" | "s_sub_i32") => {
                Val::Missing("the carry of a scalar operation")
            }
            _ => self.nonzero_scalar(r),
        };
        self.vals.insert(flag, status);
        Ok(())
    }

    fn nonzero_scalar(&mut self, word: V) -> Val {
        let zero = self.s.m.i32(0);
        Val::Bit(self.s.m.cmp(self.cur, pred::NE, word, zero))
    }

    fn scalar_bit_op(&mut self, word: V, opcode: u32) -> V {
        self.s.op(
            self.cur,
            "unaryBits.i32",
            Attr::ReadNone,
            self.s.t.i32,
            opcode,
            &[word],
        )
    }

    fn masked_scalar(&mut self, value: V, mask: u32) -> V {
        self.mask_at(self.cur, value, mask)
    }

    fn mask_at(&mut self, block: usize, value: V, mask: u32) -> V {
        let bits = self.s.m.i32(mask);
        self.s.m.bin(block, Bin::And, value, bits)
    }

    fn scalar_shift_op(name: &str) -> Bin {
        match name {
            "s_lshl_b32" | "s_lshl_b64" => Bin::Shl,
            "s_lshr_b32" | "s_lshr_b64" => Bin::LShr,
            _ => Bin::AShr,
        }
    }

    // Decode the boolean function once for either width. Complements apply to the
    // right input (andn2/orn2) or the final result (nand/nor/xnor).
    fn scalar_logic(name: &str) -> Option<(Bin, bool, bool)> {
        let (op, "b32" | "b64") = name.rsplit_once('_')? else {
            return None;
        };
        let bin = match op {
            "s_and" | "s_andn2" | "s_nand" => Bin::And,
            "s_or" | "s_orn2" | "s_nor" => Bin::Or,
            "s_xor" | "s_xnor" => Bin::Xor,
            _ => return None,
        };
        Some((
            bin,
            op.ends_with("n2"),
            matches!(op, "s_nand" | "s_nor" | "s_xnor"),
        ))
    }

    fn logic_word(
        &mut self,
        (op, invert_rhs, invert_result): (Bin, bool, bool),
        a: V,
        b: V,
        ones: V,
    ) -> V {
        let c = self.cur;
        let right = if invert_rhs {
            self.s.m.bin(c, Bin::Xor, b, ones)
        } else {
            b
        };
        let result = self.s.m.bin(c, op, a, right);
        if invert_result {
            self.s.m.bin(c, Bin::Xor, result, ones)
        } else {
            result
        }
    }

    // A 64-bit source is read in register order. Only inline constants sign-extend.
    fn scalar_half(&mut self, inst: &Inst, operand: Option<&Operand>, part: u8) -> Result<V, Why> {
        match operand {
            Some(&Operand::Scalar { code, .. }) if code != NULL => {
                let id = inst.read(Reg::S(code + part)).ok_or("an unread operand")?;
                self.i32_of(id)
            }
            Some(op) if part == 0 => self.operand(inst, op),
            Some(Operand::Const(code)) => {
                let bits = crate::resource::inline(*code).ok_or("a special operand")?;
                Ok(self.s.m.i32(((bits as i32) >> 31) as u32))
            }
            _ => Ok(self.s.m.i32(0)),
        }
    }

    fn sop_test(&mut self, inst: &Inst, src: &[Operand], imm: u16) -> Result<V, Why> {
        let c = self.cur;
        let name = inst.name();
        let word = |l: &mut Self, index: usize| {
            l.operand(inst, src.get(index).ok_or("a missing operand")?)
        };
        if let Some(test) = name.strip_prefix("s_bitcmp") {
            let bit = word(self, 1)?;
            let amount = self.masked_scalar(bit, 31);
            let input = if test.ends_with("_b64") {
                let low = self.scalar_half(inst, src.first(), 0)?;
                let high = self.scalar_half(inst, src.first(), 1)?;
                let half = self.masked_scalar(bit, 32);
                let zero = self.s.m.i32(0);
                let upper = self.s.m.cmp(c, pred::NE, half, zero);
                self.s.m.select(c, upper, high, low)
            } else {
                word(self, 0)?
            };
            let shifted = self.s.m.bin(c, Bin::LShr, input, amount);
            let selected = self.masked_scalar(shifted, 1);
            let expected = self.s.m.i32(u32::from(test.starts_with('1')));
            return Ok(self.s.m.cmp(c, pred::EQ, selected, expected));
        }

        let (op, immediate) = match name.strip_prefix("s_cmpk_") {
            Some(op) => (op, true),
            None => (
                name.strip_prefix("s_cmp_").ok_or("a scalar compare")?,
                false,
            ),
        };
        if !immediate && op.ends_with("_u64") {
            let mut equal = |part| -> Result<V, Why> {
                let lhs = self.scalar_half(inst, src.first(), part)?;
                let rhs = self.scalar_half(inst, src.get(1), part)?;
                Ok(self.s.m.cmp(c, pred::EQ, lhs, rhs))
            };
            let (low, high) = (equal(0)?, equal(1)?);
            let same = self.s.m.bin(c, Bin::And, low, high);
            if op.starts_with("lg") {
                let yes = self.s.m.bool(true);
                return Ok(self.s.m.bin(c, Bin::Xor, same, yes));
            }
            return Ok(same);
        }

        let signed = op.ends_with("_i32");
        let (lhs, rhs) = if immediate {
            let value = if signed {
                i32::from(imm as i16) as u32
            } else {
                u32::from(imm)
            };
            let rhs = self.s.m.i32(value);
            (word(self, 0)?, rhs)
        } else if op.ends_with("64") {
            return Err("a 64-bit scalar compare");
        } else {
            (word(self, 0)?, word(self, 1)?)
        };
        let predicates = match op.get(..2) {
            Some("eq") => [pred::EQ; 2],
            Some("lg") => [pred::NE; 2],
            Some("gt") => [pred::IUGT, pred::SGT],
            Some("ge") => [pred::IUGE, pred::SGE],
            Some("lt") => [pred::IULT, pred::SLT],
            Some("le") => [pred::IULE, pred::SLE],
            _ => return Err("a scalar compare"),
        };
        Ok(self.s.m.cmp(c, predicates[usize::from(signed)], lhs, rhs))
    }

    fn sop_wide(
        &mut self,
        inst: &Inst,
        src: &[Operand],
        lo: Option<Value>,
        hi: Option<Value>,
        scc: Option<Value>,
    ) -> Result<(), Why> {
        let name = inst.name();
        let c = self.cur;
        let half = |l: &mut Self, input: usize, part| l.scalar_half(inst, src.get(input), part);
        let (low, high) = match name {
            "s_bcnt1_i32_b64" | "s_bcnt0_i32_b64" => {
                let lo_half = half(self, 0, 0)?;
                let hi_half = half(self, 0, 1)?;
                let i32_ty = self.s.t.i32;
                let lo_pop = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, i32_ty, 31, &[lo_half]);
                let hi_pop = self
                    .s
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
                return Ok(());
            }
            "s_ff1_i32_b64" => {
                let a = half(self, 0, 0)?;
                let b = half(self, 0, 1)?;
                let [first, second] = [a, b].map(|v| self.scalar_bit_op(v, 32));
                let [zero, width] = [0, 32].map(|n| self.s.m.i32(n));
                let position = self.s.m.bin(c, Bin::Add, second, width);
                // An empty upper word retains DXIL's -1 sentinel.
                let empty = self.s.m.cmp(c, pred::EQ, b, zero);
                let upper = self.s.m.select(c, empty, second, position);
                let found = self.s.m.cmp(c, pred::NE, a, zero);
                let result = self.s.m.select(c, found, first, upper);
                self.set(lo, Val::I32(result));
                return Ok(());
            }
            "s_mov_b64" | "s_cselect_b64" => {
                let condition = (name == "s_cselect_b64")
                    .then(|| self.scc_in(inst))
                    .transpose()?;
                for (part, dst) in [(0, lo), (1, hi)] {
                    let left = half(self, 0, part);
                    let value = if let Some(cond) = condition {
                        let yes = left?;
                        let no = half(self, 1, part)?;
                        Val::I32(self.s.m.select(c, cond, yes, no))
                    } else {
                        // A move preserves a known half even if its neighbour is missing.
                        left.map_or_else(Val::Missing, Val::I32)
                    };
                    self.set(dst, value);
                }
                return Ok(());
            }
            "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                let low = half(self, 0, 0)?;
                let high = half(self, 0, 1)?;
                let shift = self.operand(inst, src.get(1).ok_or("a missing operand")?)?;
                self.s.flags |= flags::INT64;
                let word = self.join64(low, high);
                let count = self.masked_scalar(shift, 63);
                let wide = self.s.m.int(64);
                let amount = self.s.m.cast(c, Cast::ZExt, count, wide);
                let result = self.s.m.bin(c, Self::scalar_shift_op(name), word, amount);
                self.split64(result)
            }
            "s_not_b64" => {
                let ones = self.s.m.i32(u32::MAX);
                let mut invert = |part| -> Result<V, Why> {
                    let value = half(self, 0, part)?;
                    Ok(self.s.m.bin(c, Bin::Xor, value, ones))
                };
                (invert(0)?, invert(1)?)
            }
            _ => {
                let logic = Self::scalar_logic(name).ok_or(name)?;
                let ones = self.s.m.i32(u32::MAX);
                let mut apply = |part| -> Result<V, Why> {
                    let a = half(self, 0, part)?;
                    let b = half(self, 1, part)?;
                    Ok(self.logic_word(logic, a, b, ones))
                };
                (apply(0)?, apply(1)?)
            }
        };
        self.set(lo, Val::I32(low));
        self.set(hi, Val::I32(high));
        let combined = self.s.m.bin(c, Bin::Or, low, high);
        let flag = self.nonzero_scalar(combined);
        self.set(scc, flag);
        Ok(())
    }

    /// `a + b (+ cin)` or `a - b (- cin)` with the carry (borrow) out, as the
    /// scalar and vector add-with-carry instructions set it.
    fn add_sub_carry(&mut self, c: usize, add: bool, a: V, b: V, cin: Option<V>) -> (V, V) {
        let (operation, boundary) = if add {
            (Bin::Add, u32::MAX)
        } else {
            (Bin::Sub, 0)
        };
        let partial = self.s.m.bin(c, operation, a, b);
        let (lhs, rhs) = if add { (partial, a) } else { (a, b) };
        let overflow = self.s.m.cmp(c, pred::IULT, lhs, rhs);
        let Some(input) = cin else {
            return (partial, overflow);
        };

        // An incoming one can also wrap the partial sum or borrow from zero.
        let delta = self.s.m.cast(c, Cast::ZExt, input, self.s.t.i32);
        let result = self.s.m.bin(c, operation, partial, delta);
        let limit = self.s.m.i32(boundary);
        let at_limit = self.s.m.cmp(c, pred::EQ, partial, limit);
        let propagated = self.s.m.bin(c, Bin::And, input, at_limit);
        (result, self.s.m.bin(c, Bin::Or, overflow, propagated))
    }

    fn scc_in(&mut self, inst: &Inst) -> Result<V, Why> {
        let flag = inst.read(Reg::Scc).ok_or("an unread SCC")?;
        self.scc_value(flag)
    }

    fn scc_value(&mut self, flag: Value) -> Result<V, Why> {
        match self.get(flag) {
            Ok(Val::Bit(bit)) => Ok(bit),
            Ok(_) => Err("SCC without a value"),
            Err(_) if self.x.st.scc_some.contains_key(&flag) => self.scc_some(flag),
            Err(why) => Err(why),
        }
    }

    fn scalar_load_width(suffix: &str) -> Option<u32> {
        match suffix {
            "" => Some(1),
            "x2" => Some(2),
            "x4" => Some(4),
            "x8" => Some(8),
            "x16" => Some(16),
            _ => None,
        }
    }

    /// Validate the register class before the width. Code table loads distinguish the two errors.
    fn scalar_load(
        fields: &Fields,
        suffix: Option<&str>,
        bad_dst: Why,
        bad_width: Why,
    ) -> Result<(u8, u32), Why> {
        match fields {
            Fields::Smem {
                data: Some(Operand::Scalar { code, .. }),
                ..
            } => {
                let width = suffix.and_then(Self::scalar_load_width).ok_or(bad_width)?;
                Ok((*code, width))
            }
            _ => Err(bad_dst),
        }
    }

    fn resource_at(&self, site: Site, missing: Why) -> Result<&'a Source, Why> {
        self.descriptors.get(&(site, false)).copied().ok_or(missing)
    }

    fn smem(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        let Fields::Smem {
            offset, soffset, ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if let Some(&address) = self.scalar.get(&site) {
            match address.param {
                CODE => return self.code_smem(inst, address),
                MEMORY => return self.memory_smem(inst),
                _ => {}
            }
        }
        let Some(suffix) = inst.name().strip_prefix("s_buffer_load_dword") else {
            return self.descriptor_dwords_as_data(inst, site);
        };
        const BUFFER_LOAD: Why = "a scalar buffer load";
        let (code, count) =
            Self::scalar_load(&inst.fields, Some(suffix), BUFFER_LOAD, BUFFER_LOAD)?;
        let src = self.resource_at(site, "an untracked descriptor")?;
        let kind = self.used_kind(src);
        let c = self.cur;
        let (base, extra) = self.built_offset(src)?;
        let start = base.wrapping_add(*offset as u32);
        let mut addr = self.s.m.i32(start);
        if let Some(dynamic) = extra {
            addr = self.s.m.bin(c, Bin::Add, addr, dynamic);
        }
        let indirect = !matches!(soffset, Operand::Scalar { code: NULL, .. });
        if indirect {
            let delta = self.operand(inst, soffset)?;
            addr = self.s.m.bin(c, Bin::Add, addr, delta);
        }
        if let Source::Built {
            address: Address { param: CODE, .. },
            ..
        } = src
        {
            return self.load_code_words(inst, code, addr, count);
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
        if kind.is_none()
            && let Some(stride) = self.slot_stride(src)?
        {
            let zero = self.s.m.i32(0);
            let raw_slot = self.s.m.cmp(self.cur, pred::NE, stride, zero);
            let at = self.begin_guarded(Some(raw_slot));
            let h = self.handle(site, src, false, RAW_BUFFER_PROPS)?;
            // Account for any leading byte bias on the host raw buffer view.
            let view_bias = self.raw_view_bias(src)?;
            let loaded_raw =
                self.emit_shifted_raw_dwords(h, addr, view_bias, count, host_float_bits() != 0);
            let guarded_raw: Vec<(V, V)> = loaded_raw.into_iter().map(|v| (v, zero)).collect();
            let raw = self.end_guarded(at, &guarded_raw);
            let constant_slot = self.s.m.cmp(self.cur, pred::EQ, stride, zero);
            let cbv_block = self.begin_guarded(Some(constant_slot));
            let cbv = self.handle(site, src, false, (13, 0x1_0000))?;
            let choices: Vec<_> = raw
                .into_iter()
                .enumerate()
                .map(|(index, fallback)| {
                    let at = self.byte_displacement(addr, 4 * index as u32);
                    (self.cbuffer_dword(cbv, at), fallback)
                })
                .collect();
            let values = self.end_guarded(cbv_block, &choices);
            for (index, value) in values.into_iter().enumerate() {
                self.write(inst, Reg::S(code + index as u8), value, None);
            }
            return Ok(());
        }
        if kind.is_some_and(|entry| entry.kind == ResourceType::Srv) {
            let h = self.handle(site, src, false, RAW_BUFFER_PROPS)?;
            // Account for any leading byte bias on the host raw buffer view.
            let view_bias = self.raw_view_bias(src)?;
            let loaded_srv =
                self.emit_shifted_raw_dwords(h, addr, view_bias, count, host_float_bits() != 0);
            for (idx, word) in loaded_srv.into_iter().enumerate() {
                self.write(inst, Reg::S(code + idx as u8), word, None);
            }
            return Ok(());
        }
        let constant =
            (!indirect && extra.is_none() && matches!(addr, V::Const(_))).then_some(start);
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
                self.maybe_capture_anim_cache_base(c, src, constant, count, idx, word);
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
        let handle = self.handle(site, src, false, (13, 0x1_0000))?;
        // Consecutive dwords never revisit a previous 16-byte row.
        let mut current_row = None;
        for index in 0..count {
            let word = if let Some(base) = constant {
                let byte = base + index * 4;
                let row = byte >> 4;
                let packed = match current_row {
                    Some((cached, value)) if cached == row => value,
                    _ => {
                        let number = self.s.m.i32(row);
                        let value = self.legacy_cbuffer_row(c, handle, number);
                        current_row = Some((row, value));
                        value
                    }
                };
                self.s.m.extract(c, packed, (byte >> 2) & 3)
            } else {
                let at = self.byte_displacement(addr, index * 4);
                self.cbuffer_dword(handle, at)
            };
            self.maybe_capture_anim_cache_base(c, src, constant, count, index, word);
            self.write(inst, Reg::S(code + index as u8), word, None);
        }
        Ok(())
    }

    /// Captures the dominating `u5` base index (`s21 << 3`) from `b0` (`(0, 56)`, byte offset 16)
    /// in block 0 of `0aa7934094794dbf` for the RADV/AMD 4,096-dword `groupshared` anim cache.
    fn maybe_capture_anim_cache_base(
        &mut self,
        c: usize,
        src: &Source,
        constant: Option<u32>,
        count: u32,
        word_idx: u32,
        word: V,
    ) {
        if self.radv_anim_cache
            && self.anim_cache_base.is_none()
            && word_idx == 1
            && constant == Some(16)
            && count >= 2
            && self.table_place(src) == Some((0, 56))
        {
            let sh3 = self.s.m.i32(3);
            self.anim_cache_base = Some(self.s.m.bin(c, Bin::Shl, word, sh3));
        }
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
            return Err(self.stale_descriptor(load, "a constant buffer's descriptor read as data"));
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

    fn stale_descriptor(&mut self, load: &Inst, reason: Why) -> Why {
        self.stale.extend(load.writes.iter().map(|&(_, id)| id));
        reason
    }

    /// Synthesizes GFX10 descriptor bitfields when shader code reads descriptor dwords
    /// arithmetically (e.g., querying image dimensions/mip count or buffer element count).
    /// Base mip level reports 0; non-dimension fields remain missing and fail if consumed.
    fn descriptor_dwords_as_data(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        const OTHER: Why = "a descriptor's address or format read as data";
        const AS_DATA: Why = "a scalar memory read as data";
        let (code, count) = Self::scalar_load(
            &inst.fields,
            inst.name().strip_prefix("s_load_dword"),
            AS_DATA,
            AS_DATA,
        )?;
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
            let target = address?;
            x.res.scalar.iter().find_map(|&(other, source)| {
                if other == site || source != target {
                    return None;
                }
                let candidate = &x.p.blocks[other.0].insts[other.1];
                (candidate.name() == inst.name())
                    .then(|| use_of(other))
                    .flatten()
            })
        };
        let consumer_site = use_of(site).or_else(twin);
        let view = if let Some((at, first)) = consumer_site {
            let src = Source::Loaded { load: site, first };
            let used = self.used_kind(&src);
            let ui = &x.p.blocks[at.0].insts[at.1];
            let writable = used.is_some_and(|entry| entry.kind == ResourceType::Uav);
            let uav = writable || ui.name().contains("store") || ui.name().contains("atomic");
            let u = u32::from(uav) << 12;
            let (props, image) = match &ui.fields {
                // BVH traversal reads the acceleration structure through a raw view.
                Fields::Image { .. } if ui.name().starts_with("image_bvh") => {
                    (RAW_BUFFER_PROPS, None)
                }
                Fields::Image { dim, .. } => {
                    let (kind, _) =
                        image_shape(*dim, false).ok_or("an image dimension (cube or MSAA)")?;
                    ((kind | u, 0x409), Some(kind))
                }
                Fields::Buffer { .. } => (self.sized_buffer_props(&src, ui, used, u, inst)?, None),
                Fields::Smem { .. } if used.is_some_and(|r| r.kind == ResourceType::Srv) => {
                    (RAW_BUFFER_PROPS, None)
                }
                Fields::Smem { .. } => {
                    return Err(
                        self.stale_descriptor(inst, "a constant buffer's descriptor read as data")
                    );
                }
                _ => return Err(AS_DATA),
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
            if let Some(location) = address.filter(|_| self.x.res.lane_copied.contains(&site)) {
                let first_word = location.offset / 4;
                for index in 0..count {
                    let number = self.s.m.i32(first_word + index);
                    self.write(inst, Reg::S(code + index as u8), number, None);
                }
                return Ok(());
            }
            // A sampler's descriptor: no program reads its dwords as numbers, so where one
            // meets numbers at a join the register is dead on that path (`dead`), as a
            // descriptor's address or format is.
            if self.readers.sampler_loads.contains(&site) {
                return Err(self.stale_descriptor(inst, "a sampler's descriptor read as data"));
            }
            // Skip dead descriptor loads whose dwords are never read as numbers
            // (e.g. TLAS views left over after inline ray-query walk substitution).
            if !self.dwords_used_as_numbers(site, inst) {
                for &(_, val_id) in &inst.writes {
                    self.vals.insert(val_id, Val::Missing(OTHER));
                    self.stale.insert(val_id);
                }
                return Ok(());
            }
            // A substituted ray-query TLAS view whose dwords only survive in dead
            // address math proven unreachable from any live memory/export op by `sites.rs`.
            if self
                .x
                .p
                .ray_sites
                .as_deref()
                .is_some_and(|rs| rs.is_tlas_view(inst.machine.offset))
            {
                let zero = self.s.m.i32(0);
                for k in 0..count {
                    self.write(inst, Reg::S(code + k as u8), zero, None);
                }
                return Ok(());
            }
            // A buffer view the code only takes the address of, to walk
            // the memory behind it (a ray-tracing structure): the address
            // from the host, the other dwords have no value.
            if count <= 4
                && let Some((lo, hi)) = self.view_address(site)
            {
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
        let dimensions = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let mip = match (image, uav) {
            (Some(_), false) => self.s.m.i32(0),
            _ => self.s.m.undef(i32t),
        };
        let result = self.s.op(
            c,
            "getDimensions",
            Attr::ReadOnly,
            dimensions,
            72,
            &[h, mip],
        );
        let words = match image {
            Some(kind) => self.image_dimension_words(result, kind, uav),
            None => {
                // Convert raw buffer byte length to element count after subtracting any leading bias.
                let mut byte_len = self.s.m.extract(c, result, 0);
                let raw = props.0 & 0xff == 11;
                if raw && let Some(bias_bytes) = self.raw_view_bias(&src)? {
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
                let elem_count = match used {
                    Some(entry) if raw && entry.stride > 1 => {
                        let divisor = self.s.m.i32(entry.stride);
                        self.s.m.bin(c, Bin::UDiv, byte_len, divisor)
                    }
                    _ => byte_len,
                };
                let mut words = vec![(2, elem_count)];
                // Only a descriptor starting at word zero can supply its address.
                if first == 0
                    && (0..2)
                        .filter_map(|part| inst.write(Reg::S(code + part)))
                        .any(|id| self.computed_with(id, 6))
                    && let Some((lo, hi)) = self.view_address(site)
                {
                    words.extend([(0, lo), (1, hi)]);
                }
                words
            }
        };
        for index in 0..count {
            let dst = Reg::S(code + index as u8);
            let relative = index.wrapping_sub(u32::from(first));
            if let Some(&(_, word)) = words.iter().find(|&&(slot, _)| slot == relative) {
                self.write(inst, dst, word, None);
            } else if let Some(id) = inst.write(dst) {
                self.vals.insert(id, Val::Missing(OTHER));
                self.stale.insert(id);
            }
        }
        Ok(())
    }

    /// Encode dimension fields in descriptor words 1..=4. Absent axes and the
    /// single UAV mip level have extent one, encoded as zero.
    fn image_dimension_words(&mut self, dims: V, kind: u32, uav: bool) -> Vec<(u32, V)> {
        let c = self.cur;
        let one = self.s.m.i32(1);
        let width = self.s.m.extract(c, dims, 0);
        let mut axis = |index| self.s.m.extract(c, dims, index);
        let (height, depth) = match kind {
            1 => (one, one),
            2 => (axis(1), one),
            6 => (one, axis(1)),
            _ => (axis(1), axis(2)),
        };
        let levels = if uav { one } else { axis(3) };
        let [w, h, z, last] =
            [width, height, depth, levels].map(|n| self.s.m.bin(c, Bin::Sub, n, one));
        let [low_shift, split, height_shift, mip_shift, mask] =
            [30, 2, 14, 16, 0x3fff].map(|n| self.s.m.i32(n));

        // The width straddles words 1 and 2. The remaining fields are contiguous.
        let width_lo = self.s.m.bin(c, Bin::Shl, w, low_shift);
        let upper = self.s.m.bin(c, Bin::LShr, w, split);
        let width_hi = self.s.m.bin(c, Bin::And, upper, mask);
        let height_bits = self.s.m.bin(c, Bin::Shl, h, height_shift);
        let extent = self.s.m.bin(c, Bin::Or, width_hi, height_bits);
        let ty = [0, 8, 9, 0, 10, 0, 12, 13][kind as usize];
        let header = self.s.m.i32(0xfac | (ty << 28));
        let mip_bits = self.s.m.bin(c, Bin::Shl, last, mip_shift);
        let layout = self.s.m.bin(c, Bin::Or, header, mip_bits);
        vec![(1, width_lo), (2, extent), (3, layout), (4, z)]
    }

    // A VGPR term reaches a scalar code address through v_readfirstlane_b32.
    // A phi or an absent definition does not count as a vector write.
    fn code_smem_delta(&mut self, block: usize, value: Value) -> Result<V, Why> {
        let word = self.i32_of(value)?;
        let from_vgpr = self.def_block.get(&value).is_some_and(|&b| {
            self.x.p.blocks[b]
                .insts
                .iter()
                .flat_map(|inst| &inst.writes)
                .any(|&(reg, id)| id == value && matches!(reg, Reg::V(_)))
        });
        if !from_vgpr {
            return Ok(word);
        }
        self.s.flags |= flags::WAVE_OPS;
        Ok(self.host_first_at(block, word))
    }

    /// `s_load_dword*` from the program's constant table.
    fn code_smem(&mut self, inst: &Inst, a: Address) -> Result<(), Why> {
        let (code, count) = Self::scalar_load(
            &inst.fields,
            inst.name().strip_prefix("s_load_dword"),
            "a scalar load",
            "a scalar load from the code",
        )?;
        let block = self.cur;
        let base = self.s.m.i32(a.offset);
        let addr = match a.dynamic {
            None => base,
            Some(value) => {
                let delta = self.code_smem_delta(block, value)?;
                self.s.m.bin(block, Bin::Add, base, delta)
            }
        };
        self.load_code_words(inst, code, addr, count)
    }

    fn load_code_words(&mut self, inst: &Inst, dst: u8, base: V, count: u32) -> Result<(), Why> {
        for index in 0..count {
            let address = self.byte_displacement(base, index * 4);
            let value = self.code_dword(address)?;
            self.write(inst, Reg::S(dst + index as u8), value, None);
        }
        Ok(())
    }

    fn legacy_cbuffer_row(&mut self, block: usize, handle: V, row: V) -> V {
        // NVIDIA mesh-pipeline stale root-CBV flicker guard (`USER_ZERO`):
        // offset non-user-data CBV row indices in pixel shaders by a runtime-zero root
        // constant so NVIDIA's D3D12 compiler cannot fold stale constant-bank state across
        // mesh draws. `user_data` (`b0, space 0`) is excluded to avoid self-recursion.
        let effective_row =
            if self.s.pixel && Some(handle) != self.user_data && super::nv_mesh_ps_cbv_fix() {
                let zero = self.host_word(RootType::Other(super::shader::USER_ZERO), 0, 0);
                self.s.m.bin(block, Bin::Add, row, zero)
            } else {
                row
            };
        self.s.op(
            block,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            self.s.t.cbuf_ret,
            59,
            &[handle, effective_row],
        )
    }

    /// A dynamic byte address chooses both the row and the component within it.
    fn cbuffer_dword(&mut self, h: V, a: V) -> V {
        let c = self.cur;
        let row_shift = self.s.m.i32(4);
        let row_index = self.s.m.bin(c, Bin::LShr, a, row_shift);
        let packed = self.legacy_cbuffer_row(c, h, row_index);
        let [word_shift, mask] = [2, 3].map(|n| self.s.m.i32(n));
        let word = self.s.m.bin(c, Bin::LShr, a, word_shift);
        let component = self.s.m.bin(c, Bin::And, word, mask);
        let first = self.s.m.extract(c, packed, 0);
        (1..4).fold(first, |prior, slot| {
            let candidate = self.s.m.extract(c, packed, slot);
            let index = self.s.m.i32(slot);
            let selected = self.s.m.cmp(c, pred::EQ, component, index);
            self.s.m.select(c, selected, candidate, prior)
        })
    }

    /// `channels` channels of the element at byte `off` of raw buffer `h`,
    /// converted from the GFX10 buffer format `format` as the hardware's
    /// typed loads do (channels past the format's read 0, 0, 0, 1).
    // Channel swizzle defaults to identity; >= 4-byte elements are dword-aligned.
    // Narrow normalized integers (<= 16 bits) round to nearest IEEE-754 float via `unorm_to_float_bits`.
    fn format_load(&mut self, h: V, off: V, format: u8, channels: u32) -> Result<Vec<V>, Why> {
        let (widths, numeric) = buffer_format(format).ok_or("a buffer format")?;
        let total: u32 = widths.iter().sum();
        let words = self.load_format_words(h, off, total);
        let mut out = Vec::with_capacity(widths.len().max(channels as usize));
        let mut cursor = 0;
        // All format fields are converted, even when the destination is shorter.
        for &width in widths {
            let word = words[cursor / 32];
            let value = self.format_channel(numeric, word, (cursor % 32) as u32, width);
            out.push(value);
            cursor += width as usize;
        }
        let alpha = if matches!(numeric, Numeric::Uint | Numeric::Sint) {
            1
        } else {
            1.0f32.to_bits()
        };
        out.truncate(channels as usize);
        while out.len() < channels as usize {
            let fill = if out.len() == 3 { alpha } else { 0 };
            out.push(self.s.m.i32(fill));
        }
        Ok(out)
    }

    /// The largest format occupies four dwords. For a byte or half, align
    /// the raw read down and move the addressed field to bit zero.
    fn load_format_words(&mut self, handle: V, offset: V, bits: u32) -> [V; 4] {
        let c = self.cur;
        let unused = self.s.m.undef(self.s.t.i32);
        let alignment = self.s.m.i32(4);
        let (address, byte_mask) = if bits < 32 {
            let [aligned, within] = [!3, 3].map(|n| self.s.m.i32(n));
            (self.s.m.bin(c, Bin::And, offset, aligned), Some(within))
        } else {
            (offset, None)
        };
        let count = (bits / 32).max(1);
        let mask = self.s.m.i8((1 << count) - 1);
        let loaded = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[handle, address, unused, mask, alignment],
        );
        let mut words = [unused; 4];
        for index in 0..count {
            let channel = self.s.m.extract(c, loaded, index);
            words[index as usize] = self.as_int(channel);
        }
        if let Some(three) = byte_mask {
            let byte = self.s.m.bin(c, Bin::And, offset, three);
            let shift = self.s.m.bin(c, Bin::Shl, byte, three);
            words[0] = self.s.m.bin(c, Bin::LShr, words[0], shift);
        }
        words
    }

    fn signed_field(&mut self, field: V, width: u32) -> V {
        if width == 32 {
            return field;
        }
        let shift = self.s.m.i32(32 - width);
        let top = self.s.m.bin(self.cur, Bin::Shl, field, shift);
        self.s.m.bin(self.cur, Bin::AShr, top, shift)
    }

    fn format_channel(&mut self, numeric: Numeric, word: V, start: u32, w: u32) -> V {
        let c = self.cur;
        let field = if w < 32 {
            let shift = self.s.m.i32(start);
            let value = self.s.m.bin(c, Bin::LShr, word, shift);
            let mask = self.s.m.i32((1 << w) - 1);
            self.s.m.bin(c, Bin::And, value, mask)
        } else {
            word
        };
        let f32t = self.s.t.f32;
        let float = |l: &mut Self, f: V| l.as_int(f);
        // Normalized formats clamp endpoints strictly to +/-1.0 and convert
        // interior codes to the nearest IEEE-754 float matching console buffer hardware.
        match numeric {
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
                let s = self.signed_field(field, w);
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
            Numeric::Uscaled | Numeric::Sscaled => {
                let (cast, code) = match numeric {
                    Numeric::Sscaled => (Cast::SiToFp, self.signed_field(field, w)),
                    _ => (Cast::UiToFp, field),
                };
                let converted = self.s.m.cast(c, cast, code, f32t);
                self.as_int(converted)
            }
            Numeric::Sint => self.signed_field(field, w),
            Numeric::Float if w < 32 => {
                let shift = half_shift(w);
                let half = if shift == 0 {
                    field
                } else {
                    let amount = self.s.m.i32(shift);
                    self.s.m.bin(c, Bin::Shl, field, amount)
                };
                let converted = self
                    .s
                    .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[half]);
                self.as_int(converted)
            }
            Numeric::Uint | Numeric::Float => field,
        }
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
        let Source::Built { address, .. } = src else {
            return Ok((0, None));
        };
        let delta = address.dynamic.map(|id| self.i32_of(id)).transpose()?;
        let bias = self.root_bias(address.param);
        let extra = match (delta, bias) {
            (Some(offset), Some(bytes)) => Some(self.s.m.bin(self.cur, Bin::Add, offset, bytes)),
            _ => delta.or(bias),
        };
        Ok((address.offset, extra))
    }

    /// For a root view the host binds as a raw view that may begin before
    /// the title's address (`shader.rs` `USER_VIEW_BIAS`): the bytes to add
    /// to offsets through it. Every root UAV, and the root SRVs of programs
    /// with a spilled user-data table (the others keep the views they
    /// have).
    fn root_bias(&mut self, param: usize) -> Option<V> {
        use super::shader::USER_VIEW_BIAS;
        let entry = *self.x.native.layout.get(param)?;
        if entry.root != RootType::Descriptor {
            return None;
        }
        match self.root_resource_kind(entry.user_data)? {
            ResourceType::Uav => {}
            ResourceType::Srv if crate::spill::is_spilled(self.x.native) => {}
            _ => return None,
        }
        Some(self.host_word(RootType::Other(USER_VIEW_BIAS), entry.slot, 0))
    }

    fn root_resource_kind(&self, user_data: u8) -> Option<ResourceType> {
        self.x
            .native
            .used
            .iter()
            .find(|resource| resource.user_data == user_data)
            .map(|resource| resource.kind)
    }

    /// The used-resource entry a descriptor loaded from a table falls in.
    fn used_kind(&self, src: &Source) -> Option<&'a UsedResource> {
        let native = self.x.native;
        match src {
            Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } => {
                self.used_kind(args.first()?)
            }
            Source::LanePhi { args, .. } => {
                args.iter().flatten().find_map(|leaf| self.used_kind(leaf))
            }
            Source::Built { address, .. } => {
                let user = native.layout.get(address.param)?.user_data;
                native
                    .used
                    .iter()
                    .find(|entry| entry.root == RootType::Descriptor && entry.user_data == user)
            }
            Source::Loaded { load, first } | Source::Fetched { load, first } => {
                let location = self.scalar.get(load)?;
                let table = native
                    .layout
                    .get(location.param)
                    .filter(|root| root.root == RootType::Table)?;
                let word = location.offset / 4 + u32::from(*first);
                // A table entry covers dwords up to the next entry in this table.
                native
                    .used
                    .iter()
                    .filter(|entry| {
                        entry.root == RootType::Table
                            && entry.user_data == table.user_data
                            && entry.table_offset_dwords <= word
                    })
                    .max_by_key(|entry| entry.table_offset_dwords)
            }
            _ => None,
        }
    }

    /// Builds the descriptor handle passed to `dx.op.getDimensions`.
    ///
    /// Sharing a cached uniform heap handle between buffer data loads and a buffer
    /// dimension query crashes AMD RDNA4 (`amdxc64`) during PSO compilation, so
    /// non-waterfall buffer size queries always materialize an isolated non-uniform handle.
    fn dimension_query_handle(
        &mut self,
        load_site: Site,
        dword_offset: u8,
        source: &Source,
        res_props: (u32, u32),
        buffer_view: bool,
    ) -> Result<V, Why> {
        let is_waterfall = self.x.res.waterfall.loads.contains(&load_site);
        match (buffer_view, is_waterfall) {
            (true, false) => {
                let slot_idx = self.heap_index(load_site, dword_offset, false)?;
                let mapped_slot = self.listed(source, slot_idx, false, res_props);
                let h = self
                    .s
                    .heap_handle(self.cur, mapped_slot, false, true, res_props);
                Ok(h)
            }
            _ => self.handle(load_site, source, false, res_props),
        }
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
            Source::Constant(_) | Source::ImmediateSampler { .. } => false,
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
            &Source::Loaded { load, first } => {
                let waterfall = &self.x.res.waterfall.loads;
                let checked_divergence =
                    (!sampler && !self.promote_plan.is_empty()).then(|| waterfall.contains(&load));
                if checked_divergence == Some(false)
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
                // Only reuse a handle within its defining block, with the same view
                // properties and sampler mode. Waterfall loads can differ per lane.
                let key = (self.cur, load, first, sampler, props);
                match self.handles.get(&key) {
                    Some(&view) => Ok(view),
                    None => {
                        let index = self.heap_index(load, first, sampler)?;
                        let divergent =
                            checked_divergence.unwrap_or_else(|| waterfall.contains(&load));
                        let view = self.listed_handle(src, index, sampler, divergent, props);
                        self.handles.insert(key, view);
                        Ok(view)
                    }
                }
            }
            Source::Constant(words) => {
                if !sampler {
                    return Err("a constant resource descriptor");
                }
                let descriptor = words.first_chunk::<4>().ok_or("a sampler constant")?;
                let slot = self.sampler_slot(*descriptor, props.0 & 0x8000 != 0)?;
                Ok(self.s.sampler_handle(self.cur, slot))
            }
            Source::ImmediateSampler { base_register, .. } => {
                if !sampler {
                    return Err("an immediate sampler used as a resource");
                }
                let desc = self
                    .x
                    .rts_samplers
                    .iter()
                    .find(|&&(reg, _)| reg == *base_register)
                    .map(|&(_, desc)| desc)
                    .ok_or("an immediate sampler missing from RTS0")?;
                let slot =
                    self.sampler_slot_entry(LowerSampler::Direct(desc), props.0 & 0x8000 != 0)?;
                Ok(self.s.sampler_handle(self.cur, slot))
            }
            Source::Built { address, .. } => {
                const TYPED: Why = "a typed root view";
                let Some(root) = self.x.native.layout.get(address.param) else {
                    return Err("a descriptor built around a table in the code");
                };
                if root.root != RootType::Descriptor {
                    return Err(TYPED);
                }
                let kind = self.root_resource_kind(root.user_data);
                match (kind, props.0) {
                    (None | Some(ResourceType::Cbv), 13) => Ok(self.s.root_cbv_handle(root.slot)),
                    (Some(ResourceType::Srv), 11) => Ok(self.s.root_srv_handle(root.slot)),
                    (Some(ResourceType::Srv), 0x100b) => Err("a write through a root SRV"),
                    (Some(ResourceType::Uav), 11 | 0x100b) => Ok(self.s.root_uav_handle(root.slot)),
                    _ => Err(TYPED),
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
                Ok(self.listed_handle(src, word, sampler, lanes_differ, props))
            }
        }
    }

    /// The same four sampler words can back both a regular and a comparison sampler.
    fn sampler_slot(&mut self, words: [u32; 4], comparison: bool) -> Result<u32, Why> {
        self.sampler_slot_entry(LowerSampler::Words(words), comparison)
    }

    fn sampler_slot_entry(&mut self, entry: LowerSampler, comparison: bool) -> Result<u32, Why> {
        for (slot, existing) in self.samplers.iter().enumerate() {
            if *existing == entry && (self.s.cmp_samplers & (1u64 << slot) != 0) == comparison {
                return Ok(slot as u32);
            }
        }
        let slot = self.samplers.len();
        if slot >= u64::BITS as usize {
            return Err("immediate samplers past the 64 a shader may bind");
        }
        self.samplers.push(entry);
        if comparison {
            self.s.cmp_samplers |= 1u64 << slot;
        }
        Ok(slot as u32)
    }

    fn listed_handle(
        &mut self,
        src: &Source,
        word: V,
        sampler: bool,
        per_lane: bool,
        props: (u32, u32),
    ) -> V {
        let slot = self.listed(src, word, sampler, props);
        self.s.heap_handle(self.cur, slot, sampler, per_lane, props)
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
                Source::Loaded { .. }
                | Source::Built { .. }
                | Source::Constant(_)
                | Source::ImmediateSampler { .. } => {}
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
            Source::Loaded { .. }
            | Source::Built { .. }
            | Source::Constant(_)
            | Source::ImmediateSampler { .. } => return Ok(None),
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
        let undef = self.s.m.undef(self.s.t.i32);
        let args = self.raw_load_args(undef, channels);
        self.raw_load_at(self.cur, view, at, args)
    }

    // Intern the mask and alignment at the call site's original position.
    // A buffer handle may itself emit instructions and change the active block.
    fn raw_load_args(&mut self, undef: V, channels: u8) -> [V; 3] {
        [undef, self.s.m.i8(channels), self.s.m.i32(4)]
    }

    fn raw_load_at(&mut self, block: usize, view: V, byte: V, [index, mask, align]: [V; 3]) -> V {
        self.s.op(
            block,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[view, byte, index, mask, align],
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
        let immediate = |arg: &Source| {
            matches!(arg, Source::Constant(words) if words.len() >= 4)
                || matches!(arg, Source::ImmediateSampler { .. })
        };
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
        let (mask, args) = match src {
            Source::Loaded { load, first } => return self.heap_index(*load, *first, sampler),
            Source::Fetched { load, first } => return self.fetched_index(*load, *first, sampler),
            Source::Lanes { mask, args } | Source::Select { scc: mask, args } => (*mask, args),
            Source::LanePhi { block, args } => {
                let Some(join) = self.block[*block] else {
                    return Err("a per-lane descriptor chosen by control flow");
                };
                let preds = &self.x.p.blocks[*block].preds;
                let mut incoming = Vec::with_capacity(preds.len());
                for (&pred, source) in preds.iter().zip(args) {
                    if self.block[pred].is_none() {
                        continue;
                    }
                    let tail =
                        self.tail[pred].ok_or("a per-lane descriptor joined from a later block")?;
                    let edge = self.edges.get(&(pred, *block)).copied().unwrap_or(tail);
                    // Operands are available on the incoming edge. Restore the insertion
                    // block even when recursively lowering a descriptor fails.
                    let index = if let Some(leaf) = source {
                        let saved = self.cur;
                        self.cur = edge;
                        let result = self.lane_heap_index(leaf, sampler);
                        self.cur = saved;
                        result?
                    } else {
                        self.s.m.i32(0)
                    };
                    incoming.push((index, edge));
                }
                let choice = self.s.m.phi(join, self.s.t.i32);
                self.s.m.set_phi(choice, incoming);
                return Ok(choice);
            }
            _ => return Err("a per-lane descriptor from neither a heap load nor a choice of them"),
        };
        let [yes, no] = args.as_slice() else {
            return Err("a descriptor chosen per lane");
        };
        let condition = if matches!(src, Source::Select { .. }) {
            self.scc_value(mask)?
        } else {
            let &predicate = self
                .x
                .st
                .masks
                .get(&mask)
                .ok_or("a descriptor chosen per lane by an untracked mask")?;
            self.boolean(predicate, self.cur)?
        };
        let on = self.lane_heap_index(yes, sampler)?;
        let off = self.lane_heap_index(no, sampler)?;
        Ok(self.s.m.select(self.cur, condition, on, off))
    }

    fn heap_load(&self, site: Site) -> Result<(RootType, &'a Inst), Why> {
        let address = self
            .scalar
            .get(&site)
            .ok_or("an untracked descriptor load")?;
        let root = self
            .x
            .native
            .layout
            .get(address.param)
            .map(|entry| entry.root);
        match root {
            Some(kind @ (RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap)) => {
                Ok((kind, &self.x.p.blocks[site.0].insts[site.1]))
            }
            _ => Err("a descriptor outside the heaps"),
        }
    }

    /// The heap index of the descriptor at dword `first` of what the global
    /// load at `load` reads, in each lane: its address (base plus offsets)
    /// over the descriptor size.
    fn fetched_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        const WHY: Why = "a per-lane descriptor load";
        let (root, inst) = self.heap_load(load)?;
        let (addr, saddr, offset) = match inst.fields {
            Fields::Flat {
                addr,
                saddr,
                offset,
                ..
            } => (addr, saddr, offset),
            _ => return Err(WHY),
        };
        // The low VGPR is either the heap address or a displacement from saddr.
        let reg = vector_register(addr, WHY)?;
        let lane = self.register_word(inst, Reg::V(reg), WHY)?;
        let base = match saddr {
            Some(Operand::Scalar { code, .. }) if code != NULL => {
                let scalar = self.register_word(inst, Reg::S(code), WHY)?;
                self.s.m.bin(self.cur, Bin::Add, scalar, lane)
            }
            _ => lane,
        };
        let bytes = (offset as i32 as u32).wrapping_add(u32::from(first) * 4);
        let address = self.byte_displacement(base, bytes);
        Ok(self.heap_slot(root, address, sampler))
    }

    /// The heap index of the descriptor at dword `first` of what the scalar
    /// load at `load` reads, computed in the current block.
    fn heap_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        let (root, inst) = self.heap_load(load)?;
        const LOAD: Why = "a descriptor load";
        let (reg, offset, soffset) = match &inst.fields {
            Fields::Smem {
                base: Operand::Scalar { code, .. },
                offset,
                soffset,
                ..
            } => (Reg::S(*code), *offset, soffset),
            _ => return Err(LOAD),
        };
        let base = self.register_word(inst, reg, LOAD)?;
        let bytes = (offset as u32).wrapping_add(u32::from(first) * 4);
        let fixed = self.byte_displacement(base, bytes);
        let address = if matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            fixed
        } else {
            let extra = self.operand(inst, soffset)?;
            self.s.m.bin(self.cur, Bin::Add, fixed, extra)
        };
        Ok(self.heap_slot(root, address, sampler))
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

    /// The caller has already dispatched a VALU instruction. Recognition paths
    /// that may encounter another encoding must inspect Fields themselves.
    fn valu_fields(fields: &Fields) -> &crate::gfx10::Valu {
        match fields {
            Fields::Valu(alu) => alu,
            _ => unreachable!(),
        }
    }

    fn valu(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let v = Self::valu_fields(&inst.fields);
        let site = (b, i);
        let name = inst.name();
        // Each lane compares its own descriptor in a waterfall loop.
        if self.x.res.waterfall.compares.contains(&site) {
            return self.lane_constant(inst, true);
        }
        let comparison = ["v_cmp_", "v_cmpx_"]
            .into_iter()
            .find_map(|prefix| name.strip_prefix(prefix));
        if let Some(rest) = comparison {
            // Evaluate scalar-derived comparisons using their broadcast scalar copies so every
            // thread observes the same predicate even outside the active EXEC mask.
            let broadcast =
                self.scalars.compares.contains(&site) && self.vector_reads_have_broadcast(inst);
            let r = self.with_broadcast_free(broadcast, |l| match v.dpp {
                Some(_) => Err("a compare with DPP"),
                None => l.compare(inst, rest),
            });
            if broadcast
                && r.is_ok()
                && let Some(Operand::Scalar { code, .. }) = v.dst
                && let Some(dst_val) = inst.write(Reg::S(code))
            {
                self.free_bits.insert(dst_val);
            }
            if let Err(why) = r {
                self.lane_fail
                    .extend(inst.writes.iter().map(|&(_, id)| (id, why)));
            }
            return r;
        }
        let exec = self.guard(b, i)?;
        let guard = if let Some(pattern) = v.dpp {
            let (operand, enabled) = self.dpp(inst, pattern)?;
            let guard = self.combine_lane_masks(exec, enabled);
            self.src0 = Some(operand);
            guard
        } else {
            exec
        };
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

    fn combine_lane_masks(&mut self, left: Option<V>, right: Option<V>) -> Option<V> {
        match (left, right) {
            (Some(a), Some(b)) => Some(self.s.m.bin(self.cur, Bin::And, a, b)),
            _ => left.or(right),
        }
    }

    /// Insert the selected position into the current quad or eight-lane group.
    fn permuted_lane(
        &mut self,
        lane: V,
        pattern: u32,
        shift: V,
        mask: V,
        group_mask: Option<V>,
    ) -> V {
        let c = self.cur;
        let packed = self.s.m.i32(pattern);
        let value = self.s.m.bin(c, Bin::LShr, packed, shift);
        let local = self.s.m.bin(c, Bin::And, value, mask);
        // DS creates its quad mask after extracting the lane. DPP already
        // materialized its group mask before the shift.
        let group_mask = group_mask.unwrap_or_else(|| self.s.m.i32(!3));
        let group = self.s.m.bin(c, Bin::And, lane, group_mask);
        self.s.m.bin(c, Bin::Or, group, local)
    }

    /// Resolve the row pattern and the optional boundary predicate. The caller
    /// decides whether an out-of-row read suppresses the write or supplies zero.
    fn dpp_row(
        &mut self,
        lane: V,
        row: V,
        pos: V,
        low: V,
        ctrl: u16,
    ) -> Result<(V, Option<V>), Why> {
        let c = self.cur;
        let n = u32::from(ctrl & 15);
        let source = match ctrl {
            0..=0xff => {
                let [mask, one, group] = [3, 1, !3].map(|n| self.s.m.i32(n));
                let local = self.s.m.bin(c, Bin::And, lane, mask);
                let shift = self.s.m.bin(c, Bin::Shl, local, one);
                self.permuted_lane(lane, u32::from(ctrl), shift, mask, Some(group))
            }
            0x101..=0x10f => {
                let count = self.s.m.i32(n);
                let from = self.s.m.bin(c, Bin::Add, lane, count);
                let limit = self.s.m.i32(16 - n);
                return Ok((from, Some(self.s.m.cmp(c, pred::IULT, pos, limit))));
            }
            0x111..=0x11f => {
                let count = self.s.m.i32(n);
                let from = self.s.m.bin(c, Bin::Sub, lane, count);
                return Ok((from, Some(self.s.m.cmp(c, pred::IUGE, pos, count))));
            }
            0x121..=0x12f => {
                let count = self.s.m.i32(n);
                let rotated = self.s.m.bin(c, Bin::Sub, pos, count);
                let wrapped = self.s.m.bin(c, Bin::And, rotated, low);
                self.s.m.bin(c, Bin::Or, row, wrapped)
            }
            0x150..=0x15f => {
                let position = self.s.m.i32(n);
                self.s.m.bin(c, Bin::Or, row, position)
            }
            0x140 | 0x141 | 0x160..=0x16f => {
                let toggle = self.s.m.i32(match ctrl {
                    0x140 => 15,
                    0x141 => 7,
                    _ => n,
                });
                self.s.m.bin(c, Bin::Xor, lane, toggle)
            }
            _ => return Err("a DPP lane pattern"),
        };
        Ok((source, None))
    }

    /// The row and bank masks repeat after four entries, including on Wave64.
    fn dpp_write_mask(&mut self, lane: V, rows: u8, banks: u8) -> V {
        let c = self.cur;
        let [four, two, three] = [4, 2, 3].map(|n| self.s.m.i32(n));
        let [row_idx, bank_idx] = [four, two].map(|shift| {
            let index = self.s.m.bin(c, Bin::LShr, lane, shift);
            self.s.m.bin(c, Bin::And, index, three)
        });
        let [rm, bm] = [rows, banks].map(|mask| self.s.m.i32(u32::from(mask)));
        let row_bit = self.s.m.bin(c, Bin::LShr, rm, row_idx);
        let bank_bit = self.s.m.bin(c, Bin::LShr, bm, bank_idx);
        let common = self.s.m.bin(c, Bin::And, row_bit, bank_bit);
        let [one, zero] = [1, 0].map(|n| self.s.m.i32(n));
        let low_bit = self.s.m.bin(c, Bin::And, common, one);
        self.s.m.cmp(c, pred::NE, low_bit, zero)
    }

    /// DPP returns the shuffled first source and an optional write predicate.
    fn dpp(&mut self, inst: &Inst, dpp: Dpp) -> Result<(V, Option<V>), Why> {
        let v = Self::valu_fields(&inst.fields);
        const OPERAND: Why = "a DPP operand";
        let reg = vector_register(v.src.first().copied(), OPERAND)?;
        let x = self.register_word(inst, Reg::V(reg), OPERAND)?;
        let quad = quad_control(dpp);
        // Only mesh quad reads can bypass the usual wave-layout check.
        let mesh_quad = match (quad, self.s.mesh.is_some()) {
            (Some(_), true) => true,
            _ => {
                self.cross_lane(quad.is_some())?;
                false
            }
        };
        let ps_quad_perm = quad
            .filter(|_| self.s.pixel)
            .map(|ctrl| [0, 2, 4, 6].map(|shift| (u32::from(ctrl) >> shift) & 3));
        if let (
            Some(perm),
            Dpp::Row {
                row_mask: 15,
                bank_mask: 15,
                ..
            },
        ) = (ps_quad_perm, dpp)
        {
            return Ok((self.quad_read(x, perm), None));
        }
        let c = self.cur;
        let lane = self.lane_index();
        // Keep both row components in the instruction stream for DPP8 as well.
        let bounds = [!15, 15].map(|n| self.s.m.i32(n));
        let [row, pos] = bounds.map(|mask| self.s.m.bin(c, Bin::And, lane, mask));
        let (src, inside) = match dpp {
            Dpp::Lanes { sel, .. } => {
                let [mask, group, width] = [7, !7, 3].map(|n| self.s.m.i32(n));
                let local = self.s.m.bin(c, Bin::And, lane, mask);
                let shift = self.s.m.bin(c, Bin::Mul, local, width);
                (
                    self.permuted_lane(lane, sel, shift, mask, Some(group)),
                    None,
                )
            }
            Dpp::Row { ctrl, .. } => self.dpp_row(lane, row, pos, bounds[1], ctrl)?,
        };
        let mut r = match (ps_quad_perm, mesh_quad) {
            (Some(perm), _) => self.quad_read(x, perm),
            (None, true) => self.quad_pick(x, src),
            (None, false) => self.read_lane(x, src),
        };
        let Dpp::Row {
            row_mask: rows,
            bank_mask: banks,
            bound_ctrl,
            ..
        } = dpp
        else {
            return Ok((r, None));
        };
        let mut enable = if bound_ctrl {
            r = self.zero_inactive(r, inside);
            None
        } else {
            inside
        };
        if (rows, banks) != (0xf, 0xf) {
            let writable = self.dpp_write_mask(lane, rows, banks);
            enable = self.combine_lane_masks(enable, Some(writable));
        }
        Ok((r, enable))
    }

    fn valu_op(&mut self, inst: &Inst, guard: Option<V>) -> Result<(), Why> {
        let v = Self::valu_fields(&inst.fields);
        let name = inst.name();
        let c = self.cur;
        let f = |l: &mut Self, k| l.fsrc(inst, k);
        let s = |l: &mut Self, k| l.src(inst, k);
        let float = |l: &mut Self, r: V| l.write_f(inst, r, guard);
        let int = |l: &mut Self, r: V| l.write_i(inst, r, guard);
        // The narrow-from-f32 conversion has a 32-bit source suffix.
        match name.strip_prefix("v_pk_") {
            _ if (name.ends_with("16") || name == "v_cvt_f16_f32")
                && self.valu16(inst, name, guard)? =>
            {
                return Ok(());
            }
            Some(op) => return self.packed16(inst, op, guard),
            None => {}
        }
        let shift64 = |l: &mut Self, op| {
            let count = s(l, 0)?;
            let value = l.src64(inst, 1)?;
            // Mask in the source width before widening the shift count.
            let wide = l.s.m.int(64);
            let mask = l.s.m.i32(63);
            let count = l.s.m.bin(c, Bin::And, count, mask);
            let distance = l.s.m.cast(c, Cast::ZExt, count, wide);
            let shifted = l.s.m.bin(c, op, value, distance);
            l.write64(inst, shifted, guard)
        };
        let convert = |l: &mut Self, cast, byte_offset: Option<u32>| {
            let word = s(l, 0)?;
            let input = match byte_offset {
                None => word,
                Some(offset) => {
                    let shift = l.s.m.i32(offset);
                    let mask = l.s.m.i32(0xff);
                    let aligned = l.s.m.bin(c, Bin::LShr, word, shift);
                    l.s.m.bin(c, Bin::And, aligned, mask)
                }
            };
            let result = l.s.m.cast(c, cast, input, l.s.t.f32);
            float(l, result)
        };
        match name {
            "v_mad_u64_u32" => {
                // a * b + c, c and the result 64 bits wide; the carry out
                // of the sum is this lane's bit of the mask it names.
                let (lhs, rhs) = (s(self, 0)?, s(self, 1)?);
                // Reading the addend enables INT64 even for an inline constant.
                let addend = self.src64(inst, 2)?;
                let wide = self.s.m.int(64);
                let [a, b] = [lhs, rhs].map(|x| self.s.m.cast(c, Cast::ZExt, x, wide));
                let mut math = BlockMath {
                    s: &mut self.s,
                    block: c,
                };
                let product = math.op(Bin::Mul, a, b);
                let r = math.op(Bin::Add, product, addend);
                let carry = math.test(pred::IULT, r, addend);
                self.write64(inst, r, guard)?;
                self.valu_carry(inst, v.carry, carry);
                Ok(())
            }
            "v_lshlrev_b64" => shift64(self, Bin::Shl),
            "v_lshrrev_b64" => shift64(self, Bin::LShr),
            "v_ashrrev_i64" => shift64(self, Bin::AShr),
            "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubema_f32" => {
                let coords = [f(self, 0)?, f(self, 1)?, f(self, 2)?];
                let result = self.cube_component(name, coords);
                float(self, result)
            }
            "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" | "v_swap_b32" => {
                self.move_vgprs(inst, v, guard)
            }
            "v_mov_b32" => match (v.abs, v.neg, v.clamp, v.omod) {
                (0, 0, false, 0) => s(self, 0).and_then(|bits| int(self, bits)),
                _ => f(self, 0).and_then(|value| float(self, value)),
            },
            "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32"
            | "v_max_f32" | "v_min_f32" => {
                let (a, bb) = (f(self, 0)?, f(self, 1)?);
                let r = if name == "v_mul_legacy_f32" {
                    self.legacy_mul(inst, a, bb)
                } else {
                    self.float_binary(name, a, bb)
                };
                float(self, r)
            }
            "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" | "v_fmac_f32" | "v_mac_f32"
            | "v_mac_legacy_f32" | "v_mad_f32" | "v_madak_f32" | "v_madmk_f32"
            | "v_mad_legacy_f32" => {
                let (a, b) = (f(self, 0)?, f(self, 1)?);
                let addend = match name {
                    "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32" => {
                        let Some(Operand::Vector { reg, .. }) = v.dst else {
                            return Err("an accumulator");
                        };
                        self.float_of(inst.read(Reg::V(reg)).ok_or("an accumulator")?)?
                    }
                    _ => f(self, 2)?,
                };
                // Only the fused forms use FMad. Keep legacy zero handling
                // in the product and emit a separate add for all MAD/MAC forms.
                let value = match name {
                    "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" | "v_fmac_f32" => {
                        self.fmad(a, b, addend)
                    }
                    _ => {
                        let product = if matches!(name, "v_mac_legacy_f32" | "v_mad_legacy_f32") {
                            self.legacy_mul(inst, a, b)
                        } else {
                            self.s.m.bin(c, Bin::Mul, a, b)
                        };
                        self.s.m.bin(c, Bin::Add, product, addend)
                    }
                };
                float(self, value)
            }
            "v_div_scale_f32" | "v_div_fmas_f32" | "v_div_fixup_f32" => {
                let (a, b, d) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let value = match name {
                    "v_div_scale_f32" => {
                        let (scaled, flag) = self.div_scale(a, b, d);
                        float(self, scaled)?;
                        self.valu_carry(inst, v.carry, flag);
                        return Ok(());
                    }
                    "v_div_fmas_f32" => {
                        let mask = inst
                            .read(Reg::S(crate::ir::VCC))
                            .and_then(|id| self.x.st.masks.get(&id).copied())
                            .ok_or("v_div_fmas_f32 without VCC")?;
                        let enabled = self.boolean(mask, c)?;
                        let sum = self.fmad(a, b, d);
                        self.div_rescale(sum, d, enabled)
                    }
                    _ => self.div_fixup(a, b, d),
                };
                float(self, value)
            }
            "v_max3_f32" | "v_min3_f32" | "v_med3_f32" => {
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let r = self.float_order3(name, a, bb, cc);
                float(self, r)
            }
            "v_rcp_f32" | "v_rcp_iflag_f32" | "v_rsq_f32" | "v_sqrt_f32" | "v_log_f32"
            | "v_exp_f32" | "v_fract_f32" | "v_trunc_f32" | "v_floor_f32" | "v_ceil_f32"
            | "v_rndne_f32" | "v_sin_f32" | "v_cos_f32" => {
                let a = f(self, 0)?;
                let r = self.float_unary(name, a);
                float(self, r)
            }
            "v_cvt_i32_f32" | "v_cvt_u32_f32" | "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32" => {
                let value = f(self, 0)?;
                let input = match name {
                    "v_cvt_rpi_i32_f32" => {
                        let half = self.s.m.f32(0.5f32.to_bits());
                        let rounded = self.s.m.bin(c, Bin::Add, value, half);
                        self.unary(27, rounded)
                    }
                    "v_cvt_flr_i32_f32" => self.unary(27, value),
                    _ => value,
                };
                // D3D saturates both conversions and maps NaN to zero.
                let cast = if name == "v_cvt_u32_f32" {
                    Cast::FpToUi
                } else {
                    Cast::FpToSi
                };
                let bits = self.s.m.cast(c, cast, input, self.s.t.i32);
                int(self, bits)
            }
            "v_permlane16_b32" | "v_permlanex16_b32" => {
                // A selector cannot leave its 32-lane half. Inactive sources
                // retain the host's fetch behavior.
                self.cross_lane(false)?;
                let (value, lo, hi) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let from = self.permute_lane_index(lo, hi, name == "v_permlanex16_b32");
                let result = self.read_lane(value, from);
                int(self, result)
            }
            "v_cvt_f32_f64" => self
                .f64_source_as_f32(inst)
                .and_then(|narrowed| float(self, narrowed)),
            "v_cvt_f32_i32" => convert(self, Cast::SiToFp, None),
            "v_cvt_f32_u32" => convert(self, Cast::UiToFp, None),
            "v_cvt_f32_ubyte0" => convert(self, Cast::UiToFp, Some(0)),
            "v_cvt_f32_ubyte1" => convert(self, Cast::UiToFp, Some(8)),
            "v_cvt_f32_ubyte2" => convert(self, Cast::UiToFp, Some(16)),
            "v_cvt_f32_ubyte3" => convert(self, Cast::UiToFp, Some(24)),
            "v_dot4_i32_i8" | "v_dot4c_i32_i8" | "v_dot4_u32_u8" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let acc = if name == "v_dot4c_i32_i8" {
                    let Some(Operand::Vector { reg, .. }) = v.dst else {
                        return Err("an accumulator");
                    };
                    self.i32_of(inst.read(Reg::V(reg)).ok_or("an accumulator")?)?
                } else {
                    s(self, 2)?
                };
                let signed = name != "v_dot4_u32_u8";
                let opcode = if signed { 163u32 } else { 164u32 };
                let result = if !v.clamp {
                    self.s.op(
                        c,
                        "dot4AddPacked.i32",
                        Attr::ReadNone,
                        self.s.t.i32,
                        opcode,
                        &[acc, a, b],
                    )
                } else {
                    let zero = self.s.m.i32(0);
                    let dot = self.s.op(
                        c,
                        "dot4AddPacked.i32",
                        Attr::ReadNone,
                        self.s.t.i32,
                        opcode,
                        &[zero, a, b],
                    );
                    let sum = self.s.m.bin(c, Bin::Add, acc, dot);
                    if signed {
                        // Signed overflow iff `acc` and `dot` share sign bit and `sum` flips it.
                        let x_acc_dot = self.s.m.bin(c, Bin::Xor, acc, dot);
                        let x_acc_sum = self.s.m.bin(c, Bin::Xor, acc, sum);
                        let same_sign = self.s.m.cmp(c, pred::SGE, x_acc_dot, zero);
                        let flipped = self.s.m.cmp(c, pred::SLT, x_acc_sum, zero);
                        let overflow = self.s.m.bin(c, Bin::And, same_sign, flipped);
                        let acc_neg = self.s.m.cmp(c, pred::SLT, acc, zero);
                        let min_v = self.s.m.i32(i32::MIN as u32);
                        let max_v = self.s.m.i32(i32::MAX as u32);
                        let sat = self.s.m.select(c, acc_neg, min_v, max_v);
                        self.s.m.select(c, overflow, sat, sum)
                    } else {
                        let wrapped = self.s.m.cmp(c, pred::IULT, sum, acc);
                        let umax_v = self.s.m.i32(u32::MAX);
                        self.s.m.select(c, wrapped, umax_v, sum)
                    }
                };
                int(self, result)
            }
            "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                // Each source is f32, or with op_sel_hi the low (op_sel: high)
                // f16 half; neg_hi is the absolute value here.
                let mut source = |i: usize| -> Result<V, Why> {
                    let op = v.src.get(i).ok_or("a missing operand")?;
                    let x = if v.opsel_hi >> i & 1 != 0 {
                        let raw = self.f16_operand(inst, op)?;
                        let h = self.align_half(raw, v.opsel >> i & 1 != 0);
                        self.widen_half(h)
                    } else {
                        let raw = self.operand(inst, op)?;
                        self.as_float(raw)
                    };
                    Ok(self.float_modifiers(x, v.neg_hi >> i & 1 != 0, v.neg >> i & 1 != 0))
                };
                let (a, b, addend) = (source(0)?, source(1)?, source(2)?);
                let result = self.fmad(a, b, addend);
                // Whole-word writes apply their own output modifiers. Half writes
                // saturate in single precision before narrowing, exactly once.
                let r = match name {
                    "v_fma_mix_f32" => return float(self, result),
                    _ if v.clamp => self.unary(7, result),
                    _ => result,
                };
                let dst = match v.dst {
                    Some(Operand::Vector { reg, .. }) => Reg::V(reg),
                    _ => return Err("a mixed-precision result"),
                };
                // Fallback to zero if the untouched half had no prior lowered value.
                let prev_dword = inst
                    .read(dst)
                    .and_then(|val_id| self.i32_of(val_id).ok())
                    .unwrap_or_else(|| self.s.m.i32(0));
                let packed_half = self.f16_narrow(r);
                let high = name == "v_fma_mixhi_f16";
                let placed = match high {
                    false => packed_half,
                    true => {
                        let shift = self.s.m.i32(16);
                        self.s.m.bin(c, Bin::Shl, packed_half, shift)
                    }
                };
                let keep = self.s.m.i32(if high { 0xffff } else { 0xffff_0000 });
                let old = self.s.m.bin(c, Bin::And, prev_dword, keep);
                let merged = self.s.m.bin(c, Bin::Or, old, placed);
                self.write(inst, dst, merged, guard);
                Ok(())
            }
            "v_cvt_pkrtz_f16_f32" => {
                let (a, bb) = (f(self, 0)?, f(self, 1)?);
                // Always rounds toward zero regardless of MODE.
                let lo_h = self.f16_bits(a, true);
                let hi_h = self.f16_bits(bb, true);
                let r = self.join_halves(lo_h, hi_h);
                int(self, r)
            }
            "v_pack_b32_f16" => {
                // Here abs folds into the extraction mask, before negating.
                let mut read = |k: usize| -> Result<V, Why> {
                    let op = v.src.get(k).ok_or("a missing operand")?;
                    let raw = self.f16_operand(inst, op)?;
                    let word = self.align_half(raw, v.opsel >> k & 1 != 0);
                    let mask = self
                        .s
                        .m
                        .i32(if v.abs >> k & 1 != 0 { 0x7fff } else { 0xffff });
                    let bits = self.s.m.bin(c, Bin::And, word, mask);
                    Ok(self.sign_bits(bits, 0x8000, false, v.neg >> k & 1 != 0))
                };
                let (lo, hi) = (read(0)?, read(1)?);
                let r = self.join_halves(lo, hi);
                int(self, r)
            }
            "v_cndmask_b32" => {
                let cond = self.select_mask(inst, v.src.get(2))?;
                let modified = v.abs | v.neg != 0;
                let read = if modified { Self::fsrc } else { Self::src };
                let off = read(self, inst, 0)?;
                let on = read(self, inst, 1)?;
                let selected = self.s.m.select(c, cond, on, off);
                if modified {
                    float(self, selected)
                } else {
                    int(self, selected)
                }
            }
            "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32"
            | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let (lhs, rhs) = if name.starts_with("v_subrev") {
                    (b, a)
                } else {
                    (a, b)
                };
                let input = if name.ends_with("_ci_u32") {
                    let source = Self::scalar_mask(inst, v.src.get(2));
                    let Some(predicate) = self.tracked_mask(source) else {
                        return Err("a carry-in from an untracked mask");
                    };
                    Some(self.boolean(predicate, c)?)
                } else {
                    None
                };
                let (value, carry) =
                    self.add_sub_carry(c, name.starts_with("v_add"), lhs, rhs, input);
                int(self, value)?;
                self.valu_carry(inst, v.carry, carry);
                Ok(())
            }
            "v_readlane_b32" => {
                let (value, lane) = (s(self, 0)?, s(self, 1)?);
                let result = self.read_selected_lane(inst, value, lane)?;
                int(self, result)
            }
            "v_writelane_b32" => {
                let (value, lane) = (s(self, 0)?, s(self, 1)?);
                let reg = vector_register(v.dst, "a lane write")?;
                let old = self.previous_word(inst, Reg::V(reg))?;
                self.cross_lane(false)?;
                match (self.local, self.local_any) {
                    (true, false) => Err("a lane write in a half-wave"),
                    _ => {
                        let me = self.console_lane();
                        let result = self.replace_indexed(me, lane, value, old);
                        int(self, result)
                    }
                }
            }
            "v_readfirstlane_b32" => {
                let result = self.read_first_value(inst, v, guard)?;
                int(self, result)
            }
            _ => {
                let r = self.integer(inst, name)?;
                int(self, r)
            }
        }
    }

    /// Emit ordered comparisons for cube ties (Z, then Y, then X). The
    /// face sign test is ordered too, so negative zero selects a positive face.
    fn cube_component(&mut self, name: &str, coords: [V; 3]) -> V {
        let [x, y, z] = coords;
        let [ax, ay, az] = coords.map(|value| self.unary(6, value));
        let mut m = BlockMath {
            block: self.cur,
            s: &mut self.s,
        };
        let [zx, zy] = [ax, ay].map(|other| m.test(pred::OGE, az, other));
        let use_z = m.op(Bin::And, zx, zy);
        let use_y = m.test(pred::OGE, ay, ax);
        let zero = m.s.m.f32(0);
        let choose = |m: &mut BlockMath<'_>, [on_x, on_y, on_z]: [V; 3]| {
            let xy = m.pick(use_y, on_y, on_x);
            m.pick(use_z, on_z, xy)
        };
        let negate = |m: &mut BlockMath<'_>, value| {
            let negative_zero = m.s.m.f32(0x8000_0000);
            m.op(Bin::Sub, negative_zero, value)
        };
        match name {
            "v_cubeid_f32" => {
                // Materialize signs, then constants, then face IDs, all in ZYX order.
                let [nz, ny, nx] = [z, y, x].map(|v| m.test(pred::OLT, v, zero));
                let [zm, zp, ym, yp, xm, xp] =
                    [5.0f32, 4.0, 3.0, 2.0, 1.0, 0.0].map(|f| m.s.m.f32(f.to_bits()));
                let [z_face, y_face, x_face] = [(nz, zm, zp), (ny, ym, yp), (nx, xm, xp)]
                    .map(|(neg, minus, plus)| m.pick(neg, minus, plus));
                choose(&mut m, [x_face, y_face, z_face])
            }
            "v_cubesc_f32" => {
                let [nz, nx] = [z, x].map(|v| m.test(pred::OLT, v, zero));
                let [minus_x, minus_z] = [x, z].map(|v| negate(&mut m, v));
                let on_z = m.pick(nz, minus_x, x);
                let on_x = m.pick(nx, z, minus_z);
                choose(&mut m, [on_x, x, on_z])
            }
            "v_cubetc_f32" => {
                let ny = m.test(pred::OLT, y, zero);
                let [minus_y, minus_z] = [y, z].map(|v| negate(&mut m, v));
                let on_y = m.pick(ny, minus_z, z);
                choose(&mut m, [minus_y, on_y, minus_y])
            }
            _ => {
                let major = choose(&mut m, coords);
                let two = m.s.m.f32(2.0f32.to_bits());
                m.op(Bin::Mul, major, two)
            }
        }
    }

    /// Both division stages scale by exact powers of two, in this constant order.
    fn div_factors(m: &mut BlockMath<'_>) -> [V; 2] {
        [0x5f80_0000, 0x1f80_0000].map(|bits| m.s.m.f32(bits))
    }

    /// DIV_SCALE identifies the denominator by its original bits. Its VCC
    /// result tracks an unmatched scale, whereas the numerator reports scale-up.
    fn div_scale(&mut self, value: V, denominator: V, numerator: V) -> (V, V) {
        let [input, num, den] = [value, numerator, denominator].map(|x| self.as_int(x));
        let mut m = BlockMath {
            block: self.cur,
            s: &mut self.s,
        };
        let [width, max_exp, magnitude, zero, tiny, huge, gap] =
            [23, 255, 0x7fff_ffff, 0, 23, 232, 96].map(|k| m.k(k));
        let [ne, de] = [num, den].map(|bits| {
            let top = m.op(Bin::LShr, bits, width);
            m.op(Bin::And, top, max_exp)
        });
        let absolute = [num, den].map(|bits| m.op(Bin::And, bits, magnitude));
        let [nz, dz] = absolute.map(|bits| m.test(pred::EQ, bits, zero));
        let zero_operand = m.op(Bin::Or, nz, dz);
        let [ns, ds] = [ne, de].map(|exp| m.test(pred::EQ, exp, max_exp));
        let nonfinite = m.op(Bin::Or, ns, ds);
        let special = m.op(Bin::Or, nonfinite, zero_operand);

        let is_den = m.test(pred::EQ, input, den);
        let distance = m.op(Bin::Sub, de, ne);
        let [[den_up, den_down], [num_small, num_down]] =
            [de, ne].map(|exp| [m.test(pred::IULE, exp, tiny), m.test(pred::IUGE, exp, huge)]);
        // A large signed exponent gap also scales up the numerator, unless
        // the denominator itself will scale down.
        let far = m.test(pred::SGE, distance, gap);
        let yes = m.s.m.bool(true);
        let no_downscale = m.op(Bin::Xor, den_down, yes);
        let compensate = m.op(Bin::And, far, no_downscale);
        let num_up = m.op(Bin::Or, num_small, compensate);
        let up = m.pick(is_den, den_up, num_up);
        let down = m.pick(is_den, den_down, num_down);
        let yes = m.s.m.bool(true);
        let enabled = m.op(Bin::Xor, special, yes);
        let [scale_up, scale_down] = [up, down].map(|test| m.op(Bin::And, test, enabled));
        let up_differs = m.op(Bin::Xor, den_up, num_up);
        let down_differs = m.op(Bin::Xor, den_down, num_down);
        let differs = m.op(Bin::Or, up_differs, down_differs);
        let report = m.pick(is_den, differs, up);
        let carry = m.op(Bin::And, report, enabled);

        let [larger, smaller] = Self::div_factors(&mut m).map(|k| m.op(Bin::Mul, value, k));
        let scaled = m.pick(scale_down, smaller, value);
        let scaled = m.pick(scale_up, larger, scaled);
        let nan = m.s.m.f32(0x7fc0_0000);
        (m.pick(zero_operand, nan, scaled), carry)
    }

    fn div_rescale(&mut self, sum: V, addend: V, enabled: V) -> V {
        let bits = self.as_int(addend);
        let mut m = BlockMath {
            block: self.cur,
            s: &mut self.s,
        };
        let [width, mask, threshold] = [23, 255, 128].map(|k| m.k(k));
        let top = m.op(Bin::LShr, bits, width);
        let exponent = m.op(Bin::And, top, mask);
        let large = m.test(pred::IUGE, exponent, threshold);
        let [up, down] = Self::div_factors(&mut m);
        let factor = m.pick(large, up, down);
        let scaled = m.op(Bin::Mul, sum, factor);
        m.pick(enabled, scaled, sum)
    }

    fn div_fixup(&mut self, quotient: V, denominator: V, numerator: V) -> V {
        let [q, d, n] = [quotient, denominator, numerator].map(|x| self.as_int(x));
        let mut m = BlockMath {
            block: self.cur,
            s: &mut self.s,
        };
        let [sign_bit, magnitude, infinity, quiet_bit, invalid_nan, zero] = [
            0x8000_0000,
            0x7fff_ffff,
            0x7f80_0000,
            0x0040_0000,
            0xffc0_0000,
            0,
        ]
        .map(|k| m.k(k));
        let signs = m.op(Bin::Xor, n, d);
        let sign = m.op(Bin::And, signs, sign_bit);
        let absolute = [q, d, n].map(|x| m.op(Bin::And, x, magnitude));
        let [q_nan, d_nan, n_nan] = absolute.map(|x| m.test(pred::IUGT, x, infinity));
        let [q_abs, d_abs, n_abs] = absolute;
        let [d_inf, n_inf] = [d_abs, n_abs].map(|x| m.test(pred::EQ, x, infinity));
        let [d_zero, n_zero] = [d_abs, n_abs].map(|x| m.test(pred::EQ, x, zero));
        let both_inf = m.op(Bin::And, n_inf, d_inf);
        let both_zero = m.op(Bin::And, n_zero, d_zero);
        let invalid = m.op(Bin::Or, both_inf, both_zero);
        let to_inf = m.op(Bin::Or, n_inf, d_zero);
        let to_zero = m.op(Bin::Or, d_inf, n_zero);
        let [signed_q, signed_inf] = [q_abs, infinity].map(|x| m.op(Bin::Or, sign, x));
        let [quiet_n, quiet_d] = [n, d].map(|x| m.op(Bin::Or, x, quiet_bit));

        // Later selections win. In particular 0/x and x/Inf retain signed
        // zero even if a preceding scale or FMad produced a NaN quotient.
        let mut result = signed_q;
        for (condition, replacement) in [
            (q_nan, signed_inf),
            (to_zero, sign),
            (to_inf, signed_inf),
            (invalid, invalid_nan),
            (d_nan, quiet_d),
            (n_nan, quiet_n),
        ] {
            result = m.pick(condition, replacement, result);
        }
        m.bits_float(result)
    }

    /// Publish a per-lane flag only after the arithmetic destination succeeded.
    fn valu_carry(&mut self, inst: &Inst, carry: Option<Operand>, bit: V) {
        if let Some(Operand::Scalar { code, .. }) = carry
            && let Some(id) = inst.write(Reg::S(code))
        {
            self.lane_bits.insert(id, bit);
        }
        for &(_, id) in &inst.writes {
            self.vals
                .entry(id)
                .or_insert(Val::Missing("a lane mask read as data"));
        }
    }

    fn scalar_mask(inst: &Inst, operand: Option<&Operand>) -> Option<(u8, Value)> {
        let &Operand::Scalar { code, .. } = operand? else {
            return None;
        };
        Some((code, inst.read(Reg::S(code))?))
    }

    fn tracked_mask(&self, source: Option<(u8, Value)>) -> Option<Bool> {
        let (_, id) = source?;
        self.x.st.masks.get(&id).copied()
    }

    fn select_mask(&mut self, inst: &Inst, source: Option<&Operand>) -> Result<V, Why> {
        const UNTRACKED: Why = "a select on an untracked mask";
        let mask = Self::scalar_mask(inst, source);
        // Only a broadcast comparison survives independently of EXEC.
        if self.broadcast_free_active
            && let Some((_, id)) = mask
            && self.free_bits.contains(&id)
            && let Some(&predicate) = self.lane_bits.get(&id)
        {
            return Ok(predicate);
        }
        self.broadcast_free_active = false;
        if let Some(predicate) = self.tracked_mask(mask) {
            return self.boolean(predicate, self.cur);
        }
        // A numeric mask needs the console lane ID and, for wave64, both words.
        if self.mask_data != MaskData::Console {
            return Err(UNTRACKED);
        }
        if self.local {
            return Err("a constant lane mask in a half-wave");
        }
        let (code, id) = mask.ok_or(UNTRACKED)?;
        let lo = self.i32_of(id).map_err(|_| UNTRACKED)?;
        let hi = if self.x.native.wave64 {
            let next = inst.read(Reg::S(code + 1)).ok_or(UNTRACKED)?;
            Some(self.i32_of(next).map_err(|_| UNTRACKED)?)
        } else {
            None
        };
        self.cross_lane(false)?;
        Ok(self.lane_bit(self.cur, lo, hi))
    }

    fn previous_word(&mut self, inst: &Inst, reg: Reg) -> Result<V, Why> {
        match inst.read(reg) {
            Some(id) => self.i32_of(id),
            None => Ok(self.s.m.i32(0)),
        }
    }

    fn replace_indexed(&mut self, index: V, slot: V, value: V, old: V) -> V {
        let hit = self.s.m.cmp(self.cur, pred::EQ, index, slot);
        self.s.m.select(self.cur, hit, value, old)
    }

    fn move_vgprs(
        &mut self,
        inst: &Inst,
        v: &crate::gfx10::Valu,
        guard: Option<V>,
    ) -> Result<(), Why> {
        let name = inst.name();
        let swap = name == "v_swap_b32";
        // Relative moves resolve M0 before checking either register.
        let index = if swap {
            None
        } else {
            let id = inst.read(Reg::S(crate::ir::M0)).ok_or("M0")?;
            Some(self.i32_of(id)?)
        };
        let (Some(&Operand::Vector { reg: src, .. }), Some(Operand::Vector { reg: dst, .. })) =
            (v.src.first(), v.dst)
        else {
            return Err(if swap { name } else { "an M0-relative move" });
        };

        let Some(index) = index else {
            let (to, from) = (Reg::V(dst), Reg::V(src));
            let a = self.i32_of(inst.read(to).ok_or(name)?)?;
            let b = self.i32_of(inst.read(from).ok_or(name)?)?;
            self.write_placed(inst, to, b, guard);
            if from != to {
                self.write_placed(inst, from, a, guard);
            }
            return Ok(());
        };

        // The IR lists consecutive registers up to the VGPR limit. Snapshot
        // the entire indexed source before writing an overlapping destination.
        let value = if name == "v_movreld_b32" {
            self.src(inst, 0)?
        } else {
            let words = (src..=u8::MAX)
                .map_while(|r| inst.read(Reg::V(r)))
                .map(|id| self.i32_of(id))
                .collect::<Result<Vec<_>, _>>()?;
            self.indexed_read(self.cur, index, words)
        };
        if name == "v_movrels_b32" {
            return self.write_i(inst, value, guard);
        }
        for reg in (dst..=u8::MAX).take_while(|&r| inst.write(Reg::V(r)).is_some()) {
            let target = Reg::V(reg);
            let old = self.previous_word(inst, target)?;
            let offset = self.s.m.i32(u32::from(reg - dst));
            let result = self.replace_indexed(index, offset, value, old);
            self.write_placed(inst, target, result, guard);
        }
        Ok(())
    }

    /// Each row of 16 indexes a packed pair of selector words. The X form
    /// toggles the row bit while retaining the enclosing 32-lane half.
    fn permute_lane_index(&mut self, lo: V, hi: V, cross_row: bool) -> V {
        let lane = self.s.op(
            self.cur,
            "waveGetLaneIndex",
            Attr::ReadOnly,
            self.s.t.i32,
            111,
            &[],
        );
        let mut m = BlockMath {
            block: self.cur,
            s: &mut self.s,
        };
        let [nibble, eight, seven, two, row_bit, half_mask, row_mask] =
            [15, 8, 7, 2, 16, !31u32, !15u32].map(|x| m.k(u64::from(x)));
        let column = m.op(Bin::And, lane, nibble);
        let upper = m.test(pred::IUGE, column, eight);
        let selectors = m.pick(upper, hi, lo);
        let position = m.op(Bin::And, column, seven);
        let offset = m.op(Bin::Shl, position, two);
        let suffix = m.op(Bin::LShr, selectors, offset);
        let selected = m.op(Bin::And, suffix, nibble);
        let base = if cross_row {
            let half = m.op(Bin::And, lane, half_mask);
            let row = m.op(Bin::And, lane, row_bit);
            let opposite = m.op(Bin::Xor, row, row_bit);
            m.op(Bin::Or, half, opposite)
        } else {
            m.op(Bin::And, lane, row_mask)
        };
        m.op(Bin::Or, base, selected)
    }

    fn read_selected_lane(&mut self, inst: &Inst, value: V, lane: V) -> Result<V, Why> {
        // Computed host indices come from a ballot or lane count. Constant
        // indices name console lanes even when the mask data is host-relative.
        if self.mask_data == MaskData::Host && !matches!(lane, V::Const(_)) {
            self.s.flags |= flags::WAVE_OPS;
        } else {
            self.cross_lane(false)?;
        }
        let slot = match &self.exchange {
            None => return Ok(self.read_lane(value, lane)),
            Some(_) if self.local && self.local_any => {
                let mask = self.s.m.i32(31);
                let here = self.s.m.bin(self.cur, Bin::And, lane, mask);
                return Ok(self.read_lane(value, here));
            }
            Some(_) if self.local => return Err("a lane read in a half-wave"),
            Some((_, true, _)) => return Ok(self.read_lane(value, lane)),
            Some((slot, false, _)) => *slot,
        };
        if !self.all_lanes(self.cur_ir) {
            need(self.cur_ir);
            return Err("a lane read where not every lane runs");
        }
        if self.batch_slots.is_some() {
            return Ok(self.lane_reads(inst, value, lane));
        }

        // Only the requested lane publishes. Both halves must reach each
        // barrier, including the second one before the slot can be reused.
        let me = self.console_lane();
        let publish = self.s.m.cmp(self.cur, pred::EQ, me, lane);
        let address = self.exchange_pair(slot);
        let branch = self.begin_guarded(Some(publish));
        let lds = self.s.lds();
        let write_ptr = self.s.m.element(self.cur, lds, address);
        self.s.m.store(self.cur, write_ptr, value);
        self.end_guarded(branch, &[]);
        let join = self.cur;
        self.group_sync(join);
        let read_ptr = self.s.m.element(join, lds, address);
        let result = self.s.m.load(join, read_ptr);
        self.group_sync(join);
        Ok(result)
    }

    fn read_first_value(
        &mut self,
        inst: &Inst,
        v: &crate::gfx10::Valu,
        guard: Option<V>,
    ) -> Result<V, Why> {
        let vector = match v.src.first() {
            Some(&Operand::Vector { reg, .. }) => Some(Reg::V(reg)),
            _ => None,
        };
        let id = vector.and_then(|reg| inst.read(reg));
        // Waterfall descriptor reads and the remaining bits of a wave OR
        // already hold the required value in this lane.
        if inst
            .writes
            .first()
            .is_some_and(|w| self.x.res.waterfall.reads.contains(&w.1))
            || id.is_some_and(|x| self.own_bits.alike.contains(&x))
        {
            return self.src(inst, 0);
        }
        if let Some(copy) = self.first_lane_copy(inst, v) {
            return Ok(copy);
        }
        let value = self.src(inst, 0)?;
        let uniform = vector.is_none()
            || id.is_some_and(|source| match &self.alike {
                Some(map) => map.holds(source, self.cur_ir),
                None => self.uniform.contains(&source),
            });
        if uniform && self.alike.is_some() {
            return Ok(value);
        }

        let (mine, active) = self.first_lane(value, guard);
        let split = matches!(self.exchange, Some((_, false, _))) && !self.local;
        if uniform || !split {
            return Ok(self.helper_reads_own(value, mine));
        }
        if !self.all_lanes(self.cur_ir) {
            if guard.is_some() {
                // Inside a split wave64-on-wave32 shader whose outer branch was widened,
                // inactive lanes reach this block (`guard.is_some()`). A non-widened inner
                // branch (e.g. `s_cbranch_vccnz` skipping a scalar light loop when mask==0,
                // as in `ptfx_CS_lightAtlas_Sprite` `2561af9577c47289`) can send active
                // lanes down the skip arm while inactive lanes fall into the loop with
                // `WaveActiveBallot(guard) == 0`, reading a frozen VGPR and hanging forever
                // under uncapped loops. Widen the enclosing branch to true wave-wide flow.
                need(self.cur_ir);
                return Err("a guarded first-lane read where not every lane runs");
            }
            // A divergent split wave uses the host wave's own first lane.
            return Ok(mine);
        }
        let c = self.cur;
        let first = if guard.is_none() && super::shader_opt() & super::bitcode::opt::FIRST != 0 {
            // Full EXEC guarantees lane zero. Skip exchanging activity flags.
            self.exchange_halves(c, mine).0
        } else {
            let flag = self.s.m.cast(c, Cast::ZExt, active, self.s.t.i32);
            let (has_lo, has_hi) = self.exchange_halves(c, flag);
            let (lo, hi) = self.exchange_halves(c, mine);
            let zero = self.s.m.i32(0);
            let [in_lo, in_hi] = [has_lo, has_hi].map(|x| self.s.m.cmp(c, pred::NE, x, zero));
            // Prefer the low half. Empty EXEC also falls back to lane zero.
            let fallback = self.s.m.select(c, in_hi, hi, lo);
            self.s.m.select(c, in_lo, lo, fallback)
        };
        Ok(self.helper_reads_own(value, first))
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

    fn write64(&mut self, inst: &Inst, value: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a 64-bit result");
        };
        let (lo, hi) = self.split64(value);
        self.write(inst, Reg::V(reg), lo, guard);
        self.write(inst, Reg::V(reg + 1), hi, guard);
        Ok(())
    }

    /// Register-backed integer and double sources share the same word order.
    /// NULL has no second register and follows each format's immediate rules.
    fn register_pair(&mut self, inst: &Inst, op: Operand) -> Result<Option<(V, V)>, Why> {
        let (low, high) = match op {
            Operand::Vector { reg, .. } => (Reg::V(reg), Reg::V(reg + 1)),
            Operand::Scalar { code, .. } if code != NULL => (Reg::S(code), Reg::S(code + 1)),
            _ => return Ok(None),
        };
        let mut word = |reg| self.i32_of(inst.read(reg).ok_or("an unread operand")?);
        Ok(Some((word(low)?, word(high)?)))
    }

    /// Wide sources bypass the dword selectors used by SDWA and DPP.
    fn wide_valu_fields(inst: &Inst) -> Result<&crate::gfx10::Valu, Why> {
        let v = Self::valu_fields(&inst.fields);
        match (v.sdwa, v.dpp) {
            (None, None) => Ok(v),
            _ => Err(WIDE_MODIFIERS),
        }
    }

    /// A 64-bit source (a register pair; inline constants sign-extend).
    fn src64(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let v = Self::wide_valu_fields(inst)?;
        let modifiers = v.abs | v.neg;
        if modifiers & (1 << k) != 0 {
            return Err(WIDE_MODIFIERS);
        }
        let block = self.cur;
        let wide = self.s.m.int(64);
        self.s.flags |= flags::INT64;
        let source = v.src.get(k).ok_or("a missing operand")?;
        if let Operand::Const(code @ 128..=208) = *source {
            let signed = crate::resource::inline(code).ok_or("a special operand")? as i32;
            return Ok(self.s.m.int_const(wide, signed.into()));
        }
        match self.register_pair(inst, *source)? {
            Some((lo, hi)) => Ok(self.join64(lo, hi)),
            None => {
                // All other single words, including NULL and literals, are unsigned.
                let word = self.operand(inst, source)?;
                Ok(self.s.m.cast(block, Cast::ZExt, word, wide))
            }
        }
    }

    /// Reads an IEEE-754 binary64 operand as `(lo, hi)` 32-bit words, applying
    /// `abs` and `neg` input modifiers on operand `k`.
    fn f64_pair(&mut self, inst: &Inst, k: usize) -> Result<(V, V), Why> {
        let v = Self::wide_valu_fields(inst)?;
        let &op = v.src.get(k).ok_or("a missing operand")?;
        let mut words = |bits: u64| (self.s.m.i32(bits as u32), self.s.m.i32((bits >> 32) as u32));
        let (lo, hi) = match op {
            Operand::Const(128) => words(0),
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
                words(INLINE_F64[usize::from(c - 240)].to_bits())
            }
            // GFX10 places a 32-bit literal in the high 32 bits of a 64-bit float operand.
            Operand::Literal(high) => words(u64::from(high) << 32),
            _ => self
                .register_pair(inst, op)?
                .ok_or("a 64-bit float operand")?,
        };
        let hi = self.sign_bits(hi, 0x8000_0000, v.abs >> k & 1 != 0, v.neg >> k & 1 != 0);
        Ok((lo, hi))
    }

    /// Sign operations on the encoded value preserve zero and the NaN payload.
    fn sign_bits(&mut self, mut bits: V, sign: u32, abs: bool, neg: bool) -> V {
        if abs {
            let magnitude = self.s.m.i32(sign - 1);
            bits = self.s.m.bin(self.cur, Bin::And, bits, magnitude);
        }
        if neg {
            let flip = self.s.m.i32(sign);
            bits = self.s.m.bin(self.cur, Bin::Xor, bits, flip);
        }
        bits
    }

    /// Increment for a binary remainder measured in the same units as `half`.
    /// Both the f64 conversion and the normalized integer conversion round once.
    fn even_increment(m: &mut BlockMath<'_>, kept: V, remainder: V, half: V, zero: V, one: V) -> V {
        let above = m.test(pred::IUGT, remainder, half);
        let tie = m.test(pred::EQ, remainder, half);
        let lsb = m.op(Bin::And, kept, one);
        let odd = m.test(pred::NE, lsb, zero);
        let tie_up = m.op(Bin::And, tie, odd);
        let up = m.op(Bin::Or, above, tie_up);
        m.pick(up, one, zero)
    }

    /// Narrow a binary64 register pair with i32 operations only. Keep the
    /// candidate results in emission order, including constants used by later ranges.
    fn f64_to_f32_bits(&mut self, lo: V, hi: V) -> V {
        let mut m = BlockMath {
            block: self.cur,
            s: &mut self.s,
        };
        let (zero, one, sign_bit) = (m.k(0), m.k(1), m.k(1 << 31));
        let sign = m.op(Bin::And, hi, sign_bit);
        let (high_width, max_exp) = (m.k(20), m.k(0x7ff));
        let top = m.op(Bin::LShr, hi, high_width);
        let exp = m.op(Bin::And, top, max_exp);
        let high_mask = m.k((1 << 20) - 1);
        let high = m.op(Bin::And, hi, high_mask);
        let payload = m.op(Bin::Or, high, lo);
        let nonzero = m.test(pred::NE, payload, zero);

        // Keep 20 high and 3 low fraction bits. The other 29 decide ties
        // for normals and contribute to the sticky bit for subnormals.
        let (three, discarded) = (m.k(3), m.k(29));
        let upper = m.op(Bin::Shl, high, three);
        let lower = m.op(Bin::LShr, lo, discarded);
        let fraction = m.op(Bin::Or, upper, lower);
        let tail_mask = m.k((1 << 29) - 1);
        let tail = m.op(Bin::And, lo, tail_mask);
        let halfway = m.k(1 << 28);
        let increment = Self::even_increment(&mut m, fraction, tail, halfway, zero, one);

        // Add after packing so a rounded significand can carry into the exponent.
        let (bias_delta, width) = (m.k(1023 - 127), m.k(23));
        let biased = m.op(Bin::Sub, exp, bias_delta);
        let field = m.op(Bin::Shl, biased, width);
        let packed = m.op(Bin::Add, field, fraction);
        let rounded = m.op(Bin::Add, packed, increment);
        let normal = m.op(Bin::Or, sign, rounded);

        let (first_normal, word, msb, hidden) = (m.k(897), m.k(32), m.k(31), m.k(1 << 23));
        let significand = m.op(Bin::Or, hidden, fraction);
        // Bound both complementary shifts even where this candidate is discarded.
        let distance = m.op(Bin::Sub, first_normal, exp);
        let below = m.test(pred::IULT, distance, one);
        let distance = m.pick(below, one, distance);
        let above = m.test(pred::IUGT, distance, width);
        let distance = m.pick(above, width, distance);
        let retained = m.op(Bin::LShr, significand, distance);
        let complement = m.op(Bin::Sub, word, distance);
        let lost = m.op(Bin::Shl, significand, complement);
        let guard = m.op(Bin::LShr, lost, msb);
        let guard_set = m.test(pred::NE, guard, zero);
        let rest_mask = m.k(0x7fff_ffff);
        let rest = m.op(Bin::And, lost, rest_mask);
        let sticky = m.op(Bin::Or, rest, tail);
        let above_tie = m.test(pred::NE, sticky, zero);
        let lsb = m.op(Bin::And, retained, one);
        let odd = m.test(pred::NE, lsb, zero);
        let round_up = m.op(Bin::Or, above_tie, odd);
        let round_up = m.op(Bin::And, guard_set, round_up);
        let increment = m.pick(round_up, one, zero);
        let rounded = m.op(Bin::Add, retained, increment);
        let subnormal = m.op(Bin::Or, sign, rounded);

        // At 2^-150 the tie goes to signed zero. Just above it, round to
        // the smallest subnormal. Smaller exponents always underflow.
        let half_min = m.k(873);
        let boundary = m.test(pred::EQ, exp, half_min);
        let rounds_to_min = m.op(Bin::And, boundary, nonzero);
        let magnitude = m.pick(rounds_to_min, one, zero);
        let tiny = m.op(Bin::Or, sign, magnitude);

        let special = m.test(pred::EQ, exp, max_exp);
        let nan = m.op(Bin::And, special, nonzero);
        let (infinity, quiet) = (m.k(0x7f80_0000), m.k(0x7fc0_0000));
        let quiet_payload = m.op(Bin::Or, quiet, fraction);
        let magnitude = m.pick(nan, quiet_payload, infinity);
        let overflow = m.op(Bin::Or, sign, magnitude);

        let (first_subnormal, past_normal) = (m.k(874), m.k(1151));
        let under = m.test(pred::IULT, exp, first_subnormal);
        let small = m.test(pred::IULT, exp, first_normal);
        let large = m.test(pred::IUGE, exp, past_normal);
        let result = m.pick(large, overflow, normal);
        let result = m.pick(small, subnormal, result);
        m.pick(under, tiny, result)
    }

    fn join64(&mut self, lo: V, hi: V) -> V {
        let c = self.cur;
        let ty = self.s.m.int(64);
        let [lo, hi] = [lo, hi].map(|word| self.s.m.cast(c, Cast::ZExt, word, ty));
        let shift = self.s.m.int_const(ty, 32);
        self.pack_halves(c, lo, hi, shift)
    }

    /// The low and high dwords of an i64.
    fn split64(&mut self, x: V) -> (V, V) {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let k32 = self.s.m.int_const(i64t, 32);
        let dword = |lower: &mut Self, value| lower.s.m.cast(c, Cast::Trunc, value, lower.s.t.i32);
        let low = dword(self, x);
        let upper = self.s.m.bin(c, Bin::LShr, x, k32);
        (low, dword(self, upper))
    }

    fn join_halves(&mut self, lo: V, hi: V) -> V {
        let shift = self.s.m.i32(16);
        let upper = self.s.m.bin(self.cur, Bin::Shl, hi, shift);
        self.s.m.bin(self.cur, Bin::Or, lo, upper)
    }

    /// Shift only. Native truncation and legacy conversion ignore the other word.
    fn align_half(&mut self, raw: V, high: bool) -> V {
        if !high {
            return raw;
        }
        let shift = self.s.m.i32(16);
        self.s.m.bin(self.cur, Bin::LShr, raw, shift)
    }

    fn mask_half(&mut self, raw: V) -> V {
        let mask = self.s.m.i32(0xffff);
        self.s.m.bin(self.cur, Bin::And, raw, mask)
    }

    fn half_src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let v = Self::valu_fields(&inst.fields);
        let op = v.src.get(k).ok_or("a missing operand")?;
        // WORD_1 forces the upper word. WORD_0 and DWORD leave op_sel active.
        let high = match v.sdwa.as_ref().and_then(|sd| sd.src_sel.get(k)) {
            Some(5) => true,
            Some(4 | 6) | None => v.opsel >> k & 1 != 0,
            _ => return Err("a byte select on a 16-bit operation"),
        };
        let raw = match (k, self.src0) {
            (0, Some(dpp)) => dpp,
            _ => self.f16_operand(inst, op)?,
        };
        let word = self.align_half(raw, high);
        Ok(self.mask_half(word))
    }

    fn modified_half_bits(&mut self, inst: &Inst) -> Result<V, Why> {
        let v = Self::valu_fields(&inst.fields);
        let word = self.half_src(inst, 0)?;
        Ok(self.sign_bits(word, 0x8000, v.abs & 1 != 0, v.neg & 1 != 0))
    }

    fn widen_half(&mut self, bits: V) -> V {
        self.widen_half_at(self.cur, bits)
    }

    fn float_modifiers(&mut self, x: V, abs: bool, neg: bool) -> V {
        let value = if abs { self.unary(6, x) } else { x };
        if !neg {
            return value;
        }
        let negative_zero = self.s.m.f32(0x8000_0000);
        self.s.m.bin(self.cur, Bin::Sub, negative_zero, value)
    }

    fn half_fsrc(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let word = self.half_src(inst, k)?;
        let value = self.widen_half(word);
        Ok(self.float_modifiers(value, v.abs >> k & 1 != 0, v.neg >> k & 1 != 0))
    }

    fn write_half(&mut self, inst: &Inst, x: V, guard: Option<V>) -> Result<(), Why> {
        let v = Self::valu_fields(&inst.fields);
        let dst = Reg::V(vector_register(v.dst, "a 16-bit result outside a VGPR")?);
        let selected = v.opsel & 8 != 0;
        let (high, preserve) = match v.sdwa {
            None => (selected, true),
            Some(sd) if matches!(sd.dst_sel, 4 | 5) => {
                (selected || sd.dst_sel == 5, sd.dst_unused == 2)
            }
            Some(sd) if sd.dst_sel == 6 => (selected, false),
            Some(_) => return Err("an SDWA destination of a 16-bit operation"),
        };

        // Resolve the prior definition even for padding to keep emission order.
        let prior = inst.read(dst).and_then(|id| self.i32_of(id).ok());
        let old = prior
            .filter(|_| preserve)
            .unwrap_or_else(|| self.s.m.i32(0));
        let c = self.cur;
        let (shift, low) = (self.s.m.i32(16), self.s.m.i32(0xffff));
        let word = self.s.m.bin(c, Bin::And, x, low);
        let keep_mask = if high { low } else { self.s.m.i32(0xffff_0000) };
        let kept = self.s.m.bin(c, Bin::And, old, keep_mask);
        let placed = if high {
            self.s.m.bin(c, Bin::Shl, word, shift)
        } else {
            word
        };
        let result = self.s.m.bin(c, Bin::Or, kept, placed);
        self.write_placed(inst, dst, result, guard);
        Ok(())
    }

    // These operations use f32 for both single precision and widened halves.
    fn float_binary(&mut self, op: &str, a: V, b: V) -> V {
        match op {
            "v_add_f32" | "v_add_f16" | "add_f16" => self.s.m.bin(self.cur, Bin::Add, a, b),
            "v_sub_f32" | "v_sub_f16" => self.s.m.bin(self.cur, Bin::Sub, a, b),
            "v_subrev_f32" | "v_subrev_f16" => self.s.m.bin(self.cur, Bin::Sub, b, a),
            "v_mul_f32" | "v_mul_f16" | "mul_f16" => self.s.m.bin(self.cur, Bin::Mul, a, b),
            "v_min_f32" | "v_min_f16" | "min_f16" => self.max_min(false, a, b),
            "v_max_f32" | "v_max_f16" | "max_f16" => self.max_min(true, a, b),
            _ => unreachable!(),
        }
    }

    fn float_order3(&mut self, op: &str, a: V, b: V, third: V) -> V {
        let max = match op {
            "v_min3_f16" | "v_min3_f32" => false,
            "v_max3_f16" | "v_max3_f32" => true,
            "v_med3_f16" | "v_med3_f32" => return self.med3(a, b, third),
            _ => unreachable!(),
        };
        let first = self.max_min(max, a, b);
        self.max_min(max, first, third)
    }

    fn float_unary(&mut self, name: &str, value: V) -> V {
        match name {
            "v_rcp_f32" | "v_rcp_iflag_f32" | "v_rcp_f16" => {
                // Use division for the ISA's approximate reciprocal.
                let one = self.s.m.f32(1.0f32.to_bits());
                self.s.m.bin(self.cur, Bin::SDiv, one, value)
            }
            "v_sin_f16" | "v_sin_f32" => self.trig_turns(value, false),
            "v_cos_f16" | "v_cos_f32" => self.trig_turns(value, true),
            "v_fract_f32" => self.fract(value, 1.0, f32::from_bits(0x3F7F_FFFF)),
            // The halfway point below 1 rounds to 1 in f16. Cap at 0x3bff.
            "v_fract_f16" => self.fract(value, 1.0 - 1.0 / 4096.0, 1.0 - 1.0 / 2048.0),
            "v_exp_f16" | "v_exp_f32" => self.unary(21, value),
            "v_log_f16" | "v_log_f32" => self.unary(23, value),
            "v_sqrt_f16" | "v_sqrt_f32" => self.unary(24, value),
            "v_rsq_f16" | "v_rsq_f32" => self.unary(25, value),
            "v_rndne_f16" | "v_rndne_f32" => self.unary(26, value),
            "v_floor_f16" | "v_floor_f32" => self.unary(27, value),
            "v_ceil_f16" | "v_ceil_f32" => self.unary(28, value),
            "v_trunc_f16" | "v_trunc_f32" => self.unary(29, value),
            _ => unreachable!(),
        }
    }

    /// Return false for instructions handled by the remaining VALU dispatch.
    fn valu16(&mut self, inst: &Inst, name: &str, guard: Option<V>) -> Result<bool, Why> {
        let v = Self::valu_fields(&inst.fields);
        let c = self.cur;
        let f32t = self.s.t.f32;
        let integer_modifiers = "modifiers on a 16-bit integer operation";
        let bits = match name {
            "v_cvt_f32_f16" => {
                // Widening is exact even in round-toward-zero mode.
                let value = if host_float_bits() & 0x200 != 0 {
                    let raw = self.half_src(inst, 0)?;
                    let h = super::pegasus_lower::half_from_i32(
                        &mut self.s,
                        c,
                        raw,
                        v.abs & 1 != 0,
                        v.neg & 1 != 0,
                    );
                    self.s.m.cast(c, Cast::FpExt, h, f32t)
                } else {
                    self.half_fsrc(inst, 0)?
                };
                self.write_f(inst, value, guard)?;
                return Ok(true);
            }
            "v_cvt_f16_f32" => {
                let value = self.fsrc(inst, 0)?;
                self.half_result(value, v.omod, v.clamp)
            }
            "v_cvt_f16_u16" | "v_cvt_f16_i16" => {
                let word = self.half_src(inst, 0)?;
                let value = if name == "v_cvt_f16_i16" {
                    let shift = self.s.m.i32(16);
                    let signed = self.signed_word(word, shift);
                    self.s.m.cast(c, Cast::SiToFp, signed, f32t)
                } else {
                    self.s.m.cast(c, Cast::UiToFp, word, f32t)
                };
                self.half_result(value, v.omod, v.clamp)
            }
            "v_rcp_f16" | "v_sqrt_f16" | "v_rsq_f16" | "v_log_f16" | "v_exp_f16"
            | "v_fract_f16" | "v_trunc_f16" | "v_floor_f16" | "v_ceil_f16" | "v_rndne_f16"
            | "v_sin_f16" | "v_cos_f16" => {
                let native_unary = (super::c4_opt() & super::C4_F16_WAVE_ATOMIC != 0)
                    && host_native_16bit()
                    && (host_float_bits() & 0x200 != 0)
                    && self.mode16 != Some(3)
                    && !matches!(name, "v_sin_f16" | "v_cos_f16" | "v_fract_f16");
                if native_unary {
                    let raw = self.half_src(inst, 0)?;
                    let h = super::pegasus_lower::half_from_i32(
                        &mut self.s,
                        c,
                        raw,
                        v.abs & 1 != 0,
                        v.neg & 1 != 0,
                    );
                    let half_ty = self.s.m.half();
                    let res_h = match name {
                        "v_rcp_f16" => {
                            let one = self.s.m.f16(0x3C00);
                            self.s.m.bin(c, Bin::SDiv, one, h)
                        }
                        "v_exp_f16" => self.s.op(c, "unary.f16", Attr::ReadNone, half_ty, 21, &[h]),
                        "v_log_f16" => self.s.op(c, "unary.f16", Attr::ReadNone, half_ty, 23, &[h]),
                        "v_sqrt_f16" => {
                            self.s.op(c, "unary.f16", Attr::ReadNone, half_ty, 24, &[h])
                        }
                        "v_rsq_f16" => self.s.op(c, "unary.f16", Attr::ReadNone, half_ty, 25, &[h]),
                        "v_rndne_f16" => {
                            self.s.op(c, "unary.f16", Attr::ReadNone, half_ty, 26, &[h])
                        }
                        "v_floor_f16" => {
                            self.s.op(c, "unary.f16", Attr::ReadNone, half_ty, 27, &[h])
                        }
                        "v_ceil_f16" => {
                            self.s.op(c, "unary.f16", Attr::ReadNone, half_ty, 28, &[h])
                        }
                        "v_trunc_f16" => {
                            self.s.op(c, "unary.f16", Attr::ReadNone, half_ty, 29, &[h])
                        }
                        _ => unreachable!(),
                    };
                    super::pegasus_lower::half_to_i32(&mut self.s, c, res_h, v.omod, v.clamp)
                } else {
                    let src = self.half_fsrc(inst, 0)?;
                    let value = self.float_unary(name, src);
                    self.half_result(value, v.omod, v.clamp)
                }
            }
            "v_add_f16" | "v_sub_f16" | "v_subrev_f16" | "v_mul_f16" | "v_max_f16"
            | "v_min_f16" => self.half_arithmetic(inst, name, false)?,
            "v_fma_f16" | "v_mad_f16" | "v_fmac_f16" | "v_mac_f16" | "v_max3_f16"
            | "v_min3_f16" | "v_med3_f16" => self.half_arithmetic(inst, name, true)?,
            "v_cvt_u16_f16" | "v_cvt_i16_f16" | "v_cvt_norm_i16_f16" | "v_cvt_norm_u16_f16" => {
                if v.clamp || v.omod != 0 {
                    return Err(integer_modifiers);
                }
                match name {
                    "v_cvt_norm_i16_f16" => self.cvt_norm16(inst, true)?,
                    "v_cvt_norm_u16_f16" => self.cvt_norm16(inst, false)?,
                    _ => {
                        let value = self.half_fsrc(inst, 0)?;
                        self.truncate_half(value, name == "v_cvt_i16_f16")
                    }
                }
            }
            "v_add_nc_u16" | "v_sub_nc_u16" | "v_subrev_nc_u16" | "v_mul_lo_u16"
            | "v_lshlrev_b16" | "v_lshrrev_b16" | "v_ashrrev_i16" | "v_max_u16" | "v_max_i16"
            | "v_min_u16" | "v_min_i16" => {
                if v.clamp || v.omod != 0 || v.abs != 0 || v.neg != 0 {
                    return Err(integer_modifiers);
                }
                let a = self.half_src(inst, 0)?;
                let b = self.half_src(inst, 1)?;
                self.word_integer(&name[2..], a, b, None)
            }
            _ => return Ok(false),
        };
        self.write_half(inst, bits, guard)?;
        Ok(true)
    }

    /// Output scaling precedes saturation and the MODE-controlled rounding.
    fn half_result(&mut self, mut value: V, omod: u8, clamp: bool) -> V {
        if omod != 0 {
            let scale = [1.0f32, 2.0, 4.0, 0.5][usize::from(omod)];
            let scale = self.s.m.f32(scale.to_bits());
            value = self.s.m.bin(self.cur, Bin::Mul, value, scale);
        }
        if clamp {
            value = self.unary(7, value);
        }
        self.f16_narrow(value)
    }

    fn half_arithmetic(&mut self, inst: &Inst, name: &str, ternary: bool) -> Result<V, Why> {
        use super::pegasus_lower::half_from_i32;

        let v = Self::valu_fields(&inst.fields);
        let c = self.cur;
        // The widened median returns the minimum of the other two for a NaN.
        let native =
            host_float_bits() & 0x200 != 0 && self.mode16 != Some(3) && name != "v_med3_f16";
        let convert = |l: &mut Self, raw, k: usize| {
            half_from_i32(&mut l.s, c, raw, v.abs >> k & 1 != 0, v.neg >> k & 1 != 0)
        };
        let (a, b) = if native {
            // Materialize both raw operands before either native conversion.
            let left = self.half_src(inst, 0)?;
            let right = self.half_src(inst, 1)?;
            (convert(self, left, 0), convert(self, right, 1))
        } else {
            (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?)
        };
        let third = if !ternary {
            None
        } else if matches!(name, "v_fmac_f16" | "v_mac_f16") {
            let Some(Operand::Vector { reg, .. }) = v.dst else {
                return Err("an accumulator");
            };
            let previous = inst.read(Reg::V(reg)).ok_or("an accumulator")?;
            let raw = self.i32_of(previous)?;
            let word = self.align_half(raw, v.opsel & 8 != 0);
            Some(if native {
                half_from_i32(&mut self.s, c, word, false, false)
            } else {
                let bits = self.mask_half(word);
                self.widen_half(bits)
            })
        } else if native {
            let raw = self.half_src(inst, 2)?;
            Some(convert(self, raw, 2))
        } else {
            Some(self.half_fsrc(inst, 2)?)
        };

        Ok(self.half_float_op(v, name, native, a, b, third))
    }

    /// Both VOP3 and VOP3P use the same arithmetic once the operands are
    /// selected. Packed instructions have already rejected nonzero omod.
    fn half_float_op(
        &mut self,
        v: &crate::gfx10::Valu,
        name: &str,
        native: bool,
        a: V,
        b: V,
        third: Option<V>,
    ) -> V {
        if native {
            use super::pegasus_lower::{emit_half_bin, emit_half_tri, half_to_i32};
            let c = self.cur;
            let result = match third {
                Some(d) => emit_half_tri(&mut self.s, c, name, a, b, d),
                None => emit_half_bin(&mut self.s, c, name, a, b),
            };
            return half_to_i32(&mut self.s, c, result, v.omod, v.clamp);
        }
        let result = match third {
            None => self.float_binary(name, a, b),
            Some(d) if matches!(name, "v_max3_f16" | "v_min3_f16" | "v_med3_f16") => {
                self.float_order3(name, a, b, d)
            }
            // FMad in f32 has an exact product but can round the sum twice.
            Some(d) => self.fmad(a, b, d),
        };
        self.half_result(result, v.omod, v.clamp)
    }

    /// Upstream PR #384 arithmetic. Clamp the modified f16 in f32 first so
    /// even infinities fit the signed i32 conversion. NaN always yields zero.
    fn truncate_half(&mut self, value: V, signed: bool) -> V {
        let (min, max) = if signed {
            (i16::MIN as f32, i16::MAX as f32)
        } else {
            (0.0, u16::MAX as f32)
        };
        let integer = self.clamp_to_integer(value, min, max, Cast::FpToSi);
        let unordered = self.s.m.cmp(self.cur, pred::UNO, value, value);
        let zero = self.s.m.i32(0);
        self.s.m.select(self.cur, unordered, zero, integer)
    }

    fn clamp_to_integer(&mut self, value: V, min: f32, max: f32, cast: Cast) -> V {
        let low = self.s.m.f32(min.to_bits());
        let high = self.s.m.f32(max.to_bits());
        let bounded = self.binary(35, value, low);
        let bounded = self.binary(36, bounded, high);
        self.s.m.cast(self.cur, cast, bounded, self.s.t.i32)
    }

    fn signed_word(&mut self, bits: V, shift: V) -> V {
        let aligned = self.s.m.bin(self.cur, Bin::Shl, bits, shift);
        self.s.m.bin(self.cur, Bin::AShr, aligned, shift)
    }

    /// One word of either a scalar-width VALU or a packed integer operation.
    fn word_integer(&mut self, op: &str, a: V, b: V, addend: Option<V>) -> V {
        let c = self.cur;
        let shift = self.s.m.i32(16);
        let (a, b, addend) = if op.ends_with("_i16") {
            let a = self.signed_word(a, shift);
            let b = self.signed_word(b, shift);
            (a, b, addend.map(|x| self.signed_word(x, shift)))
        } else {
            (a, b, addend)
        };
        let count_mask = self.s.m.i32(15);
        match op {
            "add_nc_u16" | "add_u16" | "add_i16" => self.s.m.bin(c, Bin::Add, a, b),
            "sub_nc_u16" | "sub_u16" | "sub_i16" => self.s.m.bin(c, Bin::Sub, a, b),
            "subrev_nc_u16" => self.s.m.bin(c, Bin::Sub, b, a),
            "mul_lo_u16" | "mad_i16" | "mad_u16" => {
                let product = self.s.m.bin(c, Bin::Mul, a, b);
                match addend {
                    Some(d) => self.s.m.bin(c, Bin::Add, product, d),
                    None => product,
                }
            }
            "lshlrev_b16" | "lshrrev_b16" | "ashrrev_i16" => {
                let amount = self.s.m.bin(c, Bin::And, a, count_mask);
                // Keep the second sign extension after masking for stable DXIL.
                let (kind, value) = match op {
                    "lshlrev_b16" => (Bin::Shl, b),
                    "lshrrev_b16" => (Bin::LShr, b),
                    _ => (Bin::AShr, self.signed_word(b, shift)),
                };
                self.s.m.bin(c, kind, value, amount)
            }
            _ => {
                let predicate = match op {
                    "max_u16" => pred::IUGT,
                    "min_u16" => pred::IULT,
                    "max_i16" => pred::SGT,
                    "min_i16" => pred::SLT,
                    _ => unreachable!(),
                };
                let take_a = self.s.m.cmp(c, predicate, a, b);
                self.s.m.select(c, take_a, a, b)
            }
        }
    }

    /// `v_cvt_norm_i16_f16` / `v_cvt_norm_u16_f16`: the f16 source (with its
    /// abs/neg modifiers) clamped to [-1, 1] or [0, 1], times 32767 or 65535,
    /// rounded to nearest even once from the exact product; NaN gives 0.
    /// Worked on the f16's bits in integers, because in f32 the product
    /// (up to 26 significant bits) would round before the rounding to an
    /// integer.
    fn cvt_norm16(&mut self, inst: &Inst, signed: bool) -> Result<V, Why> {
        let h = self.modified_half_bits(inst)?;
        let mut m = BlockMath {
            block: self.cur,
            s: &mut self.s,
        };
        let (zero, one, width) = (m.k(0), m.k(1), m.k(10));
        let magnitude_mask = m.k(0x7fff);
        let magnitude = m.op(Bin::And, h, magnitude_mask);
        let sign_at = m.k(15);
        let sign = m.op(Bin::LShr, h, sign_at);
        let negative = m.test(pred::NE, sign, zero);

        // For a magnitude below one, the exact value is significand / 2^shift.
        // Exponent zero omits the hidden bit and uses the minimum normal exponent.
        let exp = m.op(Bin::LShr, magnitude, width);
        let fraction_mask = m.k(0x3ff);
        let fraction = m.op(Bin::And, magnitude, fraction_mask);
        let hidden = m.k(0x400);
        let normal = m.op(Bin::Or, fraction, hidden);
        let subnormal = m.test(pred::EQ, exp, zero);
        let significand = m.pick(subnormal, fraction, normal);
        let bias = m.k(15 + 10);
        let normal_shift = m.op(Bin::Sub, bias, exp);
        let max_shift = m.k(24);
        let shift = m.pick(subnormal, max_shift, normal_shift);

        let scale = m.k(if signed { 0x7fff } else { 0xffff });
        let product = m.op(Bin::Mul, significand, scale);
        let integer = m.op(Bin::LShr, product, shift);
        let divisor = m.op(Bin::Shl, one, shift);
        let mask = m.op(Bin::Sub, divisor, one);
        let remainder = m.op(Bin::And, product, mask);
        let half = m.op(Bin::LShr, divisor, one);
        let increment = Self::even_increment(&mut m, integer, remainder, half, zero, one);
        let rounded = m.op(Bin::Add, integer, increment);

        // The encoding of positive halves is monotonic through infinity.
        let unit = m.k(0x3c00);
        let saturated = m.test(pred::IUGE, magnitude, unit);
        let bounded = m.pick(saturated, scale, rounded);
        let infinity = m.k(0x7c00);
        let nan = m.test(pred::IUGT, magnitude, infinity);
        let positive = m.pick(nan, zero, bounded);
        let below_zero = if signed {
            m.op(Bin::Sub, zero, positive)
        } else {
            zero
        };
        let result = m.pick(negative, below_zero, positive);
        Ok(self.mask_half(result))
    }

    /// VOP3P (and VOP2/VOP3 `v_pk_fmac_f16`) packed 16-bit lane lowering.
    fn packed16(&mut self, inst: &Inst, op: &str, guard: Option<V>) -> Result<(), Why> {
        let v = Self::valu_fields(&inst.fields);
        let (float, ternary) = packed_operands(op, v)?;
        let is_fmac = op == "fmac_f16";
        let reg = vector_register(v.dst, "a packed result outside a VGPR")?;
        let acc_val = if is_fmac {
            Some(self.i32_of(inst.read(Reg::V(reg)).ok_or("an accumulator")?)?)
        } else {
            None
        };
        let c = self.cur;
        let native = float && host_float_bits() & 0x200 != 0 && self.mode16 != Some(3);
        let mut lane = |select: u8, negate: u8| -> Result<V, Why> {
            let mut source = |k: usize| -> Result<V, Why> {
                let raw = if is_fmac && k == 2 {
                    acc_val.ok_or("an accumulator")?
                } else {
                    let op = v.src.get(k).ok_or("a missing operand")?;
                    // Packed integer operations use the f32 bits of inline floats.
                    if float {
                        self.f16_operand(inst, op)?
                    } else {
                        self.operand(inst, op)?
                    }
                };
                let aligned = self.align_half(raw, select >> k & 1 != 0);
                let bits = self.mask_half(aligned);
                let abs = is_fmac && k < 2 && (v.abs >> k & 1 != 0);
                let neg = if is_fmac && k == 2 {
                    false
                } else {
                    negate >> k & 1 != 0
                };
                Ok(if native {
                    super::pegasus_lower::half_from_i32(&mut self.s, c, bits, abs, neg)
                } else if float {
                    let x = self.widen_half(bits);
                    self.float_modifiers(x, abs, neg)
                } else {
                    bits
                })
            };
            let (a, b) = (source(0)?, source(1)?);
            let third = if ternary { Some(source(2)?) } else { None };
            let bits = if float {
                let result = self.half_float_op(v, op, native, a, b, third);
                // Native half_to_i32 already zero-extends the result.
                if native {
                    return Ok(result);
                }
                result
            } else {
                self.word_integer(op, a, b, third)
            };
            Ok(self.mask_half(bits))
        };
        let (opsel_lo, opsel_hi, neg_lo, neg_hi) = if is_fmac {
            (0u8, 0b111u8, v.neg, v.neg)
        } else {
            (v.opsel, v.opsel_hi, v.neg, v.neg_hi)
        };
        let lo = lane(opsel_lo, neg_lo)?;
        let hi = lane(opsel_hi, neg_hi)?;
        let r = self.join_halves(lo, hi);
        self.write(inst, Reg::V(reg), r, guard);
        Ok(())
    }

    fn invert_word(&mut self, value: V) -> V {
        let ones = self.s.m.i32(u32::MAX);
        self.s.m.bin(self.cur, Bin::Xor, value, ones)
    }

    /// Bit position of byte (index mod 4).
    fn byte_shift(&mut self, index: V) -> V {
        let three = self.s.m.i32(3);
        let byte = self.s.m.bin(self.cur, Bin::And, index, three);
        self.s.m.bin(self.cur, Bin::Shl, byte, three)
    }

    fn low_ones(&mut self, one: V, width: V) -> V {
        let limit = self.s.m.bin(self.cur, Bin::Shl, one, width);
        self.s.m.bin(self.cur, Bin::Sub, limit, one)
    }

    /// Restrict a ballot to the bits preceding this lane in the selected word.
    fn lanes_below(&mut self, inst: &Inst, bits: V, high: bool) -> Result<V, Why> {
        let wrap = if self.mask_data == MaskData::Host {
            let Fields::Valu(v) = &inst.fields else {
                unreachable!()
            };
            let all = match v.src.first() {
                Some(Operand::Const(193)) => true,
                Some(&Operand::Scalar { code, .. })
                    if inst.read(Reg::S(code)).is_some_and(|id| {
                        self.x.st.masks.contains_key(&id) || self.x.st.highs.contains_key(&id)
                    }) =>
                {
                    false
                }
                _ => return Err("v_mbcnt of a mask that is no ballot (console lane layout)"),
            };
            self.s.flags |= flags::WAVE_OPS;
            // Host waves wider than wave32 repeat the all-ones count every 32 lanes.
            all && !self.x.native.wave64
        } else {
            if self.s.mesh.is_none() {
                self.cross_lane(false)?;
            }
            false
        };
        let c = self.cur;
        let mut count = self.console_lane();
        if wrap {
            let mask = self.s.m.i32(31);
            count = self.s.m.bin(c, Bin::And, count, mask);
        }
        if high {
            let (width, zero) = (self.s.m.i32(32), self.s.m.i32(0));
            let offset = self.s.m.bin(c, Bin::Sub, count, width);
            let in_low = self.s.m.cmp(c, pred::IULT, count, width);
            count = self.s.m.select(c, in_low, zero, offset);
        }

        // Form a valid shift count even when all 32 bits must be counted.
        let [one, width, full, mask] = [1, 32, u32::MAX, 31].map(|x| self.s.m.i32(x));
        let shift = self.s.m.bin(c, Bin::And, count, mask);
        let prefix = self.low_ones(one, shift);
        let whole = self.s.m.cmp(c, pred::IUGE, count, width);
        let visible = self.s.m.select(c, whole, full, prefix);
        Ok(self.s.m.bin(c, Bin::And, bits, visible))
    }

    fn integer(&mut self, inst: &Inst, name: &'static str) -> Result<V, Why> {
        let c = self.cur;
        let s = |l: &mut Self, k| l.src(inst, k);
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let m31 = |l: &mut Self, x| l.mask_at(c, x, 31);
        let binary = |l: &mut Self, op, reverse| -> Result<V, Why> {
            let (a, b) = (s(l, 0)?, s(l, 1)?);
            let (lhs, rhs) = if reverse { (b, a) } else { (a, b) };
            Ok(l.s.m.bin(c, op, lhs, rhs))
        };
        let shift = |l: &mut Self, op| -> Result<V, Why> {
            let (amount, value) = (s(l, 0)?, s(l, 1)?);
            let count = m31(l, amount);
            Ok(l.s.m.bin(c, op, value, count))
        };
        // Three-source operations associate left. Mask shift counts immediately
        // before their shift, after all source reads.
        let combine = |l: &mut Self, first: Bin, second: Bin| -> Result<V, Why> {
            let (a, b, d) = (s(l, 0)?, s(l, 1)?, s(l, 2)?);
            let b = if matches!(first, Bin::Shl) {
                m31(l, b)
            } else {
                b
            };
            let pair = l.s.m.bin(c, first, a, b);
            let d = if matches!(second, Bin::Shl) {
                m31(l, d)
            } else {
                d
            };
            Ok(l.s.m.bin(c, second, pair, d))
        };
        let high_product = |l: &mut Self, signed| -> Result<V, Why> {
            let (lhs, rhs) = (s(l, 0)?, s(l, 1)?);
            Ok(l.mul_hi(lhs, rhs, signed))
        };
        Ok(match name {
            "v_and_b32" => binary(self, Bin::And, false)?,
            "v_or_b32" => binary(self, Bin::Or, false)?,
            "v_xor_b32" => binary(self, Bin::Xor, false)?,
            "v_add_nc_u32" => binary(self, Bin::Add, false)?,
            "v_sub_nc_u32" => binary(self, Bin::Sub, false)?,
            "v_subrev_nc_u32" => binary(self, Bin::Sub, true)?,
            "v_mul_lo_u32" => binary(self, Bin::Mul, false)?,
            "v_not_b32" | "v_xnor_b32" => {
                let value = if name == "v_not_b32" {
                    s(self, 0)?
                } else {
                    binary(self, Bin::Xor, false)?
                };
                self.invert_word(value)
            }
            "v_lshlrev_b32" => shift(self, Bin::Shl)?,
            "v_lshrrev_b32" => shift(self, Bin::LShr)?,
            "v_ashrrev_i32" => shift(self, Bin::AShr)?,
            "v_lshl_add_u32" => combine(self, Bin::Shl, Bin::Add)?,
            "v_lshl_or_b32" => combine(self, Bin::Shl, Bin::Or)?,
            "v_add_lshl_u32" => combine(self, Bin::Add, Bin::Shl)?,
            "v_and_or_b32" => combine(self, Bin::And, Bin::Or)?,
            "v_or3_b32" => combine(self, Bin::Or, Bin::Or)?,
            "v_xad_u32" => combine(self, Bin::Xor, Bin::Add)?,
            "v_add3_u32" => combine(self, Bin::Add, Bin::Add)?,
            "v_xor3_b32" => combine(self, Bin::Xor, Bin::Xor)?,
            "v_mul_u32_u24" | "v_mul_i32_i24" | "v_mad_u32_u24" | "v_mad_i32_i24" => {
                let inputs = [s(self, 0)?, s(self, 1)?];
                let addend = if name.starts_with("v_mad") {
                    Some(s(self, 2)?)
                } else {
                    None
                };
                let signed = name.ends_with("_i24");
                let [a, b] = if !signed && host_float_bits() != 0 {
                    let mask = k(self, 0x00ff_ffff);
                    inputs.map(|x| self.s.m.bin(c, Bin::And, x, mask))
                } else {
                    let shift = k(self, 8);
                    let right = if signed { Bin::AShr } else { Bin::LShr };
                    inputs.map(|x| {
                        let aligned = self.s.m.bin(c, Bin::Shl, x, shift);
                        self.s.m.bin(c, right, aligned, shift)
                    })
                };
                let product = self.s.m.bin(c, Bin::Mul, a, b);
                match addend {
                    Some(d) => self.s.m.bin(c, Bin::Add, product, d),
                    None => product,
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
                let opposite = self.invert_word(m);
                let [set, clear] = [(m, a), (opposite, b)]
                    .map(|(mask, word)| self.s.m.bin(c, Bin::And, mask, word));
                self.s.m.bin(c, Bin::Or, set, clear)
            }
            "v_max_i32" | "v_min_i32" | "v_max_u32" | "v_min_u32" | "v_min3_i32" | "v_max3_i32"
            | "v_min3_u32" | "v_max3_u32" | "v_med3_i32" | "v_med3_u32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let third = match name {
                    "v_min_i32" | "v_max_i32" | "v_min_u32" | "v_max_u32" => None,
                    _ => Some(s(self, 2)?),
                };
                let native = host_float_bits() != 0;
                // Keep the comparison network identical for both backends.
                let (min, max) = if name.ends_with("_i32") {
                    ((38, pred::SLT), (37, pred::SGT))
                } else {
                    ((40, pred::IULT), (39, pred::IUGT))
                };
                let mut pick = |(op, predicate), x, y| {
                    if native {
                        super::pegasus_lower::emit_int_minmax(&mut self.s, c, op, x, y)
                    } else {
                        let take_x = self.s.m.cmp(c, predicate, x, y);
                        self.s.m.select(c, take_x, x, y)
                    }
                };
                match third {
                    Some(d) if name.starts_with("v_med3") => {
                        let lo = pick(min, a, b);
                        let hi = pick(max, a, b);
                        let upper = pick(min, hi, d);
                        pick(max, lo, upper)
                    }
                    _ => {
                        let order = if name.starts_with("v_min") { min } else { max };
                        let pair = pick(order, a, b);
                        match third {
                            Some(d) => pick(order, pair, d),
                            None => pair,
                        }
                    }
                }
            }
            "v_mul_hi_u32" => high_product(self, false)?,
            "v_mul_hi_i32" => high_product(self, true)?,
            "v_alignbit_b32" | "v_alignbyte_b32" => {
                let (hi, lo, offset) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let right = if name == "v_alignbyte_b32" {
                    self.byte_shift(offset)
                } else {
                    m31(self, offset)
                };
                // The complementary count wraps at zero. Suppress the
                // upper word in that case instead of issuing a shift by 32.
                let width = k(self, 32);
                let low = self.s.m.bin(c, Bin::LShr, lo, right);
                let remaining = self.s.m.bin(c, Bin::Sub, width, right);
                let left = m31(self, remaining);
                let high = self.s.m.bin(c, Bin::Shl, hi, left);
                let zero = k(self, 0);
                let aligned = self.s.m.cmp(c, pred::EQ, right, zero);
                let extra = self.s.m.select(c, aligned, zero, high);
                self.s.m.bin(c, Bin::Or, low, extra)
            }
            "v_bfrev_b32" => {
                let a = s(self, 0)?;
                self.s
                    .op(c, "unary.i32", Attr::ReadNone, self.s.t.i32, 30, &[a])
            }
            "v_ffbl_b32" | "v_ffbh_u32" | "v_ffbh_i32" => {
                // DXIL shares the ISA's -1 sentinel when no bit qualifies.
                let value = s(self, 0)?;
                let op = match name {
                    "v_ffbl_b32" => 32,
                    "v_ffbh_u32" => 33,
                    _ => 34,
                };
                self.s.op(
                    c,
                    "unaryBits.i32",
                    Attr::ReadNone,
                    self.s.t.i32,
                    op,
                    &[value],
                )
            }
            "v_bcnt_u32_b32" | "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                let (bits, addend) = (s(self, 0)?, s(self, 1)?);
                let counted = if name == "v_bcnt_u32_b32" {
                    bits
                } else {
                    self.lanes_below(inst, bits, name == "v_mbcnt_hi_u32_b32")?
                };
                let n = self.s.op(
                    c,
                    "unaryBits.i32",
                    Attr::ReadNone,
                    self.s.t.i32,
                    31,
                    &[counted],
                );
                self.s.m.bin(c, Bin::Add, n, addend)
            }
            "v_perm_b32" => {
                // Byte i of the result is byte S of {src0, src1} (src1 the
                // low dword) for selector byte S below 8; 8-11 repeat the
                // sign of bytes 1 and 3 of src1, then of src0; 12 is 0x00,
                // higher 0xFF.
                let v = Self::valu_fields(&inst.fields);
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
                let (width, offset) = (s(self, 0)?, s(self, 1)?);
                let one = k(self, 1);
                let [width, offset] = [width, offset].map(|x| m31(self, x));
                let field = self.low_ones(one, width);
                self.s.m.bin(c, Bin::Shl, field, offset)
            }
            "v_cvt_pk_u8_f32" => {
                let source = self.fsrc(inst, 0)?;
                let (slot, original) = (s(self, 1)?, s(self, 2)?);
                let rounded = self.unary(26, source);
                let byte = self.clamp_to_integer(rounded, 0.0, 255.0, Cast::FpToUi);
                let shift = self.byte_shift(slot);
                let placed = self.s.m.bin(c, Bin::Shl, byte, shift);
                let mask = k(self, 0xff);
                let occupied = self.s.m.bin(c, Bin::Shl, mask, shift);
                let keep = self.invert_word(occupied);
                let outside = self.s.m.bin(c, Bin::And, original, keep);
                self.s.m.bin(c, Bin::Or, outside, placed)
            }
            unknown => return Err(unknown),
        })
    }

    /// Class bits 0 and 1 distinguish signaling and quiet NaNs. The remaining
    /// classes run from negative infinity through both zeros to positive infinity.
    fn compare_class(&mut self, inst: &Inst, half: bool) -> Result<V, Why> {
        let bits = if half {
            self.modified_half_bits(inst)?
        } else {
            let value = self.fsrc(inst, 0)?;
            self.as_int(value)
        };
        let mask = self.src(inst, 1)?;
        let mut m = BlockMath {
            block: self.cur,
            s: &mut self.s,
        };
        let (width, sign_at) = if half { (10, 15) } else { (23, 31) };
        let fraction_width = m.k(width);
        let sign_shift = m.k(sign_at);
        let max_exp = m.k((1 << (sign_at - width)) - 1);
        let fraction_mask = m.k((1 << width) - 1);
        let quiet_bit = m.k(1 << (width - 1));
        let top = m.op(Bin::LShr, bits, fraction_width);
        let exp = m.op(Bin::And, top, max_exp);
        let fraction = m.op(Bin::And, bits, fraction_mask);
        let sign = m.op(Bin::LShr, bits, sign_shift);
        let zero = m.k(0);
        let small = m.test(pred::EQ, exp, zero);
        let special = m.test(pred::EQ, exp, max_exp);
        let exact = m.test(pred::EQ, fraction, zero);
        let quiet = m.op(Bin::And, bits, quiet_bit);
        let quiet = m.test(pred::NE, quiet, zero);

        // Positive classes 6..9 mirror to negative classes 5..2.
        let (normal, inf, positive_zero, subnormal) = (m.k(8), m.k(9), m.k(6), m.k(7));
        let tiny = m.pick(exact, positive_zero, subnormal);
        let finite = m.pick(small, tiny, normal);
        let positive = m.pick(special, inf, finite);
        let mirror = m.k(11);
        let negative = m.op(Bin::Sub, mirror, positive);
        let sign_set = m.test(pred::NE, sign, zero);
        let signed = m.pick(sign_set, negative, positive);

        let (one, signaling) = (m.k(1), m.k(0));
        let nan_class = m.pick(quiet, one, signaling);
        let yes = m.s.m.bool(true);
        let payload = m.op(Bin::Xor, exact, yes);
        let nan = m.op(Bin::And, payload, special);
        let index = m.pick(nan, nan_class, signed);
        let selected = m.op(Bin::LShr, mask, index);
        let bit = m.op(Bin::And, selected, one);
        Ok(m.test(pred::NE, bit, zero))
    }

    fn compare(&mut self, inst: &Inst, rest: &str) -> Result<(), Why> {
        let Some((op, ty)) = rest.rsplit_once('_') else {
            return Err("a compare");
        };
        let c = self.cur;
        let unsupported = inst.name();
        let r = match ty {
            // Avoid fcmp false/true on WARP (device removal). Unlike integer
            // constants these predicates must not read or validate the inputs.
            "f32" | "f16" if matches!(op, "f" | "tru") => {
                return self.lane_constant(inst, op == "tru");
            }
            "f32" | "f16" if op == "class" => self.compare_class(inst, ty == "f16")?,
            "f32" | "f16" => {
                let read = if ty == "f16" {
                    Self::half_fsrc
                } else {
                    Self::fsrc
                };
                let a = read(self, inst, 0)?;
                let b = read(self, inst, 1)?;
                if op == "lg" {
                    // Ordered and not equal, false for a NaN, as `olt | ogt`.
                    // `fcmp one` means the same, but the AMD D3D12 driver
                    // runs it as unordered (true for a NaN) where NVIDIA
                    // and WARP do not; olt and ogt agree on all three.
                    let [below, above] = [pred::OLT, pred::OGT].map(|p| self.s.m.cmp(c, p, a, b));
                    self.s.m.bin(c, Bin::Or, below, above)
                } else {
                    let predicate = float_predicate(op).ok_or(unsupported)?;
                    self.s.m.cmp(c, predicate, a, b)
                }
            }
            "u64" | "i64" | "u32" | "i32" | "u16" | "i16" => {
                // Integer constants still validate both operands. The 64-bit
                // encoding has no constant predicates.
                let (a, b) = match ty {
                    "u64" | "i64" => (self.src64(inst, 0)?, self.src64(inst, 1)?),
                    "u32" | "i32" => (self.src(inst, 0)?, self.src(inst, 1)?),
                    _ => {
                        let (a, b) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
                        if ty == "i16" {
                            let shift = self.s.m.i32(16);
                            (self.signed_word(a, shift), self.signed_word(b, shift))
                        } else {
                            (a, b)
                        }
                    }
                };
                let wide = matches!(ty, "u64" | "i64");
                if !wide && matches!(op, "t" | "f") {
                    return self.lane_constant(inst, op == "t");
                }
                let predicate = integer_predicate(op, ty.starts_with('i')).ok_or(if wide {
                    "a 64-bit compare"
                } else {
                    "an integer compare"
                })?;
                self.s.m.cmp(c, predicate, a, b)
            }
            _ => return Err(unsupported),
        };
        self.lane_bits_for(inst, r);
        Ok(())
    }

    fn lane_constant(&mut self, inst: &Inst, value: bool) -> Result<(), Why> {
        let bit = self.s.m.bool(value);
        self.lane_bits_for(inst, bit);
        Ok(())
    }

    fn lane_bits_for(&mut self, inst: &Inst, r: V) {
        let Fields::Valu(alu) = &inst.fields else {
            return;
        };
        // CMPX always updates EXEC. Only the low word identifies the mask,
        // but a data read of either word must still diagnose the missing value.
        let mask = match alu.dst {
            _ if inst.name().starts_with("v_cmpx") => inst.write(Reg::S(EXEC)),
            Some(Operand::Scalar { code, .. }) => inst.write(Reg::S(code)),
            _ => None,
        };
        if let Some(key) = mask {
            self.lane_bits.insert(key, r);
        }
        let unavailable = Val::Missing("a lane mask read as data");
        for &(_, word) in &inst.writes {
            self.vals.entry(word).or_insert(unavailable);
        }
    }

    fn interp(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        let &operation = self
            .interps
            .get(&site)
            .ok_or("the first half of an interpolation")?;
        let (dest, weight, previous) = match &inst.fields {
            Fields::Vintrp { dst, src, .. } => (Some(*dst), Some(*src), Some(*dst)),
            Fields::Valu(v) if v.abs | v.neg != 0 => return Err("interpolation operand modifiers"),
            Fields::Valu(v) => (v.dst, v.src.get(1).copied(), v.src.get(2).copied()),
            _ => unreachable!(),
        };
        let reg = vector_register(dest, "an interpolation")?;
        let (attribute, eval, add) = self.interp_eval(inst, operation, weight, previous)?;
        let bits = self.interp_value(inst, reg, attribute, eval, add)?;
        // Interpolation runs in helper lanes too.
        self.write(inst, Reg::V(reg), bits, None);
        Ok(())
    }

    /// Resolve the weights before looking up the host signature. A standalone
    /// P2 adds the previous result after evaluating its weighted difference.
    fn interp_eval(
        &mut self,
        inst: &Inst,
        op: &Interp,
        weight: Option<Operand>,
        previous: Option<Operand>,
    ) -> Result<(crate::io::Attribute, Eval, Option<V>), Why> {
        let weights = |p0, i, j| Eval::Weights { p0, i, j };
        match *op {
            Interp::Interpolated {
                attribute,
                barycentric,
                ..
            } => {
                let Some(mode) = interp_mode(barycentric) else {
                    return Err("pull-model interpolation");
                };
                if !self.per_vertex(attribute.row) {
                    return Ok((attribute, Eval::Mode(mode), None));
                }
                // Mixed use forces a flat declaration. Reconstruct the usual
                // interpolation using the two SV_Barycentrics components.
                let mut component = |k| match self.barycentric(barycentric, k) {
                    Val::I32(x) => Ok(Some(self.as_float(x))),
                    Val::Missing(reason) => Err(reason),
                    Val::Bit(_) => unreachable!(),
                };
                Ok((attribute, weights(true, component(0)?, component(1)?), None))
            }
            Interp::Vertex { attribute, vertex } => {
                if vertex == 2 {
                    return Ok((attribute, Eval::Mode(1), None));
                }
                if !self.interpolated(attribute.row) {
                    return Err("a non-provoking vertex value");
                }
                // P10 or P20, without the provoking vertex term.
                let unit = self.s.m.f32(1.0f32.to_bits());
                let delta = weights(
                    false,
                    (vertex == 0).then_some(unit),
                    (vertex != 0).then_some(unit),
                );
                Ok((attribute, delta, None))
            }
            Interp::Weighted { attribute } => {
                let mut read = |operand: Option<Operand>| {
                    let bits = self.operand(inst, &operand.ok_or("an interpolation operand")?)?;
                    Ok::<_, Why>(self.as_float(bits))
                };
                if inst.name().starts_with("v_interp_p1") {
                    Ok((attribute, weights(true, Some(read(weight)?), None), None))
                } else {
                    let base = read(previous)?;
                    Ok((
                        attribute,
                        weights(false, None, Some(read(weight)?)),
                        Some(base),
                    ))
                }
            }
        }
    }

    fn interp_value(
        &mut self,
        inst: &Inst,
        reg: u8,
        attr: crate::io::Attribute,
        eval: Eval,
        add: Option<V>,
    ) -> Result<V, Why> {
        let name = inst.name();
        let narrow = name.ends_with("_f16");
        let channel = |ctx: &mut Self, row, col| {
            let bits = ctx.eval_channel(row, col, eval)?;
            let f = ctx.as_float(bits);
            Ok::<_, Why>(add.map_or(f, |base| ctx.s.m.bin(ctx.cur, Bin::Add, base, f)))
        };
        let half_input = match &self.x.native.io {
            StageIo::Ps { inputs, .. } => inputs
                .iter()
                .find(|input| input.row == attr.row && input.fp16),
            _ => None,
        };
        let Some(input) = half_input else {
            if narrow || attr.high {
                return Err("a 16-bit read of a 32-bit input");
            }
            let f = channel(self, attr.row, attr.channel)?;
            return Ok(self.as_int(f));
        };
        let layout = input
            .pack2
            .then(|| input_packs(&self.x.native.io, &self.s.inputs));
        let half = |ctx: &mut Self, h: u8| {
            let location = match &layout {
                Some(packs) => packed_half(&ctx.s.inputs, packs, attr.row, h),
                None => (h & 1 == 0).then_some((attr.row, h / 2)),
            };
            location
                .map(|(row, col)| channel(ctx, row, col))
                .transpose()
        };
        let first = attr.channel * 2;
        if narrow {
            let val = half(self, first + u8::from(attr.high))?
                .ok_or("a packed input half no element holds")?;
            // P1LL leaves a full precision intermediate for P2.
            if name == "v_interp_p1ll_f16" {
                return Ok(self.as_int(val));
            }
            let bits = self.f16_narrow(val);
            return Ok(self.low_half(inst, reg, bits));
        }
        if !matches!(eval, Eval::Mode(1)) {
            return Err("32-bit interpolation of a 16-bit input");
        }
        // Flat MOV reads both halves. Unassigned halves read as zero.
        let block = self.cur;
        let zero = self.s.m.i32(0);
        let mut read = |h| Ok::<_, Why>(half(self, h)?.map_or(zero, |v| self.f16_narrow(v)));
        let lo = read(first)?;
        let hi = read(first + 1)?;
        let shift = self.s.m.i32(16);
        Ok(self.pack_halves(block, lo, hi, shift))
    }

    /// A row needs per-vertex access for custom weights, or when a vertex
    /// difference is requested alongside ordinary interpolation.
    fn per_vertex(&self, row: u8) -> bool {
        let mut delta = false;
        for (_, op) in &self.x.io.interps {
            match op {
                Interp::Weighted { attribute } if attribute.row == row => return true,
                Interp::Vertex { attribute, vertex } if attribute.row == row && *vertex != 2 => {
                    delta = true
                }
                _ => {}
            }
        }
        delta && self.interpolated(row)
    }

    fn interpolated(&self, row: u8) -> bool {
        self.x.io.interps.iter().any(|(_, op)| matches!(op,
            Interp::Interpolated {attribute, ..} | Interp::Weighted {attribute} if attribute.row == row
        ))
    }

    fn eval_channel(&mut self, row: u8, ch: u8, eval: Eval) -> Result<V, Why> {
        let Some((id, col)) = self.find_input(row, ch) else {
            return Err("an input the signature lacks");
        };
        let input = &mut self.s.inputs[id];
        let bound = (input.usage != 0).then_some(input.interp);
        input.interp = eval.signature_mode(bound)?;

        match eval {
            Eval::Mode(_) => {
                let Val::I32(bits) = self.load_any_input(id, col) else {
                    return Err("an input");
                };
                Ok(bits)
            }
            Eval::Weights { p0, i, j } => {
                let origin = self.vertex_input(id, col, 0);
                // Keep the standalone product separate. Only accumulated terms use MAD.
                let mut term = |sum: Option<V>, k, weight: Option<V>| {
                    let Some(w) = weight else { return sum };
                    let sample = self.vertex_input(id, col, k);
                    let delta = self.s.m.bin(self.cur, Bin::Sub, sample, origin);
                    Some(match sum {
                        None => self.s.m.bin(self.cur, Bin::Mul, w, delta),
                        Some(base) => self.fmad(w, delta, base),
                    })
                };
                let first = term(p0.then_some(origin), 1, i);
                let result = term(first, 2, j).ok_or("an interpolation")?;
                Ok(self.as_int(result))
            }
        }
    }

    fn vertex_input(&mut self, id: usize, col: u8, k: u8) -> V {
        let input = &mut self.s.inputs[id];
        input.usage |= 1 << col;
        self.s.flags |= flags::BARYCENTRICS;
        let float = input.comp == 9;
        let (name, ty) = if float {
            ("attributeAtVertex.f32", self.s.t.f32)
        } else {
            ("attributeAtVertex.i32", self.s.t.i32)
        };
        let args = [
            self.s.m.i32(id as u32),
            self.s.m.i32(0),
            self.s.m.i8(col),
            self.s.m.i8(k),
        ];
        let block = self.s.entry;
        let value = self.s.op(block, name, Attr::ReadNone, ty, 137, &args);
        if float {
            value
        } else {
            self.s.m.cast(block, Cast::Bitcast, value, self.s.t.f32)
        }
    }

    fn pack_halves(&mut self, block: usize, lo: V, hi: V, shift: V) -> V {
        let upper = self.s.m.bin(block, Bin::Shl, hi, shift);
        self.s.m.bin(block, Bin::Or, lo, upper)
    }

    // GFX10 preserves the destination's high bits on a 16-bit VGPR write.
    fn low_half(&mut self, inst: &Inst, reg: u8, x: V) -> V {
        let prior = inst
            .read(Reg::V(reg))
            .and_then(|value| self.i32_of(value).ok())
            .unwrap_or_else(|| self.s.m.i32(0));
        let high = self.s.m.i32(!0xffff);
        let low = self.s.m.i32(0xffff);
        let [keep, insert] = [(prior, high), (x, low)]
            .map(|(value, mask)| self.s.m.bin(self.cur, Bin::And, value, mask));
        self.s.m.bin(self.cur, Bin::Or, keep, insert)
    }
}

/// Decoded image request. Address offsets count VGPRs, component offsets
/// count values within a group (each gradient starts on a word boundary).
struct ImageAccess<'i> {
    inst: &'i Inst,
    site: Site,
    source: &'i Source,
    guard: Option<V>,
    block: usize,
    data: Operand,
    regs: Vec<u8>,
    kind: u32,
    coords: usize,
    mask: u8,
    a16: bool,
    d16: bool,
    unorm: bool,
    uav: bool,
}

impl ImageAccess<'_> {
    fn word_id(&self, n: usize) -> Result<Value, Why> {
        self.regs
            .get(n)
            .and_then(|&reg| self.inst.read(Reg::V(reg)))
            .ok_or("an image address")
    }

    fn word(&self, ctx: &mut Lower, n: usize) -> Result<V, Why> {
        ctx.i32_of(self.word_id(n)?)
    }

    fn component(&self, ctx: &mut Lower, base: usize, axis: usize) -> Result<V, Why> {
        let index = if self.a16 { axis / 2 } else { axis };
        let bits = self.word(ctx, base + index)?;
        Ok(self.unpack(ctx, bits, axis))
    }

    fn unpack(&self, ctx: &mut Lower, word: V, axis: usize) -> V {
        if !self.a16 {
            return word;
        }
        let shift = ctx.s.m.i32((axis as u32 & 1) * 16);
        let mask = ctx.s.m.i32(0xffff);
        let shifted = ctx.s.m.bin(ctx.cur, Bin::LShr, word, shift);
        ctx.s.m.bin(ctx.cur, Bin::And, shifted, mask)
    }

    fn as_coord(&self, ctx: &mut Lower, word: V) -> V {
        if self.a16 {
            ctx.widen_half_at(ctx.cur, word)
        } else {
            ctx.as_float(word)
        }
    }

    fn float(&self, ctx: &mut Lower, base: usize, axis: usize) -> Result<V, Why> {
        let raw = self.component(ctx, base, axis)?;
        Ok(self.as_coord(ctx, raw))
    }

    fn location(&self, ctx: &mut Lower, undef: V) -> Result<[V; 3], Why> {
        let mut xyz = [undef; 3];
        for (axis, slot) in xyz[..self.coords].iter_mut().enumerate() {
            *slot = self.component(ctx, 0, axis)?;
        }
        Ok(xyz)
    }

    fn data_reg(&self, why: Why) -> Result<u8, Why> {
        match self.data {
            Operand::Vector { reg, .. } => Ok(reg),
            _ => Err(why),
        }
    }

    fn handle(&self, ctx: &mut Lower, format: u32) -> Result<V, Why> {
        let kind = if self.uav {
            self.kind | 0x1000
        } else {
            self.kind
        };
        ctx.handle(self.site, self.source, false, (kind, format))
    }
}

enum Texels {
    Load(V),
    Samples {
        results: Vec<V>,
        selector: Option<V>,
    },
    Gather([V; 4]),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SampleKind {
    Implicit,
    Bias,
    Level,
    Grad,
    Compare,
    CompareZero,
    Lod,
    Gather,
}

impl Eval {
    /// Weighted evaluation fetches raw vertex values from a constant input.
    fn signature_mode(self, bound: Option<u8>) -> Result<u8, Why> {
        let mode = match self {
            Self::Mode(mode) => mode,
            Self::Weights { .. } => 1,
        };
        match bound {
            Some(previous) if previous != mode => Err("one input interpolated two ways"),
            _ => Ok(mode),
        }
    }
}

const WIDE_MODIFIERS: Why = "64-bit operand modifiers";

fn vector_register(operand: Option<Operand>, reason: Why) -> Result<u8, Why> {
    match operand {
        Some(Operand::Vector { reg, .. }) => Ok(reg),
        _ => Err(reason),
    }
}

fn quad_control(pattern: Dpp) -> Option<u8> {
    match pattern {
        Dpp::Row { ctrl, .. } => u8::try_from(ctrl).ok(),
        Dpp::Lanes { .. } => None,
    }
}

/// Select the arithmetic domain and arity before examining any operands.
fn packed_operands(op: &str, fields: &crate::gfx10::Valu) -> Result<(bool, bool), Why> {
    let (float, ternary) = match op {
        "fma_f16" | "fmac_f16" => (true, true),
        "add_f16" | "mul_f16" | "min_f16" | "max_f16" => (true, false),
        "mad_u16" | "mad_i16" => (false, true),
        "add_u16" | "sub_u16" | "add_i16" | "sub_i16" | "mul_lo_u16" | "lshlrev_b16"
        | "lshrrev_b16" | "ashrrev_i16" | "max_u16" | "min_u16" | "max_i16" | "min_i16" => {
            (false, false)
        }
        _ => return Err("a packed 16-bit operation"),
    };
    // Output scaling has the same historical diagnostic for both domains.
    const MODIFIERS: Why = "modifiers on a packed integer operation";
    if fields.omod != 0 {
        return Err(MODIFIERS);
    }
    if !float && (fields.clamp || fields.neg | fields.neg_hi != 0) {
        return Err(MODIFIERS);
    }
    Ok((float, ternary))
}

fn float_predicate(op: &str) -> Option<u8> {
    Some(match op {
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
        _ => return None,
    })
}

fn integer_predicate(op: &str, signed: bool) -> Option<u8> {
    let pair = match op {
        "eq" => return Some(pred::EQ),
        "ne" | "lg" => return Some(pred::NE),
        "lt" => (pred::SLT, pred::IULT),
        "le" => (pred::SLE, pred::IULE),
        "gt" => (pred::SGT, pred::IUGT),
        "ge" => (pred::SGE, pred::IUGE),
        _ => return None,
    };
    Some(if signed { pair.0 } else { pair.1 })
}

#[derive(Debug, PartialEq, Eq)]
struct ImageOperation {
    cube_eligible: bool,
    store: bool,
}

/// Determine cube eligibility and write access before touching a resource.
fn image_operation(name: &str, tfe: bool, lwe: bool) -> Result<ImageOperation, Why> {
    match (tfe, lwe) {
        (false, false) => {
            let cube = name == "image_get_resinfo"
                || name.starts_with("image_sample")
                || name.starts_with("image_gather");
            Ok(ImageOperation {
                cube_eligible: cube,
                store: name.starts_with("image_store"),
            })
        }
        _ => Err("an image access with tfe or lwe"),
    }
}

/// Return the DXIL resource kind and the number of coordinate registers.
fn image_shape(dim: u8, cube: bool) -> Option<(u32, usize)> {
    match dim {
        0 => Some((1, 1)),
        1 => Some((2, 2)),
        2 => Some((4, 3)),
        3 if cube => Some((5, 3)),
        4 => Some((6, 2)),
        5 => Some((7, 3)),
        _ => None,
    }
}

/// Both address spaces use the same DXIL operation numbers. Only image
/// subtraction is supported, via negation followed by atomic add.
fn atomic_opcode(suffix: &str) -> Option<u32> {
    match suffix {
        "add" => Some(0),
        "and" => Some(1),
        "or" => Some(2),
        "xor" => Some(3),
        "smin" => Some(4),
        "smax" => Some(5),
        "umin" => Some(6),
        "umax" => Some(7),
        "swap" => Some(8),
        "cmpswap" => Some(u32::MAX),
        _ => None,
    }
}

struct BufferShape {
    count: u32,
    typed: bool,
    d16: bool,
    atomic: Option<u32>,
    narrow: Option<(u32, bool)>,
}

impl BufferShape {
    /// Return the shape and whether the data register is a store source.
    fn decode(name: &'static str) -> Result<(Self, bool), Why> {
        let mut shape = Self {
            count: 1,
            typed: false,
            d16: false,
            atomic: None,
            narrow: None,
        };
        if let Some(op) = name.strip_prefix("buffer_atomic_") {
            shape.atomic = Some(atomic_opcode(op).ok_or(name)?);
            return Ok((shape, false));
        }
        let (suffix, store) = if let Some(suffix) = name.strip_prefix("buffer_store_") {
            (suffix, true)
        } else {
            let load = name
                .strip_prefix("buffer_load_")
                .or_else(|| name.strip_prefix("tbuffer_load_"));
            (load.ok_or(name)?, false)
        };
        if let Some(format) = suffix.strip_prefix("format_") {
            shape.typed = true;
            // MTBUF uses its explicit format and returns full dwords.
            shape.d16 = name.starts_with("buffer_") && format.starts_with("d16_");
            shape.count = match format.strip_prefix("d16_").unwrap_or(format) {
                "x" => 1,
                "xy" => 2,
                "xyz" => 3,
                "xyzw" => 4,
                _ => return Err(name),
            };
        } else {
            match name {
                "buffer_load_ubyte" | "buffer_store_byte" => shape.narrow = Some((8, false)),
                "buffer_load_sbyte" => shape.narrow = Some((8, true)),
                "buffer_load_ushort" | "buffer_store_short" => shape.narrow = Some((16, false)),
                "buffer_load_sshort" => shape.narrow = Some((16, true)),
                _ => {
                    shape.count = match suffix {
                        "dword" => 1,
                        "dwordx2" => 2,
                        "dwordx3" => 3,
                        "dwordx4" => 4,
                        _ => return Err(name),
                    }
                }
            }
        }
        Ok((shape, store))
    }

    // Typed stores need a full vector. Only loads reject a computed byte offset.
    fn check_typed_address(
        &self,
        store: bool,
        offen: bool,
        offset: u16,
        computed: bool,
    ) -> Result<(), Why> {
        let displaced = offen || offset != 0;
        match store {
            true if displaced || self.count != 4 => {
                Err("a typed buffer store of some channels or at an offset")
            }
            false if displaced || computed => Err("a typed buffer load at an offset"),
            _ => Ok(()),
        }
    }
}

struct ExportStore {
    id: usize,
    col: u8,
    value: Value,
    half: Option<bool>,
}

struct SubwordAccess {
    block: usize,
    handle: V,
    byte: V,
    undef: V,
    bits: u32,
    signed: bool,
}

impl<'a> Lower<'a> {
    fn widen_half_at(&mut self, block: usize, x: V) -> V {
        self.s.op(
            block,
            "legacyF16ToF32",
            Attr::ReadNone,
            self.s.t.f32,
            131,
            &[x],
        )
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
            cache,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let operation = image_operation(inst.name(), *tfe, *lwe)?;
        let name = inst.name();
        let site = (b, i);
        let guard = self.guard(b, i)?;
        let (kind, coords) = image_shape(*dim, operation.cube_eligible)
            .ok_or("an image dimension (cube loads or MSAA)")?;
        // NSA operands may split a single address across disjoint registers.
        let regs = addr
            .iter()
            .filter_map(|op| match *op {
                Operand::Vector { reg, dwords } => Some((0..dwords).map(move |k| reg + k)),
                _ => None,
            })
            .flatten()
            .collect();
        let source = self.resource_at(site, "an untracked image")?;
        let uav = operation.store
            || self
                .used_kind(source)
                .is_some_and(|entry| entry.kind == ResourceType::Uav);
        let access = ImageAccess {
            inst,
            site,
            source,
            guard,
            block: self.cur,
            data: *data,
            regs,
            kind,
            coords,
            mask: (*dmask).max(1),
            a16: *a16,
            d16: *d16,
            unorm: *unorm,
            uav,
        };
        if let Some(suffix) = name.strip_prefix("image_atomic_") {
            return self.image_atomic(&access, suffix, cache.glc);
        }
        if operation.store {
            return self.image_store(&access);
        }
        let sample = match name {
            "image_get_resinfo" => return self.image_dimensions(&access),
            "image_load" | "image_load_mip" => None,
            "image_sample" | "image_sample_o" | "image_sample_cl" => Some(SampleKind::Implicit),
            "image_sample_lz" | "image_sample_l" | "image_sample_lz_o" => Some(SampleKind::Level),
            "image_sample_b" | "image_sample_b_cl" => Some(SampleKind::Bias),
            "image_sample_d" | "image_sample_d_cl" => Some(SampleKind::Grad),
            "image_sample_c_lz" => Some(SampleKind::CompareZero),
            "image_get_lod" if self.s.pixel => Some(SampleKind::Lod),
            "image_sample_c" | "image_sample_c_cl" if self.s.pixel => Some(SampleKind::Compare),
            "image_gather4" | "image_gather4_lz" | "image_gather4_lz_o" | "image_gather4_l"
            | "image_gather4_l_o" => Some(SampleKind::Gather),
            _ => return Err(name),
        };
        if uav && sample.is_some() {
            return Err("sampling a UAV");
        }
        let integer = sample.is_none() && !access.d16 && self.texel_only_read_as_integer(inst);
        let h = access.handle(self, if integer { ELEMENTS_U32X4 } else { 0x409 })?;
        let fu = self.s.m.undef(self.s.t.f32);
        let iu = self.s.m.undef(self.s.t.i32);
        let values = if let Some(op) = sample {
            let Some(values) = self.sample_image(&access, op, h, fu, iu)? else {
                return Ok(());
            };
            values
        } else {
            let xyz = access.location(self, iu)?;
            let mip = match name {
                "image_load_mip" => access.component(self, 0, coords)?,
                _ if uav => {
                    self.s.flags |= flags::TYPED_UAV_LOADS;
                    iu
                }
                _ => self.s.m.i32(0),
            };
            let [x, y, z] = xyz;
            let args = [h, mip, x, y, z, iu, iu, iu];
            let (intrinsic, ty) = if integer {
                (
                    "textureLoad.i32",
                    self.s
                        .m
                        .named_struct("dx.types.ResRet.i32", vec![self.s.t.i32; 5]),
                )
            } else {
                ("textureLoad.f32", self.s.t.res_ret)
            };
            Texels::Load(
                self.s
                    .op(access.block, intrinsic, Attr::ReadOnly, ty, 66, &args),
            )
        };
        let mask = if sample == Some(SampleKind::Gather) {
            15
        } else {
            access.mask
        };
        self.write_texels(&access, mask, values, integer, iu)
    }

    fn image_atomic(&mut self, access: &ImageAccess, suffix: &str, glc: bool) -> Result<(), Why> {
        let subtract = suffix == "sub";
        let code =
            atomic_opcode(if subtract { "add" } else { suffix }).ok_or(access.inst.name())?;
        if access.d16 {
            return Err("a 16-bit image atomic");
        }
        let exchange = code == u32::MAX;
        // Compare-exchange carries two equally sized operands, replacement first.
        let width = match (exchange, access.mask) {
            (false, 1) | (true, 3) => 1,
            (false, 3) | (true, 15) => 2,
            _ => return Err("an image atomic data mask"),
        };
        let undef = self.s.m.undef(self.s.t.i32);
        let [x, y, z] = access.location(self, undef)?;
        let reg = access.data_reg("image atomic data")?;
        let word_count = if exchange { 2 * width } else { width };
        let words = self.vgprs(access.inst, &access.data, word_count)?;
        let wide = width == 2;
        let (ty, format, original) = if wide {
            self.s.flags |= flags::INT64 | flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64;
            (self.s.m.int(64), 0x107, self.join64(words[0], words[1]))
        } else {
            (self.s.t.i32, 0x105, words[0])
        };
        let operand = if subtract {
            let zero = self.s.m.int_const(ty, 0);
            self.s.m.bin(access.block, Bin::Sub, zero, original)
        } else {
            original
        };
        let handle = self.handle(
            access.site,
            access.source,
            false,
            (access.kind | 0x1000, format),
        )?;
        let (name, opcode, args) = if exchange {
            let expected = if wide {
                self.join64(words[2], words[3])
            } else {
                words[1]
            };
            let name = if wide {
                "atomicCompareExchange.i64"
            } else {
                "atomicCompareExchange.i32"
            };
            (name, 79, [handle, x, y, z, expected, operand])
        } else {
            let name = if wide {
                "atomicBinOp.i64"
            } else {
                "atomicBinOp.i32"
            };
            (name, 78, [handle, self.s.m.i32(code), x, y, z, operand])
        };
        let at = self.begin_guarded(access.guard);
        let result = self.s.op(self.cur, name, Attr::NoUnwind, ty, opcode, &args);
        if !glc {
            self.end_guarded(at, &[]);
            return Ok(());
        }
        let prior = self.end_guarded(at, &[(result, original)])[0];
        if wide {
            let (lo, hi) = self.split64(prior);
            self.write(access.inst, Reg::V(reg), lo, None);
            self.write(access.inst, Reg::V(reg + 1), hi, None);
        } else {
            self.write(access.inst, Reg::V(reg), prior, None);
        }
        Ok(())
    }

    fn image_store(&mut self, access: &ImageAccess) -> Result<(), Why> {
        if access.inst.name() != "image_store" {
            return Err("an image store to a mip level");
        }
        if access.mask == 0 {
            return Err("an image store of some channels");
        }
        let undef = self.s.m.undef(self.s.t.i32);
        let zero_f = self.s.m.f32(0);
        let [x, y, z] = access.location(self, undef)?;
        let reg = access.data_reg("image store data")?;
        let mut channels = [zero_f; 4];
        let mut data_pos = 0usize;
        for (ch, slot) in channels.iter_mut().enumerate() {
            if access.mask & (1 << ch) == 0 {
                continue;
            }
            let index = if access.d16 { data_pos / 2 } else { data_pos };
            let value = access
                .inst
                .read(Reg::V(reg + index as u8))
                .ok_or("image store data")?;
            *slot = if access.d16 {
                let word = self.i32_of(value)?;
                let half = self.store_half_word(self.cur, word, data_pos & 1 != 0);
                self.widen_half_at(self.cur, half)
            } else {
                self.float_of(value)?
            };
            data_pos += 1;
        }
        let h = access.handle(self, 0x409)?;
        let at = self.begin_guarded(access.guard);
        let [r, g, b, a] = channels;
        let args = [h, x, y, z, r, g, b, a, self.s.m.i8(15)];
        self.s.op(
            self.cur,
            "textureStore.f32",
            Attr::NoUnwind,
            self.s.t.void,
            67,
            &args,
        );
        self.end_guarded(at, &[]);
        Ok(())
    }

    fn store_half_word(&mut self, block: usize, bits: V, high: bool) -> V {
        if !high {
            return bits;
        }
        let shift = self.s.m.i32(16);
        self.s.m.bin(block, Bin::LShr, bits, shift)
    }

    fn dimensions(&mut self, block: usize, handle: V, mip: Option<V>) -> V {
        let ty = self
            .s
            .m
            .named_struct("dx.types.Dimensions", vec![self.s.t.i32; 4]);
        let level = mip.unwrap_or_else(|| self.s.m.i32(0));
        self.s.op(
            block,
            "getDimensions",
            Attr::ReadOnly,
            ty,
            72,
            &[handle, level],
        )
    }

    fn image_dimensions(&mut self, access: &ImageAccess) -> Result<(), Why> {
        let h = access.handle(self, 0x409)?;
        let mip = if access.uav {
            self.s.m.undef(self.s.t.i32)
        } else {
            access.component(self, 0, 0)?
        };
        let dims = self.dimensions(access.block, h, Some(mip));
        let one = self.s.m.i32(1);
        let reg = access.data_reg("an image result")?;
        // A cube supplies only width and height. UAVs always have one level.
        let extents = if access.kind == 5 { 2 } else { access.coords };
        for (k, ch) in (0..4u32)
            .filter(|ch| access.mask & (1 << ch) != 0)
            .enumerate()
        {
            let present = if ch == 3 {
                !access.uav
            } else {
                (ch as usize) < extents
            };
            let value = if present {
                self.s.m.extract(access.block, dims, ch)
            } else {
                one
            };
            self.write(access.inst, Reg::V(reg + k as u8), value, access.guard);
        }
        Ok(())
    }

    /// LOD queries write scalar results immediately. Other reads defer packing
    /// until all the source channels have been evaluated.
    fn sample_image(
        &mut self,
        access: &ImageAccess,
        op: SampleKind,
        h: V,
        fu: V,
        iu: V,
    ) -> Result<Option<Texels>, Why> {
        use SampleKind::*;
        let ImageAccess {
            inst,
            site,
            block: c,
            kind,
            coords,
            mask,
            a16,
            unorm,
            ..
        } = *access;
        let name = inst.name();
        let &ss = self
            .descriptors
            .get(&(site, true))
            .ok_or("an untracked sampler")?;
        let compare = matches!(op, Compare | CompareZero);
        if compare && (a16 || mask.count_ones() != 1) {
            return Err("a comparison sample of 16-bit coordinates or several channels");
        }
        let samp_props = (if compare { 0x800e } else { 14 }, 0);
        let (sampler_handles, selector) =
            match self.immediate_sampler_choice(site, ss, samp_props)? {
                Some(choice) => (choice.handles, Some(choice.selector)),
                None => (vec![self.handle(site, ss, true, samp_props)?], None),
            };
        let sh = sampler_handles[0];
        // Full words for offsets, bias and comparison precede separately
        // packed X/Y gradients. The array slice is never differentiated.
        let offset_word = name.ends_with("_o");
        let first = usize::from(offset_word) + usize::from(op == Bias || compare);
        let spatial = coords - usize::from(matches!(kind, 6 | 7));
        let words = |n: usize| if a16 { n.div_ceil(2) } else { n };
        let deriv_regs = match op {
            Grad if kind == 5 => words(2),
            Grad => words(spatial),
            _ => 0,
        };
        let coord_base = first + deriv_regs * 2;
        if kind == 5 && (unorm || op == Lod) {
            return Err("a cube sample with texel coordinates or a level query");
        }
        let unpack_sample_coords = |ctx: &mut Self, raw_words: &[V]| {
            let mut out_coords = [fu; 4];
            for (axis, dst) in out_coords[..coords].iter_mut().enumerate() {
                let word = raw_words[if a16 { axis / 2 } else { axis }];
                let bits = access.unpack(ctx, word, axis);
                *dst = access.as_coord(ctx, bits);
            }
            if kind == 5 {
                let cube_vec = ctx.cube_direction(out_coords[0], out_coords[1], out_coords[2]);
                out_coords[0] = cube_vec[0];
                out_coords[1] = cube_vec[1];
                out_coords[2] = cube_vec[2];
            }
            if unorm {
                let dims_res = ctx.dimensions(c, h, None);
                for (axis, dst_slot) in out_coords.iter_mut().enumerate().take(spatial) {
                    let extent_i = ctx.s.m.extract(c, dims_res, axis as u32);
                    let extent_f = ctx.s.m.cast(c, Cast::UiToFp, extent_i, ctx.s.t.f32);
                    *dst_slot = ctx.s.m.bin(c, Bin::SDiv, *dst_slot, extent_f);
                }
            }
            out_coords
        };
        let mut raw = [iu; 3];
        let raw_coords = &mut raw[..words(coords)];
        for (i, slot) in raw_coords.iter_mut().enumerate() {
            *slot = access.word(self, coord_base + i)?;
        }
        let mut cs = unpack_sample_coords(self, raw_coords);
        if op == Lod {
            if sampler_handles.len() > 1 {
                return Err("a level-of-detail query through a sampler that control flow picks");
            }
            let reg = access.data_reg("an image result")?;
            cs[spatial..].fill(fu);
            let [x, y, z, _] = cs;
            for (k, ch) in (0..2).filter(|ch| mask & (1 << ch) != 0).enumerate() {
                let clamped = self.s.m.bool(ch == 0);
                let level = self.s.op(
                    c,
                    "calculateLOD.f32",
                    Attr::ReadOnly,
                    self.s.t.f32,
                    81,
                    &[h, sh, x, y, z, clamped],
                );
                let bits = self.as_int(level);
                self.write(inst, Reg::V(reg + k as u8), bits, access.guard);
            }
            return Ok(None);
        }
        let offsets = if kind == 5 { 0 } else { spatial };
        let zero = self.s.m.i32(0);
        let mut os = [iu; 3];
        os[..offsets].fill(zero);
        if offset_word && offsets > 0 {
            // Packed texel offsets occupy 6-bit signed fields in bits [5:0], [13:8], [21:16].
            // Fold immediate offsets in DXIL's legal [-8, 7] range directly to constants;
            // fall back to dynamic sign-extension for runtime gather offsets.
            let packed_off = access.word(self, 0)?;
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
        let extra = |ctx: &mut Self| access.float(ctx, coord_base, coords);
        let clamp = if name.ends_with("_cl") {
            extra(self)?
        } else {
            fu
        };
        // Under a16, LOD bias occupies the lower 16 bits of the address register.
        let load_lod_bias = |ctx: &mut Self| -> Result<V, Why> {
            let raw_bias = access.word(ctx, usize::from(offset_word))?;
            if a16 {
                let mask16 = ctx.s.m.i32(0xFFFF);
                let low16 = ctx.s.m.bin(c, Bin::And, raw_bias, mask16);
                Ok(ctx.widen_half_at(ctx.cur, low16))
            } else {
                Ok(ctx.as_float(raw_bias))
            }
        };
        let mut args = Vec::with_capacity(16);
        args.extend([h, sh]);
        args.extend(cs);
        if op == Gather {
            args.extend(&os[..2]);
        } else {
            args.extend(os);
        }
        let (intrinsic, opcode) = match op {
            // Compute-stage implicit-derivative sampling synthesizes quad-local finite
            // differences (lane 1 - lane 0 for ddx, lane 2 - lane 0 for ddy) and scales
            // them by 2^bias when a LOD bias is present.
            Implicit | Bias if self.s.mesh.is_none() && self.s.threads.is_some() => {
                self.cross_lane(false)?;
                let bias_val = if op == Bias {
                    Some(load_lod_bias(self)?)
                } else {
                    None
                };
                let mut quad_raw = [[iu; 3]; 3];
                for (idx, &coord_word) in raw_coords.iter().enumerate() {
                    let ssa_val = access.word_id(coord_base + idx)?;
                    let [q0, q1, q2] = self.quad_lanes(ssa_val, coord_word);
                    quad_raw[0][idx] = q0;
                    quad_raw[1][idx] = q1;
                    quad_raw[2][idx] = q2;
                }
                let c0 = unpack_sample_coords(self, &quad_raw[0]);
                let c1 = unpack_sample_coords(self, &quad_raw[1]);
                let c2 = unpack_sample_coords(self, &quad_raw[2]);
                let bias_scale = bias_val.map(|b_val| self.unary(21, b_val));
                let deriv_axes = if kind == 5 { 3 } else { spatial };
                let mut grads_vec = [fu; 6];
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
                args.extend(grads_vec);
                args.push(clamp);
                DX_SAMPLE_GRAD
            }
            Implicit if self.s.pixel => {
                args.push(clamp);
                DX_SAMPLE
            }
            Implicit => {
                // Vertex and mesh stages have no screen-space derivatives.
                args.push(self.s.m.f32(0));
                DX_SAMPLE_LEVEL
            }
            Bias => {
                args.push(load_lod_bias(self)?);
                if self.s.pixel {
                    args.push(clamp);
                    DX_SAMPLE_BIAS
                } else {
                    DX_SAMPLE_LEVEL
                }
            }
            Grad if kind == 5 => {
                let level = self.cube_gradient_level(access, h, first, deriv_regs)?;
                args.push(level);
                DX_SAMPLE_LEVEL
            }
            Grad => {
                let mut gradients = [fu; 6];
                for axis in 0..spatial {
                    gradients[axis] = access.float(self, first, axis)?;
                    gradients[3 + axis] = access.float(self, first + deriv_regs, axis)?;
                }
                args.extend(gradients);
                args.push(clamp);
                DX_SAMPLE_GRAD
            }
            Compare | CompareZero => {
                let raw = access.word(self, first - 1)?;
                args.push(self.as_float(raw));
                if op == Compare {
                    args.push(clamp);
                    ("sampleCmp.f32", 64)
                } else {
                    ("sampleCmpLevelZero.f32", 65)
                }
            }
            Level => {
                args.push(if name == "image_sample_l" {
                    extra(self)?
                } else {
                    self.s.m.f32(0)
                });
                DX_SAMPLE_LEVEL
            }
            Gather => {
                if name == "image_gather4" {
                    return Err("a gather with implicit level");
                }
                if mask.count_ones() != 1 {
                    return Err("a gather of several channels");
                }
                if matches!(name, "image_gather4_l" | "image_gather4_l_o") && kind == 2 {
                    let lod = extra(self)?;
                    let texels = self.gather_level(access, h, cs, os, lod, iu);
                    return Ok(Some(Texels::Gather(texels)));
                }
                args.push(self.s.m.i32(mask.trailing_zeros()));
                DX_TEXTURE_GATHER
            }
            Lod => unreachable!(),
        };
        let results = sampler_handles
            .into_iter()
            .map(|sampler| {
                args[1] = sampler;
                self.s.op(
                    c,
                    intrinsic,
                    Attr::ReadOnly,
                    self.s.t.res_ret,
                    opcode,
                    &args,
                )
            })
            .collect();
        Ok(Some(Texels::Samples { results, selector }))
    }

    // Face gradients describe a unit square. Use the larger axis in
    // texels for an isotropic mip, including log2(0) = -inf at zero footprint.
    fn cube_gradient_level(
        &mut self,
        access: &ImageAccess,
        h: V,
        first: usize,
        stride: usize,
    ) -> Result<V, Why> {
        let c = access.block;
        let mut length = |base| {
            let mut sum = self.s.m.f32(0);
            for component in 0..2 {
                let value = access.float(self, base, component)?;
                let square = self.s.m.bin(c, Bin::Mul, value, value);
                sum = self.s.m.bin(c, Bin::Add, sum, square);
            }
            Ok::<_, Why>(self.unary(24, sum))
        };
        let dx = length(first)?;
        let dy = length(first + stride)?;
        let footprint = self.binary(35, dx, dy);
        let dims = self.dimensions(c, h, None);
        let width = self.s.m.extract(c, dims, 0);
        let scale = self.s.m.cast(c, Cast::UiToFp, width, self.s.t.f32);
        let texels = self.s.m.bin(c, Bin::Mul, footprint, scale);
        Ok(self.unary(23, texels))
    }

    /// DXIL gather cannot select a mip. Meshlet occlusion needs every offset
    /// in the same depth-pyramid level. Round to a whole level and clamp
    /// each neighbor independently before loading in hardware gather order.
    fn gather_level(
        &mut self,
        access: &ImageAccess,
        h: V,
        cs: [V; 4],
        os: [V; 3],
        lod: V,
        iu: V,
    ) -> [V; 4] {
        let c = access.block;
        let zero = self.s.m.f32(0);
        let nonnegative = self.binary(35, lod, zero);
        let rounded = self.unary(26, nonnegative);
        let mip = self.s.m.cast(c, Cast::FpToUi, rounded, self.s.t.i32);
        let dims = self.dimensions(c, h, Some(mip));
        let half = self.s.m.f32(0.5f32.to_bits());
        let one = self.s.m.f32(1.0f32.to_bits());
        let [[x0, x1], [y0, y1]] = [0usize, 1].map(|axis| {
            let size = self.s.m.extract(c, dims, axis as u32);
            let n = self.s.m.cast(c, Cast::UiToFp, size, self.s.t.f32);
            let last = self.s.m.bin(c, Bin::Sub, n, one);
            let pos = self.s.m.bin(c, Bin::Mul, cs[axis], n);
            let center = self.s.m.bin(c, Bin::Sub, pos, half);
            let cell = self.unary(27, center);
            let offset = self.s.m.cast(c, Cast::SiToFp, os[axis], self.s.t.f32);
            let start = self.s.m.bin(c, Bin::Add, cell, offset);
            let end = self.s.m.bin(c, Bin::Add, start, one);
            [start, end].map(|value| {
                let lower = self.binary(35, value, zero);
                let clamped = self.binary(36, lower, last);
                self.s.m.cast(c, Cast::FpToSi, clamped, self.s.t.i32)
            })
        });
        let ch = access.mask.trailing_zeros();
        [(x0, y1), (x1, y1), (x1, y0), (x0, y0)].map(|(x, y)| {
            let load = self.s.op(
                c,
                "textureLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                66,
                &[h, mip, x, y, iu, iu, iu, iu],
            );
            self.s.m.extract(c, load, ch)
        })
    }

    fn write_texels(
        &mut self,
        access: &ImageAccess,
        mask: u8,
        values: Texels,
        integer: bool,
        iu: V,
    ) -> Result<(), Why> {
        let reg = access.data_reg("an image result")?;
        let c = access.block;
        let mut channels = [iu; 4];
        let mut count = 0;
        for ch in (0..4u32).filter(|ch| mask & (1 << ch) != 0) {
            let x = match &values {
                Texels::Load(result) => self.s.m.extract(c, *result, ch),
                Texels::Gather(result) => result[ch as usize],
                Texels::Samples {
                    results: sample_results,
                    selector: sampler_choice,
                } => {
                    // Extract the channel from the sole result or multiplex across chosen samplers.
                    let (&tail_ret, head_rets) = sample_results
                        .split_last()
                        .ok_or("an image access without a result")?;
                    let mut selected = self.s.m.extract(c, tail_ret, ch);
                    if let Some(choice_idx) = *sampler_choice {
                        for (idx, &ret_val) in head_rets.iter().enumerate().rev() {
                            let alt_comp = self.s.m.extract(c, ret_val, ch);
                            let idx_const = self.s.m.i32(idx as u32);
                            let is_match = self.s.m.cmp(c, pred::EQ, choice_idx, idx_const);
                            selected = self.s.m.select(c, is_match, alt_comp, selected);
                        }
                    }
                    selected
                }
            };
            // Memory rounds D16 to nearest-even independently of MODE.
            channels[count] = if access.d16 {
                self.f16_bits(x, false)
            } else if integer {
                x
            } else {
                self.as_int(x)
            };
            count += 1;
        }
        let mut words = &mut channels[..count];
        if access.d16 {
            // Finish packing every pair before writing any VGPR.
            let shift = self.s.m.i32(16);
            for i in 0..count / 2 {
                let lo = words[2 * i];
                let hi = words[2 * i + 1];
                words[i] = self.pack_halves(c, lo, hi, shift);
            }
            if count % 2 == 1 {
                words[count / 2] = words[count - 1];
            }
            words = &mut words[..count.div_ceil(2)];
        }
        for (k, &word) in words.iter().enumerate() {
            self.write(access.inst, Reg::V(reg + k as u8), word, access.guard);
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
        let scale = self.s.m.f32(2.0f32.to_bits());
        let bias = self.s.m.f32(3.0f32.to_bits());
        let [u, v] = [s, t].map(|axis| {
            let twice = self.s.m.bin(c, Bin::Mul, axis, scale);
            self.s.m.bin(c, Bin::Sub, twice, bias)
        });
        let neg_zero = self.s.m.f32((-0.0f32).to_bits());
        let [nu, nv] = [u, v].map(|axis| self.s.m.bin(c, Bin::Sub, neg_zero, axis));
        let pos = self.s.m.f32(1.0f32.to_bits());
        let neg = self.s.m.f32((-1.0f32).to_bits());
        let index = self.s.m.cast(c, Cast::FpToUi, face, self.s.t.i32);
        let faces = [
            [pos, nv, nu],
            [neg, nv, u],
            [u, pos, v],
            [u, neg, nv],
            [u, nv, pos],
            [nu, nv, neg],
        ];
        // Select one axis at a time, defaulting to +X for unknown faces.
        [0, 1, 2].map(|axis| {
            (1..faces.len()).fold(faces[0][axis], |prev, id| {
                let key = self.s.m.i32(id as u32);
                let hit = self.s.m.cmp(c, pred::EQ, index, key);
                self.s.m.select(c, hit, faces[id][axis], prev)
            })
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

    /// Read index, immediate, vector and scalar terms in machine order.
    /// Keep the element separate until the descriptor establishes its stride.
    fn buffer_address(&mut self, inst: &Inst) -> Result<(Option<V>, V), Why> {
        let Fields::Buffer {
            addr,
            soffset,
            offset,
            idxen,
            offen,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let Operand::Vector { reg, .. } = *addr else {
            return Err("a buffer address");
        };
        let read = |ctx: &mut Self, at| {
            let id = inst.read(Reg::V(at)).ok_or("a buffer address")?;
            ctx.i32_of(id)
        };
        let index = idxen.then(|| read(self, reg)).transpose()?;
        let mut byte = self.s.m.i32(u32::from(*offset));
        if *offen {
            let delta = read(self, reg + u8::from(*idxen))?;
            byte = self.s.m.bin(self.cur, Bin::Add, byte, delta);
        }
        match soffset {
            Operand::Scalar { code: NULL, .. } | Operand::Const(128) => {}
            scalar => {
                let delta = self.operand(inst, scalar)?;
                byte = self.s.m.bin(self.cur, Bin::Add, byte, delta);
            }
        }
        Ok((index, byte))
    }

    /// The raw view is dword aligned. A halfword starting in byte three
    /// also owns byte zero of the next dword.
    fn subword_buffer(
        &mut self,
        inst: &Inst,
        address: SubwordAccess,
        guard: Option<V>,
        store: bool,
    ) -> Result<(), Why> {
        let SubwordAccess {
            block: c,
            handle,
            byte,
            undef,
            bits,
            signed,
        } = address;
        let Fields::Buffer { data, .. } = &inst.fields else {
            unreachable!()
        };
        let three = self.s.m.i32(3);
        let lane = self.s.m.bin(c, Bin::And, byte, three);
        let base = self.s.m.bin(c, Bin::Sub, byte, lane);
        let shift = self.s.m.bin(c, Bin::Shl, lane, three);
        let four = self.s.m.i32(4);
        let next = self.s.m.bin(c, Bin::Add, base, four);
        let mask = self.s.m.i32((1u32 << bits) - 1);
        let zero = self.s.m.i32(0);
        let eight = self.s.m.i32(8);
        let crossing = self.s.m.cmp(c, pred::EQ, lane, three);
        if store {
            let source = data.as_ref().ok_or("buffer store data")?;
            let word = self.vgprs(inst, source, 1)?[0];
            let field = self.s.m.bin(c, Bin::And, word, mask);
            let full = self.s.m.i32(u32::MAX);
            let occupied = self.s.m.bin(c, Bin::Shl, mask, shift);
            let preserve = self.s.m.bin(c, Bin::Xor, occupied, full);
            let insert = self.s.m.bin(c, Bin::Shl, field, shift);
            let upper_mask = self.s.m.i32(!0xff);
            let upper = self.s.m.bin(c, Bin::LShr, field, eight);
            let and = self.s.m.i32(1);
            let or = self.s.m.i32(2);
            // Other lanes can update adjacent fields. Never store a whole
            // read-modified word over those concurrent writes.
            let update = |ctx: &mut Self, at, keep, value| {
                for (op, operand) in [(and, keep), (or, value)] {
                    let args = [handle, op, at, undef, undef, operand];
                    ctx.s.op(
                        ctx.cur,
                        "atomicBinOp.i32",
                        Attr::NoUnwind,
                        ctx.s.t.i32,
                        78,
                        &args,
                    );
                }
            };
            let active = self.begin_guarded(guard);
            update(self, base, preserve, insert);
            if bits == 16 {
                let spill = self.begin_guarded(Some(crossing));
                update(self, next, upper_mask, upper);
                self.end_guarded(spill, &[]);
            }
            self.end_guarded(active, &[]);
        } else {
            let red = self.s.m.i8(1);
            let align = self.s.m.i32(4);
            let fetch = |ctx: &mut Self, at| {
                let args = [handle, at, undef, red, align];
                let sample = ctx.s.op(
                    c,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    ctx.s.t.res_ret,
                    139,
                    &args,
                );
                let first = ctx.s.m.extract(c, sample, 0);
                ctx.as_int(first)
            };
            let word = fetch(self, base);
            let low = self.s.m.bin(c, Bin::LShr, word, shift);
            let merged = if bits == 16 {
                let tail = fetch(self, next);
                let high = self.s.m.bin(c, Bin::Shl, tail, eight);
                let spill = self.s.m.select(c, crossing, high, zero);
                self.s.m.bin(c, Bin::Or, low, spill)
            } else {
                low
            };
            let field = self.s.m.bin(c, Bin::And, merged, mask);
            let result = if signed {
                let amount = self.s.m.i32(32 - bits);
                let sign = self.s.m.bin(c, Bin::Shl, field, amount);
                self.s.m.bin(c, Bin::AShr, sign, amount)
            } else {
                field
            };
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err("a buffer result");
            };
            self.write(inst, Reg::V(reg), result, guard);
        }
        Ok(())
    }

    /// D16 stores unpack in channel order. Half views keep the original bits,
    /// while dynamic integer views choose sign extension at runtime.
    fn unpack_store_channels(
        &mut self,
        block: usize,
        words: &[V],
        count: u32,
        half_bits: bool,
        heap_flags: Option<(V, V)>,
    ) -> Vec<V> {
        (0..count)
            .map(|channel| {
                let word = words[(channel / 2) as usize];
                let lane = self.store_half_word(block, word, channel & 1 != 0);
                if half_bits {
                    return self.mask_at(block, lane, 0xffff);
                }
                let widened = self.widen_half_at(block, lane);
                let bits = self.as_int(widened);
                let Some((integer, signed)) = heap_flags else {
                    return bits;
                };
                let shift = self.s.m.i32(16);
                let unsigned = self.mask_at(block, lane, 0xffff);
                let upper = self.s.m.bin(block, Bin::Shl, lane, shift);
                let extended = self.s.m.bin(block, Bin::AShr, upper, shift);
                let as_integer = self.s.m.select(block, signed, extended, unsigned);
                self.s.m.select(block, integer, as_integer, bits)
            })
            .collect()
    }

    fn buffer(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Buffer {
            data,
            offset,
            offen,
            format,
            lds,
            tfe,
            cache,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        match name {
            "buffer_gl0_inv" | "buffer_gl1_inv" => return Ok(()),
            _ if *lds || *tfe => return Err("a buffer access to LDS or with tfe"),
            _ if format.is_some() && !name.starts_with("tbuffer_load_format_") => return Err(name),
            _ => {}
        }
        let site = (b, i);
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let (shape, store) = BufferShape::decode(name)?;
        let BufferShape {
            count,
            typed,
            d16,
            atomic,
            narrow,
        } = shape;
        let destination = || vector_register(*data, "a buffer result");
        let (mut index, mut off) = self.buffer_address(inst)?;
        let src = self.resource_at(site, "an untracked buffer")?;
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
        let fixed = (base != 0).then(|| self.s.m.i32(base));
        for delta in [fixed, extra].into_iter().flatten() {
            off = self.s.m.bin(c, Bin::Add, off, delta);
        }
        // Always query the heap to record shader usage. Known structured
        // strides become byte addresses for the raw views required on NVIDIA.
        let dyn_heap_stride = self.slot_stride(src)?;
        if !typed && let Some(element) = index {
            let stride = match used {
                None => dyn_heap_stride,
                Some(entry) if entry.kind == ResourceType::Cbv => Some(self.s.m.i32(16)),
                Some(entry) if entry.stride >= 4 && entry.stride.is_multiple_of(4) => {
                    Some(self.s.m.i32(entry.stride))
                }
                _ => None,
            };
            if let Some(scale) = stride {
                let position = self.s.m.bin(c, Bin::Mul, element, scale);
                off = self.s.m.bin(c, Bin::Add, position, off);
                index = None;
            }
        }
        if !typed && used.is_some_and(|entry| entry.kind == ResourceType::Cbv) {
            // Vector CBV indices address 16-byte rows.
            let byte = off;
            let reg = destination()?;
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
            if let Some((_, slice_base)) = table_slice
                && count > 1
                && host_float_bits() != 0
            {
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
        let uav = match used {
            Some(entry) if entry.kind == ResourceType::Uav => true,
            _ => store || atomic.is_some(),
        };
        let u = if uav { 0x1000 } else { 0 };
        let iu = self.s.m.undef(self.s.t.i32);
        // A unit stride makes the element index another byte displacement.
        if !typed
            && used.is_some_and(|entry| entry.stride == 1)
            && let Some(element) = index.take()
        {
            off = self.s.m.bin(c, Bin::Add, element, off);
        }
        // Apply leading host view byte bias (`SLOT_SHIFTS`) on all untyped/tbuffer raw-handle accesses.
        if (!typed || format.is_some())
            && index.is_none()
            && let Some(bias_bytes) = self.raw_view_bias(src)?
        {
            off = self.shifted(off, bias_bytes);
        }
        match (narrow, atomic) {
            (Some((bits, signed)), _) => {
                if index.is_some() {
                    return Err("a byte or 16-bit buffer access by index");
                }
                let handle = self.handle(site, src, false, (11 | u, 0))?;
                let address = SubwordAccess {
                    block: c,
                    handle,
                    byte: off,
                    undef: iu,
                    bits,
                    signed,
                };
                return self.subword_buffer(inst, address, guard, store);
            }
            (None, Some(op)) => {
                let source = data.as_ref().ok_or("buffer atomic data")?;
                let vals = self.vgprs(inst, source, 1 + u8::from(op == u32::MAX))?;
                if index.is_some() {
                    return Err("a structured buffer of unknown stride");
                }
                let h = self.handle(site, src, false, (11 | u, 0))?;
                let coords = [off, iu, iu];
                let reg = vector_register(*data, "buffer atomic data")?;
                let destination = cache.glc.then_some(Reg::V(reg));
                let old = match destination.and_then(|dst| inst.read(dst)) {
                    Some(prior) => self.i32_of(prior)?,
                    None => self.s.m.i32(0),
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
                // The bypass phi is part of the emitted control flow even without GLC.
                // With no guard there is no merge to emit.
                let result = match at {
                    Some(_) => self.end_guarded(at, &[(r, old)])[0],
                    None => r,
                };
                if let Some(dst) = destination {
                    self.write(inst, dst, result, None);
                }
                return Ok(());
            }
            (None, None) => {}
        }
        let register_count = if d16 { count.div_ceil(2) } else { count };
        let half_flags = |lower: &mut Self| {
            if typed && !use_half_bits {
                lower.heap_view_integer_flags(src)
            } else {
                Ok(None)
            }
        };
        let integer = is_scalar_u32_uav || use_half_bits;
        let component = match (is_scalar_u32_uav, use_half_bits) {
            (true, _) => ELEMENTS_U32X1,
            (false, true) => ELEMENTS_U32X4,
            (false, false) => ELEMENTS_F32X4,
        };
        let r = match (store, *format, typed) {
            (true, _, _) => {
                let source = data.as_ref().ok_or("buffer store data")?;
                let words = self.vgprs(inst, source, register_count as u8)?;
                let vals = match d16 {
                    false => words,
                    true => {
                        let flags = half_flags(self)?;
                        self.unpack_store_channels(c, &words, count, use_half_bits, flags)
                    }
                };
                let mut args = Vec::with_capacity(9);
                let anim_cache_slot = if self.radv_anim_cache && typed && d16 && use_half_bits {
                    self.table_place(src)
                        .filter(|&slot| slot == (0, 0) || slot == (0, 24))
                } else {
                    None
                };
                let anim_cache_vals = anim_cache_slot.map(|_| vals.clone());
                let mut anim_cache_elem: Option<V> = None;
                let (opcode, intrinsic) = if typed {
                    shape.check_typed_address(store, *offen, *offset, matches!(off, V::Inst(_)))?;
                    let element = index.unwrap_or_else(|| self.s.m.i32(0));
                    anim_cache_elem = Some(element);
                    // Even scalar integer UAVs require all four channels in the mask.
                    if !is_scalar_u32_uav && let Some(key) = half_slot {
                        self.count_half_access(key);
                    }
                    let view = self.handle(site, src, false, (10 | u, component))?;
                    args.extend([view, element, iu]);
                    if integer {
                        args.extend(vals);
                        DX_BUFFER_STORE_I32
                    } else {
                        args.extend(vals.into_iter().map(|bits| self.as_float(bits)));
                        (69, "bufferStore.f32")
                    }
                } else {
                    if index.is_some() {
                        return Err("a structured buffer of unknown stride");
                    }
                    let view = self.handle(site, src, false, (11 | u, 0))?;
                    args.extend([view, off, iu]);
                    args.extend(vals);
                    args.resize(7, iu);
                    (140, "rawBufferStore.i32")
                };
                args.push(self.s.m.i8((1u8 << count) - 1));
                if !typed {
                    args.push(self.s.m.i32(4));
                }
                let active = self.begin_guarded(guard);
                self.s.op(
                    self.cur,
                    intrinsic,
                    Attr::NoUnwind,
                    self.s.t.void,
                    opcode,
                    &args,
                );
                // Write-through mirror into the 4,096-dword `groupshared` intermediate cache
                // for `0aa7934094794dbf` (RADV/AMD facial animation-graph coherency fix).
                if let (Some(slot), Some(cvals), Some(elem), Some(base_u5), Some(lds_base)) = (
                    anim_cache_slot,
                    anim_cache_vals,
                    anim_cache_elem,
                    self.anim_cache_base,
                    self.anim_cache_lds_base,
                ) {
                    if slot == (0, 0) && cvals.len() >= 4 {
                        let cur = self.cur;
                        let sh2 = self.s.m.i32(2);
                        let elem_u5 = self.s.m.bin(cur, Bin::Shl, elem, sh2);
                        let local_base = self.s.m.bin(cur, Bin::Sub, elem_u5, base_u5);
                        let limit = self.s.m.i32(4093);
                        let in_cache = self.s.m.cmp(cur, pred::IULT, local_base, limit);
                        let cache_blk = self.begin_guarded(Some(in_cache));
                        let lds_arr = self.s.lds();
                        for (ch, &val) in cvals.iter().take(4).enumerate() {
                            let lds_idx = if ch == 0 && lds_base == 0 {
                                local_base
                            } else {
                                let off_c = self.s.m.i32(lds_base + ch as u32);
                                self.s.m.bin(self.cur, Bin::Add, local_base, off_c)
                            };
                            let ptr = self.s.m.element(self.cur, lds_arr, lds_idx);
                            self.s.m.store(self.cur, ptr, val);
                        }
                        self.end_guarded(cache_blk, &[]);
                    } else if slot == (0, 24) && !cvals.is_empty() {
                        let cur = self.cur;
                        let local = self.s.m.bin(cur, Bin::Sub, elem, base_u5);
                        let limit = self.s.m.i32(4096);
                        let in_cache = self.s.m.cmp(cur, pred::IULT, local, limit);
                        let cache_blk = self.begin_guarded(Some(in_cache));
                        let lds_arr = self.s.lds();
                        let lds_idx = if lds_base == 0 {
                            local
                        } else {
                            let off_c = self.s.m.i32(lds_base);
                            self.s.m.bin(self.cur, Bin::Add, local, off_c)
                        };
                        let ptr = self.s.m.element(self.cur, lds_arr, lds_idx);
                        self.s.m.store(self.cur, ptr, cvals[0]);
                        self.end_guarded(cache_blk, &[]);
                    }
                }
                self.end_guarded(active, &[]);
                return Ok(());
            }
            (false, Some(_), _) if index.is_some() => return Err("a typed-format load by index"),
            (false, Some(f), _) => {
                let raw = self.handle(site, src, false, (11 | u, 0))?;
                let reg = destination()?;
                let words = self.format_load(raw, off, f, count)?;
                for (slot, word) in words.into_iter().enumerate() {
                    self.write(inst, Reg::V(reg + slot as u8), word, guard);
                }
                return Ok(());
            }
            (false, None, true) => {
                shape.check_typed_address(store, *offen, *offset, matches!(off, V::Inst(_)))?;
                if uav {
                    self.s.flags |= flags::TYPED_UAV_LOADS;
                }
                let element = index.unwrap_or_else(|| self.s.m.i32(0));
                if let Some(key) = half_slot {
                    self.count_half_access(key);
                }
                let view = self.handle(site, src, false, (10 | u, component))?;
                let (intrinsic, result) = if integer {
                    let ty = self
                        .s
                        .m
                        .named_struct("dx.types.ResRet.i32", vec![self.s.t.i32; 5]);
                    ("bufferLoad.i32", ty)
                } else {
                    ("bufferLoad.f32", self.s.t.res_ret)
                };
                // RADV/AMD `0aa7934094794dbf` intermediate cache read: hit the 4,096-dword
                // `groupshared` array for `local < 4096`, falling back to typed UAV load otherwise.
                if self.radv_anim_cache
                    && count == 1
                    && d16
                    && use_half_bits
                    && integer
                    && self.table_place(src) == Some((0, 24))
                    && let (Some(base_u5), Some(lds_base)) =
                        (self.anim_cache_base, self.anim_cache_lds_base)
                {
                    let cur = self.cur;
                    let local = self.s.m.bin(cur, Bin::Sub, element, base_u5);
                    let limit = self.s.m.i32(4096);
                    let in_cache = self.s.m.cmp(cur, pred::IULT, local, limit);
                    let hit_blk = self.s.m.new_block();
                    let miss_blk = self.s.m.new_block();
                    let merge_blk = self.s.m.new_block();
                    self.s
                        .m
                        .terminate(cur, Term::CondBr(in_cache, hit_blk, miss_blk));

                    self.cur = hit_blk;
                    let lds_arr = self.s.lds();
                    let lds_idx = if lds_base == 0 {
                        local
                    } else {
                        let off_c = self.s.m.i32(lds_base);
                        self.s.m.bin(hit_blk, Bin::Add, local, off_c)
                    };
                    let ptr = self.s.m.element(hit_blk, lds_arr, lds_idx);
                    let lds_val = self.s.m.load(hit_blk, ptr);
                    self.s.m.terminate(hit_blk, Term::Br(merge_blk));

                    self.cur = miss_blk;
                    let uav_ret = self.s.op(
                        miss_blk,
                        intrinsic,
                        Attr::ReadOnly,
                        result,
                        68,
                        &[view, element, iu],
                    );
                    let uav_val = self.s.m.extract(miss_blk, uav_ret, 0);
                    self.s.m.terminate(miss_blk, Term::Br(merge_blk));

                    self.cur = merge_blk;
                    let merged = self.s.m.phi(merge_blk, self.s.t.i32);
                    self.s
                        .m
                        .set_phi(merged, vec![(lds_val, hit_blk), (uav_val, miss_blk)]);
                    let mask16 = self.s.m.i32(0xFFFF);
                    let half_bits = self.s.m.bin(merge_blk, Bin::And, merged, mask16);
                    let reg = destination()?;
                    self.write(inst, Reg::V(reg), half_bits, guard);
                    return Ok(());
                }
                self.s.op(
                    c,
                    intrinsic,
                    Attr::ReadOnly,
                    result,
                    68,
                    &[view, element, iu],
                )
            }
            (false, None, false) => {
                let channels = (1u8 << count) - 1;
                let args = self.raw_load_args(iu, channels);
                if index.is_some() {
                    return Err("a structured buffer of unknown stride");
                }
                let view = self.handle(site, src, false, (11 | u, 0))?;
                self.raw_load_at(c, view, off, args)
            }
        };
        let reg = destination()?;
        if !d16 {
            for channel in 0..count {
                let component = self.s.m.extract(c, r, channel);
                let bits = if integer {
                    component
                } else {
                    self.as_int(component)
                };
                self.write(inst, Reg::V(reg + channel as u8), bits, guard);
            }
            return Ok(());
        }

        // Pack high first, leaving an odd final channel zero-extended.
        let heap_int_flags = half_flags(self)?;
        let sh16 = self.s.m.i32(16);
        for reg_idx in 0..register_count {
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
        Ok(())
    }

    /// Resolve the entire export before emitting a store. This also checks
    /// the console packing against the output signature before consuming SSA values.
    fn export_stores(&self, e: &Export, outputs: &[SigElement]) -> Result<Vec<ExportStore>, Why> {
        let row = match e.target {
            Target::Param {
                usage: Usage::Other(0),
                ..
            }
            | Target::PrimitiveParam {
                usage: Usage::Other(0),
                ..
            } if self.s.mesh.is_some() => self.unnamed_row(),
            Target::Param { row, .. } | Target::PrimitiveParam { row, .. } => Some(row),
            _ => None,
        };
        let lookup = |r: u8, channel: u8| {
            outputs.iter().enumerate().find_map(|(id, out)| {
                if out.row != Some(u32::from(r))
                    || channel < out.col
                    || channel >= out.col + out.cols
                {
                    return None;
                }
                Some((id, channel - out.col))
            })
        };
        let enabled = e
            .values
            .iter()
            .enumerate()
            .filter_map(|(k, &v)| v.map(|v| (k as u8, v)));
        let mut stores = Vec::new();
        if matches!(e.target, Target::Param { .. })
            && let Some(r) = row
            && let Some(&(packed, _)) = self.half_outputs.get(&r)
        {
            let packs: Vec<_> = self
                .half_outputs
                .iter()
                .filter_map(|(&row, &(pair, other))| pair.then_some((row, other)))
                .collect();
            for (ch, value) in enabled {
                for high in [false, true] {
                    let location = if packed {
                        packed_half(outputs, &packs, r, 2 * ch + u8::from(high))
                    } else {
                        (!high).then_some((r, ch))
                    };
                    if let Some((id, col)) = location.and_then(|(row, ch)| lookup(row, ch)) {
                        stores.push(ExportStore {
                            id,
                            col,
                            value,
                            half: Some(high),
                        });
                    }
                }
            }
            return Ok(stores);
        }

        // POS1/POS2 flatten clip then cull semantics across register boundaries.
        // Padding beyond the declared distances is disabled by the clipper.
        let mut distances = Vec::new();
        if matches!(e.target, Target::Position(1 | 2)) && e.values.iter().any(Option::is_some) {
            for (id, element) in outputs.iter().enumerate() {
                match element.kind {
                    4 | 5 => return Err("render-target or viewport index exports"),
                    6 | 7 => distances.push(id),
                    _ => {}
                }
            }
            distances.sort_by_key(|&id| (outputs[id].kind, outputs[id].index));
        }
        let by_kind = |kind| outputs.iter().position(|out| out.kind == kind);
        for (ch, value) in enabled {
            let dest = match e.target {
                Target::Null | Target::Unread => None,
                Target::Primitive => return Err("a primitive export"),
                Target::Param { .. } | Target::PrimitiveParam { .. } => {
                    row.and_then(|r| lookup(r, ch))
                }
                Target::Color(n) => outputs
                    .iter()
                    .position(|out| out.kind == 16 && out.row == Some(u32::from(n)))
                    .map(|id| (id, ch)),
                Target::Depth => {
                    let id = match ch {
                        0 => [17, 18, 19].into_iter().find_map(by_kind),
                        1 => by_kind(20),
                        2 => by_kind(14),
                        _ => None,
                    };
                    id.map(|id| (id, 0))
                }
                Target::Position(0) => by_kind(3).map(|id| (id, ch)),
                Target::Position(n @ 1..=2) => distances
                    .iter()
                    .flat_map(|&id| (0..outputs[id].cols).map(move |col| (id, col)))
                    .nth(usize::from((n - 1) * 4 + ch)),
                Target::Position(_) => return Err("clip, cull or point-size exports"),
            };
            if let Some((id, col)) = dest {
                if outputs[id].half {
                    return Err("a 16-bit output the stage data does not mark");
                }
                stores.push(ExportStore {
                    id,
                    col,
                    value,
                    half: None,
                });
            }
        }
        Ok(stores)
    }

    /// Dynamic mesh limits always guard the write. Static counts need a
    /// comparison only when the group can launch excess lanes.
    fn mesh_output_guard(&mut self, lane: V, guard: Option<V>, target: Target) -> Option<V> {
        let primitive = matches!(target, Target::Primitive | Target::PrimitiveParam { .. });
        let bound = match (self.dyn_mesh_counts, self.s.mesh) {
            (Some((vertices, primitives)), _) => {
                if primitive {
                    primitives
                } else {
                    vertices
                }
            }
            (None, Some(mesh)) => {
                let limit = if primitive {
                    mesh.max_primitives
                } else {
                    mesh.max_vertices
                };
                if (limit == 0 && target != Target::Primitive)
                    || self.s.threads.map_or(u32::MAX, |t| t[0]) <= limit
                {
                    return guard;
                }
                self.s.m.i32(limit)
            }
            (None, None) => return guard,
        };
        let in_bounds = self.s.m.cmp(self.cur, pred::IULT, lane, bound);
        Some(guard.map_or(in_bounds, |g| {
            self.s.m.bin(self.cur, Bin::And, g, in_bounds)
        }))
    }

    fn discard_lane(&mut self, block: usize, killed: V) {
        self.s.op(
            block,
            "discard",
            Attr::NoUnwind,
            self.s.t.void,
            82,
            &[killed],
        );
    }

    fn export(&mut self, b: usize, i: usize) -> Result<(), Why> {
        let site = (b, i);
        let e = match self.exports.get(&site) {
            None => return Err("an export I/O raising did not see"),
            Some(e) if e.compressed => return Err("a compressed export"),
            Some(&e) => e,
        };
        let guard = self.guard(b, i)?;
        let mesh = match (self.s.mesh, guard) {
            (Some(_), _) => true,
            (None, None) => false,
            (None, Some(active)) => {
                // A non-final pixel export may discard only under the same EXEC
                // mask as a later done export in this block.
                let shares_done = || {
                    let guards = &self.x.st.guards[b];
                    (i + 1..self.x.p.blocks[b].insts.len()).any(|later| {
                        self.exports.get(&(b, later)).is_some_and(|out| out.done)
                            && guards[later] == guards[i]
                    })
                };
                if !(self.s.pixel && (e.done || shares_done())) {
                    return Err("a conditional export");
                }
                let c = self.cur;
                let one = self.s.m.bool(true);
                let killed = self.s.m.bin(c, Bin::Xor, active, one);
                self.discard_lane(c, killed);
                false
            }
        };
        let (primitive, outputs) = match e.target {
            Target::Primitive if mesh => return self.emit_indices(site, e, guard),
            Target::PrimitiveParam { .. } => (true, &self.s.prims),
            _ => (false, &self.s.outputs),
        };
        let stores = self.export_stores(e, outputs)?;
        let (at, integer, float, opcode) = if mesh {
            let lane = self.mesh_thread();
            let active = self.mesh_output_guard(lane, guard, e.target);
            let at = self.begin_guarded(active);
            if primitive {
                (
                    at,
                    "storePrimitiveOutput.i32",
                    "storePrimitiveOutput.f32",
                    172,
                )
            } else {
                (at, "storeVertexOutput.i32", "storeVertexOutput.f32", 171)
            }
        } else {
            (None, "storeOutput.i32", "storeOutput.f32", 5)
        };
        for ExportStore {
            id,
            col,
            value,
            half,
        } in stores
        {
            let bits = self.i32_of(value)?;
            let bits = if let Some(high) = half {
                let extracted = self.store_half_word(self.cur, bits, high);
                let widened = self.widen_half_at(self.cur, extracted);
                self.as_int(widened)
            } else {
                bits
            };
            let out = if primitive {
                &mut self.s.prims[id]
            } else {
                &mut self.s.outputs[id]
            };
            out.usage |= 1 << col;
            let (name, x) = if out.comp == 9 {
                // A widened half has its own conversion. Only whole dwords
                // may reuse a previously recorded floating-point value.
                let known = half
                    .is_none()
                    .then(|| self.floats.get(&value).copied())
                    .flatten();
                (float, known.unwrap_or_else(|| self.as_float(bits)))
            } else {
                (integer, bits)
            };
            let element = self.s.m.i32(id as u32);
            let row = self.s.m.i32(0);
            let column = self.s.m.i8(col);
            let mut args = [element, row, column, x, x];
            if mesh {
                args[4] = self.mesh_thread();
            }
            let count = if mesh { 5 } else { 4 };
            self.s.op(
                self.cur,
                name,
                Attr::NoUnwind,
                self.s.t.void,
                opcode,
                &args[..count],
            );
        }
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// Mesh: `exp prim` as the lane's primitive. Bit 31 culls it (all
    /// indices 0: no area).
    fn emit_indices(&mut self, site: Site, e: &Export, guard: Option<V>) -> Result<(), Why> {
        let Some(indices) = e.values[0] else {
            return Err("a primitive export without its indices");
        };
        let flat = self.mesh_thread();
        let dyn_counts = self.dyn_mesh_counts;
        let check_mode = dyn_counts.map(|_| {
            self.dyn_mesh
                .as_ref()
                .and_then(|plan| plan.prim_checks.get(&site).copied())
                .unwrap_or(mesh_dynamic::PrimCheckMode::CheckDynamic)
        });
        let guard = self.mesh_output_guard(flat, guard, Target::Primitive);
        // A proven cull needs no register read. Otherwise resolve the packed
        // indices in the predecessor, before entering the lane guard.
        let packed = match check_mode {
            Some(mesh_dynamic::PrimCheckMode::AlwaysCulled) => None,
            _ => Some(self.i32_of(indices)?),
        };
        let at = self.begin_guarded(guard);
        let z = self.s.m.i32(0);
        let [a, b, d] = match packed {
            None => [z; 3],
            Some(x) => self.mesh_triangle_indices(x, z, check_mode),
        };
        self.s.op(
            self.cur,
            "emitIndices",
            Attr::NoUnwind,
            self.s.t.void,
            169,
            &[flat, a, b, d],
        );
        self.end_guarded(at, &[]);
        Ok(())
    }

    fn mesh_triangle_indices(
        &mut self,
        x: V,
        z: V,
        check_mode: Option<mesh_dynamic::PrimCheckMode>,
    ) -> [V; 3] {
        let c = self.cur;
        let dyn_counts = self.dyn_mesh_counts;
        // Test the sign bit before materializing any vertex limit.
        let explicit_cull = self.s.m.cmp(c, pred::SLT, x, z);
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
        // Decode all three corners before selecting. One invalid vertex
        // collapses the entire triangle to a degenerate primitive.
        let mut math = BlockMath {
            s: &mut self.s,
            block: c,
        };
        let mut culled = explicit_cull;
        let corners = [0, 10, 20].map(|offset| {
            let shift = math.k(offset);
            let mask = math.k(u64::from(super::mesh_corner_bits()));
            let field = math.op(Bin::LShr, x, shift);
            let vertex = math.op(Bin::And, field, mask);
            if let Some(count) = written_v {
                let invalid = math.test(pred::IUGE, vertex, count);
                culled = math.op(Bin::Or, culled, invalid);
            }
            vertex
        });
        corners.map(|v| math.pick(culled, z, v))
    }

    /// Recover the zeroed mesh parameter entry only for one distinct unused row.
    fn unnamed_row(&self) -> Option<u8> {
        let declared = match &self.x.native.io {
            StageIo::Ms(ms) => &ms.outputs,
            _ => return None,
        };
        let mut candidate = None;
        for row in self.s.outputs.iter().filter_map(|out| match out.kind {
            0 => out.row,
            _ => None,
        }) {
            if candidate == Some(row)
                || declared.iter().any(|entry| {
                    entry.param & 0x80 == 0
                        && entry.usage != Usage::Other(0)
                        && u32::from(entry.row) == row
                })
            {
                continue;
            }
            if candidate.replace(row).is_some() {
                return None;
            }
        }
        u8::try_from(candidate?).ok()
    }

    fn counted_latch(&self, from: usize, to: usize) -> bool {
        self.rpo[to] <= self.rpo[from] && self.counters.contains_key(&to)
    }

    /// Swap successors for a negated atom. A wave-wide branch keeps its
    /// original orientation even when the underlying atom is negated.
    fn branch_condition(
        &mut self,
        b: usize,
        when: Bool,
        taken: usize,
        not_taken: usize,
    ) -> Result<(V, usize, usize), Why> {
        if self.x.st.wide.contains(&b) {
            return Ok((self.wave_wide(b, when)?, taken, not_taken));
        }
        if let Some((atom, Bool::TRUE, Bool::FALSE)) = self.x.st.bools.node(when) {
            return Ok((self.atom(atom, self.cur)?, not_taken, taken));
        }
        Ok((self.boolean(when, self.cur)?, taken, not_taken))
    }

    fn exit(&mut self, b: usize) -> Result<(), Stop> {
        let block = &self.x.p.blocks[b];
        let offset = block
            .insts
            .last()
            .map_or(block.offset, |last| last.machine.offset);
        let failure = |reason| unsupported(offset, reason);
        let term = match self.x.st.exits[b] {
            LaneExit::Jump(to) => {
                let dest = self.block[to].expect("reachable");
                if self.counted_latch(b, to) {
                    let proceed = self.count_iteration(to, pred::IULT);
                    Term::CondBr(proceed, dest, self.abort_block())
                } else {
                    self.enter_loop(b, to, self.cur);
                    Term::Br(dest)
                }
            }
            LaneExit::Branch {
                when,
                taken,
                not_taken,
            } => {
                let (cond, taken, not_taken) = self
                    .branch_condition(b, when, taken, not_taken)
                    .map_err(failure)?;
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
                // A negated compare at a loop exit can hang the AMD driver.
                // Test the cap in the polarity of the back edge itself.
                let latch = [taken, not_taken].map(|to| self.counted_latch(b, to));
                let branch = match latch {
                    [true, _] => {
                        let proceed = self.count_iteration(taken, pred::IULT);
                        self.s.m.bin(self.cur, Bin::And, cond, proceed)
                    }
                    [false, true] => {
                        let capped = self.count_iteration(not_taken, pred::IUGE);
                        self.s.m.bin(self.cur, Bin::Or, cond, capped)
                    }
                    _ => cond,
                };
                let [yes, no] = [taken, not_taken].map(|to| self.edge(b, to));
                for ((to, via), back) in [(taken, yes), (not_taken, no)].into_iter().zip(latch) {
                    if back {
                        continue;
                    }
                    let predecessor = if self.block[to] == Some(via) {
                        self.cur
                    } else {
                        via
                    };
                    self.enter_loop(b, to, predecessor);
                }
                Term::CondBr(branch, yes, no)
            }
            LaneExit::End => {
                if self.s.pixel && !(self.exported[b] || self.has_done_export(b)) {
                    let killed = self.s.m.bool(true);
                    self.discard_lane(self.cur, killed);
                }
                Term::Ret
            }
            LaneExit::Indirect => return Err(failure("an indirect jump")),
        };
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

    /// The counter phi receives zero from each preheader.
    fn enter_loop(&mut self, _from: usize, to: usize, via: usize) {
        let Some((_, edges)) = self.counters.get_mut(&to) else {
            return;
        };
        edges.push((self.s.m.i32(0), via));
    }

    fn count_iteration(&mut self, to: usize, p: u8) -> V {
        let current = self.counters[&to].0;
        let increment = self.s.m.i32(1);
        let next = self.s.m.bin(self.cur, Bin::Add, current, increment);
        // Only reached when `PEGASUS_SHADER_LOOP_LIMIT` sets an explicit positive cap.
        let cap = super::loop_limit();
        debug_assert!(cap > 0);
        let limit = self.s.m.i32(cap);
        let over = self.s.m.cmp(self.cur, p, next, limit);
        let at_cap = if p == pred::IUGE { Some(over) } else { None };
        self.report_capped_loop(to, next, limit, at_cap);
        // Loop reporting can split the latch. Record the final predecessor.
        let (_, edges) = self.counters.get_mut(&to).expect("header");
        edges.push((next, self.cur));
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

    /// Share the terminal block for every unconditional capped latch.
    fn abort_block(&mut self) -> usize {
        *self.abort.get_or_insert_with(|| {
            let block = self.s.m.new_block();
            if self.s.pixel {
                let killed = self.s.m.bool(true);
                self.s.op(
                    block,
                    "discard",
                    Attr::NoUnwind,
                    self.s.t.void,
                    82,
                    &[killed],
                );
            }
            self.s.m.terminate(block, Term::Ret);
            block
        })
    }

    /// Split only forward edges into joins with multiple live predecessors.
    /// A back edge must retain the latch as its phi predecessor.
    fn edge(&mut self, from: usize, to: usize) -> usize {
        let destination = self.block[to].expect("reachable");
        let split = self.rpo[from] < self.rpo[to]
            && self.x.p.blocks[to]
                .preds
                .iter()
                .filter_map(|&pred| self.block[pred])
                .nth(1)
                .is_some();
        if !split {
            return destination;
        }
        let bridge = self.s.m.new_block();
        self.s.m.terminate(bridge, Term::Br(destination));
        self.edges.insert((from, to), bridge);
        bridge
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
        let mut reachable = LiveEdgeSet::default();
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
        while self.deferred_phis_pending() {
            self.drain_deferred_phis(&mut ledger)?;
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
                if is_exec_phi
                    && let Some(site_idx) = self.inner[pred_blk]
                    && !self.left[site_idx].region[blk_idx]
                    && let Some(g_info) = self
                        .gone(pred_blk)
                        .map_err(|msg| unsupported(blk_off, msg))?
                {
                    bit_val = self.s.m.bin(emit_blk, Bin::And, bit_val, g_info.lane_kept);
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
                    if !self.vals.contains_key(&arg_id)
                        && let Some(&(param_idx, dw_idx)) = self.params.get(&arg_id)
                    {
                        let loaded_user = self.user(param_idx, dw_idx);
                        self.vals.insert(arg_id, loaded_user);
                    }
                }
                let lowered_arg = self.vals.get(&arg_id).copied();
                let zero = |lower: &mut Self| {
                    if is_scc {
                        lower.s.m.bool(false)
                    } else {
                        lower.s.m.i32(0)
                    }
                };
                let recover = edge_live && self.mask_data == MaskData::Console;
                let retry = |why| Stop::Retry(phi_node.value, why);
                let resolved_v = match (lowered_arg, is_scc) {
                    (Some(Val::I32(v)), false) | (Some(Val::Bit(v)), true) => v,
                    (Some(Val::Missing(_)) | None, false)
                        if has_numeric_arg && self.dead(arg_id, &mut Vec::new()) =>
                    {
                        zero(self)
                    }
                    // Resolve both halves of live console masks as ballot words.
                    (Some(Val::Missing(_)) | None, false)
                        if recover && self.is_lane_mask_word(arg_id) =>
                    {
                        self.mask_dword(arg_id).map_err(retry)?
                    }
                    // An SCC derived from a mask test requires a wave-wide branch.
                    (Some(Val::Missing(_)) | None, true)
                        if recover && structured.scc_some.contains_key(&arg_id) =>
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
                        self.scc_some(arg_id).map_err(retry)?
                    }
                    _ if edge_live => return Err(retry(unjoinable_reason(lowered_arg, is_scc))),
                    (unlowered, _) => {
                        // Dead edge: zero it now, but remember why in case a later round
                        // makes it live after all.
                        ledger.zeroed.push((
                            phi_node.value,
                            edge_idx,
                            unjoinable_reason(unlowered, is_scc),
                        ));
                        zero(self)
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
    use Barycentric::*;
    match kind {
        PerspectivePullModel => None,
        PerspectiveCenter => Some(2),
        PerspectiveCentroid => Some(3),
        LinearCenter => Some(4),
        LinearCentroid => Some(5),
        PerspectiveSample => Some(6),
        LinearSample => Some(7),
    }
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
pub(crate) use lowering_probe_tests::EmitHostTestGuard;

#[cfg(test)]
pub(crate) mod lowering_probe_tests {
    //! Small hand-assembled GFX10 programs run through the whole lowering. The emitted DXIL is
    //! inspected with a minimal reader of LLVM's bitstream that understands only unabbreviated
    //! records, which is all the module writer produces.

    use crate::native::{
        ComputeIo, HwStage, MeshIo, NativeProgram, ResourceType, RootParam, RootType, StageIo,
        UsedResource,
    };
    use crate::{io as shader_io, ir as shader_ir, resource as shader_res, structure as shader_st};

    static EMIT_HOST_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    thread_local! {
        static IN_EMIT_HOST_GUARD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Serializes tests that mutate or observe process-global emit host state
    /// (`HOST_IS_NVIDIA`, `HOST_MIN_WAVE`, `HOST_MAX_WAVE`, `HOST_AMD_RDNA2`, `HOST_AMD_RDNA3`,
    /// `HOST_RADV`, `HOST_MIN_FILTER`, `VIEW_LIMIT`) and restores prior values on drop.
    pub(crate) struct EmitHostTestGuard {
        _guard: std::sync::MutexGuard<'static, ()>,
        prev_nvidia: bool,
        prev_min_wave: u32,
        prev_max_wave: u32,
        prev_amd_rdna2: bool,
        prev_amd_rdna3: bool,
        prev_radv: bool,
        prev_min_filter: bool,
        prev_view_limit: u32,
        prev_view_title_limit: u32,
    }

    impl EmitHostTestGuard {
        pub(crate) fn lock() -> Self {
            let guard = EMIT_HOST_TEST_LOCK
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            IN_EMIT_HOST_GUARD.set(true);
            Self {
                _guard: guard,
                prev_nvidia: super::HOST_IS_NVIDIA.load(super::Ordering::Relaxed),
                prev_min_wave: super::HOST_MIN_WAVE.load(super::Ordering::Relaxed),
                prev_max_wave: super::HOST_MAX_WAVE.load(super::Ordering::Relaxed),
                prev_amd_rdna2: super::HOST_AMD_RDNA2.load(super::Ordering::Relaxed),
                prev_amd_rdna3: super::HOST_AMD_RDNA3.load(super::Ordering::Relaxed),
                prev_radv: super::HOST_RADV.load(super::Ordering::Relaxed),
                prev_min_filter: super::HOST_MIN_FILTER.load(super::Ordering::Relaxed),
                prev_view_limit: crate::emit::view_heap_limit(),
                prev_view_title_limit: crate::emit::view_title_limit(),
            }
        }
    }

    impl Drop for EmitHostTestGuard {
        fn drop(&mut self) {
            crate::emit::set_host_nvidia(self.prev_nvidia);
            crate::emit::set_host_min_wave(self.prev_min_wave);
            crate::emit::set_host_max_wave(self.prev_max_wave);
            crate::emit::set_host_amd_rdna2(self.prev_amd_rdna2);
            crate::emit::set_host_amd_rdna3(self.prev_amd_rdna3);
            crate::emit::set_host_radv(self.prev_radv);
            crate::emit::set_host_min_filter(self.prev_min_filter);
            crate::emit::set_view_heap_limit(self.prev_view_limit);
            crate::emit::set_view_title_limit(self.prev_view_title_limit);
            IN_EMIT_HOST_GUARD.set(false);
        }
    }

    #[test]
    fn scalar_load_checks_register_before_width() {
        use super::{Fields, Lower, Operand};
        let load = |data| Fields::Smem {
            data,
            base: Operand::Scalar { code: 0, dwords: 2 },
            offset: 0,
            soffset: Operand::Const(128),
            cache: Default::default(),
        };
        let decode =
            |fields: &Fields, suffix| Lower::scalar_load(fields, suffix, "destination", "width");
        let sgpr = load(Some(Operand::Scalar { code: 7, dwords: 1 }));
        for (suffix, count) in [("", 1), ("x2", 2), ("x4", 4), ("x8", 8), ("x16", 16)] {
            assert_eq!(decode(&sgpr, Some(suffix)), Ok((7, count)));
        }
        assert_eq!(decode(&sgpr, Some("x3")), Err("width"));
        assert_eq!(decode(&sgpr, None), Err("width"));
        let vgpr = load(Some(Operand::Vector { reg: 7, dwords: 1 }));
        assert_eq!(decode(&vgpr, Some("x3")), Err("destination"));
        assert_eq!(decode(&load(None), Some("")), Err("destination"));
    }

    #[test]
    fn image_dimensions_and_status_follow_the_operation() {
        use super::{image_operation, image_shape};
        for (dim, expected) in [
            (0, (1, 1)),
            (1, (2, 2)),
            (2, (4, 3)),
            (4, (6, 2)),
            (5, (7, 3)),
        ] {
            assert_eq!(image_shape(dim, false), Some(expected));
            assert_eq!(image_shape(dim, true), Some(expected));
        }
        for name in ["image_sample", "image_gather4", "image_get_resinfo"] {
            let op = image_operation(name, false, false).unwrap();
            assert_eq!(image_shape(3, op.cube_eligible), Some((5, 3)));
            assert!(!op.store);
        }
        for name in ["image_store_mip", "image_load", "image_atomic_add"] {
            let op = image_operation(name, false, false).unwrap();
            assert_eq!(op.store, name == "image_store_mip");
            assert_eq!(image_shape(3, op.cube_eligible), None);
        }
        for dim in [6, 7, u8::MAX] {
            assert_eq!(image_shape(dim, true), None);
        }
        for (tfe, lwe) in [(true, false), (false, true), (true, true)] {
            assert_eq!(
                image_operation("image_store", tfe, lwe),
                Err("an image access with tfe or lwe")
            );
        }
    }

    #[test]
    fn buffer_direction_and_typed_address_constraints() {
        use super::BufferShape;
        for (name, count) in [
            ("buffer_store_dword", 1),
            ("buffer_store_dwordx2", 2),
            ("buffer_store_dwordx3", 3),
            ("buffer_store_dwordx4", 4),
        ] {
            let (shape, store) = BufferShape::decode(name).unwrap();
            assert!(store && !shape.typed);
            assert_eq!(shape.count, count);
        }
        let (byte, store) = BufferShape::decode("buffer_store_byte").unwrap();
        assert!(store);
        assert_eq!(byte.narrow, Some((8, false)));
        let (atomic, store) = BufferShape::decode("buffer_atomic_cmpswap").unwrap();
        assert!(!store);
        assert_eq!(atomic.atomic, Some(u32::MAX));
        let (full, store) = BufferShape::decode("buffer_store_format_d16_xyzw").unwrap();
        assert!(store && full.d16 && full.typed);
        assert_eq!(full.check_typed_address(store, false, 0, true), Ok(()));
        let (partial, store) = BufferShape::decode("buffer_store_format_xy").unwrap();
        let bad_store = Err("a typed buffer store of some channels or at an offset");
        assert_eq!(
            partial.check_typed_address(store, false, 0, false),
            bad_store
        );
        assert_eq!(full.check_typed_address(store, true, 0, false), bad_store);
        assert_eq!(full.check_typed_address(store, false, 1, false), bad_store);
        let (load, store) = BufferShape::decode("tbuffer_load_format_xy").unwrap();
        assert!(!store && !load.d16 && load.typed);
        assert_eq!(load.check_typed_address(store, false, 0, false), Ok(()));
        assert_eq!(
            load.check_typed_address(store, false, 0, true),
            Err("a typed buffer load at an offset")
        );
        assert!(BufferShape::decode("buffer_store_dwordx5").is_err());
    }

    #[test]
    fn packed_modifiers_preserve_diagnostic_priority() {
        use crate::gfx10::Valu;
        let mut v = Valu {
            neg: 1,
            neg_hi: 2,
            clamp: true,
            ..Valu::default()
        };
        let bad = Err("modifiers on a packed integer operation");
        assert_eq!(super::packed_operands("fma_f16", &v), Ok((true, true)));
        assert_eq!(super::packed_operands("add_u16", &v), bad);
        v.omod = 1;
        assert_eq!(super::packed_operands("mul_f16", &v), bad);
        assert_eq!(
            super::packed_operands("unknown", &v),
            Err("a packed 16-bit operation")
        );
    }

    #[test]
    fn quad_control_is_an_eight_bit_row_selector() {
        use super::{Dpp, quad_control};
        let row = |ctrl| Dpp::Row {
            ctrl,
            row_mask: 1,
            bank_mask: 3,
            bound_ctrl: true,
            fi: false,
        };
        assert_eq!(quad_control(row(255)), Some(255));
        assert_eq!(quad_control(row(256)), None);
        assert_eq!(quad_control(Dpp::Lanes { sel: 0, fi: false }), None);
    }

    #[test]
    #[should_panic(expected = "internal error: entered unreachable code")]
    fn valu_accessor_rejects_scalar_dispatch() {
        super::Lower::valu_fields(&super::Fields::Sopp { imm: 0 });
    }

    #[test]
    fn weighted_interpolation_requires_a_constant_input() {
        use super::{Barycentric, Eval, interp_mode};
        let weights = Eval::Weights {
            p0: true,
            i: None,
            j: None,
        };
        assert_eq!(weights.signature_mode(None), Ok(1));
        assert_eq!(weights.signature_mode(Some(1)), Ok(1));
        assert_eq!(
            weights.signature_mode(Some(2)),
            Err("one input interpolated two ways")
        );
        assert_eq!(Eval::Mode(2).signature_mode(Some(2)), Ok(2));
        assert_eq!(interp_mode(Barycentric::PerspectivePullModel), None);
    }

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

    fn root_param(root: RootType, sgprs: u32, user_data: u8, slot: u8) -> RootParam {
        RootParam {
            root,
            table_offset_dwords: 0u32,
            sgprs,
            base_register: 0u32,
            user_data,
            slot,
        }
    }

    fn table_binding(kind: ResourceType, dwords: u8, user_data: u8, slot: u8) -> UsedResource {
        UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: 0u32,
            lower_bound: 0u32,
            stride: 0u32,
            dwords,
            user_data,
            slot,
        }
    }

    fn build_compute_program(
        wave64: bool,
        vgprs: u16,
        layout: Vec<RootParam>,
        used: Vec<UsedResource>,
        rsrc2: u32,
        threads: [u32; 3],
        code: Vec<u8>,
    ) -> NativeProgram {
        let cs_stage = HwStage::Cs;
        let cs_io = StageIo::Cs(ComputeIo { rsrc2, threads });
        NativeProgram {
            stage: cs_stage,
            wave64,
            vgprs,
            layout,
            used,
            io: cs_io,
            code,
        }
    }

    fn run_lower_with(
        native: &NativeProgram,
        prog: &shader_ir::Program,
        outputs: Vec<super::SigElement>,
    ) -> super::Lowered {
        let _host_guard = (!IN_EMIT_HOST_GUARD.get()).then(EmitHostTestGuard::lock);
        let st = shader_st::structure(prog).expect("structure");
        let res = shader_res::track(prog, &native.layout, native.stage, Some(&st))
            .expect("resource tracking");
        let raised_io = shader_io::raise(prog, native).expect("io::raise");
        let parts = super::Parts {
            native,
            p: prog,
            st: &st,
            io: &raised_io,
            res: &res,
            inputs: vec![],
            outputs,
            prims: vec![],
            mesh_stride: 0u32,
            rts_samplers: vec![],
        };
        super::lower(&parts).expect("lower")
    }

    /// Root layout of the test compute shaders: four root constants, then a UAV table read
    /// through user data 4 and an SRV table read through user data 6.
    fn two_table_layout() -> (Vec<RootParam>, Vec<UsedResource>) {
        let layout = vec![
            root_param(RootType::Constants, 4, 0, 0),
            root_param(RootType::Table, 1, 4, 1),
            root_param(RootType::Table, 1, 6, 2),
        ];
        let used = vec![
            table_binding(ResourceType::Uav, 4, 4, 1),
            table_binding(ResourceType::Srv, 8, 6, 2),
        ];
        (layout, used)
    }

    /// A single-thread compute program over [`two_table_layout`], with the SRV descriptor
    /// `srv_dwords` long.
    fn table_compute(srv_dwords: u8, code: &Gfx10) -> NativeProgram {
        let (layout, mut used) = two_table_layout();
        used[1].dwords = srv_dwords;
        build_compute_program(false, 8, layout, used, 7 << 1, [1, 1, 1], code.bytes())
    }

    /// Runs the whole pipeline (IR, structure, resources, IO, lowering) and returns the DXIL.
    fn lower_native(native: &NativeProgram, outputs: Vec<super::SigElement>) -> Vec<u8> {
        let prog = shader_ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        run_lower_with(native, &prog, outputs).dxil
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
                if (chunk >> payload) == 0 {
                    return value;
                }
            }
            unreachable!()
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
        let mut stream = Bits {
            data: &dxil[body.expect("no bitcode in the DXIL part")..],
            at: 0,
        };
        let mut records: Vec<BitcodeRecord> = Vec::new();
        // Open blocks, innermost last: (block id, abbreviation id width).
        let mut open: Vec<(u64, usize)> = Vec::new();
        while stream.left() >= 2 {
            const END_BLOCK: u64 = 0;
            const ENTER_SUBBLOCK: u64 = 1;
            const UNABBREV_RECORD: u64 = 3;
            match stream.fixed(open.last().map_or(2, |&(_, w)| w)) {
                END_BLOCK => {
                    stream.skip_to_word();
                    if open.pop().is_none() {
                        break;
                    }
                }
                ENTER_SUBBLOCK => {
                    let id = stream.vbr(8);
                    let width = stream.vbr(4) as usize;
                    stream.skip_to_word();
                    stream.fixed(32);
                    open.push((id, width));
                }
                UNABBREV_RECORD => {
                    let code = stream.vbr(6);
                    let count = stream.vbr(6) as usize;
                    let ops = (0..count).map(|_| stream.vbr(6)).collect();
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

    /// Calls whose callee type is `dx.op.rawBufferLoad.f32` or `dx.op.rawBufferLoad.i32`.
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
        let load_types: Vec<u64> = in_block(VALUE_SYMTAB_BLOCK, 1)
            .filter(|r| {
                r.ops.len() > 1
                    && matches!(
                        chars(&r.ops[1..]).as_str(),
                        "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32"
                    )
            })
            .map(|r| function_types[(r.ops[0] - globals) as usize])
            .collect();
        assert!(!load_types.is_empty(), "rawBufferLoad.{{f32,i32}} symbol");
        in_block(FUNCTION_BLOCK, 34)
            .filter(|r| r.ops.len() == 10 && load_types.contains(&r.ops[2]))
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
    fn validate_if_possible(dxil: &mut [u8], what: &str) {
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
        let native = build_compute_program(
            false,
            8,
            layout,
            used,
            // Enable tid.x + tid.y (bits 1..=2) and 512 bytes of LDS (1 << 15).
            (7 << 1) | (1 << 15),
            [8, 8, 1],
            code.bytes(),
        );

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
            .next_back()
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
        let layout = vec![root_param(RootType::Constants, 2, 0, 0)];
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
            .next_back()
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
        let layout = vec![
            root_param(RootType::Table, 1, 0, 0), // UAV table
            root_param(RootType::Table, 1, 2, 1), // CBV table
        ];
        let used = vec![
            table_binding(ResourceType::Uav, 4, 0, 0),
            table_binding(ResourceType::Cbv, 4, 2, 1),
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
        let native = build_compute_program(false, 4, layout, used, 4 << 1, [1, 1, 1], code.bytes());
        let prog = shader_ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");

        let mut promoted = super::super::promote::with_promote_override(true, || {
            run_lower_with(&native, &prog, Vec::new())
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
            super::super::with_baseline_bindings(|| run_lower_with(&native, &prog, Vec::new()));
        assert!(
            baseline.promoted.is_empty(),
            "with_baseline_bindings must emit zero promoted space2 bindings"
        );
    }

    #[test]
    fn direct_iron_promotes_graphics_table_cbv_as_raw_srv_and_elides_t253() {
        let layout = vec![root_param(RootType::Table, 1, 0, 0)];
        let used = vec![table_binding(ResourceType::Cbv, 4, 0, 0)];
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
        let prog = shader_ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");

        let mut promoted = super::super::promote::with_promote_override(true, || {
            run_lower_with(&native, &prog, vec![target0.clone()])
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
            super::super::with_baseline_bindings(|| run_lower_with(&native, &prog, vec![target0]));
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
    fn c6_all_stage_promotes_graphics_table_cbv_to_scalar_cache_cbv_and_honors_compute_only_fallback()
     {
        let layout = vec![root_param(RootType::Table, 1, 0, 0)];
        let used = vec![table_binding(ResourceType::Cbv, 4, 0, 0)];
        let mut code = Gfx10::default();
        code.s_mov(1, ZERO)
            .s_load(0x02, 8, 0)
            .s_buffer_load_dword(16, 8)
            .vop1(0x001, 4, 16)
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
        let prog = shader_ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");

        // Compiler 6.0 All-Stage Scalar-Cache mode (`PEGASUS_C6_TABLES=1` opt-in):
        // graphics PS promotes to `PromotedKind::Cbv` (`b0, space2`) lowering to
        // hardware constant-cache `cbufferLoadLegacy` and eliding `t252`.
        let c6_all = super::super::promote::parse_promote_policy_with_c6(None, None, true);
        let mut promoted = super::super::promote::with_promote_mode(
            c6_all.scope,
            c6_all.promote_textures,
            c6_all.graphics_scalar_cbv,
            || run_lower_with(&native, &prog, vec![target0.clone()]),
        );
        assert_eq!(promoted.promoted.len(), 1);
        assert_eq!(
            promoted.promoted[0],
            super::super::promote::PromotedBinding {
                table_slot: 0,
                table_dword: 0,
                kind: super::super::promote::PromotedKind::Cbv,
                register: 0,
                dxil_shape: 13,
                comp_ty: 16,
                cbv_bytes: 16,
            }
        );
        assert!(
            count_dxil_calls(&promoted.dxil, "dx.op.cbufferLoadLegacy.i32")
                + count_dxil_calls(&promoted.dxil, "dx.op.cbufferLoadLegacy.f32")
                >= 1,
            "all-stage scalar-cache promoted graphics CBV must lower via cbufferLoadLegacy"
        );
        assert!(
            !promoted.root_srvs.contains(&super::super::SLOT_TABLES),
            "promoted graphics PS whose only table entry was promoted must elide t252 SLOT_TABLES"
        );
        validate_if_possible(
            &mut promoted.dxil,
            "all-stage scalar-cache graphics space2 CBV DXIL must validate",
        );

        // Read the same descriptor with a variable byte offset from user s2.
        // The 16-byte extent inferred for the static case would be unsafe here.
        let mut dynamic = native.clone();
        dynamic
            .layout
            .push(root_param(RootType::Constants, 1, 2, 1));
        code.words[4] = 2 << 25;
        dynamic.code = code.bytes();
        let dynamic_ir = shader_ir::build(&dynamic.code, dynamic.wave64, dynamic.vgprs).unwrap();
        let indirect = super::super::promote::with_promote_mode(
            c6_all.scope,
            c6_all.promote_textures,
            c6_all.graphics_scalar_cbv,
            || run_lower_with(&dynamic, &dynamic_ir, vec![target0.clone()]),
        );
        assert!(indirect.promoted.is_empty());
        assert!(indirect.root_srvs.contains(&super::super::SLOT_TABLES));

        // Default (`PEGASUS_C6_TABLES` unset / `ComputeOnly`) must leave graphics on baseline.
        let defaults = super::super::promote::parse_promote_policy(None, None);
        let compute_only = super::super::promote::with_promote_mode(
            defaults.scope,
            defaults.promote_textures,
            defaults.graphics_scalar_cbv,
            || run_lower_with(&native, &prog, vec![target0]),
        );
        assert!(
            compute_only.promoted.is_empty(),
            "ComputeOnly (PEGASUS_C6_TABLES=0) must not promote graphics stages"
        );
        assert!(compute_only.root_srvs.contains(&super::super::SLOT_TABLES));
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

    #[test]
    fn stage_b1_wave64_dead_lds_compaction_and_lds_init_validate_fail_closed() {
        use super::super::sites::{ActiveSites, LdsInit};
        use super::super::validator::Validator;
        use std::sync::Arc;
        let _host_guard = EmitHostTestGuard::lock();

        const V_MOV_B32: u16 = 0x01;
        const V_LSHLREV_B32: u8 = 0x18;
        const V_MBCNT_LO_U32_B32: u16 = 0x365;
        const V_MBCNT_HI_U32_B32: u16 = 0x366;
        const NEG_ONE: u16 = 0xC1;
        const TWO: u16 = 0x82;
        const DS_READ_B32: u32 = 0x36;

        let val_path = Validator::default_path()
            .expect("dxil.dll default_path must resolve for Stage B-1 validation");
        let mut validator =
            Validator::load(Some(&val_path)).expect("dxil.dll must load for Stage B-1 validation");

        // Case A: Wave64 compute shader with 4096 B declared BVH stack LDS and a pre-walk
        // write-only `ds_write_b32` (zero `ds_read*` remaining after ray-site substitution).
        let mut w64_code = Gfx10::default();
        w64_code
            .s_mov(5, ZERO)
            .s_load(0x02, 8, 4) // UAV descriptor in s[8..12]
            .vop3(V_MBCNT_LO_U32_B32, 2, NEG_ONE, u16::from(ZERO), 0)
            .vop3(V_MBCNT_HI_U32_B32, 2, NEG_ONE, VGPR + 2, 0)
            .vop2(V_LSHLREV_B32, 3, 2, TWO)
            .vop1(V_MOV_B32, 4, u16::from(ZERO))
            .ds_write_b32(3, 4, 0) // dead write-only BVH stack sentinel
            .buffer_store_dword(2, 8, 0)
            .s_endpgm();

        let (layout, used) = two_table_layout();
        // 4096 B LDS (8 * 512 B in bits 15..23).
        let w64_native =
            build_compute_program(true, 8, layout, used, 8 << 15, [64, 1, 1], w64_code.bytes());

        let mut w64_prog =
            crate::ir::build(&w64_native.code, true, w64_native.vgprs).expect("W64 IR build");
        w64_prog.ray_sites = Some(Arc::new(ActiveSites::new(0, false, Vec::new(), None)));

        for &(is_nv, max_wave, max_lds_bytes) in &[(true, 32u32, 12u32), (false, 64u32, 0u32)] {
            crate::emit::set_host_nvidia(is_nv);
            crate::emit::set_host_max_wave(max_wave);
            let mut lowered = run_lower_with(&w64_native, &w64_prog, Vec::new());
            assert!(
                lowered.lds_allocated_bytes <= max_lds_bytes,
                "Wave64 max_wave={max_wave}: expected lds <= {max_lds_bytes} B, got {} B",
                lowered.lds_allocated_bytes
            );
            assert_eq!(
                lowered.lds_meetings,
                [0, 0],
                "Wave64 max_wave={max_wave}: dead write-only LDS must emit 0 split-wave barriers"
            );
            validator
                .validate(&mut lowered.dxil)
                .unwrap_or_else(|e| panic!("W64 max_wave={max_wave} dxil.dll failed: {e:?}"));
        }
        crate::emit::set_host_nvidia(true);
        crate::emit::set_host_max_wave(32);

        // Case B: `559d9f01`-style `lds_init` (dwords 509..=512 filled with `0x7C007C00`)
        // read back via `ds_read_b32` so the LDS global and stores stay live and validate.
        let mut init_code = Gfx10::default();
        init_code
            .s_mov(5, ZERO)
            .s_load(0x02, 8, 4) // UAV descriptor in s[8..12]
            .vop1(V_MOV_B32, 2, 0xFF) // literal 2036 (dword 509 * 4)
            .word(2036)
            .word((0x36u32 << 26) | (DS_READ_B32 << 18))
            .word((3u32 << 24) | 2u32) // ds_read_b32 v3, v2
            .buffer_store_dword(3, 8, 0)
            .s_endpgm();

        let (layout2, used2) = two_table_layout();
        // 2560 B LDS (5 * 512 B).
        let init_native = build_compute_program(
            false,
            8,
            layout2,
            used2,
            5 << 15,
            [32, 1, 1],
            init_code.bytes(),
        );
        let mut init_prog =
            crate::ir::build(&init_native.code, false, init_native.vgprs).expect("W32 IR build");
        init_prog.ray_sites = Some(Arc::new(ActiveSites::new(
            0,
            false,
            Vec::new(),
            Some(LdsInit {
                start_dword: 509,
                count_dwords: 4,
                value: 0x7C00_7C00,
            }),
        )));
        let mut lowered2 = run_lower_with(&init_native, &init_prog, Vec::new());
        assert!(
            lowered2.lds_allocated_bytes >= 513 * 4,
            "lds_init must reserve at least 513 dwords (got {} B)",
            lowered2.lds_allocated_bytes
        );
        validator
            .validate(&mut lowered2.dxil)
            .unwrap_or_else(|e| panic!("559d9f01 lds_init dxil.dll failed: {e:?}"));
    }

    #[test]
    fn default_loops_are_uncapped_and_explicit_loop_limit_works_in_all_builds() {
        use super::super::{
            DEFAULT_LOOP_LIMIT,
            sites::{Kind, Synthetic},
            with_loop_limit,
        };

        assert_eq!(DEFAULT_LOOP_LIMIT, 0);

        // Ordinary backedge compute loop (not controlled by `Kind::Proceed`):
        // `v2 = v0; loop: v2 = v2 + 1; v_cmp_lt_u32 vcc, 10, v2; s_cbranch_vccnz loop; store v2`.
        const V_MOV_B32: u16 = 0x01;
        const V_ADD_NC_U32: u8 = 0x25;
        const V_CMP_LT_U32: u8 = 0xC1;
        const V_CVT_F32_U32: u16 = 0x06;
        const INLINE_ONE: u16 = 0x81;
        const INLINE_TEN: u16 = 0x8A;
        const S_BRANCH: u32 = 0xBF82_0000;
        const S_CBRANCH_VCCNZ: u32 = 0xBF87_0000;
        const S_CBRANCH_VCCZ: u32 = 0xBF86_0000;

        let const_i32s = |dxil: &[u8]| -> Vec<u32> {
            bitcode_records(dxil)
                .into_iter()
                .filter(|r| r.block == Some(CONSTANTS_BLOCK) && r.code == 4 && r.ops.len() == 1)
                .filter_map(|r| {
                    let enc = r.ops[0];
                    // Positive integers in LLVM CST_CODE_INTEGER are zigzag-encoded as `n << 1`.
                    (enc & 1 == 0).then_some((enc >> 1) as u32)
                })
                .collect()
        };

        let mut code = Gfx10::default();
        code.s_mov(5, ZERO)
            .s_load(0x02, 8, 4) // UAV descriptor in s[8..12]
            .vop1(V_MOV_B32, 2, VGPR) // v2 = v0
            // loop header at word offset 5 (byte 20):
            .vop2(V_ADD_NC_U32, 2, 2, INLINE_ONE)
            .vopc(V_CMP_LT_U32, INLINE_TEN, 2)
            .word(S_CBRANCH_VCCNZ | (u32::from((-3i16) as u16)))
            .buffer_store_dword(2, 8, 0)
            .s_endpgm();

        let native = table_compute(8, &code);
        let prog = crate::ir::build(&native.code, false, native.vgprs).expect("IR build");
        let loop_hdr_blk = prog
            .blocks
            .iter()
            .position(|b| !b.phis.is_empty())
            .expect("ordinary loop header block with phi");

        assert!(
            !prog.blocks[loop_hdr_blk].insts.iter().any(
                |inst| matches!(Synthetic::of(&inst.machine), Some(s) if s.kind == Kind::Proceed)
            ),
            "ordinary compute loop must NOT look like a RayQuery Proceed header"
        );

        let val_path = super::super::validator::Validator::default_path()
            .expect("dxil.dll default_path must resolve");
        let mut validator =
            super::super::validator::Validator::load(Some(&val_path)).expect("dxil.dll must load");

        // 1. Default (`loop_limit = 0`): compute loop emits NO 128/256/4096 guard constant
        //    and NO discard abort block, and passes dxil.dll validation.
        let mut dxil_uncapped = with_loop_limit(0, || lower_native(&native, Vec::new()));
        let uncapped_consts = const_i32s(&dxil_uncapped);
        for legacy_cap in [128u32, 256, 4096] {
            assert!(
                !uncapped_consts.contains(&legacy_cap),
                "uncapped compute loop must not emit legacy cap {legacy_cap}: {uncapped_consts:?}"
            );
        }
        assert!(
            !has(&names(&dxil_uncapped), "dx.op.discard"),
            "uncapped compute loop must not emit discard abort block"
        );
        validator
            .validate(&mut dxil_uncapped)
            .unwrap_or_else(|e| panic!("uncapped compute loop dxil.dll failed: {e:?}"));

        // 2. Explicit `PEGASUS_SHADER_LOOP_LIMIT=64`: emits the 64 cap in all builds
        //    and passes dxil.dll validation.
        let mut dxil_capped = with_loop_limit(64, || lower_native(&native, Vec::new()));
        let capped_consts = const_i32s(&dxil_capped);
        assert!(
            capped_consts.contains(&64),
            "explicit loop limit 64 must be emitted into DXIL constants: {capped_consts:?}"
        );
        validator
            .validate(&mut dxil_capped)
            .unwrap_or_else(|e| panic!("capped compute loop dxil.dll failed: {e:?}"));

        // 3. Pixel shader loop with an unconditional jump latch (`s_branch loop`):
        //    Under default uncapped mode (`0`), emits NO `128` cap and NO `dx.op.discard`
        //    abort block; under explicit `64`, emits both `64` and `dx.op.discard`.
        //    Layout:
        //      0: v_mov_b32 v2, 0
        //      1: v_add_nc_u32 v2, 1, v2          <- loop header
        //      2: v_cmp_lt_u32 vcc, 10, v2        <- vcc = (10 < v2)
        //      3: s_cbranch_vccnz +1              <- exit to word 5 when v2 > 10
        //      4: s_branch -4                     <- unconditional latch back to word 1
        //      5: v_cvt_f32_u32 v4, v2
        //      6..7: exp mrt0 v4, v4, v4, v4 done vm
        //      8: s_endpgm
        let mut ps_code = Gfx10::default();
        ps_code
            .vop1(V_MOV_B32, 2, u16::from(ZERO))
            .vop2(V_ADD_NC_U32, 2, 2, INLINE_ONE)
            .vopc(V_CMP_LT_U32, INLINE_TEN, 2)
            .word(S_CBRANCH_VCCZ | (u32::from(1i16 as u16)))
            .word(S_BRANCH | (u32::from((-4i16) as u16)))
            .vop1(V_CVT_F32_U32, 4, VGPR + 2)
            .word(0xF800_180F)
            .word(0x0404_0404)
            .s_endpgm();
        let ps_native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: ps_code.bytes(),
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

        let mut ps_uncapped =
            with_loop_limit(0, || lower_native(&ps_native, vec![target0.clone()]));
        let ps_uncapped_consts = const_i32s(&ps_uncapped);
        for legacy_cap in [128u32, 256, 4096] {
            assert!(
                !ps_uncapped_consts.contains(&legacy_cap),
                "uncapped pixel loop must not emit legacy cap {legacy_cap}: {ps_uncapped_consts:?}"
            );
        }
        assert!(
            !has(&names(&ps_uncapped), "dx.op.discard"),
            "uncapped pixel loop must not emit lane-killing discard abort block"
        );
        validator
            .validate(&mut ps_uncapped)
            .unwrap_or_else(|e| panic!("uncapped pixel loop dxil.dll failed: {e:?}"));

        let mut ps_capped = with_loop_limit(64, || lower_native(&ps_native, vec![target0]));
        assert!(
            const_i32s(&ps_capped).contains(&64),
            "capped pixel loop must emit explicit limit 64"
        );
        assert!(
            has(&names(&ps_capped), "dx.op.discard"),
            "capped unconditional-latch pixel loop must emit discard abort block when cap > 0"
        );
        validator
            .validate(&mut ps_capped)
            .unwrap_or_else(|e| panic!("capped pixel loop dxil.dll failed: {e:?}"));
    }

    /// Regression test for AMD Wave64 compute shaders reading a lane mask with inactive bits
    /// (`MASK_ELSEWHERE`, e.g. `6871d6e4b3ac9a10` & `926c46bab3b86bd6`) inside a divergent branch.
    /// Verifies native Wave64 (`2M` heap) widens the enclosing branch cleanly and passes `dxil.dll`,
    /// while NVIDIA Wave32 (`1M` heap) continues to translate and validate cleanly.
    #[test]
    fn wave64_native_mask_elsewhere_in_divergent_branch_recovers_and_validates() {
        use super::super::validator::Validator;
        let _host_guard = EmitHostTestGuard::lock();

        const REG_VCC: u32 = 106;
        const REG_EXEC: u32 = 126;
        const OP_S_BCNT1_I32_B64: u32 = 0x10;
        const OP_S_AND_SAVEEXEC_B64: u32 = 0x24;
        const OP_S_OR_B64: u32 = 0x11;
        const OP_S_CBRANCH_EXECZ: u32 = 0x08;
        const OP_V_CMP_EQ_U32: u8 = 0xC2;
        const OP_V_CMP_GT_U32: u8 = 0xC4;
        const OP_V_MOV_B32: u16 = 0x01;
        fn enc_sop1(op: u32, dst: u32, src0: u32) -> u32 {
            0xBE80_0000 | (dst << 16) | (op << 8) | src0
        }
        fn enc_sop2(op: u32, dst: u32, src0: u32, src1: u32) -> u32 {
            0x8000_0000 | (op << 23) | (dst << 16) | (src1 << 8) | src0
        }

        // Divergent region saves outer EXEC in s[0:1], computes `s[6:7] = vcc | s[0:1]`
        // (bits set outside inner EXEC -> `!st.active`), and reads it as data via `s_bcnt1_i32_b64`.
        let mut code = Gfx10::default();
        code.s_mov(5, ZERO)
            .s_load(0x02, 8, 4) // UAV descriptor in s[8..12]
            .vopc(OP_V_CMP_GT_U32, 0x84, 0) // vcc = (4 > v0)
            .word(enc_sop1(OP_S_AND_SAVEEXEC_B64, 0, REG_VCC))
            // Skip 6 dwords forward (vopc + sop2 + sop1 + vop1 + 2-word buffer_store_dword).
            .word(0xBF80_0000 | (OP_S_CBRANCH_EXECZ << 16) | 6)
            .vopc(OP_V_CMP_EQ_U32, ZERO as u16, 0) // vcc = (0 == v0)
            .word(enc_sop2(OP_S_OR_B64, 6, REG_VCC, 0)) // s[6:7] = vcc | outer_exec (!st.active)
            .word(enc_sop1(OP_S_BCNT1_I32_B64, 12, 6)) // reads s[6:7] as data
            .vop1(OP_V_MOV_B32, 2, 12)
            .buffer_store_dword(2, 8, 0)
            .word(enc_sop2(OP_S_OR_B64, REG_EXEC, REG_EXEC, 0))
            .s_endpgm();

        let (layout, used) = two_table_layout();
        let native = build_compute_program(true, 8, layout, used, 0, [64, 1, 1], code.bytes());
        let prog = crate::ir::build(&native.code, true, native.vgprs).expect("W64 IR build");
        let st = crate::structure::structure(&prog).expect("structure");
        let res = crate::resource::track(&prog, &native.layout, native.stage, Some(&st))
            .expect("resource");
        let io = crate::io::raise(&prog, &native).expect("io");
        let empty_dxbc = crate::emit::container::build(&[]);
        let container = crate::dxbc::Container::parse(&empty_dxbc).expect("empty DXBC container");

        let val_path = Validator::default_path().expect("dxil.dll must resolve");
        let mut validator = Validator::load(Some(&val_path)).expect("dxil.dll must load");

        // 1. AMD native Wave64 (`2M` heap) must recover via branch widening and validate.
        crate::emit::set_host_nvidia(false);
        crate::emit::set_host_max_wave(64);
        crate::emit::set_view_heap_limit(2_097_151);
        crate::emit::WIDENED.set(0);
        let mut amd = crate::emit::emit(&container, &native, &prog, &st, &io, &res)
            .expect("AMD Wave64 MASK_ELSEWHERE shader must recover cleanly");
        assert_eq!(amd.stage, crate::HwStage::Cs);
        assert!(
            crate::emit::WIDENED.get() > 0,
            "native Wave64 recovery must widen the enclosing divergent branch"
        );
        validator
            .validate(&mut amd.dxil)
            .unwrap_or_else(|e| panic!("AMD Wave64 MASK_ELSEWHERE dxil.dll failed: {e:?}"));

        // 2. NVIDIA Wave32 (`1M` heap) must also continue translating and validating cleanly.
        crate::emit::set_host_nvidia(true);
        crate::emit::set_host_max_wave(32);
        crate::emit::set_view_heap_limit(999_999);
        let mut nv = crate::emit::emit(&container, &native, &prog, &st, &io, &res)
            .expect("NVIDIA Wave32 shader must translate cleanly");
        validator
            .validate(&mut nv.dxil)
            .unwrap_or_else(|e| panic!("NVIDIA Wave32 dxil.dll failed: {e:?}"));
    }

    /// Regression test for split Wave64-on-Wave32 shaders with a guarded `v_readfirstlane_b32`
    /// inside an inner `s_cbranch_vccnz` loop under an already-widened outer branch
    /// (the exact `ptfx_CS_lightAtlas_Sprite` `2561af9577c47289` pattern that caused a GPU TDR
    /// hang once `LOOP_LIMIT=0` removed artificial compute loop caps).
    #[test]
    fn split_wave64_guarded_readfirstlane_widens_inner_branch_to_prevent_inactive_loop_hang() {
        use super::super::validator::Validator;
        let _host_guard = EmitHostTestGuard::lock();

        const REG_VCC: u32 = 106;
        const REG_EXEC: u32 = 126;
        const OP_S_BCNT1_I32_B64: u32 = 0x10;
        const OP_S_AND_SAVEEXEC_B64: u32 = 0x24;
        const OP_S_OR_B64: u32 = 0x11;
        const OP_S_XOR_B32: u32 = 0x12;
        const OP_S_LSHL_B32: u32 = 0x1E;
        const OP_S_FF1_I32_B32: u32 = 0x13;
        const OP_S_CMP_EQ_U32: u32 = 0x06;
        const OP_S_CBRANCH_SCC0: u32 = 0x04;
        const OP_S_CBRANCH_VCCNZ: u32 = 0x07;
        const OP_S_CBRANCH_EXECZ: u32 = 0x08;
        const OP_V_CMP_EQ_U32: u8 = 0xC2;
        const OP_V_CMP_GT_U32: u8 = 0xC4;
        const OP_V_MOV_B32: u16 = 0x01;
        const OP_V_READFIRSTLANE_B32: u16 = 0x02;
        fn enc_sop1(op: u32, dst: u32, src0: u32) -> u32 {
            0xBE80_0000 | (dst << 16) | (op << 8) | src0
        }
        fn enc_sop2(op: u32, dst: u32, src0: u32, src1: u32) -> u32 {
            0x8000_0000 | (op << 23) | (dst << 16) | (src1 << 8) | src0
        }
        fn enc_sopc(op: u32, src0: u32, src1: u32) -> u32 {
            0xBF00_0000 | (op << 16) | (src1 << 8) | src0
        }
        fn enc_vop3_readlane(dst_sgpr: u32, src_vgpr: u32, lane_imm: u32) -> [u32; 2] {
            // VOP3 `v_readlane_b32` (op 0x360): dst=sgpr, src0=256+vgpr, src1=lane inline const.
            let w0 = 0xD400_0000 | (0x360 << 16) | dst_sgpr;
            let w1 = (256 + src_vgpr) | (lane_imm << 9);
            [w0, w1]
        }

        // Layout:
        //   0..: outer `s_and_saveexec_b64` + `s_cbranch_execz` -> end
        //        `v_readlane_b32 s10, v0, 32` (forces outer branch widening on split Wave32)
        //        `v_cmp_eq_u32 vcc, s10, 0` + `s_cbranch_vccnz` -> after_loop
        //   loop:
        //        `v_mov_b32 v3, s10`          (guarded by outer EXEC!)
        //        `v_readfirstlane_b32 s12, v3` (guarded first-lane read!)
        //        `s_ff1_i32_b32 s13, s12`
        //        `s_lshl_b32 s14, 1, s13`
        //        `s_xor_b32 s10, s14, s12`
        //        `s_cmp_eq_u32 s12, s14`
        //        `s_cbranch_scc0 loop`
        //   after_loop:
        //        `v_mov_b32 v2, s12`
        //        `buffer_store_dword v2, s[8..12]`
        //        `s_or_b64 exec, exec, s[0:1]`
        //        `s_endpgm`
        let [rl0, rl1] = enc_vop3_readlane(16, 0, 160); // lane 32 -> s16, forces split-wave widening!
        let mut code = Gfx10::default();
        code.s_mov(5, ZERO)
            .s_load(0x02, 8, 4) // UAV descriptor in s[8..12]
            .vop1(OP_V_MOV_B32, 3, u16::from(ZERO)) // v3 = 0 (old VGPR on inactive lanes)
            .vop1(OP_V_MOV_B32, 4, u16::from(ZERO)) // v4 = 0
            .vopc(OP_V_CMP_GT_U32, 0x84, 0) // vcc = (4 > v0)
            .word(enc_sop1(OP_S_AND_SAVEEXEC_B64, 0, REG_VCC));
        let execz_pos = code.words.len();
        code.word(0); // patched below -> `restore_exec`
        // Force exact widening (disallowing local-wave approximation) via `MASK_ELSEWHERE`
        // BEFORE `v_readlane_b32` so recovery exercises `widen_from` on both outer + inner branches.
        code.vopc(OP_V_CMP_EQ_U32, ZERO as u16, 0)
            .word(enc_sop2(OP_S_OR_B64, 6, REG_VCC, 0))
            .word(enc_sop1(OP_S_BCNT1_I32_B64, 20, 6))
            .word(rl0)
            .word(rl1)
            .word(enc_sop2(OP_S_XOR_B32, 16, 16, 20))
            .s_mov(17, ZERO) // s17 = 0 default if loop skipped
            .vopc(OP_V_CMP_EQ_U32, 16, 4); // vcc = (s16 == 0) & exec
        let vccnz_pos = code.words.len();
        code.word(0); // patched below -> `after_loop`
        let loop_pos = code.words.len();
        code.vop1(OP_V_MOV_B32, 3, 16) // v3 = s16 (guarded by outer EXEC)
            .word(0x7E00_0000 | (17 << 17) | ((OP_V_READFIRSTLANE_B32 as u32) << 9) | (256 + 3))
            .word(enc_sop1(OP_S_FF1_I32_B32, 18, 17))
            .word(enc_sop2(OP_S_LSHL_B32, 19, 129, 18)) // s19 = 1 << s18
            .word(enc_sop2(OP_S_XOR_B32, 16, 19, 17)) // s16 = s19 ^ s17
            .word(enc_sopc(OP_S_CMP_EQ_U32, 17, 19)); // scc = (s17 == s19)
        let latch_pos = code.words.len();
        let latch_rel = (loop_pos as i32 - (latch_pos as i32 + 1)) as i16;
        code.word(0xBF80_0000 | (OP_S_CBRANCH_SCC0 << 16) | u32::from(latch_rel as u16));
        let after_loop_pos = code.words.len();
        code.vop1(OP_V_MOV_B32, 2, 17).buffer_store_dword(2, 8, 0);
        let jump_join_pos = code.words.len();
        code.word(0); // s_branch -> `restore_exec`
        let else_pos = code.words.len();
        code.word(enc_sop2(OP_S_XOR_B32 + 1, REG_EXEC, REG_EXEC, 0)) // s_xor_b64 (op 0x13)
            .vop1(OP_V_MOV_B32, 2, 129)
            .buffer_store_dword(2, 8, 0);
        let restore_exec_pos = code.words.len();
        code.word(enc_sop2(OP_S_OR_B64, REG_EXEC, REG_EXEC, 0))
            .s_endpgm();

        let execz_rel = (else_pos as i32 - (execz_pos as i32 + 1)) as i16;
        let vccnz_rel = (after_loop_pos as i32 - (vccnz_pos as i32 + 1)) as i16;
        let jump_rel = (restore_exec_pos as i32 - (jump_join_pos as i32 + 1)) as i16;
        code.words[execz_pos] =
            0xBF80_0000 | (OP_S_CBRANCH_EXECZ << 16) | u32::from(execz_rel as u16);
        code.words[vccnz_pos] =
            0xBF80_0000 | (OP_S_CBRANCH_VCCNZ << 16) | u32::from(vccnz_rel as u16);
        code.words[jump_join_pos] = 0xBF82_0000 | u32::from(jump_rel as u16);

        let (layout, used) = two_table_layout();
        let native = build_compute_program(true, 8, layout, used, 0, [64, 1, 1], code.bytes());
        let prog = crate::ir::build(&native.code, true, native.vgprs).expect("W64 IR build");
        let st = crate::structure::structure(&prog).expect("structure");
        let res = crate::resource::track(&prog, &native.layout, native.stage, Some(&st))
            .expect("resource");
        let io = crate::io::raise(&prog, &native).expect("io");
        let empty_dxbc = crate::emit::container::build(&[]);
        let container = crate::dxbc::Container::parse(&empty_dxbc).expect("empty DXBC container");

        let val_path = Validator::default_path().expect("dxil.dll must resolve");
        let mut validator = Validator::load(Some(&val_path)).expect("dxil.dll must load");

        // 1. NVIDIA Wave32 (`1M` heap, uncapped loops): BOTH outer `execz` and inner `vccnz`
        //    must be widened so inactive lanes never fall into the scalar loop with empty EXEC.
        crate::emit::set_host_nvidia(true);
        crate::emit::set_host_max_wave(32);
        crate::emit::set_view_heap_limit(999_999);
        crate::emit::WIDENED.set(0);
        let mut nv = super::super::with_loop_limit(0, || {
            crate::emit::emit(&container, &native, &prog, &st, &io, &res)
        })
        .expect("split Wave64 guarded readfirstlane loop must widen and emit cleanly");
        assert!(
            crate::emit::WIDENED.get() >= 2,
            "both outer execz and inner vccnz branches must be widened (got {})",
            crate::emit::WIDENED.get()
        );
        validator
            .validate(&mut nv.dxil)
            .unwrap_or_else(|e| panic!("NVIDIA Wave32 dxil.dll failed: {e:?}"));

        // 2. AMD native Wave64 (`2M` heap, uncapped loops): must also translate and validate.
        crate::emit::set_host_nvidia(false);
        crate::emit::set_host_max_wave(64);
        crate::emit::set_view_heap_limit(2_097_151);
        let mut amd = super::super::with_loop_limit(0, || {
            crate::emit::emit(&container, &native, &prog, &st, &io, &res)
        })
        .expect("AMD native Wave64 shader must emit cleanly");
        validator
            .validate(&mut amd.dxil)
            .unwrap_or_else(|e| panic!("AMD Wave64 dxil.dll failed: {e:?}"));

        // Restore default host state for subsequent tests.
        crate::emit::set_host_nvidia(true);
        crate::emit::set_host_max_wave(32);
        crate::emit::set_view_heap_limit(999_999);
    }

    /// Regression test for AMD Wave64 compute shaders executing `Op::AddH` (16-bit float wave
    /// sum, e.g. `b22a16a178976e1b` & `a26a38d61f256901`) inside a divergent branch.
    /// Verifies native Wave64 (`2M` heap) records convergence needs, widens the enclosing branch,
    /// emits a native 64-lane FP16 butterfly reduction, and passes `dxil.dll` validation.
    #[test]
    fn wave64_native_half_sum_in_divergent_branch_recovers_and_validates() {
        use super::super::validator::Validator;
        let _host_guard = EmitHostTestGuard::lock();

        const REG_VCC: u32 = 106;
        const REG_EXEC: u32 = 126;
        const OP_S_MOV_B64: u32 = 0x04;
        const OP_S_AND_SAVEEXEC_B64: u32 = 0x24;
        const OP_S_OR_SAVEEXEC_B64: u32 = 0x25;
        const OP_S_OR_B64: u32 = 0x11;
        const OP_S_CBRANCH_EXECZ: u32 = 0x08;
        const OP_V_CMP_GT_U32: u8 = 0xC4;
        const OP_V_MOV_B32: u16 = 0x01;
        const OP_V_ADD_F16: u8 = 0x32;
        const VOP3_V_CNDMASK_B32: u16 = 0x101;
        const VOP3_V_READLANE_B32: u16 = 0x360;
        fn enc_sop1(op: u32, dst: u32, src0: u32) -> u32 {
            0xBE80_0000 | (dst << 16) | (op << 8) | src0
        }
        fn enc_sop2(op: u32, dst: u32, src0: u32, src1: u32) -> u32 {
            0x8000_0000 | (op << 23) | (dst << 16) | (src1 << 8) | src0
        }

        // Build body of divergent branch separately so `s_cbranch_execz` offset is exact.
        let mut body = Gfx10::default();
        body.word(enc_sop1(OP_S_OR_SAVEEXEC_B64, 6, 193)) // s[6:7] = exec; exec = -1
            .vop3(VOP3_V_CNDMASK_B32, 2, u16::from(ZERO), VGPR, 6); // v2 = masked(0, v0, s[6:7])
        for dist in [1u32, 2, 4, 8] {
            // `v_mov_b32 v3, v2 row_xmask:dist` + `v_add_f16 v2, v3, v2`
            body.word(0x7E00_02FA | (3 << 17))
                .word(0xFF01_6000 | (dist << 8) | 2)
                .vop2(OP_V_ADD_F16, 2, 2, VGPR + 3);
        }
        // Cross-row (distance 16) via `v_permlanex16_b32 v3, v2, 0, 0` + `v_add_f16 v2, v3, v2`
        body.word(0xD778_0000 | 3)
            .word(0x0201_0100 | 2)
            .vop2(OP_V_ADD_F16, 2, 2, VGPR + 3);
        // Cross-half (distance 32) via lane 0 + lane 32 readlane + `v_add_f16`
        body.vop3(VOP3_V_READLANE_B32, 12, VGPR + 2, 128, 0)
            .vop3(VOP3_V_READLANE_B32, 13, VGPR + 2, 128 + 32, 0)
            .vop1(OP_V_MOV_B32, 3, 13)
            .vop2(OP_V_ADD_F16, 2, 3, 12)
            .word(enc_sop1(OP_S_MOV_B64, REG_EXEC, 6)) // restore exec = s[6:7]
            .buffer_store_dword(2, 8, 0);

        let body_dwords = (body.bytes().len() / 4) as u32;
        let mut code = Gfx10::default();
        code.s_mov(5, ZERO)
            .s_load(0x02, 8, 4) // UAV descriptor in s[8..12]
            .vopc(OP_V_CMP_GT_U32, 0x84, 0) // vcc = (4 > v0)
            .word(enc_sop1(OP_S_AND_SAVEEXEC_B64, 0, REG_VCC))
            .word(0xBF80_0000 | (OP_S_CBRANCH_EXECZ << 16) | body_dwords);
        for chunk in body.bytes().chunks_exact(4) {
            code.word(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        code.word(enc_sop2(OP_S_OR_B64, REG_EXEC, REG_EXEC, 0))
            .s_endpgm();

        let (layout, used) = two_table_layout();
        let native = build_compute_program(true, 8, layout, used, 0, [64, 1, 1], code.bytes());
        let prog = crate::ir::build(&native.code, true, native.vgprs).expect("W64 IR build");
        let st = crate::structure::structure(&prog).expect("structure");
        let res = crate::resource::track(&prog, &native.layout, native.stage, Some(&st))
            .expect("resource");
        let io = crate::io::raise(&prog, &native).expect("io");
        let empty_dxbc = crate::emit::container::build(&[]);
        let container = crate::dxbc::Container::parse(&empty_dxbc).expect("empty DXBC container");

        let val_path = Validator::default_path().expect("dxil.dll must resolve");
        let mut validator = Validator::load(Some(&val_path)).expect("dxil.dll must load");

        // 1. AMD native Wave64 (`2M` heap) must recover via branch widening and validate.
        crate::emit::set_host_nvidia(false);
        crate::emit::set_host_max_wave(64);
        crate::emit::set_view_heap_limit(2_097_151);
        crate::emit::WIDENED.set(0);
        let mut amd = crate::emit::emit(&container, &native, &prog, &st, &io, &res)
            .expect("AMD Wave64 half_sum shader must recover cleanly");
        assert_eq!(amd.stage, crate::HwStage::Cs);
        assert!(
            crate::emit::WIDENED.get() > 0,
            "native Wave64 half_sum recovery must widen the enclosing divergent branch"
        );
        validator
            .validate(&mut amd.dxil)
            .unwrap_or_else(|e| panic!("AMD Wave64 half_sum dxil.dll failed: {e:?}"));

        // 2. NVIDIA Wave32 (`1M` heap) must also continue translating and validating cleanly.
        crate::emit::set_host_nvidia(true);
        crate::emit::set_host_max_wave(32);
        crate::emit::set_view_heap_limit(999_999);
        let mut nv = crate::emit::emit(&container, &native, &prog, &st, &io, &res)
            .expect("NVIDIA Wave32 half_sum shader must translate cleanly");
        validator
            .validate(&mut nv.dxil)
            .unwrap_or_else(|e| panic!("NVIDIA Wave32 half_sum dxil.dll failed: {e:?}"));
    }

    /// Regression test for single-wave Wave32 compute shaders (`group <= 32`, `lds > 0`,
    /// `s_barrier == 0`, mirroring `a3d1a26ad0c8c2cd` volumetric tile depth min-classifier):
    /// RDNA2 omits `s_barrier` because 32 lanes run in SIMD lockstep, but PC D3D12 / NVIDIA
    /// ITS requires `dx.op.barrier(80, 9)` between cross-lane LDS writes and reads.
    #[test]
    fn single_wave32_lds_synthesizes_raw_barrier_across_divergent_write() {
        use super::super::validator::Validator;
        let _host_guard = EmitHostTestGuard::lock();
        const OP_S_AND_SAVEEXEC_B32: u32 = 0x3C;
        const OP_S_MOV_B32: u32 = 0x03;
        const OP_S_CBRANCH_EXECZ: u32 = 8;
        const OP_V_CMP_GT_U32: u8 = 0xCC;
        const REG_EXEC_LO: u32 = 126;
        const REG_VCC_LO: u32 = 106;
        const ZERO: u8 = 128;

        let enc_sop1 = |op: u32, dst: u32, src0: u32| {
            0xBE80_0000 | ((dst & 0x7F) << 16) | ((op & 0xFF) << 8) | (src0 & 0xFF)
        };
        let ds_write_b32 = |addr_v: u32, data_v: u32| -> [u32; 2] {
            [0xD834_0000, (addr_v & 0xFF) | ((data_v & 0xFF) << 8)]
        };
        let ds_read_b32 = |dst_v: u32, addr_v: u32| -> [u32; 2] {
            [0xD8D8_0000, (addr_v & 0xFF) | ((dst_v & 0xFF) << 24)]
        };

        // Branch body: `if (v0 < 4) lds[v0 * 4] = v1;` (only 4 of 32 lanes write LDS)
        let mut body = Gfx10::default();
        let w = ds_write_b32(1, 2);
        body.word(w[0]).word(w[1]);
        let body_dwords = (body.bytes().len() / 4) as u32;

        let mut code = Gfx10::default();
        code.s_mov(5, ZERO)
            .s_load(0x02, 8, 4) // UAV descriptor in s[8..12]
            .vop2(0x18, 1, 0x82, 0) // v1 = v0 << 2 (byte addr)
            .vop1(0x01, 2, 0x81) // v2 = 1
            .vopc(OP_V_CMP_GT_U32, 0x84, 0) // vcc = (4 > v0)
            .word(enc_sop1(OP_S_AND_SAVEEXEC_B32, 0, REG_VCC_LO))
            .word(0xBF80_0000 | (OP_S_CBRANCH_EXECZ << 16) | body_dwords);
        for chunk in body.bytes().chunks_exact(4) {
            code.word(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let r = ds_read_b32(3, 1);
        code.word(enc_sop1(OP_S_MOV_B32, REG_EXEC_LO, 0)) // restore full 32-lane EXEC
            .word(r[0])
            .word(r[1]) // all 32 lanes read LDS with 0 source `s_barrier`
            .buffer_store_dword(3, 8, 0)
            .s_endpgm();

        let (layout, used) = two_table_layout();
        // `rsrc2` bits [23:15] = LDS size in 512-byte blocks (`1 << 15` = 512 B).
        let native =
            build_compute_program(false, 8, layout, used, 1 << 15, [2, 2, 8], code.bytes());
        let prog = crate::ir::build(&native.code, false, native.vgprs).expect("W32 IR build");
        let st = crate::structure::structure(&prog).expect("structure");
        let res = crate::resource::track(&prog, &native.layout, native.stage, Some(&st))
            .expect("resource");
        let io = crate::io::raise(&prog, &native).expect("io");
        let empty_dxbc = crate::emit::container::build(&[]);
        let container = crate::dxbc::Container::parse(&empty_dxbc).expect("empty DXBC container");

        let val_path = Validator::default_path().expect("dxil.dll must resolve");
        let mut validator = Validator::load(Some(&val_path)).expect("dxil.dll must load");

        for (label, nvidia, max_wave, heap_lim) in [
            ("NVIDIA Wave32 (1M)", true, 32u32, 999_999u32),
            ("AMD Wave64 (2M)", false, 64u32, 2_097_151u32),
        ] {
            crate::emit::set_host_nvidia(nvidia);
            crate::emit::set_host_max_wave(max_wave);
            crate::emit::set_view_heap_limit(heap_lim);
            let parts = super::Parts {
                p: &prog,
                st: &st,
                native: &native,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
                rts_samplers: vec![],
            };
            let lowered = super::lower(&parts).expect("lower W32 LDS shader");
            assert!(
                lowered.lds_meetings[0] >= 1,
                "{label}: expected >= 1 synthesized LDS barrier between divergent write and read, got {:?}",
                lowered.lds_meetings
            );
            let mut hs = crate::emit::emit(&container, &native, &prog, &st, &io, &res)
                .expect("emit W32 LDS shader");
            validator
                .validate(&mut hs.dxil)
                .unwrap_or_else(|e| panic!("{label} dxil.dll validation failed: {e:?}"));
        }
    }

    #[test]
    fn nv_mesh_ps_cbv_fix_offsets_root_cbv_row_by_user_zero_on_nvidia_only() {
        let _host_guard = EmitHostTestGuard::lock();
        let layout = vec![root_param(RootType::Descriptor, 2, 0, 0)];
        let used = vec![UsedResource {
            kind: ResourceType::Cbv,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }];
        let mut code = Gfx10::default();
        // Root CBV GPU VA sits in s[0:1]; build 4-dword descriptor in s[4..7] and read dword 0.
        code.s_mov(4, 0)
            .s_mov(5, 1)
            .s_mov(6, 193) // -1 (size)
            .s_mov(7, ZERO)
            .s_buffer_load_dword(8, 4)
            .vop1(0x001, 4, 8) // v4 = s8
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
            usage: 0xF,
            half: false,
        };
        let prog = shader_ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");

        // 1. NVIDIA plain (non-mesh) PS: default MeshOnly mode must NOT emit `USER_ZERO`.
        crate::emit::set_host_nvidia(true);
        crate::emit::set_host_max_wave(32);
        let mut nv_plain = run_lower_with(&native, &prog, vec![target0.clone()]);
        assert!(
            !nv_plain
                .user_data
                .iter()
                .any(|u| u.root == RootType::Other(crate::emit::USER_ZERO)),
            "NVIDIA non-mesh pixel shader must not emit USER_ZERO under default MeshOnly, got {:?}",
            nv_plain.user_data
        );
        validate_if_possible(&mut nv_plain.dxil, "NVIDIA plain PS DXIL must validate");

        // 2. NVIDIA mesh-paired PS: MUST pull `USER_ZERO` into `user_data` and validate.
        let mut nv_mesh =
            super::with_mesh_ps_paired(|| run_lower_with(&native, &prog, vec![target0.clone()]));
        assert!(
            nv_mesh
                .user_data
                .iter()
                .any(|u| u.root == RootType::Other(crate::emit::USER_ZERO)),
            "NVIDIA mesh-paired pixel shader with root CBV must request USER_ZERO, got {:?}",
            nv_mesh.user_data
        );
        validate_if_possible(
            &mut nv_mesh.dxil,
            "NVIDIA mesh PS USER_ZERO DXIL must validate",
        );

        // 3. AMD/non-NVIDIA (even mesh-paired): must NOT emit `USER_ZERO`, and still validate.
        crate::emit::set_host_nvidia(false);
        crate::emit::set_host_max_wave(64);
        let mut amd_out =
            super::with_mesh_ps_paired(|| run_lower_with(&native, &prog, vec![target0]));
        assert!(
            !amd_out
                .user_data
                .iter()
                .any(|u| u.root == RootType::Other(crate::emit::USER_ZERO)),
            "AMD pixel shader must not emit NVIDIA USER_ZERO, got {:?}",
            amd_out.user_data
        );
        validate_if_possible(&mut amd_out.dxil, "AMD PS root CBV DXIL must validate");
    }

    #[test]
    fn amd_rdna2_pixel_uniform_heap_index_forces_wave_read_lane_first_and_validates() {
        let _host_guard = EmitHostTestGuard::lock();
        // Pixel shader indexing ResourceDescriptorHeap[] via a uniform root constant (s0).
        let layout = vec![
            root_param(RootType::Constants, 1, 0, 0),
            root_param(RootType::ResourceHeap, 1, 2, 1),
        ];
        let mut code = Gfx10::default();
        // s_lshl_b32 s4, s0, 5 ; s_add_u32 s4, s2, s4 ; s_mov_b32 s5, 0
        // s_load_dwordx4 s[8..11], s[4..5], 0 ; s_buffer_load_dword s12, s[8..11], 0 ; exp mrt0.
        code.word(0x8E04_8500) // s_lshl_b32 s4, s0, 5
            .word(0x8004_0402) // s_add_u32 s4, s2, s4
            .s_mov(5, ZERO)
            .s_load(0x02, 8, 4) // s_load_dwordx4 s[8..11], s[4..5], 0
            .s_buffer_load_dword(12, 8)
            .vop1(0x001, 4, 12)
            .word(0xF800_180F)
            .word(0x0404_0404)
            .s_endpgm();
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout,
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
            usage: 0xF,
            half: false,
        };
        let prog = shader_ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");

        crate::emit::set_host_nvidia(false);
        crate::emit::set_host_amd_rdna2(true);
        crate::emit::set_host_max_wave(64);
        crate::emit::set_view_heap_limit(2_097_151);
        let mut amd = run_lower_with(&native, &prog, vec![target0]);
        assert!(
            count_dxil_calls(&amd.dxil, "dx.op.waveReadLaneFirst.i32") >= 1,
            "AMD RDNA 2 pixel shader must emit post-opt WaveReadLaneFirst before heap clamp"
        );
        validate_if_possible(&mut amd.dxil, "AMD RDNA 2 PS heap clamp DXIL must validate");
    }

    #[test]
    fn radv_0aa7934094794dbf_emits_4096_dword_groupshared_cache_and_validates() {
        let _host_guard = EmitHostTestGuard::lock();
        // Minimal synthetic compute shader matching `0aa7934094794dbf`'s exact table slots:
        // (0, 0) u11 (4-half init write), (0, 24) u5 (1-half read/write), (0, 56) b0 (offset 16 base).
        let layout = vec![
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 11,
                user_data: 4,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 24,
                sgprs: 1,
                base_register: 5,
                user_data: 4,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 56,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 0,
            },
        ];
        let used = vec![
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 11,
                stride: 4,
                dwords: 4,
                user_data: 4,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 24,
                lower_bound: 5,
                stride: 4,
                dwords: 4,
                user_data: 4,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Cbv,
                root: RootType::Table,
                table_offset_dwords: 56,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 0,
            },
        ];
        let mut code = Gfx10::default();
        // s[4:5] = table base (s5 = 0).
        // Load b0 desc (offset 224 = 56*4) -> s[12..15], u11 (offset 0) -> s[8..11], u5 (offset 96 = 24*4) -> s[16..19].
        // Read b0[16..24] -> s[20:21]; write u11[s21<<1 + v0], s_barrier, read u5[s21<<3 + v0], store u5.
        code.s_mov(5, ZERO)
            .word(0xF408_0302) // s_load_dwordx4 s[12..15], s[4:5], 224
            .word(0xFA00_00E0)
            .word(0xF408_0202) // s_load_dwordx4 s[8..11], s[4:5], 0
            .word(0xFA00_0000)
            .word(0xF408_0402) // s_load_dwordx4 s[16..19], s[4:5], 96
            .word(0xFA00_0060)
            .word(0xF424_0506) // s_buffer_load_dwordx2 s[20:21], s[12..15], 16
            .word(0xFA00_0010)
            .word(0x8E16_8115) // s_lshl_b32 s22, s21, 1
            .word(0x8E17_8315) // s_lshl_b32 s23, s21, 3
            .vop2(0x25, 1, 0, 22) // v1 = s22 + v0
            .vop2(0x25, 2, 0, 23) // v2 = s23 + v0
            .vop1(0x001, 4, u16::from(ZERO))
            .vop1(0x001, 5, u16::from(ZERO))
            // buffer_store_format_d16_xyzw v[4:5], v1, s[8..11], 0 idxen (MUBUF op 0x87)
            .word(0xE21C_2000)
            .word(0x8002_0401)
            .word(0xBF8A_0000) // s_barrier
            // buffer_load_format_d16_x v6, v2, s[16..19], 0 idxen (MUBUF op 0x80)
            .word(0xE200_2000)
            .word(0x8004_0602)
            // buffer_store_format_d16_xyzw v[6:7], v2, s[16..19], 0 idxen (MUBUF op 0x87)
            .word(0xE21C_2000)
            .word(0x8004_0602)
            .s_endpgm();
        let native = build_compute_program(true, 8, layout, used, 0, [1024, 1, 1], code.bytes());
        let prog = shader_ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let _hash_guard = crate::emit::by_hash::enter_hash(0x0aa7_9340_9479_4dbf);

        // 1. AMD/RADV Wave64: MUST allocate 4,096-dword (16,384 B) groupshared cache and validate.
        crate::emit::set_host_nvidia(false);
        crate::emit::set_host_radv(true);
        crate::emit::set_host_max_wave(64);
        crate::emit::set_view_heap_limit(2_097_151);
        let mut radv = run_lower_with(&native, &prog, Vec::new());
        assert_eq!(
            radv.lds_allocated_bytes,
            4096 * 4,
            "RADV 0aa7934094794dbf must reserve 16 KiB (4,096 dwords) groupshared cache"
        );
        validate_if_possible(&mut radv.dxil, "RADV 0aa7934094794dbf DXIL must validate");

        // 2. NVIDIA Wave32 (RADV off): MUST keep 0 LDS allocation and validate cleanly.
        crate::emit::set_host_nvidia(true);
        crate::emit::set_host_radv(false);
        crate::emit::set_host_max_wave(32);
        crate::emit::set_view_heap_limit(999_999);
        let mut nv = run_lower_with(&native, &prog, Vec::new());
        assert_eq!(
            nv.lds_allocated_bytes, 0,
            "NVIDIA must not allocate RADV anim cache LDS"
        );
        validate_if_possible(&mut nv.dxil, "NVIDIA 0aa7934094794dbf DXIL must validate");
    }

    #[test]
    fn c41_paired_mesh_trim_and_fold_mesh_wave32_end_to_end() {
        let _host_guard = EmitHostTestGuard::lock();
        // 128-thread LDS-free mesh shader exporting SV_Position (row 0) + TEXCOORD0 (row 1) +
        // TEXCOORD1 (row 2). When paired with a depth-only PixelInputMask, TEXCOORD0/1 are
        // trimmed; on Wave32, `[128,1,1]` folds to `[32,1,1]`; on Wave64 AMD, `[128,1,1]` stays!
        let mut code = Gfx10::default();
        code.vop1(0x001, 4, u16::from(ZERO))
            .word(0xF800_10CF) // exp pos0 v4, v4, v4, v4 done
            .word(0x0404_0404)
            .word(0xF800_020F) // exp param0 v4, v4, v4, v4
            .word(0x0404_0404)
            .word(0xF800_021F) // exp param1 v4, v4, v4, v4
            .word(0x0404_0404)
            .s_endpgm();
        let make_elem = |name: &str, index: u32, kind: u8, row: u32| super::SigElement {
            name: name.into(),
            index,
            kind,
            comp: 9,
            interp: if kind == 3 { 4 } else { 2 },
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        };
        let outputs = vec![
            make_elem("SV_Position", 0, 3, 0),
            make_elem("TEXCOORD", 0, 0, 1),
            make_elem("TEXCOORD", 1, 0, 2),
        ];
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(MeshIo {
                threads: 128,
                lds_bytes: 0,
                max_vertices: 128,
                max_primitives: 64,
                topology: 2,
                clip_cntl: 0,
                outputs: vec![
                    crate::native::VsOutput {
                        usage: crate::native::Usage::Generic,
                        row: 1,
                        param: 0,
                        fp16: false,
                        pack2: false,
                    },
                    crate::native::VsOutput {
                        usage: crate::native::Usage::Generic,
                        row: 2,
                        param: 1,
                        fp16: false,
                        pack2: false,
                    },
                ],
            }),
            code: code.bytes(),
        };
        let prog = shader_ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let depth_only_mask = crate::emit::PixelInputMask::default();

        // 1. NVIDIA Wave32: folds `[128,1,1] -> [32,1,1]` AND trims TEXCOORD0/1!
        crate::emit::set_host_nvidia(true);
        crate::emit::set_host_max_wave(32);
        let (mut nv_mesh, nv_threads) = crate::emit::shader::capturing_threads(|| {
            super::with_mesh_trim(depth_only_mask.clone(), || {
                run_lower_with(&native, &prog, outputs.clone())
            })
        });
        assert_eq!(
            nv_threads,
            Some([32, 1, 1]),
            "Wave32 host must fold 128-thread LDS-free mesh shader to [32,1,1]"
        );
        assert_eq!(
            count_dxil_calls(&nv_mesh.dxil, "dx.op.storeVertexOutput.f32"),
            4,
            "depth-only PixelInputMask must trim TEXCOORD0/1 leaving only SV_Position (4 comps)"
        );
        validate_if_possible(&mut nv_mesh.dxil, "NV Wave32 trimmed+folded mesh DXIL");

        // 2. AMD Wave64: MUST NOT fold `[128,1,1]`, still trims TEXCOORD0/1 cleanly!
        crate::emit::set_host_nvidia(false);
        crate::emit::set_host_max_wave(64);
        let (mut amd_mesh, amd_threads) = crate::emit::shader::capturing_threads(|| {
            super::with_mesh_trim(depth_only_mask, || run_lower_with(&native, &prog, outputs))
        });
        assert_eq!(
            amd_threads,
            Some([128, 1, 1]),
            "Wave64 AMD host must strictly skip fold_mesh_wave32"
        );
        assert_eq!(
            count_dxil_calls(&amd_mesh.dxil, "dx.op.storeVertexOutput.f32"),
            4,
            "AMD trimmed mesh must also drop unused TEXCOORD0/1"
        );
        validate_if_possible(&mut amd_mesh.dxil, "AMD Wave64 trimmed mesh DXIL");
    }

    #[test]
    fn intel_arc_sub32_wave_pins_compute_wave32_skips_mesh_fold_and_validates_1m_and_2m() {
        let _host_lock = EmitHostTestGuard::lock();
        let read_psv_waves_and_threads = |dxil: &[u8]| -> ((u32, u32), [u32; 3]) {
            let container = crate::dxbc::Container::parse(dxil).expect("valid DXBC");
            let psv = container
                .part(crate::dxbc::FourCC::PSV0)
                .expect("PSV0")
                .data;
            let min = u32::from_le_bytes(psv[20..24].try_into().unwrap());
            let max = u32::from_le_bytes(psv[24..28].try_into().unwrap());
            let tx = u32::from_le_bytes(psv[40..44].try_into().unwrap());
            let ty = u32::from_le_bytes(psv[44..48].try_into().unwrap());
            let tz = u32::from_le_bytes(psv[48..52].try_into().unwrap());
            ((min, max), [tx, ty, tz])
        };

        // 1. Minimal 2D `[8, 8, 1]` and 1D `[64, 1, 1]` compute shaders with `needs_width == false`
        //    (no console cross-lane ops, no LDS): NVIDIA (`32..32`) and AMD (`32..64`) keep
        //    `wave_size == None`, while Intel Arc Battlemage (`16..32`) and Alchemist (`8..32`)
        //    pin `WaveSize(32)` and pass real `dxil.dll` validation on both 1M & 2M view heaps!
        for threads in [[64, 1, 1], [8, 8, 1]] {
            let mut cs_code = Gfx10::default();
            cs_code
                .vop1(0x001, 2, VGPR) // v_mov_b32 v2, v0 (reads threadId.x)
                .s_endpgm();
            let cs_native = NativeProgram {
                stage: HwStage::Cs,
                wave64: true,
                vgprs: 4,
                layout: Vec::new(),
                used: Vec::new(),
                io: StageIo::Cs(crate::native::ComputeIo { rsrc2: 0, threads }),
                code: cs_code.bytes(),
            };
            let cs_prog =
                shader_ir::build(&cs_native.code, cs_native.wave64, cs_native.vgprs).unwrap();

            // NVIDIA (min=32, max=32): no-op, wave_size stays None.
            crate::emit::set_host_nvidia(true);
            crate::emit::set_host_min_wave(32);
            crate::emit::set_host_max_wave(32);
            assert!(!crate::emit::host_needs_wave32_pin());
            let mut nv_cs = run_lower_with(&cs_native, &cs_prog, Vec::new());
            assert_eq!(nv_cs.wave_size, None, "NVIDIA must leave wave_size None");
            assert_eq!(
                read_psv_waves_and_threads(&nv_cs.dxil),
                ((0, u32::MAX), threads)
            );
            validate_if_possible(&mut nv_cs.dxil, "NVIDIA CS wave_size None");

            // AMD (min=32, max=64): no-op, wave_size stays None.
            crate::emit::set_host_nvidia(false);
            crate::emit::set_host_min_wave(32);
            crate::emit::set_host_max_wave(64);
            assert!(!crate::emit::host_needs_wave32_pin());
            let mut amd_cs = run_lower_with(&cs_native, &cs_prog, Vec::new());
            assert_eq!(amd_cs.wave_size, None, "AMD must leave wave_size None");
            assert_eq!(
                read_psv_waves_and_threads(&amd_cs.dxil),
                ((0, u32::MAX), threads)
            );
            validate_if_possible(&mut amd_cs.dxil, "AMD CS wave_size None");

            // Intel Arc Battlemage (`16..32`) and Alchemist (`8..32`), across both 1M & 2M heaps.
            for min_wave in [16u32, 8u32] {
                for view_limit in [999_999u32, 2_097_151u32] {
                    crate::emit::set_host_nvidia(false);
                    crate::emit::set_host_min_wave(min_wave);
                    crate::emit::set_host_max_wave(32);
                    crate::emit::set_view_heap_limit(view_limit);
                    assert!(crate::emit::host_needs_wave32_pin());
                    let mut arc_cs = run_lower_with(&cs_native, &cs_prog, Vec::new());
                    assert_eq!(
                        arc_cs.wave_size,
                        Some(32),
                        "Intel Arc min={min_wave} must pin CS WaveSize(32) for {threads:?}"
                    );
                    assert_eq!(
                        read_psv_waves_and_threads(&arc_cs.dxil),
                        ((32, 32), [64, 1, 1]),
                        "PSV0 must encode WaveSizeMin=32, WaveSizeMax=32 and flattened [64, 1, 1]"
                    );
                    validate_if_possible(&mut arc_cs.dxil, "Intel Arc pinned WaveSize(32) CS DXIL");
                }
            }
        }

        // 2. Mesh shader (`ms_6_6`, `[128, 1, 1]`): SM 6.6 forbids `WaveSize` on `ms_6_6`, so
        //    Intel Arc (`min=16, max=32`) must keep `wave_size == None`, skip `c41_fold_mesh_wave32`
        //    (preserving `[128, 1, 1]`), and pass real `dxil.dll` validation on both 1M & 2M heaps!
        let mut ms_code = Gfx10::default();
        ms_code
            .vop3(0x365, 0, 0xC1, 0x80, 0)
            .vop3(0x366, 0, 0xC1, VGPR, 0)
            .vop1(0x001, 1, u16::from(ZERO))
            .word(0xF800_0941)
            .word(0x0000_0001)
            .word(0xF800_08CF)
            .word(0x0101_0101)
            .s_endpgm();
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
        let ms_native = NativeProgram {
            stage: HwStage::Ms,
            wave64: true,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(MeshIo {
                clip_cntl: 0,
                threads: 128,
                max_vertices: 128,
                max_primitives: 128,
                topology: 2,
                lds_bytes: 0,
                outputs: Vec::new(),
            }),
            code: ms_code.bytes(),
        };
        let ms_prog = shader_ir::build(&ms_native.code, ms_native.wave64, ms_native.vgprs).unwrap();

        for view_limit in [999_999u32, 2_097_151u32] {
            crate::emit::set_host_nvidia(false);
            crate::emit::set_host_min_wave(16);
            crate::emit::set_host_max_wave(32);
            crate::emit::set_view_heap_limit(view_limit);
            let (mut arc_ms, ms_threads) = crate::emit::shader::capturing_threads(|| {
                run_lower_with(&ms_native, &ms_prog, vec![pos0.clone()])
            });
            assert_eq!(
                arc_ms.wave_size, None,
                "SM 6.6 ms_6_6 must not declare WaveSize metadata"
            );
            assert_eq!(
                ms_threads,
                Some([128, 1, 1]),
                "Intel Arc sub-32 wave host must skip fold_mesh_wave32"
            );
            assert_eq!(
                read_psv_waves_and_threads(&arc_ms.dxil),
                ((0, u32::MAX), [128, 1, 1])
            );
            validate_if_possible(&mut arc_ms.dxil, "Intel Arc MS DXIL");
        }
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
            let len = if roll.is_multiple_of(64) {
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
