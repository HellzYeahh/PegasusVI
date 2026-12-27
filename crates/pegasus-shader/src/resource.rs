//! Resource tracking (decision 0003): where each descriptor a program uses
//! comes from, in terms of the root signature.
//!
//! Root parameters arrive in user SGPRs ([`RootParam`]): a descriptor table
//! as the 32-bit heap address of its range (the code sets the high half to
//! 0), a root descriptor as a 64-bit buffer address, root constants as
//! themselves. A root signature with dynamic resources (SM 6.6) adds the
//! 32-bit base addresses of both heaps; a descriptor is then loaded from
//! one of them at an index the code computes (from a root constant, say). The code loads table descriptors from heap memory with
//! `s_load_dword*`, and builds a buffer descriptor around a root
//! descriptor's address itself. Each descriptor operand and each scalar
//! memory address is traced through the SSA values back to those
//! parameters, by data flow: copies, phis that agree, and additions.

use std::collections::{HashMap, HashSet};

use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand, Valu};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value};
use crate::native::{HwStage, RootParam, RootType};
use crate::structure::{Bool, LaneExit, Meets, Structured};

/// An instruction: block and index in [`crate::ir::Block::insts`].
pub type Site = (usize, usize);

/// A byte address: a root parameter's, plus a constant and at most one
/// value the program computes (an index times a stride, say).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Address {
    /// Index into the layout, or [`CODE`].
    pub param: usize,
    /// Added modulo 2^32 (with carry into the high half of a root
    /// descriptor's address).
    pub offset: u32,
    pub dynamic: Option<Value>,
}

/// [`Address::param`] of the program's own code: a constant table the
/// compiler appends after the code and reads through `s_getpc_b64`; the
/// offset is then the byte offset in the code.
pub const CODE: usize = usize::MAX;

/// [`Address::param`] of title memory at an address no root parameter
/// gives: one the code computes from root constants, reads out of a
/// descriptor or loads from other memory (compute programs only: the
/// ray-tracing structure builder and the programs that walk its
/// structures). Offset and computed term are not used: lowering takes the
/// 64-bit address from the instruction's operands.
pub const MEMORY: usize = usize::MAX - 1;

// Only an unresolved base may use compute's raw-memory path. Malformed
// operands and failed address proofs always remain errors, independent
// of the text used for diagnostics.
#[derive(Debug)]
enum AddressError {
    Unresolved(&'static str),
    Invalid(&'static str),
}

impl AddressError {
    fn message(self) -> &'static str {
        match self {
            Self::Unresolved(why) | Self::Invalid(why) => why,
        }
    }

    fn for_access(self, stage: HwStage) -> Result<Address, &'static str> {
        match (stage, self) {
            (HwStage::Cs, Self::Unresolved(_)) => Ok(Address {
                param: MEMORY,
                offset: 0,
                dynamic: None,
            }),
            (_, other) => Err(other.message()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    /// Dwords `first..` of what the scalar load at `load` reads (see
    /// [`Resources::scalar`] for its address).
    Loaded { load: Site, first: u8 },
    /// A buffer descriptor built around an address: `bits` OR-ed into
    /// dword 1 (stride, swizzle), dwords 2 and 3 as given.
    Built {
        address: Address,
        bits: u32,
        words: [u32; 2],
    },
    /// Fixed in the code (an immediate sampler, say).
    Constant(Vec<u32>),
    /// Static sampler delivered directly in 4 user SGPRs via `RootType::ImmediateSampler`
    /// (defined by the container's `RTS0` static sampler table).
    ImmediateSampler { base_register: u32, slot: u8 },
    /// Chosen by control flow: one source per predecessor of `block`, in
    /// [`crate::ir::Block::preds`] order.
    Phi { block: usize, args: Vec<Source> },
    /// Chosen by SCC (`scc`, the value an `s_cselect` or `s_cmov` of each
    /// dword reads): the source when it is set, then when it is clear.
    Select { scc: Value, args: Vec<Source> },
    /// Dwords `first..` of what the vector load at `load` (`global_load_*`)
    /// reads, each lane at its own address (see [`Resources::scalar`]); the
    /// dwords past that load come from loads of the bytes that follow. A
    /// descriptor that differs between lanes.
    Fetched { load: Site, first: u8 },
    /// Picked per lane by `v_cndmask_b32` reading the lane mask whose low
    /// dword is `mask`: the source where the lane's bit is set, then where it
    /// is clear.
    Lanes { mask: Value, args: Vec<Source> },
    /// Per-lane dwords chosen by control flow (VGPRs joined where lanes
    /// that took different paths meet): one source per predecessor of
    /// `block`, in [`crate::ir::Block::preds`] order, `None` on an edge no
    /// lane that accesses the descriptor takes. A descriptor that differs
    /// between lanes.
    LanePhi {
        block: usize,
        args: Vec<Option<Source>>,
    },
}

impl Source {
    /// Terminal sources in predecessor or set/clear order. Infeasible
    /// lane edges contribute no leaves.
    pub fn leaves(&self) -> Vec<&Source> {
        let mut pending = vec![self];
        let mut result = Vec::new();
        while let Some(node) = pending.pop() {
            match node {
                Self::LanePhi { args, .. } => pending.extend(args.iter().rev().flatten()),
                Self::Phi { args, .. } | Self::Select { args, .. } | Self::Lanes { args, .. } => {
                    pending.extend(args.iter().rev())
                }
                _ => result.push(node),
            }
        }
        result
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Image, buffer or `s_buffer_load` resource.
    Resource,
    Sampler,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Descriptor {
    pub site: Site,
    pub role: Role,
    pub source: Source,
}

/// A view-heap descriptor whose byte address can be evaluated when binding
/// the draw, using a table base and a root constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootIndexedView {
    pub table_slot: u8,
    pub constant_slot: u8,
    pub constant_dword: u32,
    pub byte_offset: u32,
    pub shift: u8,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Resources {
    /// Every scalar memory access by address (`s_load_*`, `s_store_*`), and
    /// every global memory access (`global_*`, the dynamic term per lane).
    pub scalar: Vec<(Site, Address)>,
    pub descriptors: Vec<Descriptor>,
    /// Direct descriptor sources with a draw-evaluable index.
    pub root_indexed_views: Vec<RootIndexedView>,
    /// User SGPRs holding root parameters: value on entry, layout index,
    /// dword within the parameter.
    pub params: Vec<(Value, usize, u32)>,
    /// Scalar loads of one descriptor the code keeps per lane in VGPRs
    /// ([`Tracer::lane_copies`]): they read one address, so their dwords
    /// stand in for each other.
    pub lane_copied: Vec<Site>,
    pub waterfall: Waterfall,
    /// Every `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`: where
    /// its nodes are.
    pub bvh: Vec<(Site, BvhNodes)>,
}

/// Where a ray-tracing node test ([`crate::bvh`]) reads its nodes. Its
/// descriptor operand names a range of memory, not a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BvhNodes {
    /// A buffer of the host: the descriptor is loaded from a table (it is
    /// among [`Resources::descriptors`]), and node pointers count from the
    /// buffer's start. Its flags are not known to the shader: boxes are
    /// sorted and triangles return barycentrics, as every descriptor
    /// the title builds asks.
    Resource,
    /// Title memory by address: the code makes the descriptor from numbers
    /// (the title: the whole address space, or one structure's address in
    /// dword 0). Dwords 1 and 3, which hold its flags.
    Memory { word1: u32, word3: u32 },
}

/// Waterfall loops over descriptors that differ between lanes: each pass
/// reads the first active lane's descriptor with `v_readfirstlane_b32`,
/// compares it with every lane's own (`v_cmp_eq`), and runs the access with
/// the lanes that match. Their accesses take each lane's own descriptor
/// ([`Source::Fetched`], [`Source::Lanes`]), so the first lane's dwords are
/// each lane's own too: the compares hold in every lane and one pass serves
/// all lanes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Waterfall {
    /// The compares, true in every lane.
    pub compares: Vec<Site>,
    /// The `v_readfirstlane_b32` results they compare, each the lane's own
    /// source dword.
    pub reads: Vec<Value>,
    /// Descriptor loads at a table offset among `reads` (the console
    /// compiler's form): each lane loads its own entry.
    pub loads: Vec<Site>,
}

/// Traces every descriptor and scalar address of `p`, which runs as
/// `stage`, to the root parameters in `layout`. Fails on the first one it
/// cannot trace. `lanes`, `p` as one lane runs it, tells which paths the
/// lanes that access a per-lane descriptor took and which writes they ran;
/// without it, per-lane descriptors chosen by control flow are refused and
/// per-lane writes are taken to run in every lane.
pub fn track(
    p: &Program,
    layout: &[RootParam],
    stage: HwStage,
    lanes: Option<&Structured>,
) -> Result<Resources, ShaderError> {
    let _span = pegasus_tracy::zone!("pegasus::shader::resource_track");
    let tracer = Tracer::new(p, layout, stage, lanes)?;
    let mut out = Resources::default();
    for &(reg, v) in &p.inputs {
        if let Some((param, word)) = tracer.param_of(reg) {
            out.params.push((v, param, word));
        }
    }
    let mut required = Vec::new();
    let mut optional = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        tracer.set_block(Some(b));
        let mut batch = BlockAccesses::default();
        for (i, inst) in block.insts.iter().enumerate() {
            tracer
                .record((b, i), inst, &mut out, &mut batch)
                .map_err(|what| ShaderError::Unsupported {
                    offset: inst.machine.offset,
                    what,
                })?;
        }
        if !batch.descriptors.reads.is_empty() {
            required.push((b, batch.descriptors))
        }
        if !batch.offsets.reads.is_empty() {
            optional.push((b, batch.offsets))
        }
    }
    tracer.set_block(None);
    // Preserve diagnostic priority: finish tracing all operands before
    // proving loops. Scalar offsets can legally stay uniform if unproven.
    let Some(lanes) = lanes else { return Ok(out) };
    for (block, batch) in required {
        tracer
            .waterfall(lanes, block, &batch, &mut out.waterfall)
            .map_err(|what| ShaderError::Unsupported {
                offset: tracer.inst((block, batch.accesses[0])).machine.offset,
                what,
            })?;
    }
    for (block, batch) in optional {
        if tracer
            .waterfall(lanes, block, &batch, &mut out.waterfall)
            .is_ok()
        {
            out.waterfall.loads.extend(batch.loads);
        }
    }
    // Candidate bodies of substituted ray-query sites de-scalarize bare
    // non-waterfall `v_readfirstlane_b32` ops into lane-private values and
    // force `NonUniformResourceIndex` on their downstream dynamic `s_load_*`.
    if let Some(active) = p.ray_sites.as_deref() {
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                let off = inst.machine.offset;
                if active.is_descalarized_read(off) && inst.name() == "v_readfirstlane_b32" {
                    for &(_, val) in &inst.writes {
                        if !out.waterfall.reads.contains(&val) {
                            out.waterfall.reads.push(val);
                        }
                    }
                }
                if active.is_nonuniform_load(off) && matches!(inst.fields, Fields::Smem { .. }) {
                    let site = (b, i);
                    if !out.waterfall.loads.contains(&site) {
                        out.waterfall.loads.push(site);
                    }
                }
            }
        }
    }
    let mut copies = tracer.lane_copied.take();
    copies.sort_unstable();
    copies.dedup();
    out.lane_copied = copies;
    for descriptor in &out.descriptors {
        if let Some(view) = tracer.root_indexed_view(descriptor, &out.scalar) {
            out.root_indexed_views.push(view);
        }
    }
    Ok(out)
}

#[derive(Default)]
struct BlockAccesses {
    descriptors: ProofInputs,
    offsets: ProofInputs,
}

#[derive(Default)]
struct ProofInputs {
    accesses: Vec<usize>,
    reads: Vec<Value>,
    loads: Vec<Site>,
}

impl ProofInputs {
    fn add(&mut self, index: usize, read: Value) {
        if self.accesses.last() != Some(&index) {
            self.accesses.push(index)
        }
        self.reads.push(read);
    }
}

impl Tracer<'_> {
    fn record(
        &self,
        site: Site,
        inst: &Inst,
        out: &mut Resources,
        batch: &mut BlockAccesses,
    ) -> Result<(), &'static str> {
        let opcode = inst.name();
        let mut operand = |op: &Operand, role: Role| -> Result<(), &'static str> {
            let (source, reads) = self.descriptor(inst, op, site)?;
            if self.lanes.is_some() {
                for v in reads {
                    // Substituted ray sites already carry lane-private reads.
                    if let Some(active) = self.p.ray_sites.as_deref()
                        && self
                            .def(v)
                            .is_some_and(|d| active.is_descalarized_read(d.machine.offset))
                    {
                        continue;
                    }
                    batch.descriptors.add(site.1, v);
                }
                if let Source::Loaded { load, .. } = source
                    && scalar_at(&out.scalar, load).is_some()
                    && let Some(read) = self.first_lane_offset(load)
                {
                    batch.offsets.add(site.1, read);
                    batch.offsets.loads.push(load);
                }
            }
            out.descriptors.push(Descriptor { site, role, source });
            Ok(())
        };
        match &inst.fields {
            Fields::Image { rsrc, sampler, .. } => {
                if opcode.starts_with("image_bvh") {
                    let nodes = if let Some(memory) = self.bvh_memory(inst, rsrc) {
                        memory
                    } else {
                        operand(rsrc, Role::Resource)?;
                        BvhNodes::Resource
                    };
                    out.bvh.push((site, nodes));
                } else {
                    operand(rsrc, Role::Resource)?;
                    if let Some(s) = sampler {
                        operand(s, Role::Sampler)?;
                    }
                }
            }
            Fields::Buffer { rsrc, .. } if !opcode.ends_with("_inv") => {
                operand(rsrc, Role::Resource)?
            }
            Fields::Smem { base, .. } if opcode.starts_with("s_buffer_") => {
                operand(base, Role::Resource)?
            }
            Fields::Smem { .. } if opcode.contains("_load_") || opcode.contains("_store_") => {
                let a = self
                    .scalar_address(inst, IndexMode::LaneAddress)
                    .or_else(|e| e.for_access(self.stage))?;
                out.scalar.push((site, a));
            }
            Fields::Flat { .. } if opcode.starts_with("global_") => {
                let a = self
                    .global_address(inst)
                    .or_else(|e| e.for_access(self.stage))?;
                out.scalar.push((site, a));
            }
            _ => {}
        }
        Ok(())
    }

    // A BVH backed by title memory supplies literal flag words. All
    // other node descriptors use the ordinary host resource path.
    fn bvh_memory(&self, i: &Inst, op: &Operand) -> Option<BvhNodes> {
        let Operand::Scalar { code, dwords } = *op else {
            return None;
        };
        if dwords < 4 {
            return None;
        }
        let bits = |n| match self.origin(i.read(Reg::S(code.checked_add(n)?))?) {
            Term::Const(bits) => Some(bits),
            _ => None,
        };
        let (word1, word3) = (bits(1)?, bits(3)?);
        (word3 >> 28 == crate::bvh::DESCRIPTOR_TYPE).then_some(BvhNodes::Memory { word1, word3 })
    }
}

// Sites are appended in program order, including the prefix available
// while tracing a descriptor.
fn scalar_at(scalar: &[(Site, Address)], site: Site) -> Option<Address> {
    scalar
        .binary_search_by_key(&site, |row| row.0)
        .ok()
        .map(|i| scalar[i].1)
}

/// A dword after copy propagation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Term {
    Const(u32),
    Value(Value),
}

/// A 32-bit sum: optional root parameter (as its first dword), constant,
/// optional computed term.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct Sum {
    base: Option<Value>,
    offset: u32,
    dynamic: Option<Value>,
}

impl Sum {
    fn immediate(offset: u32) -> Self {
        Self {
            offset,
            ..Self::default()
        }
    }

    fn computed(v: Value) -> Self {
        Self {
            dynamic: Some(v),
            ..Self::default()
        }
    }

    // Keep the complete subexpression when splitting it would need more
    // than one base or index. Losing either addend would change the address.
    fn combine(self, rhs: Self, result: Value) -> Self {
        match (self.base.zip(rhs.base), self.dynamic.zip(rhs.dynamic)) {
            (None, None) => Self {
                base: self.base.or(rhs.base),
                dynamic: self.dynamic.or(rhs.dynamic),
                offset: self.offset.wrapping_add(rhs.offset),
            },
            _ => Self::computed(result),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IndexMode {
    LaneAddress,
    ScalarRead,
}

// Cached separately because a waterfall proof needs the scalar read's SSA
// identity, while address comparison needs the index before scalarization.
#[derive(Default)]
struct Sums {
    by_lane: HashMap<Value, Option<Sum>>,
    by_read: HashMap<Value, Option<Sum>>,
}

impl Term {
    /// Stop at a constant, an unresolved step, or the caller's depth limit.
    fn follow(mut self, limit: usize, mut step: impl FnMut(Value) -> Option<Self>) -> Self {
        for _ in 0..limit {
            let Some(next) = self.value().and_then(&mut step) else {
                break;
            };
            self = next;
        }
        self
    }

    fn value(self) -> Option<Value> {
        match self {
            Self::Value(v) => Some(v),
            _ => None,
        }
    }
}

// Each SSA value has at most one producer. Gaps are possible after IR pruning.
#[derive(Clone, Copy, Default)]
enum Producer {
    #[default]
    Missing,
    Entry(Reg),
    Join(Site),
    Write(Site),
}

struct Tracer<'a> {
    p: &'a Program,
    layout: &'a [RootParam],
    stage: HwStage,
    producer: Vec<Producer>,
    // SGPR code to layout index and dword. Earlier table ranges win.
    registers: Vec<Option<(usize, u32)>>,
    origin: Vec<Term>,
    /// See [`Resources::lane_copied`].
    lane_copied: std::cell::RefCell<Vec<Site>>,
    lanes: Option<&'a Structured>,
    sums: std::cell::RefCell<Sums>,
    /// What the conditions asked of `lanes` so far came down to: the proofs
    /// of one program ask about the same blocks and masks again and again.
    meets: std::cell::RefCell<Meets>,
    /// Reverse-postorder index per block.
    rpo: Vec<usize>,
    /// Active block and optional EXEC guard for the access currently being traced.
    cursor: std::cell::Cell<TraceCursor>,
}

/// Interior-mutable location context while tracing a single resource access.
#[derive(Clone, Copy, Default)]
struct TraceCursor {
    block: Option<usize>,
    guard: Option<Bool>,
}

/// What lanes are known to satisfy: each [`Bool`] where its flag is set,
/// its negation where not.
type Known = Vec<(Bool, bool)>;

// Recursive probes may add facts for an arm, including probes that fail.
// Restore the parent's facts before the caller handles the result.
fn scoped<T>(known: &mut Known, probe: impl FnOnce(&mut Known) -> T) -> T {
    let mark = known.len();
    let result = probe(known);
    known.truncate(mark);
    result
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Domain {
    Uniform,
    PerLane,
}

// Both control-flow joins and conditional moves expand the output tree.
// Pass the path by value so a failed arm cannot leak into its sibling.
#[derive(Clone, Copy, Default)]
struct DescriptorPath {
    depth: usize,
    blocks: [Option<usize>; MAX_JOINS],
}

impl DescriptorPath {
    fn descend(mut self, block: Option<usize>) -> Result<Self, &'static str> {
        let next = self
            .blocks
            .get_mut(self.depth)
            .ok_or("a descriptor joined too often")?;
        *next = block;
        self.depth += 1;
        Ok(self)
    }
}

struct Choice {
    condition: Value,
    alternatives: [Term; 2],
}

const MAX_ROUNDS: usize = 64;
const MAX_JOINS: usize = 8;
/// VGPR values followed for one dword of a descriptor kept per lane.
const MAX_COPIES: usize = 64;

impl<'a> Tracer<'a> {
    fn new(
        p: &'a Program,
        layout: &'a [RootParam],
        stage: HwStage,
        lanes: Option<&'a Structured>,
    ) -> Result<Self, ShaderError> {
        let mut producer = Vec::new();
        let mut record = |Value(id), kind| {
            let index = id as usize;
            if producer.len() <= index {
                producer.resize(index + 1, Producer::Missing);
            }
            producer[index] = kind;
        };
        for &(r, v) in &p.inputs {
            record(v, Producer::Entry(r));
        }
        for (b, crate::ir::Block { phis, insts, .. }) in p.blocks.iter().enumerate() {
            let joins = phis
                .iter()
                .enumerate()
                .map(|(i, phi)| (phi.value, Producer::Join((b, i))));
            let writes = insts.iter().enumerate().flat_map(|(i, inst)| {
                inst.writes
                    .iter()
                    .map(move |&(_, v)| (v, Producer::Write((b, i))))
            });
            for (value, kind) in joins.chain(writes) {
                record(value, kind);
            }
        }
        let order = if p.blocks.is_empty() {
            Vec::new()
        } else {
            crate::ir::reverse_postorder(&p.blocks)
        };
        let rpo = crate::ir::traversal_ranks(p.blocks.len(), &order);
        let mut registers = Vec::new();
        for (index, root) in layout.iter().enumerate() {
            let first = usize::from(stage.user_sgpr(0)) + usize::from(root.user_data);
            let end = first.saturating_add(root.sgprs as usize).min(256);
            if end <= first {
                continue;
            }
            if registers.len() < end {
                registers.resize(end, None)
            }
            for (offset, entry) in registers[first..end].iter_mut().enumerate() {
                entry.get_or_insert((index, offset as u32));
            }
        }
        let mut tracer = Self {
            registers,
            producer,
            p,
            layout,
            stage,
            lanes,
            rpo,
            origin: Vec::new(),
            cursor: Default::default(),
            meets: Default::default(),
            lane_copied: Default::default(),
            sums: Default::default(),
        };
        let mut facts = vec![None; tracer.producer.len()];
        for &(_, v) in &p.inputs {
            facts[v.0 as usize] = Some(Term::Value(v));
        }
        tracer.origin = tracer.propagate_copies(&order, facts)?;
        Ok(tracer)
    }

    // Evaluate once in program RPO. Only aliases and joins can change after
    // that sweep. Keep those equations in the same order so the fixed-point
    // budget and optimistic treatment of loop backedges stay deterministic.
    fn propagate_copies(
        &self,
        order: &[usize],
        mut facts: Vec<Option<Term>>,
    ) -> Result<Vec<Term>, ShaderError> {
        let mut pending = Vec::new();
        for &b in order {
            let block = &self.p.blocks[b];
            for phi in &block.phis {
                let rule = CopyRule::Join(phi);
                rule.apply(&mut facts);
                pending.push(rule);
            }
            for inst in &block.insts {
                let spill = self.restored(inst);
                for (k, &(_, result)) in inst.writes.iter().enumerate() {
                    let index = result.0 as usize;
                    match copy_source(inst, k).or(spill) {
                        Some(Term::Value(source)) => {
                            let rule = CopyRule::Alias(result, source);
                            rule.apply(&mut facts);
                            pending.push(rule);
                        }
                        other => facts[index] = Some(other.unwrap_or(Term::Value(result))),
                    }
                }
            }
        }
        let mut remaining = MAX_ROUNDS - 1;
        let mut dirty = !pending.is_empty();
        while dirty {
            if remaining == 0 {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "copies that do not settle",
                });
            }
            remaining -= 1;
            // Every rule must run even when an earlier one changed a value.
            dirty = false;
            for rule in &pending {
                dirty |= rule.apply(&mut facts);
            }
        }
        Ok(facts
            .into_iter()
            .enumerate()
            .map(|(id, fact)| fact.unwrap_or(Term::Value(Value(id as u32))))
            .collect())
    }

    fn producer(&self, v: Value) -> Producer {
        self.producer.get(v.0 as usize).copied().unwrap_or_default()
    }

    fn input(&self, v: Value) -> Option<Reg> {
        if let Producer::Entry(reg) = self.producer(v) {
            Some(reg)
        } else {
            None
        }
    }

    fn join(&self, v: Value) -> Option<Site> {
        if let Producer::Join(at) = self.producer(v) {
            Some(at)
        } else {
            None
        }
    }

    fn writer(&self, v: Value) -> Option<Site> {
        if let Producer::Write(at) = self.producer(v) {
            Some(at)
        } else {
            None
        }
    }

    /// Whether some lane can satisfy all of `conditions` ([`Bools::meet`]).
    ///
    /// [`Bools::meet`]: crate::structure::Bools::meet
    fn meet(&self, lanes: &Structured, conditions: &[(Bool, bool)]) -> bool {
        lanes
            .bools
            .meet_seen(conditions, &mut self.meets.borrow_mut())
    }

    fn inst(&self, (b, i): Site) -> &'a Inst {
        &self.p.blocks[b].insts[i]
    }

    fn def(&self, v: Value) -> Option<&'a Inst> {
        self.writer(v).map(|s| self.inst(s))
    }

    fn origin(&self, v: Value) -> Term {
        self.origin
            .get(v.0 as usize)
            .copied()
            .unwrap_or(Term::Value(v))
    }

    fn resolve(&self, term: Term) -> Term {
        term.value().map_or(term, |v| self.origin(v))
    }

    fn term(&self, inst: &Inst, op: &Operand) -> Option<Term> {
        scalar_word(inst, *op, 0, false).map(|t| self.resolve(t))
    }

    fn param_of(&self, reg: Reg) -> Option<(usize, u32)> {
        match reg {
            Reg::S(code) => self.registers.get(usize::from(code)).copied().flatten(),
            _ => None,
        }
    }

    fn sop2(&self, v: Value, names: &[&str]) -> Option<[Term; 2]> {
        let inst = self.def(v)?;
        let Fields::Sop { src, .. } = &inst.fields else {
            return None;
        };
        let [a, b, ..] = src.as_slice() else {
            return None;
        };
        if inst.writes.first()?.1 == v && names.contains(&inst.name()) {
            Some([self.term(inst, a)?, self.term(inst, b)?])
        } else {
            None
        }
    }

    // The draw-time promotion path can evaluate only direct resource
    // table accesses indexed by a single (possibly shifted) root constant.
    fn root_indexed_view(
        &self,
        descriptor: &Descriptor,
        scalar: &[(Site, Address)],
    ) -> Option<RootIndexedView> {
        let Descriptor {
            role: Role::Resource,
            source: Source::Loaded { load, first },
            ..
        } = *descriptor
        else {
            return None;
        };
        let address = scalar_at(scalar, load)?;
        let RootParam {
            root: RootType::Table,
            slot: table_slot,
            ..
        } = *self.layout.get(address.param)?
        else {
            return None;
        };
        let index = address.dynamic?;
        let (origin, shift) =
            if let Some([Term::Value(v), Term::Const(n)]) = self.sop2(index, &["s_lshl_b32"]) {
                (v, (n & 31) as u8)
            } else {
                (index, 0)
            };
        let (root, constant_dword) = self.param_of(self.input(origin)?)?;
        let RootParam {
            root: RootType::Constants,
            slot: constant_slot,
            ..
        } = self.layout[root]
        else {
            return None;
        };
        let byte_offset = address.offset.wrapping_add(4 * u32::from(first));
        Some(RootIndexedView {
            table_slot,
            constant_slot,
            constant_dword,
            byte_offset,
            shift,
        })
    }

    // Postorder over just the address DAG. A shared sum is split at most
    // once in each mode, even for x+x chains. An in-progress entry breaks
    // cycles conservatively. The result never depends on the access guard.
    fn sum(&self, term: Term, mode: IndexMode) -> Sum {
        enum Step {
            Visit(Term),
            Read(Value),
            Add(Value),
        }
        let mut sums = self.sums.borrow_mut();
        let memo = match mode {
            IndexMode::LaneAddress => &mut sums.by_lane,
            IndexMode::ScalarRead => &mut sums.by_read,
        };
        let mut todo = Vec::new();
        let mut lhs = Vec::new();
        let mut step = Step::Visit(term);
        let mut result = Sum::default();
        loop {
            match step {
                Step::Visit(Term::Const(c)) => result = Sum::immediate(c),
                Step::Visit(Term::Value(v)) => {
                    result = Sum::computed(v);
                    if let Some(reg) = self.input(v) {
                        if matches!(self.param_of(reg), Some((_, 0))) {
                            result = Sum {
                                base: Some(v),
                                ..Sum::default()
                            };
                        }
                    } else if let Some(hit) = memo.get(&v) {
                        result = hit.unwrap_or(result);
                    } else if self.getpc(v).is_some() {
                        result = Sum {
                            base: Some(v),
                            ..Sum::default()
                        };
                    } else if let Some(pc) = self.code_join(v) {
                        result.base = Some(pc);
                    } else if let Some(lane) = self.first_lane(v) {
                        memo.insert(v, None);
                        todo.push(Step::Read(v));
                        step = Step::Visit(self.vorigin(lane));
                        continue;
                    } else if let Some([a, b]) = self.addends(v) {
                        memo.insert(v, None);
                        todo.push(Step::Add(v));
                        todo.push(Step::Visit(b));
                        step = Step::Visit(a);
                        continue;
                    }
                }
                Step::Read(v) => {
                    if mode == IndexMode::ScalarRead && result.base.is_none() {
                        result = Sum::computed(v);
                    }
                    memo.insert(v, Some(result));
                }
                Step::Add(v) => {
                    let x: Sum = lhs.pop().expect("left operand visited before right");
                    result = x.combine(result, v);
                    memo.insert(v, Some(result));
                }
            }
            let Some(next) = todo.pop() else {
                return result;
            };
            if matches!(next, Step::Visit(_)) {
                lhs.push(result);
            }
            step = next;
        }
    }

    fn addends(&self, v: Value) -> Option<[Term; 2]> {
        self.sop2(v, &["s_add_u32", "s_add_i32"]).or_else(|| {
            let i = self.def(v)?;
            if !matches!(i.name(), "v_add_co_u32" | "v_add_nc_u32") {
                return None;
            }
            let f = plain_valu(i)?;
            let Operand::Vector { reg, .. } = f.dst? else {
                return None;
            };
            if i.write(Reg::V(reg)) != Some(v) {
                return None;
            }
            Some([
                self.vterm(i, f.src.first()?)?,
                self.vterm(i, f.src.get(1)?)?,
            ])
        })
    }

    // A join is already a byte index into CODE when all non-self inputs
    // contain a PC base. Paths may name different constant tables.
    fn code_join(&self, v: Value) -> Option<Value> {
        let (b, i) = self.join(v)?;
        let mut first = None;
        for &arg in &self.p.blocks[b].phis[i].args {
            let x = self.vorigin(arg).value()?;
            if x != v {
                let pc = self.pc_component(x, false, 4)?;
                first.get_or_insert(pc);
            }
        }
        first
    }

    // Inspect at most four levels of additions on each side of a PC
    // address. Low halves may cross a broadcast, high halves use ADDC.
    fn pc_component(&self, mut v: Value, high: bool, depth: u8) -> Option<Value> {
        if !high {
            for _ in 0..self.producer.len() {
                let Some(src) = self.first_lane(v) else { break };
                v = self.vorigin(src).value()?;
            }
        }
        let inst = self.def(v)?;
        if inst.name() == "s_getpc_b64" && inst.writes.get(usize::from(high))?.1 == v {
            return Some(v);
        }
        let next = depth.checked_sub(1)?;
        let pair = if high {
            self.sop2(v, &["s_addc_u32"])?
        } else {
            self.addends(v)?
        };
        pair.into_iter()
            .filter_map(Term::value)
            .find_map(|x| self.pc_component(x, high, next))
    }

    fn getpc(&self, v: Value) -> Option<&'a Inst> {
        let i = self.def(v)?;
        (i.name() == "s_getpc_b64" && i.writes.first()?.1 == v).then_some(i)
    }

    fn first_lane(&self, v: Value) -> Option<Value> {
        let inst = self
            .def(v)
            .filter(|op| op.writes.first().is_some_and(|w| w.1 == v))?;
        plain_valu(inst)?;
        Self::broadcast_source(inst)
    }

    fn vterm(&self, inst: &Inst, op: &Operand) -> Option<Term> {
        if let Operand::Vector { reg, .. } = *op {
            Some(self.vorigin(inst.read(Reg::V(reg))?))
        } else {
            self.term(inst, op)
        }
    }

    // Follow VGPR-to-VGPR moves only. A scalar operand has already passed
    // through copy propagation and must stop this walk.
    fn vorigin(&self, mut v: Value) -> Term {
        for _ in 0..self.producer.len() {
            let Some((inst, src)) = self.vector_move(v) else {
                break;
            };
            match *src {
                Operand::Vector { reg, .. } => {
                    let Some(next) = inst.read(Reg::V(reg)) else {
                        break;
                    };
                    v = next;
                }
                _ => return self.term(inst, src).unwrap_or_else(|| self.origin(v)),
            }
        }
        self.origin(v)
    }

    fn vector_move(&self, v: Value) -> Option<(&'a Inst, &'a Operand)> {
        let inst = self.def(v)?;
        if inst.name() != "v_mov_b32" {
            return None;
        }
        Some((inst, plain_valu(inst)?.src.first()?))
    }

    fn scalar_pair(&self, inst: &Inst, base: &Operand) -> Result<[Term; 2], AddressError> {
        const BAD: &str = "an address not in SGPRs";
        let Operand::Scalar { code, .. } = *base else {
            return Err(AddressError::Invalid(BAD));
        };
        let word = |reg| {
            inst.read(Reg::S(reg))
                .map(|v| self.origin(v))
                .ok_or(AddressError::Invalid(BAD))
        };
        Ok([
            word(code)?,
            word(code.checked_add(1).ok_or(AddressError::Invalid(BAD))?)?,
        ])
    }

    fn global_address(&self, inst: &Inst) -> Result<Address, AddressError> {
        use AddressError::Invalid;
        let Fields::Flat {
            addr,
            saddr,
            offset,
            ..
        } = &inst.fields
        else {
            return Err(Invalid("a global load"));
        };
        let Some(Operand::Vector { reg, .. }) = *addr else {
            return Err(Invalid("a global address not in VGPRs"));
        };
        let vector = |r| {
            inst.read(Reg::V(r))
                .map(|v| self.vorigin(v))
                .ok_or(Invalid("a global address"))
        };
        let (pair, extra) = match saddr {
            Some(op @ Operand::Scalar { code, .. }) if *code != NULL => {
                (self.scalar_pair(inst, op)?, vector(reg)?)
            }
            _ => (
                [
                    vector(reg)?,
                    vector(reg.checked_add(1).ok_or(Invalid("a global address"))?)?,
                ],
                Term::Const(0),
            ),
        };
        self.address(pair, extra, *offset as u32, IndexMode::LaneAddress)
    }

    fn scalar_address(&self, inst: &Inst, mode: IndexMode) -> Result<Address, AddressError> {
        let Fields::Smem {
            base,
            offset,
            soffset,
            ..
        } = &inst.fields
        else {
            return Err(AddressError::Invalid("an address not in SGPRs"));
        };
        let pair = self.scalar_pair(inst, base)?;
        let index = self
            .term(inst, soffset)
            .ok_or(AddressError::Invalid("an unknown offset operand"))?;
        self.address(pair, index, *offset as u32, mode)
    }

    fn address(
        &self,
        [lo, hi]: [Term; 2],
        index: Term,
        immediate: u32,
        mode: IndexMode,
    ) -> Result<Address, AddressError> {
        use AddressError::{Invalid, Unresolved};
        let extra = self.sum(index, mode);
        if extra.base.is_some() {
            return Err(Invalid("an offset from a root parameter"));
        }
        let low = self.sum(lo, mode);
        if low.dynamic.zip(extra.dynamic).is_some() {
            return Err(Invalid("an address with two computed terms"));
        }
        let base = low.base.ok_or_else(|| self.why_no_base(low.dynamic))?;
        let dynamic = low.dynamic.or(extra.dynamic);
        let mut offset = immediate
            .wrapping_add(extra.offset)
            .wrapping_add(low.offset);

        let (param, high) = if let Some(pc) = self.getpc(base) {
            // A joined PC index already includes the selected table's PC.
            if !low.dynamic.is_some_and(|v| self.code_join(v).is_some()) {
                offset = offset
                    .wrapping_add(pc.machine.offset as u32)
                    .wrapping_add(4);
            }
            (CODE, pc.writes.get(1).map(|w| w.1))
        } else {
            let (id, _) = self
                .input(base)
                .and_then(|reg| self.param_of(reg))
                .ok_or(Unresolved("an address not from a root parameter"))?;
            let root = self.layout[id];
            let high = match root.root {
                RootType::Descriptor => {
                    let code = self.stage.user_sgpr(root.user_data).checked_add(1);
                    let value = self
                        .p
                        .inputs
                        .iter()
                        .find(|(r, _)| Some(*r) == code.map(Reg::S));
                    Some(
                        value
                            .ok_or(Invalid("a root descriptor without its high half"))?
                            .1,
                    )
                }
                RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap => None,
                _ => {
                    return Err(Unresolved(
                        "an address from a root parameter that is no address",
                    ));
                }
            };
            (id, high)
        };

        // A live join that still denotes an expression carries no new proof.
        let resolved = self.live(hi);
        let hi = if resolved.value().is_none_or(|v| self.input(v).is_some()) {
            resolved
        } else {
            hi
        };
        let expected = high.map_or(Term::Const(0), Term::Value);
        let exact = hi == expected
            || self.carry_pair(hi).is_some_and(|pair| {
                pair == [expected, Term::Const(0)] || pair == [Term::Const(0), expected]
            });
        if !exact
            && !((param == CODE || dynamic.is_some()) && high.is_some_and(|h| self.carried(hi, h)))
        {
            return Err(Invalid("an address with an untracked high half"));
        }
        Ok(Address {
            param,
            offset,
            dynamic,
        })
    }

    fn carry_pair(&self, t: Term) -> Option<[Term; 2]> {
        self.sop2(t.value()?, &["s_addc_u32"])
    }

    fn vector_carries(&self, v: Value) -> impl Iterator<Item = Term> + '_ {
        self.def(v).into_iter().flat_map(move |inst| {
            let src = match &inst.fields {
                Fields::Valu(f) if inst.name() == "v_add_co_ci_u32" => f.src.as_slice(),
                _ => &[],
            };
            src.iter()
                .take(2)
                .filter_map(move |op| self.vterm(inst, op))
        })
    }

    // At a join a different table may provide the high half on each
    // incoming edge. Elsewhere the base itself must be reachable.
    fn joined_carry(&self, arg: Value, phi: Value, high: Value) -> bool {
        let compatible = |t: Term| {
            t == Term::Value(high)
                || self
                    .carry_pair(t)
                    .is_some_and(|p| p.contains(&Term::Value(high)))
                || t.value()
                    .and_then(|v| self.pc_component(v, true, 4))
                    .is_some()
        };
        let t = self.vorigin(arg);
        if t == Term::Value(phi) || compatible(t) {
            return true;
        }
        let Some(x) = t.value() else { return false };
        let lane = self.first_lane(x).map_or(t, |src| self.vorigin(src));
        lane.value()
            .is_some_and(|v| self.vector_carries(v).any(compatible))
    }

    fn carried(&self, hi: Term, high: Value) -> bool {
        let mut pending = vec![hi];
        let mut seen = HashSet::new();
        while let Some(t) = pending.pop() {
            let Some(v) = t.value() else { continue };
            if v == high {
                return true;
            }
            if !seen.insert(v) {
                continue;
            }
            if let Some((b, i)) = self.join(v) {
                if self.p.blocks[b].phis[i]
                    .args
                    .iter()
                    .all(|&a| self.joined_carry(a, v, high))
                {
                    return true;
                }
            } else if let Some(lane) = self.first_lane(v) {
                pending.push(self.vorigin(lane));
            } else if let Some(pair) = self.carry_pair(t) {
                pending.extend(pair);
            } else {
                pending.extend(self.vector_carries(v));
            }
        }
        false
    }

    fn why_no_base(&self, dynamic: Option<Value>) -> AddressError {
        use AddressError::{Invalid, Unresolved};
        let Some(v) = dynamic else {
            return Invalid("a constant address");
        };
        if self.input(v).is_some() {
            return Unresolved("an address in an SGPR that is no root parameter");
        }
        // Only scalar adds participate in this diagnostic. It controls
        // whether a compute shader is allowed to use the raw address.
        let mut stack = vec![v];
        let mut visited = HashSet::new();
        while let Some(x) = stack.pop() {
            if !visited.insert(x) {
                continue;
            }
            if self.def(x).is_some_and(|inst| inst.name() == "s_getpc_b64") {
                return Invalid("an address relative to the program counter");
            }
            if let Some(pair) = self.sop2(x, &["s_add_u32", "s_add_i32"]) {
                stack.extend(pair.into_iter().filter_map(Term::value));
            }
        }
        match self.def(v) {
            None => Unresolved("an address from a phi"),
            Some(i) if i.name().starts_with("s_load_") => {
                Unresolved("an address loaded from memory")
            }
            _ => Unresolved("an address not from a root parameter"),
        }
    }

    fn set_block(&self, block: Option<usize>) {
        let mut cur = self.cursor.get();
        cur.block = block;
        self.cursor.set(cur);
    }

    fn with_guard<T>(&self, guard: Option<Bool>, f: impl FnOnce() -> T) -> T {
        let prev = self.cursor.get();
        self.cursor.set(TraceCursor {
            block: prev.block,
            guard,
        });
        let res = f();
        self.cursor.set(prev);
        res
    }

    // Collect the top-level read identities during decoding. Only these
    // reads require a waterfall proof, never reads buried under a choice.
    fn descriptor(
        &self,
        ins: &Inst,
        op: &Operand,
        at: Site,
    ) -> Result<(Source, Vec<Value>), &'static str> {
        const BAD: &str = "a descriptor not in SGPRs";
        let Operand::Scalar { code, dwords } = *op else {
            return Err(BAD);
        };
        let mut words = Vec::with_capacity(usize::from(dwords));
        for k in 0..dwords {
            let sgpr = code.checked_add(k).ok_or(BAD)?;
            let value = ins.read(Reg::S(sgpr)).ok_or(BAD)?;
            words.push(self.origin(value));
        }
        let (blk, inst_idx) = at;
        let mut assumptions: Known = self
            .lanes
            .map(|st| (st.reach[blk], true))
            .into_iter()
            .collect();
        let active_guard = self
            .lanes
            .and_then(|st| st.guards.get(blk)?.get(inst_idx).copied().flatten());
        self.with_guard(active_guard, || {
            let mut reads = Vec::new();
            let source = self.classify(
                words,
                Domain::Uniform,
                DescriptorPath::default(),
                &mut assumptions,
                Some(&mut reads),
            )?;
            Ok((source, reads))
        })
    }

    // Switching between a broadcast and its VGPR source does not consume
    // join depth. Iterate those transitions to keep stack usage independent
    // of the length of a move/readfirstlane chain.
    fn classify(
        &self,
        mut words: Vec<Term>,
        mut domain: Domain,
        path: DescriptorPath,
        known: &mut Known,
        mut reads: Option<&mut Vec<Value>>,
    ) -> Result<Source, &'static str> {
        for _ in 0..=self.producer.len() {
            if domain == Domain::PerLane {
                for word in &mut words {
                    *word = self.lane_value(*word, known)?;
                }
                if let Some(&varying) = words.iter().find(|&&t| self.varies(t)) {
                    if let Some(found) = self.fetched(&words, known)? {
                        return Ok(found);
                    }
                    if let Some(selected) = self.selection(&words, domain, path, known)? {
                        return Ok(selected);
                    }
                    if let Some(joined) = self.joined(&words, domain, path, known)? {
                        return Ok(joined);
                    }
                    return Err(self.lane_error(varying));
                }
                domain = Domain::Uniform;
            }
            if let Some(joined) = self.joined(&words, domain, path, known)? {
                return Ok(joined);
            }
            if let Some(selected) = self.selection(&words, domain, path, known)? {
                return Ok(selected);
            }
            let mut lanes = Vec::new();
            for word in &words {
                if let Some(src) = word.value().and_then(|v| self.first_lane_source(v)) {
                    lanes.push(Term::Value(src));
                }
            }
            if lanes.is_empty() {
                return self.uniform_source(&words);
            }
            if lanes.len() != words.len() {
                return Err("a descriptor partly read from the first lane");
            }
            if let Some(shared) = self.lane_copies(&words) {
                return Ok(shared);
            }
            if let Some(top) = reads.take() {
                top.extend(words.iter().copied().filter_map(Term::value));
            }
            words = lanes;
            domain = Domain::PerLane;
        }
        Err("a descriptor that changes in a loop")
    }

    fn uniform_source(&self, words: &[Term]) -> Result<Source, &'static str> {
        if let Some(src) = self.loaded(words) {
            return Ok(src);
        }
        if let Some(src) = self.immediate_sampler(words) {
            return Ok(src);
        }
        // Avoid allocating a constants vector for mixed descriptors.
        if words.iter().all(|word| matches!(word, Term::Const(_))) {
            let fixed = words
                .iter()
                .filter_map(|term| match term {
                    Term::Const(value) => Some(*value),
                    Term::Value(_) => None,
                })
                .collect();
            return Ok(Source::Constant(fixed));
        }
        if let [lo, mut hi, Term::Const(length), Term::Const(format)] = *words {
            let mut bits = 0;
            for _ in 0..self.producer.len() {
                let Some((prev, mask)) = hi.value().and_then(|v| self.set_bits(v)) else {
                    break;
                };
                bits |= mask;
                hi = prev;
            }
            let address = self
                .address([lo, hi], Term::Const(0), 0, IndexMode::LaneAddress)
                .map_err(AddressError::message)?;
            return Ok(Source::Built {
                address,
                bits,
                words: [length, format],
            });
        }
        if words.iter().any(|w| {
            w.value()
                .and_then(|v| self.def(v))
                .is_some_and(|i| i.name().starts_with("s_load_"))
        }) {
            Err("a descriptor changed after loading")
        } else {
            Err("a descriptor neither loaded nor built")
        }
    }

    fn immediate_sampler(&self, words: &[Term]) -> Option<Source> {
        if words.len() != 4 {
            return None;
        }
        let mut matched_param: Option<usize> = None;
        for (expected_word, term) in words.iter().enumerate() {
            let v = term.value()?;
            let reg = self.input(v)?;
            let (param_idx, word) = self.param_of(reg)?;
            if word != expected_word as u32 {
                return None;
            }
            match matched_param {
                None => matched_param = Some(param_idx),
                Some(prev) if prev == param_idx => {}
                Some(_) => return None,
            }
        }
        let rp = self.layout.get(matched_param?)?;
        (rp.root == RootType::ImmediateSampler).then_some(Source::ImmediateSampler {
            base_register: rp.base_register,
            slot: rp.slot,
        })
    }

    fn lane_error(&self, t: Term) -> &'static str {
        match t.value().map(|v| self.producer(v)) {
            Some(Producer::Entry(_)) => "a descriptor read from the first lane of an input VGPR",
            Some(Producer::Write(site)) => match self.inst(site).name() {
                n if n.starts_with("ds_read") => {
                    "a descriptor read from the first lane of an LDS read"
                }
                n if n.starts_with("buffer_load") => {
                    "a descriptor read from the first lane of a buffer load"
                }
                n if n.starts_with("global_load") || n.starts_with("flat_load") => {
                    "a descriptor read from the first lane of a partial or mixed load"
                }
                _ => "a descriptor read from the first lane of computed VGPRs",
            },
            _ => "a descriptor read from the first lane of a phi",
        }
    }

    // Append exactly the conditions needed to traverse a CFG edge. Both
    // the scalar fallback and per-lane phi use the same reachability test.
    fn enter_edge(&self, lanes: &Structured, from: usize, to: usize, known: &mut Known) -> bool {
        known.push((lanes.reach[from], true));
        if let LaneExit::Branch {
            when,
            taken,
            not_taken,
        } = lanes.exits[from]
            && taken != not_taken
        {
            known.push((when, taken == to));
        }
        self.meet(lanes, known)
    }

    fn loop_header(&self, b: usize) -> bool {
        self.p.blocks[b]
            .preds
            .iter()
            .any(|&p| self.rpo[p] >= self.rpo[b])
    }

    fn only_edge(&self, block: usize, known: &mut Known) -> Option<usize> {
        let lanes = self.lanes?;
        let preds = &self.p.blocks[block].preds;
        if preds.len() < 2 || self.loop_header(block) {
            return None;
        }
        let mut possible = preds.iter().enumerate().filter_map(|(i, &from)| {
            scoped(known, |arm| self.enter_edge(lanes, from, block, arm)).then_some(i)
        });
        let edge = possible.next()?;
        possible.next().is_none().then_some(edge)
    }

    // A failed phi arm can only be discarded if lowering can build a
    // handle at the use site without an edge-local SSA value.
    fn anywhere(&self, source: &Source) -> bool {
        let address = match source {
            Source::Constant(_) | Source::ImmediateSampler { .. } => return true,
            Source::Loaded { load, .. } => self
                .scalar_address(self.inst(*load), IndexMode::LaneAddress)
                .ok(),
            Source::Built { address, .. } => Some(*address),
            _ => None,
        };
        address.is_some_and(|a| a.dynamic.is_none())
    }

    /// `t` as the lanes that reach the access being traced hold it: through
    /// joins they can have entered by one edge only ([`Self::only_edge`]).
    fn live(&self, t: Term) -> Term {
        let (Some(blk), Some(lanes)) = (self.cursor.get().block, self.lanes) else {
            return t;
        };
        let reach = lanes.reach[blk];
        let mut assumptions = Vec::new();
        t.follow(MAX_JOINS, |v| {
            let (block, i) = self.join(v)?;
            if assumptions.is_empty() {
                assumptions.push((reach, true));
            }
            let edge = self.only_edge(block, &mut assumptions)?;
            Some(self.origin(self.p.blocks[block].phis[i].args[edge]))
        })
    }

    fn joined(
        &self,
        words: &[Term],
        domain: Domain,
        path: DescriptorPath,
        known: &mut Known,
    ) -> Result<Option<Source>, &'static str> {
        let slot = |t: Term| t.value().and_then(|v| self.join(v));
        let mut joins = words.iter().copied().filter_map(slot);
        let Some((block, _)) = joins.next() else {
            return Ok(None);
        };
        match joins.find(|&(other, _)| other != block) {
            Some(_) => return Err("a descriptor joined in several blocks"),
            None if path.blocks.contains(&Some(block)) => {
                return Err("a descriptor that changes in a loop");
            }
            None => {}
        }
        let cfg = &self.p.blocks[block];
        let edge = |j: usize| {
            words
                .iter()
                .map(|&t| {
                    let Some((_, i)) = slot(t) else { return Ok(t) };
                    let &v = cfg.phis[i]
                        .args
                        .get(j)
                        .ok_or("a descriptor partly joined by control flow")?;
                    Ok(if domain == Domain::Uniform {
                        self.origin(v)
                    } else {
                        Term::Value(v)
                    })
                })
                .collect::<Result<Vec<_>, &'static str>>()
        };
        if domain == Domain::PerLane {
            if self.loop_header(block) {
                return Err("a descriptor read from the first lane of a phi at a loop header");
            }
            let lanes = self.lanes.ok_or(
                "a descriptor read from the first lane of a phi, without the lanes' paths",
            )?;
            // A word shared by all arms must already exist above the join.
            let writers = words.iter().filter_map(|word| {
                let (b, _) = self.writer(word.value()?)?;
                Some(b)
            });
            if self.at_or_after(block, writers) {
                return Err("a descriptor partly joined by control flow");
            }
            let next = path.descend(Some(block))?;
            let mut args = Vec::with_capacity(cfg.preds.len());
            for (j, &from) in cfg.preds.iter().enumerate() {
                args.push(scoped(known, |arm| {
                    if !self.enter_edge(lanes, from, block, arm) {
                        return Ok(None);
                    }
                    self.classify(edge(j)?, domain, next, arm, None).map(Some)
                })?);
            }
            return Ok(Some(Source::LanePhi { block, args }));
        }
        let next = path.descend(Some(block))?;
        let trace =
            |j, conditions: &mut Known| self.classify(edge(j)?, domain, next, conditions, None);
        let mut args = Vec::with_capacity(cfg.preds.len());
        for j in 0..cfg.preds.len() {
            match trace(j, known) {
                Ok(src) => args.push(src),
                Err(original) => {
                    // Stage B can leave inactive lanes on an uninitialized
                    // path. Try ordinary reachability before assuming EXEC.
                    let only = self
                        .only_edge(block, known)
                        .or_else(|| self.sole_guarded_edge(block, known));
                    let Some(k) = only else { return Err(original) };
                    let chosen = if k < j {
                        Some(args.swap_remove(k))
                    } else if k == j {
                        None
                    } else {
                        trace(k, known).ok()
                    };
                    return chosen
                        .filter(|s| self.anywhere(s))
                        .map(Some)
                        .ok_or(original);
                }
            }
        }
        Ok(Some(Source::Phi { block, args }))
    }

    /// Re-runs [`Self::only_edge`] with the current access's EXEC guard assumed true.
    /// When early-out stripping lets inactive lanes reach a join, only the active-lane
    /// guard isolates the predecessor edge that populated the descriptor.
    fn sole_guarded_edge(&self, block: usize, known: &mut Known) -> Option<usize> {
        let guard = self.cursor.get().guard?;
        scoped(known, |active| {
            active.push((guard, true));
            self.only_edge(block, active)
        })
    }

    // SCC and lane mask choices both have set/clear order in Source.
    // Only changed words participate in agreeing on a condition.
    fn selection(
        &self,
        words: &[Term],
        domain: Domain,
        path: DescriptorPath,
        known: &mut Known,
    ) -> Result<Option<Source>, &'static str> {
        let mut condition = None;
        let mut substitutions = Vec::new();
        for (index, word) in words.iter().enumerate() {
            let Some(v) = word.value() else { continue };
            let choice = match domain {
                Domain::Uniform => self.scalar_choice(v),
                Domain::PerLane => self.lane_choice(v),
            };
            let Some(choice) = choice else { continue };
            if *condition.get_or_insert(choice.condition) != choice.condition {
                return Err(match domain {
                    Domain::Uniform => "a descriptor chosen by several conditions",
                    Domain::PerLane => "a descriptor chosen per lane by several masks",
                });
            }
            substitutions.push((index, choice.alternatives));
        }
        let Some(key) = condition else {
            return Ok(None);
        };
        let bit = if domain == Domain::PerLane {
            for &(index, _) in &substitutions {
                if let Some(site) = words[index].value().and_then(|v| self.writer(v)) {
                    self.runs(site, known)?;
                }
            }
            self.lanes.and_then(|l| l.masks.get(&key).copied())
        } else {
            None
        };
        let next = path.descend(None)?;
        let mut args = Vec::with_capacity(2);
        for side in 0..2 {
            let mut branch = words.to_vec();
            for &(index, choices) in &substitutions {
                branch[index] = choices[side];
            }
            args.push(scoped(known, |arm| {
                arm.extend(bit.map(|mask| (mask, side == 0)));
                self.classify(branch, domain, next, arm, None)
            })?);
        }
        Ok(Some(match domain {
            Domain::Uniform => Source::Select { scc: key, args },
            Domain::PerLane => Source::Lanes { mask: key, args },
        }))
    }

    fn scalar_choice(&self, v: Value) -> Option<Choice> {
        let i = self.def(v)?;
        let Fields::Sop { dst, src, .. } = &i.fields else {
            return None;
        };
        let (wide, clear) = match i.name() {
            "s_cmov_b32" => (false, (*dst)?),
            "s_cmov_b64" => (true, (*dst)?),
            "s_cselect_b32" => (false, *src.get(1)?),
            "s_cselect_b64" => (true, *src.get(1)?),
            _ => return None,
        };
        let k = i.writes.iter().position(|&(_, result)| result == v)?;
        let decode = |op| scalar_word(i, op, k, wide).map(|w| self.resolve(w));
        Some(Choice {
            condition: i.read(Reg::Scc)?,
            alternatives: [decode(*src.first()?)?, decode(clear)?],
        })
    }

    fn lane_choice(&self, v: Value) -> Option<Choice> {
        let i = self.def(v)?;
        let f = plain_valu(i)?;
        if i.name() != "v_cndmask_b32" || f.clamp || f.omod != 0 {
            return None;
        }
        let Operand::Vector { reg, .. } = f.dst? else {
            return None;
        };
        let [clear, set, Operand::Scalar { code, .. }] = f.src[..] else {
            return None;
        };
        if i.write(Reg::V(reg)) != Some(v) {
            return None;
        }
        Some(Choice {
            condition: i.read(Reg::S(code))?,
            alternatives: [self.raw(i, &set)?, self.raw(i, &clear)?],
        })
    }

    fn set_bits(&self, v: Value) -> Option<(Term, u32)> {
        let i = self.def(v)?;
        match i.name() {
            "s_or_b32" => match self.sop2(v, &["s_or_b32"])? {
                [word, Term::Const(mask)] | [Term::Const(mask), word] => Some((word, mask)),
                _ => None,
            },
            "s_bitset1_b32" => {
                let Fields::Sop {
                    dst: Some(Operand::Scalar { code, .. }),
                    src,
                    ..
                } = &i.fields
                else {
                    return None;
                };
                let Term::Const(bit) = self.term(i, src.first()?)? else {
                    return None;
                };
                Some((self.origin(i.read(Reg::S(*code))?), 1u32.wrapping_shl(bit)))
            }
            _ => None,
        }
    }

    // Descriptor reads require a direct lane source. Address arithmetic
    // additionally requires an unmodified first result (see first_lane).
    fn first_lane_source(&self, v: Value) -> Option<Value> {
        Self::broadcast_source(self.def(v)?)
    }

    fn broadcast_source(inst: &Inst) -> Option<Value> {
        if inst.name() != "v_readfirstlane_b32" {
            return None;
        }
        let Fields::Valu(Valu {
            src,
            dpp: None,
            sdwa: None,
            ..
        }) = &inst.fields
        else {
            return None;
        };
        let Operand::Vector { reg, .. } = src.first()? else {
            return None;
        };
        inst.read(Reg::V(*reg))
    }

    fn first_lane_offset(&self, load: Site) -> Option<Value> {
        let addr = self
            .scalar_address(self.inst(load), IndexMode::ScalarRead)
            .ok()?;
        let read = self.origin(addr.dynamic?).value()?;
        self.first_lane_source(read).map(|_| read)
    }

    fn varies(&self, t: Term) -> bool {
        let Some(v) = t.value() else { return false };
        match self.producer(v) {
            Producer::Entry(r) => matches!(r, Reg::V(_)),
            Producer::Join((b, i)) => matches!(self.p.blocks[b].phis[i].reg, Reg::V(_)),
            Producer::Write(at) => self
                .inst(at)
                .writes
                .iter()
                .any(|&(r, id)| id == v && matches!(r, Reg::V(_))),
            Producer::Missing => false,
        }
    }

    fn lane_term(&self, t: Term) -> Term {
        // Equality comparisons concern the value, ignoring write guards.
        t.follow(MAX_JOINS * 2, |v| match self.vorigin(v) {
            Term::Value(id) if id == v => None,
            origin => Some(origin),
        })
    }

    fn lane_value(&self, mut t: Term, known: &mut Known) -> Result<Term, &'static str> {
        // Descriptor availability also requires every intermediate write
        // to run. Check before advancing to the next VGPR.
        let mut budget = MAX_JOINS * 2;
        while let Some(v) = t.value().filter(|_| budget != 0) {
            let source = self
                .vector_move(v)
                .and_then(|(inst, op)| self.raw(inst, op))
                .unwrap_or_else(|| self.origin(v));
            if source == t {
                break;
            }
            if let Some(writer) = self.writer(v).filter(|_| self.varies(t)) {
                self.runs(writer, known)?;
            }
            budget -= 1;
            t = source;
        }
        Ok(t)
    }

    fn raw(&self, i: &Inst, op: &Operand) -> Option<Term> {
        if let Operand::Vector { reg, .. } = op {
            i.read(Reg::V(*reg)).map(Term::Value)
        } else {
            self.term(i, op)
        }
    }

    fn runs(&self, (b, i): Site, known: &mut Known) -> Result<(), &'static str> {
        if let Some(l) = self.lanes
            && let Some(&Some(guard)) = l.guards.get(b).and_then(|g| g.get(i))
        {
            let skipped = scoped(known, |inactive| {
                inactive.extend([(l.reach[b], true), (guard, false)]);
                self.meet(l, inactive)
            });
            if skipped {
                return Err("a per-lane descriptor written where some lanes may keep the old one");
            }
        }
        Ok(())
    }

    // Identify the dword before resolving addresses. A mixed selection
    // is still eligible for phi or mask analysis.
    fn load_word(&self, t: Term, domain: Domain) -> Option<(Site, usize)> {
        let v = t.value()?;
        let at = self.writer(v)?;
        let inst = self.inst(at);
        let prefix = match domain {
            Domain::Uniform => "s_load_",
            Domain::PerLane => "global_load_dword",
        };
        if !inst.name().starts_with(prefix) {
            return None;
        }
        let word = inst
            .writes
            .iter()
            .filter(|(reg, _)| domain == Domain::Uniform || matches!(reg, Reg::V(_)))
            .position(|&(_, id)| id == v)?;
        Some((at, word))
    }

    fn fetched(&self, words: &[Term], known: &mut Known) -> Result<Option<Source>, &'static str> {
        const MISALIGNED: &str =
            "a descriptor read from the first lane of loads that do not line up";
        let mut pieces = Vec::with_capacity(words.len());
        for &word in words {
            let Some(piece) = self.load_word(word, Domain::PerLane) else {
                return Ok(None);
            };
            pieces.push(piece);
        }
        let Some(&(load, first)) = pieces.first() else {
            return Ok(None);
        };
        let initial = self
            .global_address(self.inst(load))
            .map_err(AddressError::message)?;
        let mut expected = initial.offset.wrapping_add(4 * first as u32);
        let mut current = None;
        let mut addr = initial;
        for (site, dword) in pieces {
            if current != Some(site) {
                self.runs(site, known)?;
                addr = if site == load {
                    initial
                } else {
                    self.global_address(self.inst(site))
                        .map_err(AddressError::message)?
                };
                current = Some(site);
            }
            let same_base = addr.param == initial.param && addr.dynamic == initial.dynamic;
            if !(same_base && addr.offset.wrapping_add(4 * dword as u32) == expected) {
                return Err(MISALIGNED);
            }
            expected = expected.wrapping_add(4);
        }
        Ok(Some(Source::Fetched {
            load,
            first: first as u8,
        }))
    }

    // A writer in the join itself is never available on entry. Test that
    // separately from the nonempty-path rule used for back edges.
    fn at_or_after(&self, from: usize, writers: impl Iterator<Item = usize> + Clone) -> bool {
        writers.clone().any(|b| b == from) || self.reaches_any(from, writers)
    }

    fn reaches_any(&self, from: usize, mut targets: impl Iterator<Item = usize>) -> bool {
        let Some(first) = targets.next() else {
            return false;
        };
        #[derive(Clone, Copy)]
        enum Visit {
            New,
            Seen,
            Target,
        }
        let mut visits = vec![Visit::New; self.p.blocks.len()];
        visits[from] = Visit::Seen;
        // Repeated words from one writer mark the same slot.
        visits[first] = Visit::Target;
        for target in targets {
            visits[target] = Visit::Target;
        }
        let mut pending = vec![from];
        while let Some(b) = pending.pop() {
            for dest in self.p.blocks[b].exit.successors() {
                match visits[dest] {
                    Visit::Target => return true,
                    Visit::Seen => continue,
                    Visit::New => {
                        visits[dest] = Visit::Seen;
                        pending.push(dest);
                    }
                }
            }
        }
        false
    }

    // Prove just the descriptor accesses. As in the emitter's lowering,
    // work elsewhere in the loop must be safe to run once per lane.
    fn waterfall(
        &self,
        lanes: &Structured,
        block: usize,
        batch: &ProofInputs,
        out: &mut Waterfall,
    ) -> Result<(), &'static str> {
        const LOOP: &str = "a descriptor read from the first lane outside a waterfall loop";
        const SPLIT: &str = "a waterfall loop nested in another or split over blocks";
        const SELECT: &str = "a waterfall loop whose compares do not select the access's lanes";
        const RETRY: &str = "a waterfall loop whose retry does not keep the lanes still waiting";
        let body = &self.p.blocks[block];
        let tail = body.insts.last().ok_or(LOOP)?;
        let Exit::Branch { taken, not_taken } = body.exit else {
            return Err(LOOP);
        };
        if taken != block || not_taken == block || tail.name() != "s_cbranch_execnz" {
            return Err(LOOP);
        }
        let mut reads = batch.reads.clone();
        reads.sort_unstable();
        reads.dedup();
        let mut origins = Vec::with_capacity(reads.len());
        for &v in &reads {
            let (b, i) = self.writer(v).ok_or(SPLIT)?;
            if b != block {
                return Err(SPLIT);
            }
            origins.push(i);
        }

        let exec = |i: &Inst| self.mask(lanes, EXEC, |r| i.read(r));
        let start = *batch.accesses.first().ok_or(LOOP)?;
        let selected = exec(&body.insts[start]).ok_or(SELECT)?;
        for &i in &batch.accesses[1..] {
            if exec(&body.insts[i]) != Some(selected) {
                return Err(SELECT);
            }
        }
        let retry = exec(tail).ok_or(RETRY)?;
        let remaining = exec(&body.insts[*origins.first().ok_or(LOOP)?]).ok_or(SELECT)?;
        for &i in &origins {
            if i >= start || exec(&body.insts[i]) != Some(remaining) {
                return Err(SELECT);
            }
        }

        // Accept only comparisons implied by selected. Track coverage
        // independently of output order (first witness, low word first).
        let reach = (lanes.reach[block], true);
        let possible = |conditions: &[(Bool, bool)]| self.meet(lanes, conditions);
        let mut covered = vec![false; reads.len()];
        let mut evidence = Waterfall::default();
        let mut matches = vec![(remaining, true)];
        for (i, inst) in body.insts[..start].iter().enumerate() {
            let Some((mask, indices, width)) = self.comparison(lanes, inst, i, &reads, &origins)
            else {
                continue;
            };
            if possible(&[reach, (selected, true), (mask, false)]) {
                continue;
            }
            matches.push((mask, true));
            evidence.compares.push((block, i));
            for &k in &indices[..width] {
                if !std::mem::replace(&mut covered[k], true) {
                    evidence.reads.push(reads[k]);
                }
            }
        }
        // The selected lanes are exactly the remaining lanes matching
        // every dword. The retry is their complement within remaining.
        if covered.contains(&false) || possible(&[reach, (selected, true), (remaining, false)]) {
            return Err(SELECT);
        }
        matches.extend([reach, (selected, false)]);
        if possible(&matches) {
            return Err(SELECT);
        }
        let outside = (retry, true);
        for forbidden in [(remaining, false), (selected, true)] {
            if possible(&[reach, outside, forbidden]) {
                return Err(RETRY);
            }
        }
        if possible(&[reach, (remaining, true), (selected, false), (retry, false)]) {
            return Err(RETRY);
        }
        // Optional proofs may fail. Publish a batch only after all checks.
        out.compares.extend(evidence.compares);
        out.reads.extend(evidence.reads);
        Ok(())
    }

    fn mask(
        &self,
        lanes: &Structured,
        code: u8,
        lookup: impl Fn(Reg) -> Option<Value>,
    ) -> Option<Bool> {
        let low = lookup(Reg::S(code))?;
        let high = if self.p.wave64 {
            Some(lookup(Reg::S(code.checked_add(1)?))?)
        } else {
            None
        };
        lanes.mask_bits(low, high)
    }

    fn comparison(
        &self,
        lanes: &Structured,
        inst: &Inst,
        index: usize,
        reads: &[Value],
        origins: &[usize],
    ) -> Option<(Bool, [usize; 2], usize)> {
        let name = inst.name();
        let (kind, writes_exec) = if let Some(kind) = name.strip_prefix("v_cmpx_eq_") {
            (kind, true)
        } else {
            (name.strip_prefix("v_cmp_eq_")?, false)
        };
        let width = match kind {
            "u32" | "i32" => 1,
            "u64" | "i64" => 2,
            _ => return None,
        };
        let f = plain_valu(inst)?;
        let (code, reg) = match f.src.as_slice() {
            [
                Operand::Vector { reg, .. },
                Operand::Scalar { code, .. },
                ..,
            ]
            | [
                Operand::Scalar { code, .. },
                Operand::Vector { reg, .. },
                ..,
            ] => (*code, *reg),
            _ => return None,
        };
        let mut indices = [0; 2];
        for (k, slot) in indices.iter_mut().take(width).enumerate() {
            let scalar = inst.read(Reg::S(code.checked_add(k as u8)?))?;
            let read = self.origin(scalar).value()?;
            let pos = reads.binary_search(&read).ok()?;
            if origins[pos] >= index {
                return None;
            }
            let vector = inst.read(Reg::V(reg.checked_add(k as u8)?))?;
            let broadcast = self.first_lane_source(read)?;
            if self.lane_term(Term::Value(vector)) != self.lane_term(Term::Value(broadcast)) {
                return None;
            }
            *slot = pos;
        }
        let dst = match (writes_exec, f.dst) {
            (true, _) => EXEC,
            (_, Some(Operand::Scalar { code, .. })) => code,
            _ => return None,
        };
        Some((self.mask(lanes, dst, |r| inst.write(r))?, indices, width))
    }

    fn loaded(&self, words: &[Term]) -> Option<Source> {
        let (load, first) = self.load_word(*words.first()?, Domain::Uniform)?;
        let written = self.inst(load).writes.get(first..first + words.len())?;
        if written
            .iter()
            .map(|&(_, id)| Term::Value(id))
            .eq(words.iter().copied())
        {
            return Some(Source::Loaded {
                load,
                first: first as u8,
            });
        }
        // Xbox ACCC/FSPX compute shaders convert a loaded 4-dword structured buffer
        // descriptor into a raw byte-addressed descriptor in place:
        //   w0 unchanged (base addr low 32 bits)
        //   w1 &= 0xC000_FFFF (clears stride while preserving base addr high 16 bits)
        //   w2 *= max(stride, 1) (scales num_records to byte count)
        //   w3 = (w3 & 0xCFFF_FFFF) | 0x3000_0000 (sets OOB_SELECT = byte mode)
        // The underlying heap descriptor and 48-bit GPU VA base are unchanged.
        if words.len() == 4
            && words[0] == Term::Value(written[0].1)
            && self.is_raw_converted_word1(words[1], Term::Value(written[1].1))
            && self.is_raw_converted_word2(words[2], Term::Value(written[2].1))
            && self.is_raw_converted_word3(words[3], Term::Value(written[3].1))
        {
            return Some(Source::Loaded {
                load,
                first: first as u8,
            });
        }
        None
    }

    fn is_raw_converted_word1(&self, term: Term, orig: Term) -> bool {
        if term == orig {
            return true;
        }
        let Some(v) = term.value() else {
            return false;
        };
        let Some([a, b]) = self.sop2(v, &["s_and_b32"]) else {
            return false;
        };
        match (a, b) {
            (x, Term::Const(mask)) | (Term::Const(mask), x) => {
                x == orig && (mask & 0xFFFF) == 0xFFFF
            }
            _ => false,
        }
    }

    fn is_raw_converted_word2(&self, term: Term, orig: Term) -> bool {
        if term == orig {
            return true;
        }
        let Some(v) = term.value() else {
            return false;
        };
        let Some([a, b]) = self.sop2(v, &["s_mul_i32", "s_lshl_b32"]) else {
            return false;
        };
        a == orig || b == orig
    }

    fn is_raw_converted_word3(&self, term: Term, orig: Term) -> bool {
        let mut cur = term;
        for _ in 0..4 {
            if cur == orig {
                return true;
            }
            let Some(v) = cur.value() else {
                return false;
            };
            let Some([a, b]) = self.sop2(v, &["s_and_b32", "s_or_b32"]) else {
                return false;
            };
            match (a, b) {
                (x, Term::Const(_)) | (Term::Const(_), x) => cur = x,
                _ => return false,
            }
        }
        cur == orig
    }

    // The console may spill one constant-address descriptor into VGPRs
    // across branches. Require one common slice of the same scalar load
    // address. Use the first site in program order with a portable base.
    fn lane_copies(&self, words: &[Term]) -> Option<Source> {
        let mut sites = std::collections::BTreeSet::new();
        let mut start = None;
        for (pos, word) in words.iter().enumerate() {
            let src = self.first_lane(word.value()?)?;
            let mut witnessed = false;
            self.visit_lane_sources(src, |t| {
                if let Some((site, word)) = self.load_word(t, Domain::Uniform) {
                    let first = word.checked_sub(pos)?;
                    if *start.get_or_insert(first) != first {
                        return None;
                    }
                    sites.insert(site);
                    witnessed = true;
                }
                Some(())
            })?;
            if !witnessed {
                return None;
            }
        }
        let mut address = None;
        let mut representative = None;
        for &site in &sites {
            let a = self
                .scalar_address(self.inst(site), IndexMode::LaneAddress)
                .ok()?;
            if a.dynamic.is_some() || *address.get_or_insert(a) != a {
                return None;
            }
            if representative.is_none() && self.base_from_entry(site) {
                representative = Some(site);
            }
        }
        let source = Source::Loaded {
            load: representative?,
            first: start? as u8,
        };
        self.lane_copied.borrow_mut().extend(sites);
        Some(source)
    }

    // Unknown computed values may belong to inactive lanes. A global load
    // anywhere in the copy graph rules out scalar equivalence entirely.
    fn visit_lane_sources(
        &self,
        start: Value,
        mut visit: impl FnMut(Term) -> Option<()>,
    ) -> Option<()> {
        let mut pending = vec![start];
        let mut visited = Vec::new();
        while let Some(v) = pending.pop() {
            if visited.contains(&v) {
                continue;
            }
            if visited.len() >= MAX_COPIES {
                return None;
            }
            visited.push(v);
            let inst = match self.producer(v) {
                Producer::Join((b, i)) => {
                    pending.extend(&self.p.blocks[b].phis[i].args);
                    continue;
                }
                Producer::Write(at) => self.inst(at),
                _ => continue,
            };
            let count = match inst.name() {
                op if op.starts_with("global_load_") => return None,
                "v_cndmask_b32" => 2,
                "v_mov_b32" => 1,
                _ => continue,
            };
            let Some(f) = plain_valu(inst) else { continue };
            // Preserve the old destination on lanes outside EXEC.
            if let Some(Operand::Vector { reg, .. }) = f.dst {
                pending.extend(inst.read(Reg::V(reg)));
            }
            for op in f.src.iter().take(count) {
                if let Operand::Vector { reg, .. } = op {
                    pending.extend(inst.read(Reg::V(*reg)));
                } else if let Operand::Scalar { code, .. } = *op
                    && code != NULL
                    && let Some(s) = inst.read(Reg::S(code))
                {
                    visit(self.origin(s))?;
                }
            }
        }
        Some(())
    }

    fn base_from_entry(&self, site: Site) -> bool {
        let load = self.inst(site);
        let Fields::Smem {
            base: Operand::Scalar { code, .. },
            soffset: Operand::Scalar { code: NULL, .. },
            ..
        } = load.fields
        else {
            return false;
        };
        let mut next = load.read(Reg::S(code));
        // Only plain copies are admissible here, even if optimistic
        // propagation reduced a phi or a spill to an input.
        for _ in 0..self.producer.len() {
            let Some(v) = next else { break };
            let Some(def) = self.def(v) else {
                return self.input(v).is_some();
            };
            next = def
                .writes
                .iter()
                .position(|&(_, id)| id == v)
                .and_then(|k| copy_source(def, k))
                .and_then(Term::value);
        }
        false
    }
}

fn plain_valu(inst: &Inst) -> Option<&Valu> {
    let Fields::Valu(f) = &inst.fields else {
        return None;
    };
    (f.abs == 0 && f.neg == 0 && f.sdwa.is_none() && f.dpp.is_none()).then_some(f)
}

enum CopyRule<'p> {
    Alias(Value, Value),
    Join(&'p crate::ir::Phi),
}

impl CopyRule<'_> {
    fn apply(&self, facts: &mut [Option<Term>]) -> bool {
        let lookup = |v: Value| facts.get(v.0 as usize).copied().flatten();
        let (dst, next) = match *self {
            Self::Alias(dst, src) => (dst, lookup(src)),
            Self::Join(phi) => {
                // Unresolved and self-referential inputs place no constraint.
                let own = Term::Value(phi.value);
                let mut choice = None;
                for &v in &phi.args {
                    if let Some(t) = lookup(v)
                        && t != own
                        && *choice.get_or_insert(t) != t
                    {
                        choice = Some(own);
                        break;
                    }
                }
                (phi.value, choice)
            }
        };
        let current = &mut facts[dst.0 as usize];
        if next.is_none() || next == *current {
            return false;
        }
        *current = next;
        true
    }
}

impl Tracer<'_> {
    // v_readlane can recover a scalar parked by v_writelane. Trace only
    // writes to this lane. All reaching paths must supply the same original
    // operand, even when a phi closes a loop through the spill register.
    fn restored(&self, read: &Inst) -> Option<Term> {
        let Fields::Valu(valu) = &read.fields else {
            return None;
        };
        if read.name() != "v_readlane_b32" {
            return None;
        }
        let [Operand::Vector { reg, .. }, lane] = valu.src[..] else {
            return None;
        };
        let lane = immediate(lane)?;
        let mut todo = vec![read.read(Reg::V(reg))?];
        let mut visited = HashSet::new();
        let mut result = None;
        while let Some(v) = todo.pop() {
            if !visited.insert(v) {
                continue;
            }
            if let Some((b, i)) = self.join(v) {
                todo.extend(&self.p.blocks[b].phis[i].args);
                continue;
            }
            let write = self.def(v)?;
            let Fields::Valu(Valu {
                dst: Some(Operand::Vector { reg, .. }),
                src,
                ..
            }) = &write.fields
            else {
                return None;
            };
            let [data, index] = src[..] else { return None };
            if write.name() != "v_writelane_b32" {
                return None;
            }
            if immediate(index)? != lane {
                todo.push(write.read(Reg::V(*reg))?);
                continue;
            }
            let term = match data {
                Operand::Scalar { code: NULL, .. } => return None,
                _ => scalar_word(write, data, 0, false)?,
            };
            if *result.get_or_insert(term) != term {
                return None;
            }
        }
        result
    }
}

fn immediate(op: Operand) -> Option<u32> {
    match op {
        Operand::Literal(bits) => Some(bits),
        Operand::Const(code) => inline(code),
        _ => None,
    }
}

// Decode before propagation. Moves, conditional assignments and spills
// must agree about NULL and about extension of 64-bit inline integers.
fn scalar_word(inst: &Inst, op: Operand, word: usize, wide: bool) -> Option<Term> {
    match op {
        Operand::Scalar { code: NULL, .. } => Some(Term::Const(0)),
        Operand::Scalar { code, .. } => {
            let r = code.checked_add(u8::try_from(word).ok()?)?;
            inst.read(Reg::S(r)).map(Term::Value)
        }
        _ if !wide => immediate(op).map(Term::Const),
        Operand::Literal(bits) => Some(Term::Const(if word == 0 { bits } else { 0 })),
        Operand::Const(code @ 128..=208) => {
            let bits = inline(code)? as i32 as i64;
            Some(Term::Const(if word == 0 {
                bits as u32
            } else {
                (bits >> 32) as u32
            }))
        }
        _ => None,
    }
}

fn copy_source(inst: &Inst, word: usize) -> Option<Term> {
    let Fields::Sop { imm, src, .. } = &inst.fields else {
        return None;
    };
    match inst.name() {
        "s_movk_i32" => Some(Term::Const((*imm)? as i16 as i32 as u32)),
        name @ ("s_mov_b32" | "s_mov_b64") => {
            scalar_word(inst, *src.first()?, word, name == "s_mov_b64")
        }
        name @ ("s_not_b32" | "s_brev_b32") => {
            let Operand::Const(code) = *src.first()? else {
                return None;
            };
            let x = inline(code)?;
            Some(Term::Const(if name == "s_not_b32" {
                !x
            } else {
                x.reverse_bits()
            }))
        }
        "s_bfm_b32" => {
            let [Operand::Const(wc), Operand::Const(bc), ..] = src.as_slice() else {
                return None;
            };
            let width = inline(*wc)? & 31;
            let base = inline(*bc)? & 31;
            let field = 1u32.wrapping_shl(width).wrapping_sub(1);
            Some(Term::Const(field.wrapping_shl(base)))
        }
        _ => None,
    }
}

/// GFX10 inline integers and the nine floating point bit patterns.
pub(crate) fn inline(code: u8) -> Option<u32> {
    const FLOATS: [u32; 9] = [
        0x3f00_0000,
        0xbf00_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x4000_0000,
        0xc000_0000,
        0x4080_0000,
        0xc080_0000,
        0x3e22_f983,
    ];
    match code {
        128..=192 => Some(u32::from(code - 128)),
        193..=208 => Some(u32::from(code - 192).wrapping_neg()),
        _ => FLOATS.get(usize::from(code.checked_sub(240)?)).copied(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx10::{Encoding, Instruction};
    use crate::ir::{Block, Phi};

    fn program(insts: Vec<Inst>) -> Program {
        Program {
            wave64: false,
            vgprs: 16,
            inputs: Vec::new(),
            ray_sites: None,
            blocks: vec![Block {
                offset: 0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts,
                exit: Exit::End,
            }],
        }
    }

    fn scalar(code: u8) -> Operand {
        Operand::Scalar { code, dwords: 1 }
    }
    fn vector(reg: u8) -> Operand {
        Operand::Vector { reg, dwords: 1 }
    }

    fn instruction(
        encoding: Encoding,
        name: &str,
        fields: Fields,
        reads: &[(Reg, u32)],
        writes: &[(Reg, u32)],
    ) -> Inst {
        let mut machine = Instruction {
            encoding,
            opcode: 0,
            offset: 0,
            words: Vec::new(),
        };
        while machine.name() != Some(name) {
            machine.opcode += 1;
            assert!(machine.opcode < 1024, "unknown opcode {name}");
        }
        let values = |rs: &[(Reg, u32)]| rs.iter().map(|&(r, v)| (r, Value(v))).collect();
        Inst {
            machine,
            fields,
            reads: values(reads),
            writes: values(writes),
        }
    }

    fn sop(name: &str, src: Vec<Operand>, reads: &[(Reg, u32)], writes: &[(Reg, u32)]) -> Inst {
        let enc = if src.len() == 2 {
            Encoding::Sop2
        } else {
            Encoding::Sop1
        };
        let dst = writes.first().and_then(|&(r, _)| {
            if let Reg::S(code) = r {
                Some(scalar(code))
            } else {
                None
            }
        });
        instruction(
            enc,
            name,
            Fields::Sop {
                src,
                dst,
                imm: None,
            },
            reads,
            writes,
        )
    }

    #[test]
    fn inline_boundaries_and_wide_sign_extension() {
        for c in 0..=255 {
            assert_eq!(inline(c).is_some(), matches!(c,128..=208|240..=248));
        }
        assert_eq!(inline(192), Some(64));
        assert_eq!(inline(208), Some((-16i32) as u32));
        assert_eq!(inline(247), Some((-4.0f32).to_bits()));
        let mov = sop(
            "s_mov_b64",
            vec![Operand::Const(196)],
            &[],
            &[(Reg::S(0), 0), (Reg::S(1), 1)],
        );
        assert_eq!(copy_source(&mov, 1), Some(Term::Const(u32::MAX)));
        assert_eq!(scalar_word(&mov, Operand::Const(240), 1, true), None);
        assert_eq!(
            scalar_word(&mov, Operand::Literal(9), 0, true),
            Some(Term::Const(9))
        );
        assert_eq!(
            scalar_word(&mov, Operand::Literal(9), 1, true),
            Some(Term::Const(0))
        );
    }

    #[test]
    fn optimistic_phi_revises_downstream_aliases_on_conflict() {
        let phi = Phi {
            reg: Reg::S(0),
            value: Value(1),
            args: vec![Value(0), Value(2), Value(3)],
        };
        let mut facts = [Some(Term::Const(7)), None, None, None];
        let join = CopyRule::Join(&phi);
        let alias = CopyRule::Alias(Value(2), Value(1));
        assert!(join.apply(&mut facts) && alias.apply(&mut facts));
        assert_eq!(facts[2], Some(Term::Const(7)));
        facts[3] = Some(Term::Const(8));
        assert!(join.apply(&mut facts) && alias.apply(&mut facts));
        assert_eq!(facts[2], Some(Term::Value(Value(1))));
        assert!(!join.apply(&mut facts));
    }

    #[test]
    fn spill_recovery_follows_untouched_lanes_and_rejects_conflicting_paths() {
        let write = |lane, data, prev, dst| {
            instruction(
                Encoding::Vop3,
                "v_writelane_b32",
                Fields::Valu(Valu {
                    dst: Some(vector(0)),
                    src: vec![Operand::Literal(data), Operand::Literal(lane)],
                    ..Default::default()
                }),
                &[(Reg::V(0), prev)],
                &[(Reg::V(0), dst)],
            )
        };
        let read = instruction(
            Encoding::Vop3,
            "v_readlane_b32",
            Fields::Valu(Valu {
                src: vec![vector(0), Operand::Literal(2)],
                ..Default::default()
            }),
            &[(Reg::V(0), 3)],
            &[(Reg::S(1), 4)],
        );
        let mut p = program(vec![write(2, 9, 0, 1), write(1, 8, 1, 2), read]);
        p.blocks[0].phis.push(Phi {
            reg: Reg::V(0),
            value: Value(3),
            args: vec![Value(1), Value(2), Value(3)],
        });
        let result = |p: &Program| {
            Tracer::new(p, &[], HwStage::Cs, None)
                .unwrap()
                .origin(Value(4))
        };
        assert_eq!(result(&p), Term::Const(9));
        p.blocks[0].insts[1] = write(2, 8, 1, 2);
        assert_eq!(result(&p), Term::Value(Value(4)));
    }

    fn root(root: RootType, user_data: u8, slot: u8) -> RootParam {
        RootParam {
            root,
            user_data,
            slot,
            sgprs: 2,
            base_register: 0,
            table_offset_dwords: 0,
        }
    }

    #[test]
    fn shared_addition_chain_is_linear_and_wraps() {
        let mut insts = vec![sop(
            "s_mov_b32",
            vec![Operand::Const(129)],
            &[],
            &[(Reg::S(0), 0)],
        )];
        for id in 1..=4096 {
            insts.push(sop(
                "s_add_u32",
                vec![scalar(0), scalar(0)],
                &[(Reg::S(0), id - 1)],
                &[(Reg::S(0), id)],
            ));
        }
        let p = program(insts);
        let t = Tracer::new(&p, &[], HwStage::Cs, None).unwrap();
        assert_eq!(
            t.sum(Term::Value(Value(4096)), IndexMode::LaneAddress),
            Sum::immediate(0)
        );
        assert_eq!(t.sums.borrow().by_lane.len(), 4096);
        assert_eq!(
            t.sum(Term::Value(Value(31)), IndexMode::LaneAddress),
            Sum::immediate(1 << 31)
        );
    }

    #[test]
    fn first_lane_address_requires_a_plain_primary_result() {
        let mut p = program(vec![instruction(
            Encoding::Vop1,
            "v_readfirstlane_b32",
            Fields::Valu(Valu {
                src: vec![vector(2)],
                ..Default::default()
            }),
            &[(Reg::V(2), 1)],
            &[(Reg::S(2), 2), (Reg::S(3), 3)],
        )]);
        let t = Tracer::new(&p, &[], HwStage::Ps, None).unwrap();
        assert_eq!(t.first_lane(Value(2)), Some(Value(1)));
        assert_eq!(t.first_lane(Value(3)), None);
        assert_eq!(t.first_lane_source(Value(3)), Some(Value(1)));
        let Fields::Valu(op) = &mut p.blocks[0].insts[0].fields else {
            unreachable!()
        };
        op.neg = 1;
        let t = Tracer::new(&p, &[], HwStage::Ps, None).unwrap();
        assert_eq!(t.first_lane(Value(2)), None);
        assert_eq!(t.first_lane_source(Value(2)), Some(Value(1)));
    }

    #[test]
    fn failed_probe_restores_parent_and_sibling_assumptions() {
        let (mut lanes, bit) = comparison_lanes();
        let mut known = vec![(lanes.bools.not(bit), false)];
        let initial = known.clone();
        let result: Result<(), ()> = scoped(&mut known, |outer| {
            outer.push((bit, true));
            let parent = outer.clone();
            let rejected = scoped(outer, |inner| {
                inner.push((bit, false));
                Err(())
            });
            assert_eq!(*outer, parent);
            scoped(outer, |sibling| assert_eq!(*sibling, parent));
            rejected
        });
        assert!(result.is_err());
        assert_eq!(known, initial);
    }
    #[test]
    fn broadcast_offset_preserves_both_read_and_lane_identities() {
        let mut p = program(vec![instruction(
            Encoding::Vop1,
            "v_readfirstlane_b32",
            Fields::Valu(Valu {
                src: vec![vector(2)],
                ..Default::default()
            }),
            &[(Reg::V(2), 1)],
            &[(Reg::S(2), 2)],
        )]);
        p.inputs = vec![(Reg::S(0), Value(0)), (Reg::V(2), Value(1))];
        let layout = [root(RootType::Table, 0, 3)];
        let t = Tracer::new(&p, &layout, HwStage::Ps, None).unwrap();
        let read = Term::Value(Value(2));
        let addr = |mode| {
            t.address(
                [Term::Value(Value(0)), Term::Const(0)],
                read,
                u32::MAX,
                mode,
            )
            .unwrap()
        };
        assert_eq!(addr(IndexMode::ScalarRead).dynamic, Some(Value(2)));
        assert_eq!(
            addr(IndexMode::LaneAddress),
            Address {
                param: 0,
                offset: u32::MAX,
                dynamic: Some(Value(1))
            }
        );
        assert_eq!(addr(IndexMode::ScalarRead).dynamic, Some(Value(2)));
    }

    fn classify(p: &Program, words: &[u32], domain: Domain) -> Result<Source, &'static str> {
        let t = Tracer::new(p, &[], HwStage::Ps, None).unwrap();
        t.classify(
            words.iter().map(|&n| t.origin(Value(n))).collect(),
            domain,
            DescriptorPath::default(),
            &mut vec![],
            None,
        )
    }

    #[test]
    fn scc_and_lane_masks_keep_set_clear_order_and_shared_words() {
        let mut p = program(vec![
            sop(
                "s_cselect_b32",
                vec![Operand::Const(129), Operand::Const(130)],
                &[(Reg::Scc, 0)],
                &[(Reg::S(0), 2)],
            ),
            sop(
                "s_mov_b32",
                vec![Operand::Literal(42)],
                &[],
                &[(Reg::S(1), 3)],
            ),
            instruction(
                Encoding::Vop2,
                "v_cndmask_b32",
                Fields::Valu(Valu {
                    dst: Some(vector(0)),
                    src: vec![Operand::Const(130), Operand::Const(129), scalar(8)],
                    ..Default::default()
                }),
                &[(Reg::S(8), 1)],
                &[(Reg::V(0), 4)],
            ),
        ]);
        p.inputs = vec![(Reg::Scc, Value(0)), (Reg::S(8), Value(1))];
        let args = vec![Source::Constant(vec![1, 42]), Source::Constant(vec![2, 42])];
        assert_eq!(
            classify(&p, &[2, 3], Domain::Uniform),
            Ok(Source::Select {
                scc: Value(0),
                args: args.clone()
            })
        );
        assert_eq!(
            classify(&p, &[4, 3], Domain::PerLane),
            Ok(Source::Lanes {
                mask: Value(1),
                args
            })
        );
    }

    #[test]
    fn mixed_masks_fail_before_expanding_arms() {
        let mut p = program(Vec::new());
        for n in 0..2 {
            p.blocks[0].insts.push(instruction(
                Encoding::Vop2,
                "v_cndmask_b32",
                Fields::Valu(Valu {
                    dst: Some(vector(n)),
                    src: vec![Operand::Const(128), Operand::Const(129), scalar(n)],
                    ..Default::default()
                }),
                &[(Reg::S(n), n.into())],
                &[(Reg::V(n), u32::from(n) + 2)],
            ));
        }
        assert_eq!(
            classify(&p, &[2, 3], Domain::PerLane),
            Err("a descriptor chosen per lane by several masks")
        );
    }

    #[test]
    fn nested_conditional_moves_respect_join_limit() {
        let mut p = program(vec![sop(
            "s_mov_b32",
            vec![Operand::Const(128)],
            &[],
            &[(Reg::S(0), 0)],
        )]);
        for n in 1..=MAX_JOINS as u32 + 1 {
            p.blocks[0].insts.push(sop(
                "s_cmov_b32",
                vec![Operand::Const(129)],
                &[(Reg::Scc, 90), (Reg::S(0), n - 1)],
                &[(Reg::S(0), n)],
            ));
        }
        let valid = classify(&p, &[MAX_JOINS as u32], Domain::Uniform).unwrap();
        assert_eq!(valid.leaves().len(), MAX_JOINS + 1);
        assert_eq!(
            classify(&p, &[MAX_JOINS as u32 + 1], Domain::Uniform),
            Err("a descriptor joined too often")
        );
    }

    fn load_global(offset: i16, first: u32) -> Inst {
        instruction(
            Encoding::Global,
            "global_load_dwordx2",
            Fields::Flat {
                dst: Some(vector(0)),
                addr: Some(vector(3)),
                saddr: Some(scalar(0)),
                data: None,
                offset,
                lds: false,
                cache: Default::default(),
            },
            &[(Reg::S(0), 0), (Reg::S(1), 1), (Reg::V(3), 2)],
            &[(Reg::V(0), first), (Reg::V(1), first + 1)],
        )
    }

    #[test]
    fn per_lane_fetch_checks_alignment_across_wrapping_offsets() {
        let mut p = program(vec![
            sop(
                "s_mov_b32",
                vec![Operand::Const(128)],
                &[],
                &[(Reg::S(1), 1)],
            ),
            load_global(-8, 3),
            load_global(0, 5),
        ]);
        p.inputs = vec![(Reg::S(0), Value(0)), (Reg::V(3), Value(2))];
        let layout = [root(RootType::Table, 0, 1)];
        let fetch = |p: &Program| {
            let t = Tracer::new(p, &layout, HwStage::Ps, None).unwrap();
            t.fetched(&[4, 5, 6].map(|x| Term::Value(Value(x))), &mut vec![])
        };
        assert_eq!(
            fetch(&p),
            Ok(Some(Source::Fetched {
                load: (0, 1),
                first: 1
            }))
        );
        p.blocks[0].insts[2] = load_global(4, 5);
        assert_eq!(
            fetch(&p),
            Err("a descriptor read from the first lane of loads that do not line up")
        );
    }

    fn scalar_load(offset: i32, first: u32, soffset: Operand) -> Inst {
        instruction(
            Encoding::Smem,
            "s_load_dwordx4",
            Fields::Smem {
                base: scalar(0),
                data: Some(Operand::Scalar { code: 4, dwords: 4 }),
                offset,
                soffset,
                cache: Default::default(),
            },
            &[(Reg::S(0), 0), (Reg::S(1), 1), (Reg::S(3), 3)],
            &[
                (Reg::S(4), first),
                (Reg::S(5), first + 1),
                (Reg::S(6), first + 2),
                (Reg::S(7), first + 3),
            ],
        )
    }

    #[test]
    fn indexed_view_preserves_table_precedence_and_shift_mask() {
        let mut p = program(vec![
            sop(
                "s_mov_b32",
                vec![Operand::Const(128)],
                &[],
                &[(Reg::S(1), 1)],
            ),
            sop(
                "s_lshl_b32",
                vec![scalar(11), Operand::Literal(37)],
                &[(Reg::S(11), 2)],
                &[(Reg::S(3), 3)],
            ),
            scalar_load(-4, 4, scalar(3)),
        ]);
        p.inputs = vec![(Reg::S(0), Value(0)), (Reg::S(11), Value(2))];
        let layout = [
            root(RootType::Table, 0, 7),
            root(RootType::Table, 0, 9),
            root(RootType::Constants, 10, 8),
        ];
        let t = Tracer::new(&p, &layout, HwStage::Ps, None).unwrap();
        let out = track(&p, &layout, HwStage::Ps, None).unwrap();
        assert_eq!(out.params, vec![(Value(0), 0, 0), (Value(2), 2, 1)]);
        let mut d = Descriptor {
            site: (0, 3),
            role: Role::Resource,
            source: Source::Loaded {
                load: (0, 2),
                first: 1,
            },
        };
        assert_eq!(
            t.root_indexed_view(&d, &out.scalar),
            Some(RootIndexedView {
                table_slot: 7,
                constant_slot: 8,
                constant_dword: 1,
                byte_offset: 0,
                shift: 5
            })
        );
        d.role = Role::Sampler;
        assert!(t.root_indexed_view(&d, &out.scalar).is_none());
    }

    fn read_first(v: u32, dst: u32) -> Inst {
        instruction(
            Encoding::Vop1,
            "v_readfirstlane_b32",
            Fields::Valu(Valu {
                dst: Some(scalar(10)),
                src: vec![vector(0)],
                ..Default::default()
            }),
            &[(Reg::V(0), v), (Reg::S(EXEC), 20)],
            &[(Reg::S(10), dst)],
        )
    }

    #[test]
    fn per_lane_scalar_copies_need_one_static_address() {
        let mov = |src, dst, old| {
            instruction(
                Encoding::Vop1,
                "v_mov_b32",
                Fields::Valu(Valu {
                    dst: Some(vector(0)),
                    src: vec![scalar(5)],
                    ..Default::default()
                }),
                &[(Reg::S(5), src), (Reg::V(0), old)],
                &[(Reg::V(0), dst)],
            )
        };
        let mut p = program(vec![
            sop(
                "s_mov_b32",
                vec![Operand::Const(128)],
                &[],
                &[(Reg::S(1), 1)],
            ),
            scalar_load(16, 4, scalar(NULL)),
            mov(5, 8, 2),
            scalar_load(16, 9, scalar(NULL)),
            mov(10, 13, 8),
            read_first(13, 14),
        ]);
        p.inputs = vec![(Reg::S(0), Value(0)), (Reg::V(0), Value(2))];
        let layout = [root(RootType::Table, 0, 1)];
        let inspect = |p: &Program| {
            let t = Tracer::new(p, &layout, HwStage::Ps, None).unwrap();
            (
                t.lane_copies(&[Term::Value(Value(14))]),
                t.lane_copied.take(),
            )
        };
        assert_eq!(
            inspect(&p),
            (
                Some(Source::Loaded {
                    load: (0, 1),
                    first: 1
                }),
                vec![(0, 1), (0, 3)]
            )
        );
        p.blocks[0].insts[3] = scalar_load(32, 9, scalar(NULL));
        assert_eq!(inspect(&p), (None, vec![]));
    }

    fn compare() -> Inst {
        instruction(
            Encoding::Vopc,
            "v_cmp_eq_u32",
            Fields::Valu(Valu {
                dst: Some(scalar(106)),
                src: vec![vector(0), scalar(10)],
                ..Default::default()
            }),
            &[(Reg::V(0), 0), (Reg::S(10), 1), (Reg::S(EXEC), 20)],
            &[(Reg::S(106), 21)],
        )
    }

    fn comparison_lanes() -> (Structured, Bool) {
        let mut p = program(vec![compare()]);
        p.inputs = vec![
            (Reg::V(0), Value(0)),
            (Reg::S(10), Value(1)),
            (Reg::S(EXEC), Value(20)),
        ];
        let lanes = crate::structure::structure(&p).unwrap();
        let mask = lanes.masks[&Value(21)];
        assert_ne!(mask, Bool::TRUE);
        assert_ne!(mask, Bool::FALSE);
        (lanes, mask)
    }

    #[test]
    fn waterfall_requires_exact_retry_and_commits_only_complete_proofs() {
        let access = instruction(
            Encoding::Sopp,
            "s_nop",
            Fields::Sopp { imm: 0 },
            &[(Reg::S(EXEC), 22)],
            &[],
        );
        let tail = instruction(
            Encoding::Sopp,
            "s_cbranch_execnz",
            Fields::Sopp { imm: 0 },
            &[(Reg::S(EXEC), 23)],
            &[],
        );
        let mut p = program(vec![read_first(0, 1), compare(), access, tail]);
        p.blocks[0].exit = Exit::Branch {
            taken: 0,
            not_taken: 1,
        };
        p.blocks.push(program(vec![]).blocks.remove(0));
        p.inputs = vec![(Reg::V(0), Value(0))];
        let (mut lanes, selected) = comparison_lanes();
        let retry = lanes.bools.not(selected);
        lanes.masks.extend([
            (Value(20), Bool::TRUE),
            (Value(22), selected),
            (Value(23), selected),
        ]);
        let proof = ProofInputs {
            accesses: vec![2],
            reads: vec![Value(1), Value(1)],
            loads: vec![],
        };
        let check = |l: &Structured, out: &mut Waterfall| {
            let t = Tracer::new(&p, &[], HwStage::Ps, Some(l)).unwrap();
            t.waterfall(l, 0, &proof, out)
        };
        let mut out = Waterfall::default();
        assert_eq!(
            check(&lanes, &mut out),
            Err("a waterfall loop whose retry does not keep the lanes still waiting")
        );
        assert_eq!(out, Waterfall::default());
        lanes.masks.insert(Value(23), retry);
        check(&lanes, &mut out).unwrap();
        assert_eq!(out.compares, vec![(0, 1)]);
        assert_eq!(out.reads, vec![Value(1)]);
        lanes.masks.insert(Value(22), Bool::TRUE);
        assert_eq!(
            check(&lanes, &mut out),
            Err("a waterfall loop whose compares do not select the access's lanes")
        );
        assert_eq!(out.compares, vec![(0, 1)]);
    }

    #[test]
    fn stage_b_guard_is_scoped_to_one_descriptor_access() {
        let mut p = program(vec![]);
        p.blocks[0].exit = Exit::Branch {
            taken: 1,
            not_taken: 2,
        };
        p.inputs.push((Reg::S(1), Value(1)));
        for n in 1..=3 {
            p.blocks.push(Block {
                offset: 4 * n,
                preds: if n == 3 { vec![1, 2] } else { vec![0] },
                phis: vec![],
                insts: vec![],
                exit: if n == 3 { Exit::End } else { Exit::Jump(3) },
            });
        }
        p.blocks[1].insts.push(sop(
            "s_mov_b32",
            vec![Operand::Literal(42)],
            &[],
            &[(Reg::S(1), 2)],
        ));
        p.blocks[3].phis.push(Phi {
            reg: Reg::S(1),
            value: Value(3),
            args: vec![Value(2), Value(1)],
        });
        let use_site = sop(
            "s_mov_b32",
            vec![scalar(1)],
            &[(Reg::S(1), 3)],
            &[(Reg::S(5), 4)],
        );
        p.blocks[3].insts.push(use_site.clone());
        let (mut lanes, guard) = comparison_lanes();
        let other = lanes.bools.not(guard);
        lanes.reach = vec![Bool::TRUE, guard, other, Bool::TRUE];
        lanes.exits = vec![
            LaneExit::Branch {
                when: guard,
                taken: 1,
                not_taken: 2,
            },
            LaneExit::Jump(3),
            LaneExit::Jump(3),
            LaneExit::End,
        ];
        lanes.guards = vec![vec![], vec![None], vec![], vec![Some(guard), None]];
        let t = Tracer::new(&p, &[], HwStage::Ps, Some(&lanes)).unwrap();
        t.set_block(Some(3));
        let resolve = |i| t.descriptor(&use_site, &scalar(1), (3, i));
        assert_eq!(resolve(0), Ok((Source::Constant(vec![42]), vec![])));
        assert_eq!(resolve(1), Err("a descriptor neither loaded nor built"));
        assert_eq!(t.cursor.get().guard, None);
        assert_eq!(t.cursor.get().block, Some(3));
    }

    #[test]
    fn untracked_high_half_is_never_a_compute_memory_fallback() {
        let mut p = program(vec![
            sop(
                "s_mov_b32",
                vec![Operand::Literal(1)],
                &[],
                &[(Reg::S(1), 1)],
            ),
            scalar_load(0, 4, scalar(NULL)),
        ]);
        p.inputs = vec![(Reg::S(0), Value(0))];
        p.blocks[0].insts[1].machine.offset = 64;
        let layout = [root(RootType::Table, 0, 0)];
        assert!(matches!(
            track(&p, &layout, HwStage::Cs, None),
            Err(ShaderError::Unsupported {
                offset: 64,
                what: "an address with an untracked high half"
            })
        ));
        assert_eq!(
            track(&p, &[], HwStage::Cs, None).unwrap().scalar[0].1.param,
            MEMORY
        );
        assert!(matches!(
            track(&p, &[], HwStage::Ps, None),
            Err(ShaderError::Unsupported {
                offset: 64,
                what: "an address in an SGPR that is no root parameter"
            })
        ));
    }

    #[test]
    fn reachability_requires_a_nonempty_path_even_on_cycles() {
        let mut p = program(vec![]);
        p.blocks.resize(4, p.blocks[0].clone());
        p.blocks[0].exit = Exit::Jump(1);
        p.blocks[1].exit = Exit::Branch {
            taken: 2,
            not_taken: 2,
        };
        p.blocks[2].exit = Exit::Jump(1);
        let t = Tracer::new(&p, &[], HwStage::Ps, None).unwrap();
        for from in 0..4 {
            for to in 0..4 {
                assert_eq!(
                    t.reaches_any(from, std::iter::once(to)),
                    from != 3 && matches!(to, 1 | 2)
                );
            }
        }
        assert!(t.at_or_after(0, [3, 3, 2].into_iter()));
        assert!(!t.at_or_after(0, [3, 3].into_iter()));
        assert!(t.at_or_after(3, [3].into_iter()));
        assert!(!t.at_or_after(1, std::iter::empty()));
    }

    #[test]
    fn lane_phi_keeps_predecessor_positions_for_inactive_arms() {
        let mut p = program(vec![]);
        p.blocks[0].exit = Exit::Branch {
            taken: 1,
            not_taken: 2,
        };
        for n in 1..=2 {
            let copy = instruction(
                Encoding::Vop1,
                "v_mov_b32",
                Fields::Valu(Valu {
                    dst: Some(vector(0)),
                    src: vec![Operand::Literal(n)],
                    ..Default::default()
                }),
                &[],
                &[(Reg::V(0), n)],
            );
            p.blocks.push(Block {
                offset: 4 * n as usize,
                preds: vec![0],
                phis: vec![],
                insts: vec![copy],
                exit: Exit::Jump(3),
            });
        }
        p.blocks.push(Block {
            offset: 12,
            preds: vec![2, 1],
            phis: vec![Phi {
                reg: Reg::V(0),
                value: Value(3),
                args: vec![Value(2), Value(1)],
            }],
            insts: vec![],
            exit: Exit::End,
        });
        let (mut lanes, yes) = comparison_lanes();
        let no = lanes.bools.not(yes);
        lanes.reach = vec![Bool::TRUE, yes, no, Bool::TRUE];
        lanes.exits = vec![
            LaneExit::Branch {
                when: yes,
                taken: 1,
                not_taken: 2,
            },
            LaneExit::Jump(3),
            LaneExit::Jump(3),
            LaneExit::End,
        ];
        lanes.guards = vec![vec![], vec![Some(yes)], vec![Some(no)], vec![]];
        let t = Tracer::new(&p, &[], HwStage::Ps, Some(&lanes)).unwrap();
        let mut known = vec![(yes, true)];
        let result = t.classify(
            vec![Term::Value(Value(3))],
            Domain::PerLane,
            DescriptorPath::default(),
            &mut known,
            None,
        );
        assert_eq!(
            result,
            Ok(Source::LanePhi {
                block: 3,
                args: vec![None, Some(Source::Constant(vec![1]))]
            })
        );
        assert_eq!(known, vec![(yes, true)]);

        let phi = Term::Value(Value(3));
        for (block, expected) in [(1, Value(1)), (2, Value(2)), (3, Value(3))] {
            t.cursor.set(TraceCursor {
                block: Some(block),
                guard: None,
            });
            assert_eq!(t.live(phi), Term::Value(expected));
        }
    }

    #[test]
    fn pc_join_uses_selected_byte_address_without_adding_pc_twice() {
        let pc = |id, offset| {
            let mut inst = sop(
                "s_getpc_b64",
                vec![],
                &[],
                &[(Reg::S(0), id), (Reg::S(1), id + 1)],
            );
            inst.machine.offset = offset;
            inst
        };
        let mut p = program(vec![pc(0, 32), pc(2, 80)]);
        p.blocks[0].phis = vec![
            Phi {
                reg: Reg::S(0),
                value: Value(4),
                args: vec![Value(0), Value(2)],
            },
            Phi {
                reg: Reg::S(1),
                value: Value(5),
                args: vec![Value(1), Value(3)],
            },
        ];
        let t = Tracer::new(&p, &[], HwStage::Ps, None).unwrap();
        let addr = |v| {
            t.address(
                [Term::Value(Value(v)), Term::Value(Value(v + 1))],
                Term::Const(4),
                0,
                IndexMode::LaneAddress,
            )
            .unwrap()
        };
        assert_eq!(
            addr(0),
            Address {
                param: CODE,
                offset: 40,
                dynamic: None
            }
        );
        assert_eq!(
            addr(4),
            Address {
                param: CODE,
                offset: 4,
                dynamic: Some(Value(4))
            }
        );
    }
}
