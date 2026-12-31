//! Optimization of the symbolic DXIL module before LLVM numbering.
//!
//! The cache key includes the pass mask. Within a round, choose representatives
//! in dominator preorder, run the Pegasus transforms, then update control flow.
//! Even the order of interning folded constants affects the serialized module.
//!
//! Value numbering has two lifetimes. A pure expression is available throughout
//! its dominator subtree. A mutable read or lane operation expires at the next
//! write or block boundary. [`FIXED`] lets qualifying reads use the longer lifetime.
//! Branch facts follow dominance too, but apply only after a unique incoming
//! edge establishes the condition. Phi inputs belong to their incoming edges.
//!
//! Arithmetic folding is restricted to integers. Preserve floating-point
//! operand order, signed zeros and NaN payloads, including through bitcasts.
//! Only comparisons of two literal f32 values use floating-point evaluation.

use std::hash::{Hash, Hasher};

use super::{
    Attr, Bin, Cast, Const, FastMap, Func, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef, V,
    for_each_operand, pred, rewrite_operands, successors,
};
use crate::emit::shader;

// Public bit positions are also the PEGASUS_SHADER_OPT setting.
/// Trace live SSA dependencies and discard unused declarations.
pub const DEAD: u32 = 1 << 0;
/// Fold constants, trivial joins and branches with a known outcome.
pub const FOLD: u32 = 1 << 1;
/// Number pure expressions across dominated blocks.
pub const REUSE: u32 = 1 << 2;
/// Propagate facts established by a unique incoming branch.
pub const FACTS: u32 = 1 << 3;
/// Reuse reads and lane operations in a block until the next write.
pub const LOADS: u32 = 1 << 4;
/// Lowering can skip the cross-wave first-lane election with full EXEC.
pub const FIRST: u32 = 1 << 5;
/// Dominator-scoped CSE for reads from immutable buffers and host tables.
pub const FIXED: u32 = 1 << 6;

const VALUE_PASSES: u32 = FOLD | REUSE | FACTS | LOADS | FIXED;
pub const MODULE: u32 = VALUE_PASSES | DEAD;
pub const ALL: u32 = FIRST | MODULE;

/// Shader flags required by the reachable IR, including operand-only types.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    pub wave_ops: bool,
    pub int64: bool,
    pub native_16bit: bool,
    /// Includes typed reads whose handle properties could not be decoded.
    pub typed_uav_loads: bool,
    pub heap_views: bool,
    pub heap_samplers: bool,
    pub atomic64: bool,
    /// A raw, structured, or RTAS buffer handle annotation (`shape == 11 | 12 | 16`).
    pub raw_buffers: bool,
}

impl Usage {
    fn include_type(&mut self, ty: &TypeDef) {
        match ty {
            TypeDef::Int(64) => self.int64 = true,
            TypeDef::Int(16) | TypeDef::Half => self.native_16bit = true,
            _ => {}
        }
    }
}

/// Single slot inside [`ExprTable`]; `inst == u32::MAX` denotes an unoccupied bucket.
#[derive(Clone, Copy)]
struct ExprBucket {
    sig: u64,
    inst: u32,
}

impl ExprBucket {
    const EMPTY: Self = Self {
        sig: 0,
        inst: u32::MAX,
    };

    #[inline]
    fn is_empty(self) -> bool {
        self.inst == u32::MAX
    }
}

/// Outcome of querying [`ExprTable::probe_or_insert`].
#[derive(Debug)]
enum ExprLookup {
    /// Matched an already-live equivalent instruction.
    Matched(V),
    /// Inserted this instruction with the returned 64-bit signature.
    Stored(u64),
    /// Instruction opcode does not participate in expression numbering.
    Skipped,
}

/// Robin Hood open-addressed table of instruction indices keyed by structural
/// equivalence over `insts` and `types`, using backward-shift removal so scope
/// exits leave zero tombstones and lookups allocate zero heap memory.
#[derive(Default)]
struct ExprTable {
    buckets: Vec<ExprBucket>,
    occupied: usize,
}

#[inline]
fn commutes_as_int(op: Bin, ty: &TypeDef) -> bool {
    matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
        && matches!(ty, TypeDef::Int(_))
}

#[inline]
fn canonical_bin_pair(op: Bin, ty: &TypeDef, lhs: V, rhs: V) -> (V, V) {
    if commutes_as_int(op, ty) && rhs < lhs {
        (rhs, lhs)
    } else {
        (lhs, rhs)
    }
}

#[inline]
fn expr_signature(insts: &[Inst], types: &[TypeDef], inst_id: u32) -> Option<u64> {
    let entry = &insts[inst_id as usize];
    let mut hasher = FxHasher::default();
    match &entry.op {
        Op::Bin(op, lhs, rhs) => {
            // Commute integer associative/commutative ops only; float operand
            // order must be preserved for deterministic NaN payload propagation.
            let (first, second) = canonical_bin_pair(*op, &types[entry.ty.0 as usize], *lhs, *rhs);
            hasher.mix(0x10);
            hasher.mix(u64::from(*op as u8));
            first.hash(&mut hasher);
            second.hash(&mut hasher);
        }
        Op::Cast(op, src) => {
            hasher.mix(0x20);
            hasher.mix(u64::from(*op as u8));
            hasher.mix(u64::from(entry.ty.0));
            src.hash(&mut hasher);
        }
        Op::Cmp(code, lhs, rhs) => {
            hasher.mix(0x30);
            hasher.mix(u64::from(*code));
            lhs.hash(&mut hasher);
            rhs.hash(&mut hasher);
        }
        Op::Select(cond, when_t, when_f) => {
            hasher.mix(0x40);
            cond.hash(&mut hasher);
            when_t.hash(&mut hasher);
            when_f.hash(&mut hasher);
        }
        Op::Extract(agg, field) => {
            hasher.mix(0x50);
            agg.hash(&mut hasher);
            hasher.mix(u64::from(*field));
        }
        Op::Call(callee, call_args) => {
            hasher.mix(0x60);
            hasher.mix(u64::from(*callee));
            hasher.mix(call_args.len() as u64);
            for arg in call_args {
                arg.hash(&mut hasher);
            }
        }
        Op::Gep(pointee, base, indices) => {
            hasher.mix(0x70);
            hasher.mix(u64::from(pointee.0));
            base.hash(&mut hasher);
            hasher.mix(indices.len() as u64);
            for idx_val in indices {
                idx_val.hash(&mut hasher);
            }
        }
        Op::Load(addr) => {
            hasher.mix(0x80);
            addr.hash(&mut hasher);
        }
        _ => return None,
    }
    Some(hasher.finish())
}

#[inline]
fn expr_matches(insts: &[Inst], types: &[TypeDef], lhs_id: u32, rhs_id: u32) -> bool {
    let left = &insts[lhs_id as usize];
    let right = &insts[rhs_id as usize];
    match (&left.op, &right.op) {
        (Op::Bin(op_l, a_l, b_l), Op::Bin(op_r, a_r, b_r)) => {
            if op_l != op_r {
                return false;
            }
            let pair_l = canonical_bin_pair(*op_l, &types[left.ty.0 as usize], *a_l, *b_l);
            let pair_r = canonical_bin_pair(*op_r, &types[right.ty.0 as usize], *a_r, *b_r);
            pair_l == pair_r
        }
        (Op::Cast(op_l, src_l), Op::Cast(op_r, src_r)) => {
            op_l == op_r && left.ty == right.ty && src_l == src_r
        }
        (Op::Cmp(p_l, a_l, b_l), Op::Cmp(p_r, a_r, b_r)) => p_l == p_r && a_l == a_r && b_l == b_r,
        (Op::Select(c_l, t_l, f_l), Op::Select(c_r, t_r, f_r)) => {
            c_l == c_r && t_l == t_r && f_l == f_r
        }
        (Op::Extract(agg_l, idx_l), Op::Extract(agg_r, idx_r)) => agg_l == agg_r && idx_l == idx_r,
        (Op::Call(fn_l, args_l), Op::Call(fn_r, args_r)) => fn_l == fn_r && args_l == args_r,
        (Op::Gep(ty_l, base_l, idx_l), Op::Gep(ty_r, base_r, idx_r)) => {
            ty_l == ty_r && base_l == base_r && idx_l == idx_r
        }
        (Op::Load(ptr_l), Op::Load(ptr_r)) => ptr_l == ptr_r,
        _ => false,
    }
}

impl ExprTable {
    fn place_entry(&mut self, mut incoming: ExprBucket) {
        let mask = self.buckets.len() - 1;
        let mut pos = (incoming.sig as usize) & mask;
        let mut dist = 0usize;
        loop {
            let resident = self.buckets[pos];
            if resident.is_empty() {
                self.buckets[pos] = incoming;
                self.occupied += 1;
                return;
            }
            let resident_dist = pos.wrapping_sub(resident.sig as usize) & mask;
            if resident_dist < dist {
                self.buckets[pos] = incoming;
                incoming = resident;
                dist = resident_dist;
            }
            pos = (pos + 1) & mask;
            dist += 1;
        }
    }

    fn rehash(&mut self, target_cap: usize) {
        let previous = std::mem::replace(&mut self.buckets, vec![ExprBucket::EMPTY; target_cap]);
        self.occupied = 0;
        for entry in previous {
            if !entry.is_empty() {
                self.place_entry(entry);
            }
        }
    }

    fn probe_or_insert(&mut self, insts: &[Inst], types: &[TypeDef], inst_id: u32) -> ExprLookup {
        let Some(sig) = expr_signature(insts, types, inst_id) else {
            return ExprLookup::Skipped;
        };
        if !self.buckets.is_empty() {
            let mask = self.buckets.len() - 1;
            let mut pos = (sig as usize) & mask;
            let mut dist = 0usize;
            loop {
                let cur = self.buckets[pos];
                if cur.is_empty() {
                    break;
                }
                let cur_dist = pos.wrapping_sub(cur.sig as usize) & mask;
                if cur_dist < dist {
                    break;
                }
                if cur.sig == sig && expr_matches(insts, types, cur.inst, inst_id) {
                    return ExprLookup::Matched(V::Inst(cur.inst));
                }
                pos = (pos + 1) & mask;
                dist += 1;
            }
        }
        if self.buckets.is_empty() || (self.occupied + 1) * 4 > self.buckets.len() * 3 {
            let grown = (self.buckets.len() * 2).max(16);
            self.rehash(grown);
        }
        self.place_entry(ExprBucket { sig, inst: inst_id });
        ExprLookup::Stored(sig)
    }

    fn remove(&mut self, sig: u64, inst_id: u32) {
        if self.buckets.is_empty() {
            return;
        }
        let mask = self.buckets.len() - 1;
        let mut pos = (sig as usize) & mask;
        loop {
            let cur = self.buckets[pos];
            debug_assert!(!cur.is_empty(), "ExprTable::remove called on absent entry");
            if cur.is_empty() {
                return;
            }
            if cur.inst == inst_id {
                break;
            }
            pos = (pos + 1) & mask;
        }
        loop {
            let next_pos = (pos + 1) & mask;
            let follower = self.buckets[next_pos];
            if follower.is_empty() || (next_pos.wrapping_sub(follower.sig as usize) & mask) == 0 {
                self.buckets[pos] = ExprBucket::EMPTY;
                break;
            }
            self.buckets[pos] = follower;
            pos = next_pos;
        }
        self.occupied -= 1;
    }

    #[inline]
    fn reset(&mut self) {
        if self.occupied != 0 {
            self.buckets.fill(ExprBucket::EMPTY);
            self.occupied = 0;
        }
    }
}

/// Pre-scanned metadata for [`FIXED`] immutable buffer load identification.
pub(super) struct ReadonlyBufferCatalog {
    pub(super) load_fns: Vec<bool>,
    pub(super) annotate_fn: Option<u32>,
    pub(super) bind_fn: Option<u32>,
    pub(super) no_buffer_writes: bool,
}

/// Pre-classified `dx.op` feature bucket used by [`Module::usage`].
#[derive(Clone, Copy)]
enum OpFeatureTag {
    Plain,
    WaveQuad,
    HeapHandle,
    AtomicI64,
    TypedRead,
}

/// Optimizer view of the same forward CFG used for loop normalization.
pub(in crate::emit) struct Tree {
    pub(in crate::emit) order: Vec<usize>,
    pub(in crate::emit) children: Vec<Vec<usize>>,
    /// Parallel edges count separately when establishing branch facts.
    pub(in crate::emit) preds: Vec<Vec<usize>>,
    /// Immediate dominator of each block (`usize::MAX` if unreachable, 0 for entry).
    pub(in crate::emit) idom: Vec<usize>,
}

// Use LLVM's fcmp bit assignments for all four comparison outcomes. Integer
// predicates use just the three ordered bits, even for signed comparisons.
const EQUAL: u8 = 1;
const GREATER: u8 = 2;
const LESS: u8 = 4;
const UNORDERED: u8 = 8;

fn integer_outcomes(code: u8) -> Option<u8> {
    Some(match code {
        pred::EQ => EQUAL,
        pred::NE => LESS | GREATER,
        pred::IUGT | pred::SGT => GREATER,
        pred::IUGE | pred::SGE => GREATER | EQUAL,
        pred::IULT | pred::SLT => LESS,
        pred::IULE | pred::SLE => LESS | EQUAL,
        _ => return None,
    })
}

fn opposite(code: u8) -> Option<u8> {
    // LLVM numbers each four-predicate group GT, GE, LT, LE.
    Some(match code {
        0..=pred::TRUE => code ^ pred::TRUE,
        pred::EQ | pred::NE => code ^ 1,
        pred::IUGT..=pred::IULE => pred::IUGT + (pred::IULE - code),
        pred::SGT..=pred::SLE => pred::SGT + (pred::SLE - code),
        _ => return None,
    })
}

fn outcome<T: PartialOrd>(a: T, b: T) -> u8 {
    use std::cmp::Ordering;
    match a.partial_cmp(&b) {
        Some(Ordering::Less) => LESS,
        Some(Ordering::Equal) => EQUAL,
        Some(Ordering::Greater) => GREATER,
        None => UNORDERED,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TriBool {
    Unknown,
    False,
    True,
}

/// Scoped branch-dominance knowledge with checkpoint/rollback undo trails
/// so dominator-tree traversal avoids cloning tables per block.
struct BranchFacts {
    known_i1: Vec<TriBool>,
    i1_trail: Vec<u32>,
    known_cmp: FastMap<(u8, V, V), bool>,
    cmp_trail: Vec<(u8, V, V)>,
}

impl BranchFacts {
    fn with_inst_count(inst_count: usize) -> Self {
        Self {
            known_i1: vec![TriBool::Unknown; inst_count],
            i1_trail: Vec::new(),
            known_cmp: FastMap::default(),
            cmp_trail: Vec::new(),
        }
    }

    #[inline]
    fn checkpoint(&self) -> (usize, usize) {
        (self.i1_trail.len(), self.cmp_trail.len())
    }

    fn rollback(&mut self, mark: (usize, usize)) {
        for inst_id in self.i1_trail.drain(mark.0..) {
            self.known_i1[inst_id as usize] = TriBool::Unknown;
        }
        for cmp_key in self.cmp_trail.drain(mark.1..) {
            self.known_cmp.remove(&cmp_key);
        }
    }

    #[inline]
    fn record_i1(&mut self, inst_id: u32, holds: bool) -> bool {
        let slot = &mut self.known_i1[inst_id as usize];
        if *slot != TriBool::Unknown {
            return false;
        }
        *slot = if holds { TriBool::True } else { TriBool::False };
        self.i1_trail.push(inst_id);
        true
    }

    #[inline]
    fn record_cmp(&mut self, pred_code: u8, lhs: V, rhs: V, holds: bool) {
        let cmp_key = (pred_code, lhs, rhs);
        if let std::collections::hash_map::Entry::Vacant(slot) = self.known_cmp.entry(cmp_key) {
            slot.insert(holds);
            self.cmp_trail.push(cmp_key);
        }
    }

    #[inline]
    fn has_i1_facts(&self) -> bool {
        !self.i1_trail.is_empty()
    }

    #[inline]
    fn subst_i1(&self, val: V, yes: V, no: V) -> V {
        let V::Inst(inst_id) = val else {
            return val;
        };
        match self.known_i1[inst_id as usize] {
            TriBool::True => yes,
            TriBool::False => no,
            TriBool::Unknown => val,
        }
    }
}

/// Independent scopes for expressions that survive a write and for those
/// valid only in the current uninterrupted part of a block.
struct Available {
    passes: u32,
    effects: Vec<Effect>,
    fixed: Option<ReadonlyBufferCatalog>,
    dominating: ExprTable,
    trail: Vec<(u64, u32)>,
    local: ExprTable,
}

impl Available {
    fn new(module: &Module, passes: u32) -> Self {
        Self {
            passes,
            effects: module.effects(),
            fixed: (passes & FIXED != 0).then(|| module.build_readonly_catalog()),
            dominating: ExprTable::default(),
            trail: Vec::new(),
            local: ExprTable::default(),
        }
    }

    fn rollback(&mut self, mark: usize) {
        for (sig, id) in self.trail.drain(mark..) {
            self.dominating.remove(sig, id);
        }
    }

    /// Identical reads have identical immutability evidence. When FIXED
    /// covers a read, the wider table subsumes LOADS even within a block.
    fn lookup(&mut self, module: &Module, id: u32) -> Option<V> {
        let across_blocks = match module.class(id, |callee| self.effects[callee]) {
            Effect::Writes => {
                self.local.reset();
                return None;
            }
            Effect::Pure if self.passes & REUSE == 0 => return None,
            Effect::Pure => true,
            Effect::Reads => self
                .fixed
                .as_ref()
                .is_some_and(|cat| module.is_readonly_buf_load(id, cat)),
            Effect::Lanes => false,
        };
        let table = if across_blocks {
            &mut self.dominating
        } else if self.passes & LOADS != 0 {
            &mut self.local
        } else {
            return None;
        };
        match table.probe_or_insert(&module.insts, &module.types, id) {
            ExprLookup::Matched(value) => Some(value),
            ExprLookup::Stored(sig) if across_blocks => {
                self.trail.push((sig, id));
                None
            }
            _ => None,
        }
    }
}

/// Integer constants are interned sign-extended, while arithmetic and logical
/// shifts operate on the low `bits` bits. Keep that conversion at the boundary.
#[derive(Clone, Copy)]
struct Width(u32);

impl Width {
    fn mask(self) -> u64 {
        u64::MAX
            .checked_shr(64u32.saturating_sub(self.0))
            .unwrap_or(0)
    }

    fn signed(self, raw: u64) -> i64 {
        let shift = 64u32.saturating_sub(self.0);
        ((raw << shift) as i64) >> shift
    }

    fn intern(self, module: &mut Module, ty: Ty, raw: u64) -> V {
        module.int_const(ty, self.signed(raw))
    }

    fn evaluate(self, op: Bin, x: u64, y: u64) -> Option<u64> {
        use Bin::*;
        match op {
            Add => Some(x.wrapping_add(y)),
            Sub => Some(x.wrapping_sub(y)),
            Mul => Some(x.wrapping_mul(y)),
            UDiv => x.checked_div(y),
            URem => x.checked_rem(y),
            SDiv => None,
            And => Some(x & y),
            Or => Some(x | y),
            Xor => Some(x ^ y),
            Shl | LShr | AShr if y >= u64::from(self.0) => None,
            Shl => x.checked_shl(y as u32),
            LShr => x.checked_shr(y as u32),
            AShr => self.signed(x).checked_shr(y as u32).map(|n| n as u64),
        }
    }

    /// The caller orients a lone literal to the right for commutative ops.
    fn with_literal(self, op: Bin, input: V, literal: V, bits: u64) -> Option<V> {
        use Bin::*;
        match bits {
            0 if matches!(op, Mul | And) => Some(literal),
            0 if matches!(op, Add | Sub | Or | Xor | Shl | LShr | AShr) => Some(input),
            1 if matches!(op, Mul | UDiv) => Some(input),
            n if n == self.mask() && op == And => Some(input),
            n if n == self.mask() && op == Or => Some(literal),
            _ => None,
        }
    }
}

/// A replacement may itself fold later (notably at a loop header). Compress
/// paths on lookup without choosing a different SSA representative.
struct Replacements {
    links: Vec<Option<V>>,
    changed: bool,
}

impl Replacements {
    fn new(count: usize) -> Self {
        Self {
            links: vec![None; count],
            changed: false,
        }
    }

    #[inline]
    fn record(&mut self, id: u32, value: V) -> bool {
        // A malformed loop can feed a definition back to itself after phi
        // folding. Only link to a different root, keeping resolve acyclic.
        let root = self.resolve(value);
        if root == V::Inst(id) {
            return false;
        }
        self.links[id as usize] = Some(root);
        self.changed = true;
        true
    }

    #[inline]
    fn resolve(&mut self, mut value: V) -> V {
        // Path halving also shortens the walk for intermediate phis.
        while let V::Inst(id) = value {
            let Some(parent) = self.links[id as usize] else {
                break;
            };
            let V::Inst(next) = parent else { return parent };
            let Some(grandparent) = self.links[next as usize] else {
                return parent;
            };
            self.links[id as usize] = Some(grandparent);
            value = grandparent;
        }
        value
    }

    /// A phi can use a backedge whose definition was processed after it.
    /// Revisit every retained operand, including those in unreachable blocks.
    fn finish(mut self, module: &mut Module) -> bool {
        if self.changed {
            for block in &mut module.blocks {
                block.phis.retain(|&id| self.links[id as usize].is_none());
                if let Some(Term::CondBr(cond, ..)) = &mut block.term {
                    *cond = self.resolve(*cond);
                }
                for &id in block.phis.iter().chain(&block.body) {
                    rewrite_operands(&mut module.insts[id as usize].op, |v| self.resolve(v));
                }
            }
        }
        self.changed
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::emit) enum Effect {
    /// Depends only on operands and shader-invariant state.
    Pure,
    /// May change after a write.
    Reads,
    /// Depends on the set of active lanes.
    Lanes,
    /// Observable even without users.
    Writes,
}

fn intrinsic_name(f: &Func) -> &str {
    f.name.strip_prefix("dx.op.").unwrap_or(&f.name)
}

impl Func {
    pub(super) fn effect(&self) -> Effect {
        let op = intrinsic_name(self);
        match self.attr {
            Some(Attr::ReadNone) => Effect::Pure,
            _ if op.starts_with("wave") => Effect::Lanes,
            // ReadOnly quad calls follow the memory policy. Other quad calls
            // depend on the executing lanes.
            Some(Attr::ReadOnly)
                if op.starts_with("getDimensions") || op.starts_with("cbufferLoadLegacy") =>
            {
                Effect::Pure
            }
            Some(Attr::ReadOnly) => Effect::Reads,
            _ if op.starts_with("quad") => Effect::Lanes,
            _ => Effect::Writes,
        }
    }
}

impl Module {
    pub(crate) fn optimise(&mut self, passes: u32) {
        // A later round can see merges through a loop or a newly single
        // predecessor. All enabled transforms get a turn even on a change.
        const ROUND_LIMIT: usize = 4;
        if passes & VALUE_PASSES != 0 {
            for _ in 0..ROUND_LIMIT {
                let merged = self.merge(passes);
                let transformed = self.pegasus_optimise_round(passes);
                let c4_round = self.c4_optimise_round(passes);
                let c41_round = self.c41_optimise_round(passes);
                let c5_round = self.c5_optimise_round(passes);
                let c6_round = self.c6_optimise_round(passes);
                let c61_round = self.c61_optimise_round(passes);
                let pruned = passes & FOLD != 0 && self.prune();
                let cfg_simp = passes & FOLD != 0 && self.c4_simplify_cfg();
                if !(merged
                    || transformed
                    || c4_round
                    || c41_round
                    || c5_round
                    || c6_round
                    || c61_round
                    || pruned
                    || cfg_simp)
                {
                    break;
                }
            }
        }
        if passes & DEAD != 0 {
            let reachable = self.reached();
            self.drop_dead(&reachable);
            if self.c41_post_initial_dce(passes) {
                if self.opt_c5_mask & crate::emit::C5_POST_C41_CLEANUP != 0 {
                    let reachable_cc = self.reached();
                    self.drop_dead(&reachable_cc);
                    for _ in 0..2 {
                        let mut c = false;
                        c |= self.c4_optimise_round(passes & (FOLD | REUSE | FIXED));
                        if self.opt_c5_mask & crate::emit::C5_BOOL_SELECT_SIMP != 0
                            && passes & FOLD != 0
                        {
                            c |= self.c5_simplify_bool_selects();
                        }
                        c |= self.pegasus_optimise_round(passes & FOLD);
                        c |= self.merge(passes & (FOLD | REUSE));
                        if !c {
                            break;
                        }
                        let reachable_loop = self.reached();
                        self.drop_dead(&reachable_loop);
                    }
                } else {
                    let _ = self.merge(passes & (FOLD | REUSE));
                    let reachable_cc = self.reached();
                    self.drop_dead(&reachable_cc);
                }
            }
            if self.c4_post_dce_cfg(passes) {
                let reachable2 = self.reached();
                self.drop_dead(&reachable2);
            }
            if self.c41_post_dce_cfg(passes) {
                let reachable_ws = self.reached();
                self.drop_dead(&reachable_ws);
            }
            let reachable = self.reached();
            // Mask shrinking, C4-2 live-range compression, C6 post-DCE coalescing/mask cleanup, and sinking preserve CFG edges.
            let mut needs_dce = self.pegasus_optimise_post_dce(passes);
            needs_dce |= self.c4_optimise_post_dce(passes);
            needs_dce |= self.c6_optimise_post_dce(passes);
            needs_dce |= self.c61_optimise_post_dce(passes);
            if needs_dce {
                debug_assert_eq!(reachable, self.reached());
                self.drop_dead(&reachable);
            }
            if passes & FOLD != 0 && self.c4_simplify_cfg() {
                let reachable_final = self.reached();
                self.drop_dead(&reachable_final);
            }
            // Final post-DCE, post-CFG-merge DAG min-register-pressure scheduling on clean blocks.
            self.c4_schedule_post_dce(passes);
        }
    }

    pub(in crate::emit) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(Func::effect).collect()
    }

    /// Only the visited set is needed outside dominance-sensitive passes.
    pub(crate) fn reached(&self) -> Vec<bool> {
        let mut reached = vec![false; self.blocks.len()];
        let mut pending = Vec::new();
        if let Some(entry) = reached.first_mut() {
            *entry = true;
            pending.push(0);
        }
        while let Some(block) = pending.pop() {
            for &dst in successors(self.blocks[block].term).iter() {
                if !std::mem::replace(&mut reached[dst], true) {
                    pending.push(dst);
                }
            }
        }
        reached
    }

    pub(in crate::emit) fn dominator_tree(&self) -> Tree {
        let cfg = self.forward_cfg();
        let mut children = vec![Vec::new(); self.blocks.len()];
        // RPO insertion order fixes both DFS order and the first available
        // definition when two values compare equal.
        for &node in cfg.rpo.iter().skip(1) {
            children[cfg.idom[node]].push(node);
        }
        Tree {
            order: cfg.rpo,
            children,
            preds: cfg.preds,
            idom: cfg.idom,
        }
    }

    /// Records that boolean value `cond` evaluates to `holds` across the current
    /// dominator subtree, recursively decomposing boolean `and`/`or`/`xor` and
    /// recording inverted comparison predicates.
    fn record_branch_fact(&self, cond: V, holds: bool, facts: &mut BranchFacts, budget: u32) {
        let V::Inst(inst_id) = cond else { return };
        if !facts.record_i1(inst_id, holds) || budget == 0 {
            return;
        }
        let next_budget = budget - 1;
        match self.insts[inst_id as usize].op {
            Op::Bin(Bin::And, lhs, rhs) if holds => {
                self.record_branch_fact(lhs, true, facts, next_budget);
                self.record_branch_fact(rhs, true, facts, next_budget);
            }
            Op::Bin(Bin::Or, lhs, rhs) if !holds => {
                self.record_branch_fact(lhs, false, facts, next_budget);
                self.record_branch_fact(rhs, false, facts, next_budget);
            }
            Op::Bin(Bin::Xor, lhs, rhs) => {
                let (inner, mask_bit) = match (self.int_k(lhs), self.int_k(rhs)) {
                    (None, Some((1, bit))) => (lhs, bit),
                    (Some((1, bit)), None) => (rhs, bit),
                    _ => return,
                };
                self.record_branch_fact(inner, holds ^ (mask_bit != 0), facts, next_budget);
            }
            Op::Cmp(pred_code, lhs, rhs) => {
                if let Some(inverse) = opposite(pred_code) {
                    facts.record_cmp(inverse, lhs, rhs, !holds);
                }
            }
            Op::Select(cond, t, f) if self.opt_p24_mask & super::super::P24_BOOL_SELECT != 0 => {
                let tk = self.int_k(t).and_then(|(b, v)| (b == 1).then_some(v != 0));
                let fk = self.int_k(f).and_then(|(b, v)| (b == 1).then_some(v != 0));
                match (holds, tk, fk) {
                    // `select(c, t, false) == true` => `c == true && t == true`
                    (true, _, Some(false)) => {
                        self.record_branch_fact(cond, true, facts, next_budget);
                        self.record_branch_fact(t, true, facts, next_budget);
                    }
                    // `select(c, false, f) == true` => `c == false && f == true`
                    (true, Some(false), _) => {
                        self.record_branch_fact(cond, false, facts, next_budget);
                        self.record_branch_fact(f, true, facts, next_budget);
                    }
                    // `select(c, true, f) == false` => `c == false && f == false`
                    (false, Some(true), _) => {
                        self.record_branch_fact(cond, false, facts, next_budget);
                        self.record_branch_fact(f, false, facts, next_budget);
                    }
                    // `select(c, t, true) == false` => `c == true && t == false`
                    (false, _, Some(true)) => {
                        self.record_branch_fact(cond, true, facts, next_budget);
                        self.record_branch_fact(t, false, facts, next_budget);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        let TypeDef::Int(width) = self.types[ty.0 as usize] else {
            return None;
        };
        Some(width)
    }

    /// Return the unsigned bit pattern at the declared width.
    pub(crate) fn int_k(&self, val: V) -> Option<(u32, u64)> {
        let raw = self.int_value(val)? as u64;
        let bits = self.int_bits(self.type_of(val))?;
        Some((bits, raw & Width(bits).mask()))
    }

    /// Sound unsigned upper bound on a 32-bit integer value (`u32::MAX` when unknown).
    fn u32_max_bound(&self, v: V, depth: u32) -> u32 {
        if let Some((bits, k)) = self.int_k(v) {
            return if bits <= 32 { k as u32 } else { u32::MAX };
        }
        if depth == 0 {
            return u32::MAX;
        }
        let V::Inst(i) = v else {
            return u32::MAX;
        };
        let inst = &self.insts[i as usize];
        match &inst.op {
            Op::Bin(Bin::And, a, b) => self
                .u32_max_bound(*a, depth - 1)
                .min(self.u32_max_bound(*b, depth - 1)),
            Op::Bin(Bin::LShr, a, b) => match self.int_k(*b) {
                Some((_, s)) if s < 32 => self.u32_max_bound(*a, depth - 1) >> (s as u32),
                _ => u32::MAX,
            },
            Op::Bin(Bin::Shl, a, b) => match self.int_k(*b) {
                Some((_, 0)) => self.u32_max_bound(*a, depth - 1),
                Some((_, s)) if s < 32 => {
                    let s = s as u32;
                    let ba = self.u32_max_bound(*a, depth - 1);
                    if ba <= (u32::MAX >> s) {
                        ba << s
                    } else {
                        u32::MAX
                    }
                }
                _ => u32::MAX,
            },
            Op::Bin(Bin::Add, a, b) => self
                .u32_max_bound(*a, depth - 1)
                .saturating_add(self.u32_max_bound(*b, depth - 1)),
            Op::Bin(Bin::Or, a, b) => {
                let u = self.u32_max_bound(*a, depth - 1) | self.u32_max_bound(*b, depth - 1);
                if u == 0 {
                    0
                } else {
                    u32::MAX >> u.leading_zeros()
                }
            }
            Op::Select(_, t, f) => self
                .u32_max_bound(*t, depth - 1)
                .max(self.u32_max_bound(*f, depth - 1)),
            Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                Some(bits) if bits < 32 => (1u32 << bits) - 1,
                _ => u32::MAX,
            },
            Op::Call(f, args)
                if args.len() == 3
                    && self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && self.int_k(args[0]).is_some_and(|(_, op)| op == 40) =>
            {
                self.u32_max_bound(args[1], depth - 1)
                    .min(self.u32_max_bound(args[2], depth - 1))
            }
            _ => u32::MAX,
        }
    }

    fn fold_binary(&mut self, ty: Ty, op: Bin, lhs: V, rhs: V) -> Option<V> {
        let width = Width(self.int_bits(ty)?);
        match (self.int_k(lhs), self.int_k(rhs)) {
            (Some((_, x)), Some((_, y))) => {
                let raw = width.evaluate(op, x, y)?;
                Some(width.intern(self, ty, raw))
            }
            (_, Some((_, k))) => width.with_literal(op, lhs, rhs, k),
            (Some((_, k)), _) if commutes_as_int(op, &self.types[ty.0 as usize]) => {
                width.with_literal(op, rhs, lhs, k)
            }
            _ if lhs == rhs && matches!(op, Bin::And | Bin::Or) => Some(lhs),
            _ => None,
        }
    }

    fn literal_f32(&self, value: V) -> Option<f32> {
        let V::Const(id) = value else { return None };
        if let Const::Float(raw) = self.consts[id as usize].1 {
            return Some(f32::from_bits(raw));
        }
        None
    }

    fn cast_source(&self, value: V) -> Option<(Cast, V)> {
        let V::Inst(id) = value else { return None };
        let Op::Cast(kind, arg) = self.insts[id as usize].op else {
            return None;
        };
        Some((kind, arg))
    }

    fn fold_compare(&mut self, ty: Ty, code: u8, lhs: V, rhs: V) -> Option<V> {
        // Even x == x is conditional on orderedness for floats.
        if code <= pred::TRUE {
            let bit = outcome(self.literal_f32(lhs)?, self.literal_f32(rhs)?);
            return Some(self.bool(code & bit != 0));
        }

        let accepted = integer_outcomes(code)?;
        if lhs == rhs {
            return Some(self.bool(accepted & EQUAL != 0));
        }
        let (_, y) = self.int_k(rhs)?;
        if let Some((bits, x)) = self.int_k(lhs) {
            let bit = if code >= pred::SGT {
                let w = Width(bits);
                outcome(w.signed(x), w.signed(y))
            } else {
                outcome(x, y)
            };
            return Some(self.bool(accepted & bit != 0));
        }

        // icmp ne (zext i1 %flag), 0
        if code == pred::NE
            && y == 0
            && let Some((Cast::ZExt, flag)) = self.cast_source(lhs)
            && self.type_of(flag) == ty
        {
            return Some(flag);
        }
        None
    }

    /// Follow the known arm while nested guards test precisely the same value.
    fn select_arm(&self, guard: V, mut arm: V, taken: bool) -> V {
        // Acyclic SSA can visit each instruction at most once. Keep the
        // original arm on a cycle, including a select exposed by phi folding.
        let original = arm;
        for _ in 0..self.insts.len() {
            let V::Inst(id) = arm else { return arm };
            let Op::Select(test, yes, no) = self.insts[id as usize].op else {
                return arm;
            };
            if test != guard {
                return arm;
            }
            let next = if taken { yes } else { no };
            if next == arm || next == original {
                return original;
            }
            arm = next;
        }
        if matches!(arm, V::Inst(_)) {
            original
        } else {
            arm
        }
    }

    fn fold_select(&mut self, id: usize, guard: V, yes: V, no: V, changed: &mut bool) -> Option<V> {
        if let Some((_, bit)) = self.int_k(guard) {
            return Some(if bit == 0 { no } else { yes });
        }
        let t = self.select_arm(guard, yes, true);
        let f = self.select_arm(guard, no, false);
        if t == f {
            return Some(t);
        }
        if self.int_bits(self.insts[id].ty) == Some(1)
            && matches!(self.int_k(t), Some((_, 1)))
            && matches!(self.int_k(f), Some((_, 0)))
        {
            return Some(guard);
        }
        if (t, f) != (yes, no) {
            self.insts[id].op = Op::Select(guard, t, f);
            *changed = true;
        }
        None
    }

    fn fold_cast(&mut self, dest: Ty, kind: Cast, value: V) -> Option<V> {
        use Cast::*;
        if kind == Bitcast && self.type_of(value) == dest {
            return Some(value);
        }
        if let Some((inner, original)) = self.cast_source(value) {
            let round_trip = matches!((kind, inner), (Trunc, ZExt | SExt) | (Bitcast, Bitcast));
            return (round_trip && self.type_of(original) == dest).then_some(original);
        }
        if matches!(kind, ZExt | SExt | Trunc) {
            let width = Width(self.int_bits(dest)?);
            let (bits, raw) = self.int_k(value)?;
            let expanded = match kind {
                SExt => Width(bits).signed(raw) as u64,
                _ => raw,
            };
            return Some(width.intern(self, dest, expanded));
        }

        // Reinterpret the stored payload directly. A numeric conversion here
        // could quiet an sNaN, canonicalize a NaN, or lose the sign of zero.
        let (Bitcast, V::Const(id)) = (kind, value) else {
            return None;
        };
        let (src, data) = &self.consts[id as usize];
        match (&self.types[dest.0 as usize], data) {
            (TypeDef::Int(16), Const::Half(h)) => Some(Width(16).intern(self, dest, u64::from(*h))),
            (TypeDef::Int(32), Const::Float(f)) => {
                Some(Width(32).intern(self, dest, u64::from(*f)))
            }
            (TypeDef::Half, Const::Int(n)) if self.int_bits(*src) == Some(16) => {
                Some(self.f16(*n as u16))
            }
            (TypeDef::Float, Const::Int(n)) if self.int_bits(*src) == Some(32) => {
                Some(self.f32(*n as u32))
            }
            _ => None,
        }
    }

    /// Only the select transformation can simplify the instruction in place
    /// without returning a replacement.
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let id = i as usize;
        let Inst { ty, ref op } = self.insts[id];
        match *op {
            Op::Bin(kind, a, b) => self.fold_binary(ty, kind, a, b),
            Op::Cmp(code, a, b) => self.fold_compare(ty, code, a, b),
            Op::Cast(kind, arg) => self.fold_cast(ty, kind, arg),
            Op::Select(guard, t, f) => self.fold_select(id, guard, t, f, changed),
            Op::Call(f, ref args)
                if self.opt_umin_bounds
                    && args.len() == 3
                    && self.funcs[f as usize].name == "dx.op.binary.i32"
                    && self.int_k(args[0]).is_some_and(|(_, op)| op == 40) =>
            {
                // UMin(lhs, rhs): constant fold, identity, and provable upper-bound elimination.
                let (lhs, rhs) = (args[1], args[2]);
                if lhs == rhs {
                    return Some(lhs);
                }
                let (ka, kb) = (
                    self.int_k(lhs).map(|k| k.1 as u32),
                    self.int_k(rhs).map(|k| k.1 as u32),
                );
                if let (Some(x), Some(y)) = (ka, kb) {
                    return Some(self.i32(x.min(y)));
                }
                if let Some(y) = kb
                    && self.u32_max_bound(lhs, 6) <= y
                {
                    return Some(lhs);
                }
                if let Some(x) = ka
                    && self.u32_max_bound(rhs, 6) <= x
                {
                    return Some(rhs);
                }
                None
            }
            _ => None,
        }
    }

    /// Pairing classifies individual callees on demand. Liveness and value
    /// numbering pass their cached declaration table through the same rules.
    pub(in crate::emit) fn class(&self, id: u32, call: impl FnOnce(usize) -> Effect) -> Effect {
        match self.insts[id as usize].op {
            Op::Call(callee, _) => call(callee as usize),
            Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Store(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Load(ptr) => {
                // Look through exactly one element address. Only initialized
                // globals are invariant, even across barriers and stores.
                let mut base = ptr;
                if let V::Inst(addr) = ptr
                    && let Op::Gep(_, global, _) = self.insts[addr as usize].op
                {
                    base = global;
                }
                if let V::Global(g) = base
                    && self.globals[g as usize].init.is_some()
                {
                    Effect::Pure
                } else {
                    Effect::Reads
                }
            }
            Op::Gep(..)
            | Op::Bin(..)
            | Op::Cmp(..)
            | Op::Extract(..)
            | Op::Cast(..)
            | Op::Select(..) => Effect::Pure,
        }
    }

    /// Pre-scans functions and block bodies to build the [`FIXED`] immutable
    /// buffer read catalog in a single pass.
    pub(super) fn build_readonly_catalog(&self) -> ReadonlyBufferCatalog {
        let mut load_fns = Vec::with_capacity(self.funcs.len());
        let mut write_fns = Vec::with_capacity(self.funcs.len());
        let mut annotate_fn = None;
        let mut bind_fn = None;
        let mut any_write_decl = false;

        for (fid, decl) in self.funcs.iter().enumerate() {
            let full = decl.name.as_str();
            let suffix = full.strip_prefix("dx.op.").unwrap_or(full);
            let is_load = suffix.starts_with("rawBufferLoad") || suffix.starts_with("bufferLoad");
            let is_write = suffix.starts_with("rawBufferStore")
                || suffix.starts_with("bufferStore")
                || suffix.starts_with("atomic");
            load_fns.push(is_load);
            write_fns.push(is_write);
            any_write_decl |= is_write;
            match full {
                "dx.op.annotateHandle" => annotate_fn = Some(fid as u32),
                "dx.op.createHandleFromBinding" => bind_fn = Some(fid as u32),
                _ => {}
            }
        }

        let has_live_write = any_write_decl
            && self.blocks.iter().any(|blk| {
                blk.body.iter().any(|&iid| {
                    matches!(self.insts[iid as usize].op, Op::Call(fid, _) if write_fns[fid as usize])
                })
            });

        ReadonlyBufferCatalog {
            load_fns,
            annotate_fn,
            bind_fn,
            no_buffer_writes: !has_live_write,
        }
    }

    /// Returns true when instruction `inst_id` is an immutable buffer load eligible
    /// for dominator-tree CSE under [`FIXED`].
    pub(super) fn is_readonly_buf_load(&self, inst_id: u32, cat: &ReadonlyBufferCatalog) -> bool {
        let Op::Call(callee, call_args) = &self.insts[inst_id as usize].op else {
            return false;
        };
        if !cat.load_fns[*callee as usize] {
            return false;
        }
        if cat.no_buffer_writes {
            return true;
        }
        call_args
            .get(1)
            .is_some_and(|&handle_val| self.is_host_table_handle(handle_val, cat))
    }

    /// Checks whether `handle_val` originates from a `createHandleFromBinding` SRV
    /// descriptor pointing to one of the host's immutable lookup tables.
    pub(super) fn is_host_table_handle(&self, handle_val: V, cat: &ReadonlyBufferCatalog) -> bool {
        let (Some(ann_fn), Some(bind_fn)) = (cat.annotate_fn, cat.bind_fn) else {
            return false;
        };
        let V::Inst(ann_id) = handle_val else {
            return false;
        };
        let Op::Call(f_ann, ann_args) = &self.insts[ann_id as usize].op else {
            return false;
        };
        if *f_ann != ann_fn {
            return false;
        }
        let Some(&V::Inst(bind_id)) = ann_args.get(1) else {
            return false;
        };
        let Op::Call(f_bind, bind_args) = &self.insts[bind_id as usize].op else {
            return false;
        };
        if *f_bind != bind_fn {
            return false;
        }
        let Some(&V::Const(res_bind_cid)) = bind_args.get(1) else {
            return false;
        };
        let Const::Aggregate(elems) = &self.consts[res_bind_cid as usize].1 else {
            return false;
        };
        let read_u32 = |slot: usize| -> Option<u32> {
            let &cid = elems.get(slot)?;
            match self.consts[cid as usize].1 {
                Const::Int(raw) => Some(raw as u32),
                _ => None,
            }
        };
        let (Some(lower_reg), Some(space), Some(res_class)) =
            (read_u32(0), read_u32(2), read_u32(3))
        else {
            return false;
        };
        let host_slots = [
            u32::from(shader::SLOT_TABLES),
            u32::from(shader::SLOT_SHIFTS),
            u32::from(shader::SLOT_STRIDES),
        ];
        if res_class == 0 && space == shader::ROOT_CBV_SPACE && host_slots.contains(&lower_reg) {
            return true;
        }
        // Promoted Direct Iron `RawCbvSrv` (`t<reg>, space2`, shape 11) is an immutable
        // constant buffer and never aliases shader UAV writes.
        if res_class == 0 && space == shader::PROMOTED_SPACE {
            let is_raw_shape = ann_args
                .get(2)
                .and_then(|&v| match v {
                    V::Const(cid) => match &self.consts[cid as usize].1 {
                        Const::Aggregate(fields) => {
                            fields
                                .first()
                                .and_then(|&f0| match self.consts[f0 as usize].1 {
                                    Const::Int(shape) => Some(shape == 11),
                                    _ => None,
                                })
                        }
                        _ => None,
                    },
                    _ => None,
                })
                .unwrap_or(false);
            return is_raw_shape;
        }
        false
    }

    /// Returns a 256-slot lookup table marking which `ROOT_CBV_SPACE` (`space 1`) SRV
    /// registers (`t<slot>`) have at least one live `dx.op.createHandleFromBinding`
    /// instruction in reachable blocks after optimization.
    pub(crate) fn live_root_srv_slots(&self) -> [bool; 256] {
        let mut live = [false; 256];
        let Some(bind_fn) = self
            .funcs
            .iter()
            .position(|decl| decl.name == "dx.op.createHandleFromBinding")
            .map(|fid| fid as u32)
        else {
            return live;
        };
        let reached = self.reached();
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &iid in &blk.body {
                let Op::Call(callee, args) = &self.insts[iid as usize].op else {
                    continue;
                };
                if *callee != bind_fn {
                    continue;
                }
                let Some(&V::Const(res_bind_cid)) = args.get(1) else {
                    continue;
                };
                let Const::Aggregate(elems) = &self.consts[res_bind_cid as usize].1 else {
                    continue;
                };
                let read_u32 = |slot: usize| -> Option<u32> {
                    let &cid = elems.get(slot)?;
                    match self.consts[cid as usize].1 {
                        Const::Int(raw) => Some(raw as u32),
                        _ => None,
                    }
                };
                if let (Some(lower_reg), Some(space), Some(res_class)) =
                    (read_u32(0), read_u32(2), read_u32(3))
                    && res_class == 0
                    && space == shader::ROOT_CBV_SPACE
                    && lower_reg < 256
                {
                    live[lower_reg as usize] = true;
                }
            }
        }
        live
    }

    /// Two distinct non-self inputs prove that a phi must stay until at
    /// least one of those inputs changes. Only phi results can change here.
    /// Watch that pair instead of rescanning all joins after every collapse.
    ///
    /// A wakeup before the reader's position belongs to the current scan.
    /// One at or after that position belongs to the next scan. Sorting these
    /// events by (scan, RPO position) preserves the representative chosen
    /// for mutually dependent phis. The visit count is for regression tests.
    fn fold_phis(&self, order: &[usize], repl: &mut Replacements) -> usize {
        let mut readers: FastMap<u32, Vec<(usize, u32)>> = FastMap::default();
        let mut retries = std::collections::BTreeSet::new();
        let mut initial = order
            .iter()
            .flat_map(|&b| self.blocks[b].phis.iter().copied())
            .enumerate()
            .map(|(pos, id)| (0usize, pos, id));
        let mut visits = 0;
        while let Some((scan, pos, id)) = initial.next().or_else(|| retries.pop_first()) {
            if repl.links[id as usize].is_some() {
                continue;
            }
            visits += 1;
            let Op::Phi(edges) = &self.insts[id as usize].op else {
                continue;
            };
            let mut values = edges
                .iter()
                .map(|&(value, _)| repl.resolve(value))
                .filter(|&value| value != V::Inst(id));
            let Some(first) = values.next() else { continue };
            if let Some(other) = values.find(|&value| value != first) {
                for witness in [first, other] {
                    if let V::Inst(dep) = witness
                        && matches!(self.insts[dep as usize].op, Op::Phi(_))
                    {
                        readers.entry(dep).or_default().push((pos, id));
                    }
                }
                continue;
            }
            repl.record(id, first);
            if let Some(waiting) = readers.remove(&id) {
                for (reader_pos, reader) in waiting {
                    let due = scan + usize::from(reader_pos <= pos);
                    retries.insert((due, reader_pos, reader));
                }
            }
        }
        visits
    }

    fn incoming_fact(&self, predecessors: &[usize], block: usize) -> Option<(V, bool)> {
        let &[source] = predecessors else { return None };
        let Term::CondBr(cond, yes, no) = self.blocks[source].term? else {
            return None;
        };
        (yes != no).then_some((cond, block == yes))
    }

    fn merge(&mut self, passes: u32) -> bool {
        let cfg = self.dominator_tree();
        let mut b = match cfg.order.first() {
            Some(&entry) => entry,
            None => return false,
        };
        let fold = passes & FOLD != 0;
        let reuse = passes & REUSE != 0;
        let propagate = passes & FACTS != 0;
        let mut repl = Replacements::new(self.insts.len());
        if fold {
            self.fold_phis(&cfg.order, &mut repl);
        }
        let mut available = Available::new(self, passes);
        let mut facts = BranchFacts::with_inst_count(self.insts.len());
        let mut joins = FastMap::default();
        // Intern in this order even without branch facts. IDs enter the bitstream.
        let [yes, no] = [true, false].map(|value| self.bool(value));
        let mut siblings = Vec::new();
        loop {
            if propagate && let Some((cond, holds)) = self.incoming_fact(&cfg.preds[b], b) {
                self.record_branch_fact(repl.resolve(cond), holds, &mut facts, 8);
            }
            if reuse && self.blocks[b].phis.len() >= 2 {
                // Edge multiplicity and result type are part of phi identity.
                joins.clear();
                for &id in &self.blocks[b].phis {
                    if repl.links[id as usize].is_some() {
                        continue;
                    }
                    let inst = &self.insts[id as usize];
                    let Op::Phi(edges) = &inst.op else { continue };
                    let mut inputs: Vec<_> = edges
                        .iter()
                        .map(|&(val, from)| (from, repl.resolve(val)))
                        .collect();
                    inputs.sort_unstable();
                    let value = V::Inst(id);
                    let first = *joins.entry((inst.ty, inputs)).or_insert(value);
                    if first != value {
                        repl.record(id, first);
                    }
                }
            }

            available.local.reset();
            let use_facts = facts.has_i1_facts();
            // Borrow the body independently so folding can intern constants.
            // Retain reuses the lowering's allocation and preserves instruction order.
            let mut body = std::mem::take(&mut self.blocks[b].body);
            body.retain(|&id| {
                let op = &mut self.insts[id as usize].op;
                rewrite_operands(op, |value| {
                    let input = repl.resolve(value);
                    if !use_facts {
                        return input;
                    }
                    let known = facts.subst_i1(input, yes, no);
                    repl.changed |= known != input;
                    known
                });
                if !facts.known_cmp.is_empty()
                    && let Op::Cmp(code, lhs, rhs) = *op
                    && let Some(&holds) = facts.known_cmp.get(&(code, lhs, rhs))
                {
                    return !repl.record(id, if holds { yes } else { no });
                }
                if fold && let Some(value) = self.simplify(id, &mut repl.changed) {
                    return !repl.record(id, value);
                }
                if let Some(prev) = available.lookup(self, id) {
                    return !repl.record(id, prev);
                }
                true
            });
            self.blocks[b].body = body;
            if let Some(Term::CondBr(cond, ..)) = &mut self.blocks[b].term {
                *cond = repl.resolve(*cond);
                if use_facts {
                    *cond = facts.subst_i1(*cond, yes, no);
                }
            }

            // The first child inherits the current state. Save the parent's
            // trails only for siblings, in reverse so DFS still follows RPO.
            if let Some((&first, rest)) = cfg.children[b].split_first() {
                let expr_mark = available.trail.len();
                let fact_mark = facts.checkpoint();
                siblings.extend(rest.iter().rev().map(|&next| (next, expr_mark, fact_mark)));
                b = first;
            } else if let Some((next, expr_mark, fact_mark)) = siblings.pop() {
                available.rollback(expr_mark);
                facts.rollback(fact_mark);
                b = next;
            } else {
                break;
            }
        }
        repl.finish(self)
    }

    /// Record at most one deleted destination per source, then filter each
    /// phi once. Removing a specific edge matters even if both blocks remain
    /// reachable. A branch with two edges to the same block keeps both.
    fn prune(&mut self) -> bool {
        let mut removed = Vec::new();
        for src in 0..self.blocks.len() {
            let Some(Term::CondBr(test, yes, no)) = self.blocks[src].term else {
                continue;
            };
            if yes == no {
                continue;
            }
            let Some((_, value)) = self.int_k(test) else {
                continue;
            };
            if removed.is_empty() {
                removed.resize(self.blocks.len(), usize::MAX);
            }
            let (keep, discard) = match value {
                0 => (no, yes),
                _ => (yes, no),
            };
            self.blocks[src].term = Some(Term::Br(keep));
            removed[src] = discard;
        }
        if removed.is_empty() {
            return false;
        }

        let reachable = self.reached();
        for (dst, block) in self.blocks.iter().enumerate() {
            for &id in &block.phis {
                if let Op::Phi(edges) = &mut self.insts[id as usize].op {
                    edges.retain(|&(_, src)| {
                        removed[src] != dst && (!reachable[dst] || reachable[src])
                    });
                }
            }
        }
        true
    }

    /// Trace only roots that can execute. A value enters the worklist once,
    /// including when a loop carries it back through one or more phis.
    fn required_instructions(&self, reachable: &[bool]) -> Vec<bool> {
        let effects = self.effects();
        let mut needed = vec![false; self.insts.len()];
        let mut work = Vec::new();
        let mut require = |v, queue: &mut Vec<u32>| {
            if let V::Inst(id) = v
                && !std::mem::replace(&mut needed[id as usize], true)
            {
                queue.push(id);
            }
        };
        for (block, &active) in self.blocks.iter().zip(reachable) {
            if active {
                for &id in &block.body {
                    if self.class(id, |callee| effects[callee]) == Effect::Writes {
                        require(V::Inst(id), &mut work);
                    }
                }
                if let Some(Term::CondBr(cond, ..)) = block.term {
                    require(cond, &mut work);
                }
            }
        }
        while let Some(id) = work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| require(v, &mut work));
        }
        needed
    }

    /// Discover callees and tables during the sweep, when we know precisely
    /// which instructions will be emitted. Arena entries alone never pin a
    /// declaration. Metadata, shared memory and function bodies do.
    pub(crate) fn drop_dead(&mut self, reachable: &[bool]) {
        let needed = self.required_instructions(reachable);
        let mut functions: Vec<_> = self.funcs.iter().map(|decl| decl.body).collect();
        let mut globals: Vec<_> = self
            .globals
            .iter()
            .map(|decl| decl.init.is_none())
            .collect();
        let has_tables = globals.contains(&false);
        for (block, &active) in self.blocks.iter_mut().zip(reachable) {
            if !active {
                block.phis.clear();
                block.body.clear();
                continue;
            }
            for ids in [&mut block.phis, &mut block.body] {
                ids.retain(|&id| {
                    if !needed[id as usize] {
                        return false;
                    }
                    let op = &self.insts[id as usize].op;
                    if let Op::Call(fid, _) = op {
                        functions[*fid as usize] = true;
                    }
                    if has_tables {
                        for_each_operand(op, |v| {
                            if let V::Global(gid) = v {
                                globals[gid as usize] = true;
                            }
                        });
                    }
                    true
                });
            }
        }
        for node in &self.mds {
            match node {
                MdDef::Value(_, V::Func(fid)) => functions[*fid as usize] = true,
                MdDef::Value(_, V::Global(gid)) => globals[*gid as usize] = true,
                _ => {}
            }
        }
        self.compact_declarations(&functions, &globals);
    }

    /// Shader feature flags cover operand types as well as result types.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let mut fn_tags = Vec::with_capacity(self.funcs.len());
        let mut ann_fn_id = None;
        for (fid, decl) in self.funcs.iter().enumerate() {
            let sym = decl.name.as_str();
            if sym == "dx.op.annotateHandle" {
                ann_fn_id = Some(fid as u32);
            }
            let tail = intrinsic_name(decl);
            let tag = if tail.starts_with("wave") || tail.starts_with("quad") {
                OpFeatureTag::WaveQuad
            } else if tail == "createHandleFromHeap" {
                OpFeatureTag::HeapHandle
            } else if tail.starts_with("atomic") && tail.ends_with(".i64") {
                OpFeatureTag::AtomicI64
            } else if tail.starts_with("textureLoad") || tail.starts_with("bufferLoad") {
                OpFeatureTag::TypedRead
            } else {
                OpFeatureTag::Plain
            };
            fn_tags.push(tag);
        }
        let annotation = |handle: V| {
            let V::Inst(id) = handle else { return None };
            let Op::Call(callee, args) = &self.insts[id as usize].op else {
                return None;
            };
            if Some(*callee) != ann_fn_id {
                return None;
            }
            let V::Const(props) = args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[*props as usize].1 else {
                return None;
            };
            let &[kind, components, ..] = fields.as_slice() else {
                return None;
            };
            Some((
                self.int_value(V::Const(kind))?,
                self.int_value(V::Const(components))?,
            ))
        };
        let instructions = self
            .blocks
            .iter()
            .zip(self.reached())
            .filter(|(_, active)| *active)
            .flat_map(|(block, _)| block.phis.iter().chain(&block.body));
        for &i in instructions {
            let inst = &self.insts[i as usize];
            u.include_type(&self.types[inst.ty.0 as usize]);
            for_each_operand(&inst.op, |v| {
                u.include_type(&self.types[self.type_of(v).0 as usize]);
            });
            if let Op::Call(f, args) = &inst.op {
                if ann_fn_id == Some(*f)
                    && let Some((kind, _)) = annotation(V::Inst(i))
                {
                    let shape = kind & 0xFF;
                    if shape == 11 || shape == 12 || shape == 16 {
                        u.raw_buffers = true;
                    }
                }
                match fn_tags[*f as usize] {
                    OpFeatureTag::WaveQuad => u.wave_ops = true,
                    OpFeatureTag::HeapHandle => {
                        let is_view = args
                            .get(2)
                            .and_then(|&flag| self.int_k(flag))
                            .is_some_and(|(_, raw)| raw == 0);
                        if is_view {
                            u.heap_views = true;
                        } else {
                            u.heap_samplers = true;
                        }
                    }
                    OpFeatureTag::AtomicI64 => u.atomic64 = true,
                    OpFeatureTag::TypedRead => {
                        let multi_uav = args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                        u.typed_uav_loads |= multi_uav;
                    }
                    OpFeatureTag::Plain => {}
                }
            }
        }
        u
    }

    /// Compact both namespaces in declaration order. Slot zero continues
    /// to name main. Rewrite instruction and metadata references together.
    fn compact_declarations(&mut self, functions: &[bool], globals: &[bool]) {
        let calls = compact(&mut self.funcs, functions);
        let tables = compact(&mut self.globals, globals);
        if calls.is_none() && tables.is_none() {
            return;
        }
        if calls.is_some() {
            self.func_ids.clear();
            for (new_id, declaration) in self.funcs.iter().enumerate() {
                self.func_ids
                    .insert(declaration.name.clone(), new_id as u32);
            }
        }

        // Eliminated instructions remain in the arena. A second sweep may
        // encounter a stale index outside the already compacted namespace.
        let relocate = |map: &[u32], id: u32| match map.get(id as usize) {
            Some(&new_id) if new_id != u32::MAX => new_id,
            _ => id,
        };
        for Inst { op, .. } in &mut self.insts {
            if let Some(map) = &calls
                && let Op::Call(fid, _) = op
            {
                *fid = relocate(map, *fid);
            }
            if let Some(map) = &tables {
                rewrite_operands(op, |v| match v {
                    V::Global(id) => V::Global(relocate(map, id)),
                    _ => v,
                });
            }
        }
        for node in &mut self.mds {
            match node {
                MdDef::Value(_, V::Func(id)) => {
                    if let Some(map) = &calls {
                        *id = map[*id as usize];
                    }
                }
                MdDef::Value(_, V::Global(id)) => {
                    if let Some(map) = &tables {
                        *id = map[*id as usize];
                    }
                }
                _ => {}
            }
        }
    }
}

/// Assign a dense ID at the point a declaration survives stable compaction.
/// The common no-removal case needs no relocation table or rewriting.
fn compact<T>(decls: &mut Vec<T>, keep: &[bool]) -> Option<Vec<u32>> {
    debug_assert_eq!(keep.len(), decls.len());
    if !keep.contains(&false) {
        return None;
    }
    let mut next = 0;
    let mut ids = Vec::with_capacity(decls.len());
    decls.retain(|_| {
        let survives = keep[ids.len()];
        if survives {
            ids.push(next);
            next += 1;
        } else {
            ids.push(u32::MAX);
        }
        survives
    });
    Some(ids)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[allow(clippy::enum_variant_names)]
    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum ModelKey {
        BinOp(u8, V, V),
        CastOp(u8, Ty, V),
        CmpOp(u8, V, V),
        SelOp(V, V, V),
        ExtOp(V, u32),
        CallOp(u32, Vec<V>),
        GepOp(Ty, V, Vec<V>),
        LoadOp(V),
    }

    fn model_key_for(insts: &[Inst], types: &[TypeDef], inst_id: u32) -> Option<ModelKey> {
        let entry = &insts[inst_id as usize];
        Some(match &entry.op {
            Op::Bin(op, lhs, rhs) => {
                let (x, y) = canonical_bin_pair(*op, &types[entry.ty.0 as usize], *lhs, *rhs);
                ModelKey::BinOp(*op as u8, x, y)
            }
            Op::Cast(op, src) => ModelKey::CastOp(*op as u8, entry.ty, *src),
            Op::Cmp(code, lhs, rhs) => ModelKey::CmpOp(*code, *lhs, *rhs),
            Op::Select(c, t, f) => ModelKey::SelOp(*c, *t, *f),
            Op::Extract(agg, field) => ModelKey::ExtOp(*agg, *field),
            Op::Call(callee, call_args) => ModelKey::CallOp(*callee, call_args.clone()),
            Op::Gep(ty, base, indices) => ModelKey::GepOp(*ty, *base, indices.clone()),
            Op::Load(ptr) => ModelKey::LoadOp(*ptr),
            _ => return None,
        })
    }

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn seeded(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    #[test]
    fn open_addressed_set_agrees_with_a_hash_map_under_churn() {
        let type_table = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (ty_i32, ty_f32, ty_i1) = (Ty(0), Ty(1), Ty(2));

        let mut pool = Vec::new();
        let operands = [
            V::Const(0),
            V::Const(1),
            V::Const(2),
            V::Const(3),
            V::Const(4),
            V::Const(5),
        ];
        for pass in 0..3 {
            for &lhs in &operands {
                for &rhs in &operands {
                    let (first, second) = if pass == 1 { (rhs, lhs) } else { (lhs, rhs) };
                    pool.push(Inst {
                        ty: ty_i32,
                        op: Op::Bin(Bin::Add, first, second),
                    });
                    pool.push(Inst {
                        ty: ty_f32,
                        op: Op::Bin(Bin::Add, first, second),
                    });
                    pool.push(Inst {
                        ty: ty_i32,
                        op: Op::Bin(Bin::Sub, first, second),
                    });
                }
            }
            for idx in 0..16u32 {
                let v0 = operands[(idx % 6) as usize];
                let v1 = operands[((idx + 1) % 6) as usize];
                let v2 = operands[((idx + 2) % 6) as usize];
                let v3 = operands[((idx + 3) % 6) as usize];
                pool.push(Inst {
                    ty: ty_f32,
                    op: Op::Cast(Cast::Bitcast, v0),
                });
                pool.push(Inst {
                    ty: ty_i1,
                    op: Op::Cmp(pred::EQ, v0, v1),
                });
                pool.push(Inst {
                    ty: ty_i32,
                    op: Op::Select(operands[0], v0, v2),
                });
                pool.push(Inst {
                    ty: ty_i32,
                    op: Op::Extract(v0, idx % 4),
                });
                pool.push(Inst {
                    ty: ty_i32,
                    op: Op::Call(idx % 3, vec![operands[0], v0, v3]),
                });
                pool.push(Inst {
                    ty: ty_i32,
                    op: Op::Gep(ty_i32, V::Global(0), vec![operands[0], v0]),
                });
                pool.push(Inst {
                    ty: ty_i32,
                    op: Op::Load(v0),
                });
            }
            pool.push(Inst {
                ty: ty_i32,
                op: Op::Phi(vec![(operands[0], 0)]),
            });
            pool.push(Inst {
                ty: ty_i32,
                op: Op::Store(operands[0], operands[1]),
            });
        }

        let mut table = ExprTable::default();
        let mut oracle: HashMap<ModelKey, V> = HashMap::new();
        let mut live_entries: Vec<(u64, u32, ModelKey)> = Vec::new();
        let mut prng = SplitMix64::seeded(1);

        for iter in 0..2_500 {
            let pick = prng.next_u64() % 10;
            if pick == 0 && !live_entries.is_empty() && iter % 41 == 0 {
                table.reset();
                oracle.clear();
                live_entries.clear();
                assert_eq!(table.occupied, 0);
            } else if pick < 4 && !live_entries.is_empty() {
                let victim = (prng.next_u64() as usize) % live_entries.len();
                let (sig, inst_id, mkey) = live_entries.swap_remove(victim);
                table.remove(sig, inst_id);
                assert_eq!(oracle.remove(&mkey), Some(V::Inst(inst_id)));
                assert_eq!(table.occupied, oracle.len());
            } else {
                let inst_id = (prng.next_u64() as usize % pool.len()) as u32;
                let expected = model_key_for(&pool, &type_table, inst_id);
                match (table.probe_or_insert(&pool, &type_table, inst_id), expected) {
                    (ExprLookup::Skipped, None) => {}
                    (ExprLookup::Matched(found), Some(mkey)) => {
                        assert_eq!(oracle.get(&mkey).copied(), Some(found));
                    }
                    (ExprLookup::Stored(sig), Some(mkey)) => {
                        assert!(oracle.insert(mkey.clone(), V::Inst(inst_id)).is_none());
                        live_entries.push((sig, inst_id, mkey));
                    }
                    mismatch => panic!("ExprTable/oracle divergence at iter {iter}: {mismatch:?}"),
                }
                assert_eq!(table.occupied, oracle.len());
            }
        }
        while let Some((sig, inst_id, mkey)) = live_entries.pop() {
            table.remove(sig, inst_id);
            assert_eq!(oracle.remove(&mkey), Some(V::Inst(inst_id)));
        }
        assert_eq!(table.occupied, 0);
        assert!(oracle.is_empty());
    }

    fn synthesize_test_module(seed: u64) -> Module {
        let mut prng = SplitMix64::seeded(seed.wrapping_add(1));

        let mut module = Module::default();
        let ty_void = module.void();
        let ty_i1 = module.int(1);
        let ty_i8 = module.int(8);
        let ty_i32 = module.int(32);
        let ty_f32 = module.float();
        let ty_bind = module.named_struct("dx.types.ResBind", vec![ty_i32, ty_i32, ty_i32, ty_i8]);
        let ty_props = module.named_struct("dx.types.ResourceProperties", vec![ty_i32, ty_i32]);
        let ty_i8_ptr = module.ptr(ty_i8);
        let ty_handle = module.named_struct("dx.types.Handle", vec![ty_i8_ptr]);
        let ty_res_ret = module.named_struct(
            "dx.types.ResRet.i32",
            vec![ty_i32, ty_i32, ty_i32, ty_i32, ty_i32],
        );

        let decl_fn = |m: &mut Module,
                       sym: &str,
                       ret: Ty,
                       params: Vec<Ty>,
                       attr: Option<Attr>,
                       body: bool| {
            let sig = m.func_ty(ret, params);
            m.ptr(sig);
            m.function(sym, sig, attr, body)
        };

        let _entry_fn = decl_fn(&mut module, "main", ty_void, vec![], None, true);
        let fn_bind = decl_fn(
            &mut module,
            "dx.op.createHandleFromBinding",
            ty_handle,
            vec![ty_i32, ty_bind, ty_i32, ty_i1],
            Some(Attr::ReadNone),
            false,
        );
        let fn_ann = decl_fn(
            &mut module,
            "dx.op.annotateHandle",
            ty_handle,
            vec![ty_i32, ty_handle, ty_props],
            Some(Attr::ReadNone),
            false,
        );
        let fn_load = decl_fn(
            &mut module,
            "dx.op.rawBufferLoad.i32",
            ty_res_ret,
            vec![ty_i32, ty_handle, ty_i32, ty_i32, ty_i8, ty_i32],
            Some(Attr::ReadOnly),
            false,
        );
        let fn_store = decl_fn(
            &mut module,
            "dx.op.rawBufferStore.i32",
            ty_void,
            vec![
                ty_i32, ty_handle, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i8, ty_i32,
            ],
            Some(Attr::NoUnwind),
            false,
        );
        let fn_bin = decl_fn(
            &mut module,
            "dx.op.binary.i32",
            ty_i32,
            vec![ty_i32, ty_i32, ty_i32],
            Some(Attr::ReadNone),
            false,
        );
        let fn_wave = decl_fn(
            &mut module,
            "dx.op.waveReadLaneFirst.i32",
            ty_i32,
            vec![ty_i32, ty_i32],
            Some(Attr::ReadOnly),
            false,
        );
        let _fn_unused = decl_fn(
            &mut module,
            "dx.op.unusedHelper",
            ty_i32,
            vec![ty_i32],
            Some(Attr::ReadNone),
            false,
        );

        let ty_arr = module.array(4, ty_i32);
        let k0 = module.i32(0);
        let k1 = module.i32(1);
        let k2 = module.i32(2);
        let k3 = module.i32(3);
        let table_init = module.aggregate(ty_arr, &[k0, k1, k2, k3]);
        let tbl_used = module.constant_global("live_tbl", table_init);
        let _tbl_dead = module.constant_global("dead_tbl", table_init);
        let tgsm = module.global("lds", ty_arr, 3);

        let blk_entry = module.new_block();
        let blk_then = module.new_block();
        let blk_else = module.new_block();
        let blk_merge = module.new_block();
        let blk_loop = module.new_block();
        let blk_exit = module.new_block();

        let tbl_slot = module.i32(u32::from(shader::SLOT_TABLES));
        let root_space = module.i32(shader::ROOT_CBV_SPACE);
        let class_srv = module.i8(0);
        let class_uav = module.i8(1);
        let srv_bind = module.aggregate(ty_bind, &[tbl_slot, tbl_slot, root_space, class_srv]);
        let uav_bind = module.aggregate(ty_bind, &[k1, k1, root_space, class_uav]);
        let k11 = module.i32(11);
        let k16 = module.i32(16);
        let op_bind = module.i32(217);
        let op_ann = module.i32(216);
        let op_load = module.i32(139);
        let op_store = module.i32(140);
        let op_umin = module.i32(40);
        let op_wave = module.i32(118);
        let non_uniform_false = module.bool(false);
        let res_props = module.aggregate(ty_props, &[k11, k0]);
        let srv_raw = module.call(
            blk_entry,
            fn_bind,
            vec![op_bind, srv_bind, tbl_slot, non_uniform_false],
        );
        let srv_handle = module.call(blk_entry, fn_ann, vec![op_ann, srv_raw, res_props]);
        let uav_raw = module.call(
            blk_entry,
            fn_bind,
            vec![op_bind, uav_bind, k1, non_uniform_false],
        );
        let uav_handle = module.call(blk_entry, fn_ann, vec![op_ann, uav_raw, res_props]);

        let undef_i32 = module.undef(ty_i32);
        let mask_all = module.i8(15);
        let align4 = module.i32(4);
        let mut live_vals: Vec<V> = vec![k0, k1, k2, k3];

        for lane in 0..8u32 {
            let byte_off = module.i32(((prng.next_u64() % 4) as u32) * 4);
            let loaded = module.call(
                blk_entry,
                fn_load,
                vec![op_load, srv_handle, byte_off, undef_i32, mask_all, align4],
            );
            let elem = module.extract(blk_entry, loaded, lane % 4);
            live_vals.push(elem);
        }
        let cond_lt = module.cmp(blk_entry, pred::IULT, live_vals[4], live_vals[5]);
        let cond_nz = module.cmp(blk_entry, pred::NE, live_vals[6], k0);
        let branch_cond = module.bin(blk_entry, Bin::And, cond_lt, cond_nz);
        module.terminate(blk_entry, Term::CondBr(branch_cond, blk_then, blk_else));

        let mut arm_results = [k0; 2];
        for (arm_idx, &arm_blk) in [blk_then, blk_else].iter().enumerate() {
            let mut vals = live_vals.clone();
            for _step in 0..24 {
                let lhs = vals[prng.next_u64() as usize % vals.len()];
                let rhs = vals[prng.next_u64() as usize % vals.len()];
                let op_pick = prng.next_u64() & 7;
                let produced = match op_pick {
                    0 => module.bin(arm_blk, Bin::Add, lhs, rhs),
                    1 => module.bin(arm_blk, Bin::Xor, lhs, rhs),
                    2 => module.bin(arm_blk, Bin::And, lhs, rhs),
                    3u64 => {
                        let as_f32 = module.cast(arm_blk, Cast::Bitcast, lhs, ty_f32);
                        module.cast(arm_blk, Cast::Bitcast, as_f32, ty_i32)
                    }
                    4 => {
                        let inv_cmp = module.cmp(arm_blk, pred::IUGE, live_vals[4], live_vals[5]);
                        module.select(arm_blk, inv_cmp, lhs, rhs)
                    }
                    5 => {
                        let byte_off = module.i32(((prng.next_u64() % 4) as u32) * 4);
                        let res = module.call(
                            arm_blk,
                            fn_load,
                            vec![op_load, srv_handle, byte_off, undef_i32, mask_all, align4],
                        );
                        module.extract(arm_blk, res, 0)
                    }
                    6 => module.call(arm_blk, fn_bin, vec![op_umin, lhs, rhs]),
                    _ => {
                        let elem_ptr = module.element(arm_blk, tbl_used, k1);
                        module.load(arm_blk, elem_ptr)
                    }
                };
                vals.push(produced);
            }
            let tail_val = *vals.last().unwrap();
            let wave_a = module.call(arm_blk, fn_wave, vec![op_wave, tail_val]);
            let wave_b = module.call(arm_blk, fn_wave, vec![op_wave, tail_val]);
            let combined = module.bin(arm_blk, Bin::Add, wave_a, wave_b);
            if arm_idx == 0 && seed.is_multiple_of(2) {
                let lds_ptr = module.element(arm_blk, tgsm, k0);
                module.store(arm_blk, lds_ptr, combined);
            }
            arm_results[arm_idx] = combined;
            module.terminate(arm_blk, Term::Br(blk_merge));
        }

        let phi_a = module.phi(blk_merge, ty_i32);
        let phi_b = module.phi(blk_merge, ty_i32);
        module.set_phi(
            phi_a,
            vec![(arm_results[0], blk_then), (arm_results[1], blk_else)],
        );
        module.set_phi(
            phi_b,
            vec![(arm_results[1], blk_else), (arm_results[0], blk_then)],
        );
        let merged = module.bin(blk_merge, Bin::Add, phi_a, phi_b);
        let fold_branch = seed.is_multiple_of(3);
        if fold_branch {
            let k_true = module.bool(true);
            module.terminate(blk_merge, Term::CondBr(k_true, blk_loop, blk_exit));
        } else {
            module.terminate(blk_merge, Term::Br(blk_loop));
        }

        let loop_acc = module.phi(blk_loop, ty_i32);
        let inv_load = module.call(
            blk_loop,
            fn_load,
            vec![op_load, srv_handle, k0, undef_i32, mask_all, align4],
        );
        let inv_scalar = module.extract(blk_loop, inv_load, 0);
        let loop_step = module.bin(blk_loop, Bin::Add, loop_acc, inv_scalar);
        let loop_keep = module.cmp(blk_loop, pred::IULT, loop_step, k16);
        module.set_phi(loop_acc, vec![(merged, blk_merge), (loop_step, blk_loop)]);
        module.terminate(blk_loop, Term::CondBr(loop_keep, blk_loop, blk_exit));

        let out_phi = module.phi(blk_exit, ty_i32);
        if fold_branch {
            module.set_phi(out_phi, vec![(merged, blk_merge), (loop_step, blk_loop)]);
        } else {
            module.set_phi(out_phi, vec![(loop_step, blk_loop)]);
        }
        module.call(
            blk_exit,
            fn_store,
            vec![
                op_store, uav_handle, k0, undef_i32, out_phi, out_phi, out_phi, out_phi, mask_all,
                align4,
            ],
        );
        module.terminate(blk_exit, Term::Ret);
        module
    }

    #[test]
    fn integer_folds_respect_width_signedness_and_undefined_operations() {
        let mut m = Module::default();
        let flag = m.int(1);
        let yes = m.bool(true);
        let no = m.bool(false);
        for bits in [1, 8, 16, 32, 64] {
            let ty = m.int(bits);
            let all = m.int_const(ty, -1);
            let zero = m.int_const(ty, 0);
            let one = if bits == 1 { yes } else { m.int_const(ty, 1) };
            let high = m.int_const(ty, -1i64 << (bits - 1));
            assert_eq!(m.fold_binary(ty, Bin::Add, all, one), Some(zero));
            assert_eq!(m.fold_binary(ty, Bin::Sub, zero, one), Some(all));
            assert_eq!(m.fold_compare(flag, pred::SLT, high, zero), Some(yes));
            assert_eq!(m.fold_compare(flag, pred::IULT, high, zero), Some(no));
            assert_eq!(m.fold_binary(ty, Bin::UDiv, all, zero), None);
            assert_eq!(m.fold_binary(ty, Bin::URem, all, zero), None);
            assert_eq!(m.fold_binary(ty, Bin::SDiv, all, one), None);
            let width = if bits == 1 {
                yes
            } else {
                m.int_const(ty, i64::from(bits))
            };
            for op in [Bin::Shl, Bin::LShr, Bin::AShr] {
                assert_eq!(m.fold_binary(ty, op, high, width), None);
            }
            if bits > 1 {
                let last = m.int_const(ty, i64::from(bits - 1));
                assert_eq!(m.fold_binary(ty, Bin::AShr, high, last), Some(all));
                assert_eq!(m.fold_binary(ty, Bin::LShr, high, last), Some(one));
            }
        }
    }

    #[test]
    fn only_known_predicates_supply_inverse_facts() {
        for (a, b) in [
            (pred::EQ, pred::NE),
            (pred::IUGT, pred::IULE),
            (pred::IUGE, pred::IULT),
            (pred::SGT, pred::SLE),
            (pred::SGE, pred::SLT),
        ] {
            assert_eq!(opposite(a), Some(b));
            assert_eq!(opposite(b), Some(a));
        }
        for code in 0..=u8::MAX {
            match code {
                0..=15 => assert_eq!(opposite(code), Some(15 - code)),
                32..=41 => {}
                _ => assert_eq!(opposite(code), None),
            }
        }
        let mut m = Module::default();
        let b = m.new_block();
        let (x, y) = (m.i32(3), m.i32(4));
        let unknown = m.cmp(b, 42, x, y);
        let mut facts = BranchFacts::with_inst_count(m.insts.len());
        m.record_branch_fact(unknown, true, &mut facts, 8);
        assert!(facts.known_cmp.is_empty());
    }

    #[test]
    fn merge_preserves_boolean_numbering_without_facts() {
        let mut m = Module::default();
        assert!(!m.merge(REUSE));
        assert!(m.consts.is_empty());
        let b = m.new_block();
        m.terminate(b, Term::Ret);
        assert!(!m.merge(REUSE));
        assert_eq!(m.consts.len(), 2);
        assert_eq!(m.bool(true), V::Const(0));
        assert_eq!(m.bool(false), V::Const(1));
    }

    #[test]
    fn fcmp_includes_unordered_and_bitcasts_preserve_payloads() {
        let mut m = Module::default();
        let flag = m.int(1);
        let f = m.float();
        let pos = m.f32(0);
        let neg = m.f32(0x8000_0000);
        let one = m.f32(1f32.to_bits());
        let nan = m.f32(0x7f80_0123);
        let x = m.undef(f);
        assert_eq!(m.fold_binary(f, Bin::Add, neg, pos), None);
        assert_eq!(m.fold_binary(f, Bin::Mul, nan, one), None);
        assert_eq!(m.fold_compare(flag, pred::OEQ, x, x), None);
        for code in 0..=15 {
            for (a, b, relation) in [(neg, pos, 1), (one, neg, 2), (pos, one, 4), (nan, nan, 8)] {
                let expect = m.bool(code & relation != 0);
                assert_eq!(m.fold_compare(flag, code, a, b), Some(expect));
                let inverse = m.fold_compare(flag, opposite(code).unwrap(), a, b);
                assert_ne!(inverse, Some(expect));
            }
        }
        let half_nan = m.f16(0xfc01);
        for (bits, val) in [(32, neg), (32, nan), (16, half_nan)] {
            let int = m.int(bits);
            let raw = m.fold_cast(int, Cast::Bitcast, val).unwrap();
            assert_eq!(m.fold_cast(m.type_of(val), Cast::Bitcast, raw), Some(val));
        }
    }

    #[test]
    fn pruning_distinguishes_parallel_deleted_and_unreachable_edges() {
        let mut m = Module::default();
        let [entry, split, dead, join, exit] = std::array::from_fn(|_| m.new_block());
        let ty = m.int(32);
        let one = m.i32(1);
        let two = m.i32(2);
        let test = m.bool(true);
        m.terminate(entry, Term::CondBr(test, split, join));
        m.terminate(split, Term::CondBr(test, join, dead));
        m.terminate(dead, Term::Br(join));
        m.terminate(join, Term::CondBr(test, exit, exit));
        m.terminate(exit, Term::Ret);
        let phi = m.phi(join, ty);
        m.set_phi(phi, vec![(one, entry), (two, split), (one, dead)]);
        let end = m.phi(exit, ty);
        m.set_phi(end, vec![(phi, join), (phi, join)]);

        assert!(m.prune());
        assert!(!m.prune());
        let tree = m.dominator_tree();
        assert_eq!(tree.order, [entry, split, join, exit]);
        assert_eq!(tree.idom, [entry, entry, usize::MAX, split, join]);
        assert_eq!(tree.preds[exit], [join, join]);
        let V::Inst(id) = phi else { unreachable!() };
        assert!(matches!(&m.insts[id as usize].op, Op::Phi(v) if v == &[(two, split)]));
        assert!(m.merge(FOLD));
        assert!(m.blocks[join].phis.is_empty() && m.blocks[exit].phis.is_empty());
    }

    #[test]
    fn phi_retries_follow_loop_aliases_but_keep_a_self_only_join() {
        let mut m = Module::default();
        let entry = m.new_block();
        let header = m.new_block();
        let ty = m.int(32);
        let seed = m.i32(19);
        let [a, b, c, cycle] = std::array::from_fn(|_| m.phi(header, ty));
        m.set_phi(a, vec![(seed, entry), (b, header)]);
        m.set_phi(b, vec![(seed, entry), (c, header)]);
        m.set_phi(c, vec![(seed, entry), (c, header)]);
        m.set_phi(cycle, vec![(cycle, header)]);
        let mut repl = Replacements::new(m.insts.len());
        m.fold_phis(&[entry, header], &mut repl);
        assert_eq!(repl.resolve(a), seed);
        assert_eq!(repl.resolve(cycle), cycle);
    }

    #[test]
    fn malformed_phi_backedge_cannot_make_a_select_loop_forever() {
        for constant_guard in [false, true] {
            let mut m = Module::default();
            let b = m.new_block();
            let ty = m.int(32);
            let bit = m.int(1);
            let guard = if constant_guard {
                m.bool(true)
            } else {
                m.undef(bit)
            };
            let phi = m.phi(b, ty);
            let zero = m.i32(0);
            let select = m.select(b, guard, phi, zero);
            m.set_phi(phi, vec![(select, b)]);
            m.terminate(b, Term::Br(b));

            // With an unknown guard the true arm points back to this select.
            // With a constant guard the attempted replacement is the select itself.
            assert!(m.merge(FOLD));
            assert!(!m.merge(FOLD));
            assert_eq!(m.blocks[b].body.len(), 1);
            assert_eq!(V::Inst(m.blocks[b].body[0]), select);
        }

        let mut repl = Replacements::new(3);
        assert!(repl.record(0, V::Inst(1)));
        assert!(repl.record(1, V::Inst(2)));
        assert!(!repl.record(2, V::Inst(0)));
        assert_eq!(repl.resolve(V::Inst(0)), V::Inst(2));
    }

    #[test]
    fn phi_retry_order_follows_block_order_even_when_woken_in_reverse() {
        let mut m = Module::default();
        let b = m.new_block();
        let ty = m.int(32);
        let [a, second, c, d] = std::array::from_fn(|_| m.phi(b, ty));
        m.set_phi(a, vec![(second, b), (d, b)]);
        m.set_phi(second, vec![(a, b), (c, b)]);
        // Resolving c wakes the second phi first, but a must get the
        // first opportunity to collapse into its peer on the next scan.
        m.set_phi(c, vec![(a, b)]);
        m.set_phi(d, vec![(second, b)]);
        let mut repl = Replacements::new(m.insts.len());
        m.fold_phis(&[b], &mut repl);
        for id in [a, second, c, d] {
            assert_eq!(repl.resolve(id), second);
        }
    }

    #[test]
    fn reverse_phi_chain_needs_only_one_retry_per_dependent_join() {
        let mut m = Module::default();
        let entry = m.new_block();
        let header = m.new_block();
        let ty = m.int(32);
        let seed = m.i32(7);
        let phis: Vec<_> = (0..4096).map(|_| m.phi(header, ty)).collect();
        for (pos, &id) in phis.iter().enumerate() {
            let next = phis.get(pos + 1).copied().unwrap_or(id);
            m.set_phi(id, vec![(seed, entry), (next, header)]);
        }
        let mut repl = Replacements::new(m.insts.len());
        let visits = m.fold_phis(&[entry, header], &mut repl);
        assert_eq!(visits, phis.len() * 2 - 1);
        assert!(phis.iter().all(|&id| repl.resolve(id) == seed));
    }

    #[test]
    fn merge_restores_the_parent_scope_before_each_sibling() {
        let mut m = Module::default();
        let [entry, left, child, right, join] = std::array::from_fn(|_| m.new_block());
        let one = m.i32(1);
        let two = m.i32(2);
        let cond = m.cmp(entry, pred::EQ, one, two);
        m.terminate(entry, Term::CondBr(cond, left, right));
        m.terminate(left, Term::Br(child));
        m.terminate(child, Term::Br(join));
        m.terminate(right, Term::Br(join));
        m.terminate(join, Term::Ret);
        for b in [left, child, right, join] {
            m.bin(b, Bin::Add, one, two);
            m.select(b, cond, one, two);
        }
        assert!(m.merge(REUSE | FACTS));
        assert!(m.blocks[child].body.is_empty());
        let yes = m.bool(true);
        let no = m.bool(false);
        for (b, expected) in [(left, yes), (right, no), (join, cond)] {
            let body = &m.blocks[b].body;
            assert_eq!(body.len(), 2);
            assert!(matches!(m.insts[body[1] as usize].op, Op::Select(c, ..) if c == expected));
        }
    }

    #[test]
    fn immutable_reads_dominate_while_lane_and_memory_values_expire() {
        // Model a buffer read before and after a barrier and in a dominated
        // block. A buffer store anywhere disqualifies this unannotated read.
        for writes in [false, true] {
            let mut m = Module::default();
            let entry = m.new_block();
            let next = m.new_block();
            let int = m.int(32);
            let void = m.void();
            let query = m.func_ty(int, vec![]);
            let action = m.func_ty(void, vec![]);
            let load = m.function(
                "dx.op.rawBufferLoad.i32",
                query,
                Some(Attr::ReadOnly),
                false,
            );
            let lane = m.function(
                "dx.op.waveReadLaneFirst.i32",
                query,
                Some(Attr::ReadOnly),
                false,
            );
            let barrier = m.function("dx.op.barrier", action, Some(Attr::NoDuplicate), false);
            let store = m.function("dx.op.bufferStore.i32", action, Some(Attr::NoUnwind), false);
            for block in [entry, entry, next] {
                if block == entry && !m.blocks[block].body.is_empty() {
                    m.call(block, barrier, vec![]);
                }
                for _ in 0..2 {
                    m.call(block, load, vec![]);
                    m.call(block, lane, vec![]);
                }
            }
            if writes {
                m.call(next, store, vec![]);
            }
            m.terminate(entry, Term::Br(next));
            m.terminate(next, Term::Ret);
            assert!(m.merge(FIXED | LOADS | REUSE));
            let calls = |callee| {
                m.blocks.iter().flat_map(|b| &b.body)
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if V::Func(f) == callee))
                .count()
            };
            assert_eq!(calls(load), if writes { 3 } else { 1 });
            assert_eq!(calls(lane), 3);
            assert_eq!(calls(barrier), 1);
            m.drop_dead(&m.reached());
            assert_eq!(m.blocks[entry].body.len(), 1);
            assert_eq!(m.blocks[next].body.len(), usize::from(writes));
        }
    }

    #[test]
    fn declaration_sweep_remaps_uses_and_metadata_across_two_compactions() {
        let mut m = Module::default();
        let b = m.new_block();
        let ty = m.int(32);
        let sig = m.func_ty(ty, vec![]);
        m.ptr(sig);
        m.function("main", sig, None, true);
        m.function("unused", sig, None, false);
        let live = m.function("effect", sig, None, false);
        let pinned = m.function("decl", sig, None, false);
        let stale = m.function("pure", sig, Some(Attr::ReadNone), false);
        m.md_value(pinned);
        let zero = m.i32(0);
        m.constant_global("unused", zero);
        let table = m.constant_global("lookup", zero);
        let shared = m.global("shared", ty, 3);
        let meta = m.constant_global("meta", zero);
        let dead = m.constant_global("unused2", zero);
        m.md_value(meta);
        m.call(b, stale, vec![]);
        m.load(b, dead);
        let read = m.load(b, table);
        m.store(b, shared, read);
        m.call(b, live, vec![]);
        m.terminate(b, Term::Ret);

        m.drop_dead(&m.reached());
        assert_eq!(m.func_ids["effect"], 1);
        assert_eq!(m.func_ids["decl"], 2);
        assert!(matches!(m.mds[0], MdDef::Value(_, V::Func(2))));
        assert!(matches!(m.mds[1], MdDef::Value(_, V::Global(2))));
        let retained = &m.blocks[b].body;
        assert_eq!(retained.len(), 3);
        assert!(matches!(
            m.insts[retained[0] as usize].op,
            Op::Load(V::Global(0))
        ));
        assert!(matches!(
            m.insts[retained[1] as usize].op,
            Op::Store(V::Global(1), _)
        ));
        assert!(matches!(m.insts[retained[2] as usize].op, Op::Call(1, _)));

        // Simulate a post-DCE transform removing both remaining effects.
        m.blocks[b].body.clear();
        m.drop_dead(&m.reached());
        assert_eq!(m.funcs.len(), 2);
        assert_eq!(m.func_ids["decl"], 1);
        assert_eq!(m.globals.len(), 2);
        assert_eq!(m.globals[0].name, "shared");
        assert!(matches!(m.mds[0], MdDef::Value(_, V::Func(1))));
        assert!(matches!(m.mds[1], MdDef::Value(_, V::Global(1))));
    }

    // The fixture uses usize when sampling operands. These 64-bit goldens
    // cover every module mask, in groups of eight, with 32 seeds per mask.
    // The usage flags and emitted bytes were checked against each mask's
    // pre-rewrite digest before grouping. Avoid hashing Debug formatting.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn check_pass_combinations() {
        let expected = [
            "76c40e9f623ddb15338e712133b6fb5fea1fe28a1943822a4eb120c4ee4e7b2b",
            "5cf48ed71048d6798a4ba9440d4e0828e477e56fb4e8ca336a3ca9451c202030",
            "f1796be20b7ae065aa25ecfbb7dab29fa72e3f640a7bd2abd3dbf56c681daf0a",
            "c22ee1b277b225d67c1d973583d161653f094b62a8d4aad58a6ff79f50af398d",
            "92b4ad483c5ef2a8859293ef7d82838b3c011a3b4f6d9dec79f153c7728c15fc",
            "7126e5052abbb7250f3c94bf12c5c3d98d4f0069283686670aa0290f402c14ac",
            "7ca62b20560b0885e4ff9d0ba692b84da866fcc6c7591715cafa1f8181b7d3be",
            "307ecb8f9e1dd94c8281a4f491ba707e13effa0df0bc4053a15a03cf364097c0",
        ];
        let masks: Vec<_> = (0..=ALL).filter(|m| m & FIRST == 0).collect();
        assert_eq!(masks.len(), expected.len() * 8);
        for (group, golden) in masks.chunks_exact(8).zip(expected) {
            let mut output = blake3::Hasher::new();
            for &flags in group {
                for seed in 0..32 {
                    let mut m = synthesize_test_module(seed);
                    m.opt_umin_bounds = seed % 2 == 0;
                    m.optimise(flags);
                    let usage = m.usage();
                    output.update(
                        &[
                            usage.wave_ops,
                            usage.int64,
                            usage.native_16bit,
                            usage.typed_uav_loads,
                            usage.heap_views,
                            usage.heap_samplers,
                            usage.atomic64,
                            usage.raw_buffers,
                        ]
                        .map(u8::from),
                    );
                    m.single_latches();
                    output.update(&m.write());
                }
            }
            assert_eq!(
                output.finalize().to_hex().as_str(),
                golden,
                "masks {group:?}"
            );
        }
    }

    #[test]
    fn random_modules_optimise_and_write_the_same_bytes_twice() {
        const SEED_COUNT: u64 = 50;
        for seed in 0..SEED_COUNT {
            let mut lhs_mod = synthesize_test_module(seed);
            let mut rhs_mod = synthesize_test_module(seed);
            lhs_mod.optimise(ALL);
            rhs_mod.optimise(ALL);
            assert_eq!(lhs_mod.usage(), rhs_mod.usage());
            lhs_mod.single_latches();
            rhs_mod.single_latches();
            let bytes_a = lhs_mod.write();
            let bytes_b = rhs_mod.write();
            assert_eq!(bytes_a, bytes_b, "determinism failed on seed {seed}");
            assert_eq!(&bytes_a[..4], b"BC\xC0\xDE");
            assert!(
                !lhs_mod
                    .funcs
                    .iter()
                    .any(|decl| decl.name == "dx.op.unusedHelper")
            );
            assert!(!lhs_mod.globals.iter().any(|glob| glob.name == "dead_tbl"));
        }
    }

    #[test]
    fn umin_upper_bound_and_const_fold_elide_redundant_clamps() {
        let build = |opt_umin_bounds: bool| {
            let mut s = shader::Shader::new(false);
            s.m.opt_umin_bounds = opt_umin_bounds;
            s.threads = Some([64u32, 1, 1]);
            let b = s.entry;
            let (i32t, voidt) = (s.t.i32, s.t.void);
            let (k0, k2, k4, k5, k100) =
                (s.m.i32(0), s.m.i32(2), s.m.i32(4), s.m.i32(5), s.m.i32(100));
            let (k_max, k_lim, mask1) = (s.m.i32(0x7fff_ffc0), s.m.i32(2097151), s.m.i8(1));
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
            // 1) (tid >> 5) << 2 has max bound 0x1fff_fffc <= 0x7fff_ffc0 -> UMin elided!
            let sh5 = s.m.bin(b, Bin::LShr, tid, k5);
            let tab_off = s.m.bin(b, Bin::Shl, sh5, k2);
            let clamp_tab = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[tab_off, k_max]);
            // 2) UMin(tid, 2097151) << 2 has max bound 0x007f_fffc <= 0x7fff_ffc0 -> outer UMin elided!
            let idx = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[tid, k_lim]);
            let sh2 = s.m.bin(b, Bin::Shl, idx, k2);
            let clamp_shift = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[sh2, k_max]);
            // 3) Constant UMin(100, 0x7fff_ffc0) -> 100.
            let clamp_k = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[k100, k_max]);
            // 4) Unbounded (tid << 4) MUST keep its UMin clamp!
            let unb = s.m.bin(b, Bin::Shl, tid, k4);
            let clamp_unb = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[unb, k_max]);
            let sum1 = s.m.bin(b, Bin::Add, clamp_tab, clamp_shift);
            let sum2 = s.m.bin(b, Bin::Add, clamp_k, clamp_unb);
            let sum = s.m.bin(b, Bin::Add, sum1, sum2);
            let uav = s.root_uav_handle(0);
            let undef = s.m.undef(i32t);
            s.op(
                b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                voidt,
                140,
                &[uav, k0, undef, sum, sum, sum, sum, mask1, k4],
            );
            s.m.terminate(b, Term::Ret);
            s.m.optimise(ALL);
            s.m.blocks.iter().flat_map(|blk| &blk.body).filter(|&&i| {
                matches!(&s.m.insts[i as usize].op, Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.binary.i32" && args.len() == 3 && s.m.int_k(args[0]).is_some_and(|(_, op)| op == 40))
            }).count()
        };
        // With `opt_umin_bounds` enabled (NVIDIA): only the inner UMin(tid, 2097151) and
        // unbounded UMin(tid << 4, 0x7fff_ffc0) remain.
        assert_eq!(
            build(true),
            2,
            "expected exactly 2 surviving UMin calls when enabled"
        );
        // With `opt_umin_bounds` disabled (AMD/Intel default): all 6 UMin calls
        // (4 explicit + inner UMin(tid, 2097151) + rawBufferStore's offset clamp) are preserved.
        assert_eq!(
            build(false),
            6,
            "expected all 6 UMin calls preserved when disabled"
        );
    }

    #[test]
    #[ignore = "manual opt/write throughput benchmark"]
    fn time_optimising_and_writing_modules() {
        use std::hint::black_box as sink;
        use std::time::Instant;

        const DIGEST_SEEDS: u64 = 50;
        const BENCH_MODS: u64 = 2_000;
        const BENCH_STEPS: u32 = 400;

        let mut mod_hasher = blake3::Hasher::new();
        for seed in 0..DIGEST_SEEDS {
            let mut module = synthesize_test_module(seed);
            module.optimise(ALL);
            let used = module.usage();
            module.single_latches();
            let raw = module.write();
            let flags = [
                u8::from(used.wave_ops),
                u8::from(used.int64),
                u8::from(used.typed_uav_loads),
                u8::from(used.heap_views),
                u8::from(used.heap_samplers),
                u8::from(used.atomic64),
            ];
            mod_hasher.update(&flags);
            mod_hasher.update(&(raw.len() as u64).to_le_bytes());
            mod_hasher.update(&raw);
        }
        println!("50-module digest={}", mod_hasher.finalize().to_hex());

        let start_mod = Instant::now();
        let mut mod_bytes = 0usize;
        for seed in 0..BENCH_MODS {
            let mut module = synthesize_test_module(seed);
            module.optimise(ALL);
            let _ = sink(module.usage());
            module.single_latches();
            mod_bytes += sink(module.write()).len();
        }
        let dur_mod = start_mod.elapsed();

        let mut shader_hasher = blake3::Hasher::new();
        let start_shader = Instant::now();
        let mut shader_bytes = 0usize;
        for iter in 0..200u32 {
            let mut sh = shader::Shader::new(false);
            sh.threads = Some([64u32, 1, 1]);
            let entry = sh.entry;
            let srv = sh.root_srv_handle(0);
            let uav = sh.root_uav_handle(1);
            let undef_v = sh.m.undef(sh.t.i32);
            let mask15 = sh.m.i8(15);
            let align4 = sh.m.i32(4);
            let mut accum = sh.m.i32(iter);
            for step in 0..BENCH_STEPS {
                let byte_off = sh.m.i32((step % 32) * 4);
                let loaded = sh.op(
                    entry,
                    "rawBufferLoad.i32",
                    Attr::ReadOnly,
                    sh.t.res_ret,
                    139,
                    &[srv, byte_off, undef_v, mask15, align4],
                );
                let x = sh.m.extract(entry, loaded, 0);
                let y = sh.m.extract(entry, loaded, 1);
                let min_a = sh.op(entry, "binary.i32", Attr::ReadNone, sh.t.i32, 40, &[x, y]);
                let min_b = sh.op(entry, "binary.i32", Attr::ReadNone, sh.t.i32, 40, &[x, y]);
                let pair_sum = sh.m.bin(entry, Bin::Add, min_a, min_b);
                accum = sh.m.bin(entry, Bin::Xor, accum, pair_sum);
            }
            let zero_off = sh.m.i32(0);
            sh.op(
                entry,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                sh.t.void,
                140,
                &[
                    uav, zero_off, undef_v, accum, accum, accum, accum, mask15, align4,
                ],
            );
            sh.m.terminate(entry, Term::Ret);
            let dxil_blob = sink(sh.finish());
            if iter < 4 {
                shader_hasher.update(&dxil_blob);
            }
            shader_bytes += dxil_blob.len();
        }
        let dur_shader = start_shader.elapsed();
        println!("large-shader digest={}", shader_hasher.finalize().to_hex());
        println!(
            "2000 modules: {:.2}ms ({mod_bytes} bytes); 200 shaders: {:.2}ms ({shader_bytes} bytes)",
            dur_mod.as_secs_f64() * 1e3,
            dur_shader.as_secs_f64() * 1e3,
        );
    }
}
