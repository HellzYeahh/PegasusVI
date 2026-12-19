//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: cross-block value numbering for immutable buffer reads across
//!   dominating blocks. When the shader contains no buffer stores or atomics,
//!   every buffer read is immutable; otherwise only reads from host-managed
//!   descriptor/shift/stride tables qualify (since title UAVs cannot alias
//!   them). Hoisting never moves a read out of a narrower branch or loop.
//!
//! Which passes run is `emit::shader_opt()` (`PEGASUS_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::hash::{Hash, Hasher};

use super::{
    Attr, Bin, Cast, Const, FastMap, Func, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef, V,
    for_each_operand, pred, rewrite_operands, successors,
};
use crate::emit::shader;

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// Dominator-scoped CSE for reads from immutable buffers and host tables.
pub const FIXED: u32 = 1 << 6;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// The passes over the module.
pub const MODULE: u32 = (DEAD | FOLD) | (REUSE | FACTS) | (LOADS | FIXED);
/// Every pass.
pub const ALL: u32 = MODULE | FIRST;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A native 16-bit type (`half` or `i16`), as a result or an operand.
    pub native_16bit: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
    /// A raw, structured, or RTAS buffer handle annotation (`shape == 11 | 12 | 16`).
    pub raw_buffers: bool,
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

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
pub(super) struct Tree {
    pub(super) order: Vec<usize>,
    pub(super) children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    pub(super) preds: Vec<Vec<usize>>,
    /// Immediate dominator of each block (`usize::MAX` if unreachable; `0` for entry).
    pub(super) idom: Vec<usize>,
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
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

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if (passes & (MODULE & !DEAD)) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..4 {
                let mut changed = self.merge(passes);
                changed |= self.pegasus_optimise_round(passes);
                if passes & FOLD != 0 {
                    changed |= self.prune();
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
            if self.pegasus_optimise_post_dce(passes) {
                self.drop_dead();
            }
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    pub(super) fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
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
                facts.record_cmp(opposite(pred_code), lhs, rhs, !holds);
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, val: V) -> Option<(u32, u64)> {
        let V::Const(i) = val else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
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
                .checked_add(self.u32_max_bound(*b, depth - 1))
                .unwrap_or(u32::MAX),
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

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                None
            }
            Op::Select(c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                let mut inner = false;
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t).is_some_and(|k| k.1 == 1)
                    && self.int_k(f).is_some_and(|k| k.1 == 0)
                {
                    return Some(c);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        let to_half = matches!(self.types[ty.0 as usize], TypeDef::Half);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            Const::Int(bits) if to_half && self.int_bits(from) == Some(16) => {
                                Some(self.f16(bits as u16))
                            }
                            Const::Half(bits) if self.int_bits(ty) == Some(16) => {
                                Some(self.int_const(ty, i64::from(bits as i16)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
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

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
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
    fn is_readonly_buf_load(&self, inst_id: u32, cat: &ReadonlyBufferCatalog) -> bool {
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

    /// Runs [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`], and [`FIXED`] together in
    /// one dominator-tree DFS walk. Returns whether any instruction or branch changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let ro_catalog = (passes & FIXED != 0).then(|| self.build_readonly_catalog());
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // Dominator-scoped expression table and per-block load/lane table.
        let mut dom_exprs = ExprTable::default();
        let mut dom_trail: Vec<(u64, u32)> = Vec::new();
        let mut block_reads = ExprTable::default();
        let mut facts = BranchFacts::with_inst_count(self.insts.len());
        let mut phi_dedup: FastMap<Vec<(usize, V)>, V> = FastMap::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave {
                expr_mark: usize,
                fact_mark: (usize, usize),
            },
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave {
                    expr_mark,
                    fact_mark,
                } => {
                    for (sig, inst_id) in dom_trail.drain(expr_mark..) {
                        dom_exprs.remove(sig, inst_id);
                    }
                    facts.rollback(fact_mark);
                    continue;
                }
            };
            let expr_mark = dom_trail.len();
            let fact_mark = facts.checkpoint();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.record_branch_fact(resolve(&repl, c), b == t, &mut facts, 8);
            }
            let have_i1_facts = facts.has_i1_facts();
            block_reads.reset();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                phi_dedup.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut phi_sig: Vec<(usize, V)> = Vec::with_capacity(incoming.len() + 1);
                    for &(val, pred_blk) in incoming {
                        phi_sig.push((pred_blk, resolve(&repl, val)));
                    }
                    phi_sig.sort_unstable();
                    // Include result type so undef phis of distinct types never alias.
                    phi_sig.push((ty.0 as usize, V::Global(u32::MAX)));
                    match phi_dedup.get(&phi_sig) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            phi_dedup.insert(phi_sig, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                rewrite_operands(&mut self.insts[i as usize].op, |v| {
                    let resolved = resolve(&repl, v);
                    if !have_i1_facts {
                        return resolved;
                    }
                    let subst = facts.subst_i1(resolved, yes, no);
                    changed |= subst != resolved;
                    subst
                });
                if !facts.known_cmp.is_empty()
                    && let Op::Cmp(pred_code, lhs, rhs) = self.insts[i as usize].op
                    && let Some(&holds) = facts.known_cmp.get(&(pred_code, lhs, rhs))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                let dom_cse_ok = match class {
                    Effect::Pure => (passes & REUSE) != 0,
                    Effect::Reads => ro_catalog
                        .as_ref()
                        .is_some_and(|cat| self.is_readonly_buf_load(i, cat)),
                    Effect::Lanes | Effect::Writes => false,
                };
                if dom_cse_ok {
                    match dom_exprs.probe_or_insert(&self.insts, &self.types, i) {
                        ExprLookup::Matched(prev) => {
                            repl[i as usize] = Some(prev);
                            changed = true;
                            continue;
                        }
                        ExprLookup::Stored(sig) => dom_trail.push((sig, i)),
                        ExprLookup::Skipped => {}
                    }
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let ExprLookup::Matched(prev) =
                        block_reads.probe_or_insert(&self.insts, &self.types, i)
                {
                    repl[i as usize] = Some(prev);
                    changed = true;
                    continue;
                }
                if class == Effect::Writes {
                    block_reads.reset();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let cond = resolve(&repl, c);
                let cond = if have_i1_facts {
                    facts.subst_i1(cond, yes, no)
                } else {
                    cond
                };
                self.blocks[b].term = Some(Term::CondBr(cond, t, f));
            }
            steps.push(Step::Leave {
                expr_mark,
                fact_mark,
            });
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let is_16bit =
            |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        let mut fn_tags = Vec::with_capacity(self.funcs.len());
        let mut ann_fn_id = None;
        for (fid, decl) in self.funcs.iter().enumerate() {
            let sym = decl.name.as_str();
            if sym == "dx.op.annotateHandle" {
                ann_fn_id = Some(fid as u32);
            }
            let tail = sym.strip_prefix("dx.op.").unwrap_or(sym);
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
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let expected = ann_fn_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if *f != expected {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native_16bit |= is_16bit(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let t = self.type_of(v);
                    u.int64 |= wide(t);
                    u.native_16bit |= is_16bit(t);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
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

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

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
