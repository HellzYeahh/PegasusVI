//! Control-flow structurisation (decision 0003): the program as one lane
//! runs it, without EXEC.
//!
//! Lane masks (EXEC, compare and carry results, the SGPRs they are saved
//! in) become per-lane booleans ([`Bools`]). A branch on a wave-wide test of
//! a mask (`s_cbranch_execz`, `vccz`, SCC of a mask operation) becomes a
//! branch on the lane's own bit: compiled code only skips work that lanes
//! outside the mask would not change, or tests a value that is the same in
//! every lane, so either way each lane can decide alone. A path-sensitive
//! pass then proves, for each vector instruction, that EXEC holds in every
//! lane that reaches it; what it cannot prove stays as the instruction's
//! guard, a per-lane `if` around it.
//!
//! The control-flow graph keeps its shape and must be reducible (DXIL's
//! only requirement). Helper lanes of a pixel shader count as live: on PC
//! their side effects are dropped too, and their computed values are only
//! observed via quad permutations and screen-space derivatives.
//!
//! Pixel-shader discards break strict per-lane independence ([`live_quad_sources`]):
//! hardware clears killed lanes from the live mask, branches out only when an entire
//! wave is dead, and otherwise widens the live mask into EXEC via `s_wqm`. Killed
//! lanes belonging to a still-active quad therefore keep executing to supply neighbor
//! derivative data, so their exit predicate is [`Atom::QuadLive`] (whether any lane in
//! the 2x2 quad remains alive) rather than their individual lane bit.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, VCC, Value};

/// A per-lane boolean: a node of [`Bools`]. Equal functions are equal nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bool(u32);

impl Bool {
    pub const FALSE: Bool = Bool(0);
    pub const TRUE: Bool = Bool(1);
}

/// What a variable of [`Bools`] stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Atom {
    /// The lane's bit of the compare or carry result in this VALU-written
    /// value, before EXEC masking.
    Lane(Value),
    /// An SCC value, the same in every lane.
    Uniform(Value),
    /// A lane mask joined at a block entry, by its low dword's phi.
    Phi(Value),
    /// `s_wqm` result: some lane of the quad is in the source mask.
    Quad(Value),
    /// True when at least one lane in the 2x2 pixel quad retains its bit in this
    /// live mask (widened into EXEC via `s_wqm`, tracked by [`live_quad_sources`]).
    QuadLive(Value), // live-quad predicate after pixel kill
    /// Unanalyzed register-pair lane mask `(lo_dword, hi_dword)` as observed at the
    /// use site (in Wave32 both elements hold the single mask dword). Lanes 32..64
    /// sample `hi_dword` regardless of whether the two halves were moved separately.
    Opaque(Value, Value), // (lo, hi) opaque mask dwords
    /// A constant mask other than all lanes or none.
    Constant(u64),
}

impl Atom {
    // SSA source extraction
    /// Iterates over the SSA value(s) supplying this atom's lane bit (zero for
    /// constants, one for single-word atoms, or both distinct dwords of an opaque pair).
    #[inline]
    pub fn values(self) -> impl Iterator<Item = Value> {
        let pair = match self {
            Atom::Constant(_) => [None, None],
            Atom::Opaque(lo, hi) => [Some(lo), (lo != hi).then_some(hi)],
            Atom::Lane(val)
            | Atom::Uniform(val)
            | Atom::Phi(val)
            | Atom::Quad(val)
            | Atom::QuadLive(val) => [Some(val), None],
        };
        pair.into_iter().flatten()
    }
}

/// Reduced ordered binary decision diagrams over [`Atom`]s.
#[derive(Debug, Clone)]
pub struct Bools {
    /// (variable, low, high); nodes 0 and 1 are the constants.
    nodes: Vec<(u32, Bool, Bool)>,
    /// Open-addressed canonicalisation index over non-terminal entries in `nodes`.
    unique_tbl: UniqueTable,
    /// Lossy direct-mapped `ite(f, g, h)` memoisation cache; evictions never alter node IDs.
    ite_cache: IteCache,
    atoms: Vec<Atom>,
    /// Reverse-postorder index of the block that defines each atom.
    born: Vec<usize>,
    ids: Map<Atom, u32>,
    overflow: bool,
}

/// The tables below have small integer keys; SipHash dominated run time.
type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;
type FastSet<K> = HashSet<K, BuildHasherDefault<Fx>>;

/// FxHash's multiply-rotate step.
#[derive(Default)]
struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

const TERMINAL: u32 = u32::MAX;
const MAX_NODES: usize = 1 << 21;
/// Case splits [`Bools::meet`] makes before it gives up.
const MAX_MEET: usize = 1 << 16;
/// Conditions [`Meets`] keeps; past that, they are searched anew.
const MAX_MEETS: usize = 1 << 18;

/// Cached unsatisfiable predicate conjunctions discovered by [`Bools::meet_seen`].
#[derive(Debug, Default)]
pub struct Meets {
    unsat: FastSet<Box<[u32]>>,
}

/// Bit width required to encode any valid node index `< MAX_NODES`.
const NODE_ID_BITS: u32 = MAX_NODES.trailing_zeros();
const NODE_ID_MASK: u32 = (1u32 << NODE_ID_BITS) - 1;
const TAG_BITS: u32 = 32 - NODE_ID_BITS;
const _: () = assert!(MAX_NODES.is_power_of_two() && NODE_ID_BITS < 32);

/// Initial slot capacity for [`UniqueTable`]; doubles whenever load exceeds 50%.
const UNIQUE_INIT_CAP: usize = 1 << 8;
/// Initial and maximum slot counts for [`IteCache`] (16 B/entry -> 16 MiB cap).
const ITE_CACHE_INIT: usize = 1 << 8;
const ITE_CACHE_CAP: usize = 1 << 20;
const ITE_EMPTY_KEY: u32 = u32::MAX;

#[inline]
fn splitmix_triple(var: u32, lo: Bool, hi: Bool) -> u64 {
    let mut z = u64::from(lo.0)
        | (u64::from(hi.0) << NODE_ID_BITS)
        | (u64::from(var) << (NODE_ID_BITS * 2));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn pack_tagged_node(hash: u64, id: Bool) -> u32 {
    let tag = ((hash >> (64 - TAG_BITS)) as u32) << NODE_ID_BITS;
    tag | id.0
}

/// Open-addressed hash table deduplicating non-terminal BDD nodes with inline hash tags.
/// Slot `0` denotes an empty bucket (terminal nodes 0 and 1 are never inserted).
#[derive(Debug, Clone)]
struct UniqueTable {
    buckets: Vec<u32>,
}

impl UniqueTable {
    fn new() -> Self {
        Self {
            buckets: vec![0; UNIQUE_INIT_CAP],
        }
    }

    fn reset(&mut self) {
        self.buckets.fill(0);
    }

    /// Number of buckets currently allocated (always a power of two).
    #[cfg(test)]
    fn capacity(&self) -> usize {
        self.buckets.len()
    }

    /// Probes for `(var, lo, hi)`. Returns `Ok(existing)` on hit or `Err((bucket_idx, hash))`
    /// pointing to the first free bucket on miss.
    #[inline]
    fn probe(
        &self,
        nodes: &[(u32, Bool, Bool)],
        var: u32,
        lo: Bool,
        hi: Bool,
    ) -> Result<Bool, (usize, u64)> {
        let hash = splitmix_triple(var, lo, hi);
        let expected_tag = pack_tagged_node(hash, Bool::FALSE);
        let slot_mask = self.buckets.len() - 1;
        let mut pos = (hash as usize) & slot_mask;
        loop {
            let entry = self.buckets[pos];
            if entry == 0 {
                return Err((pos, hash));
            }
            let node_id = entry & NODE_ID_MASK;
            if (entry & !NODE_ID_MASK) == expected_tag && nodes[node_id as usize] == (var, lo, hi) {
                return Ok(Bool(node_id));
            }
            pos = (pos + 1) & slot_mask;
        }
    }

    #[inline]
    fn insert_at(&mut self, nodes: &[(u32, Bool, Bool)], idx: usize, hash: u64, id: Bool) {
        let non_terminals = nodes.len() - 2;
        if non_terminals * 2 > self.buckets.len() {
            self.rehash(nodes, self.buckets.len() * 2);
        } else {
            self.buckets[idx] = pack_tagged_node(hash, id);
        }
    }

    fn rehash(&mut self, nodes: &[(u32, Bool, Bool)], new_cap: usize) {
        self.buckets.clear();
        self.buckets.resize(new_cap, 0);
        let slot_mask = new_cap - 1;
        for (raw_id, &(var, lo, hi)) in nodes.iter().enumerate().skip(2) {
            let hash = splitmix_triple(var, lo, hi);
            let mut pos = (hash as usize) & slot_mask;
            while self.buckets[pos] != 0 {
                pos = (pos + 1) & slot_mask;
            }
            self.buckets[pos] = pack_tagged_node(hash, Bool(raw_id as u32));
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct IteEntry {
    f: u32,
    g: u32,
    h: u32,
    res: u32,
}

impl IteEntry {
    const EMPTY: IteEntry = IteEntry {
        f: ITE_EMPTY_KEY,
        g: ITE_EMPTY_KEY,
        h: ITE_EMPTY_KEY,
        res: ITE_EMPTY_KEY,
    };
}

/// Bounded direct-mapped memoisation cache for `Bools::ite`.
#[derive(Debug, Clone)]
struct IteCache {
    entries: Vec<IteEntry>,
    writes_since_grow: usize,
}

impl IteCache {
    fn new() -> Self {
        Self {
            entries: vec![IteEntry::EMPTY; ITE_CACHE_INIT],
            writes_since_grow: 0,
        }
    }

    fn reset(&mut self) {
        self.entries.fill(IteEntry::EMPTY);
        self.writes_since_grow = 0;
    }

    #[inline]
    fn slot_index(f: u32, g: u32, h: u32, cap: usize) -> usize {
        let mut z = (u64::from(f) << 32) ^ u64::from(g);
        z = z.wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ u64::from(h).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        z = z.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        ((z ^ (z >> 27)) as usize) & (cap - 1)
    }

    #[inline]
    fn get(&self, f: Bool, g: Bool, h: Bool) -> Option<Bool> {
        let entry = self.entries[Self::slot_index(f.0, g.0, h.0, self.entries.len())];
        (entry.f == f.0 && entry.g == g.0 && entry.h == h.0).then_some(Bool(entry.res))
    }

    #[inline]
    fn put(&mut self, f: Bool, g: Bool, h: Bool, res: Bool) {
        self.writes_since_grow += 1;
        if self.writes_since_grow * 8 > self.entries.len() && self.entries.len() < ITE_CACHE_CAP {
            let target_cap = (self.entries.len() * 4).min(ITE_CACHE_CAP);
            let prev = std::mem::replace(&mut self.entries, vec![IteEntry::EMPTY; target_cap]);
            for entry in prev {
                if entry.f != ITE_EMPTY_KEY {
                    let pos = Self::slot_index(entry.f, entry.g, entry.h, target_cap);
                    self.entries[pos] = entry;
                }
            }
            self.writes_since_grow = 0;
        }
        let pos = Self::slot_index(f.0, g.0, h.0, self.entries.len());
        self.entries[pos] = IteEntry {
            f: f.0,
            g: g.0,
            h: h.0,
            res: res.0,
        };
    }
}

impl Bools {
    fn new() -> Self {
        Bools {
            nodes: vec![
                (TERMINAL, Bool::FALSE, Bool::FALSE),
                (TERMINAL, Bool::TRUE, Bool::TRUE),
            ],
            unique_tbl: UniqueTable::new(),
            ite_cache: IteCache::new(),
            atoms: Vec::new(),
            born: Vec::new(),
            ids: Map::default(),
            overflow: false,
        }
    }

    /// Resets the table back to the two terminal constants while preserving heap
    /// allocations across structurisation retries.
    fn reset_in_place(&mut self) {
        let tbl = self;
        tbl.nodes.truncate(2);
        tbl.unique_tbl.reset();
        tbl.ite_cache.reset();
        tbl.atoms.clear();
        tbl.born.clear();
        tbl.ids.clear();
        tbl.overflow = false;
    }

    /// Creates an empty BDD table declaring the exact same atoms in reversed variable order
    /// (most recently introduced atoms nearest the root).
    fn reversed_order(&self) -> Self {
        let mut out = Bools::new();
        out.atoms = self.atoms.iter().rev().copied().collect();
        out.born = self.born.iter().rev().copied().collect();
        for (var_idx, &atom) in out.atoms.iter().enumerate() {
            out.ids.insert(atom, var_idx as u32);
        }
        out
    }

    /// Clones the canonical node set and variable ordering with an empty `ite` cache.
    fn clone_nodes_only(&self) -> Self {
        let src = self;
        Bools {
            nodes: src.nodes.clone(),
            unique_tbl: src.unique_tbl.clone(),
            ite_cache: IteCache::new(),
            atoms: src.atoms.clone(),
            born: src.born.clone(),
            ids: src.ids.clone(),
            overflow: src.overflow,
        }
    }

    /// Translates `node` from `src` into `self`'s variable ordering via memoised Shannon
    /// reconstruction. Every atom referenced by `node` must already exist in `self`.
    fn import_from(&mut self, src: &Bools, node: Bool, cache: &mut Map<Bool, Bool>) -> Bool {
        if node.0 <= Bool::TRUE.0 {
            return node;
        }
        if let Some(&mapped) = cache.get(&node) {
            return mapped;
        }
        let (src_var, src_lo, src_hi) = src.nodes[node.0 as usize];
        let mapped_lo = self.import_from(src, src_lo, cache);
        let mapped_hi = self.import_from(src, src_hi, cache);
        let dst_var = self.ids[&src.atoms[src_var as usize]];
        let decision = self.mk(dst_var, Bool::FALSE, Bool::TRUE);
        let rebuilt = self.ite(decision, mapped_hi, mapped_lo);
        cache.insert(node, rebuilt);
        rebuilt
    }

    /// The atom tested at the top of `b` and the results when it is false
    /// and true; `None` for the constants.
    pub fn node(&self, b: Bool) -> Option<(Atom, Bool, Bool)> {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        (v != TERMINAL).then(|| (self.atoms[v as usize], lo, hi))
    }

    /// The atoms `b` depends on, in variable order.
    pub fn support(&self, b: Bool) -> Vec<Atom> {
        let mut vars = self.vars(b);
        vars.sort_unstable();
        vars.into_iter().map(|v| self.atoms[v as usize]).collect()
    }

    fn vars(&self, root: Bool) -> Vec<u32> {
        let mut visited: FastSet<Bool> = FastSet::default();
        let mut seen_vars: FastSet<u32> = FastSet::default();
        let mut out_vars = Vec::new();
        let mut work = vec![root];
        while let Some(cur) = work.pop() {
            let (var, lo, hi) = self.nodes[cur.0 as usize];
            if var == TERMINAL || !visited.insert(cur) {
                continue;
            }
            if seen_vars.insert(var) {
                out_vars.push(var);
            }
            work.push(lo);
            work.push(hi);
        }
        out_vars
    }

    fn atom(&mut self, atom: Atom, born: usize) -> Bool {
        let v = *self.ids.entry(atom).or_insert_with(|| {
            self.atoms.push(atom);
            self.born.push(born);
            (self.atoms.len() - 1) as u32
        });
        self.mk(v, Bool::FALSE, Bool::TRUE)
    }

    fn mk(&mut self, v: u32, lo: Bool, hi: Bool) -> Bool {
        if lo == hi {
            return lo;
        }
        let (bucket_idx, hash) = match self.unique_tbl.probe(&self.nodes, v, lo, hi) {
            Ok(existing) => return existing,
            Err(miss) => miss,
        };
        if self.nodes.len() >= MAX_NODES {
            // The caller fails once it sees `overflow`.
            self.overflow = true;
            return Bool::FALSE;
        }
        let id = Bool(self.nodes.len() as u32);
        self.nodes.push((v, lo, hi));
        self.unique_tbl.insert_at(&self.nodes, bucket_idx, hash, id);
        id
    }

    /// Cofactors of `b` for `v`, which is `b`'s top variable or above it.
    fn split(&self, b: Bool, v: u32) -> (Bool, Bool) {
        match self.nodes[b.0 as usize] {
            (bv, lo, hi) if bv == v => (lo, hi),
            _ => (b, b),
        }
    }

    fn ite(&mut self, f: Bool, g: Bool, h: Bool) -> Bool {
        if f == Bool::TRUE || g == h {
            return g;
        }
        if f == Bool::FALSE {
            return h;
        }
        if (g, h) == (Bool::TRUE, Bool::FALSE) {
            return f;
        }
        if let Some(node_hit) = self.ite_cache.get(f, g, h) {
            return node_hit;
        }
        let top = |b: Bool| self.nodes[b.0 as usize].0;
        let v = top(f).min(top(g)).min(top(h));
        let ((f0, f1), (g0, g1), (h0, h1)) = (self.split(f, v), self.split(g, v), self.split(h, v));
        let lo = self.ite(f0, g0, h0);
        let hi = self.ite(f1, g1, h1);
        let res = self.mk(v, lo, hi);
        self.ite_cache.put(f, g, h, res);
        res
    }

    #[inline]
    pub(crate) fn and(&mut self, lhs: Bool, rhs: Bool) -> Bool {
        self.ite(lhs, rhs, Bool::FALSE)
    }

    #[inline]
    pub(crate) fn or(&mut self, lhs: Bool, rhs: Bool) -> Bool {
        self.ite(lhs, Bool::TRUE, rhs)
    }

    #[inline]
    pub(crate) fn not(&mut self, pred: Bool) -> Bool {
        self.ite(pred, Bool::FALSE, Bool::TRUE)
    }

    #[inline]
    pub(crate) fn xor(&mut self, lhs: Bool, rhs: Bool) -> Bool {
        let not_rhs = self.not(rhs);
        self.ite(lhs, not_rhs, rhs)
    }

    /// Whether some lane can satisfy every `(b, holds)` of `all` at once:
    /// `b` where `holds`, its negation where not. Yes when the search grows
    /// too large to finish.
    pub fn meet(&self, all: &[(Bool, bool)]) -> bool {
        self.meet_seen(all, &mut Meets::default())
    }

    /// Runs [`Self::meet`] reusing and updating previously proven unsatisfiable
    /// sub-conjunctions stored in `seen` for the same [`Bools`] instance.
    pub fn meet_seen(&self, all: &[(Bool, bool)], seen: &mut Meets) -> bool {
        self.meet_within(all, MAX_MEET, seen)
    }

    /// [`Self::meet_seen`] with `budget` case splits.
    fn meet_within(&self, all: &[(Bool, bool)], mut budget: usize, seen: &mut Meets) -> bool {
        let mut work = all
            .iter()
            .map(|&(b, holds)| b.0 << 1 | u32::from(holds))
            .collect();
        self.meet_in(0, &mut work, &mut budget, seen)
    }

    /// Recursive case-split satisfiability check over `work[at..]` (encoded as
    /// `(node_id << 1) | required_bit`). Memoising unsatisfiable sorted literal sets
    /// in `seen` collapses exponential cofactor overlap without changing soundness.
    fn meet_in(
        &self,
        at: usize,
        work: &mut Vec<u32>,
        budget: &mut usize,
        seen: &mut Meets,
    ) -> bool {
        // Constants either fail or say nothing.
        let mut kept = at;
        for i in at..work.len() {
            let (b, holds) = (work[i] >> 1, work[i] & 1 != 0);
            if b > Bool::TRUE.0 {
                work[kept] = work[i];
                kept += 1;
            } else if (b == Bool::TRUE.0) != holds {
                work.truncate(at);
                return false;
            }
        }
        work.truncate(kept);
        if kept == at || *budget == 0 {
            work.truncate(at);
            return true;
        }
        // As a set: neither order nor repeats change the search.
        work[at..].sort_unstable();
        let mut end = at + 1;
        for i in at + 1..kept {
            if work[i] != work[end - 1] {
                work[end] = work[i];
                end += 1;
            }
        }
        work.truncate(end);
        if seen.unsat.contains(&work[at..]) {
            work.truncate(at);
            return false;
        }
        *budget -= 1;
        let top = |code: u32| self.nodes[(code >> 1) as usize].0;
        let v = work[at..].iter().map(|&c| top(c)).min().expect("not empty");
        let mut found = false;
        for value in [false, true] {
            for i in at..end {
                let (lo, hi) = self.split(Bool(work[i] >> 1), v);
                work.push((if value { hi } else { lo }).0 << 1 | work[i] & 1);
            }
            if self.meet_in(end, work, budget, seen) {
                found = true;
                break;
            }
        }
        if !found && seen.unsat.len() < MAX_MEETS {
            seen.unsat.insert(work[at..end].into());
        }
        work.truncate(at);
        found
    }

    #[inline]
    pub(crate) fn implies(&mut self, ant: Bool, cons: Bool) -> bool {
        let not_cons = self.not(cons);
        self.and(ant, not_cons) == Bool::FALSE
    }

    /// `b` with every atom born at reverse-postorder index `from` or later
    /// existentially quantified: what still holds once those are redefined.
    fn forget(&mut self, b: Bool, from: usize, memo: &mut Map<Bool, Bool>) -> Bool {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        if v == TERMINAL {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let lo = self.forget(lo, from, memo);
        let hi = self.forget(hi, from, memo);
        let r = if self.born[v as usize] >= from {
            self.or(lo, hi)
        } else {
            self.mk(v, lo, hi)
        };
        memo.insert(b, r);
        r
    }

    fn restrict(&mut self, b: Bool, v: u32, value: bool, memo: &mut Map<Bool, Bool>) -> Bool {
        let (bv, lo, hi) = self.nodes[b.0 as usize];
        if bv == TERMINAL || bv > v {
            return b;
        }
        if bv == v {
            return if value { hi } else { lo };
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let l = self.restrict(lo, v, value, memo);
        let h = self.restrict(hi, v, value, memo);
        let r = self.mk(bv, l, h);
        memo.insert(b, r);
        r
    }

    /// Reports whether node allocation hit `MAX_NODES`, invalidating subsequent queries.
    #[inline]
    pub(crate) fn overflowed(&self) -> bool {
        self.overflow
    }

    /// Returns the unit BDD variable for `atom` if already registered in this table.
    pub(crate) fn var(&mut self, target: Atom) -> Option<Bool> {
        let var_id = *self.ids.get(&target)?;
        Some(self.mk(var_id, Bool::FALSE, Bool::TRUE))
    }

    /// Substitutes BDD function `replacement` for variable node `var_node` inside `root`.
    pub(crate) fn compose(&mut self, root: Bool, var_node: Bool, replacement: Bool) -> Bool {
        let target_var = self.nodes[var_node.0 as usize].0;
        if target_var == TERMINAL {
            return root;
        }
        let mut cache = Map::default();
        let pos_branch = self.restrict(root, target_var, true, &mut cache);
        cache.clear();
        let neg_branch = self.restrict(root, target_var, false, &mut cache);
        self.ite(replacement, pos_branch, neg_branch)
    }

    /// Existentially quantifies every atom whose birth RPO index satisfies `predicate`.
    pub(crate) fn forget_where(&mut self, root: Bool, predicate: &dyn Fn(usize) -> bool) -> Bool {
        fn quant(
            tbl: &mut Bools,
            cur: Bool,
            predicate: &dyn Fn(usize) -> bool,
            cache: &mut Map<Bool, Bool>,
        ) -> Bool {
            let (var_id, lo_child, hi_child) = tbl.nodes[cur.0 as usize];
            if var_id == TERMINAL {
                return cur;
            }
            if let Some(&memo_val) = cache.get(&cur) {
                return memo_val;
            }
            let q_lo = quant(tbl, lo_child, predicate, cache);
            let q_hi = quant(tbl, hi_child, predicate, cache);
            let res = if predicate(tbl.born[var_id as usize]) {
                tbl.or(q_lo, q_hi)
            } else {
                tbl.mk(var_id, q_lo, q_hi)
            };
            cache.insert(cur, res);
            res
        }
        quant(self, root, predicate, &mut Map::default())
    }

    /// `b` with each atom that `known` decides replaced by its value.
    fn given(&mut self, mut b: Bool, known: Bool) -> Bool {
        let mut restrict_cache: Map<Bool, Bool> = Map::default();
        for v in self.vars(b) {
            let x = self.mk(v, Bool::FALSE, Bool::TRUE);
            let nx = self.not(x);
            let forced = if self.implies(known, x) {
                Some(true)
            } else if self.implies(known, nx) {
                Some(false)
            } else {
                None
            };
            if let Some(val) = forced {
                restrict_cache.clear();
                b = self.restrict(b, v, val, &mut restrict_cache);
            }
        }
        b
    }
}

/// Companion BDD table with inverted variable order (newest atoms at the root) for
/// compact DXIL guard emission: nested guards share their enclosing parent subtree
/// directly instead of duplicating it along every leaf.
pub(crate) struct ReorderedDag {
    // inverted-order lowering BDD
    table: Bools,
    forward_map: Map<Bool, Bool>,
    /// Diagnostics-only mirror verifying exact semantic round-trip into the source order.
    verify_back: Option<(Bools, Map<Bool, Bool>)>,
}

impl ReorderedDag {
    // bidirectional lowering support
    /// Constructs an empty reversed-order BDD table over the atoms of `source`.
    pub(crate) fn new(source: &Bools) -> Self {
        Self {
            table: source.reversed_order(),
            forward_map: Map::default(),
            verify_back: None,
        }
    }

    /// Imports node `node` from `source` into the reversed ordering, returning `None` on overflow.
    pub(crate) fn import(&mut self, source: &Bools, node: Bool) -> Option<Bool> {
        let mapped = self.table.import_from(source, node, &mut self.forward_map);
        if self.table.overflowed() {
            return None;
        }
        if cfg!(feature = "diagnostics") {
            let (mirror, mirror_cache) = self
                .verify_back
                .get_or_insert_with(|| (source.clone_nodes_only(), Map::default()));
            let roundtrip = mirror.import_from(&self.table, mapped, mirror_cache);
            assert!(
                mirror.overflowed() || roundtrip == node,
                "reordered guard BDD diverged from source semantics"
            );
        }
        Some(mapped)
    }

    /// Reads the root atom and cofactors of `node` in this reversed table.
    #[inline]
    pub(crate) fn node(&self, node: Bool) -> Option<(Atom, Bool, Bool)> {
        self.table.node(node)
    }
}

/// How a lane leaves a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneExit {
    Jump(usize),
    /// To `taken` in lanes where `when` holds. A condition over
    /// [`Atom::Uniform`]s only is a uniform branch.
    Branch {
        when: Bool,
        taken: usize,
        not_taken: usize,
    },
    End,
    Indirect,
}

/// A [`Program`] as one lane runs it: same blocks, per-lane branches.
#[derive(Debug, Clone)]
pub struct Structured {
    pub bools: Bools,
    /// Per block.
    pub exits: Vec<LaneExit>,
    /// Per block and instruction: the condition, beyond reaching it, under
    /// which a lane runs a vector instruction; `None` when reaching it is
    /// enough (lanes outside EXEC then never get there, so a VGPR write
    /// needs no old value). Always `None` for scalar instructions.
    pub guards: Vec<Vec<Option<Bool>>>,
    /// Per block: what holds in every lane that enters it (over forward
    /// edges; a loop header forgets what its loop redefines).
    pub reach: Vec<Bool>,
    /// The lane's bit of each lane-mask value, by its low dword's value.
    pub masks: HashMap<Value, Bool>,
    /// Exact Wave64 pairs for checking masks at their uses.
    paired_masks: Map<Key, Bool>,
    /// Wave64 masks: low dword's value by the high dword's.
    pub highs: HashMap<Value, Value>,
    /// Masks (low dwords) set only in lanes whose EXEC bit is set where
    /// they are written: every such lane reaches the writing block, so a
    /// ballot there gives the mask as data. No split low dword, as in
    /// `masks`.
    pub active: HashSet<Value>,
    /// Incoming lane boolean per predecessor edge (in block predecessor order)
    /// for each [`Atom::Phi`] id.
    pub phi_masks: HashMap<Value, Vec<Bool>>,
    /// Blocks whose closing branch the whole wave takes together ([`structure_wide`]): its
    /// `when` is still the lane's own bit; the wave goes by all of them.
    pub wide: HashSet<usize>,
    /// Per block closed by a branch on a lane mask: whether the console takes it when some
    /// lane's `when` holds (`true`) or when every lane's does (`false`).
    pub wave_any: Vec<Option<bool>>,
    /// SCC values a mask operation sets when some lane's bit of its result is set, with that
    /// lane bit: as data such an SCC is "some lane of the wave has it".
    pub scc_some: HashMap<Value, Bool>,
    /// Per-block lane-inactive predicate for `s_cbranch_execz` sites stripped by IR passes
    /// ([`crate::ir::left`]); hardware skips the region when this holds across every lane.
    pub left: HashMap<usize, Bool>, // stripped execz lane condition
    /// Instruction sites `(block, inst_idx)` inside a stripped region whose EXEC is not
    /// proven a subset of lanes active at the stripped branch.
    pub revived: HashSet<(usize, usize)>, // sites potentially reviving lanes
    /// Stripped branch blocks whose region can propagate revived EXEC lanes past the region.
    pub leaks: HashSet<usize>, // stripped regions leaking EXEC
}

impl Structured {
    pub(crate) fn mask_bits(&self, low: Value, high: Option<Value>) -> Option<Bool> {
        match high {
            Some(high) => self.paired_masks.get(&(low, high)),
            None => self.masks.get(&low),
        }
        .copied()
    }
}

/// Collects scalar mask SSA values consumed by `s_wqm_b*` instructions (pixel live masks
/// widened into whole-quad mode after a discard, driving [`Atom::QuadLive`] kill checks).
pub fn live_quad_sources(prog: &Program) -> HashSet<Value> {
    let mut wqm_inputs = HashSet::new();
    for blk in &prog.blocks {
        for ins in &blk.insts {
            if ins.name().starts_with("s_wqm_b") {
                for &(reg, val) in &ins.reads {
                    if matches!(reg, Reg::S(_)) {
                        wqm_inputs.insert(val);
                    }
                }
            }
        }
    }
    wqm_inputs
}

thread_local! {
    /// Thread-local flag disabled inside [`without_live_quads`].
    static ENABLE_LIVE_QUADS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Executes `body` without generating [`Atom::QuadLive`] kill predicates, falling back to
/// direct per-lane discard branches when whole-quad lowering cannot translate a shader.
pub fn without_live_quads<T>(body: impl FnOnce() -> T) -> T {
    let prev = ENABLE_LIVE_QUADS.replace(false);
    let result = body();
    ENABLE_LIVE_QUADS.set(prev);
    result
}

/// Builds the per-lane form of `program`.
pub fn structure(program: &Program) -> Result<Structured, ShaderError> {
    structure_wide(program, &HashSet::new())
}

/// [`structure`], with the branches that close the blocks of `wide` kept as the console has
/// them: one decision for the whole wave (`s_cbranch_execz` and `vccz`: taken when no lane's
/// bit is set; `execnz` and `vccnz`: when some lane's is; SCC of a mask operation likewise,
/// [`Structured::wave_any`]), which every lane follows. A lane
/// then learns nothing about its own bit from the way it went, so past such a branch EXEC
/// stays a guard on every vector instruction, as it is on the console. For a console wave
/// run as two host waves, which exchange that decision and can then meet (a group barrier)
/// inside the branch.
pub fn structure_wide(program: &Program, wide: &HashSet<usize>) -> Result<Structured, ShaderError> {
    let _span = pegasus_tracy::zone!("pegasus::shader::structurise");
    let mut solver = Lanes::init(program)?;
    solver.wide = wide.clone();
    for &blk in wide {
        if let Some(flag) = solver.wide_flags.get_mut(blk) {
            *flag = true;
        }
    }
    loop {
        let execs = solver.masks_in_order();
        let cond = solver.paths()?;
        let (wrong, new_derived) = solver.check_joins(&cond);
        if solver.b.overflow {
            return Err(TOO_LARGE);
        }
        if wrong.is_empty() && new_derived.is_empty() {
            return solver.finish(&execs, &cond);
        }
        solver.unresolved.extend(wrong);
        solver.derived_phis.extend(new_derived);
        solver.reset();
    }
}

/// A lane mask by the values of its low and high dword (both the low one in
/// wave32).
type Key = (Value, Value);

struct Lanes<'a> {
    p: &'a Program,
    order: Vec<usize>,
    /// Reverse-postorder index per block.
    index: Vec<usize>,
    /// Per block, in predecessor order: (block, over its taken edge).
    incoming: Vec<Vec<(usize, bool)>>,
    /// Block and instruction index writing each value.
    defs: Map<Value, (usize, usize)>,
    /// Block and index of each phi value.
    phis: Map<Value, (usize, usize)>,
    /// Mask joins found wrong when resolved to a constant: atoms instead.
    unresolved: HashSet<Value>,
    /// Phi ids whose joins depend on EXEC or VALU results (including along
    /// back edges), carried across resets so their joins stay in `masks`.
    derived_phis: HashSet<Value>,
    b: Bools,
    /// Masks derived from EXEC and VALU results.
    masks: Map<Key, Bool>,
    /// Other values read as masks: constants, uniform selects, opaque ones.
    other: Map<Key, Bool>,
    /// Pairs read as masks that `mask` does not see: carry-ins, and pairs
    /// joins take over back edges.
    seen: Vec<Key>,
    /// For branches: SCC of a mask operation ("some lane is set") as the
    /// lane's own bit.
    scc_lane: Map<Value, Bool>,
    /// Joins resolved to a constant, to check once all edges are known.
    joins: Vec<Join>,
    /// [`Atom::Phi`] joins created in the current pass, resolved in
    /// `check_joins` and exported in `finish`.
    phi_joins: Vec<PhiJoin>,
    phi_join_ids: HashSet<Value>,
    /// Per block: what a lane knows on entry, over forward edges only.
    first: Vec<Bool>,
    /// Per block ending in a branch: when a lane takes it.
    when: Vec<Option<Bool>>,
    /// See [`Structured::active`].
    active: HashSet<Value>,
    /// See [`Structured::wide`].
    wide: HashSet<usize>,
    /// Flat boolean table mirroring [`Self::wide`] for constant-time edge lookups.
    wide_flags: Vec<bool>,
    /// SCC values of [`Self::scc_lane`] that are set when EVERY lane's bit is (`s_cmp_eq` of
    /// two masks: "no lane differs"); the others are set when some lane's is.
    scc_every: HashSet<Value>,
    /// See [`Structured::wave_any`].
    wave_any: Vec<Option<bool>>,
    /// Per-block lane-inactive predicate for stripped `s_cbranch_execz` sentinels.
    stripped_conds: Vec<Option<Bool>>,
    /// Live mask values fed to `s_wqm` (empty when [`without_live_quads`] is active).
    wqm_live_masks: HashSet<Value>,
    /// Per-kill SCC quad-liveness atoms ([`Atom::QuadLive`]) overriding `scc_lane` at branches.
    kill_quad_scc: Map<Value, Bool>,
}

/// A mask join taken as `value` in every lane that reaches `block`: each
/// incoming mask held (or failed) on its edge.
struct Join {
    block: usize,
    /// The phi value naming the join.
    id: Value,
    value: bool,
    derived: bool,
    args: Vec<Key>,
}

/// A mask join represented as [`Atom::Phi`], whose incoming edge masks are
/// resolved once every block (including loop back edges) has been visited.
struct PhiJoin {
    block: usize,
    id: Value,
    derived: bool,
    args: Vec<Key>,
}

struct SopMasks {
    dst: Option<(Key, Bool)>,
    exec: Option<(Key, Bool)>,
    /// Some operand derives from EXEC or a VALU result.
    derived: bool,
    /// For branches: SCC ("result is not zero") per lane.
    scc: Option<Bool>,
}

const MAX_ROUNDS: usize = 256;

impl<'a> Lanes<'a> {
    fn init(p: &'a Program) -> Result<Self, ShaderError> {
        let blocks = &p.blocks;
        let order = crate::ir::reverse_postorder(blocks);
        let mut index = vec![usize::MAX; blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        check_reducible(p, &order, &index)?;
        let mut incoming = vec![Vec::new(); blocks.len()];
        let (mut defs, mut phis) = (Map::default(), Map::default());
        for (b, block) in blocks.iter().enumerate() {
            for (k, s) in block.exit.successors().into_iter().enumerate() {
                incoming[s].push((b, k == 0));
            }
            for (i, phi) in block.phis.iter().enumerate() {
                phis.insert(phi.value, (b, i));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    defs.insert(v, (b, i));
                }
            }
        }
        let wqm_live_masks = if ENABLE_LIVE_QUADS.get() {
            live_quad_sources(p)
        } else {
            HashSet::new()
        };
        Ok(Lanes {
            p,
            order,
            index,
            incoming,
            defs,
            phis,
            unresolved: HashSet::new(),
            derived_phis: HashSet::new(),
            b: Bools::new(),
            masks: Map::default(),
            other: Map::default(),
            seen: Vec::new(),
            scc_lane: Map::default(),
            joins: Vec::new(),
            phi_joins: Vec::new(),
            phi_join_ids: HashSet::new(),
            first: vec![Bool::FALSE; blocks.len()],
            when: vec![None; blocks.len()],
            active: HashSet::new(),
            wide: HashSet::new(),
            wide_flags: vec![false; blocks.len()],
            scc_every: HashSet::new(),
            wave_any: vec![None; blocks.len()],
            stripped_conds: vec![None; blocks.len()],
            wqm_live_masks,
            kill_quad_scc: Map::default(),
        })
    }

    fn reset(&mut self) {
        self.b.reset_in_place();
        self.masks.clear();
        self.other.clear();
        self.seen.clear();
        self.scc_lane.clear();
        self.kill_quad_scc.clear();
        self.scc_every.clear();
        self.wave_any.fill(None);
        self.joins.clear();
        self.phi_joins.clear();
        self.phi_join_ids.clear();
        self.first.fill(Bool::FALSE);
        self.when.fill(None);
        self.stripped_conds.fill(None);
        self.active.clear();
    }

    /// Lane masks, branch conditions and forward-edge knowledge, block by
    /// block in reverse postorder; returns EXEC at each instruction reading it.
    fn masks_in_order(&mut self) -> Vec<Vec<Option<Bool>>> {
        let p = self.p;
        let input = |reg| p.inputs.iter().find(|i| i.0 == reg).map(|i| i.1);
        if let Some(lo) = input(Reg::S(EXEC)) {
            let hi = if p.wave64 {
                input(Reg::S(EXEC + 1)).unwrap_or(lo)
            } else {
                lo
            };
            let entry_exec = (lo, hi);
            self.masks.insert(entry_exec, Bool::TRUE);
            self.active.insert(lo);
        }
        let mut execs: Vec<Vec<Option<Bool>>> =
            p.blocks.iter().map(|b| vec![None; b.insts.len()]).collect();
        for n in 0..self.order.len() {
            let b = self.order[n];
            let mut c = if n == 0 { Bool::TRUE } else { Bool::FALSE };
            for k in 0..self.incoming[b].len() {
                let (q, taken) = self.incoming[b][k];
                if self.index[q] < n {
                    let e = self.edge(self.first[q], q, taken);
                    c = self.b.or(c, e);
                }
            }
            self.first[b] = c;
            // EXEC joined at the block's entry holds the lanes that arrive.
            for phi in &p.blocks[b].phis {
                if phi.reg == Reg::S(EXEC) {
                    self.active.insert(phi.value);
                }
            }
            // EXEC where known in this block (read or written so far).
            let mut now = None;
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if inst.read(Reg::S(EXEC)).is_some() {
                    let e = self.exec(inst);
                    execs[b][i] = Some(e);
                    now = Some(e);
                }
                self.step(inst, now);
                if let Some(k) = self.key(|r| inst.write(r), EXEC) {
                    now = self.masks.get(&k).or(self.other.get(&k)).copied();
                }
            }
            if let Exit::Branch { .. } = p.blocks[b].exit
                && let Some(last) = p.blocks[b].insts.last()
            {
                self.when[b] = Some(self.branch(last));
                self.wave_any[b] = self.wave_kind(last);
            }
            // Record stripped `s_cbranch_execz` sentinel predicates separately from CFG edges.
            if matches!(p.blocks[b].exit, Exit::Jump(_))
                && let Some(sentinel) = p.blocks[b].insts.last()
                && sentinel.name() == "s_cbranch_execz"
            {
                self.stripped_conds[b] = Some(self.branch(sentinel));
            }
        }
        execs
    }

    /// `c` narrowed by the branch at the end of `q` towards one successor.
    fn edge(&mut self, c: Bool, q: usize, taken: bool) -> Bool {
        if self.wide_flags.get(q).copied().unwrap_or(false) {
            // the wave's decision: it says nothing about this lane's own bit
            return c;
        }
        match self.when[q] {
            Some(w) if taken => self.b.and(c, w),
            Some(w) => {
                let nw = self.b.not(w);
                self.b.and(c, nw)
            }
            None => c,
        }
    }

    /// Joins whose constant fails on some edge, and joins that need another
    /// pass because a later edge turned out to derive from EXEC or VALU.
    fn check_joins(&mut self, cond: &[Bool]) -> (Vec<Value>, Vec<Value>) {
        let mut wrong = Vec::new();
        let mut new_derived = Vec::new();
        let mut seen_derived = HashSet::new();
        let mut j = 0;
        let mut p = 0;
        // Checking an argument can resolve another join; it is checked too.
        while j < self.joins.len() || p < self.phi_joins.len() {
            while j < self.joins.len() {
                let (block, id, value, was_derived) = (
                    self.joins[j].block,
                    self.joins[j].id,
                    self.joins[j].value,
                    self.joins[j].derived,
                );
                let mut failed = false;
                for (n, a) in self.joins[j].args.clone().into_iter().enumerate() {
                    let (q, taken) = self.incoming[block][n];
                    let e = self.edge(cond[q], q, taken);
                    let (mut m, d) = self.mask(a);
                    if !was_derived
                        && d
                        && !self.derived_phis.contains(&id)
                        && seen_derived.insert(id)
                    {
                        new_derived.push(id);
                    }
                    if !value {
                        m = self.b.not(m);
                    }
                    if !failed && !self.b.implies(e, m) {
                        wrong.push(id);
                        failed = true;
                    }
                }
                j += 1;
            }
            while p < self.phi_joins.len() {
                let (id, was_derived) = (self.phi_joins[p].id, self.phi_joins[p].derived);
                for a in self.phi_joins[p].args.clone() {
                    let (_, d) = self.mask(a);
                    if !was_derived
                        && d
                        && !self.derived_phis.contains(&id)
                        && seen_derived.insert(id)
                    {
                        new_derived.push(id);
                    }
                }
                p += 1;
            }
        }
        (wrong, new_derived)
    }

    fn finish(
        mut self,
        execs: &[Vec<Option<Bool>>],
        cond: &[Bool],
    ) -> Result<Structured, ShaderError> {
        let phi_joins = std::mem::take(&mut self.phi_joins);
        let mut phi_masks = HashMap::with_capacity(phi_joins.len());
        let stripped_sites = crate::ir::left(self.p);
        let track_stripped = !stripped_sites.is_empty();
        let mut joined_phis: Vec<(Value, usize, Vec<Bool>)> = Vec::new();
        for pj in phi_joins {
            let mut edge_masks = Vec::new();
            let incoming: Vec<Bool> = pj
                .args
                .into_iter()
                .enumerate()
                .map(|(n, a)| {
                    let (q, taken) = self.incoming[pj.block][n];
                    let e = self.edge(cond[q], q, taken);
                    let m = self.mask(a).0;
                    if track_stripped {
                        edge_masks.push(self.b.and(m, e));
                    }
                    self.b.given(m, e)
                })
                .collect();
            if track_stripped {
                joined_phis.push((pj.id, pj.block, edge_masks));
            }
            phi_masks.insert(pj.id, incoming);
        }
        let blocks = &self.p.blocks;
        let b = &mut self.b;
        let mut guard_memo: Map<(Bool, Bool), Option<Bool>> = Map::default();
        let guards = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| {
                let reach_b = cond[n];
                block
                    .insts
                    .iter()
                    .zip(&execs[n])
                    .map(|(inst, exec)| match (exec, &inst.fields) {
                        (None, _)
                        | (_, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }) => {
                            None
                        }
                        (&Some(exec_b), _) => {
                            if let Some(&cached) = guard_memo.get(&(exec_b, reach_b)) {
                                cached
                            } else {
                                let simplified = if b.implies(reach_b, exec_b) {
                                    None
                                } else {
                                    Some(b.given(exec_b, reach_b))
                                };
                                guard_memo.insert((exec_b, reach_b), simplified);
                                simplified
                            }
                        }
                    })
                    .collect()
            })
            .collect();
        let mut branch_memo: Map<(Bool, Bool), Bool> = Map::default();
        let exits = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| match block.exit {
                Exit::Jump(t) => LaneExit::Jump(t),
                Exit::End => LaneExit::End,
                Exit::Indirect => LaneExit::Indirect,
                Exit::Branch { taken, not_taken } => {
                    let raw_when = self.when[n].unwrap_or(Bool::FALSE);
                    let reach_b = cond[n];
                    let when = if let Some(&cached) = branch_memo.get(&(raw_when, reach_b)) {
                        cached
                    } else {
                        let simplified = b.given(raw_when, reach_b);
                        branch_memo.insert((raw_when, reach_b), simplified);
                        simplified
                    };
                    LaneExit::Branch {
                        when,
                        taken,
                        not_taken,
                    }
                }
            })
            .collect();
        if self.b.overflow {
            return Err(TOO_LARGE);
        }
        // Exports go by low dword. A low dword read with two high dwords
        // (one rewritten alone) names no one mask: it is left out, so
        // lowering refuses what reads it instead of taking the other
        // pair's lanes 32-63. Not where the low dword holds a number: see
        // the shortcut in `mask`.
        let (mut high, mut split) = (Map::default(), HashSet::new());
        let keys = self.masks.keys().chain(self.other.keys());
        for &(lo, hi) in keys.chain(&self.seen) {
            if *high.entry(lo).or_insert(hi) != hi {
                split.insert(lo);
            }
        }
        self.masks.retain(|k, _| !split.contains(&k.0));
        self.active.retain(|lo| !split.contains(lo));
        let (stripped_left, revived_sites, leaking_sites) =
            self.analyze_stripped_sites(execs, cond, &stripped_sites, &joined_phis);
        if track_stripped && self.b.overflowed() {
            return Err(TOO_LARGE);
        }
        Ok(Structured {
            masks: self.masks.iter().map(|(&(lo, _), &m)| (lo, m)).collect(),
            highs: self
                .masks
                .keys()
                .filter(|(lo, hi)| lo != hi)
                .map(|&(lo, hi)| (hi, lo))
                .collect(),
            paired_masks: if self.p.wave64 {
                self.masks
            } else {
                Map::default()
            },
            active: self.active,
            wide: self.wide,
            wave_any: self.wave_any,
            scc_some: self
                .scc_lane
                .iter()
                .filter(|(scc, _)| !self.scc_every.contains(scc))
                .map(|(&scc, &m)| (scc, m))
                .collect(),
            phi_masks,
            left: stripped_left,
            revived: revived_sites,
            leaks: leaking_sites,
            bools: self.b,
            exits,
            guards,
            reach: cond.to_vec(),
        })
    }

    /// Computes per-site `left` predicates, `revived` instruction sites, and `leaks`
    /// for stripped `s_cbranch_execz` regions using a greatest-fixpoint join invariant.
    fn analyze_stripped_sites(
        &mut self,
        execs: &[Vec<Option<Bool>>],
        cond: &[Bool],
        sites: &[crate::ir::Left],
        joined_phis: &[(Value, usize, Vec<Bool>)],
    ) -> (
        HashMap<usize, Bool>,
        HashSet<(usize, usize)>,
        HashSet<usize>,
    ) {
        let blocks = &self.p.blocks;
        let wave64 = self.p.wave64;
        let mut left_map = HashMap::new();
        let mut revived_set = HashSet::new();
        let mut leak_set = HashSet::new();

        for stripped in sites {
            let Some(gone_cond) = self.stripped_conds[stripped.block] else {
                continue;
            };
            let active_at_branch = self.b.not(gone_cond);

            // Greatest fixpoint: find the largest subset of in-region phi joins whose
            // incoming edge masks never reintroduce lanes inactive at `stripped.block`.
            let mut bounded_joins: Vec<usize> = (0..joined_phis.len())
                .filter(|&idx| stripped.region[joined_phis[idx].1])
                .collect();
            let invariant = loop {
                let mut inv = Bool::TRUE;
                for &idx in &bounded_joins {
                    let (phi_val, phi_blk, _) = &joined_phis[idx];
                    let birth_rpo = self.index[*phi_blk];
                    let phi_var = self.b.atom(Atom::Phi(*phi_val), birth_rpo);
                    let not_phi = self.b.not(phi_var);
                    let subset_clause = self.b.or(not_phi, active_at_branch);
                    inv = self.b.and(inv, subset_clause);
                }
                let prev_len = bounded_joins.len();
                bounded_joins.retain(|&idx| {
                    joined_phis[idx].2.iter().all(|&edge_mask| {
                        let narrowed = self.b.and(edge_mask, inv);
                        self.b.implies(narrowed, active_at_branch)
                    })
                });
                if bounded_joins.len() == prev_len {
                    break inv;
                }
            };

            for blk_idx in 0..blocks.len() {
                if !stripped.region[blk_idx] {
                    continue;
                }
                for (inst_idx, exec_opt) in execs[blk_idx].iter().enumerate() {
                    let Some(exec_b) = *exec_opt else {
                        continue;
                    };
                    let reachable_exec = self.b.and(exec_b, cond[blk_idx]);
                    let constrained = self.b.and(reachable_exec, invariant);
                    if !self.b.implies(constrained, active_at_branch) {
                        revived_set.insert((blk_idx, inst_idx));
                    }
                }
            }

            // Inspect EXEC masks escaping the region into outside phis or outside reads.
            let mut outgoing_execs: Vec<(Key, Bool)> = Vec::new();
            for (dst_blk, blk) in blocks.iter().enumerate() {
                if stripped.region[dst_blk] {
                    continue;
                }
                for edge_idx in 0..self.incoming[dst_blk].len() {
                    let (src_blk, taken) = self.incoming[dst_blk][edge_idx];
                    if !stripped.region[src_blk] {
                        continue;
                    }
                    let find_phi = |reg: Reg| {
                        blk.phis
                            .iter()
                            .find(|phi| phi.reg == reg)
                            .map(|phi| phi.args[edge_idx])
                    };
                    let Some(lo_val) = find_phi(Reg::S(EXEC)) else {
                        continue;
                    };
                    let hi_val = if wave64 {
                        find_phi(Reg::S(EXEC + 1)).unwrap_or(lo_val)
                    } else {
                        lo_val
                    };
                    let edge_cond = self.edge(cond[src_blk], src_blk, taken);
                    outgoing_execs.push(((lo_val, hi_val), edge_cond));
                }
                for ins in &blk.insts {
                    let Some(exec_key) = self.key(|reg| ins.read(reg), EXEC) else {
                        continue;
                    };
                    let def_blk = self
                        .defs
                        .get(&exec_key.0)
                        .or_else(|| self.phis.get(&exec_key.0))
                        .map(|loc| loc.0);
                    if def_blk.is_some_and(|blk_id| stripped.region[blk_id]) {
                        outgoing_execs.push((exec_key, Bool::TRUE));
                    }
                }
            }

            for (exec_key, edge_cond) in outgoing_execs {
                let Some(&mask_b) = self
                    .masks
                    .get(&exec_key)
                    .or_else(|| self.other.get(&exec_key))
                else {
                    continue;
                };
                let on_edge = self.b.and(mask_b, edge_cond);
                let constrained = self.b.and(on_edge, invariant);
                if !self.b.implies(constrained, active_at_branch) {
                    leak_set.insert(stripped.block);
                }
            }

            let simplified_gone = self.b.given(gone_cond, cond[stripped.block]);
            left_map.insert(stripped.block, simplified_gone);
        }

        (left_map, revived_set, leak_set)
    }

    fn key(&self, value: impl Fn(Reg) -> Option<Value>, code: u8) -> Option<Key> {
        let lo = value(Reg::S(code))?;
        let hi = if self.p.wave64 {
            value(Reg::S(code + 1))?
        } else {
            lo
        };
        Some((lo, hi))
    }

    fn born(&self, v: Value) -> usize {
        match (self.defs.get(&v), self.phis.get(&v)) {
            (Some(&(b, _)), _) | (_, Some(&(b, _))) => self.index[b],
            _ => 0,
        }
    }

    fn exec(&mut self, inst: &Inst) -> Bool {
        if let Some(exec_key) = self.key(|r| inst.read(r), EXEC) {
            self.mask(exec_key).0
        } else {
            Bool::TRUE
        }
    }

    /// The mask a value pair holds, and whether it derives from EXEC or a
    /// VALU result.
    fn mask(&mut self, k: Key) -> (Bool, bool) {
        if let Some(&m) = self.masks.get(&k) {
            return (m, true);
        }
        if let Some(&m) = self.other.get(&k) {
            return (m, false);
        }
        let p = self.p;
        let (m, derived) = match self.join(k) {
            Some(join) => join,
            None => {
                let (lo, hi) = (self.defs.get(&k.0).copied(), self.defs.get(&k.1).copied());
                let def = |d: Option<(usize, usize)>| d.map(|(b, i)| &p.blocks[b].insts[i]);
                let m = match (lo, hi) {
                    (Some(at), Some(hi)) if at == hi => def(lo)
                        .and_then(|i| self.sop(i))
                        .and_then(|r| r.dst)
                        .map(|d| d.1),
                    _ => None,
                };
                // What an EXEC write the pass does not follow leaves there.
                let exec_write = |d: Option<(usize, usize)>, v: Value| {
                    def(d).is_some_and(|i| {
                        i.write(Reg::S(EXEC)) == Some(v) || i.write(Reg::S(EXEC + 1)) == Some(v)
                    })
                };
                let derived = exec_write(lo, k.0) || exec_write(hi, k.1);
                // Track both register-pair dwords as read so upper lanes read `k.1`
                // even when the halves were moved independently.
                let m = m.unwrap_or_else(|| {
                    let birth_rpo = self.born(k.0).max(self.born(k.1));
                    self.b.atom(Atom::Opaque(k.0, k.1), birth_rpo)
                });
                (m, derived)
            }
        };
        let cache = if derived {
            &mut self.masks
        } else {
            &mut self.other
        };
        cache.insert(k, m);
        (m, derived)
    }

    /// A mask joined by phis at a block entry, and whether a mask coming in
    /// on a forward edge derives from EXEC or a VALU result. Where every
    /// lane arriving so far has the incoming mask set (or clear), the join
    /// is that constant, for a lane can only read it after arriving.
    fn join(&mut self, k: Key) -> Option<(Bool, bool)> {
        let p = self.p;
        let (lo, hi) = (self.phis.get(&k.0).copied(), self.phis.get(&k.1).copied());
        let block = match (lo, hi) {
            (Some((a, _)), Some((b, _))) if a != b => return None,
            (Some((b, _)), _) | (_, Some((b, _))) => b,
            _ => return None,
        };
        let target = &p.blocks[block];
        let arg = |phi: Option<(usize, usize)>, own: Value, n: usize| {
            phi.map_or(own, |(_, i)| target.phis[i].args[n])
        };
        let args: Vec<Key> = (0..target.preds.len())
            .map(|n| (arg(lo, k.0, n), arg(hi, k.1, n)))
            .collect();
        let id = lo.map_or(k.1, |_| k.0);
        let mut derived = self.derived_phis.contains(&id);
        // (edge condition, mask) per forward edge; back edges come later.
        let mut forward = Vec::new();
        for (n, &a) in args.iter().enumerate() {
            let (q, taken) = self.incoming[block][n];
            if self.index[q] < self.index[block] {
                let (m, d) = self.mask(a);
                derived |= d;
                let e = self.edge(self.first[q], q, taken);
                forward.push((e, m));
            } else {
                self.seen.push(a);
            }
        }
        if forward.len() == args.len()
            && let Some(&(_, m)) = forward.first()
            && forward.iter().all(|f| f.1 == m)
        {
            return Some((m, derived));
        }
        if !self.unresolved.contains(&id) {
            for value in [true, false] {
                let b = &mut self.b;
                let holds = forward.iter().all(|&(e, m)| {
                    let m = if value { m } else { b.not(m) };
                    b.implies(e, m)
                });
                if holds {
                    self.joins.push(Join {
                        block,
                        id,
                        value,
                        derived,
                        args,
                    });
                    let m = if value { Bool::TRUE } else { Bool::FALSE };
                    return Some((m, derived));
                }
            }
        }
        if self.phi_join_ids.insert(id) {
            self.phi_joins.push(PhiJoin {
                block,
                id,
                derived,
                args,
            });
        }
        let born = self.index[block];
        Some((self.b.atom(Atom::Phi(id), born), derived))
    }

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Option<(Bool, bool)> {
        let wave64 = self.p.wave64;
        let constant = |b: &mut Bools, v: u64| {
            let v = if wave64 { v } else { v & 0xFFFF_FFFF };
            match v {
                0 => Bool::FALSE,
                _ if v == u64::MAX >> (32 * u8::from(!wave64)) => Bool::TRUE,
                _ => b.atom(Atom::Constant(v), 0),
            }
        };
        Some(match *op {
            Operand::Scalar { code, .. } if code != NULL => {
                let k = self.key(|r| inst.read(r), code)?;
                self.mask(k)
            }
            Operand::Const(c @ 128..=208) => {
                let v = if c <= 192 {
                    i64::from(c) - 128
                } else {
                    192 - i64::from(c)
                };
                (constant(&mut self.b, v as u64), false)
            }
            Operand::Literal(x) => (constant(&mut self.b, u64::from(x)), false),
            _ => return None,
        })
    }

    /// Lane-mask meaning of a lane-width scalar operation.
    fn sop(&mut self, inst: &Inst) -> Option<SopMasks> {
        let Fields::Sop { dst, src, .. } = &inst.fields else {
            return None;
        };
        let width = if self.p.wave64 { "_b64" } else { "_b32" };
        let op = inst.name().strip_prefix("s_")?.strip_suffix(width)?;
        let dst = match dst {
            Some(Operand::Scalar { code, .. }) if *code != NULL => {
                self.key(|r| inst.write(r), *code)
            }
            _ => None,
        };
        let exec_out = self.key(|r| inst.write(r), EXEC);
        let (save, f) = match (op.strip_suffix("_saveexec"), op.strip_suffix("_wrexec")) {
            (Some(f), _) => (Some(true), f),
            (_, Some(f)) => (Some(false), f),
            _ => (None, op),
        };
        let mut derived = exec_out.is_some() || save.is_some();
        let mut arg = |n: usize, l: &mut Self| {
            let (m, d) = l.operand(inst, src.get(n)?)?;
            derived |= d;
            Some(m)
        };
        if let Some(saveexec) = save {
            let s = arg(0, self)?;
            let exec = self.exec(inst);
            let new = self.combine(f, s, exec)?;
            let saved = if saveexec { exec } else { new };
            return Some(SopMasks {
                dst: dst.map(|d| (d, saved)),
                exec: exec_out.map(|e| (e, new)),
                derived,
                scc: Some(new),
            });
        }
        let (result, scc) = match op {
            "mov" => (arg(0, self)?, None),
            "not" => {
                let a = arg(0, self)?;
                let r = self.b.not(a);
                (r, Some(r))
            }
            "wqm" => {
                let a = arg(0, self)?;
                let lo = dst.or(exec_out)?.0;
                let born = self.born(lo);
                let q = self.b.atom(Atom::Quad(lo), born);
                let r = self.b.or(a, q);
                (r, Some(r))
            }
            "cselect" => {
                let (a, c) = (arg(0, self)?, arg(1, self)?);
                let scc = inst.read(Reg::Scc)?;
                if self.clear_after_loop(scc) {
                    (c, None)
                } else {
                    let born = self.born(scc);
                    let u = self.b.atom(Atom::Uniform(scc), born);
                    (self.b.ite(u, a, c), None)
                }
            }
            _ => {
                let (a, c) = (arg(0, self)?, arg(1, self)?);
                let r = self.combine(op, a, c)?;
                (r, Some(r))
            }
        };
        Some(SopMasks {
            dst: dst.map(|d| (d, result)),
            exec: exec_out.map(|e| (e, result)),
            derived,
            scc,
        })
    }

    /// Whether SCC value `scc` is clear wherever it is read: the instruction before an
    /// `s_cbranch_execnz` that closes a loop wrote it as "the EXEC it leaves is not
    /// empty" (`s_andn2_wrexec`, say), and the wave leaves `do { .. } while (EXEC)`
    /// with EXEC empty. A read inside the loop or behind another way out of it sees a
    /// join of this value, not the value itself.
    fn clear_after_loop(&self, scc: Value) -> bool {
        let Some(&(b, i)) = self.defs.get(&scc) else {
            return false;
        };
        let block = &self.p.blocks[b];
        let (Some(writer), Some(last)) = (block.insts.get(i), block.insts.last()) else {
            return false;
        };
        let exec = writer.write(Reg::S(EXEC));
        let back = match block.exit {
            Exit::Branch { taken, .. } => self.index[taken] <= self.index[b],
            _ => false,
        };
        back && i + 2 == block.insts.len()
            && exec.is_some()
            && last.name() == "s_cbranch_execnz"
            && last.read(Reg::S(EXEC)) == exec
            && (!self.p.wave64 || last.read(Reg::S(EXEC + 1)) == writer.write(Reg::S(EXEC + 1)))
    }

    fn combine(&mut self, f: &str, a: Bool, c: Bool) -> Option<Bool> {
        let b = &mut self.b;
        Some(match f {
            "and" => b.and(a, c),
            "or" => b.or(a, c),
            "xor" => b.xor(a, c),
            "andn2" => {
                let nc = b.not(c);
                b.and(a, nc)
            }
            "orn2" => {
                let nc = b.not(c);
                b.or(a, nc)
            }
            "andn1" => {
                let na = b.not(a);
                b.and(na, c)
            }
            "orn1" => {
                let na = b.not(a);
                b.or(na, c)
            }
            "nand" => {
                let r = b.and(a, c);
                b.not(r)
            }
            "nor" => {
                let r = b.or(a, c);
                b.not(r)
            }
            "xnor" => {
                let r = b.xor(a, c);
                b.not(r)
            }
            _ => return None,
        })
    }

    /// Records the masks `inst` defines; `exec` is EXEC there, if known.
    fn step(&mut self, inst: &Inst, exec: Option<Bool>) {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { src, .. } => {
                let mut takes_mask = false;
                for s in src {
                    if let Operand::Scalar { code, .. } = *s
                        && code != NULL
                        && let Some(k) = self.key(|r| inst.read(r), code)
                    {
                        let phi = self.phis.contains_key(&k.0) || self.phis.contains_key(&k.1);
                        takes_mask |= self.masks.contains_key(&k) || phi && self.mask(k).1;
                    }
                }
                let touches_exec =
                    inst.write(Reg::S(EXEC)).is_some() || inst.read(Reg::S(EXEC)).is_some();
                if (takes_mask || touches_exec)
                    && let Some(r) = self.sop(inst).filter(|r| r.derived)
                {
                    for (k, m) in r.dst.into_iter().chain(r.exec) {
                        self.masks.insert(k, m);
                        // EXEC itself holds the lanes that run here.
                        if r.exec.is_some_and(|e| e.0 == k)
                            || exec.is_some_and(|e| self.b.implies(m, e))
                        {
                            self.active.insert(k.0);
                        }
                    }
                    if let (Some(scc), Some(m)) = (inst.write(Reg::Scc), r.scc) {
                        self.scc_lane.insert(scc, m);
                        // Pixel kill mask fed into `s_wqm`: record quad-liveness predicate for SCC.
                        if r.exec.is_none()
                            && let Some((dst_key, dst_val)) = r.dst
                            && dst_val == m
                            && self.wqm_live_masks.contains(&dst_key.0)
                        {
                            let birth_rpo = self.born(dst_key.0);
                            let quad_atom = self.b.atom(Atom::QuadLive(dst_key.0), birth_rpo);
                            self.kill_quad_scc.insert(scc, quad_atom);
                        }
                    }
                }
                // `s_cmp_eq/lg` of a mask: "no lane differs" per lane.
                let width = if self.p.wave64 { "64" } else { "32" };
                if takes_mask
                    && let (Some(rest), Some(scc)) =
                        (name.strip_prefix("s_cmp_"), inst.write(Reg::Scc))
                    && rest
                        .strip_suffix(width)
                        .is_some_and(|r| r == "eq_u" || r == "lg_u")
                    && let [a, c] = &src[..]
                    && let (Some((a, _)), Some((c, _))) =
                        (self.operand(inst, a), self.operand(inst, c))
                {
                    let ne = self.b.xor(a, c);
                    let m = if rest.starts_with("eq") {
                        self.b.not(ne)
                    } else {
                        ne
                    };
                    self.scc_lane.insert(scc, m);
                    if rest.starts_with("eq") {
                        self.scc_every.insert(scc);
                    }
                }
                // `s_bcnt1` of a mask every running lane sees alike (EXEC under a scalar
                // condition, or EXEC itself): its SCC, "some lane is set", is each lane's own
                // bit. A branch on it then reads no ballot.
                if takes_mask
                    && name.starts_with("s_bcnt1_i32_b")
                    && let Some(scc) = inst.write(Reg::Scc)
                    && let [a] = &src[..]
                    && let Some((m, true)) = self.operand(inst, a)
                {
                    let e = exec.unwrap_or(Bool::TRUE);
                    let own = self.b.given(m, e);
                    if self.b.implies(m, e)
                        && self
                            .b
                            .support(own)
                            .iter()
                            .all(|a| matches!(a, Atom::Uniform(_)))
                    {
                        self.scc_lane.insert(scc, own);
                    }
                }
            }
            Fields::Valu(v) => {
                let exec = self.exec(inst);
                let lane = |l: &mut Self, k: Key| {
                    let born = l.born(k.0);
                    let a = l.b.atom(Atom::Lane(k.0), born);
                    let m = l.b.and(exec, a);
                    l.masks.insert(k, m);
                    l.active.insert(k.0);
                };
                // A select reads a mask nothing else may: a join of compare
                // results is resolved here, as for EXEC. A carry-in is only
                // recorded for `finish`: resolving its join would turn a
                // refusal into a per-lane phi, wrong after a divergent branch.
                if (name == "v_cndmask_b32" || name.contains("_co_ci_"))
                    && let Some(&Operand::Scalar { code, .. }) = v.src.get(2)
                    && code != NULL
                    && let Some(k) = self.key(|r| inst.read(r), code)
                {
                    if name == "v_cndmask_b32" {
                        self.mask(k);
                    } else {
                        self.seen.push(k);
                    }
                }
                if matches!(name, "v_div_fmas_f32" | "v_div_fmas_f64")
                    && let Some(k) = self.key(|r| inst.read(r), VCC)
                {
                    self.mask(k);
                }
                if name.starts_with("v_cmpx") {
                    if let Some(k) = self.key(|r| inst.write(r), EXEC) {
                        lane(self, k);
                    }
                } else {
                    let compare = v.dst.filter(|_| name.starts_with("v_cmp"));
                    for op in compare.iter().chain(&v.carry) {
                        if let Operand::Scalar { code, .. } = *op
                            && let Some(k) = self.key(|r| inst.write(r), code)
                        {
                            lane(self, k);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// The per-lane condition under which a block's closing branch is taken.
    /// How the console decides the branch `inst` on a lane mask, in terms of the lanes' own
    /// `when` ([`Self::branch`]): taken when some lane's holds (`true`) or when every lane's
    /// does (`false`). `execnz`/`vccnz` ask for some set bit, `execz`/`vccz` for none; SCC
    /// of a mask operation is "some lane's bit is set", SCC of `s_cmp_eq` of two masks is
    /// "every lane's is" ([`Self::scc_every`]), and `scc0` branches on the opposite. None
    /// for a branch on a scalar condition.
    fn wave_kind(&self, inst: &Inst) -> Option<bool> {
        match inst.name() {
            "s_cbranch_execnz" | "s_cbranch_vccnz" => Some(true),
            "s_cbranch_execz" | "s_cbranch_vccz" => Some(false),
            n @ ("s_cbranch_scc0" | "s_cbranch_scc1") => {
                let scc = inst.read(Reg::Scc)?;
                self.scc_lane.get(&scc)?;
                // set: SCC is 1 when some lane's bit is set (every lane's, for a compare)
                let every = self.scc_every.contains(&scc);
                Some((n == "s_cbranch_scc1") != every)
            }
            _ => None,
        }
    }

    fn branch(&mut self, inst: &Inst) -> Bool {
        let exec = self.exec(inst);
        match inst.name() {
            "s_cbranch_execz" => self.b.not(exec),
            "s_cbranch_execnz" => exec,
            n @ ("s_cbranch_vccz" | "s_cbranch_vccnz") => {
                let vcc = match self.key(|r| inst.read(r), VCC) {
                    Some(k) => self.mask(k).0,
                    None => Bool::FALSE,
                };
                let any = self.b.and(vcc, exec);
                if n.ends_with("nz") {
                    any
                } else {
                    self.b.not(any)
                }
            }
            n => {
                let Some(scc) = inst.read(Reg::Scc) else {
                    return Bool::FALSE;
                };
                let lane_cond = self
                    .kill_quad_scc
                    .get(&scc)
                    .or_else(|| self.scc_lane.get(&scc))
                    .copied();
                let set = match lane_cond {
                    Some(m) => m,
                    None => {
                        let born = self.born(scc);
                        self.b.atom(Atom::Uniform(scc), born)
                    }
                };
                if n == "s_cbranch_scc1" {
                    set
                } else {
                    self.b.not(set)
                }
            }
        }
    }

    /// What a lane knows on entering each block, to a fixpoint. A loop
    /// header forgets what the back edge says about atoms the loop redefines.
    fn paths(&mut self) -> Result<Vec<Bool>, ShaderError> {
        let block_count = self.p.blocks.len();
        let mut cond = vec![Bool::FALSE; block_count];
        let mut dirty = vec![true; block_count];
        if let Some(&entry) = self.order.first() {
            cond[entry] = Bool::TRUE;
            dirty[entry] = false;
        }
        let mut back_edge_cache: Map<(Bool, usize), Bool> = Map::default();
        let mut quant_scratch: Map<Bool, Bool> = Map::default();
        for _ in 0..MAX_ROUNDS {
            let mut changed = false;
            for rpo_pos in 1..self.order.len() {
                let blk = self.order[rpo_pos];
                if !dirty[blk] {
                    continue;
                }
                dirty[blk] = false;
                let mut combined = Bool::FALSE;
                for edge_idx in 0..self.incoming[blk].len() {
                    let (pred_blk, taken) = self.incoming[blk][edge_idx];
                    let mut edge_pred = self.edge(cond[pred_blk], pred_blk, taken);
                    if rpo_pos <= self.index[pred_blk] {
                        edge_pred = if let Some(&hit) = back_edge_cache.get(&(edge_pred, rpo_pos)) {
                            hit
                        } else {
                            quant_scratch.clear();
                            let forgotten = self.b.forget(edge_pred, rpo_pos, &mut quant_scratch);
                            back_edge_cache.insert((edge_pred, rpo_pos), forgotten);
                            forgotten
                        };
                    }
                    combined = self.b.or(combined, edge_pred);
                }
                if combined != cond[blk] {
                    cond[blk] = combined;
                    changed = true;
                    for succ in self.p.blocks[blk].exit.successors() {
                        dirty[succ] = true;
                    }
                }
            }
            if self.b.overflow {
                return Err(TOO_LARGE);
            }
            if !changed {
                return Ok(cond);
            }
        }
        Err(ShaderError::Isa {
            offset: 0,
            reason: "lane conditions do not settle",
        })
    }
}

const TOO_LARGE: ShaderError = ShaderError::Isa {
    offset: 0,
    reason: "lane conditions too large",
};

/// `ir::build` splits irreducible loops; checked again because everything
/// here assumes a reducible graph.
fn check_reducible(p: &Program, order: &[usize], index: &[usize]) -> Result<(), ShaderError> {
    match crate::ir::irreducible_edge(&p.blocks, order, index) {
        Some((from, _)) => Err(ShaderError::Unsupported {
            offset: p.blocks[from].offset,
            what: "irreducible control flow",
        }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic SplitMix64 generator for reproducible BDD fuzz testing.
    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
    }

    /// Textbook unbounded-HashMap BDD oracle used to verify canonical node numbering.
    struct OracleBdd {
        triples: Vec<(u32, u32, u32)>,
        intern: HashMap<(u32, u32, u32), u32>,
        apply_cache: HashMap<(u32, u32, u32), u32>,
    }

    impl OracleBdd {
        fn new() -> Self {
            Self {
                triples: vec![(TERMINAL, 0, 0), (TERMINAL, 1, 1)],
                intern: HashMap::new(),
                apply_cache: HashMap::new(),
            }
        }

        fn make_node(&mut self, var: u32, lo: u32, hi: u32) -> u32 {
            if lo == hi {
                return lo;
            }
            if let Some(&id) = self.intern.get(&(var, lo, hi)) {
                return id;
            }
            let next_id = self.triples.len() as u32;
            self.triples.push((var, lo, hi));
            self.intern.insert((var, lo, hi), next_id);
            next_id
        }

        fn cofactor(&self, id: u32, var: u32) -> (u32, u32) {
            let (node_var, lo, hi) = self.triples[id as usize];
            if node_var == var { (lo, hi) } else { (id, id) }
        }

        fn eval_ite(&mut self, cond: u32, then_b: u32, else_b: u32) -> u32 {
            if cond == 1 || then_b == else_b {
                return then_b;
            }
            if cond == 0 {
                return else_b;
            }
            if then_b == 1 && else_b == 0 {
                return cond;
            }
            if let Some(&res_id) = self.apply_cache.get(&(cond, then_b, else_b)) {
                return res_id;
            }
            let min_var = self.triples[cond as usize]
                .0
                .min(self.triples[then_b as usize].0)
                .min(self.triples[else_b as usize].0);
            let (c0, c1) = self.cofactor(cond, min_var);
            let (t0, t1) = self.cofactor(then_b, min_var);
            let (e0, e1) = self.cofactor(else_b, min_var);
            let lo_res = self.eval_ite(c0, t0, e0);
            let hi_res = self.eval_ite(c1, t1, e1);
            let out = self.make_node(min_var, lo_res, hi_res);
            self.apply_cache.insert((cond, then_b, else_b), out);
            out
        }
    }

    fn verify_against_oracle(
        tbl: &mut Bools,
        seed: u64,
        var_count: u32,
        ops: usize,
        flush_period: usize,
    ) {
        let mut rng = SplitMix64(seed);
        let mut oracle = OracleBdd::new();
        let mut frontier: Vec<Bool> = vec![Bool::FALSE, Bool::TRUE];
        for idx in 0..var_count {
            let var_node = tbl.atom(Atom::Lane(Value(idx)), idx as usize);
            assert_eq!(var_node.0, oracle.make_node(idx, 0, 1));
            frontier.push(var_node);
        }
        for iter_idx in 1..=ops {
            let f = frontier[(rng.next_u64() as usize) % frontier.len()];
            let g = frontier[(rng.next_u64() as usize) % frontier.len()];
            let h = frontier[(rng.next_u64() as usize) % frontier.len()];
            let (actual, expected) = match rng.next_u64() & 3 {
                0 => (tbl.and(f, g), oracle.eval_ite(f.0, g.0, 0)),
                1 => (tbl.or(f, g), oracle.eval_ite(f.0, 1, g.0)),
                2 => {
                    let inv_g = oracle.eval_ite(g.0, 0, 1);
                    (tbl.xor(f, g), oracle.eval_ite(f.0, inv_g, g.0))
                }
                _ => (tbl.ite(f, g, h), oracle.eval_ite(f.0, g.0, h.0)),
            };
            assert_eq!(actual.0, expected, "BDD mismatch on op {iter_idx}");
            frontier.push(actual);
            if iter_idx.is_multiple_of(flush_period) {
                tbl.ite_cache.reset();
            }
            if oracle.triples.len() > MAX_NODES / 8 {
                break;
            }
        }
        let actual_triples: Vec<(u32, u32, u32)> = tbl
            .nodes
            .iter()
            .map(|&(var, lo, hi)| (var, lo.0, hi.0))
            .collect();
        assert_eq!(actual_triples, oracle.triples);
        assert!(!tbl.overflowed());
    }

    fn verify_unique_table_invariants(tbl: &mut Bools) {
        let total_nodes = tbl.nodes.len();
        for idx in 2..total_nodes {
            let (var, lo, hi) = tbl.nodes[idx];
            assert_eq!(tbl.mk(var, lo, hi), Bool(idx as u32));
        }
        assert_eq!(tbl.nodes.len(), total_nodes, "duplicate node allocated");
        let mut seen = vec![false; total_nodes];
        for &bucket in tbl.unique_tbl.buckets.iter().filter(|&&b| b != 0) {
            let id = (bucket & NODE_ID_MASK) as usize;
            let (var, lo, hi) = tbl.nodes[id];
            let expected_bucket = pack_tagged_node(splitmix_triple(var, lo, hi), Bool(id as u32));
            assert_eq!(bucket, expected_bucket, "tag mismatch for node {id}");
            assert!(
                !std::mem::replace(&mut seen[id], true),
                "duplicate bucket for node {id}"
            );
        }
        assert!(
            !seen[0] && !seen[1],
            "terminal nodes must not reside in unique table"
        );
        assert!(
            seen[2..].iter().all(|&present| present),
            "missing non-terminal node"
        );
        let live_entries = total_nodes - 2;
        assert!(
            live_entries * 2 <= tbl.unique_tbl.capacity(),
            "load factor exceeded 50%: {live_entries} / {}",
            tbl.unique_tbl.capacity(),
        );
    }

    #[test]
    fn growing_tables_agree_with_the_map_oracle() {
        let mut tbl = Bools::new();
        verify_against_oracle(&mut tbl, 0x9E37_79B9_7F4A_7C15, 12, 20_000, usize::MAX);
        assert!(
            tbl.nodes.len() > 16 * UNIQUE_INIT_CAP,
            "got {} nodes",
            tbl.nodes.len()
        );
        assert!(tbl.ite_cache.entries.len() > ITE_CACHE_INIT);
        verify_unique_table_invariants(&mut tbl);
    }

    #[test]
    fn a_tiny_memo_still_agrees_with_the_oracle() {
        let mut tbl = Bools::new();
        verify_against_oracle(&mut tbl, 0xD1B5_4A32_D192_ED03, 10, 5_000, 7);
        verify_unique_table_invariants(&mut tbl);
    }

    #[test]
    fn a_reset_table_rebuilds_like_a_fresh_one() {
        let mut tbl = Bools::new();
        verify_against_oracle(&mut tbl, 0xA076_1D64_78BD_642F, 12, 10_000, usize::MAX);
        tbl.reset_in_place();
        assert_eq!(tbl.nodes.len(), 2);
        assert!(tbl.unique_tbl.buckets.iter().all(|&bucket| bucket == 0));
        assert!(
            tbl.ite_cache
                .entries
                .iter()
                .all(|entry| entry.f == ITE_EMPTY_KEY)
        );
        verify_against_oracle(&mut tbl, 0xE703_7ED1_A0B4_28DB, 9, 4_000, usize::MAX);
        verify_unique_table_invariants(&mut tbl);
        let mut baseline = Bools::new();
        verify_against_oracle(&mut baseline, 0xE703_7ED1_A0B4_28DB, 9, 4_000, usize::MAX);
        assert_eq!(tbl.nodes, baseline.nodes);
    }

    #[test]
    fn copied_nodes_keep_their_numbers() {
        let mut tbl = Bools::new();
        verify_against_oracle(&mut tbl, 0x8EBC_6AF0_9C88_C6E3, 8, 3_000, usize::MAX);
        let mut copy = tbl.clone_nodes_only();
        verify_unique_table_invariants(&mut copy);
        let last_id = tbl.nodes.len() as u32;
        let (lhs, rhs) = (Bool(last_id - 1), Bool(last_id - 2));
        assert_eq!(tbl.xor(lhs, rhs), copy.xor(lhs, rhs));
        assert_eq!(tbl.nodes, copy.nodes);
    }
}
