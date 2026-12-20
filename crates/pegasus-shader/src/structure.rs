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
    variables: Vec<Variable>,
    expansions: Vec<Expansion>,
    ids: Map<Atom, u32>,
    overflow: bool,
}

enum Projection<'a> {
    Bind(u32, bool),
    Exists(&'a dyn Fn(usize) -> bool),
}

#[derive(Default)]
struct ProjectWork {
    done: Map<Bool, Bool>,
    stack: Vec<(Bool, Option<Bool>)>,
}

/// Suspended Shannon expansion. Resolve low first to preserve canonical
/// allocation order across cache resets and different initial capacities.
#[derive(Debug, Clone)]
struct Expansion {
    request: [Bool; 3],
    pivot: u32,
    high: [Bool; 3],
    low: Option<Bool>,
}

/// Variable indices identify atoms even when no decision has been built
/// yet (e.g. a reverse-order table). The unit node is local to this order.
#[derive(Debug, Clone, Copy)]
struct Variable {
    atom: Atom,
    born: usize,
    unit: Option<Bool>,
}

/// A depth-first SAT search. Parent and child terms occupy disjoint
/// slices of one arena. The low bit encodes the required truth value.
#[derive(Default)]
struct Conjunctions {
    literals: Vec<u32>,
    start: usize,
    stack: Vec<CaseSplit>,
}

struct CaseSplit {
    start: usize,
    pivot: u32,
    sides: std::array::IntoIter<bool, 2>,
}

impl Conjunctions {
    fn require(&mut self, node: Bool, bit: bool) -> bool {
        match node {
            Bool::TRUE => bit,
            Bool::FALSE => !bit,
            Bool(id) => {
                self.literals.push((id << 1) | u32::from(bit));
                true
            }
        }
    }

    fn terms(&mut self) -> &[u32] {
        let tail = &mut self.literals[self.start..];
        tail.sort_unstable();
        let mut count = 0;
        for i in 0..tail.len() {
            if i == 0 || tail[i] != tail[i - 1] {
                tail[count] = tail[i];
                count += 1;
            }
        }
        self.literals.truncate(self.start + count);
        &self.literals[self.start..]
    }

    fn open(&mut self, pivot: u32) {
        self.stack.push(CaseSplit {
            start: self.start,
            pivot,
            sides: [false, true].into_iter(),
        });
        self.start = self.literals.len();
    }

    fn next_case(&mut self, seen: &mut Meets) -> Option<(std::ops::Range<usize>, u32, bool)> {
        self.literals.truncate(self.start);
        while let Some(split) = self.stack.last_mut() {
            if let Some(high) = split.sides.next() {
                return Some((split.start..self.start, split.pivot, high));
            }
            self.start = split.start;
            if seen.unsat.len() < MAX_MEETS {
                seen.unsat.insert(self.literals[self.start..].into());
            }
            self.literals.truncate(self.start);
            self.stack.pop();
        }
        None
    }
}

/// The tables below have small integer keys; SipHash dominated run time.
type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;
type FastSet<K> = HashSet<K, BuildHasherDefault<Fx>>;

/// FxHash's multiply-rotate step.
#[derive(Default)]
struct Fx(u64);

impl Fx {
    // One modulo-2^64 step for both native words and packed literals.
    fn mix(state: u64, word: u64) -> u64 {
        use std::num::Wrapping;
        const FACTOR: Wrapping<u64> = Wrapping(0x517c_c1b7_2722_0a95);
        (Wrapping(state.rotate_left(5) ^ word) * FACTOR).0
    }
}
impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }

    fn write(&mut self, bytes: &[u8]) {
        // The SAT memo hashes boxed slices of packed u32 literals. Mix a
        // pair at a time, with a delimiter for a final partial word.
        let (words, tail) = bytes.as_chunks::<8>();
        self.0 = words
            .iter()
            .copied()
            .map(u64::from_le_bytes)
            .fold(self.0, Self::mix);
        if !tail.is_empty() {
            let mut last = [0; 8];
            last[..tail.len()].copy_from_slice(tail);
            last[tail.len()] = 1;
            self.write_u64(u64::from_le_bytes(last));
        }
    }

    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = Self::mix(self.0, n);
    }

    fn write_isize(&mut self, n: isize) {
        // Enum discriminants are native integers, just like table indices.
        self.write_u64(n as u64);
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
            variables: Vec::new(),
            expansions: Vec::new(),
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
        tbl.variables.clear();
        tbl.expansions.clear();
        tbl.ids.clear();
        tbl.overflow = false;
    }

    /// Creates an empty BDD table declaring the exact same atoms in reversed variable order
    /// (most recently introduced atoms nearest the root).
    fn reversed_order(&self) -> Self {
        let mut out = Bools::new();
        for &var in self.variables.iter().rev() {
            out.ids.insert(var.atom, out.variables.len() as u32);
            out.variables.push(Variable { unit: None, ..var });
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
            variables: src.variables.clone(),
            expansions: Vec::new(),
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
        let dst_var = self.ids[&src.variables[src_var as usize].atom];
        let decision = self.unit(dst_var);
        let rebuilt = self.ite(decision, mapped_hi, mapped_lo);
        cache.insert(node, rebuilt);
        rebuilt
    }

    /// The atom tested at the top of `b` and the results when it is false
    /// and true; `None` for the constants.
    pub fn node(&self, b: Bool) -> Option<(Atom, Bool, Bool)> {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        self.variables
            .get(v as usize)
            .map(|variable| (variable.atom, lo, hi))
    }

    /// The atoms `b` depends on, in variable order.
    pub fn support(&self, b: Bool) -> Vec<Atom> {
        // Literals need only the result allocation.
        let Some((atom, lo, hi)) = self.node(b) else {
            return Vec::new();
        };
        if lo.0 <= Bool::TRUE.0 && hi.0 <= Bool::TRUE.0 {
            return vec![atom];
        }
        let mut support = self.vars(b);
        support.sort_unstable();
        support
            .into_iter()
            .map(|id| self.variables[id as usize].atom)
            .collect()
    }

    fn vars(&self, root: Bool) -> Vec<u32> {
        let (top, low, high) = self.nodes[root.0 as usize];
        if top == TERMINAL {
            return Vec::new();
        }
        if low.0 <= Bool::TRUE.0 && high.0 <= Bool::TRUE.0 {
            return vec![top];
        }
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
        let next = self.variables.len() as u32;
        let var = *self.ids.entry(atom).or_insert(next);
        if var == next {
            self.variables.push(Variable {
                atom,
                born,
                unit: None,
            });
        }
        self.unit(var)
    }

    fn unit(&mut self, var: u32) -> Bool {
        if let Some(id) = self.variables[var as usize].unit {
            return id;
        }
        let id = self.mk(var, Bool::FALSE, Bool::TRUE);
        self.variables[var as usize].unit = Some(id);
        id
    }

    fn mk(&mut self, v: u32, lo: Bool, hi: Bool) -> Bool {
        // Reductions and hits remain valid even when no more nodes fit.
        if lo != hi {
            let key = (v, lo, hi);
            match self.unique_tbl.probe(&self.nodes, v, lo, hi) {
                Ok(id) => id,
                Err((slot, hash)) if self.nodes.len() < MAX_NODES => {
                    let id = Bool(self.nodes.len() as u32);
                    self.nodes.push(key);
                    self.unique_tbl.insert_at(&self.nodes, slot, hash, id);
                    id
                }
                Err(_) => {
                    self.overflow = true;
                    Bool::FALSE
                }
            }
        } else {
            lo
        }
    }

    /// Terminal reductions and cache hits need no traversal state. The
    /// same fast path applies to either cofactor during a descent.
    #[inline]
    fn resolved(&self, [test, yes, no]: [Bool; 3]) -> Option<Bool> {
        match test {
            Bool::TRUE => Some(yes),
            Bool::FALSE => Some(no),
            _ if yes == no => Some(yes),
            _ if yes == Bool::TRUE && no == Bool::FALSE => Some(test),
            _ => self.ite_cache.get(test, yes, no),
        }
    }

    #[inline]
    fn ite(&mut self, f: Bool, g: Bool, h: Bool) -> Bool {
        let request = [f, g, h];
        self.resolved(request)
            .unwrap_or_else(|| self.expand(request))
    }

    /// Only pending subproblems use the explicit stack. Resolve the low
    /// side first, including all its cache writes, before testing the high
    /// side. This keeps node allocation independent of the fast paths.
    fn expand(&mut self, mut request: [Bool; 3]) -> Bool {
        'visit: loop {
            let [a, b, c] = request;
            let x = self.nodes[a.0 as usize];
            let y = self.nodes[b.0 as usize];
            let z = self.nodes[c.0 as usize];
            let pivot = x.0.min(y.0).min(z.0);
            let arms = |id, (var, lo, hi)| if var == pivot { (lo, hi) } else { (id, id) };
            let (a0, a1) = arms(a, x);
            let (b0, b1) = arms(b, y);
            let (c0, c1) = arms(c, z);
            let low = [a0, b0, c0];
            let high = [a1, b1, c1];
            let Some(left) = self.resolved(low) else {
                self.expansions.push(Expansion {
                    request,
                    pivot,
                    high,
                    low: None,
                });
                request = low;
                continue;
            };
            let Some(right) = self.resolved(high) else {
                self.expansions.push(Expansion {
                    request,
                    pivot,
                    high,
                    low: Some(left),
                });
                request = high;
                continue;
            };
            let mut result = self.mk(pivot, left, right);
            self.ite_cache.put(a, b, c, result);

            while let Some(mut frame) = self.expansions.pop() {
                let (lo, hi) = match frame.low {
                    Some(lo) => (lo, result),
                    None => match self.resolved(frame.high) {
                        Some(hi) => (result, hi),
                        None => {
                            request = frame.high;
                            frame.low = Some(result);
                            self.expansions.push(frame);
                            continue 'visit;
                        }
                    },
                };
                result = self.mk(frame.pivot, lo, hi);
                let [test, yes, no] = frame.request;
                self.ite_cache.put(test, yes, no, result);
            }
            return result;
        }
    }

    #[inline]
    pub(crate) fn and(&mut self, lhs: Bool, rhs: Bool) -> Bool {
        if lhs == rhs {
            lhs
        } else {
            self.ite(lhs, rhs, Bool::FALSE)
        }
    }

    #[inline]
    pub(crate) fn or(&mut self, lhs: Bool, rhs: Bool) -> Bool {
        if lhs == rhs {
            lhs
        } else {
            self.ite(lhs, Bool::TRUE, rhs)
        }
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

    /// Can a lane meet all signed requirements? A search that exhausts
    /// its split allowance returns "possible", never a proof of exclusion.
    pub fn meet(&self, all: &[(Bool, bool)]) -> bool {
        self.meet_seen(all, &mut Meets::default())
    }

    /// Reuse proofs from the same node table. Only failed subtrees whose
    /// two cofactors were both ruled out can enter the shared memo.
    pub fn meet_seen(&self, all: &[(Bool, bool)], seen: &mut Meets) -> bool {
        self.meet_within(all, MAX_MEET, seen)
    }

    fn meet_within(&self, all: &[(Bool, bool)], mut budget: usize, seen: &mut Meets) -> bool {
        let mut search = Conjunctions::default();
        for &(node, bit) in all {
            if !search.require(node, bit) {
                return false;
            }
        }

        let mut possible = true;
        loop {
            if possible {
                let terms = search.terms();
                if terms.is_empty() || budget == 0 {
                    return true;
                }
                if !seen.unsat.contains(terms) {
                    let pivot = terms
                        .iter()
                        .map(|&lit| self.nodes[(lit >> 1) as usize].0)
                        .min()
                        .expect("nonempty conjunction");
                    budget -= 1;
                    search.open(pivot);
                }
            }
            // Rejections (including memo hits) resume at the closest
            // untried sibling. No recursive call for each variable.
            let Some((mut range, pivot, high)) = search.next_case(seen) else {
                return false;
            };
            possible = range.all(|slot| {
                let literal = search.literals[slot];
                let root = Bool(literal >> 1);
                let (var, lo, hi) = self.nodes[root.0 as usize];
                let child = if var != pivot {
                    root
                } else if high {
                    hi
                } else {
                    lo
                };
                search.require(child, literal & 1 != 0)
            });
        }
    }

    #[inline]
    pub(crate) fn implies(&mut self, ant: Bool, cons: Bool) -> bool {
        let not_cons = self.not(cons);
        ant == cons || self.and(ant, not_cons) == Bool::FALSE
    }

    // Restriction and existential projection have the same traversal:
    // prune ordered subtrees when possible, otherwise rebuild from the
    // transformed children. A shared workspace also covers repeated
    // back-edge projections and the two cofactors needed by compose.
    fn project(&mut self, root: Bool, op: Projection<'_>, work: &mut ProjectWork) -> Bool {
        work.done.clear();
        let mut node = root;
        'visit: loop {
            let (var, lo, hi) = self.nodes[node.0 as usize];
            let mut result = match op {
                _ if var == TERMINAL => node,
                Projection::Bind(target, _) if var > target => node,
                Projection::Bind(target, bit) if var == target => {
                    if bit {
                        hi
                    } else {
                        lo
                    }
                }
                _ => {
                    if let Some(&value) = work.done.get(&node) {
                        value
                    } else {
                        work.stack.push((node, None));
                        node = lo;
                        continue;
                    }
                }
            };
            while let Some((parent, first)) = work.stack.last_mut() {
                let (var, lo, hi) = self.nodes[parent.0 as usize];
                let Some(low) = *first else {
                    *first = Some(result);
                    node = hi;
                    continue 'visit;
                };
                result = match op {
                    Projection::Exists(remove) if remove(self.variables[var as usize].born) => {
                        self.or(low, result)
                    }
                    _ if low == lo && result == hi => *parent,
                    _ => self.mk(var, low, result),
                };
                work.done.insert(*parent, result);
                work.stack.pop();
            }
            return result;
        }
    }

    /// Reports whether node allocation hit `MAX_NODES`, invalidating subsequent queries.
    #[inline]
    pub(crate) fn overflowed(&self) -> bool {
        self.overflow
    }

    /// Returns the unit BDD variable for `atom` if already registered in this table.
    pub(crate) fn var(&mut self, target: Atom) -> Option<Bool> {
        let var_id = *self.ids.get(&target)?;
        Some(self.unit(var_id))
    }

    /// Substitutes BDD function `replacement` for variable node `var_node` inside `root`.
    pub(crate) fn compose(&mut self, root: Bool, var_node: Bool, replacement: Bool) -> Bool {
        let target_var = self.nodes[var_node.0 as usize].0;
        if target_var == TERMINAL {
            return root;
        }
        let mut work = ProjectWork::default();
        let pos_branch = self.project(root, Projection::Bind(target_var, true), &mut work);
        let neg_branch = self.project(root, Projection::Bind(target_var, false), &mut work);
        self.ite(replacement, pos_branch, neg_branch)
    }

    /// Existentially quantifies every atom whose birth RPO index satisfies `predicate`.
    pub(crate) fn forget_where(&mut self, root: Bool, predicate: &dyn Fn(usize) -> bool) -> Bool {
        self.project(
            root,
            Projection::Exists(predicate),
            &mut ProjectWork::default(),
        )
    }

    /// Restrict only variables forced by the path. Test the positive
    /// literal first so that unreachable paths simplify deterministically.
    fn given(&mut self, mut root: Bool, path: Bool) -> Bool {
        let mut work = ProjectWork::default();
        for var in self.vars(root) {
            let bit = self.unit(var);
            let complement = self.not(bit);
            // We already have both polarities. Avoid complementing each
            // again in implies, including the second full decision walk
            // when the path is itself this literal.
            if path == Bool::TRUE {
                continue;
            }
            let positive = path == bit || self.and(path, complement) == Bool::FALSE;
            if positive || path == complement || self.and(path, bit) == Bool::FALSE {
                root = self.project(root, Projection::Bind(var, positive), &mut work);
            }
        }
        root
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
        if !cfg!(feature = "diagnostics") {
            return Some(mapped);
        }
        let (mirror, cache) = self
            .verify_back
            .get_or_insert_with(|| (source.clone_nodes_only(), Map::default()));
        let restored = mirror.import_from(&self.table, mapped, cache);
        if !mirror.overflowed() && restored != node {
            panic!("reordered guard BDD diverged from source semantics");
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
    let graph = Flow::build(program, wide)?;
    let mut pass = Lanes::new(&graph);
    let mut reach = pass.scan_paths()?;
    while pass.revise_rules(&reach)? {
        pass.restart();
        reach = pass.scan_paths()?;
    }
    pass.finish(reach, wide)
}

// A Wave32 use repeats the low word. In Wave64 the SSA identities of BOTH
// words participate, even when only one side of a phi was simplified away.
type Key = (Value, Value);
type Site = (usize, usize);

const MAX_ROUNDS: usize = 256;
const TOO_LARGE: ShaderError = ShaderError::Isa {
    offset: 0,
    reason: "lane conditions too large",
};

/// Immutable data shared by all attempts to solve a program. Edge positions
/// follow ir::link, including both arms of a branch to the same successor.
struct Flow<'p> {
    p: &'p Program,
    order: Vec<usize>,
    index: Vec<usize>,
    incoming: Vec<Vec<(usize, bool)>>,
    defs: Map<Value, Site>,
    phis: Map<Value, Site>,
    wide_flags: Vec<bool>,
    has_back_edge: bool,
    entry_exec: Option<Key>,
    live: HashSet<Value>,
}

impl<'p> Flow<'p> {
    fn build(p: &'p Program, wide: &HashSet<usize>) -> Result<Self, ShaderError> {
        let count = p.blocks.len();
        let order = crate::ir::reverse_postorder(&p.blocks);
        let index = crate::ir::traversal_ranks(count, &order);
        // Back-edge projection relies on every loop having a single header.
        if let Some((source, _)) = crate::ir::irreducible_edge(&p.blocks, &order, &index) {
            return Err(ShaderError::Unsupported {
                offset: p.blocks[source].offset,
                what: "irreducible control flow",
            });
        }

        let mut graph = Self {
            p,
            order,
            index,
            incoming: vec![Vec::new(); count],
            defs: Map::default(),
            phis: Map::default(),
            wide_flags: vec![false; count],
            has_back_edge: false,
            entry_exec: None,
            live: if ENABLE_LIVE_QUADS.get() {
                live_quad_sources(p)
            } else {
                HashSet::new()
            },
        };
        for &block in wide {
            if let Some(flag) = graph.wide_flags.get_mut(block) {
                *flag = true;
            }
        }
        for (id, block) in p.blocks.iter().enumerate() {
            let mut link = |dest: usize, taken| {
                graph.incoming[dest].push((id, taken));
                graph.has_back_edge |= graph.index[dest] <= graph.index[id];
            };
            match block.exit {
                Exit::Branch { taken, not_taken } => {
                    link(taken, true);
                    link(not_taken, false);
                }
                Exit::Jump(next) => link(next, true),
                Exit::End | Exit::Indirect => {}
            }
            graph.phis.extend(
                block
                    .phis
                    .iter()
                    .enumerate()
                    .map(|(n, phi)| (phi.value, (id, n))),
            );
            for (n, inst) in block.insts.iter().enumerate() {
                graph
                    .defs
                    .extend(inst.writes.iter().map(|&(_, v)| (v, (id, n))));
            }
        }
        let input = |code| {
            p.inputs
                .iter()
                .find(|(reg, _)| *reg == Reg::S(code))
                .map(|&(_, v)| v)
        };
        graph.entry_exec = input(EXEC).map(|lo| {
            let hi = if p.wave64 {
                input(EXEC + 1).unwrap_or(lo)
            } else {
                lo
            };
            (lo, hi)
        });
        Ok(graph)
    }

    fn pair(&self, code: u8, value: impl Fn(Reg) -> Option<Value>) -> Option<Key> {
        let low = value(Reg::S(code))?;
        let high = if self.p.wave64 {
            value(Reg::S(code.checked_add(1)?))?
        } else {
            low
        };
        Some((low, high))
    }

    fn source(&self, inst: &Inst, op: &Operand) -> Option<Key> {
        match *op {
            // Instruction reads are pooled across operands. In Wave64,
            // two adjacent single-word sources do not form a mask pair.
            Operand::Scalar { code, dwords } if code != NULL && (!self.p.wave64 || dwords >= 2) => {
                self.pair(code, |reg| inst.read(reg))
            }
            _ => None,
        }
    }

    fn born(&self, value: Value) -> usize {
        self.defs
            .get(&value)
            .or_else(|| self.phis.get(&value))
            .map_or(0, |&(block, _)| self.index[block])
    }

    fn writer(&self, value: Value) -> Option<&'p Inst> {
        let &(block, at) = self.defs.get(&value)?;
        Some(&self.p.blocks[block].insts[at])
    }

    // The SCC produced by the EXEC update immediately before a loop's
    // execnz latch must be clear on fallthrough. Other exits would need a phi.
    fn empty_on_exit(&self, scc: Value) -> bool {
        let Some(&(id, at)) = self.defs.get(&scc) else {
            return false;
        };
        let block = &self.p.blocks[id];
        let Exit::Branch { taken, .. } = block.exit else {
            return false;
        };
        if self.index[taken] > self.index[id] {
            return false;
        }
        let [update, latch] = &block.insts[at..] else {
            return false;
        };
        let same = |code| update.write(Reg::S(code)) == latch.read(Reg::S(code));
        latch.name() == "s_cbranch_execnz"
            && update.write(Reg::S(EXEC)).is_some()
            && same(EXEC)
            && (!self.p.wave64 || same(EXEC + 1))
    }
}

/// The only information allowed to survive BDD reset. Both sets grow
/// monotonically, so each retry must settle at least one new fact.
#[derive(Default)]
struct PhiRules {
    dynamic: FastSet<Value>,
    derived: FastSet<Value>,
}

impl PhiRules {
    fn apply(&mut self, updates: Self) -> bool {
        let previous = (self.dynamic.len(), self.derived.len());
        self.dynamic.extend(updates.dynamic);
        self.derived.extend(updates.derived);
        previous != (self.dynamic.len(), self.derived.len())
    }
}

#[derive(Clone, Copy)]
struct Mask {
    bits: Bool,
    // A mask coming from EXEC or VALU can be consumed as per-lane data.
    derived: bool,
}

struct Join {
    block: usize,
    id: Value,
    args: Vec<Key>,
    derived: bool,
}

#[derive(Default)]
struct Joins {
    predictions: Vec<(Join, Bool)>,
    symbolic: Vec<Join>,
    emitted: FastSet<Value>,
    ambiguous: Option<usize>,
}

#[derive(Clone, Copy)]
enum Reduction {
    Any,
    All,
}

/// Keep the value as data separate from the quad-sensitive branch test.
#[derive(Clone, Copy)]
struct Scc {
    data: Bool,
    reduction: Reduction,
    quad: Option<Bool>,
    // The same instruction set SCC from the nonzero test of its new
    // full EXEC value. Arithmetic carries do not have this property.
    tests_exec: bool,
}

#[derive(Clone, Copy)]
struct Test {
    when: Bool,
    any: Option<bool>,
}

impl Test {
    fn new(b: &mut Bools, bit: Bool, reduction: Option<Reduction>, positive: bool) -> Self {
        Self {
            when: if positive { bit } else { b.not(bit) },
            // Negating a wave predicate also interchanges "any" and "all".
            any: reduction.map(|r| matches!(r, Reduction::Any) == positive),
        }
    }
}

struct Effects {
    destination: Option<(Key, Bool)>,
    exec: Option<(Key, Bool)>,
    scc: Option<Bool>,
    derived: bool,
}

enum Gate {
    And,
    Or,
    Xor,
}

impl Gate {
    // Normalize source and result polarity independently. In particular
    // saveexec and wrexec always take the old EXEC as the second source.
    fn apply(b: &mut Bools, op: &str, mut lhs: Bool, mut rhs: Bool) -> Option<Bool> {
        let gate = match op {
            "and" | "andn1" | "andn2" | "nand" => Self::And,
            "or" | "orn1" | "orn2" | "nor" => Self::Or,
            "xor" | "xnor" => Self::Xor,
            _ => return None,
        };
        match op {
            "andn1" | "orn1" => lhs = b.not(lhs),
            "andn2" | "orn2" => rhs = b.not(rhs),
            _ => {}
        }
        let value = match gate {
            Self::And => b.and(lhs, rhs),
            Self::Or => b.or(lhs, rhs),
            Self::Xor => b.xor(lhs, rhs),
        };
        Some(if matches!(op, "nand" | "nor" | "xnor") {
            b.not(value)
        } else {
            value
        })
    }
}

/// Only proven lane values are exported. Keeping their index separate
/// avoids rebuilding the exact-pair table at handoff to Wave64 lowering.
#[derive(Default)]
struct MaskStore {
    derived: Map<Key, Bool>,
    scalar: Map<Key, Bool>,
}

impl MaskStore {
    fn get(&self, key: &Key) -> Option<Mask> {
        if let Some(&bits) = self.derived.get(key) {
            return Some(Mask {
                bits,
                derived: true,
            });
        }
        self.scalar.get(key).map(|&bits| Mask {
            bits,
            derived: false,
        })
    }

    fn insert(&mut self, key: Key, mask: Mask) {
        let table = if mask.derived {
            &mut self.derived
        } else {
            &mut self.scalar
        };
        table.insert(key, mask.bits);
    }
}

struct Lanes<'a> {
    flow: &'a Flow<'a>,
    rules: PhiRules,
    b: Bools,
    known: MaskStore,
    // Carry inputs and back edges must participate in split detection
    // even when interpreting them as a lane phi would be unsound.
    observed: Vec<Key>,
    active: HashSet<Value>,
    scc: Map<Value, Scc>,
    joins: Joins,
    first: Vec<Bool>,
    tests: Vec<Option<Test>>,
    stripped_conds: Vec<Option<Bool>>,
    execs: Vec<Vec<Option<Bool>>>,
}

impl<'a> Lanes<'a> {
    fn new(flow: &'a Flow<'a>) -> Self {
        let blocks = &flow.p.blocks;
        Self {
            flow,
            rules: PhiRules::default(),
            b: Bools::new(),
            known: MaskStore::default(),
            observed: Vec::new(),
            active: HashSet::new(),
            scc: Map::default(),
            joins: Joins::default(),
            first: vec![Bool::FALSE; blocks.len()],
            tests: vec![None; blocks.len()],
            stripped_conds: vec![None; blocks.len()],
            execs: blocks
                .iter()
                .map(|block| vec![None; block.insts.len()])
                .collect(),
        }
    }

    fn scan_paths(&mut self) -> Result<Vec<Bool>, ShaderError> {
        self.scan();
        self.paths()
    }

    fn revise_rules(&mut self, reach: &[Bool]) -> Result<bool, ShaderError> {
        let changes = self.validate(reach);
        if self.b.overflowed() {
            return Err(TOO_LARGE);
        }
        Ok(self.rules.apply(changes))
    }
    fn restart(&mut self) {
        self.b.reset_in_place();
        self.known.derived.clear();
        self.known.scalar.clear();
        self.observed.clear();
        self.active.clear();
        self.scc.clear();
        self.joins.predictions.clear();
        self.joins.symbolic.clear();
        self.joins.emitted.clear();
        self.joins.ambiguous = None;
        // Invalidate each block's path and branch facts together before
        // back edges can observe the next attempt's forward sweep.
        for ((reach, test), stripped) in self
            .first
            .iter_mut()
            .zip(&mut self.tests)
            .zip(&mut self.stripped_conds)
        {
            *reach = Bool::FALSE;
            *test = None;
            *stripped = None;
        }
    }

    fn edge(&mut self, incoming: Bool, from: usize, taken: bool) -> Bool {
        let Some(test) = self.tests[from] else {
            return incoming;
        };
        if self.flow.wide_flags[from] {
            // A wave decision gives no information about the individual lane.
            return incoming;
        }
        let bit = if taken {
            test.when
        } else {
            self.b.not(test.when)
        };
        self.b.and(incoming, bit)
    }

    fn scan(&mut self) {
        let flow = self.flow;
        if let Some(pair) = flow.entry_exec {
            self.define(pair, Bool::TRUE, true);
        }
        for (rank, &id) in flow.order.iter().enumerate() {
            let block = &flow.p.blocks[id];
            let mut incoming = if rank == 0 { Bool::TRUE } else { Bool::FALSE };
            for &(pred, taken) in &flow.incoming[id] {
                if flow.index[pred] < rank {
                    let arm = self.edge(self.first[pred], pred, taken);
                    incoming = self.b.or(incoming, arm);
                }
            }
            self.first[id] = incoming;
            self.active.extend(
                block
                    .phis
                    .iter()
                    .filter(|p| p.reg == Reg::S(EXEC))
                    .map(|p| p.value),
            );

            let mut current = None;
            for (slot, inst) in block.insts.iter().enumerate() {
                let read = inst.read(Reg::S(EXEC)).map(|_| self.exec(inst));
                self.execs[id][slot] = read;
                current = read.or(current);
                match &inst.fields {
                    Fields::Sop { src, .. } => self.scalar(inst, src, current),
                    Fields::Valu(v) => {
                        let exec = read.unwrap_or(Bool::TRUE);
                        self.vector(inst, v, exec);
                    }
                    _ => {}
                }
                if let Some(pair) = flow.pair(EXEC, |r| inst.write(r)) {
                    current = self.known.get(&pair).map(|mask| mask.bits);
                }
            }
            let Some(last) = block.insts.last() else {
                continue;
            };
            match block.exit {
                Exit::Branch { .. } => self.tests[id] = Some(self.branch(last)),
                Exit::Jump(_) if last.name() == "s_cbranch_execz" => {
                    self.stripped_conds[id] = Some(self.branch(last).when);
                }
                _ => {}
            }
        }
    }

    fn define(&mut self, key: Key, bits: Bool, active: bool) {
        self.known.derived.insert(key, bits);
        if active {
            self.active.insert(key.0);
        }
    }

    fn exec(&mut self, inst: &Inst) -> Bool {
        self.flow
            .pair(EXEC, |r| inst.read(r))
            .map_or(Bool::TRUE, |key| self.mask(key).bits)
    }

    fn mask(&mut self, key: Key) -> Mask {
        if let Some(mask) = self.known.get(&key) {
            return mask;
        }
        let mask = self.phi_mask(key).unwrap_or_else(|| self.reconstruct(key));
        self.known.insert(key, mask);
        mask
    }

    // Untracked scalar data can become a mask at its first use. A complete
    // scalar definition may be replayed. Never replay half a Wave64 write.
    fn reconstruct(&mut self, (lo, hi): Key) -> Mask {
        let flow = self.flow;
        let replay = if flow.defs.get(&lo) == flow.defs.get(&hi) {
            flow.writer(lo)
                .and_then(|inst| self.evaluate(inst))
                .and_then(|result| result.destination.map(|(_, bits)| bits))
        } else {
            None
        };
        let bits = replay.unwrap_or_else(|| {
            self.b
                .atom(Atom::Opaque(lo, hi), flow.born(lo).max(flow.born(hi)))
        });
        let from_exec = |word| {
            flow.writer(word).is_some_and(|inst| {
                [EXEC, EXEC + 1]
                    .into_iter()
                    .any(|code| inst.write(Reg::S(code)) == Some(word))
            })
        };
        Mask {
            bits,
            derived: from_exec(lo) || from_exec(hi),
        }
    }

    // A missing half is invariant on all edges. Two different join sites
    // cannot be zipped, so the caller has to keep the opaque pair instead.
    fn phi_mask(&mut self, (lo, hi): Key) -> Option<Mask> {
        let flow = self.flow;
        let low = flow.phis.get(&lo);
        let high = flow.phis.get(&hi);
        let &(block, _) = low.or(high)?;
        if high.is_some_and(|&(other, _)| other != block) {
            return None;
        }
        let target = &flow.p.blocks[block];
        let id = if low.is_some() { lo } else { hi };
        let mut join = Join {
            id,
            block,
            derived: self.rules.derived.contains(&id),
            args: Vec::with_capacity(target.preds.len()),
        };
        let mut forward = Vec::with_capacity(target.preds.len());
        for n in 0..target.preds.len() {
            let word = |site: Option<&Site>, fallback| {
                site.map_or(fallback, |&(_, slot)| target.phis[slot].args[n])
            };
            let arg = (word(low, lo), word(high, hi));
            join.args.push(arg);
            let (pred, taken) = flow.incoming[block][n];
            if flow.index[pred] >= flow.index[block] {
                if flow.p.wave64 {
                    self.observed.push(arg);
                }
                continue;
            }
            let input = self.mask(arg);
            join.derived |= input.derived;
            forward.push((self.edge(self.first[pred], pred, taken), input.bits));
        }
        let derived = join.derived;
        if forward.len() == join.args.len()
            && let Some(&(_, bits)) = forward.first()
            && forward.iter().all(|&(_, arg)| arg == bits)
        {
            return Some(Mask { bits, derived });
        }

        // Prefer true on unreachable edges. A guess is only useful once
        // verified against the fixed point, including loop-carried values.
        if !self.rules.dynamic.contains(&id) {
            for bits in [Bool::TRUE, Bool::FALSE] {
                if forward
                    .iter()
                    .all(|&(edge, arg)| self.proves(edge, arg, bits))
                {
                    self.joins.predictions.push((join, bits));
                    return Some(Mask { bits, derived });
                }
            }
        }
        if self.joins.emitted.insert(id) {
            self.joins.symbolic.push(join);
        } else if flow.p.wave64 {
            // Exact repeats hit the pair cache before phi_mask. A second
            // symbolic resolution therefore needs different incoming masks
            // under the same Atom::Phi id. Pruning exports cannot repair a
            // guard built from that id. Refuse if this attempt is final.
            self.joins.ambiguous.get_or_insert(target.offset);
        }
        Some(Mask {
            bits: self.b.atom(Atom::Phi(id), flow.index[block]),
            derived,
        })
    }

    fn proves(&mut self, edge: Bool, arg: Bool, expected: Bool) -> bool {
        let predicate = if expected == Bool::TRUE {
            arg
        } else {
            self.b.not(arg)
        };
        self.b.implies(edge, predicate)
    }

    // Resolving an argument may enqueue more joins. Process batches in
    // discovery order, without cloning argument lists or holding references
    // into a vector across a recursive lookup.
    fn validate(&mut self, reach: &[Bool]) -> PhiRules {
        let mut updates = PhiRules::default();
        let mut symbolic = 0;
        let mut predicted = 0;
        while predicted < self.joins.predictions.len() || symbolic < self.joins.symbolic.len() {
            while predicted < self.joins.predictions.len() {
                let (join, expected) = &self.joins.predictions[predicted];
                let (block, id, expected, count) =
                    (join.block, join.id, *expected, join.args.len());
                let mut derived = join.derived;
                let mut valid = true;
                for n in 0..count {
                    let (pred, taken) = self.flow.incoming[block][n];
                    let edge = self.edge(reach[pred], pred, taken);
                    let arg = self.mask(self.joins.predictions[predicted].0.args[n]);
                    derived |= arg.derived;
                    if valid {
                        valid = self.proves(edge, arg.bits, expected);
                    }
                }
                if !valid {
                    updates.dynamic.insert(id);
                }
                if derived && !self.joins.predictions[predicted].0.derived {
                    updates.derived.insert(id);
                }
                predicted += 1;
            }
            while symbolic < self.joins.symbolic.len() {
                let join = &self.joins.symbolic[symbolic];
                let (id, count, was_derived) = (join.id, join.args.len(), join.derived);
                let mut derived = was_derived;
                for n in 0..count {
                    derived |= self.mask(self.joins.symbolic[symbolic].args[n]).derived;
                }
                if derived && !was_derived {
                    updates.derived.insert(id);
                }
                symbolic += 1;
            }
        }
        updates
    }

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Option<Mask> {
        if let Some(pair) = self.flow.source(inst, op) {
            return Some(self.mask(pair));
        }
        // Inline negatives sign-extend. Literal words zero-extend even for
        // a 64-bit operation. Only a full-width all-ones value is true.
        let raw = match *op {
            Operand::Const(code @ 128..=192) => u64::from(code - 128),
            Operand::Const(code @ 193..=208) => u64::from(code - 192).wrapping_neg(),
            Operand::Literal(bits) => u64::from(bits),
            _ => return None,
        };
        let full = if self.flow.p.wave64 {
            u64::MAX
        } else {
            u64::from(u32::MAX)
        };
        let bits = match raw & full {
            0 => Bool::FALSE,
            value if value == full => Bool::TRUE,
            value => self.b.atom(Atom::Constant(value), 0),
        };
        Some(Mask {
            bits,
            derived: false,
        })
    }

    /// Evaluate a scalar instruction without committing any of its writes.
    /// The scalar destination, next EXEC and SCC can all hold different data.
    fn evaluate(&mut self, inst: &Inst) -> Option<Effects> {
        let Fields::Sop { dst, src, .. } = &inst.fields else {
            return None;
        };
        let flow = self.flow;
        let suffix = if flow.p.wave64 { "_b64" } else { "_b32" };
        let op = inst.name().strip_prefix("s_")?.strip_suffix(suffix)?;
        let output = match dst {
            Some(Operand::Scalar { code, .. }) if *code != NULL => {
                flow.pair(*code, |reg| inst.write(reg))
            }
            _ => None,
        };
        let write_exec = flow.pair(EXEC, |reg| inst.write(reg));
        let arg = self.operand(inst, src.first()?)?;
        let mut derived = arg.derived || write_exec.is_some();
        let mut saved = None;
        let lhs = arg.bits;
        let result = match op {
            "mov" => lhs,
            "not" => self.b.not(lhs),
            "wqm" => {
                let (id, _) = output.or(write_exec)?;
                let quad = self.b.atom(Atom::Quad(id), flow.born(id));
                self.b.or(lhs, quad)
            }
            _ if op.ends_with("_saveexec") || op.ends_with("_wrexec") => {
                let (gate, action) = op.rsplit_once('_')?;
                let previous = self.exec(inst);
                if action == "saveexec" {
                    saved = Some(previous);
                }
                derived = true;
                Gate::apply(&mut self.b, gate, lhs, previous)?
            }
            _ => {
                let rhs = self.operand(inst, src.get(1)?)?;
                derived |= rhs.derived;
                if op == "cselect" {
                    let scc = inst.read(Reg::Scc)?;
                    if self.scc.get(&scc).is_some_and(|fact| fact.tests_exec)
                        && flow.empty_on_exit(scc)
                    {
                        rhs.bits
                    } else {
                        let choice = self.b.atom(Atom::Uniform(scc), flow.born(scc));
                        self.b.ite(choice, lhs, rhs.bits)
                    }
                } else {
                    Gate::apply(&mut self.b, op, lhs, rhs.bits)?
                }
            }
        };
        Some(Effects {
            derived,
            destination: output.map(|pair| (pair, saved.unwrap_or(result))),
            exec: write_exec.map(|pair| (pair, result)),
            scc: (!matches!(op, "mov" | "cselect")).then_some(result),
        })
    }

    fn scalar(&mut self, inst: &Inst, src: &[Operand], current: Option<Bool>) {
        let flow = self.flow;
        let mut has_mask = false;
        // Visit every phi, even after finding a mask. A later source may be
        // the only use which forces another join to be exported.
        for pair in src.iter().filter_map(|op| flow.source(inst, op)) {
            let joined = flow.phis.contains_key(&pair.0) || flow.phis.contains_key(&pair.1);
            has_mask |= if joined {
                self.mask(pair).derived
            } else {
                self.known.derived.contains_key(&pair)
            };
        }
        if !has_mask && inst.read(Reg::S(EXEC)).is_none() && inst.write(Reg::S(EXEC)).is_none() {
            return;
        }
        if let Some(writes) = self.evaluate(inst).filter(|w| w.derived) {
            for (key, bits) in writes.destination.into_iter().chain(writes.exec) {
                let active = writes.exec.is_some_and(|(out, _)| out == key)
                    || current.is_some_and(|exec| self.b.implies(bits, exec));
                self.define(key, bits, active);
            }
            if let (Some(id), Some(data)) = (inst.write(Reg::Scc), writes.scc) {
                let quad = match writes.destination {
                    Some(((lo, _), value))
                        if writes.exec.is_none() && value == data && flow.live.contains(&lo) =>
                    {
                        Some(self.b.atom(Atom::QuadLive(lo), flow.born(lo)))
                    }
                    _ => None,
                };
                self.scc.insert(
                    id,
                    Scc {
                        data,
                        reduction: Reduction::Any,
                        quad,
                        tests_exec: writes.exec.is_some(),
                    },
                );
            }
        }
        if has_mask
            && let Some(id) = inst.write(Reg::Scc)
            && let Some(test) = self.mask_test(inst, src, current)
        {
            self.scc.insert(id, test);
        }
    }

    fn mask_test(&mut self, inst: &Inst, src: &[Operand], current: Option<Bool>) -> Option<Scc> {
        let name = inst.name();
        let (data, reduction) = match src {
            [input] if name.starts_with("s_bcnt1_i32_b") => {
                let mask = self.operand(inst, input)?;
                if !mask.derived {
                    return None;
                }
                let exec = current.unwrap_or(Bool::TRUE);
                let bit = self.b.given(mask.bits, exec);
                // A population count tests the entire wave. Its SCC can be
                // represented locally only if all active lanes agree.
                if !self.b.implies(mask.bits, exec)
                    || self
                        .b
                        .support(bit)
                        .iter()
                        .any(|atom| !matches!(atom, Atom::Uniform(_)))
                {
                    return None;
                }
                // Uniformity within EXEC is only an eligibility check.
                // Reducing the restricted bit would turn count(EXEC) into
                // true even when no lane contributes to the count.
                (mask.bits, Reduction::Any)
            }
            [a, b] => {
                let equal = match (self.flow.p.wave64, name) {
                    (true, "s_cmp_eq_u64") | (false, "s_cmp_eq_u32") => true,
                    (true, "s_cmp_lg_u64") | (false, "s_cmp_lg_u32") => false,
                    _ => return None,
                };
                let (lhs, rhs) = (self.operand(inst, a), self.operand(inst, b));
                let different = self.b.xor(lhs?.bits, rhs?.bits);
                if equal {
                    (self.b.not(different), Reduction::All)
                } else {
                    (different, Reduction::Any)
                }
            }
            _ => return None,
        };
        Some(Scc {
            data,
            reduction,
            quad: None,
            tests_exec: false,
        })
    }

    fn vector(&mut self, inst: &Inst, valu: &crate::gfx10::Valu, exec: Bool) {
        let name = inst.name();
        let flow = self.flow;
        match name {
            "v_cndmask_b32" => {
                if let Some(key) = valu.src.get(2).and_then(|op| flow.source(inst, op)) {
                    self.mask(key);
                }
            }
            "v_div_fmas_f32" | "v_div_fmas_f64" => {
                if let Some(key) = flow.pair(VCC, |reg| inst.read(reg)) {
                    self.mask(key);
                }
            }
            _ if flow.p.wave64 && name.contains("_co_ci_") => {
                // Observing a carry pair is sufficient. Synthesizing a phi
                // for a divergent carry-in could accept an invalid program.
                if let Some(key) = valu.src.get(2).and_then(|op| flow.source(inst, op)) {
                    self.observed.push(key);
                }
            }
            _ => {}
        }

        let mut write = |code| {
            if let Some(key) = flow.pair(code, |reg| inst.write(reg)) {
                let lane = self.b.atom(Atom::Lane(key.0), flow.born(key.0));
                let masked = self.b.and(exec, lane);
                self.define(key, masked, true);
            }
        };
        if name.starts_with("v_cmpx") {
            write(EXEC);
            return;
        }
        if name.starts_with("v_cmp")
            && let Some(Operand::Scalar { code, .. }) = valu.dst
        {
            write(code);
        }
        if let Some(Operand::Scalar { code, .. }) = valu.carry {
            write(code);
        }
    }

    fn branch(&mut self, inst: &Inst) -> Test {
        let exec = self.exec(inst);
        let name = inst.name();
        let (bit, reduction, positive) = match name {
            "s_cbranch_execz" | "s_cbranch_execnz" => {
                (exec, Some(Reduction::Any), name.ends_with("nz"))
            }
            "s_cbranch_vccz" | "s_cbranch_vccnz" => {
                let mask = self
                    .flow
                    .pair(VCC, |reg| inst.read(reg))
                    .map_or(Bool::FALSE, |pair| self.mask(pair).bits);
                (
                    self.b.and(mask, exec),
                    Some(Reduction::Any),
                    name.ends_with("nz"),
                )
            }
            _ => {
                let Some(id) = inst.read(Reg::Scc) else {
                    return Test {
                        when: Bool::FALSE,
                        any: None,
                    };
                };
                let positive = name == "s_cbranch_scc1";
                match self.scc.get(&id) {
                    Some(scc) => {
                        let wave = matches!(name, "s_cbranch_scc0" | "s_cbranch_scc1");
                        (
                            scc.quad.unwrap_or(scc.data),
                            wave.then_some(scc.reduction),
                            positive,
                        )
                    }
                    None => {
                        let bit = self.b.atom(Atom::Uniform(id), self.flow.born(id));
                        (bit, None, positive)
                    }
                }
            }
        };
        Test::new(&mut self.b, bit, reduction, positive)
    }

    /// Remove ambiguous low words before any consumer (including the
    /// stripped-region proof) can treat one as a complete Wave64 mask.
    fn reject_splits(&mut self) {
        if !self.flow.p.wave64 {
            return;
        }
        let mut partners = Map::default();
        for &(lo, hi) in self
            .known
            .derived
            .keys()
            .chain(self.known.scalar.keys())
            .chain(&self.observed)
        {
            let one = partners.entry(lo).or_insert(Some(hi));
            if *one != Some(hi) {
                *one = None;
            }
        }
        let split = |lo: &Value| matches!(partners.get(lo), Some(None));
        self.known.derived.retain(|(lo, _), _| !split(lo));
        self.active.retain(|lo| !split(lo));
    }

    fn finish(
        mut self,
        reach: Vec<Bool>,
        wide: &HashSet<usize>,
    ) -> Result<Structured, ShaderError> {
        let flow = self.flow;
        if let Some(offset) = self.joins.ambiguous {
            return Err(ShaderError::Unsupported {
                offset,
                what: "ambiguous Wave64 mask phi",
            });
        }
        let sites = crate::ir::left(flow.p);
        let mut joined_phis = Vec::new();
        let mut phi_masks = HashMap::with_capacity(self.joins.symbolic.len());
        for join in std::mem::take(&mut self.joins.symbolic) {
            let mut inputs = Vec::with_capacity(join.args.len());
            let mut bounded = Vec::new();
            for (key, &(pred, taken)) in join.args.into_iter().zip(&flow.incoming[join.block]) {
                let edge = self.edge(reach[pred], pred, taken);
                let value = self.mask(key).bits;
                if !sites.is_empty() {
                    bounded.push(self.b.and(value, edge));
                }
                inputs.push(self.b.given(value, edge));
            }
            if !sites.is_empty() {
                joined_phis.push((join.id, join.block, bounded));
            }
            phi_masks.insert(join.id, inputs);
        }

        // Simplify only after the reach fixpoint. Keep separate memo tables
        // because an implied guard disappears but a branch remains explicit.
        let execs = std::mem::take(&mut self.execs);
        let mut guards = Vec::with_capacity(reach.len());
        let mut guard_memo = Map::default();
        for ((block, row), &known) in flow.p.blocks.iter().zip(&execs).zip(&reach) {
            let mut output = Vec::with_capacity(row.len());
            for (inst, &read) in block.insts.iter().zip(row) {
                let guard = read
                    .filter(|_| {
                        !matches!(
                            inst.fields,
                            Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
                        )
                    })
                    .and_then(|exec| {
                        *guard_memo.entry((exec, known)).or_insert_with(|| {
                            (!self.b.implies(known, exec)).then(|| self.b.given(exec, known))
                        })
                    });
                output.push(guard);
            }
            guards.push(output);
        }

        let mut exits = Vec::with_capacity(reach.len());
        let mut wave_any = Vec::with_capacity(reach.len());
        let mut branch_memo = Map::default();
        for (id, block) in flow.p.blocks.iter().enumerate() {
            let test = self.tests[id];
            wave_any.push(test.and_then(|t| t.any));
            exits.push(match block.exit {
                Exit::Branch { taken, not_taken } => {
                    let raw = test.map_or(Bool::FALSE, |t| t.when);
                    let known = reach[id];
                    let when = *branch_memo
                        .entry((raw, known))
                        .or_insert_with(|| self.b.given(raw, known));
                    LaneExit::Branch {
                        when,
                        taken,
                        not_taken,
                    }
                }
                Exit::End => LaneExit::End,
                Exit::Indirect => LaneExit::Indirect,
                Exit::Jump(id) => LaneExit::Jump(id),
            });
        }
        if self.b.overflowed() {
            return Err(TOO_LARGE);
        }
        self.reject_splits();
        let (left, revived, leaks) =
            self.analyze_stripped_sites(&execs, &reach, &sites, &joined_phis);
        if self.b.overflowed() {
            return Err(TOO_LARGE);
        }

        let mut masks = HashMap::with_capacity(self.known.derived.len());
        let mut highs = HashMap::new();
        for (&(lo, hi), &bits) in &self.known.derived {
            masks.insert(lo, bits);
            if lo != hi {
                highs.insert(hi, lo);
            }
        }
        let paired_masks = if flow.p.wave64 {
            self.known.derived
        } else {
            Map::default()
        };
        let scc_some = self
            .scc
            .into_iter()
            .filter_map(|(id, scc)| {
                matches!(scc.reduction, Reduction::Any).then_some((id, scc.data))
            })
            .collect();
        Ok(Structured {
            bools: self.b,
            exits,
            guards,
            reach,
            masks,
            paired_masks,
            highs,
            active: self.active,
            phi_masks,
            wide: wide.clone(),
            wave_any,
            scc_some,
            left,
            revived,
            leaks,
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
        let blocks = &self.flow.p.blocks;
        let wave64 = self.flow.p.wave64;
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
                    let birth_rpo = self.flow.index[*phi_blk];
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
                for edge_idx in 0..self.flow.incoming[dst_blk].len() {
                    let (src_blk, taken) = self.flow.incoming[dst_blk][edge_idx];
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
                    let Some(exec_key) = self.flow.pair(EXEC, |reg| ins.read(reg)) else {
                        continue;
                    };
                    let def_blk = self
                        .flow
                        .defs
                        .get(&exec_key.0)
                        .or_else(|| self.flow.phis.get(&exec_key.0))
                        .map(|loc| loc.0);
                    if def_blk.is_some_and(|blk_id| stripped.region[blk_id]) {
                        outgoing_execs.push((exec_key, Bool::TRUE));
                    }
                }
            }

            for (exec_key, edge_cond) in outgoing_execs {
                let Some(Mask { bits: mask_b, .. }) = self.known.get(&exec_key) else {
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

    /// What a lane knows on entering each block, to a fixpoint. A loop
    /// header forgets what the back edge says about atoms the loop redefines.
    fn paths(&mut self) -> Result<Vec<Bool>, ShaderError> {
        let flow = self.flow;
        // On a DAG the forward sweep already saw every predecessor in
        // order, so the exact fixpoint is available without a second scan.
        if self.b.overflowed() {
            return Err(TOO_LARGE);
        }
        if !flow.has_back_edge {
            return Ok(self.first.clone());
        }
        let block_count = flow.p.blocks.len();
        let mut cond = vec![Bool::FALSE; block_count];
        let mut dirty = vec![true; block_count];
        if let Some(&entry) = flow.order.first() {
            cond[entry] = Bool::TRUE;
            dirty[entry] = false;
        }
        let mut back_edge_cache: Map<(Bool, usize), Bool> = Map::default();
        let mut quant_scratch = ProjectWork::default();
        let mut pending = Some(1);
        let mut rounds = MAX_ROUNDS;
        while let Some(start) = pending.take() {
            rounds = rounds.checked_sub(1).ok_or(ShaderError::Isa {
                offset: 0,
                reason: "lane conditions do not settle",
            })?;
            for rpo_pos in start..flow.order.len() {
                let blk = flow.order[rpo_pos];
                if !dirty[blk] {
                    continue;
                }
                dirty[blk] = false;
                let mut combined = Bool::FALSE;
                for edge_idx in 0..flow.incoming[blk].len() {
                    let (pred_blk, taken) = flow.incoming[blk][edge_idx];
                    let mut edge_pred = self.edge(cond[pred_blk], pred_blk, taken);
                    if rpo_pos <= flow.index[pred_blk] {
                        edge_pred = if let Some(&hit) = back_edge_cache.get(&(edge_pred, rpo_pos)) {
                            hit
                        } else {
                            let forgotten = self.b.project(
                                edge_pred,
                                Projection::Exists(&|birth| birth >= rpo_pos),
                                &mut quant_scratch,
                            );
                            back_edge_cache.insert((edge_pred, rpo_pos), forgotten);
                            forgotten
                        };
                    }
                    combined = self.b.or(combined, edge_pred);
                }
                if combined != cond[blk] {
                    cond[blk] = combined;
                    // Only a successor already visited can need another sweep.
                    // Even an empty retry counts against the convergence limit.
                    let first = pending.get_or_insert(flow.order.len());
                    for succ in flow.p.blocks[blk].exit.successors() {
                        dirty[succ] = true;
                        let rank = flow.index[succ];
                        if rank != 0 && rank <= rpo_pos {
                            *first = (*first).min(rank);
                        }
                    }
                }
            }
            if self.b.overflowed() {
                return Err(TOO_LARGE);
            }
        }
        Ok(cond)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_hash_matches_wrapping_word_steps() {
        let mut fx = Fx::default();
        fx.write_u64(u64::MAX);
        assert_eq!(fx.finish(), 0xae83_3e4d_acc4_072d);
        fx.write(&0x1234_5678_9abc_def0_u64.to_le_bytes());
        assert_eq!(fx.finish(), 0xce08_02f5_b9da_79f7);
        fx.write(&[0]);
        assert_eq!(fx.finish(), 0xa401_58b9_94de_d2c8);
    }

    #[test]
    fn reduced_nodes_keep_support_order_and_round_trip() {
        let mut b = Bools::new();
        let atoms = [Atom::Uniform(Value(8)), Atom::Uniform(Value(2))];
        let [first, second] = atoms.map(|atom| b.atom(atom, 0));
        let size = b.nodes.len();
        assert_eq!(b.mk(0, second, second), second);
        assert_eq!(b.mk(0, Bool::FALSE, Bool::TRUE), first);
        assert_eq!(b.nodes.len(), size);
        let both = b.xor(first, second);
        assert_eq!(b.support(both), atoms);
        let mut reverse = ReorderedDag::new(&b);
        let mapped = reverse.import(&b, both).unwrap();
        assert_eq!(reverse.node(mapped).unwrap().0, atoms[1]);
        assert_eq!(reverse.import(&b, both), Some(mapped));
        assert_eq!(reverse.verify_back.is_some(), cfg!(feature = "diagnostics"));
    }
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

    // Tiny GFX10 programs exercise the decoder, SSA renaming and lane pass
    // together. Use inline zero (128) and minus one (193) as mask literals.
    const END: u32 = 0xbf81_0000;
    const MOVE: u32 = 0x7e00_0280; // v_mov_b32 v0, 0
    const COMPARE: u32 = 0x7c00_0080 | (0xc2 << 17); // v_cmp_eq_u32 vcc, 0, v0

    fn shader(wave64: bool, words: &[u32]) -> Program {
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        crate::ir::build(&bytes, wave64, 4).expect("test shader")
    }

    fn unary(op: u32, dst: u8, src: u8) -> u32 {
        0xbe80_0000 | u32::from(dst) << 16 | op << 8 | u32::from(src)
    }

    fn binary(op: u32, dst: u8, a: u8, b: u8) -> u32 {
        0x8000_0000 | op << 23 | u32::from(dst) << 16 | u32::from(b) << 8 | u32::from(a)
    }

    #[test]
    fn widening_an_exec_skip_keeps_the_fallthrough_guard() {
        for wave64 in [false, true] {
            let save = unary(if wave64 { 0x24 } else { 0x3c }, 0, VCC);
            let p = shader(wave64, &[COMPARE, save, 0xbf88_0001, MOVE, END]);
            let local = structure(&p).unwrap();
            let wide = structure_wide(&p, &HashSet::from([0])).unwrap();
            let LaneExit::Branch { not_taken, .. } = local.exits[0] else {
                panic!()
            };
            let write = &p.blocks[0].insts[1];
            let old = write.write(Reg::S(0)).unwrap();
            let new = write.write(Reg::S(EXEC)).unwrap();
            let exec = wide.masks[&new];
            assert_eq!(wide.masks[&old], Bool::TRUE);
            assert_eq!(local.wave_any[0], Some(false));
            assert_eq!(local.reach[not_taken], local.masks[&new]);
            assert_eq!(local.guards[not_taken][0], None);
            assert_eq!(wide.reach[not_taken], Bool::TRUE);
            assert_eq!(wide.guards[not_taken][0], Some(exec));
            if wave64 {
                let high = write.write(Reg::S(EXEC + 1)).unwrap();
                assert_eq!(wide.mask_bits(new, Some(high)), Some(exec));
                assert_eq!(wide.mask_bits(new, Some(old)), None);
            }
        }
    }

    #[test]
    fn split_exec_preserves_the_high_word_but_cannot_export_the_low_word() {
        let p = shader(true, &[MOVE, unary(3, EXEC + 1, 128), MOVE, END]);
        let st = structure(&p).unwrap();
        let consumer = &p.blocks[0].insts[2];
        let lo = consumer.read(Reg::S(EXEC)).unwrap();
        let hi = consumer.read(Reg::S(EXEC + 1)).unwrap();
        assert_eq!(st.guards[0][0], None);
        assert_eq!(
            st.bools.support(st.guards[0][2].unwrap()),
            [Atom::Opaque(lo, hi)]
        );
        assert_eq!(st.mask_bits(lo, None), None);
        assert_eq!(st.mask_bits(lo, Some(hi)), None);
        assert!(!st.active.contains(&lo));
    }

    #[test]
    fn a_loop_carried_zero_invalidates_an_initially_true_exec_phi() {
        let p = shader(
            false,
            &[
                unary(3, EXEC, 193),
                MOVE,
                unary(3, EXEC, 128),
                0xbf85_fffd, // s_cbranch_scc1 back to MOVE
                END,
            ],
        );
        let st = structure(&p).unwrap();
        let header = &p.blocks[1];
        let phi = header
            .phis
            .iter()
            .find(|phi| phi.reg == Reg::S(EXEC))
            .unwrap();
        assert_eq!(header.preds, [0, 1]);
        assert_eq!(st.phi_masks[&phi.value], [Bool::TRUE, Bool::FALSE]);
        assert_eq!(
            st.bools.support(st.guards[1][0].unwrap()),
            [Atom::Phi(phi.value)]
        );
        assert!(st.active.contains(&phi.value));
    }

    #[test]
    fn kill_scc_keeps_lane_data_distinct_from_quad_liveness() {
        let p = shader(
            false,
            &[
                COMPARE,
                binary(0x0e, 0, VCC, EXEC),
                0xbf84_0001,
                unary(9, EXEC, 0),
                END,
            ],
        );
        let write = &p.blocks[0].insts[1];
        let live = write.write(Reg::S(0)).unwrap();
        let scc = write.write(Reg::Scc).unwrap();
        let lane = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
        let check = |st: Structured, expected| {
            let LaneExit::Branch { when, .. } = st.exits[0] else {
                panic!()
            };
            assert_eq!(
                st.bools.node(when),
                Some((expected, Bool::TRUE, Bool::FALSE))
            );
            assert_eq!(st.bools.support(st.scc_some[&scc]), [Atom::Lane(lane)]);
            assert_eq!(st.wave_any[0], Some(false));
        };
        without_live_quads(|| check(structure(&p).unwrap(), Atom::Lane(lane)));
        check(structure(&p).unwrap(), Atom::QuadLive(live));
    }

    #[test]
    fn mask_comparison_complements_both_the_bit_and_the_wave_reduction() {
        for (test, equal) in [(0xbf06_8000, true), (0xbf07_8000, false)] {
            for (branch, positive) in [(0xbf85_0001, true), (0xbf84_0001, false)] {
                let p = shader(false, &[COMPARE, test | u32::from(VCC), branch, MOVE, END]);
                let st = structure(&p).unwrap();
                let scc = p.blocks[0].insts[1].write(Reg::Scc).unwrap();
                let LaneExit::Branch { when, .. } = st.exits[0] else {
                    panic!()
                };
                let (_, lo, hi) = st.bools.node(when).unwrap();
                assert_eq!(lo == Bool::TRUE, positive == equal);
                assert_ne!(lo, hi);
                assert_eq!(st.wave_any[0], Some(positive != equal));
                assert_eq!(st.scc_some.contains_key(&scc), !equal);
            }
        }
    }

    #[test]
    fn a_stripped_skip_detects_revival_and_escape_of_inactive_lanes() {
        let p = shader(
            false,
            &[
                COMPARE,
                unary(0x3c, 0, VCC),
                0xbf88_0002,
                unary(3, EXEC, 193),
                MOVE,
                MOVE,
                END,
            ],
        );
        let stripped = crate::ir::with_gone(true, || crate::ir::without_skips(&p, false))
            .expect("stripped execz");
        let st = structure(&stripped).unwrap();
        assert!(st.left.contains_key(&0));
        assert!(st.revived.contains(&(1, 1)));
        assert!(st.leaks.contains(&0));
    }

    #[test]
    fn adjacent_scalar_reads_are_not_a_wave64_mask_phi() {
        // The two arms define s3. Each AND reads that phi and a different
        // definition of s2 as separate words, never as the pair s[2:3].
        let p = shader(
            true,
            &[
                0xbf85_0002,
                unary(3, 3, 4),
                0xbf82_0001,
                unary(3, 3, 5),
                unary(3, 2, 129),
                binary(0x0e, 6, 3, 2),
                unary(3, 2, 130),
                binary(0x0e, 7, 2, 3),
                END,
            ],
        );
        let block = p.blocks.last().unwrap();
        let phi = block.phis.iter().find(|p| p.reg == Reg::S(3)).unwrap();
        let first = &block.insts[1];
        let second = &block.insts[3];
        assert_eq!(first.read(Reg::S(3)), Some(phi.value));
        assert_eq!(second.read(Reg::S(3)), Some(phi.value));
        assert_ne!(first.read(Reg::S(2)), second.read(Reg::S(2)));
        let st = structure(&p).expect("two independent 32-bit sources");
        assert!(!st.phi_masks.contains_key(&phi.value));
    }

    #[test]
    fn distinct_wave64_guards_cannot_share_a_low_phi_after_a_high_write() {
        let p = shader(
            true,
            &[
                unary(4, EXEC, 128), // start with no active lanes
                MOVE,
                unary(3, EXEC + 1, 193),
                MOVE,                // enable the upper half
                unary(4, EXEC, 193), // next iteration starts with all lanes active
                0xbf85_fffb,
                END,
            ],
        );
        let body = &p.blocks[1];
        assert_eq!(
            body.insts[0].read(Reg::S(EXEC)),
            body.insts[2].read(Reg::S(EXEC))
        );
        assert_ne!(
            body.insts[0].read(Reg::S(EXEC + 1)),
            body.insts[2].read(Reg::S(EXEC + 1))
        );
        match structure(&p) {
            Ok(st) => assert_ne!(st.guards[1][0], st.guards[1][2]),
            Err(ShaderError::Unsupported { offset, what }) => {
                assert_eq!(offset, body.offset);
                assert_eq!(what, "ambiguous Wave64 mask phi");
            }
            Err(other) => panic!("unexpected failure: {other:?}"),
        }
    }

    #[test]
    fn execnz_fallthrough_does_not_clear_arithmetic_carry() {
        // -1 + 1 writes zero to EXEC and one to SCC. The following select
        // consumes the carry even though the latch did not take its back edge.
        let select = binary(0x0a, EXEC, 193, 128);
        for (writer, is_carry) in [
            (binary(0, EXEC, 193, 129), true),
            (unary(0x3c, 0, 128), false),
        ] {
            let p = shader(
                false,
                &[0xbf80_0000, writer, 0xbf89_fffe, select, MOVE, END],
            );
            let st = structure(&p).unwrap();
            let scc = p.blocks[1].insts[0].write(Reg::Scc).unwrap();
            let exec = p.blocks[2].insts[0].write(Reg::S(EXEC)).unwrap();
            if is_carry {
                assert_ne!(st.masks[&exec], Bool::FALSE);
                assert_eq!(
                    st.bools.node(st.masks[&exec]),
                    Some((Atom::Uniform(scc), Bool::FALSE, Bool::TRUE))
                );
            } else {
                assert_eq!(st.masks[&exec], Bool::FALSE);
            }
        }
    }

    #[test]
    fn count_of_empty_exec_never_forces_scc1() {
        let compare_self = 0x7c00_0100 | (0xc1 << 17); // v_cmp_lt_u32 vcc, v0, v0
        let p = shader(
            false,
            &[
                compare_self,
                unary(0x3c, 0, VCC),
                unary(0x0f, 2, EXEC),
                0xbf85_0001,
                MOVE,
                END,
            ],
        );
        let scc = p.blocks[0].insts[2].write(Reg::Scc).unwrap();
        let cmp = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
        let states =
            [HashSet::new(), HashSet::from([0])].map(|wide| structure_wide(&p, &wide).unwrap());
        let outcomes = states.each_ref().map(|st| match st.exits[0] {
            LaneExit::Branch { when, .. } => when,
            _ => panic!("expected SCC branch"),
        });
        assert_eq!(outcomes, [states[0].masks[&cmp], states[1].masks[&cmp]]);
        for st in states {
            let LaneExit::Branch { when, .. } = st.exits[0] else {
                panic!()
            };
            // The compare is opaque to this pass. Setting its result to
            // false on every lane must make the wave decision false.
            assert_eq!(
                st.bools.node(when),
                Some((Atom::Lane(cmp), Bool::FALSE, Bool::TRUE))
            );
            assert_eq!(st.scc_some[&scc], when);
            assert_eq!(st.wave_any[0], Some(true));
        }
    }

    fn evaluate_lane(table: &Bools, mut root: Bool, assignment: u32) -> bool {
        while let Some((atom, lo, hi)) = table.node(root) {
            let Atom::Lane(Value(i)) = atom else {
                panic!("expected lane literal")
            };
            root = if assignment & (1 << i) == 0 { lo } else { hi };
        }
        root == Bool::TRUE
    }

    #[test]
    fn signed_meets_and_projections_match_exhaustive_truth_tables() {
        let mut table = Bools::new();
        let [x, y, z] = [0, 1, 2].map(|i| table.atom(Atom::Lane(Value(i)), i as usize));
        let mut seen = Meets::default();
        // Enumerate all 256 Boolean functions of three independent lanes.
        for truth in 0u32..256 {
            let mut layer = std::array::from_fn::<_, 8, _>(|i| {
                if truth & (1 << i) != 0 {
                    Bool::TRUE
                } else {
                    Bool::FALSE
                }
            });
            for (bit, var) in [z, y, x].into_iter().enumerate() {
                let distance = 4 >> bit;
                for i in 0..distance {
                    layer[i] = table.ite(var, layer[i + distance], layer[i]);
                }
            }
            let f = layer[0];
            let substituted = table.compose(f, y, z);
            let projected = table.forget_where(f, &|birth| birth == 1);
            let forced = table.given(f, x);
            let value = |a: u32| truth & (1 << a) != 0;
            for a in 0..8 {
                let expected = value(a);
                let signed = [
                    (x, a & 1 != 0),
                    (y, a & 2 != 0),
                    (z, a & 4 != 0),
                    (f, true),
                    (f, true),
                ];
                assert_eq!(table.meet_seen(&signed, &mut seen), expected);
                assert_eq!(
                    evaluate_lane(&table, substituted, a),
                    value((a & !2) | ((a & 4) >> 1))
                );
                assert_eq!(
                    evaluate_lane(&table, projected, a),
                    expected || value(a ^ 2)
                );
                assert_eq!(evaluate_lane(&table, forced, a), value(a | 1));
            }
            assert!(!table.meet_seen(&[(f, true), (f, false)], &mut seen));
        }
    }

    #[test]
    fn an_unfinished_meet_cannot_certify_a_contradiction() {
        let mut table = Bools::new();
        let a = table.atom(Atom::Lane(Value(0)), 0);
        let b = table.atom(Atom::Lane(Value(1)), 1);
        let different = table.xor(a, b);
        let conditions = [(a, true), (b, true), (different, true)];
        let mut seen = Meets::default();
        assert!(table.meet_within(&conditions, 1, &mut seen));
        assert!(seen.unsat.is_empty());
        assert!(!table.meet_seen(&conditions, &mut seen));
        assert!(!seen.unsat.is_empty());
        assert!(table.meet_within(&conditions, 0, &mut seen));
        assert!(!table.meet_within(&[(Bool::TRUE, false)], 0, &mut seen));
    }

    #[test]
    fn deep_decision_chains_use_bounded_native_stack() {
        let mut table = Bools::new();
        let mut all = Bool::TRUE;
        for i in 0..8192 {
            table.atom(Atom::Lane(Value(i)), i as usize);
        }
        for i in (0..8192).rev() {
            all = table.mk(i, Bool::FALSE, all);
        }
        let inverse = table.not(all);
        assert_eq!(table.not(inverse), all);
        assert!(table.meet(&[(all, true)]));
        assert!(!table.meet(&[(all, true), (inverse, true)]));
        assert_eq!(table.forget_where(all, &|_| true), Bool::TRUE);
        assert!(!table.overflowed());
    }

    #[test]
    fn scalar_gate_polarities_agree_with_bitwise_operations() {
        let mut table = Bools::new();
        let x = table.atom(Atom::Lane(Value(0)), 0);
        let y = table.atom(Atom::Lane(Value(1)), 0);
        for (gate, truth) in [
            ("and", 0b1000),
            ("andn1", 0b0100),
            ("andn2", 0b0010),
            ("or", 0b1110),
            ("orn1", 0b1101),
            ("orn2", 0b1011),
            ("xor", 0b0110),
            ("nand", 0b0111),
            ("nor", 0b0001),
            ("xnor", 0b1001),
        ] {
            let result = Gate::apply(&mut table, gate, x, y).unwrap();
            for a in 0..4 {
                assert_eq!(
                    evaluate_lane(&table, result, a),
                    truth & (1 << a) != 0,
                    "{gate} {a}"
                );
            }
        }
        assert_eq!(Gate::apply(&mut table, "add", x, y), None);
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
