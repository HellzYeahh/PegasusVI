//! Wave ORs that only steer a loop over each lane's own bits.
//!
//! The title's light loops are "scalarised": the lanes' light masks are ORed over the wave and
//! the wave walks the set bits of the result together, each lane working only where its own
//! mask has the bit:
//!
//! ```text
//! merged = WaveActiveBitOr(mask);            // over the lanes that run
//! while (merged != 0) {
//!     bit = firstbitlow(merged);
//!     if (mask & (1 << bit)) { ... }         // the body
//!     merged ^= 1 << bit;
//! }
//! ```
//!
//! A console wave64 program in two host waves of 32 cannot exchange the halves' ORs where not
//! every lane runs (a group barrier must be reached by every thread). It does not have to: as
//! one thread runs it, the loop visits the bits of `merged` in rising order and does something
//! only at the bits of the thread's own mask, so any `merged` that holds the thread's own bits
//! gives that thread the same run. The host wave's own OR is such a value.
//!
//! That holds only if the OR is used for nothing else, and if a round of the loop at a bit the
//! thread does not have leaves nothing behind. [`find`] proves both for each wave OR, with no
//! instruction sequence taken on trust:
//!
//! - the OR and what derives from it as "the bits still to visit" (copies, the loop's join, the
//!   first-lane read of it, the set less the visited bit) are read only by the loop's own
//!   steps: the test for an empty set, the lowest set bit, the removal of that bit, the test
//!   that ends the loop;
//! - the lane's test is its own bit of the very value that was ORed, and "the body" is what a
//!   lane only reaches with that test true in the same round;
//! - outside the body the loop has no side effect and no cross-lane step, writes nothing that
//!   is read after the loop or carried into a later round, and is left only by the test for
//!   "no bits left";
//! - no lane mask that depends on the test is used outside the round that made it.
//!
//! Anything else is refused there as before ("a wave reduction where not every lane runs") and
//! left to the forms of the program in which every lane runs that code (`emit`'s retries: the
//! skips left out, the branches around it taken wave-wide), where the halves do exchange.

use std::collections::{HashMap, HashSet};

use super::wave::{self, Op, Shape};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value};
use crate::structure::{Atom, Bool, Bools, LaneExit, Structured};

type Why = &'static str;

const USED: Why = "a wave OR used as data";
const NO_LOOP: Why = "a wave OR that steers no loop over its bits";
const SHAPE: Why = "a loop over a wave OR's bits of another shape";
const TEST: Why = "a loop over a wave OR's bits whose lanes do not test their own bit";
const LEAVES: Why = "a value of a round over a wave OR's bits that outlives the round";
const EFFECT: Why = "an effect in a loop over a wave OR's bits outside the lanes' own bits";
const CROSS: Why = "a cross-lane step in a loop over a wave OR's bits outside the lanes' own bits";
const EXIT: Why = "a loop over a wave OR's bits left another way";
const STALE: Why = "a lane's own-bit test used outside its round";
const MASK: Why = "a wave OR over a mask a running lane may be outside";

/// What [`find`] proved.
#[derive(Debug, Default)]
pub(super) struct OwnBits {
    /// Wave ORs (the values their sections leave) a host wave may take over its own lanes.
    pub totals: HashSet<Value>,
    /// VGPR values of those loops that every lane of a host wave holds alike (the bits still
    /// to visit): a first-lane read of one is the lane's own value.
    pub alike: HashSet<Value>,
}

type Site = (usize, usize);
type Failure = (usize, Why);

#[derive(Default)]
struct Uses {
    readers: Vec<Site>,
    joins: Vec<Site>,
}

#[derive(Default)]
struct Trace {
    remaining: HashSet<Value>,
    steps: HashSet<Site>,
    alike: Vec<Value>,
}

struct Ctx<'a> {
    p: &'a Program,
    st: &'a Structured,
    users: HashMap<Value, Uses>,
    def: HashMap<Value, Site>,
    idom: Vec<usize>,
    rank: Vec<usize>,
    sections: &'a [HashMap<usize, wave::Section>],
}

/// Structured masks account for EXEC. Only guarded writes depend on an
/// implicit old VGPR, whereas explicit sources count under every guard.
fn used<'a>(
    p: &'a Program,
    st: &Structured,
    b: usize,
    i: usize,
) -> impl Iterator<Item = Value> + 'a {
    let inst = &p.blocks[b].insts[i];
    let operands = match st.guards[b][i] {
        None if inst.reads.iter().any(|&(reg, _)| matches!(reg, Reg::V(_))) => {
            Some(crate::ir::operand_reads(p, inst))
        }
        _ => None,
    };
    inst.reads.iter().filter_map(move |&(r, v)| match r {
        Reg::S(c) if c == EXEC || c == EXEC + 1 => None,
        Reg::V(_) if operands.as_ref().is_some_and(|ops| !ops.contains(&r)) => None,
        _ => Some(v),
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arg {
    Val(Value),
    K(u32),
}

fn args(inst: &Inst) -> Option<&[Operand]> {
    match &inst.fields {
        Fields::Sop { src, .. } => Some(src),
        Fields::Valu(v) if v.dpp.is_none() && wave::unmodified_math(v) => Some(&v.src),
        _ => None,
    }
}

fn arg(inst: &Inst, op: Operand) -> Option<Arg> {
    match op {
        Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)).map(Arg::Val),
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).map(Arg::Val),
        _ => wave::immediate(op).map(Arg::K),
    }
}

fn pair(inst: &Inst) -> Option<(Arg, Arg)> {
    let &[a, b] = args(inst)? else { return None };
    Some((arg(inst, a)?, arg(inst, b)?))
}

fn other(inst: &Inst, value: Value) -> Option<Arg> {
    let (a, b) = pair(inst)?;
    if a == Arg::Val(value) {
        Some(b)
    } else {
        (b == Arg::Val(value)).then_some(a)
    }
}

/// The scalar (not SCC) or vector dword an instruction writes, if it writes one.
fn result(inst: &Inst) -> Option<Value> {
    let mut data = None;
    for &(reg, value) in &inst.writes {
        if reg != Reg::Scc && data.replace(value).is_some() {
            return None;
        }
    }
    data
}

enum GuardRule<'a> {
    Requires(Atom),
    Independent(&'a HashSet<Atom>),
}

// Both proofs are universal over the two children of a decision. Cache
// subgraphs per rule, including shared tails of distinct guards and masks.
fn guard_checker<'a>(bools: &'a Bools, rule: GuardRule<'a>) -> impl FnMut(Bool) -> bool + 'a {
    let mut solved = HashMap::new();
    let mut pending = Vec::new();
    move |mut b| {
        let known = |b, solved: &HashMap<Bool, bool>| match b {
            Bool::FALSE => Some(true),
            Bool::TRUE => Some(matches!(rule, GuardRule::Independent(_))),
            _ => solved.get(&b).copied(),
        };
        if let Some(ok) = known(b, &solved) {
            return ok;
        }
        loop {
            let (atom, lo, hi) = bools.node(b).expect("nonterminal guard");
            let ok = match rule {
                // In an ordered BDD the tested atom cannot occur again below it.
                GuardRule::Requires(a) if atom == a => lo == Bool::FALSE,
                GuardRule::Independent(deps) if deps.contains(&atom) => false,
                _ => match (known(lo, &solved), known(hi, &solved)) {
                    (Some(false), _) | (_, Some(false)) => false,
                    (Some(true), Some(true)) => true,
                    (left, _) => {
                        pending.push(b);
                        b = if left.is_none() { lo } else { hi };
                        continue;
                    }
                },
            };
            solved.insert(b, ok);
            let Some(parent) = pending.pop() else {
                return ok;
            };
            b = parent;
        }
    }
}

impl<'a> Ctx<'a> {
    fn new(
        p: &'a Program,
        st: &'a Structured,
        sections: &'a [HashMap<usize, wave::Section>],
    ) -> Self {
        let mut users = HashMap::<Value, Uses>::new();
        let mut def = HashMap::new();
        let mut pending = HashMap::new();
        for (block_id, block) in p.blocks.iter().enumerate() {
            pending.extend(block.phis.iter().map(|phi| (phi.value, &phi.args)));
            for (pos, instruction) in block.insts.iter().enumerate() {
                let site = (block_id, pos);
                for value in used(p, st, block_id, pos) {
                    let reads = &mut users.entry(value).or_default().readers;
                    if reads.last() != Some(&site) {
                        reads.push(site);
                    }
                }
                def.extend(instruction.writes.iter().map(|&(_, value)| (value, site)));
            }
        }
        // Walk backwards from instruction operands. Removing a visited phi
        // handles cycles and leaves precisely the dead joins in pending.
        let mut work: Vec<_> = users.keys().filter_map(|v| pending.remove(v)).collect();
        while let Some(inputs) = work.pop() {
            work.extend(inputs.iter().filter_map(|v| pending.remove(v)));
        }
        for (b, block) in p.blocks.iter().enumerate() {
            for (k, phi) in block.phis.iter().enumerate() {
                if pending.contains_key(&phi.value) {
                    continue;
                }
                for &input in &phi.args {
                    let joins = &mut users.entry(input).or_default().joins;
                    if joins.last() != Some(&(b, k)) {
                        joins.push((b, k));
                    }
                }
            }
        }
        let super::DomTree { rank, idom, .. } = super::DomTree::build(&p.blocks);
        Self {
            p,
            st,
            users,
            def,
            idom,
            rank,
            sections,
        }
    }

    fn inst(&self, u: (usize, usize)) -> &Inst {
        &self.p.blocks[u.0].insts[u.1]
    }

    fn at(&self, u: (usize, usize)) -> usize {
        self.inst(u).machine.offset
    }

    // Strict dominators precede their descendants in reverse postorder.
    // Stop as soon as the chain reaches or passes the candidate's rank.
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        let limit = self.rank.get(a).copied().unwrap_or(usize::MAX);
        while let Some(&r) = self.rank.get(b)
            && r != usize::MAX
            && r > limit
        {
            b = self.idom[b];
        }
        a == b
    }

    fn readers(&self, v: Value) -> &[Site] {
        self.users.get(&v).map_or(&[], |u| &u.readers)
    }

    fn joins(&self, v: Value) -> &[Site] {
        self.users.get(&v).map_or(&[], |u| &u.joins)
    }

    // Grow backwards from every latch, stopping at the header (including
    // single-block loops where the header is its own latch).
    fn natural_loop(&self, h: usize) -> Option<Vec<bool>> {
        let mut todo: Vec<_> = self.p.blocks[h]
            .preds
            .iter()
            .copied()
            .filter(|&pred| self.dominates(h, pred))
            .collect();
        if todo.is_empty() {
            return None;
        }
        let mut inside = vec![false; self.p.blocks.len()];
        inside[h] = true;
        while let Some(b) = todo.pop() {
            if !std::mem::replace(&mut inside[b], true) {
                todo.extend_from_slice(&self.p.blocks[b].preds);
            }
        }
        Some(inside)
    }

    // Normalize both comparison and branch polarity to (nonempty, empty).
    // A dead SCC is harmless, but it cannot establish an exit.
    fn branch(
        &self,
        (scc, nonzero): (Value, bool),
        offset: usize,
    ) -> Result<Option<(Site, usize, usize)>, Failure> {
        let bad = (offset, USED);
        if !self.joins(scc).is_empty() {
            return Err(bad);
        }
        let u = match self.readers(scc) {
            [] => return Ok(None),
            &[u] => u,
            _ => return Err(bad),
        };
        let block = &self.p.blocks[u.0];
        let Exit::Branch { taken, not_taken } = block.exit else {
            return Err(bad);
        };
        if u.1 + 1 != block.insts.len() {
            return Err(bad);
        }
        let on_set = match self.inst(u).name() {
            "s_cbranch_scc1" => true,
            "s_cbranch_scc0" => false,
            _ => return Err(bad),
        };
        Ok(Some(if on_set == nonzero {
            (u, taken, not_taken)
        } else {
            (u, not_taken, taken)
        }))
    }

    // Both the initial total and the updated set may reach the loop phi
    // through one unguarded move. Neither copy can escape as data.
    fn copies(
        &self,
        value: Value,
        initial: bool,
        trace: &mut Trace,
        tests: &mut Vec<(Value, bool)>,
    ) -> Result<Vec<Value>, Failure> {
        let mut values = vec![value];
        trace.remaining.insert(value);
        for &u in self.readers(value) {
            let inst = self.inst(u);
            let name = inst.name();
            if matches!(
                name,
                "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_i32" | "s_cmp_lg_i32"
            ) && other(inst, value) == Some(Arg::K(0))
                && (!initial || tests.is_empty())
                && let Some(scc) = inst.write(Reg::Scc)
            {
                tests.push((scc, name.contains("_lg_")));
                trace.remaining.insert(scc);
            } else if matches!(name, "v_mov_b32" | "s_mov_b32")
                && matches!(args(inst), Some(&[op]) if arg(inst, op) == Some(Arg::Val(value)))
                && self.st.guards[u.0][u.1].is_none()
                && let Some(copy) = result(inst)
            {
                values.push(copy);
                trace.remaining.insert(copy);
                if matches!(inst.writes[0].0, Reg::V(_)) {
                    trace.alike.push(copy);
                }
            } else {
                return Err((self.at(u), USED));
            }
            trace.steps.insert(u);
        }
        for &copy in &values[1..] {
            if let Some(&u) = self.readers(copy).first() {
                return Err((self.at(u), USED));
            }
        }
        Ok(values)
    }

    // The removed bit must come from the current set's first set bit.
    // Some encodings explicitly mask the shift count down to five bits.
    fn lowest_bit(&self, bit: Value, idx: Value, inside: &[bool]) -> bool {
        let Some(&site) = self.def.get(&bit) else {
            return false;
        };
        let shift = self.inst(site);
        if !inside[site.0] || shift.name() != "s_lshl_b32" {
            return false;
        }
        let Some((Arg::K(1), Arg::Val(amount))) = pair(shift) else {
            return false;
        };
        amount == idx
            || self.def.get(&amount).is_some_and(|&u| {
                let inst = self.inst(u);
                inst.name() == "s_and_b32" && other(inst, idx) == Some(Arg::K(31))
            })
    }

    // Match the emitter's effect rules first. DS permutes and swizzles
    // are reads, but still depend on which lanes took part in this round.
    fn hazard(&self, b: usize, i: usize) -> Option<Why> {
        let inst = self.inst((b, i));
        let op = inst.name();
        if matches!(op, "s_barrier" | "s_sendmsg" | "s_sendmsghalt")
            || op.contains("store")
            || op.contains("atomic")
        {
            return Some(EFFECT);
        }
        let shuffle = op.starts_with("ds_swizzle") || op.contains("permute");
        match &inst.fields {
            Fields::Exp { .. } => return Some(EFFECT),
            Fields::Flat { .. } if !op.starts_with("global_load_") => return Some(EFFECT),
            Fields::Ds { .. } if !shuffle && !op.starts_with("ds_read") => return Some(EFFECT),
            Fields::Valu(v) if v.dpp.is_some() => return Some(CROSS),
            _ => {}
        }
        (shuffle
            || op.contains("lane")
            || op.starts_with("v_mbcnt")
            || super::lower::reads_mask_as_data(self.st, inst)
            || self.sections[b]
                .iter()
                .any(|(&start, s)| (start..=s.end).contains(&i)))
        .then_some(CROSS)
    }

    /// One wave OR of x. A successful trace certifies both the traversal
    /// of its bits and the lifetime of every value outside the guarded body.
    fn site(&self, sb: usize, t: Value, x: Value, mask: Value) -> Result<Vec<Value>, Failure> {
        let (p, st) = (self.p, self.st);
        let n = p.blocks.len();
        let here = p.blocks[sb].offset;
        let &mb = st.masks.get(&mask).ok_or((here, MASK))?;
        if st.bools.meet(&[(st.reach[sb], true), (mb, false)]) {
            return Err((here, MASK));
        }

        let mut trace = Trace::default();
        let mut entry = Vec::new();
        let init = self.copies(t, true, &mut trace, &mut entry)?;
        let mut joins = init.iter().flat_map(|&v| self.joins(v));
        let &(h, k) = joins.next().ok_or((here, NO_LOOP))?;
        if let Some(&(b, _)) = joins.find(|&&j| j != (h, k)) {
            return Err((p.blocks[b].offset, USED));
        }
        let header = &p.blocks[h];
        let head = header.offset;
        let phi = &header.phis[k];
        let lp = self
            .natural_loop(h)
            .filter(|members| !members[sb])
            .ok_or((head, NO_LOOP))?;

        let r = phi.value;
        trace.remaining.insert(r);
        let cur = match phi.reg {
            Reg::S(_) | Reg::Scc => r,
            Reg::V(_) => {
                let &[u] = self.readers(r) else {
                    return Err((head, USED));
                };
                let read = self.inst(u);
                if !lp[u.0]
                    || read.name() != "v_readfirstlane_b32"
                    || !matches!(args(read), Some([_]))
                {
                    return Err((self.at(u), USED));
                }
                let scalar = result(read).ok_or((self.at(u), SHAPE))?;
                if !self.joins(r).is_empty() || !self.joins(scalar).is_empty() {
                    return Err((head, USED));
                }
                trace.alike.push(r);
                trace.steps.insert(u);
                trace.remaining.insert(scalar);
                scalar
            }
        };

        let mut index = None;
        let mut update = None;
        let mut more = Vec::new();
        let mut compared = Vec::new();
        for &u in self.readers(cur) {
            let inst = self.inst(u);
            let bad = (inst.machine.offset, USED);
            match (lp[u.0], inst.name()) {
                (true, "s_ff1_i32_b32")
                    if index.is_none()
                        && matches!(args(inst), Some(&[op]) if arg(inst, op) == Some(Arg::Val(cur))) =>
                {
                    index = result(inst);
                }
                (true, "s_xor_b32" | "s_andn2_b32") if update.is_none() => {
                    let Some(Arg::Val(bit)) = other(inst, cur) else {
                        return Err(bad);
                    };
                    if bit == cur
                        || (inst.name() == "s_andn2_b32"
                            && pair(inst) != Some((Arg::Val(cur), Arg::Val(bit))))
                    {
                        return Err(bad);
                    }
                    update = Some((result(inst).ok_or((self.at(u), SHAPE))?, bit));
                    if let Some(scc) = inst.write(Reg::Scc) {
                        more.push((scc, true));
                        trace.remaining.insert(scc);
                    }
                }
                (true, "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_i32" | "s_cmp_lg_i32") => {
                    let (Some(Arg::Val(bit)), Some(scc)) = (other(inst, cur), inst.write(Reg::Scc))
                    else {
                        return Err(bad);
                    };
                    compared.push(bit);
                    more.push((scc, inst.name().contains("_lg_")));
                    trace.remaining.insert(scc);
                }
                _ => return Err(bad),
            }
            trace.steps.insert(u);
        }
        let (Some(idx), Some((nx, bit))) = (index, update) else {
            return Err((head, SHAPE));
        };
        if compared.iter().any(|&v| v != bit) || !self.lowest_bit(bit, idx, &lp) {
            return Err((head, SHAPE));
        }
        let next = self.copies(nx, false, &mut trace, &mut more)?;
        if next
            .iter()
            .flat_map(|&v| self.joins(v))
            .any(|&j| j != (h, k))
        {
            return Err((head, USED));
        }
        if header.preds.len() != phi.args.len()
            || header.preds.iter().zip(&phi.args).any(|(&pred, v)| {
                let allowed = if lp[pred] { &next } else { &init };
                !allowed.contains(v)
            })
        {
            return Err((head, SHAPE));
        }

        let mut exit_sources = vec![false; n];
        for test in more {
            let Some((u, on, out)) = self.branch(test, head)? else {
                continue;
            };
            if lp[u.0] && lp[on] && !lp[out] {
                trace.steps.insert(u);
                exit_sources[u.0] = true;
            } else {
                return Err((self.at(u), SHAPE));
            }
        }
        if !exit_sources.contains(&true) {
            return Err((head, SHAPE));
        }

        // An optional empty-set bypass may skip a preheader region. Its
        // only way out on a nonempty input must be the loop header.
        let mut preheader = None;
        if let Some(&test) = entry.first()
            && let Some((u, some, none)) = self.branch(test, here)?
        {
            if none == some || lp[u.0] {
                return Err((self.at(u), SHAPE));
            }
            trace.steps.insert(u);
            if some != h {
                if p.blocks[some].preds != [u.0] || !self.dominates(some, h) {
                    return Err((self.at(u), SHAPE));
                }
                let region: Vec<_> = (0..n)
                    .map(|b| self.dominates(some, b) && !self.dominates(h, b))
                    .collect();
                for (block, &inside) in p.blocks.iter().zip(&region) {
                    if inside
                        && (matches!(block.exit, Exit::End | Exit::Indirect)
                            || block.exit.successors().any(|s| !region[s] && s != h))
                    {
                        return Err((block.offset, SHAPE));
                    }
                }
                preheader = Some(region);
            }
        }
        let in_region = |b: usize| lp[b] || preheader.as_ref().is_some_and(|pre| pre[b]);
        // Every written dword of an admitted comparison supplies a lane atom.
        let mut tests = Vec::new();
        let mut pending = Vec::new();
        let masked_bits = self.readers(bit).iter().filter_map(|&u| {
            let inst = self.inst(u);
            if inst.name() == "v_and_b32"
                && other(inst, bit) == Some(Arg::Val(x))
                && st.guards[u.0][u.1].is_none()
            {
                result(inst)
            } else {
                None
            }
        });
        for y in masked_bits {
            for &c in self.readers(y).iter().filter(|c| lp[c.0]) {
                let ci = self.inst(c);
                if !matches!(
                    ci.name(),
                    "v_cmp_ne_u32"
                        | "v_cmpx_ne_u32"
                        | "v_cmp_lg_u32"
                        | "v_cmpx_lg_u32"
                        | "v_cmp_ne_i32"
                        | "v_cmpx_ne_i32"
                        | "v_cmp_lg_i32"
                        | "v_cmpx_lg_i32"
                ) || other(ci, y) != Some(Arg::K(0))
                {
                    continue;
                }
                for &(_, value) in &ci.writes {
                    let atom = Atom::Lane(value);
                    pending.push(atom);
                    tests.push((c, guard_checker(&st.bools, GuardRule::Requires(atom))));
                }
            }
        }
        if pending.is_empty() {
            return Err((head, TEST));
        }
        // Whole blocks may be guarded. Within a test block itself only
        // instructions strictly after the comparison can use its result.
        let mut guarded = |b, i: Option<usize>, condition| {
            tests.iter_mut().any(|(site, implies)| {
                let (tb, ti) = *site;
                let after = if b == tb {
                    i.is_some_and(|i| i > ti)
                } else {
                    self.dominates(tb, b)
                };
                after && implies(condition)
            })
        };
        let body: Vec<_> = (0..n)
            .map(|b| lp[b] && guarded(b, None, st.reach[b]))
            .collect();
        for (b, block) in p.blocks.iter().enumerate() {
            if body[b] || !in_region(b) {
                continue;
            }
            for (i, inst) in block.insts.iter().enumerate() {
                if lp[b] && st.guards[b][i].is_some_and(|g| guarded(b, Some(i), g)) {
                    continue;
                }
                let at = inst.machine.offset;
                let escapes = inst.writes.iter().any(|&(reg, w)| {
                    if trace.remaining.contains(&w)
                        || st.masks.contains_key(&w)
                        || st.highs.contains_key(&w)
                        || matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1)
                    {
                        return false;
                    }
                    self.readers(w).iter().any(|&(b, _)| !in_region(b))
                        || self.joins(w).iter().any(|&(b, _)| !body[b])
                });
                if escapes {
                    return Err((at, LEAVES));
                }
                if trace.steps.contains(&(b, i)) {
                    continue;
                }
                if let Some(reason) = self.hazard(b, i) {
                    return Err((at, reason));
                }
                if used(p, st, b, i).any(|v| trace.remaining.contains(&v)) {
                    return Err((at, USED));
                }
            }
            if lp[b]
                && (matches!(block.exit, Exit::End | Exit::Indirect)
                    || (!exit_sources[b] && block.exit.successors().any(|s| !lp[s])))
            {
                return Err((block.offset, EXIT));
            }
        }

        // Test-dependent masks may flow through cycles of joins. Propagate
        // once per affected atom, even if several incoming edges share it.
        let mut dependents = HashMap::<Atom, Vec<Atom>>::new();
        for (&id, inputs) in &st.phi_masks {
            for &edge in inputs {
                for atom in st.bools.support(edge) {
                    dependents.entry(atom).or_default().push(Atom::Phi(id));
                }
            }
        }
        let mut dep = HashSet::new();
        while let Some(atom) = pending.pop() {
            if dep.insert(atom)
                && let Some(next) = dependents.get(&atom)
            {
                pending.extend_from_slice(next);
            }
        }
        let mut independent = guard_checker(&st.bools, GuardRule::Independent(&dep));
        for (b, block) in p.blocks.iter().enumerate() {
            if lp[b] && tests.iter().any(|&((tb, _), _)| self.dominates(tb, b)) {
                continue;
            }
            let branch = match st.exits[b] {
                LaneExit::Branch { when, .. } => Some(when),
                _ => None,
            };
            if !st.guards[b]
                .iter()
                .flatten()
                .copied()
                .chain(branch)
                .all(&mut independent)
            {
                return Err((block.offset, STALE));
            }
        }
        let stale_mask = st.masks.iter().any(|(&value, &condition)| {
            !independent(condition)
                && self
                    .readers(value)
                    .iter()
                    .chain(self.joins(value))
                    .any(|&(b, _)| !lp[b])
        });
        if stale_mask {
            return Err((head, STALE));
        }
        Ok(trace.alike)
    }
}

/// Collects wave-OR totals in `prog` that solely drive per-lane bit loops.
pub(super) fn find(prog: &Program, structured: &Structured) -> OwnBits {
    let mut found = OwnBits::default();
    let mut analysis: Option<Ctx> = None;
    let sections: Vec<_> = (0..prog.blocks.len())
        .map(|b| wave::sections(prog, b))
        .collect();
    for (blk, block_sections) in sections.iter().enumerate() {
        let mut section_starts: Vec<usize> = block_sections.keys().copied().collect();
        section_starts.sort_unstable();
        for start_idx in section_starts {
            let section = &block_sections[&start_idx];
            let mut outputs: Vec<(Value, Shape)> =
                section.shapes.iter().map(|(&val, &sh)| (val, sh)).collect();
            outputs.sort_unstable_by_key(|(val, _)| val.0);
            for (total_val, shape) in outputs {
                let Shape::Active(Op::Or, src_val, mask_val, 0) = shape else {
                    continue;
                };
                let ctx = analysis.get_or_insert_with(|| Ctx::new(prog, structured, &sections));
                if ctx.joins(total_val).is_empty()
                    && ctx
                        .readers(total_val)
                        .iter()
                        .all(|&(b, i)| b == blk && start_idx < i && i < section.end)
                {
                    continue;
                }
                if let Ok(matching) = ctx.site(blk, total_val, src_val, mask_val) {
                    found.totals.insert(total_val);
                    found.alike.extend(matching);
                }
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    // Mask v0 with saved EXEC, reduce by XOR-distance partners, exchange rows,
    // and on Wave64 join the two 32-lane totals. Only s4 leaves the section.
    fn loop_program(wide: bool, clear: u32, vector: bool) -> (Program, Structured) {
        let mut words: Vec<u32> = vec![
            if wide { 0xbeea_25c1 } else { 0xbeea_3dc1 },
            0x0202_0080, // v_cndmask_b32 v1, 0, v0, vcc
        ];
        for stride in [1, 2, 4, 8] {
            words.extend([0x3802_02fa, 0xff01_6001 | (stride << 8)]);
        }
        words.extend([
            0xd778_0802, // fetch-inactive at full EXEC
            0x0201_0101, // v_permlanex16_b32 v2, v1, 0, 0
            0x3802_0302, // v_or_b32 v1, v2, v1
        ]);
        if wide {
            words.extend([
                0xd760_0002,
                0x0001_0101, // s2 = v1[0]
                0xd760_0003,
                0x0001_4101, // s3 = v1[32]
                0x7e04_0202,
                0x3802_0403, // v1 = s2 | s3
            ]);
        }
        words.extend([
            0xd760_0004,
            0x0001_0101, // s4 = v1[0]
            if wide { 0xbefe_046a } else { 0xbefe_036a },
        ]);
        if vector {
            words.extend([
                0xbf06_8004,
                0xbf85_0009, // skip the loop when s4 is empty
                0x7e08_0204, // v4 = s4
                0x7e08_0504, // loop: s4 = readfirstlane(v4)
            ]);
        }
        words.extend([
            0xbe85_1304, // s5 = ff1(s4)
            0x8f06_0581, // s6 = 1 << s5
            0x3606_0006, // v3 = s6 & v0
            0x7d8a_0680, // vcc = 0 != v3
            clear,       // s4 = s4 ^ s6 or s4 & !s6
        ]);
        if vector {
            words.extend([0x7e08_0204, 0xbf85_fff8]); // carry v4 around the loop
        } else {
            words.push(0xbf85_fffa);
        }
        words.push(0xbf81_0000);
        let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let p = crate::ir::build(&bytes, wide, 8).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        (p, st)
    }

    #[test]
    fn proof_checks_guard_order_and_mask_lifetime() {
        let (mut p, mut st) = loop_program(false, 0x8904_0604, false);
        let cmp = p.blocks[1].insts[3].write(Reg::S(crate::ir::VCC)).unwrap();
        let test = st.masks[&cmp];
        let LaneExit::Branch { when, .. } = st.exits[1] else {
            unreachable!()
        };
        let both = st.bools.and(when, test);
        let either = st.bools.or(when, test);
        let check = |p: &Program, st: &Structured| {
            let sections: Vec<_> = (0..p.blocks.len()).map(|b| wave::sections(p, b)).collect();
            let total = p.blocks[0]
                .insts
                .iter()
                .find_map(|i| i.write(Reg::S(4)))
                .unwrap();
            let Shape::Active(Op::Or, x, mask, 0) = sections[0][&0].shapes[&total] else {
                unreachable!()
            };
            Ctx::new(p, st, &sections).site(0, total, x, mask)
        };

        // A swizzle may only run under a condition implying the earlier lane test.
        let words = [0xd8d4_0000u32, 0x0700_0000, 0xbf81_0000];
        let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let mut extra = crate::ir::build(&bytes, false, 8).unwrap();
        let mut swizzle = extra.blocks[0].insts.remove(0);
        assert_eq!(swizzle.name(), "ds_swizzle_b32");
        swizzle.writes.clear();
        swizzle.reads.clear();
        p.blocks[1].insts.insert(4, swizzle);
        st.guards[1].insert(4, Some(either));
        assert_eq!(check(&p, &st), Err((0, CROSS)));
        st.guards[1][4] = Some(both);
        assert!(check(&p, &st).is_ok());
        p.blocks[1].insts.swap(3, 4);
        st.guards[1].swap(3, 4);
        assert_eq!(check(&p, &st), Err((0, CROSS)));
        p.blocks[1].insts.swap(3, 4);
        st.guards[1].swap(3, 4);

        // A stale branch is diagnosed at the branch before escaping mask data at the header.
        p.blocks[2].insts[0]
            .reads
            .push((Reg::S(crate::ir::VCC), cmp));
        assert_eq!(check(&p, &st), Err((p.blocks[1].offset, STALE)));
        st.exits[2] = LaneExit::Branch {
            when: either,
            taken: 0,
            not_taken: 1,
        };
        assert_eq!(check(&p, &st), Err((p.blocks[2].offset, STALE)));
    }

    #[test]
    fn only_the_own_bit_loop_can_skip_exchange() {
        for wide in [false, true] {
            for clear in [0x8904_0604, 0x8a04_0604] {
                let (p, st) = loop_program(wide, clear, true);
                let proven = find(&p, &st);
                assert_eq!(proven.totals.len(), 1);
                assert_eq!(proven.alike.len(), 3); // entry copy, phi and latch copy

                let (mut p, mut st) = loop_program(wide, clear, false);
                let total = p.blocks[0]
                    .insts
                    .iter()
                    .find_map(|i| i.write(Reg::S(4)))
                    .unwrap();
                assert_eq!(find(&p, &st).totals, HashSet::from([total]));
                st.guards[1][2] = Some(Bool::TRUE);
                assert!(find(&p, &st).totals.is_empty());
                st.guards[1][2] = None;
                let cmp = p.blocks[1].insts[3].write(Reg::S(crate::ir::VCC)).unwrap();
                st.guards[2][0] = Some(st.masks[&cmp]);
                assert!(find(&p, &st).totals.is_empty(), "a stale guard escaped");
                st.guards[2][0] = None;
                // Invert the continuation condition.
                p.blocks[1].insts.last_mut().unwrap().machine.opcode = 4;
                assert!(find(&p, &st).totals.is_empty());
            }
            let (p, st) = loop_program(wide, 0x8a04_0406, false); // reversed ANDN2
            assert!(find(&p, &st).totals.is_empty());
        }
    }
}
