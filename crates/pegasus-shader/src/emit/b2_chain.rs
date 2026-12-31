//! Spare VGPR lifetimes and committed state for sequential inline ray queries.
//!
//! A symmetric pair is the original catalog contract. A self-linked leader
//! and its followers are one explicit chain. The recognizer proves ownership,
//! the planner checks ordering and storage, and the lane audit still checks
//! every individual candidate body and each committed load.

use super::sites::{COMMITTED_FIELDS, FIELD_REGS, Meaning, POS_REGS, SPARES, Site, Synthetic};
use crate::ir::{self, Program, Reg};
use std::collections::HashMap;

// Keep the original proceed, candidate, counter and cap offsets. Chain fields
// start after the entire scratch bank. Legacy markers always use spare+6 or
// an earlier pair's bank, so the two layouts are unambiguous on decode.
const HIT: u8 = FIELD_REGS;
const RAY_T: u8 = HIT + 1;
const KIND: u8 = RAY_T + 1;
const I: u8 = KIND + 1;
const J: u8 = I + 1;
const CAP: u8 = J + 1;
const COUNT: u8 = CAP + 1;
const STATE: u8 = COUNT + 1;
const WIDTH: u8 = SPARES + STATE;

impl Synthetic {
    pub(super) fn chained(self) -> bool {
        self.fields.checked_sub(self.spare) == Some(SPARES)
    }

    pub(super) fn state(self) -> impl Iterator<Item = Reg> {
        let n = if self.chained() { STATE } else { FIELD_REGS };
        (0..n).map(move |i| Reg::V(self.fields + i))
    }

    pub(super) fn init_regs(self) -> impl Iterator<Item = Reg> {
        let n = if self.chained() { WIDTH } else { SPARES };
        (0..n).map(move |i| Reg::V(self.spare + i))
    }
}

/// The sole initialization is placed before every member and every field
/// read, even when control flow skips the first walk entirely.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Bank {
    pub spare: u8,
    pub fields: u8,
    pub init: Option<usize>,
}

pub(super) fn owners(sites: &[Site], k: usize) -> Vec<usize> {
    match sites[k].pair {
        None => vec![k],
        Some(h) if sites[h].pair == Some(h) => sites
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (s.pair == Some(h)).then_some(i))
            .collect(),
        Some(m) => vec![k, m],
    }
}

fn groups(sites: &[Site], cataloged: bool) -> Result<Vec<Vec<usize>>, String> {
    let mut groups = Vec::new();
    for (k, site) in sites.iter().enumerate() {
        if let Some(m) = site.pair {
            let mate = sites
                .get(m)
                .ok_or_else(|| format!("site {k}: invalid pair index"))?;
            if !cataloged && mate.pair == Some(m) {
                if site.entry < mate.entry {
                    return Err(format!("site {k}: chain starts before leader"));
                }
                if k != m {
                    continue;
                }
                let members = owners(sites, k);
                let hit = |i: usize| {
                    sites[i]
                        .outputs
                        .iter()
                        .find_map(|&(v, role)| (role == Meaning::Hit).then_some(v))
                };
                if members.len() < 2
                    || hit(k).is_none()
                    || members.iter().any(|&i| hit(i) != hit(k))
                {
                    return Err(format!(
                        "site {k}: invalid chain or inconsistent hit register"
                    ));
                }
                groups.push(members);
                continue;
            }
            if m == k || mate.pair != Some(k) {
                return Err(format!("site {k}: asymmetric pair"));
            }
            if m < k {
                continue;
            }
        }
        groups.push(owners(sites, k));
    }
    Ok(groups)
}

struct Flow<'a> {
    prog: &'a Program,
    pos: Vec<usize>,
    dom: Vec<usize>,
    block: HashMap<usize, usize>,
}

impl<'a> Flow<'a> {
    fn new(prog: &'a Program) -> Self {
        let order = ir::reverse_postorder(&prog.blocks);
        let mut pos = vec![usize::MAX; prog.blocks.len()];
        let mut block = HashMap::new();
        for (i, &b) in order.iter().enumerate() {
            pos[b] = i;
            for inst in &prog.blocks[b].insts {
                block
                    .entry(inst.machine.offset)
                    .and_modify(|v| *v = usize::MAX)
                    .or_insert(b);
            }
        }
        let dom = ir::idoms(&prog.blocks, &order, &pos);
        Self {
            prog,
            pos,
            dom,
            block,
        }
    }

    fn lifetime_blocks(
        &self,
        entries: &[usize],
        use_blocks: &[usize],
        members: &[usize],
        walks: &[Vec<bool>],
        check_order: bool,
    ) -> Result<(usize, Vec<bool>), String> {
        let mut work = entries.to_vec();
        work.extend_from_slice(use_blocks);
        let mut init = entries[0];
        for &b in &work {
            let mut c = b;
            while c != init {
                if self.pos[c] > self.pos[init] {
                    c = self.dom[c];
                } else {
                    init = self.dom[init];
                }
            }
        }
        let mut live = vec![false; self.pos.len()];
        while let Some(b) = work.pop() {
            if self.pos[b] == usize::MAX || std::mem::replace(&mut live[b], true) || b == init {
                continue;
            }
            work.extend(&self.prog.blocks[b].preds);
        }
        for &k in members {
            for (b, &in_w) in walks[k].iter().enumerate() {
                live[b] |= in_w;
            }
        }
        if check_order {
            // A branch can skip any member. Reject inversions or a cycle that
            // could revisit a member before starting a fresh logical query.
            for (index, &b) in entries.iter().enumerate() {
                if b == init {
                    continue;
                }
                let mut seen = vec![false; self.pos.len()];
                // SESE has already been checked. Internal backedges to E
                // belong to this traversal and disappear in its replacement.
                let walk = &walks[members[index]];
                work.extend(
                    self.prog.blocks[b]
                        .preds
                        .iter()
                        .copied()
                        .filter(|&p| !walk[p]),
                );
                while let Some(p) = work.pop() {
                    if !live[p] || std::mem::replace(&mut seen[p], true) {
                        continue;
                    }
                    if entries[index..].contains(&p) {
                        return Err("chain has reversed or recurrent entries without reset".into());
                    }
                    if p != init {
                        work.extend(&self.prog.blocks[p].preds);
                    }
                }
            }
        }
        Ok((init, live))
    }

    /// Backwards may-liveness. Include all paths, independent of lane masks.
    /// No other bank may overwrite even a single live block. An outer loop
    /// may revisit the chain only via its reset block.
    fn lifetime(
        &self,
        entries: &[usize],
        loads: &[usize],
        members: &[usize],
        walks: &[Vec<bool>],
        chain: bool,
    ) -> Result<(usize, Vec<bool>), String> {
        let mut use_blocks = Vec::with_capacity(loads.len());
        for offset in loads {
            let b = self
                .block
                .get(offset)
                .copied()
                .filter(|&b| b != usize::MAX)
                .ok_or_else(|| format!("missing or ambiguous field load at {offset:#x}"))?;
            use_blocks.push(b);
        }
        self.lifetime_blocks(entries, &use_blocks, members, walks, chain)
    }
}

fn place(
    first: u16,
    width: u8,
    live: &[bool],
    occupied: &mut Vec<Vec<bool>>,
) -> Result<u8, String> {
    let slot = occupied
        .iter()
        .position(|bank| !bank.iter().zip(live).any(|(a, b)| *a && *b))
        .unwrap_or(occupied.len());
    let base = usize::from(first) + slot * usize::from(width);
    if base + usize::from(width) > 256 {
        return Err("insufficient spare VGPR headroom for simultaneously live ray queries".into());
    }
    if slot == occupied.len() {
        occupied.push(live.to_vec());
    } else {
        for (dst, &src) in occupied[slot].iter_mut().zip(live) {
            *dst |= src;
        }
    }
    Ok(base as u8)
}

pub(super) fn allocate(
    prog: &Program,
    sites: &[Site],
    entries: &[usize],
    walks: &[Vec<bool>],
    first: u16,
    cataloged: bool,
    force_reuse: bool,
) -> Result<(Vec<Bank>, u16), String> {
    let groups = groups(sites, cataloged)?;
    let mut banks = vec![Bank::default(); sites.len()];
    let chains = sites.iter().enumerate().any(|(i, s)| s.pair == Some(i));
    // Preserve the existing layout when there is room, no chain, and no reuse override.
    if !chains && !force_reuse && usize::from(first) + sites.len() * usize::from(SPARES) <= 256 {
        for (k, s) in sites.iter().enumerate() {
            let spare = (usize::from(first) + k * usize::from(SPARES)) as u8;
            let fields = match s.pair {
                Some(m) if m < k => banks[m].fields,
                _ => spare + COMMITTED_FIELDS,
            };
            banks[k] = Bank {
                spare,
                fields,
                init: (s.body.is_some() || !s.loads.is_empty()).then_some(0),
            };
        }
        let next_free = first + (sites.len() as u16) * u16::from(SPARES);
        return Ok((banks, next_free));
    }

    let flow = Flow::new(prog);
    let mut occupied = Vec::new();
    let width = if chains { WIDTH } else { SPARES };
    for mut members in groups {
        members.sort_by_key(|&k| sites[k].entry);
        let head = members[0];
        if members
            .iter()
            .all(|&k| sites[k].body.is_none() && sites[k].loads.is_empty())
            && sites[head].pair.is_none()
        {
            continue;
        }
        let chain = sites[head].pair == Some(head);
        let starts = members.iter().map(|&k| entries[k]).collect::<Vec<_>>();
        let loads = members
            .iter()
            .flat_map(|&k| sites[k].loads.iter().map(|&(off, _)| off))
            .collect::<Vec<_>>();
        let (init, live) = flow.lifetime(&starts, &loads, &members, walks, chain)?;
        if walks
            .iter()
            .enumerate()
            .any(|(k, walk)| walk[init] && entries[k] != init)
        {
            return Err(format!(
                "site {head}: bank reset would be removed by walk substitution"
            ));
        }
        let spare = place(first, width, &live, &mut occupied)?;
        let fields = spare + if chain { SPARES } else { COMMITTED_FIELDS };
        for k in members {
            banks[k] = Bank {
                spare,
                fields,
                init: (k == head).then_some(init),
            };
        }
    }
    let next_free = first + (occupied.len() as u16) * u16::from(width);
    Ok((banks, next_free))
}

/// Allocates reusable 22-VGPR position banks (`valid` + 9 vertex words + 12
/// `CommittedObjectToWorld3x4` words) for each recognized [`PositionGadget`],
/// returning `(pos_bank_base_vgpr, init_block)` per gadget.
pub(super) fn allocate_positions(
    prog: &Program,
    entries: &[usize],
    walks: &[Vec<bool>],
    gadgets: &[(&[usize], [usize; 3])],
    first: u16,
) -> Result<Vec<(u8, usize)>, String> {
    if gadgets.is_empty() {
        return Ok(Vec::new());
    }
    let flow = Flow::new(prog);
    let mut occupied = Vec::new();
    let mut out = Vec::with_capacity(gadgets.len());
    for (gi, &(members, use_blocks)) in gadgets.iter().enumerate() {
        if members.is_empty() {
            return Err(format!("position gadget {gi}: no contributing walks"));
        }
        let starts: Vec<usize> = members.iter().map(|&k| entries[k]).collect();
        let check_order = members.len() > 1;
        let (init, live) =
            flow.lifetime_blocks(&starts, &use_blocks, members, walks, check_order)?;
        if walks
            .iter()
            .enumerate()
            .any(|(k, walk)| walk[init] && entries[k] != init)
        {
            return Err(format!(
                "position gadget {gi}: bank reset would be removed by walk substitution"
            ));
        }
        let base = place(first, POS_REGS, &live, &mut occupied)?;
        out.push((base, init));
    }
    Ok(out)
}

/// A lane's committed snapshot is independent of the VGPR mapping of each
/// traversal. A candidate accepted by the alpha callback reaches this state
/// only after the guarded committed-triangle query has reported a hit.
pub(super) struct Hit<T> {
    pub fields: [T; FIELD_REGS as usize],
    pub t: T,
    pub kind: T,
    pub bary: [T; 2],
    pub count: T,
}

/// Committed attributes require an actual hit. Abort status only requires
/// an active traversal, including a capped miss.
#[derive(Clone, Copy)]
pub(super) enum WriteWhen {
    Hit,
    Active,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Snapshot<T>(pub [T; STATE as usize]);

impl<T: Copy> Snapshot<T> {
    pub(super) fn valid(&self) -> T {
        self.0[HIT as usize]
    }

    pub(super) fn cap(&self) -> T {
        self.0[CAP as usize]
    }

    /// Select all fields with the same lane-local committed-hit predicate.
    /// A pass cap is sticky across traversals, independent of acceptance.
    pub(super) fn update(
        self,
        hit: Hit<T>,
        one: T,
        sticky_cap: T,
        mut select: impl FnMut(WriteWhen, T, T) -> T,
    ) -> Self {
        let mut next = self.0;
        next[..FIELD_REGS as usize].copy_from_slice(&hit.fields);
        next[HIT as usize] = one;
        next[RAY_T as usize] = hit.t;
        next[KIND as usize] = hit.kind;
        next[I as usize] = hit.bary[0];
        next[J as usize] = hit.bary[1];
        next[COUNT as usize] = hit.count;
        next[CAP as usize] = sticky_cap;
        for (i, (dst, old)) in next.iter_mut().zip(self.0).enumerate() {
            let when = if i == CAP as usize {
                WriteWhen::Active
            } else {
                WriteWhen::Hit
            };
            *dst = select(when, *dst, old);
        }
        Self(next)
    }

    /// Keep the current traversal's count for continuation control and for
    /// a no-hit chain. Once resolved, expose the winning hit's count.
    pub(super) fn output(
        &self,
        role: Meaning,
        local: Local<T>,
        fallback: T,
        select_valid: impl FnOnce(T, T) -> T,
    ) -> Option<T> {
        let slot = match role {
            Meaning::CommittedTOrEntry => RAY_T,
            Meaning::HitKind => KIND,
            Meaning::BaryI => I,
            Meaning::BaryJ => J,
            Meaning::Hit | Meaning::Instance => {
                return Some(if local.intermediate {
                    local.status
                } else {
                    self.valid()
                });
            }
            Meaning::Count => {
                return Some(if local.intermediate {
                    local.count
                } else {
                    select_valid(self.0[COUNT as usize], local.count)
                });
            }
            Meaning::CapFlag => return Some(self.cap()),
            Meaning::Zero => return Some(fallback),
            Meaning::T | Meaning::Const(_) | Meaning::CommittedHitKind => return None,
        };
        Some(select_valid(self.0[slot as usize], fallback))
    }
}

#[derive(Clone, Copy)]
pub(super) struct Local<T> {
    pub status: T,
    pub count: T,
    pub intermediate: bool,
}

/// The native post-continuation hit test controls whether the far traversal
/// runs. It must see this traversal's status even though the snapshot remains
/// available to the final reader on a miss.
pub(super) fn intermediate(sites: &[Site], site: &Site) -> bool {
    site.pair.is_some_and(|h| {
        sites[h].entry < site.entry
            && sites
                .iter()
                .any(|s| s.pair == Some(h) && s.entry > site.entry)
    })
}

/// A descriptor load offset identifies an instruction, not a root binding.
/// Keep the layout index and the complete range, including the user-data
/// base, in the proof. The same slot and dword alone are insufficient.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ViewKey {
    param: usize,
    pub base: crate::native::RootParam,
    pub dword: u32,
}

impl ViewKey {
    pub(super) fn resolve(
        layout: &[crate::native::RootParam],
        addr: crate::resource::Address,
    ) -> Result<Self, &'static str> {
        let base = *layout
            .get(addr.param)
            .ok_or("TLAS root parameter out of range")?;
        if base.root != crate::native::RootType::Table
            || addr.dynamic.is_some()
            || !addr.offset.is_multiple_of(32)
        {
            return Err("TLAS descriptor not at static 32-byte table offset");
        }
        Ok(Self {
            param: addr.param,
            base,
            dword: addr.offset / 4,
        })
    }
}

pub(super) fn view_slots(keys: &[ViewKey]) -> Result<Vec<(ViewKey, u32)>, String> {
    let mut seen = Vec::new();
    keys.iter()
        .map(|&key| {
            let index = match seen.iter().position(|&old| old == key) {
                Some(i) => i,
                None => {
                    if seen.len() >= usize::from(super::sites::RTAS_VIEWS) {
                        return Err("too many distinct static TLAS bindings".to_string());
                    }
                    seen.push(key);
                    seen.len() - 1
                }
            };
            Ok((key, index as u32))
        })
        .collect()
}

/// Restrict the same proven waterfall variables to true in one traversal.
/// Sequential composition constructs both cofactors at each step, even the
/// discarded false branches. Memoizing shared suffixes keeps only the final
/// guards and their Shannon expansions. Unknown atoms stay symbolic.
pub(super) fn fold_proven(
    bdd: &mut crate::structure::Bools,
    cond: crate::structure::Bool,
    proven: &std::collections::HashSet<crate::structure::Atom>,
    memo: &mut HashMap<crate::structure::Bool, crate::structure::Bool>,
) -> crate::structure::Bool {
    if let Some(&done) = memo.get(&cond) {
        return done;
    }
    let Some((atom, lo, hi)) = bdd.node(cond) else {
        return cond;
    };
    let high = fold_proven(bdd, hi, proven, memo);
    let result = if proven.contains(&atom) {
        high
    } else {
        let low = fold_proven(bdd, lo, proven, memo);
        if low == lo && high == hi {
            cond
        } else if low == high {
            low
        } else {
            let bit = bdd.var(atom).expect("existing BDD atom");
            let neg = bdd.not(bit);
            let yes = bdd.and(bit, high);
            let no = bdd.and(neg, low);
            bdd.or(yes, no)
        }
    };
    memo.insert(cond, result);
    result
}

/// A wave32 read of a scalar broadcast can only see the fresh write if the
/// selected lane was active for that write. Keep the operation cross-lane
/// for all other analyses. This proves just the prior-value kill in the
/// unmodified block. Missing masks, a partial write or an EXEC change fail.
pub(super) fn fresh_broadcast(
    prog: &Program,
    st: &crate::structure::Structured,
    bdd: &mut crate::structure::Bools,
    b: usize,
    i: usize,
) -> Option<()> {
    use crate::gfx10::{Fields, Operand};
    use crate::ir::{EXEC, Inst};
    use crate::structure::Bool;
    let insts = &prog.blocks[b].insts;
    let read = &insts[i];
    if prog.wave64 || read.name() != "v_readlane_b32" {
        return None;
    }
    let Fields::Valu(v) = &read.fields else {
        return None;
    };
    let [
        Operand::Vector { reg, dwords: 1 },
        Operand::Scalar { code, dwords: 1 },
    ] = v.src.as_slice()
    else {
        return None;
    };
    let def = |use_i: usize, source: Reg| -> Option<(usize, &Inst)> {
        let value = insts[use_i].read(source)?;
        insts[..use_i]
            .iter()
            .enumerate()
            .rev()
            .find(|(_, op)| op.write(source) == Some(value))
    };
    let (mov_i, mov) = def(i, Reg::V(*reg))?;
    let (ff_i, ff) = def(i, Reg::S(*code))?;
    if mov.name() != "v_mov_b32"
        || ff.name() != "s_ff1_i32_b32"
        || st.guards[b][mov_i].is_some()
        || !matches!(&mov.fields, Fields::Valu(op) if op.sdwa.is_none() && op.dpp.is_none()
            && matches!(op.src.as_slice(), [Operand::Scalar { dwords: 1, .. }]))
    {
        return None;
    }
    let Fields::Sop { src, .. } = &ff.fields else {
        return None;
    };
    let [
        Operand::Scalar {
            code: mask_reg,
            dwords: 1,
        },
    ] = src.as_slice()
    else {
        return None;
    };
    let mask_reg = Reg::S(*mask_reg);
    let (and_i, mask) = def(ff_i, mask_reg)?;
    if mask.name() != "s_and_b32" {
        return None;
    }
    let exec = Reg::S(EXEC);
    let current = read.read(exec)?;
    if mov.read(exec) != Some(current)
        || mask.read(exec) != Some(current)
        || insts[and_i.min(mov_i)..i]
            .iter()
            .any(|op| op.write(exec).is_some())
    {
        return None;
    }
    let saved = mask
        .reads
        .iter()
        .find_map(|&(r, x)| (r != exec && matches!(r, Reg::S(_))).then_some(x))?;
    let launch = prog
        .inputs
        .iter()
        .find_map(|&(r, x)| (r == exec).then_some(x))?;
    if !prog.blocks[0].insts.iter().any(|op| {
        op.name() == "s_mov_b32"
            && op.read(exec) == Some(launch)
            && op.writes.iter().any(|&(_, x)| x == saved)
    }) {
        return None;
    }
    let active = *st.masks.get(&current)?;
    let selected = *st.masks.get(&mask.write(mask_reg)?)?;
    // FF1 on an empty mask has no valid lane. Every lane reaching the
    // broadcast must be in both EXEC and the exact FF1 mask.
    (st.masks.get(&saved) == Some(&Bool::TRUE)
        && active == selected
        && st.reach[b] != Bool::FALSE
        && bdd.implies(st.reach[b], selected)
        && !bdd.overflowed())
    .then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::sites::{FlagsSpec, Kind, Tmin, ValSrc};
    use crate::ir::{Block, Exit, Value};
    use crate::native::{RootParam, RootType};
    use crate::resource::Address;

    fn member(entry: usize, pair: Option<usize>) -> Site {
        Site {
            entry,
            exit: entry + 1,
            test: entry,
            bottom: None,
            ray: [0; 7],
            view: 0,
            roots: vec![],
            flags: FlagsSpec::fixed(0),
            mask: ValSrc::Const(0),
            tmin: Tmin::Const(0.0),
            pass_cap: None,
            commit_all_candidates: false,
            outputs: vec![(3, Meaning::Hit), (4, Meaning::Instance)],
            loads: vec![],
            body: None,
            pair,
            pos_bank: None,
            heap_tlas: false,
        }
    }

    #[test]
    fn legacy_pairs_are_distinct_from_explicit_chains() {
        let mut sites = vec![member(1, Some(1)), member(2, Some(0))];
        assert_eq!(groups(&sites, true).unwrap(), [vec![0, 1]]);
        sites[1].pair = None;
        assert!(groups(&sites, false).is_err());
        sites[0].pair = Some(0);
        assert!(groups(&sites, false).is_err());
        sites[1].pair = Some(0);
        sites.push(member(3, Some(0)));
        assert_eq!(groups(&sites, false).unwrap(), [vec![0, 1, 2]]);
        assert!(groups(&sites, true).is_err());
        assert!(!intermediate(&sites, &sites[0]));
        assert!(intermediate(&sites, &sites[1]));
        assert!(!intermediate(&sites, &sites[2]));
        sites[2].outputs[0].0 = 5;
        assert!(groups(&sites, false).is_err());
        sites[2].pair = Some(7);
        assert!(groups(&sites, false).is_err());
    }

    #[test]
    fn reuse_requires_disjoint_blocks_and_checked_headroom() {
        let mut banks = Vec::new();
        let mut reserve = |bits: &[bool]| place(192, WIDTH, bits, &mut banks);
        assert_eq!(reserve(&[true, true, false, false]).unwrap(), 192);
        assert_eq!(reserve(&[false, true, true, false]).unwrap(), 192 + WIDTH);
        assert_eq!(reserve(&[false, false, true, true]).unwrap(), 192);
        assert!(reserve(&[false, true, false, false]).is_err());
        assert!(place(257 - u16::from(WIDTH), WIDTH, &[true], &mut vec![]).is_err());
        let base = place(256 - u16::from(WIDTH), WIDTH, &[true], &mut vec![]).unwrap();
        let syn = Synthetic {
            kind: Kind::Committed,
            site: 0,
            spare: base,
            fields: base + SPARES,
        };
        assert!(syn.chained());
        assert_eq!(syn.init_regs().last(), Some(Reg::V(255)));
        let desc = member(1, Some(0));
        let (reads, writes) = syn.effects_for(&desc, 1);
        let operands = syn.operand_reads_for(&desc, 1);
        for reg in syn.state() {
            assert!(reads.contains(&reg) && operands.contains(&reg) && writes.contains(&reg));
            assert!(!syn.candidate_fields().contains(&reg));
            assert_ne!(reg, syn.cap_flag());
            assert_ne!(reg, syn.pass_count());
        }
    }

    fn graph(exits: &[Exit]) -> Program {
        let blocks = exits
            .iter()
            .enumerate()
            .map(|(b, &exit)| Block {
                offset: b,
                insts: vec![],
                phis: vec![],
                exit,
                preds: exits
                    .iter()
                    .enumerate()
                    .filter_map(|(p, e)| e.successors().any(|s| s == b).then_some(p))
                    .collect(),
            })
            .collect();
        Program {
            blocks,
            inputs: vec![],
            wave64: false,
            vgprs: 1,
            ray_sites: None,
        }
    }

    #[test]
    fn bypass_needs_common_reset_and_backedges_must_be_internal() {
        use Exit::{Branch, End, Jump};
        let p = graph(&[
            Branch {
                taken: 1,
                not_taken: 2,
            },
            Jump(2),
            Branch {
                taken: 2,
                not_taken: 3,
            },
            Jump(4),
            End,
        ]);
        let mut f = Flow::new(&p);
        f.block.insert(10, 4);
        let mut walks = vec![vec![false; 5]; 2];
        walks[0][1] = true;
        walks[1][2] = true;
        let life = |w: &[Vec<bool>]| f.lifetime(&[1, 2], &[10], &[0, 1], w, true);
        let (start, live) = life(&walks).unwrap();
        assert_eq!(start, 0);
        assert!(live.iter().all(|&v| v));
        walks[1][2] = false;
        assert!(life(&walks).is_err());
        assert!(f.lifetime(&[1], &[11], &[0], &walks, false).is_err());
    }

    fn sample(tag: u32) -> Hit<u32> {
        Hit {
            fields: [tag, tag + 1, tag + 2, tag + 3, tag + 4],
            t: tag + 5,
            kind: tag + 6,
            bary: [tag + 7, tag + 8],
            count: tag + 9,
        }
    }

    fn step(old: Snapshot<u32>, tag: u32, accepted: bool, capped: bool) -> Snapshot<u32> {
        let sticky = old.cap() | if capped { u32::MAX } else { 0 };
        old.update(sample(tag), 1, sticky, |when, new, prior| {
            if matches!(when, WriteWhen::Active) || accepted {
                new
            } else {
                prior
            }
        })
    }

    fn output(s: Snapshot<u32>, meaning: Meaning, intermediate: bool) -> Option<u32> {
        let local = Local {
            status: 0,
            count: 7,
            intermediate,
        };
        s.output(meaning, local, 42, |winning, no_hit| {
            if s.valid() != 0 { winning } else { no_hit }
        })
    }

    #[test]
    fn mixed_hits_misses_and_cap_keep_one_complete_winner_per_lane() {
        let empty = Snapshot([0; STATE as usize]);
        for bits in 0..8 {
            let mut s = empty;
            for k in 0..3 {
                s = step(s, 10 * (k + 1), bits & (1 << k) != 0, k == 1);
            }
            let tag = if bits & 4 != 0 {
                30
            } else if bits & 2 != 0 {
                20
            } else if bits & 1 != 0 {
                10
            } else {
                0
            };
            assert_eq!(output(s, Meaning::CapFlag, false), Some(u32::MAX));
            for role in [Meaning::Hit, Meaning::Instance] {
                assert_eq!(output(s, role, false), Some(u32::from(tag != 0)));
            }
            let fields = if tag == 0 { [0; 5] } else { sample(tag).fields };
            assert_eq!(s.0[..5], fields);
            for (i, role) in [
                Meaning::CommittedTOrEntry,
                Meaning::HitKind,
                Meaning::BaryI,
                Meaning::BaryJ,
            ]
            .into_iter()
            .enumerate()
            {
                assert_eq!(
                    output(s, role, false),
                    Some(if tag == 0 { 42 } else { tag + 5 + i as u32 })
                );
            }
            assert_eq!(
                output(s, Meaning::Count, false),
                Some(if tag == 0 { 7 } else { tag + 9 })
            );
            assert_eq!(output(s, Meaning::Count, true), Some(7));
            assert_eq!(output(s, Meaning::Hit, true), Some(0));
            assert_eq!(output(s, Meaning::T, false), None);
            assert_eq!(output(s, Meaning::Const(1), false), None);
        }
    }

    #[test]
    fn inactive_lane_and_rejected_candidate_cannot_replace_a_winner() {
        let winner = step(Snapshot([0; STATE as usize]), 10, true, false);
        let inactive = winner.update(sample(99), 1, u32::MAX, |_, _, old| old);
        assert_eq!(inactive, winner);
        let rejected = step(winner, 22, false, false);
        assert_eq!(rejected, winner);
        let capped = step(winner, 23, false, true);
        assert_eq!(output(capped, Meaning::Count, false), Some(19));
        assert_eq!(output(capped, Meaning::Count, true), Some(7));
        assert_eq!(output(capped, Meaning::CapFlag, false), Some(u32::MAX));
        assert_eq!(output(capped, Meaning::Instance, true), Some(0));
        assert_eq!(output(capped, Meaning::Instance, false), Some(1));
        let renewed = step(capped, 30, true, false);
        assert_eq!(output(renewed, Meaning::Count, false), Some(39));
        assert_eq!(output(renewed, Meaning::CapFlag, false), Some(u32::MAX));
        assert_eq!(renewed.0[..5], sample(30).fields);
    }

    #[test]
    fn only_identical_static_table_ranges_can_share_a_binding() {
        let base = RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 1,
            slot: 2,
        };
        let layout = [
            base,
            RootParam {
                user_data: 2,
                ..base
            },
            RootParam {
                root: RootType::Constants,
                ..base
            },
        ];
        let addr = Address {
            param: 0,
            offset: 32,
            dynamic: None,
        };
        let key = |a| ViewKey::resolve(&layout, a);
        let a = key(addr).unwrap();
        let b = key(Address { param: 1, ..addr }).unwrap();
        let c = key(Address { offset: 64, ..addr }).unwrap();
        assert_eq!(
            view_slots(&[a, b, a, c, b])
                .unwrap()
                .iter()
                .map(|v| v.1)
                .collect::<Vec<_>>(),
            [0, 1, 0, 2, 1]
        );
        assert!(key(Address { param: 2, ..addr }).is_err());
        assert!(key(Address { offset: 4, ..addr }).is_err());
        assert!(
            key(Address {
                dynamic: Some(Value(1)),
                ..addr
            })
            .is_err()
        );
        assert!(
            key(Address {
                param: usize::MAX,
                ..addr
            })
            .is_err()
        );
        let many = (0..5)
            .map(|i| {
                key(Address {
                    offset: 32 * i,
                    ..addr
                })
                .unwrap()
            })
            .collect::<Vec<_>>();
        assert!(view_slots(&many).is_err());
    }
}
