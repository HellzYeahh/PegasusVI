//! Jump threading for uniform diamonds. One arm can set a flag that fixes
//! the join's next branch. Registers recycled on that arm then never reach
//! the other successor, even if an ordinary SSA phi joins their values.
use super::wave::{immediate, unmodified_math};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value};
use crate::structure::{Atom, Bool, LaneExit, Structured};
use std::collections::HashMap;

fn operands(inst: &Inst) -> Option<&[Operand]> {
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    (v.opsel == 0 && v.dpp.is_none() && unmodified_math(v)).then_some(v.src.as_slice())
}

fn constants(p: &Program, st: &Structured) -> HashMap<Value, u32> {
    let mut known = HashMap::new();
    for (block, guards) in p.blocks.iter().zip(&st.guards) {
        for (inst, guard) in block.insts.iter().zip(guards) {
            if guard.is_none()
                && let Some(&[src]) = operands(inst)
                && inst.name() == "v_mov_b32"
                && let Some(word) = immediate(src)
                && let &[(_, dst)] = inst.writes.as_slice()
            {
                known.insert(dst, word);
            }
        }
    }
    known
}

fn uniform_fork(p: &Program, st: &Structured, join: usize) -> bool {
    let &[a, b] = p.blocks[join].preds.as_slice() else {
        return false;
    };
    if a == b {
        return false;
    }
    // A triangle has the fork itself as one predecessor. Otherwise
    // both arms have a single incoming edge from the same block.
    let origin = |pred: usize| {
        let arm = &p.blocks[pred];
        match (arm.exit, arm.preds.as_slice()) {
            (Exit::Jump(to), &[from]) if to == join => Some(from),
            (Exit::Branch { .. }, _) => Some(pred),
            _ => None,
        }
    };
    let Some(fork) = origin(a) else { return false };
    if fork == join || origin(b) != Some(fork) {
        return false;
    }
    matches!(st.exits[fork], LaneExit::Branch { when, .. }
        if st.bools.support(when).iter().all(|atom| matches!(atom, Atom::Uniform(_))))
}

// Follow only the path selected by the constants on this incoming edge.
// An unresolved operand or a non-lane decision leaves the edge untouched.
fn decide(
    block: &crate::ir::Block,
    st: &Structured,
    known: &HashMap<Value, u32>,
    edge: usize,
    mut cond: Bool,
) -> Option<bool> {
    while let Some((atom, lo, hi)) = st.bools.node(cond) {
        let Atom::Lane(id) = atom else { return None };
        let inst = block
            .insts
            .iter()
            .find(|i| i.writes.iter().any(|&(_, w)| w == id))?;
        let &[a, b] = operands(inst)? else {
            return None;
        };
        let equal = match inst.name() {
            "v_cmp_eq_u32" | "v_cmp_eq_i32" => true,
            "v_cmp_ne_u32" | "v_cmp_ne_i32" => false,
            _ => return None,
        };
        let resolve = |src| {
            let Operand::Vector { reg, dwords: 1 } = src else {
                return immediate(src);
            };
            let val = inst.read(Reg::V(reg))?;
            let input = match block.phis.iter().find(|phi| phi.value == val) {
                Some(phi) => *phi.args.get(edge)?,
                None => val,
            };
            known.get(&input).copied()
        };
        cond = if (resolve(a)? == resolve(b)?) == equal {
            hi
        } else {
            lo
        };
    }
    Some(cond == Bool::TRUE)
}

// Duplicating a join must preserve memory and wave reconvergence. Only
// comparisons and scalar work may accompany the conditional branch.
fn duplicable(inst: &Inst) -> bool {
    matches!(inst.fields, Fields::Sop { .. })
        || matches!(inst.fields, Fields::Valu(_) if inst.name().starts_with("v_cmp_"))
        || matches!(inst.fields, Fields::Sopp { .. } if inst.name().starts_with("s_cbranch_"))
}

pub(super) fn constant_edges(p: &Program, st: &Structured) -> Vec<(usize, usize, usize)> {
    let mut known = None;
    p.blocks
        .iter()
        .enumerate()
        .filter_map(|(join, block)| {
            let LaneExit::Branch {
                when,
                taken,
                not_taken,
            } = st.exits[join]
            else {
                return None;
            };
            st.bools.node(when)?;
            if !uniform_fork(p, st, join) || !block.insts.iter().all(duplicable) {
                return None;
            }
            let words = known.get_or_insert_with(|| constants(p, st));
            // Each phi's operands are indexed by edge, even for repeated predecessors.
            block.preds.iter().enumerate().find_map(|(edge, &pred)| {
                let yes = decide(block, st, words, edge, when)?;
                Some((pred, join, if yes { taken } else { not_taken }))
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_one_known_arm_only_at_a_uniform_fork() {
        let words: [u32; 8] = [
            0xbf06_8000, // s0 == 0
            0xbf85_0001, // skip the assignment
            0x7e00_0280, // v0 = 0
            0x7d84_0080, // vcc = (0 == v0)
            0xbf87_0002, // branch on vccnz
            0x7e02_0281,
            0xbf81_0000,
            0xbf81_0000,
        ];
        let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let mut p = crate::ir::build(&bytes, false, 4).unwrap();
        let mut st = crate::structure::structure(&p).unwrap();
        let edges = constant_edges(&p, &st);
        assert_eq!(edges, [(1, 2, 4)]);
        crate::ir::thread_edges(&p, &edges).unwrap();
        st.guards[1][0] = Some(Bool::TRUE);
        assert!(constant_edges(&p, &st).is_empty());
        st.guards[1][0] = None;
        for b in [1, 2] {
            let mut modified = p.clone();
            let Fields::Valu(v) = &mut modified.blocks[b].insts[0].fields else {
                unreachable!()
            };
            v.opsel = 1;
            assert!(constant_edges(&modified, &st).is_empty());
        }
        // A barrier at the join cannot be duplicated, even with a known flag.
        let mut barrier = p.blocks[2].insts.last().unwrap().clone();
        barrier.machine.opcode = 0xa;
        p.blocks[2].insts.insert(0, barrier);
        st.guards[2].insert(0, None);
        assert!(constant_edges(&p, &st).is_empty());
        p.blocks[2].insts.remove(0);
        st.guards[2].remove(0);
        assert_eq!(constant_edges(&p, &st), edges);
        p.blocks[2].insts[0].machine.opcode = 0xc4; // greater than
        assert!(constant_edges(&p, &st).is_empty());
    }
}
